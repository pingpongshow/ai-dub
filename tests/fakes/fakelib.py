"""Stand-in model workers for tests: same protocol, no models.

The synthetic test media uses a different pitch per speaker, so "voices" are
told apart by their dominant frequency. The fake voice model writes a tone at
the reference's pitch and records what it was asked to say next to the WAV,
which the fake recogniser reads back for the back-check.
"""

import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

from aidub_worker import read_mono, serve

SEC_PER_SYL = 0.26


def dominant_freq(x: np.ndarray, sr: int) -> float:
    if len(x) < 256:
        return 0.0
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x))))
    f = np.fft.rfftfreq(len(x), 1 / sr)
    band = (f > 80) & (f < 600)
    return float(f[band][np.argmax(spec[band])]) if band.any() else 0.0


def voiced(x: np.ndarray, sr: int, hop: float = 0.02, gap: float = 0.3) -> list[tuple[float, float]]:
    n = int(sr * hop)
    if len(x) < n:
        return []
    e = np.sqrt(np.mean(x[: len(x) // n * n].reshape(-1, n) ** 2, axis=1))
    on = e > max(0.01, e.max() * 0.15)
    out, start = [], None
    for i, v in enumerate(on):
        if v and start is None:
            start = i
        elif not v and start is not None:
            out.append([start * hop, i * hop])
            start = None
    if start is not None:
        out.append([start * hop, len(on) * hop])
    merged = []
    for a, b in out:
        if merged and a - merged[-1][1] < gap:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    return [(a, b) for a, b in merged if b - a >= 0.2]


def embedding(f: float) -> list[float]:
    bins = np.arange(32)
    v = np.exp(-0.5 * ((bins - f / 20.0) / 1.5) ** 2) + 1e-3
    return (v / np.linalg.norm(v)).tolist()


def syllables(text: str) -> int:
    return max(1, len(re.findall(r"[a-zA-Z]+", text)))


# --- ops per fake worker -------------------------------------------------------------
def separate_ops():
    def separate(a):
        data, sr = sf.read(a["input"], dtype="float32", always_2d=True)
        out = Path(a["out_dir"])
        out.mkdir(parents=True, exist_ok=True)
        # The test mix puts "music" in the right channel only below 100 Hz; keep it simple:
        sf.write(out / "dialogue.wav", data, sr, subtype="FLOAT")
        sf.write(out / "mne.wav", data * 0.05, sr, subtype="FLOAT")
        return {"vocals": str(out / "dialogue.wav"), "instrumental": str(out / "mne.wav")}
    return {"separate": separate}


def diarize_ops():
    def diarize(a):
        x = read_mono(a["input"], 16000)
        segs = []
        for s, e in voiced(x, 16000):
            f = dominant_freq(x[int(s * 16000): int(e * 16000)], 16000)
            segs.append({"start": s, "end": e, "speaker": "spk0" if f < 240 else "spk1"})
        return {"segments": segs}
    return {"diarize": diarize}


def speaker_ops():
    def embed(a):
        x = read_mono(a["input"], 16000)
        return {"embeddings": [embedding(dominant_freq(x[int(s * 16000): int(e * 16000)], 16000))
                               for s, e in a["segments"]]}

    def embed_files(a):
        return {"embeddings": [embedding(dominant_freq(read_mono(p, 16000), 16000)) for p in a["paths"]]}

    def gender_age(a):
        x = read_mono(a["input"], 16000)
        out = {}
        for spk in a["speakers"]:
            fs = [dominant_freq(x[int(s * 16000): int(e * 16000)], 16000) for s, e in spk["segments"]]
            f = float(np.median(fs)) if fs else 0
            out[spk["speaker"]] = {"gender": "female" if f >= 240 else "male", "age": "adult",
                                   "gender_p": {"female": 0.9 if f >= 240 else 0.1, "male": 0.1 if f >= 240 else 0.9,
                                                "child": 0.0}}
        return {"speakers": out, "model": "fake"}

    def text_similarity(a):
        # Ai Dub sends true pairs followed by the same lines paired with speech from
        # elsewhere; a matching subtitle scores higher on the first half.
        n = len(a["pairs"]) // 2
        return {"similarity": [0.8] * n + [0.4] * (len(a["pairs"]) - n)}

    def gender_files(a):
        # Unsure of every take unless FAKE_GENDER=pitch: then a high tone is a woman, surely.
        out = []
        for p in a["paths"]:
            x = read_mono(p, 16000)
            if len(x) < 16000:
                out.append({})
            elif os.environ.get("FAKE_GENDER") == "pitch":
                fem = dominant_freq(x, 16000) >= 240
                out.append({"female": 0.95 if fem else 0.04, "male": 0.04 if fem else 0.95, "child": 0.01})
            else:
                out.append({"female": 0.5, "male": 0.5, "child": 0.0})
        return {"genders": out, "model": "fake"}

    return {"info": lambda a: {"embedding_model": "fake-pitch"}, "embed": embed, "embed_files": embed_files,
            "gender_age": gender_age, "text_similarity": text_similarity, "gender_files": gender_files}


def asr_ops():
    def transcribe(a):
        out = []
        for it in a["items"]:
            side = Path(it["path"] + ".json")
            if side.exists():
                out.append({"text": json.loads(side.read_text())["text"], "language": "en", "words": []})
                continue
            x = read_mono(it["path"], 16000)
            words = []
            for s, e in voiced(x, 16000):
                t = s
                while t < e - 0.05:
                    words.append({"text": "ことば", "start": round(t, 3), "end": round(min(e, t + 0.45), 3)})
                    t += 0.5
            out.append({"text": "".join(w["text"] for w in words), "language": "ja", "words": words})
        return {"results": out}

    def align(a):
        out = []
        for it in a["items"]:
            x = read_mono(it["path"], 16000)
            v = voiced(x, 16000)
            if not v:
                out.append({"words": []})
                continue
            s, e = v[0][0], v[-1][1]
            chars = [c for c in it["text"] if c.strip()]
            step = (e - s) / max(1, len(chars))
            out.append({"words": [{"text": c, "start": round(s + i * step, 3), "end": round(s + (i + 1) * step, 3)}
                                  for i, c in enumerate(chars)]})
        return {"results": out}

    return {"transcribe": transcribe, "align": align}


def events_ops():
    def pitch(a):
        # The test voices are steady tones; speech glides, so each tone is given a slow
        # rise and fall (3 Hz, ±3 semitones) that no held-note test takes for singing.
        x = read_mono(a["input"], 16000)
        hop, win = 160, 640
        f0 = np.zeros(max(0, (len(x) - win) // hop + 1), np.float32)
        for i in range(f0.size):
            seg = x[i * hop: i * hop + win]
            if np.sqrt(np.mean(seg ** 2)) > 0.01:
                f0[i] = dominant_freq(seg, 16000) * 2 ** (3 * np.sin(2 * np.pi * 3 * i * 0.01) / 12)
        np.save(a["output"], f0)
        return {"output": a["output"], "hop": 0.01, "frames": int(f0.size), "voiced": float(np.mean(f0 > 0))}
    return {"tag": lambda a: {"results": [{"language": "ja", "emotion": "NEUTRAL", "events": [], "text": ""}
                                          for _ in a["segments"]]}, "pitch": pitch}


def llm_ops():
    def chat(a):
        outs = []
        for conv in a["conversations"]:
            user = conv[-1]["content"]
            if '"sung":' in user:  # lyrics check: everything is spoken dialogue
                ids = re.findall(r'"id":\s*(\d+)', user)
                outs.append(json.dumps({"lines": [{"id": int(i), "sung": False} for i in ids]}))
                continue
            if os.environ.get("FAKE_LLM_REPAIR") and '"text": "<line>"' in user:  # transcript repair: a word mended
                rows = re.findall(r'"id":\s*(\d+),\s*"text":\s*"([^"]*)"', user)
                outs.append(json.dumps({"lines": [{"id": int(i), "text": t + "よ"} for i, t in rows]}))
                continue
            if '"likely"' in user:  # misheard words: (FAKE_LLM_MISHEAR) the first line's words, surely something alike
                said = re.findall(r'"id":\s*(\d+),\s*"speaker":\s*"[^"]*",\s*"said":\s*"([^"]+)"', user)
                outs.append(json.dumps({"misheard": [{"id": int(said[0][0]), "heard": said[0][1], "likely": said[0][1] + "よ",
                                                      "en": "The likely words.", "sure": True}]
                                        if said and os.environ.get("FAKE_LLM_MISHEAR") else []}))
                continue
            if '"fixes"' in user:  # the finished English read back: (FAKE_LLM_FINAL) mend the first line, doubt the rest
                ids = re.findall(r'"id":\s*(\d+)', user) if os.environ.get("FAKE_LLM_FINAL") else []
                outs.append(json.dumps({"fixes": [{"id": int(ids[0]), "en": "Mended line here.", "why": "didn't follow"}]
                                        if ids else [],
                                        "unclear": [{"id": int(i), "why": "can't tell"} for i in ids[1:]]}))
                continue
            if '"synopsis"' in user:  # the film brief
                scenes = sorted(set(re.findall(r"\[scene (\d+)\]", user)))
                outs.append(json.dumps({"synopsis": "A cook and his friends talk over dinner.",
                                        "characters": {"Character 1": "the cook, gruff but kind"},
                                        "terms": {}, "scenes": {n: "dinner talk" for n in scenes}}))
                continue
            if '"notes"' in user:
                outs.append(json.dumps({"notes": []}))
                continue
            if '"terms"' in user:
                outs.append(json.dumps({"terms": [{"source": "東京", "en": "Tokyo", "type": "place"}]}))
                continue
            if '"ok": ["a", "b"]' in user:  # meaning check: approve option a only
                ids = re.findall(r'"id":\s*(\d+)', user)
                outs.append(json.dumps({"lines": [{"id": int(i), "ok": ["a"]} for i in ids]}))
                continue
            if '"max_syllables"' in user:
                items = re.findall(r'"id":\s*(\d+).*?"max_syllables":\s*(\d+)', user, re.S)
                outs.append(json.dumps({"lines": [{"id": int(i), "en": " ".join(["word"] * int(n)),
                                                   "shortest": " ".join(["word"] * max(1, int(n) * 2 // 3))}
                                                  for i, n in items]}))
                continue
            items = re.findall(r'"id":\s*(\d+).*?"target_syllables":\s*(\d+)', user, re.S)
            if not items:  # free timing: no length to aim for
                items = [(i, 5) for i in re.findall(r'"id":\s*(\d+)', user)]
            lines = [{"id": int(i), "en": " ".join(["word"] * int(n)),
                      "short": " ".join(["word"] * max(1, int(int(n) * 0.75)))} for i, n in items]
            if os.environ.get("FAKE_LLM_MISHEARD") and lines:  # the first line's words made no sense
                lines[0]["misheard"] = True
            if os.environ.get("FAKE_LLM_DROP") and len(lines) > 1:  # a scene's answer comes back without its lines
                lines = []
            outs.append("```json\n" + json.dumps({"lines": lines}) + "\n```")
        return {"outputs": outs}
    return {"chat": chat}


def tts_ops():
    def synthesize(a):
        done = []
        for it in a["items"]:
            ref = read_mono(it["speaker_ref"], 16000)
            f = dominant_freq(ref, 16000) or 200.0
            dur = syllables(it["text"]) * SEC_PER_SYL * float(it.get("duration_factor", 1.0))
            sr = 22050
            t = np.arange(int(dur * sr)) / sr
            y = 0.3 * np.sin(2 * np.pi * f * t) * (0.6 + 0.4 * np.sin(2 * np.pi * 4 * t))
            y = np.concatenate([np.zeros(int(0.05 * sr)), y, np.zeros(int(0.08 * sr))]).astype(np.float32)
            Path(it["out"]).parent.mkdir(parents=True, exist_ok=True)
            sf.write(it["out"], y, sr)
            # FAKE_TTS_GARBLE: every first take comes out as mumbling (heard back as nothing like the line)
            # (FAKE_TTS_GARBLE=all: every take)
            garbled = os.environ.get("FAKE_TTS_GARBLE") == "all" or (os.environ.get("FAKE_TTS_GARBLE")
                                                                    and Path(it["out"]).name == "take_0.wav")
            Path(it["out"] + ".json").write_text(json.dumps({"text": "mm hmm mm" if garbled else it["text"]}))
            done.append(it["out"])
        return {"done": done}
    return {"load": lambda a: {"model": "fake-tts", "duration_control": True, "emotion_ref": True,
                               "emotion_vector": True, "sample_rate": 22050},
            "synthesize": synthesize}


def voicedesign_ops():
    """A tone whose pitch follows the brief: a woman's or child's higher, each timbre a step apart."""
    def design(a):
        d = a["description"].lower()
        f = 230.0 if any(w in d for w in ("woman", "girl", "boy")) else 120.0
        f += 12.0 * (sum(map(ord, d.split(" voice.")[0][-24:])) % 5)
        sr = 24000
        t = np.arange(int(3.0 * sr)) / sr
        y = (0.3 * np.sin(2 * np.pi * f * t)).astype(np.float32)
        Path(a["out"]).parent.mkdir(parents=True, exist_ok=True)
        sf.write(a["out"], y, sr)
        return {"path": a["out"], "sample_rate": sr}

    def synthesize(a):
        """Lines in a designed voice: its pitch, at natural length (no duration control)."""
        assert all(it.get("speaker_text") for it in a["items"]), "a house voice's words go with it"
        assert not any(k in it for it in a["items"] for k in ("emotion_ref", "emo_vector", "duration_factor"))
        out = tts_ops()["synthesize"](a)
        for p in out["done"]:
            Path(p + ".json").write_text(json.dumps({"text": json.loads(Path(p + ".json").read_text())["text"],
                                                     "by": "voicedesign"}))
        return out
    return {"load": lambda a: {"model": a.get("model") or "fake-voicedesign", "duration_control": False,
                               "emotion_ref": False, "emotion_vector": False, "sample_rate": 22050},
            "design": design, "synthesize": synthesize}


def haas_ops():
    """Words of its own (timed by the recognition worker's aligner)."""
    def transcribe(a):
        return {"results": [{"text": "はーすのことば" if voiced(read_mono(it["path"], 16000), 16000) else "",
                             "language": "ja", "words": []} for it in a["items"]]}
    return {"transcribe": transcribe}


def drama3_ops():
    """House voices with a direction: like the cloning model, at natural length, no reference emotion."""
    def synthesize(a):
        assert all(it.get("speaker_text") for it in a["items"]), "a house voice's words go with it"
        assert not any(k in it for it in a["items"] for k in ("emotion_ref", "emo_vector", "duration_factor"))
        return tts_ops()["synthesize"](a)
    return {"load": lambda a: {"model": a.get("model") or "fake-drama3", "duration_control": False,
                               "emotion_ref": False, "emotion_vector": False, "emotion_tags": True,
                               "sample_rate": 22050, "offload_layers": a.get("offload_layers")},
            "synthesize": synthesize}


def bwe_ops():
    def upsample(a):
        for it in a["items"]:
            x = read_mono(it["input"], 48000)
            sf.write(it["output"], x, 48000, subtype="FLOAT")
        return {"done": [it["output"] for it in a["items"]]}
    return {"upsample": upsample}


def ocr_ops():
    return {"ocr": lambda a: {"texts": ["テスト"] * len(a["images"])}}


OPS = {"separate": separate_ops, "diarize": diarize_ops, "speaker": speaker_ops, "asr": asr_ops,
       "events": events_ops, "llm": llm_ops, "tts-indextts": tts_ops, "bwe-flashsr": bwe_ops, "ocr": ocr_ops,
       "voicedesign": voicedesign_ops, "asr-haas": haas_ops, "tts-drama3": drama3_ops}


def run(name: str) -> None:
    ops = {"load": lambda a: {"model": f"fake-{name}"}, "doctor": lambda a: {"fake": True},
           "prefetch": lambda a: {}}
    ops.update(OPS[name]())
    serve(ops)


if __name__ == "__main__":
    run(sys.argv[1])
