"""Step 3b: sound events, emotion and language per speaker turn (SenseVoice).

Finds laughs, cries, coughs, breaths and music (wordless sounds and songs to
keep), the emotion used when a line's own audio can't be the emotion
reference, and the language of each turn (lines already in English).

Saves `events`: list parallel to diarization segments:
  {"language": "ja", "emotion": "HAPPY", "events": ["Laughter"], "text": "..."}
and `pitch`: the dialogue's pitch every 10 ms (audio/pitch.npy, see aidub.pitch),
which tells singing from speech and whose voice a short line is. SenseVoice is told
the film's language when recognition found one it knows (`events_language`).
"""

from __future__ import annotations

from .job import Job

SENSEVOICE_LANGS = {"ja", "ko", "zh", "yue", "en"}


def film_language(job: Job) -> str:
    """The language SenseVoice is told (recognition's, which ran first), when it knows it.
    Guessing per turn, a short Korean turn came back as Japanese or Chinese, and its
    transcript (compared with recognition's, aidub.align.agreement) was then nonsense.
    "" lets it guess (a language it doesn't know, or none found)."""
    lang = ((job.get("asr") or {}).get("language") or (job.get("ingest") or {}).get("language") or "")
    return lang if lang in SENSEVOICE_LANGS else ""


def run(job: Job) -> None:
    segs = job["diarization"]["segments"]
    cfg = job.cfg.get("stages.events")
    lang = film_language(job) if job.cfg.get("events.film_language", True) else ""
    out = []
    with job.worker("events") as w:
        info = w.call("load", {"model": cfg.get("model")})
        job.models["events"] = info.get("model", cfg.get("model", ""))
        spans = [[s["start"], s["end"]] for s in segs]
        for i in range(0, len(spans), 64):
            job.check()
            res = w.call("tag", {"input": str(job.path("audio", "dialogue16k.wav")), "segments": spans[i:i + 64],
                                 "language": lang or "auto"})
            out.extend(res["results"])
            job.status(f"{min(i + 64, len(spans))}/{len(spans)} turns", progress=min(1.0, (i + 64) / max(1, len(spans))))
        res = w.call("pitch", {"input": str(job.path("audio", "dialogue16k.wav")), "output": str(job.path("audio", "pitch.npy"))})
        job.set("pitch", {"path": res["output"], "hop": res["hop"]})
        job.models["pitch"] = "FCPE (torchfcpe 0.0.4)"
    job.set("events", out)
    job.set("events_language", lang)  # told: its per-turn language says nothing (aidub.align.said_in_english)
    langs = {}
    for r in out:
        langs[r.get("language", "")] = langs.get(r.get("language", ""), 0) + 1
    job.status("languages per turn: " + ", ".join(f"{k or '?'} {v}" for k, v in sorted(langs.items(), key=lambda kv: -kv[1])))
