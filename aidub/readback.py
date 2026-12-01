"""Listening to the finished English track before it is delivered.

The takes are checked before they are mixed, so nothing else hears what actually
reaches the viewer: a track gone silent (a film's last hour once did), a line sped up
in the mix, or a line lost under music. This step measures the track against the
original second by second and recognises every dubbed line where the mix placed it.
A track that is broken stops the job, with the original untouched; a line that only
got hard to hear goes on the check screen.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import soundfile as sf

from . import lines as L
from . import media
from .job import Job

SILENT_DB = -70.0     # as good as nothing
SOUND_DB = -50.0      # the original is playing something
SILENT_RUN_S = 20.0   # a pause in a mix can't last this long while the original plays on
EDGE_S = 0.15


class ReadbackError(RuntimeError):
    pass


def clock(t: float) -> str:
    t = int(t)
    return f"{t // 3600}:{t // 60 % 60:02d}:{t % 60:02d}" if t >= 3600 else f"{t // 60}:{t % 60:02d}"


def levels(path: Path, hop: float = 1.0) -> np.ndarray:
    """Level in dB of each `hop` seconds of a long audio file, without loading it all."""
    out = []
    with sf.SoundFile(str(path)) as f:
        for block in f.blocks(blocksize=int(f.samplerate * hop), dtype="float32", always_2d=True):
            out.append(10 * np.log10(float(np.mean(block ** 2)) + 1e-12))
    return np.asarray(out)


def silent_runs(dub: np.ndarray, original: np.ndarray, min_run: float = SILENT_RUN_S) -> list[tuple[int, int]]:
    """(from, to) seconds where the dub is silent while the original plays. A dub shorter
    than the original counts as silent for the rest."""
    dub = np.concatenate([dub, np.full(max(0, len(original) - len(dub)), -120.0)])
    gone = (dub[: len(original)] < SILENT_DB) & (original > SOUND_DB)
    # Quiet seconds in the original don't end a run: only the dub playing does.
    playing = dub[: len(original)] >= SILENT_DB
    runs, start, last = [], None, None
    for i in range(len(original)):
        if playing[i]:
            if start is not None and last - start + 1 >= min_run:
                runs.append((start, last + 1))
            start, last = None, None
        elif gone[i]:
            start = i if start is None else start
            last = i
    if start is not None and last - start + 1 >= min_run:
        runs.append((start, last + 1))
    return runs


def placed(ln: L.Line) -> tuple[float, float]:
    """Where a dubbed line plays in the mix."""
    fit = ln.fit or {}
    start = fit.get("placed") if fit.get("placed") is not None else ln.start
    length = float(fit.get("final") or ln.duration) / float(fit.get("paced_tempo") or 1.0)
    return float(start), float(start) + length


def voice_channels(data: np.ndarray) -> np.ndarray:
    """In a 5.1 track the voices are in front: the surrounds and LFE would only hide them."""
    return data[:, :3].mean(axis=1, keepdims=True) if data.shape[1] >= 6 else data


def hard_to_hear(text: str, heard: str, lost: list[str]) -> bool:
    """Lost in the mix: nothing of it heard, or key words the take alone said clearly: all of
    a short line's, or two or more. (One word heard differently in a sentence is more often
    the recogniser's slip over music than anything a viewer would miss.)"""
    from .speak import _words
    words = _words(text)
    if not words:
        return False
    if not _words(heard):
        return True
    return len(lost) >= 2 or (len(words) <= 3 and len(lost) >= 1)


def signature(ln: L.Line) -> list:
    """What a line's listen-back depends on: the audio it plays (by content: finalize writes
    final.wav again each run), where it plays, its words and any ducking under it. Unchanged,
    the last listen-back still holds."""
    try:
        h = hashlib.blake2b(Path(ln.take).read_bytes(), digest_size=12).hexdigest()
    except OSError:
        h = ""
    a, b = placed(ln)
    return [h, round(a, 3), round(b, 3), ln.en, float((ln.fit or {}).get("extra_duck_db") or 0)]


def passed_check(ln: L.Line, cfg) -> bool:
    """The take in use passed the back-check cleanly (not rescued, nothing flagged)."""
    from . import speak
    if ln.check_note:
        return False
    fit = ln.fit or {}
    scores = {**(ln.take_scores or {}), **(fit.get("scores") or {})}
    src = fit.get("source")
    s = next((v for p, v in scores.items() if Path(p).name == src), None) if src else None
    if s is not None:
        return speak._passes({**s, "rescued": False}, cfg)
    w = fit.get("wer")
    return w is not None and float(w) <= float(cfg.get("speak.max_wer", 0.35))


def _listen(job: Job, dub_path: Path, todo: list[L.Line], label: str) -> list[dict]:
    """Recognises each line where the mix placed it."""
    clips = job.dir("mix", "readback")
    items = []
    with sf.SoundFile(str(dub_path)) as f:
        sr = f.samplerate
        for ln in todo:
            a, b = placed(ln)
            f.seek(min(f.frames, max(0, int((a - EDGE_S) * sr))))
            data = voice_channels(f.read(int((b - a + 2 * EDGE_S) * sr), dtype="float32", always_2d=True))
            p = clips / f"{ln.id:05d}.wav"
            media.write_wav(p, data if len(data) else np.zeros((sr // 10, data.shape[1]), np.float32), sr)
            items.append(str(p))
    heard: list[dict] = []
    cfg = job.cfg.get("stages.recognize")
    batch = max(1, int(job.cfg.get("speak.check_batch") or 16))
    try:
        with job.worker("recognize") as w:
            w.call("load", {"model": cfg.get("model"), "timestamps": False, "batch": batch})
            for i in range(0, len(items), batch):
                job.check()
                heard += w.call("transcribe", {"items": [{"path": p} for p in items[i:i + batch]], "language": "en",
                                               "timestamps": False})["results"]
                job.status(f"{label} {min(i + batch, len(items))}/{len(items)}",
                           progress=min(1.0, (i + batch) / len(items)))
    finally:
        for p in items:
            Path(p).unlink(missing_ok=True)
    return heard


def _judge(ln: L.Line, r: dict, names) -> bool:
    """Records what the mix was heard saying; True if the line is hard to hear."""
    from . import speak
    text = r.get("text", "")
    sounds = speak.pronounce.only_sounds(speak._words(ln.en))
    # Only what the take itself said clearly counts: a word it mangled is flagged already.
    unclear_before = set(speak.missed_words(ln.en, str(ln.fit.get("heard", "")), names)) if ln.fit.get("heard") else set()
    lost = [] if sounds else [w for w in speak.missed_words(ln.en, text, names) if w != "not" and w not in unclear_before]
    ln.fit.update({"mix_heard": text, "mix_wer": round(speak.wer(ln.en, text, names), 3)})
    if not sounds and hard_to_hear(ln.en, text, lost):
        ln.fit["mix_missed"] = lost or ["all of it"]
        return True
    ln.fit.pop("mix_missed", None)
    return False


def run(job: Job) -> None:
    if not job.cfg.get("readback.enabled", True):
        return
    from . import speak
    from .pronounce import load as load_lexicon
    dub_path = job.path("mix", "dub.wav")
    job.status("comparing the track with the original")
    dub, original = levels(dub_path), levels(job.path("audio", "source.wav"))
    runs = silent_runs(dub, original)
    job.qc["readback"] = {"silent": [[a, b] for a, b in runs]}
    if runs and not job.options.get("preview_s"):
        where = ", ".join(f"{clock(a)} to {clock(b)}" for a, b in runs[:3])
        raise ReadbackError(f"the English track is silent from {where} while the original plays; nothing was delivered")

    lines = L.load(job.path("lines.json"))
    todo = sorted((ln for ln in lines if ln.kind == L.SPEECH and ln.take and not ln.fallback and ln.en), key=placed)
    if not todo or not job.cfg.get("stages.recognize.worker"):
        return
    load_lexicon(job.cfg.models / "lexicon" / "cmudict.dict")
    names = speak.show_names(job.profile)
    # A take that passed the check, well clear of the music under it, is heard: no need to listen.
    clear_db = job.cfg.get("readback.skip_clear_db", 15)
    clear = {ln.id for ln in todo if clear_db not in (None, "") and ln.fit.get("bed_below_db") is not None
             and float(ln.fit["bed_below_db"]) >= float(clear_db) and passed_check(ln, job.cfg)}
    # Only lines whose take or place changed since the last listen-back (and the lines either
    # side of them, whose sound runs into theirs) are listened to again.
    sigs = [signature(ln) for ln in todo]
    changed = [k for k, ln in enumerate(todo) if ln.fit.get("readback_sig") != sigs[k]
               or ("mix_heard" not in ln.fit and ln.id not in clear)]
    again = {j for k in changed for j in (k - 1, k, k + 1) if 0 <= j < len(todo)}
    listen = [todo[k] for k in sorted(again) if todo[k].id not in clear]
    for k, ln in enumerate(todo):
        ln.fit["readback_sig"] = sigs[k]
        if ln.id in clear:
            for key in ("mix_missed", "mix_heard", "mix_wer"):
                ln.fit.pop(key, None)
    reused = len(todo) - len(clear) - len(listen)
    if clear or reused:
        job.log(f"listening back to {len(listen)} of {len(todo)} lines: {len(clear)} passed the check and play "
                f"{float(clear_db or 0):g} dB or more above the music, {reused} unchanged since the last listen-back")
    for ln, r in zip(listen, _listen(job, dub_path, listen, "listening back") if listen else []):
        _judge(ln, r, names)
    L.save(lines, job.path("lines.json"))

    # Lines lost under the music: once, the music and effects under them a little lower, mixed again.
    fix_db = float(job.cfg.get("readback.fix_duck_db") or 0)
    to_fix = [ln.id for ln in todo if ln.fit.get("mix_missed") and not ln.fit.get("extra_duck_db")]
    if fix_db > 0 and to_fix:
        from . import mix
        for ln in todo:
            if ln.id in to_fix:
                ln.fit["extra_duck_db"] = fix_db
        L.save(lines, job.path("lines.json"))
        job.log(f"{len(to_fix)} lines hard to hear in the finished track: the music and effects under them "
                f"{fix_db:g} dB lower, mixing again")
        mix.run(job)
        lines = L.load(job.path("lines.json"))
        by_id = {ln.id: ln for ln in lines}
        todo = [by_id[ln.id] for ln in todo if ln.id in by_id]
        again = [by_id[i] for i in to_fix if i in by_id]
        still = sum(_judge(ln, r, names) for ln, r in zip(again, _listen(job, dub_path, again, "listening again")))
        for ln in again:
            ln.fit["readback_sig"] = signature(ln)
        job.qc["mix_fixed"] = {"lines": len(again), "now_clear": len(again) - still}
        job.log(f"{len(again) - still} of {len(again)} lines clear after ducking the music under them")
        L.save(lines, job.path("lines.json"))

    hard = sum(1 for ln in todo if ln.fit.get("mix_missed"))
    share = 1 - hard / len(todo)
    job.qc["readback"].update({"lines": len(todo), "hard_to_hear": hard, "clear_share": round(share, 4),
                               "listened": len(listen), "skipped_clear": len(clear), "reused": reused})
    least = float(job.cfg.get("readback.min_clear", 0.5))
    if share < least and len(todo) >= 20 and not job.options.get("preview_s"):
        raise ReadbackError(f"only {share:.0%} of the English lines can be heard in the finished track; nothing was delivered")
    job.status(f"{len(todo) - hard} of {len(todo)} lines heard clearly in the finished track")
