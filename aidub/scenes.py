"""Shot changes from the video and pauses in the dialogue: cuts and scene windows."""

from __future__ import annotations

import json
import re
import subprocess
import threading
import time
from pathlib import Path
from typing import Callable

import numpy as np

from . import media
from .job import Job

_PTS = re.compile(r"pts_time:([0-9.]+)")


def shot_cuts(src: Path, threshold: float, duration: float | None = None,
              stop: Callable[[], bool] | None = None) -> list[float]:
    """Shot changes: ffmpeg's scene score on a small copy of the picture. `stop`: asked
    every second; when it says so, ffmpeg is ended and nothing is returned."""
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-threads", "0", "-i", str(src)]
    if duration:
        cmd += ["-t", f"{duration:.3f}"]
    cmd += ["-map", "0:v:0", "-an", "-sn",
            "-vf", f"scale=192:-2,select='gt(scene,{threshold})',metadata=print:file=-",
            "-f", "null", "-"]
    if stop is None:
        proc = subprocess.run(cmd, capture_output=True, text=True)
        out, code = proc.stdout, proc.returncode
    else:
        with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True) as p:
            chunks: list[str] = []
            reader = threading.Thread(target=lambda: chunks.append(p.stdout.read()), daemon=True)
            reader.start()
            while p.poll() is None:
                if stop():
                    p.kill()
                    reader.join()
                    return []
                time.sleep(1.0)
            reader.join()
            out, code = "".join(chunks), p.returncode
    if code != 0:
        return []
    return sorted({round(float(m.group(1)), 3) for m in _PTS.finditer(out)})


# Shot changes are a CPU decode of the whole picture (a median of 114 s a film) that
# needn't wait for anything but the source: it runs beside separation (GPU, ~139 s) and
# the scenes step takes its answer. A job that restarts finds the answer on disk, or
# just finds the shots itself.
SHOTS = "shots.json"
_running: dict[str, threading.Thread] = {}
_lock = threading.Lock()


def _shot_args(job: Job) -> dict | None:
    ing = job.get("ingest") or {}
    if not ing.get("has_video") or not ing.get("source"):
        return None
    return {"source": str(ing["source"]), "threshold": float(job.cfg.get("ingest.scene_threshold", 0.35)),
            "duration": ing["duration"] if ing.get("preview_s") else None}


def _saved_shots(job: Job, args: dict) -> list[float] | None:
    p = job.work / SHOTS
    try:
        d = json.loads(p.read_text())
    except (OSError, ValueError):
        return None
    return d["cuts"] if d.get("args") == args else None


def start_shots(job: Job) -> bool:
    """Find the shot changes in the background, once the source is known (after ingest).
    True when a search was started."""
    if not job.cfg.get("scenes.parallel_shots", True) or job.is_done("scenes"):
        return False
    args = _shot_args(job)
    if args is None or _saved_shots(job, args) is not None:
        return False
    key = str(job.work)
    with _lock:
        if key in _running and _running[key].is_alive():
            return False

        def work():
            t0 = time.time()
            stop = lambda: job.cancel_event.is_set() or job.halt_event.is_set()  # noqa: E731
            try:
                cuts = shot_cuts(Path(args["source"]), args["threshold"], args["duration"], stop=stop)
                if stop():
                    return
                tmp = job.work / (SHOTS + ".tmp")
                tmp.write_text(json.dumps({"args": args, "cuts": cuts}))
                tmp.replace(job.work / SHOTS)
                job.log(f"shot changes found beside the other steps: {len(cuts)} in {time.time() - t0:.0f} s")
            except Exception as exc:  # the scenes step finds them itself
                job.log(f"finding shot changes beside the other steps failed ({exc}); the scenes step does it")
        th = threading.Thread(target=work, name=f"aidub-shots-{job.id}", daemon=True)
        _running[key] = th
        th.start()
    return True


def wait_shots(job: Job, args: dict) -> list[float] | None:
    """The background search's answer: waits for it while it runs; None if there is none."""
    with _lock:
        th = _running.get(str(job.work))
    if th is not None and th.is_alive():
        job.status("finding shot changes (started beside the earlier steps)")
        while th.is_alive():
            job.check()
            th.join(timeout=1.0)
    with _lock:
        _running.pop(str(job.work), None)
    return _saved_shots(job, args)


def speech_pauses(wav: Path, min_pause: float, hop: float = 0.05) -> list[tuple[float, float]]:
    """Silent stretches in the dialogue stem (energy below an adaptive floor)."""
    data, sr = media.read_wav(wav, mono=True)
    x = data[:, 0]
    n = int(sr * hop)
    if len(x) < n:
        return []
    frames = x[: len(x) // n * n].reshape(-1, n)
    db = 10 * np.log10(np.mean(frames ** 2, axis=1) + 1e-12)
    floor = max(np.percentile(db, 20) + 6, np.percentile(db, 95) - 35)
    quiet = db < floor
    out, start = [], None
    for i, q in enumerate(quiet):
        if q and start is None:
            start = i
        elif not q and start is not None:
            if (i - start) * hop >= min_pause:
                out.append((start * hop, i * hop))
            start = None
    if start is not None and (len(quiet) - start) * hop >= min_pause:
        out.append((start * hop, len(quiet) * hop))
    return out


def windows(duration: float, cuts: list[float], pauses: list[tuple[float, float]],
            max_len: float, min_len: float = 20.0) -> list[list[float]]:
    """Split the timeline into windows no longer than `max_len`, preferring
    boundaries where a pause and a shot change meet, then pauses, then cuts."""
    candidates: list[tuple[float, int]] = [(t, 2) for t in cuts]
    for a, b in pauses:
        in_pause = [c for c in cuts if a - 0.5 <= c <= b + 0.5]
        candidates.append((in_pause[0], 0) if in_pause else ((a + b) / 2, 1))
    out, start = [], 0.0
    while duration - start > max_len:
        # (never leaving a last window too short to diarize)
        lo, hi = start + min_len, min(start + max_len, duration - min_len)
        inside = [(rank, -t, t) for t, rank in candidates if lo <= t <= hi]
        cut = min(inside)[2] if inside else hi
        out.append([round(start, 3), round(cut, 3)])
        start = cut
    out.append([round(start, 3), round(duration, 3)])
    return out


def scene_of(t: float, cuts: list[float]) -> int:
    return int(np.searchsorted(np.asarray(cuts), t, side="right"))


def run(job: Job) -> None:
    ing = job["ingest"]
    cuts: list[float] = []
    args = _shot_args(job)
    if ing["has_video"] and args is not None:
        found = wait_shots(job, args)
        if found is None:
            job.status("finding shot changes")
            found = shot_cuts(Path(args["source"]), args["threshold"], args["duration"])
        cuts = found
    pauses = speech_pauses(job.path("audio", "dialogue.wav"), float(job.cfg.get("ingest.scene_min_pause_s", 1.5)))
    win = windows(ing["duration"], cuts, pauses, float(job.cfg.get("stages.diarize.window_max_s", 120)))
    job.set("scenes", {"cuts": cuts, "pauses": [list(p) for p in pauses], "windows": win})
    job.status(f"{len(cuts)} shot changes, {len(win)} windows")
