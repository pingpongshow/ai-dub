"""The review screen's side of a job.

After the voice bank, a job can pause so the user can check what will keep the
original (songs, openings, credits) and who speaks each line, and change it
before anything is translated or voiced. The setting is per job, per show or in
config.yaml (review.mode): off, unsure (pause only when something needs a look)
or always.

Files, in the job's working folder under review/:
  decisions.json  what the user decided (regions, subtitles, line voices), and
                  "started" once they press Start dubbing
  media.json      whether the preview media is ready
  preview.mp4, voices.m4a, music.m4a, peaks.json, subs.en.vtt, subs.ja.vtt
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from . import lines as L
from . import media
from .align import ANIMAL_SOUND
from .job import Job, Paused, require_subtitles

MODES = ("off", "unsure", "always")
MEDIA = {"preview.mp4": "video/mp4", "voices.m4a": "audio/mp4", "music.m4a": "audio/mp4",
         "peaks.json": "application/json", "subs.en.vtt": "text/vtt", "subs.ja.vtt": "text/vtt"}
REGION_GAP_S = 3.0      # kept lines this close together are one region
FLAG_GAP_S = 15.0       # flags of one kind this close together are one thing to check
QUOTED_RUN = 3          # this many quoted subtitles in a row may be a song's lyrics
PEAK_S = 0.05
EDGE_S = 0.3            # a region edge this far inside a dialogue subtitle cuts through it
_building: set[str] = set()
_STARTED = time.time()
_lock = threading.Lock()


# Settings and files ------------------------------------------------------------------------
def mode(job) -> str:
    """off unless the job or its show asks for the stop: the owner found the pause before
    dubbing pointless and wanted films dubbed straight away. The English-subtitle check
    isn't part of it: run() asks about a film whose subtitles can't be the script whatever
    the mode (a film with no English subtitles at all waits before any work, in service)."""
    rules = ((job.profile.data.get("rules") or {}) if job.profile else {})
    for m in (job.options.get("review"), rules.get("review"), job.cfg.get("review.mode", "off")):
        if m in MODES:
            return m
    return "off"


def folder(work: Path) -> Path:
    d = work / "review"
    d.mkdir(parents=True, exist_ok=True)
    return d


def load_decisions(work: Path) -> dict:
    f = work / "review" / "decisions.json"
    return json.loads(f.read_text()) if f.exists() else {"regions": [], "cues": {}, "lines": {}, "locked": []}


TEXT_CHOICE = ("en", "tone", "remove", "keep")  # what a redo of lines writes into the decisions


def newest_words(work: Path, d: dict) -> dict:
    """The page's decisions, with the English (and tone, removed, kept) of a redo made since that
    page was opened. A page left open sends every line's choices as it knew them, which once put
    the English of the last redo back to what it was."""
    saved = load_decisions(work)
    if not saved.get("redone") or d.get("redone") == saved["redone"]:
        return d
    lines = {str(k): dict(v) for k, v in (d.get("lines") or {}).items() if isinstance(v, dict)}
    for k, mine in (saved.get("lines") or {}).items():
        theirs = lines.get(k, {})
        both = {**{x: v for x, v in theirs.items() if x not in TEXT_CHOICE}, **{x: mine[x] for x in TEXT_CHOICE if x in mine}}
        if both:
            lines[k] = both
    return {**d, "lines": lines}


# The Redo list -------------------------------------------------------------------------------
# Lines to voice again, with the English typed for them, until Redo is pressed. Kept with the job:
# it was only in the open page, so a reload (or an update of Ai Dub) lost everything typed since
# the last Redo, and the same lines were typed again and again.
REDO = "redo.json"
REDO_CHOICE = ("en", "character", "tone", "remove", "keep", "other_voice", "typed")
_redo_lock = threading.Lock()


def load_redo(work: Path) -> dict[str, dict]:
    try:
        d = json.loads((work / "review" / REDO).read_text())
    except (OSError, ValueError):
        return {}
    return {str(k): v for k, v in d.items() if isinstance(v, dict)} if isinstance(d, dict) else {}


def change_redo(work: Path, changes: dict) -> dict[str, dict]:
    """Put lines on the Redo list, or take them off ({id: None}). Only what changed is sent, so
    two open pages don't undo each other's."""
    with _redo_lock:
        now = load_redo(work)
        for k, v in changes.items():
            k = str(int(k))
            if isinstance(v, dict):
                now[k] = {x: v[x] for x in REDO_CHOICE if x in v}
            else:
                now.pop(k, None)
        f = folder(work) / REDO
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(now, ensure_ascii=False, indent=1))
        tmp.replace(f)
        return now


def with_redo(work: Path, d: dict) -> tuple[dict, list[str]]:
    """The decisions with what the Redo list says of its lines, for a redub of the whole film, and
    the lines taken from it. (A line only to be voiced again has nothing to add: it stays listed.)"""
    pending = load_redo(work)
    if not pending:
        return d, []
    locks = load_decisions(work).get("locked") or []
    f = work / "lines.json"
    shut = {str(ln.id) for ln in L.load(f) if is_locked(ln, locks)} if locks and f.exists() else set()
    lines, used = {str(k): dict(v) for k, v in (d.get("lines") or {}).items()}, []
    for k, ch in pending.items():
        new = {x: ch[x] for x in (*TEXT_CHOICE, "character") if ch.get(x)}
        if k in shut or not new:
            continue
        mine = lines.setdefault(k, {})
        if any(x in new for x in ("en", "remove", "keep")):
            for x in ("en", "remove", "keep"):
                mine.pop(x, None)
        mine.update(new)
        used.append(k)
    return {**d, "lines": lines}, used


def save_decisions(work: Path, d: dict) -> None:
    """`locked` (the sections marked reviewed), `reused` (the choices carried over from an earlier
    review of the file) and `redone` (when lines were last redone) are kept as they were unless
    `d` has its own."""
    before = load_decisions(work)
    locks = d["locked"] if "locked" in d else before.get("locked", [])
    reused = d["reused"] if "reused" in d else before.get("reused")
    clean = {"regions": [r for r in d.get("regions", []) if isinstance(r, dict) and float(r.get("end", 0)) > float(r.get("start", 0))],
             "cues": {str(k): v for k, v in (d.get("cues") or {}).items() if v in ("keep", "dub")},
             "lines": {str(k): v for k, v in (d.get("lines") or {}).items() if isinstance(v, dict)},
             "locked": clean_locks(locks), "started": bool(d.get("started")), "saved": time.time()}
    if isinstance(reused, dict) and reused:
        clean["reused"] = reused
    if before.get("redone") or d.get("redone"):
        clean["redone"] = max(float(before.get("redone") or 0), float(d.get("redone") or 0))
    f = folder(work) / "decisions.json"
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(clean, ensure_ascii=False, indent=1))
    tmp.replace(f)


# Reviewed sections ---------------------------------------------------------------------------
# A stretch you marked reviewed is locked: the page changes nothing in it, a line in it isn't
# voiced again, and a redub keeps its lines (English, voice and takes) as the dub had them.
LOCKED_LINES = "locked-lines.json"
LOCKED_TAKES = "locked"


def clean_locks(locks) -> list[dict]:
    out = []
    for x in locks or []:
        try:
            a, b = round(float(x["start"]), 2), round(float(x["end"]), 2)
        except (KeyError, TypeError, ValueError):
            continue
        if b - a >= 0.5:
            out.append({"start": a, "end": b, "at": float(x.get("at") or time.time())})
    return sorted(out, key=lambda x: x["start"])


def is_locked(ln: L.Line, locks: list[dict]) -> bool:
    """A line belongs to the section its middle is in."""
    mid = (ln.start + ln.end) / 2
    return any(x["start"] <= mid <= x["end"] for x in locks)


def keep_locked(work: Path) -> int:
    """Before a redub: the reviewed sections' lines as the dub has them, and their takes,
    set aside where the reset leaves them. Returns how many lines."""
    d = folder(work)
    if not (work / "lines").is_dir() and (d / LOCKED_TAKES).is_dir() and (d / LOCKED_LINES).exists():
        return len(L.load(d / LOCKED_LINES))  # already set aside by a try that stopped: keep it
    shutil.rmtree(d / LOCKED_TAKES, ignore_errors=True)
    (d / LOCKED_LINES).unlink(missing_ok=True)
    locks = load_decisions(work).get("locked") or []
    if not locks or not (work / "lines.json").exists():
        return 0
    keep = [ln for ln in L.load(work / "lines.json") if is_locked(ln, locks)]
    for ln in keep:
        src = work / "lines" / f"{ln.id:05d}"
        if src.is_dir():
            shutil.copytree(src, d / LOCKED_TAKES / src.name)
    L.save(keep, d / LOCKED_LINES)
    return len(keep)


def locked_part(work: Path, lines: list[L.Line]) -> tuple[list[L.Line], list[L.Line]]:
    """The translated lines outside the reviewed sections, and the dub's own lines inside
    them (with their takes back in place). Without a set-aside dub, nothing is locked."""
    f = work / "review" / LOCKED_LINES
    if not f.exists():
        return lines, []
    kept = L.load(f)
    locks = load_decisions(work).get("locked") or []
    for ln in kept:
        src = work / "review" / LOCKED_TAKES / f"{ln.id:05d}"
        dst = work / "lines" / src.name
        if src.is_dir() and not dst.exists():
            shutil.copytree(src, dst)
    return [ln for ln in lines if not is_locked(ln, locks)], kept


def join_locked(free: list[L.Line], kept: list[L.Line]) -> list[L.Line]:
    """Both together in time order. A new line carrying a kept line's id (a split line gets
    the next free number) is numbered again: ids name the take folders."""
    ids = {ln.id for ln in kept}
    nxt = max([ln.id for ln in free + kept], default=0) + 1
    for ln in free:
        if ln.id in ids:
            ln.id, nxt = nxt, nxt + 1
    return sorted(free + kept, key=lambda l: (l.start, l.id))


def media_status(work: Path) -> dict:
    f = work / "review" / "media.json"
    here = str(work) in _building  # asked before the file is read: a build ending in between says "ready" there
    st = json.loads(f.read_text()) if f.exists() else {"state": "missing"}
    since = st.get("updated", 0)
    if st.get("state") == "building" and not here and (since < _STARTED or time.time() - since > 900):
        st = {"state": "missing"}  # a build cut short by a restart: made again when the page asks
    return st


def _set_media(work: Path, **st) -> None:
    f = folder(work) / "media.json"
    f.write_text(json.dumps({**st, "updated": time.time()}))


# The pipeline step ----------------------------------------------------------------------------
BASE = "base-lines.json"   # the lines as they reached the review, before any decision was applied
KEPT = "kept.json"         # what the working folder held then: kept after the dub, for a redub


def snapshot(work: Path) -> None:
    """Remember the lines and the working files as they reach the review, once, so a
    finished dub can be reviewed and dubbed again from here without redoing the analysis."""
    d = folder(work)
    if (d / BASE).exists():
        return
    shutil.copyfile(work / "lines.json", d / BASE)
    (d / KEPT).write_text(json.dumps(sorted(p.name for p in work.iterdir() if p.name not in ("review", "verify"))))


def kept_names(work: Path) -> set[str] | None:
    f = work / "review" / KEPT
    return set(json.loads(f.read_text())) if f.exists() else None


def can_redub(work: Path) -> bool:
    return (work / "review" / BASE).exists() and (work / "review" / KEPT).exists() and (work / "state.json").exists()


def reset_for_redub(work: Path, live: Path) -> None:
    """Back to the moment the job reached the review: the lines as they were, everything
    made after it deleted, the analysis kept. The original is back at `live` by now."""
    from .pipeline import STEP_NAMES
    keep = kept_names(work) or set()
    for p in work.iterdir():
        if p.name not in keep and p.name != "review":
            shutil.rmtree(p, ignore_errors=True) if p.is_dir() else p.unlink(missing_ok=True)
    shutil.copyfile(work / "review" / BASE, work / "lines.json")
    f = work / "state.json"
    st = json.loads(f.read_text())
    st["done"] = [s for s in st.get("done", []) if s in STEP_NAMES[:STEP_NAMES.index("review")]]
    data = st.setdefault("data", {})
    for k in ("deliver_swap", "delivered", KEPT_DUB):
        data.pop(k, None)
    if data.get("ingest"):
        data["ingest"]["source"] = str(live)
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(st, ensure_ascii=False))
    tmp.replace(f)


def run(job: Job) -> None:
    """The subtitle gate first, in every review mode: with review off (the default) a film
    whose English subtitles don't follow the speech still stops here and asks whether to
    dub from the speech (service.allow_speech) rather than dubbing it unasked."""
    from . import translate
    trusted, why = translate.subtitles_trusted(job)
    if not trusted:
        require_subtitles(job, f"The English subtitles aren't reliable enough to be the script: {why}")
    snapshot(job.work)
    lines = L.load(job.path("lines.json"))
    d = load_decisions(job.work)
    if d.get("started"):
        n = apply(job, lines, d)
        kept = carry_over(job, lines, d)
        L.save(lines, job.path("lines.json"))
        job.qc["review"] = {"changes": n, "mode": mode(job), **({"kept_from_last_dub": len(kept)} if kept else {})}
        job.status(f"applied your review ({n} lines changed)"
                   + (f"; {len(kept)} lines keep their English and takes from the last dub" if kept else ""))
        return
    reused = reuse_earlier(job, lines)
    if reused:
        d = load_decisions(job.work)
    flags = needs_look(job, lines)
    m = mode(job)
    job.qc["review"] = {"flags": len(flags), "mode": m, **({"reused": reused} if reused else {})}
    if m == "always" or (m == "unsure" and flags):
        job.status("preparing the review screen")
        if draft_english(job, lines):
            flags = needs_look(job, lines)  # now with the drafts' doubts
            job.qc["review"]["flags"] = len(flags)
        build_media(job.work, job.state["data"], job.status)
        raise Paused(f"waiting for review: {len(flags)} to check" if flags else "waiting for review")
    if reused:  # no stop for review, but what you decided last time still holds
        n = apply(job, lines, d)
        save_decisions(job.work, {**d, "started": True})
        L.save(lines, job.path("lines.json"))
        job.status(f"applied {reused} choices from your earlier review of this file ({n} lines changed)")
        return
    job.status(f"no review needed ({len(flags)} to check, review {m})")


def draft_english(job: Job, lines: list[L.Line]) -> int:
    """With no English subtitles the review would show only the original language: a first
    translation goes under each line (the one voiced comes after the review)."""
    from . import translate
    if job["subtitles"].get("english") or any(l.english_ref for l in lines) or any(l.en_draft for l in lines) \
            or not job.cfg.get("review.draft_english", True):
        return 0
    try:
        n = translate.draft(job, lines)
    except Exception as exc:  # the review still opens, without it
        job.log(f"no draft English for the review: {exc}")
        return 0
    L.save(lines, job.path("lines.json"))
    shutil.copyfile(job.path("lines.json"), folder(job.work) / BASE)
    return n


# Choices from an earlier review of the same file --------------------------------------------------
REUSE_OVERLAP = 0.5     # an earlier line is this line when they share this much of the longer one ...
REUSE_TEXT = 0.6        # ... and say much the same (a re-run hears a word or two differently)
LINE_CHOICE = ("character", "en", "gender", "keep", "other_voice", "remove", "tone")


def _similar(a: str, b: str) -> bool:
    from difflib import SequenceMatcher
    a, b = re.sub(r"\s+", "", a or ""), re.sub(r"\s+", "", b or "")
    if not a or not b:
        return a == b
    return a == b or SequenceMatcher(None, a, b).ratio() >= REUSE_TEXT


def match_line(row: dict, lines: list[L.Line]) -> L.Line | None:
    """The line of this run that an earlier run's line ({start, end, source_text}) became."""
    best, most = None, 0.0
    a, b = float(row.get("start", 0)), float(row.get("end", 0))
    for ln in lines:
        share = max(0.0, min(ln.end, b) - max(ln.start, a)) / max(ln.duration, b - a, 1e-3)
        if share > most:
            best, most = ln, share
    if best is None or most < REUSE_OVERLAP or not _similar(best.source_text, str(row.get("source_text") or "")):
        return None
    return best


def _carried_choice(prof, choice: dict) -> dict:
    """An earlier line choice as this job can use it: "new:Aiko" made Aiko then, so she is
    chosen by name now (not made twice); a merged speaker is who they were merged into."""
    mine = {k: v for k, v in (choice or {}).items() if k in LINE_CHOICE and v}
    who = str(mine.get("character", ""))
    if who.startswith("new:") and prof:
        mine["character"] = prof.by_name(who[4:]) or who
    elif who and who != "own" and prof:
        cid = prof.current(who)
        if cid in prof.characters:
            mine["character"] = cid
        else:
            mine.pop("character")
    return mine


def reuse_earlier(job, lines: list[L.Line]) -> int:
    """A new job of a file reviewed before starts from that review (kept by aidub.corrections
    when the dub finished): the songs kept, the subtitles chosen and the speakers given, so
    the check page's Redo doesn't ask every question again. Regions and subtitles carry over
    by time (the same file); a line's speaker and English go to the line now at the same time
    saying much the same. Returns how many choices were carried over (0: none, or the job
    has decisions of its own already)."""
    from . import corrections
    if (job.work / "review" / "decisions.json").exists() or not job.cfg.get("review.reuse_earlier", True):
        return 0
    duration = float((job.get("ingest") or {}).get("duration", 0) or 0)
    saved = corrections.latest_for(job.cfg.appdata, job.src.name, duration)
    if not saved:
        return 0
    old = saved.get("decisions") or {}
    ai = {r["id"] for r in regions(lines, duration)}
    regs = []
    for r in old.get("regions") or []:
        if isinstance(r, dict):
            r = dict(r)
            if r.get("source") == "ai" and r.get("id") not in ai:
                r["source"] = "user"  # Ai Dub didn't find it this time: it stays, as your mark
            regs.append(r)
    keys = {cue_key(q) for q in _english_cues(job)}
    cues = {k: v for k, v in (old.get("cues") or {}).items() if k in keys}
    rows: dict[str, list[dict]] = {}
    for part in ("automatic", "final"):  # (line ids of the review before the dub, or of the finished dub)
        for row in saved.get(part) or []:
            rows.setdefault(str(row.get("id")), []).append(row)
    chosen: dict[str, dict] = {}
    for lid, choice in (old.get("lines") or {}).items():
        mine = _carried_choice(job.profile, choice)
        if not mine:
            continue
        for row in rows.get(str(lid), []):
            ln = match_line(row, lines)
            if ln is not None and str(ln.id) not in chosen:
                chosen[str(ln.id)] = mine
                break
    n = sum(1 for r in regs if r.get("source") != "hidden") + len(cues) + len(chosen)
    if not n:
        return 0
    save_decisions(job.work, {"regions": regs, "cues": cues, "lines": chosen, "locked": [], "reused": {
        "job": saved.get("job"), "count": n, "at": time.time(), "regions": [r.get("id") for r in regs],
        "cues": sorted(cues), "lines": sorted(chosen, key=int)}})
    job.log(f"{n} choices from the review of job {saved.get('job')} (same file) carried over")
    return n


# What a redub keeps from the dub before it ------------------------------------------------------------
# A redub with a few changes once translated, voiced and checked every line again (2-4 hours).
# Now a line nothing changed keeps its English and takes: same times and words, still speech,
# the same speaker and voice, no new English of yours, outside every region or subtitle whose
# choice changed, and not in a reviewed section (those are kept by keep_locked already).
PREV_LINES = "prev-lines.json"
PREV_TAKES = "prev_lines"
PREV_DECISIONS = "prev-decisions.json"
KEPT_DUB = "kept_from_last_dub"
CARRIED = ("en", "en_short", "take", "take_scores", "fit", "voice", "voice_note", "check_note", "fallback")


def keep_last_dub(work: Path, applied: dict | None) -> int:
    """Before a redub: the dub's voiced lines and their takes set aside where the reset leaves
    them, with the review choices that dub was made with (`applied`). Returns how many lines."""
    d = folder(work)
    if not (work / "lines").is_dir() and (d / PREV_TAKES).is_dir() and (d / PREV_LINES).exists():
        return len(L.load(d / PREV_LINES))  # already set aside by a try that stopped: keep it
    shutil.rmtree(d / PREV_TAKES, ignore_errors=True)
    for name in (PREV_LINES, PREV_DECISIONS):
        (d / name).unlink(missing_ok=True)
    if not (work / "lines.json").exists() or not (work / "lines").is_dir():
        return 0
    voiced = [ln for ln in L.load(work / "lines.json") if ln.kind == L.SPEECH and ln.en and ln.take and not ln.fallback]
    if not voiced:
        return 0
    shutil.move(str(work / "lines"), str(d / PREV_TAKES))
    L.save(voiced, d / PREV_LINES)
    applied = applied or {}
    (d / PREV_DECISIONS).write_text(json.dumps({"regions": applied.get("regions") or [], "cues": applied.get("cues") or {},
                                                "lines": applied.get("lines") or {}}, ensure_ascii=False))
    return len(voiced)


def _region_key(r: dict) -> tuple:
    return (round(float(r.get("start", 0)), 2), round(float(r.get("end", 0)), 2), r.get("action", "keep"), r.get("kind", ""))


def changed_spans(old: dict, new: dict, cue_span) -> list[tuple[float, float]]:
    """Where two sets of review choices differ: regions added, removed or moved, and subtitles
    whose keep or dub changed. `cue_span(key)` gives a subtitle's (start, end)."""
    a = {_region_key(r): r for r in old.get("regions") or [] if isinstance(r, dict)}
    b = {_region_key(r): r for r in new.get("regions") or [] if isinstance(r, dict)}
    out = [(float(r["start"]), float(r["end"])) for k, r in {**a, **b}.items() if (k in a) != (k in b)]
    oc, nc = old.get("cues") or {}, new.get("cues") or {}
    out += [cue_span(k) for k in set(oc) | set(nc) if oc.get(k) != nc.get(k)]
    return out


def _choice(d: dict, lid: int) -> dict:
    c = (d.get("lines") or {}).get(str(lid)) or {}
    return {k: c.get(k) for k in LINE_CHOICE if c.get(k)}


def untouched(ln: L.Line, old: dict, new: dict, spans: list[tuple[float, float]], locks: list[dict]) -> bool:
    """Nothing about this line differs between the choices the dub was made with and the new ones."""
    return (not is_locked(ln, locks) and _choice(old, ln.id) == _choice(new, ln.id)
            and not any(_overlap(ln, a, b) > 0.2 for a, b in spans))


def _same_voice(ln: L.Line, p: L.Line, house: bool) -> bool:
    # (A line whose own clip came out unclear was voiced from the voice bank: it starts from its
    # own clip again here, and would end the same way.)
    if ln.voice_at != p.voice_at:
        return False
    return house or ln.voice == p.voice or (not ln.voice and p.voice_note.startswith("voice bank (its own clip"))


def _cue_spans(job) -> dict[str, tuple[float, float]]:
    return {cue_key(q): (q.start, q.end) for q in _english_cues(job)}


def _cue_span(cues: dict):
    def span(k: str) -> tuple[float, float]:
        if k in cues:
            return cues[k]
        try:
            return float(k), float(k) + 1.0
        except ValueError:
            return 0.0, 0.0
    return span


def carry_over(job, lines: list[L.Line], d: dict) -> set[int]:
    """After a redub's choices are applied: each line nothing changed gets its English and its
    takes back from the dub before (en_from "kept"), listed in the job's state for the steps
    after (kept_from_last_dub). The rest of what was set aside goes."""
    rv = job.work / "review"
    f = rv / PREV_LINES
    if not f.exists():
        job.state["data"].pop(KEPT_DUB, None)
        return set()
    prev = {ln.id: ln for ln in L.load(f)}
    old = json.loads((rv / PREV_DECISIONS).read_text()) if (rv / PREV_DECISIONS).exists() else {}
    spans = changed_spans(old, d, _cue_span(_cue_spans(job)))
    locks = d.get("locked") or []
    try:
        from . import house
        in_house = house.mode(job) == "house"
    except Exception:
        in_house = False
    kept: set[int] = set()
    for ln in lines:
        p = prev.get(ln.id)
        if (p is None or ln.kind != L.SPEECH or round(ln.start, 2) != round(p.start, 2) or round(ln.end, 2) != round(p.end, 2)
                or ln.source_text != p.source_text or ln.character != p.character or not _same_voice(ln, p, in_house)
                or not untouched(ln, old, d, spans, locks)):
            continue
        src = rv / PREV_TAKES / f"{ln.id:05d}"
        if not src.is_dir():
            continue
        dst = job.work / "lines" / src.name
        shutil.rmtree(dst, ignore_errors=True)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src), str(dst))
        for k in CARRIED:
            setattr(ln, k, json.loads(json.dumps(getattr(p, k))))
        ln.en_from = "kept"
        kept.add(ln.id)
    shutil.rmtree(rv / PREV_TAKES, ignore_errors=True)
    f.unlink(missing_ok=True)
    (rv / PREV_DECISIONS).unlink(missing_ok=True)
    job.set(KEPT_DUB, sorted(kept))
    job.log(f"redub: {len(kept)} of {len(prev)} voiced lines keep their English and takes; the rest are made again")
    return kept


def kept_from_last_dub(job) -> set[int]:
    """The lines a redub keeps as the dub before had them (English, takes, check scores): the
    translate step leaves them alone (no new English, not joined or split), voicing and
    checking skip them."""
    return {int(x) for x in (job.get(KEPT_DUB) or [])}


def redub_plan(cfg, row: dict, prof, decisions: dict) -> dict:
    """How many spoken lines a redub with these choices voices again and how many keep their
    takes, for the review page to say before you press it. (Before the choices are applied:
    a speaker merge can add a few.)"""
    work = cfg.work / f"job-{row['id']}"
    if not (work / "lines.json").exists():
        return {"again": 0, "kept": 0, "locked": 0}
    lines = L.load(work / "lines.json")
    job = Job(cfg, row["id"], Path(row["path"]), prof, row.get("options") or {})
    old = (row.get("record") or {}).get("review_decisions") or {}
    spans = changed_spans(old, decisions, _cue_span(_cue_spans(job)))
    locks = load_decisions(work).get("locked") or []
    speech = [ln for ln in lines if ln.kind == L.SPEECH]
    locked = sum(1 for ln in speech if is_locked(ln, locks))
    kept = sum(1 for ln in speech if ln.en and ln.take and not ln.fallback and untouched(ln, old, decisions, spans, locks)
               and (work / "lines" / f"{ln.id:05d}").is_dir())
    return {"again": len(speech) - kept - locked, "kept": kept, "locked": locked}


# What needs a look ---------------------------------------------------------------------------
def _english_cues(job) -> list:
    from .subtitles.step import load_chosen
    try:
        return load_chosen(job, "english")
    except Exception:
        return []


def needs_look(job, lines: list[L.Line]) -> list[dict]:
    """Decisions Ai Dub was unsure of, in time order."""
    from . import align, translate
    from .pitch import Pitch
    from .subtitles.model import DIALOGUE
    out: list[dict] = []
    cues = _english_cues(job)
    talk = [q for q in cues if q.kind == DIALOGUE and q.text.strip()]
    duration = float((job.get("ingest") or {}).get("duration", 0) or 0)
    p = Pitch.load(job) if job.get("pitch") else None
    lang = (job.get("subtitles") or {}).get("source_language", "")

    def add(kind, ln_or_t, title, detail, ids=()):
        t0, t1 = (ln_or_t.start, ln_or_t.end) if isinstance(ln_or_t, L.Line) else ln_or_t
        out.append({"kind": kind, "start": round(t0, 2), "end": round(t1, 2), "title": title, "detail": detail,
                    "lines": list(ids)})

    for ln in lines:
        if align.sung_candidate(ln) and not (p is not None and align.clearly_spoken(ln, p)) \
                and not translate.quoted_lyric(ln, cues) and not (p is not None and align.sure_sung(ln, p, lang)):
            add("lyrics", ln, "Sounds sung, with a subtitle",
                f"Held notes over music ({ln.sung:.2f}). The lyrics check decides unless you choose.", [ln.id])
        elif ln.kind == L.SONG and ln.kept_why.startswith("held notes") and 180 < ln.start < duration - 180:
            add("song", ln, "Kept as singing, with no subtitle",
                f"{ln.kept_why[:1].upper()}{ln.kept_why[1:]}. Nothing to read, so the sound alone decided.", [ln.id])
        if ln.voice_note == "moved by pitch":
            add("voice", ln, "Moved to another voice", "Pitch put this short line far from its speaker's usual voice.",
                [ln.id])
        if ln.kind == L.SPEECH and ln.en_doubt and ln.decided != "keep":
            add("heard", ln, "Draft English may be wrong",
                f"“{ln.source_text[:40]}” → “{ln.en_draft[:60]}”: {ln.en_doubt}. "
                "Keep it as the original, or let it be dubbed (it is translated again after the review).", [ln.id])
    borrowed: dict[str, L.Line] = {}
    for ln in lines:
        if ln.kind == L.SPEECH and (ln.voice_note.startswith("voice of") or ln.voice_note.startswith("generic voice")):
            borrowed.setdefault(ln.character, ln)
    near = job.get("voice_suggestions") or {}
    for ln in borrowed.values():
        like = [n for _, n, _ in near.get(ln.character, [])]
        add("voice", ln, "Dubbed with a borrowed voice",
            f"Too little of this speaker to clone: {ln.voice_note}. Speaker detection is least sure of voices this small; "
            + (f"by sound they're most like {', '.join(like)}. " if like else "")
            + "If you know who it is, give the lines to them.",
            [x.id for x in lines if x.character == ln.character
             and (x.voice_note.startswith("voice of") or x.voice_note.startswith("generic voice"))])
    by_id = {ln.id: ln for ln in lines}
    for m in job.get("mixed_characters") or []:
        mine = [by_id[i] for i in m.get("lines", []) if i in by_id]
        if mine:
            add("voice", mine[0], f"{m['name']} may be more than one person",
                f"{len(mine)} of {m['name']}'s lines sound like someone other than the voice of their other "
                f"{m['main_lines']}. Give them to the right speaker, or a new one.", [ln.id for ln in mine])
    for r in regions(lines, duration):
        for q in talk:
            for edge in (r["start"], r["end"]):
                if q.start + EDGE_S < edge < q.end - EDGE_S:
                    add("edge", (q.start, q.end), "A kept region cuts through a subtitle",
                        f"“{q.text[:60]}” is partly inside a {r['kind']}.", [])
    # Lyrics subtitled in quotation marks (a song sung on screen): flagged, never kept by this alone,
    # since quotes also mark titles and quoted speech.
    run: list = []
    for q in talk + [None]:
        quoted = q is not None and translate.QUOTED.match(q.text or "") is not None
        if quoted and (not run or q.start - run[-1].end <= FLAG_GAP_S):
            run.append(q)
            continue
        if len(run) >= QUOTED_RUN:
            ls = [ln for ln in lines if ln.kind == L.SPEECH and any(_overlap(ln, x.start, x.end) > 0.3 for x in run)]
            if ls:
                add("quoted", (run[0].start, run[-1].end), "Subtitles in quotation marks: maybe a song",
                    f"{len(run)} subtitles in a row are quoted, as lyrics often are. They will be dubbed unless you "
                    "keep them.", [ln.id for ln in ls])
        run = [q] if quoted else []
    sub = (job.get("subtitles") or {}).get("english")
    tried = [c for c in (job.get("subtitles") or {}).get("candidates", []) if c.get("language") == "en"]
    said_ok = getattr(job, "options", {}).get("speech_ok")  # asked already, before dubbing started
    if not sub and tried and lines and not said_ok:
        best = max((c.get("score", {}).get("total", 0) for c in tried), default=0)
        add("subtitles", (0.0, min(5.0, duration or 5.0)), "English subtitles weren't good enough to use",
            f"{len(tried)} English subtitle track{'s' if len(tried) != 1 else ''} found, the best scoring {best:.2f}. "
            "The episode would be translated from the speech instead.", [])
    if sub and lines:
        try:
            ok, why = translate.subtitles_trusted(job)
        except Exception:
            ok, why = True, ""
        if not ok and said_ok:
            pass
        elif not ok:
            add("subtitles", (0.0, min(5.0, duration or 5.0)), "English subtitles won't be the script",
                f"{why}. The episode would be translated from the speech instead.", [])
        elif talk:
            # Speech no subtitle covers: translated from what was heard, so worth a listen
            # (a sound like "Ah!" keeps the original and isn't flagged).
            speech = [ln for ln in lines if ln.kind == L.SPEECH and ln.decided != "keep"]
            under = translate.covered_ids(speech, talk)
            for ln in speech:
                if ln.id not in under and not translate.short_reaction(ln, lang):
                    add("nosub", ln, "Speech with no subtitle",
                        f"“{ln.source_text[:40]}” has no English subtitle, so it will be translated from what was "
                        "heard. Listen to check it is speech worth dubbing.", [ln.id])
    out.sort(key=lambda f: f["start"])
    # One thing to check per stretch: ten lines of one unsubtitled song are one flag.
    merged: list[dict] = []
    for f in out:
        last = merged[-1] if merged else None
        if last and last["kind"] == f["kind"] and f["kind"] in ("song", "lyrics", "voice", "edge", "nosub", "heard") \
                and last["title"] == f["title"] and f["start"] - last["end"] <= FLAG_GAP_S:
            last["end"] = max(last["end"], f["end"])
            last["lines"] = sorted(set(last["lines"]) | set(f["lines"]))
            n = len(last["lines"])
            last["detail"] = f["detail"] if n <= 1 else (f"{n} lines, {_t(last['start'])}–{_t(last['end'])}. "
                                                          + re.sub(r" \([0-9.]+\)", "", f["detail"]))
        else:
            merged.append(dict(f))
    return merged


def _t(t: float) -> str:
    return f"{int(t // 60)}:{int(t % 60):02d}"


# Regions ---------------------------------------------------------------------------------------
def regions(lines: list[L.Line], duration: float) -> list[dict]:
    """What keeps the original, as spans of kept lines with their reasons."""
    kept = sorted((ln for ln in lines if ln.kind == L.SONG), key=lambda l: l.start)
    spans: list[list[L.Line]] = []
    for ln in kept:
        if spans and ln.start - max(x.end for x in spans[-1]) <= REGION_GAP_S:
            spans[-1].append(ln)
        else:
            spans.append([ln])
    out = []
    for group in spans:
        a, b = group[0].start, max(x.end for x in group)
        why = Counter(re.sub(r" \([0-9.]+\)", "", x.kept_why or "song") for x in group)
        text = " ".join(why)
        kind = ("opening" if a < 0.2 * duration and ("opening" in text or "credits" in text or "shared" in text
                                                    or "show rule" in text)
                else "ending" if b > 0.8 * duration and ("credits" in text or "shared" in text or "show rule" in text)
                else "song")
        out.append({"id": f"ai-{a:.1f}", "start": round(a, 2), "end": round(b, 2), "kind": kind, "source": "ai",
                    "reasons": [f"{w} ({n} line{'s' if n > 1 else ''})" for w, n in why.most_common(4)],
                    "lines": [x.id for x in group]})
    return out


# Applying the user's decisions -------------------------------------------------------------------
def _overlap(ln: L.Line, a: float, b: float) -> float:
    return max(0.0, min(ln.end, b) - max(ln.start, a)) / max(ln.duration, 1e-3)


DUBBABLE = {L.SONG, L.WORDLESS, L.BACKGROUND, L.CROWD}


# A subtitle no line carries (recognition heard nothing there) has nothing to dub, so the page
# shows a line for it that becomes a real one once it has English. Its id comes from the
# subtitle's time, the same in every run, and is far above any line's own.
CUE_LINE = 10_000_000
CUE_LINE_SHARE = 0.3  # a line sharing this much of the shorter of the two is under the subtitle


def cue_line_id(q) -> int:
    return CUE_LINE + int(round(q.start * 100))


def _under(ln: L.Line, q) -> bool:
    return min(ln.end, q.end) - max(ln.start, q.start) > CUE_LINE_SHARE * max(0.01, min(ln.duration, q.end - q.start))


def lineless(cues: list, lines: list[L.Line]) -> list:
    """The spoken subtitles with no line under them."""
    from .subtitles.model import DIALOGUE
    return [q for q in cues if q.kind == DIALOGUE and (q.text or "").strip() and q.end - q.start >= 0.2
            and not any(_under(ln, q) for ln in lines)]


def line_for_cue(q, lines: list[L.Line]) -> L.Line:
    """A line for a subtitle without one: over its time, up to the spoken lines either side, by
    whoever speaks nearest to it until you choose someone else."""
    said = [ln for ln in lines if ln.kind == L.SPEECH]
    a = max([q.start] + [ln.end for ln in said if ln.start < q.start < ln.end])
    b = min([q.end] + [ln.start for ln in said if a < ln.start < q.end])
    near = min((ln for ln in said if ln.character), key=lambda ln: max(ln.start - b, a - ln.end), default=None)
    return L.Line(id=cue_line_id(q), start=round(a, 3), end=round(max(b, a + 0.2), 3), kind=L.BACKGROUND,
                  text_origin="subtitle-en:review", english_ref=q.text,
                  character=near.character if near else "", speaker=near.speaker if near else "",
                  scene=near.scene if near else 0, loudness_db=near.loudness_db if near else -30.0)


def add_cue_lines(job, lines: list[L.Line], wanted: dict[int, str]) -> list[L.Line]:
    """Lines for the subtitles in `wanted` ({id: English}) that have none yet, added in place."""
    if not wanted:
        return []
    have = {ln.id for ln in lines}
    new = []
    for q in _english_cues(job):
        i = cue_line_id(q)
        if i in wanted and i not in have:
            ln = line_for_cue(q, lines)
            ln.en, ln.en_from = wanted[i], "user"
            new.append(ln)
            have.add(i)
    lines.extend(new)
    lines.sort(key=lambda x: (x.start, x.id))
    return new


def apply(job, lines: list[L.Line], d: dict | None = None) -> int:
    """Put the review's decisions into the lines (before translation). Returns how many
    lines changed. What each line was before is kept in the job record (qc
    review_changes), to tune the automatic decisions from the user's corrections."""
    from . import recurring
    d = d if d is not None else load_decisions(job.work)
    prof = job.profile
    changed: set[int] = set()
    # Subtitles no line carries that you gave English, or said to dub: each gets its line.
    cues_now = {cue_key(q): q for q in _english_cues(job)}
    wanted = {i: en for i, en in user_english(d).items() if i >= CUE_LINE}
    bare = {cue_key(q) for q in lineless(list(cues_now.values()), lines)}
    for key, action in (d.get("cues") or {}).items():
        if action == "dub" and key in bare:
            i = cue_line_id(cues_now[key])
            choice = d.setdefault("lines", {}).setdefault(str(i), {})
            if not choice.get("remove") and not choice.get("keep"):
                wanted.setdefault(i, choice.setdefault("en", cues_now[key].text))
    added = add_cue_lines(job, lines, wanted)
    if added:
        save_decisions(job.work, d)  # (the translate step reads their English from there)
    before = {ln.id: (ln.kind, ln.kept_why, ln.character, ln.sung, ln.music_db, ln.english_ref, ln.source_text)
              for ln in lines}
    for ln in lines:  # speakers merged on the review screen
        if ln.character and prof and ln.character not in prof.characters:
            ln.character = prof.current(ln.character)
    for r in d.get("regions", []):
        a, b, action = float(r["start"]), float(r["end"]), r.get("action", "keep")
        for ln in lines:
            if _overlap(ln, a, b) < 0.5:
                continue
            if action == "keep" and ln.kind != L.SONG:
                ln.kind, ln.kept_why, ln.decided = L.SONG, KEPT_BY_YOU, "keep"
                changed.add(ln.id)
            elif action == "dub" and ln.kind in DUBBABLE and ln.kept_why != ANIMAL_SOUND:
                ln.kind, ln.kept_why, ln.decided, ln.fallback = L.SPEECH, "", "dub", ""
                changed.add(ln.id)
            elif action == "dub" and ln.kind == L.SPEECH and ln.decided != "dub":
                ln.decided = "dub"  # a short line with no subtitle is dubbed, not kept as a sound
                changed.add(ln.id)
        if action == "keep" and r.get("show_rule") and r.get("kind") in ("opening", "ending", "song") and prof:
            try:
                recurring.save_rule(job, a, b, r["kind"], r.get("label", ""))
            except Exception as exc:
                job.log(f"show rule not saved: {exc}")
    by_key = {cue_key(q): q for q in _english_cues(job)}
    for key, action in (d.get("cues") or {}).items():
        q = by_key.get(key)
        if not q:
            continue
        for ln in lines:
            if _overlap(ln, q.start, q.end) < 0.3:
                continue
            if action == "keep" and ln.kind != L.SONG:
                ln.kind, ln.kept_why, ln.decided = L.SONG, KEPT_BY_YOU, "keep"
                changed.add(ln.id)
            elif action == "dub" and ln.kind in DUBBABLE and ln.kept_why != ANIMAL_SOUND:
                ln.kind, ln.kept_why, ln.decided, ln.fallback = L.SPEECH, "", "dub", ""
                changed.add(ln.id)
            elif action == "dub" and ln.kind == L.SPEECH and ln.decided != "dub":
                ln.decided = "dub"  # a short line with no subtitle is dubbed, not kept as a sound
                changed.add(ln.id)
    for ln in added:
        ln.kind, ln.decided = L.SPEECH, "dub"
        changed.add(ln.id)
        if prof and ln.character:
            from .voicebank import voice_for
            voice_for(prof, ln, lines)
    new_chars: dict[str, str] = {}
    by_id = {ln.id: ln for ln in lines}
    learn = bool(getattr(job, "cfg", None) and job.cfg.get("review.learn_speakers", True))
    for lid, choice in (d.get("lines") or {}).items():
        ln = by_id.get(int(lid))
        if ln and choice.get("tone") and set_tone(ln, choice["tone"]):
            changed.add(ln.id)
        was = ln.character if ln else ""
        if ln and prof and choose_voice(prof, ln, choice, new_chars, lines):
            changed.add(ln.id)
            if learn and was and ln.character != was:
                try:
                    learn_move(job, prof, ln, was)
                except Exception as exc:  # worth having, not worth stopping the dub over
                    job.log(f"speaker change not learned: {exc}")
    if prof:
        prof.save()
    log = []
    for ln in lines:
        if ln.id in changed:
            kind, why, who, sung, music, en, src = before[ln.id]
            log.append({"start": round(ln.start, 2), "end": round(ln.end, 2), "was": kind, "why": why, "now": ln.kind,
                        "character_was": who, "character": ln.character, "sung": sung, "music_db": music,
                        "english": en, "source": src})
    if hasattr(job, "qc"):
        job.qc["review_changes"] = log
    return len(changed)


def cue_key(q) -> str:
    return f"{q.start:.2f}"


def line_print(job, ln: L.Line) -> list[float]:
    """A line's voiceprint from the speaker turns under it (diarization keeps one per turn):
    the per-line prints of the voice bank step aren't kept."""
    from . import speakers
    segs = (job.get("diarization") or {}).get("segments") or []
    embs, weights = [], []
    for s in segs:
        o = min(ln.end, float(s["end"])) - max(ln.start, float(s["start"]))
        if o > 0 and s.get("emb") and (not ln.speaker or s.get("speaker") == ln.speaker):
            embs.append(s["emb"])
            weights.append(o)
    return speakers.mean_embedding(embs, weights) if embs else []


def learn_move(job, prof, ln: L.Line, was: str) -> bool:
    """You gave a line to B that Ai Dub gave to A: its voiceprint becomes an example of B, and
    a "not A" note, so a later episode doesn't match that voice to A again (Profile.match).
    True when there was a voiceprint to learn from."""
    emb = line_print(job, ln)
    if not emb or ln.character not in prof.characters or was not in prof.characters:
        return False
    prof.note_move(was, ln.character, emb, episode=job.src.name, line=ln.id)
    job.log(f"line {ln.id}: learned it is {prof.characters[ln.character].get('name', ln.character)}, "
            f"not {prof.characters[was].get('name', was)}")
    return True


# The data for the page -------------------------------------------------------------------------------
REMOVED = "removed by you"  # a line you took out: no English, and its original voice is muted too (mix)
KEPT_BY_YOU = "kept by you"  # a line you left in the original: the original plays


def remove_line(ln: L.Line) -> None:
    """Take a line out altogether: nobody speaks there, in either language; the music and the
    effects stay (its English stays with it, so "dub it again" needs nothing typed)."""
    ln.kind, ln.kept_why, ln.decided = L.WORDLESS, REMOVED, "keep"
    ln.fallback, ln.take, ln.take_scores, ln.fit, ln.check_note = "", "", {}, {}, ""


def keep_line(ln: L.Line) -> None:
    """Leave a line in the original: its own voice plays, nothing is dubbed over it."""
    ln.kind, ln.kept_why, ln.decided = L.SONG, KEPT_BY_YOU, "keep"
    ln.fallback, ln.take, ln.take_scores, ln.fit, ln.check_note = "", "", {}, {}, ""


def choose_voice(prof, ln: L.Line, choice: dict, new_chars: dict[str, str] | None = None,
                 lines: list[L.Line] = ()) -> bool:
    """The review's speaker choice for a line. True when it changed something. A line you
    took out ("remove") or left in the original ("keep") on the check page stays so in a
    redub of the whole episode."""
    from . import voicebank
    if choice.get("keep"):
        if ln.kept_why == KEPT_BY_YOU and ln.kind == L.SONG:
            return False
        keep_line(ln)
        return True
    if choice.get("remove"):
        if ln.kept_why == REMOVED:
            return False
        remove_line(ln)
        return True
    who = str(choice.get("character", ""))
    if not who:
        return False
    if who.startswith("new:"):
        name = who[4:].strip()
        new_chars = {} if new_chars is None else new_chars
        if name not in new_chars:
            new_chars[name] = prof.new_character(name, gender=str(choice.get("gender", "")))
        who = new_chars[name]
    if who == "own":
        ln.voice, ln.voice_at, ln.voice_note = "", [], "own line as reference (your choice)"
    elif who in prof.characters:
        ln.character = who
        voicebank.voice_for(prof, ln, lines)
    else:
        return False
    return True


def user_english(d: dict) -> dict[int, str]:
    """English the user wrote for lines on the review page: used instead of a translation."""
    out = {}
    for lid, choice in (d.get("lines") or {}).items():
        text = str((choice or {}).get("en", "")).strip()
        if text and not (choice or {}).get("remove") and not (choice or {}).get("keep"):
            out[int(lid)] = text
    return out


def outcome(ln: L.Line) -> str:
    """What a finished dub did with a line, for the review page's result lane."""
    from .speak import UNCLEAR, USER_DOUBT
    if ln.kept_why == REMOVED:
        return "removed"
    if ln.kind != L.SPEECH:
        return "kept" if ln.kind in (L.SONG, L.ENGLISH) else ""
    if ln.fallback:
        return "japanese"
    return "unclear" if UNCLEAR in ln.check_note or USER_DOUBT in ln.check_note else "dubbed"


def line_as_ref(work: Path, prof, ln: L.Line, cid: str) -> str:
    """A line's original voice as a kept reference clip of `cid`; its path in the profile."""
    import hashlib
    import tempfile
    import time

    import soundfile as sf
    own = work / "lines" / f"{ln.id:05d}" / "orig.wav"
    if own.exists():
        data, sr = media.read_wav(own, mono=True)
        data = data[:, 0]
    else:  # a line voiced in another voice has no clip of its own yet: from the review's voices track
        src = work / "review" / "voices.m4a"
        if not src.exists():
            raise ValueError("this dub's audio isn't kept any more")
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "clip.wav"
            media.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-ss", f"{max(0.0, ln.start - 0.05):.3f}",
                       "-t", f"{ln.duration + 0.1:.3f}", "-i", str(src), "-ac", "1", "-ar", "48000", str(out)])
            data, sr = media.read_wav(out, mono=True)
            data = data[:, 0]
    src_id = prof.voice_source(cid)
    rel = f"refs/{src_id}/{hashlib.sha1(f'line:{work.name}:{ln.id}'.encode()).hexdigest()[:10]}.flac"
    path = prof.root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    peak = float(np.max(np.abs(data))) or 1.0
    sf.write(str(path), (data * min(1.0, 0.9 / peak)).astype(np.float32), sr, format="FLAC", subtype="PCM_16")
    refs = prof.characters[src_id].setdefault("refs", [])
    refs[:] = [r for r in refs if r["file"] != rel]
    top = max([float(r.get("score", 0)) for r in refs] + [1.0])
    refs.append({"file": rel, "duration": round(ln.duration, 2), "score": round(top + 1.0, 4), "bleed_db": None,
                 "embedding": [], "episode": work.name, "joined": False, "locked": True, "added": time.time(),
                 "from_line": ln.id})
    return rel


def can_redo_lines(work: Path) -> bool:
    return can_redub(work) and (work / "lines").is_dir() and (work / "lines.json").exists()


TONE_AS_HEARD = "same"  # a tone choice that puts back the original line's delivery


def set_tone(ln: L.Line, tone: str) -> bool:
    """The emotion to voice a line with, as chosen on the review page; "same" clears it."""
    from .speak import EMOTIONS
    t = str(tone or "").lower()
    t = "" if t == TONE_AS_HEARD else t
    if t and t not in EMOTIONS or t == ln.tone:
        return False
    ln.tone = t
    return True


def other_voice(prof, ln: L.Line) -> None:
    """Swap a line between its own clip and its character's usual voice. By ear, nearly every
    time exactly one of the two is right (23 of 24 lines), and nothing measured says which."""
    refs = prof.refs(ln.character)
    ln.voice_at = []
    if ln.voice or not refs:
        ln.voice, ln.voice_note = "", "own line as reference (your choice)"
    else:
        ln.voice, ln.voice_note = str(prof.root / refs[0]["file"]), "usual voice (your choice)"


def reset_for_lines(work: Path, live: Path, changes: dict[int, dict], prof, saved: dict | None = None,
                    job=None) -> list[int]:
    """Back to just before voicing, with every take kept but those of the lines to redo;
    their English and speaker as the user set them. The original is back at `live` by now.
    `saved`: the review's choices per line. A speaker chosen there and not yet given to the
    line is applied too: "Voice again" from the check page once re-voiced a line in the old
    speaker's voice, again and again, while the review said someone else.
    {"remove": true} takes a line out (nothing is voiced and the original is muted there),
    {"keep": true} leaves it in the original; the mix after is made again. A subtitle with no
    line of its own gets one from its English (add_cue_lines). A line kept in the original (a sound, a
    crowd, one you took out) is dubbed once it has English: given now, or its own from before.
    Returns the lines to voice."""
    from .pipeline import STEP_NAMES
    lines = L.load(work / "lines.json")
    if job is not None:
        add_cue_lines(job, lines, {int(i): str(ch["en"]).strip() for i, ch in changes.items()
                                   if int(i) >= CUE_LINE and str(ch.get("en") or "").strip()})
    by_id = {ln.id: ln for ln in lines}
    locks = load_decisions(work).get("locked") or []
    done = []
    for lid, ch in changes.items():
        ln = by_id.get(int(lid))
        if not ln or is_locked(ln, locks):
            continue
        mine = (saved or {}).get(str(ln.id)) or {}
        if ch.get("remove") or ch.get("keep"):
            (remove_line if ch.get("remove") else keep_line)(ln)
            shutil.rmtree(work / "lines" / f"{ln.id:05d}", ignore_errors=True)
            continue
        if not ch.get("character") and mine.get("character") and mine["character"] != ln.character:
            ch = {**ch, "character": mine["character"]}
        # The English you gave it before stays the line's, whatever a redub or a shortening made of it.
        yours = str(mine.get("en") or "").strip()
        if yours and not ch.get("en"):
            if yours == ln.en:
                ln.en_from = "user"
            elif yours not in ln.en:  # (a line joined to its neighbour has yours and the other's)
                ch = {**ch, "en": yours}
        if ln.kind != L.SPEECH and not (ch.get("en") or "").strip() and not ln.en:
            continue  # nothing to say: it stays as it was
        if ch.get("en"):
            ln.en, ln.en_short, ln.en_from = str(ch["en"]).strip(), "", "user"
            if prof and ln.source_text:  # (used in later episodes only with translate.memory on)
                from .translate import remember_in
                remember_in(prof, [(ln.source_text, ln.en)], live.name)  # the show remembers it for later episodes
        if ch.get("tone"):
            set_tone(ln, ch["tone"])
        if prof:
            if not choose_voice(prof, ln, ch, lines=lines) and ln.id >= CUE_LINE and not ln.voice:
                from .voicebank import voice_for
                voice_for(prof, ln, lines)  # nobody was heard there: the nearest speaker's voice
            if ch.get("other_voice"):
                other_voice(prof, ln)
        if ln.kind != L.SPEECH:
            ln.kind, ln.kept_why = L.SPEECH, ""
        ln.decided, ln.fallback, ln.take, ln.take_scores, ln.fit, ln.check_note = "dub", "", "", {}, {}, ""
        shutil.rmtree(work / "lines" / f"{ln.id:05d}", ignore_errors=True)
        done.append(ln.id)
    if prof:
        prof.save()
    L.save(lines, work / "lines.json")
    keep = (kept_names(work) or set()) | {"review", "lines", "lines.json", "state.json", "job.log"}
    for p in work.iterdir():
        if p.name not in keep:
            shutil.rmtree(p, ignore_errors=True) if p.is_dir() else p.unlink(missing_ok=True)
    f = work / "state.json"
    st = json.loads(f.read_text())
    st["done"] = [x for x in st.get("done", []) if x in STEP_NAMES[:STEP_NAMES.index("speak")]]
    data = st.setdefault("data", {})
    for k in ("deliver_swap", "delivered"):
        data.pop(k, None)
    # Each redo of a line voices it with new seeds: the same words and seeds would give
    # the same takes back, mangled word and all.
    rounds = data.setdefault("redo_rounds", {})
    for lid in done:
        rounds[str(lid)] = int(rounds.get(str(lid), 0)) + 1
    if data.get("ingest"):
        data["ingest"]["source"] = str(live)
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(st, ensure_ascii=False))
    tmp.replace(f)
    return done


def view(cfg, row: dict, prof) -> dict:
    """Everything the review page shows, read from the job's working folder."""
    work = cfg.work / f"job-{row['id']}"
    rec = row.get("record") or {}
    redub = row["status"] == "done" and rec.get("verify") == "pending" and can_redub(work)
    before = row["status"] in ("queued", "running", "waiting") and (row.get("options") or {}).get("review") != "always" \
        and not (row.get("step") or "") in _after_review()
    base = {"job": {k: row.get(k) for k in ("id", "path", "status", "message", "step", "profile")},
            "name": Path(row["path"]).name, "editable": row["status"] == "review" or redub, "redub": redub,
            "redo_lines": redub and can_redo_lines(work),
            "can_hold": before}
    if not (work / "lines.json").exists():
        return {**base, "ready": False, "why": "Ai Dub hasn't worked out the lines of this episode yet."}
    job = Job(cfg, row["id"], Path(row["path"]), prof, row.get("options") or {})
    lines = L.load(work / "lines.json")
    duration = float((job.get("ingest") or {}).get("duration", 0) or 0)
    cues = _english_cues(job)
    # A subtitle with no line under it gets one to type English into or to dub.
    extra = [line_for_cue(q, lines) for q in lineless(cues, lines)]
    empty = {ln.id for ln in extra}
    shown = sorted(lines + extra, key=lambda x: x.start)
    sub = (job.get("subtitles") or {})
    speakers = _speakers(prof, lines)
    try:
        flags = needs_look(job, lines)
    except Exception as exc:
        flags = [{"kind": "error", "start": 0, "end": 0, "title": "Couldn't work out what needs a look",
                  "detail": str(exc), "lines": []}]
    return {**base, "ready": True, "duration": duration, "mode": mode(job),
            "subtitles": {"english": sub.get("english"), "source_language": sub.get("source_language", "")},
            "cues": [{"key": cue_key(q), "start": round(q.start, 2), "end": round(q.end, 2),
                      "text": q.text or q.raw.replace("\n", " "), "kind": q.kind, "italic": q.style == "italic"}
                     for q in cues],
            "lines": [{"id": ln.id, "start": round(ln.start, 2), "end": round(ln.end, 2), "kind": ln.kind,
                       "character": ln.character, "speaker": ln.speaker, "scene": ln.scene, "english": ln.english_ref, "draft": ln.en_draft, "doubt": ln.en_doubt,
                       "source": ln.source_text,
                       "sung": ln.sung, "voice_note": ln.voice_note, "kept_why": ln.kept_why, "decided": ln.decided, "tone": ln.tone, "emotion": ln.emotion,
                       "fallback": ln.fallback if redub else "", "en": ln.en if redub else "",
                       "outcome": outcome(ln) if redub else "", "unclear": ln.check_note if redub else "",
                       **({"missing": True} if ln.id in empty else {})}
                      for ln in shown],
            "regions": regions(lines, duration), "flags": flags, "speakers": speakers,
            "decisions": load_decisions(work), "redo": load_redo(work), "media": media_status(work),
            "rules": (prof.data.get("rules") or {}) if prof else {}}


def _after_review() -> set[str]:
    from .pipeline import STEP_NAMES
    return set(STEP_NAMES[STEP_NAMES.index("review"):])


def _speakers(prof, lines: list[L.Line]) -> list[dict]:
    per: dict[str, list[L.Line]] = {}
    for ln in lines:
        if ln.character and ln.kind in (L.SPEECH, L.SONG):
            per.setdefault(ln.character, []).append(ln)
    out = []
    for cid, ls in sorted(per.items(), key=lambda kv: -sum(x.duration for x in kv[1])):
        ch = (prof.characters.get(prof.current(cid)) if prof else None) or {}
        refs = prof.refs(cid) if prof and ch else []
        notes = Counter(x.voice_note for x in ls if x.kind == L.SPEECH)
        if any(n.startswith("voice of") or n.startswith("generic voice") for n in notes):
            source = next(n for n in notes if n.startswith("voice of") or n.startswith("generic voice"))
        elif refs:
            source = f"own voice bank ({len(refs)} clip{'s' if len(refs) != 1 else ''})"
        else:
            source = "each line's own audio"
        out.append({"id": cid, "name": ch.get("name", cid), "gender": ch.get("gender", ""), "age": ch.get("age", ""),
                    "lines": len(ls), "seconds": round(sum(x.duration for x in ls), 1), "voice": source,
                    "sample": refs[0]["file"] if refs else "",
                    "moved_here": sum(1 for x in ls if x.voice_note == "moved by pitch")})
    return out


# Preview media ---------------------------------------------------------------------------------------
def build_media(work: Path, data: dict, status=lambda *a, **k: None) -> dict:
    """The preview video, the voice and music tracks, the waveform and the subtitles."""
    with _lock:
        if str(work) in _building:
            return media_status(work)
        _building.add(str(work))
    d = folder(work)
    try:
        _set_media(work, state="building")
        ing = data.get("ingest") or {}
        src = Path(ing.get("source", ""))
        status("review: subtitles and waveform")
        _vtt(work, data)
        _peaks(work)
        stems = json.loads((work / "audio" / "stems.json").read_text()) if (work / "audio" / "stems.json").exists() else {}
        group = stems.get("main") or stems.get("front") or next(iter(stems.values()), {})
        status("review: voice and music tracks")
        todo = [(name, group[key]) for name, key in (("voices.m4a", "dialogue"), ("music.m4a", "mne")) if group.get(key)]
        with ThreadPoolExecutor(2) as pool:  # over a minute each for a film
            list(pool.map(lambda t: media.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", t[1], "-ac", "2",
                                               "-c:a", "aac", "-b:a", "96k", "-movflags", "+faststart", str(d / t[0])]),
                          todo))
        status("review: preview video")
        done = work / "verify" / "preview.mp4"  # a finished dub's check already has it
        if done.exists():
            _link(done, d / "preview.mp4")
        else:
            _preview(src, int(ing.get("audio_index", 1)), bool(ing.get("has_video", True)), d / "preview.mp4")
        _set_media(work, state="ready")
    except Exception as exc:
        _set_media(work, state="failed", error=str(exc)[:500])
    finally:
        _building.discard(str(work))
    return media_status(work)


def _link(a: Path, b: Path) -> None:
    b.unlink(missing_ok=True)
    try:
        os.link(a, b)
    except OSError:
        shutil.copyfile(a, b)


def _preview(src: Path, audio_index: int, has_video: bool, out: Path) -> None:
    tmp = out.with_suffix(".tmp.mp4")
    audio = ["-map", f"0:{audio_index}", "-af", media.ON_TIME, "-c:a", "aac", "-b:a", "128k", "-ac", "2"]
    if not has_video:
        media.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=black:s=854x480:r=5",
                   "-i", str(src), "-map", "0:v", "-map", f"1:{audio_index}", "-af", media.ON_TIME, "-shortest", "-c:v", "libx264",
                   "-preset", "veryfast", "-c:a", "aac", "-b:a", "128k", "-ac", "2", "-movflags", "+faststart", str(tmp)])
        tmp.replace(out)
        return
    scale = ["-vf", "scale=-2:480,format=yuv420p"]
    for video in (["-c:v", "h264_nvenc", "-preset", "p4", "-cq", "30", "-b:v", "0"],
                  ["-c:v", "libx264", "-preset", "veryfast", "-crf", "28"]):
        r = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(src), "-map", "0:v:0", *scale, *video,
                            *audio, "-sn", "-dn", "-movflags", "+faststart", str(tmp)], capture_output=True, text=True)
        if r.returncode == 0 and tmp.exists() and tmp.stat().st_size > 0:
            tmp.replace(out)
            return
    raise RuntimeError(f"preview video failed: {r.stderr.strip()[-300:]}")


def _peaks(work: Path) -> None:
    wav = work / "audio" / "dialogue16k.wav"
    if not wav.exists():
        return
    x, sr = media.read_wav(wav, mono=True)
    n = max(1, int(sr * PEAK_S))
    x = np.abs(x[: len(x) // n * n, 0]).reshape(-1, n).max(axis=1)
    top = float(np.percentile(x, 99.5)) or 1.0
    (folder(work) / "peaks.json").write_text(json.dumps(
        {"step": PEAK_S, "peaks": np.clip(np.round(x / top * 100), 0, 100).astype(int).tolist()}))


def _ts(t: float) -> str:
    h, rem = divmod(max(0.0, t), 3600)
    m, s = divmod(rem, 60)
    return f"{int(h):02d}:{int(m):02d}:{s:06.3f}"


def _vtt(work: Path, data: dict) -> None:
    from .subtitles.model import Cue
    sub = data.get("subtitles") or {}
    d = folder(work)
    cid = sub.get("english")
    cues = []
    if cid:
        f = work / "subs" / f"{cid.replace(':', '_').replace('/', '_')}.cues.json"
        if f.exists():
            cues = [Cue(**c) for c in json.loads(f.read_text())]
    rows = ["WEBVTT", ""]
    for q in cues:
        text = (q.raw or q.text).strip()
        if text:
            rows += [f"{_ts(q.start)} --> {_ts(q.end)}", text.replace("\\N", "\n"), ""]
    if not cues and (work / "lines.json").exists():  # no English subtitles: the draft English
        for ln in L.load(work / "lines.json"):
            if ln.en_draft and ln.kind == L.SPEECH:
                rows += [f"{_ts(ln.start)} --> {_ts(max(ln.end, ln.start + 1.0))}", ln.en_draft, ""]
    (d / "subs.en.vtt").write_text("\n".join(rows), encoding="utf-8")
    rows = ["WEBVTT", ""]
    if (work / "lines.json").exists():
        for ln in L.load(work / "lines.json"):
            if ln.source_text.strip():
                rows += [f"{_ts(ln.start)} --> {_ts(ln.end)}", ln.source_text.strip(), ""]
    (d / "subs.ja.vtt").write_text("\n".join(rows), encoding="utf-8")


def start_media(work: Path, data: dict) -> dict:
    """Build the preview media in the background (for a job not paused at the review)."""
    st = media_status(work)
    if st.get("state") in ("ready", "building"):
        return st
    threading.Thread(target=build_media, args=(work, data), daemon=True).start()
    return {"state": "building"}


def remove_media(work: Path) -> None:
    for name in MEDIA:
        (work / "review" / name).unlink(missing_ok=True)
    shutil.rmtree(work / "review" / "tmp", ignore_errors=True)
