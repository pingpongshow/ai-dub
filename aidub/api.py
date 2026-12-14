"""Web API and static UI. No login: meant for a trusted LAN."""

from __future__ import annotations

import collections
import hashlib
import html
import json
import mimetypes
from contextlib import asynccontextmanager
import os
import re
import shutil
import threading
import time
from pathlib import Path

from fastapi import Body, FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from . import __version__, gpu, media, originals, workers
from . import jobs as J
from . import tracks as tracks_mod
from .config import Config, check_shape
from .house import default_mode
from .models import Installer
from .pipeline import STEP_NAMES, TITLES
from .service import Service

mimetypes.add_type("audio/mp4", ".m4a")  # missing from some system tables; Safari needs it

WEB_DIR = Path(os.environ.get("AIDUB_WEB", Path(__file__).resolve().parent.parent / "web"))
SECRET_NAMES = ["BAZARR_API_KEY", "HF_TOKEN"]
LOCKED_SETTINGS = ("paths", "media")
# Subtitle habits a show's rules can switch off (all on unless switched off).
HABITS = {"romaji_lyrics": True, "italic_quoted_lyrics": True, "tilde_signs": True, "narrator_dubbed": True}
REDACTED = "••••"


def _is_var(v) -> bool:
    """A "${NAME}" reference to a stored key is not itself a secret."""
    return isinstance(v, str) and bool(re.fullmatch(r"\$\{[A-Z0-9_]+\}", v))


def create_app(cfg: Config, service: Service | None = None) -> FastAPI:
    svc = service or Service(cfg)
    installer = Installer(cfg)
    tracks = tracks_mod.Tracks(cfg.appdata)

    @asynccontextmanager
    async def lifespan(_app):
        if service is None:
            svc.start()
        if os.environ.get("AIDUB_INSTALL_ON_START", "").lower() in ("1", "true", "yes"):
            installer.request_missing()
        yield
        svc.stop()

    app = FastAPI(title="Ai Dub", version=__version__, lifespan=lifespan)
    app.state.service = svc
    app.state.installer = installer


    def bad(status: int, msg: str):
        raise HTTPException(status_code=status, detail=msg)

    # Status --------------------------------------------------------------------------------
    # The web files as served: a page left open across an update reloads itself.
    UI_BUILD = hashlib.sha1(b"".join(f.read_bytes() for f in sorted(WEB_DIR.glob("*")) if f.is_file())).hexdigest()[:12] \
        if WEB_DIR.exists() else ""

    @app.get("/api/status")
    def status():
        g = gpu.query()
        names = sorted({cfg.get(f"stages.{s}.worker") for s in cfg.get("stages", {}) if cfg.get(f"stages.{s}.worker")})
        installed = {n: workers.env_ready(cfg, n) for n in names}
        return {"version": __version__, "ui": UI_BUILD, "gpu": {"present": g.present, "name": g.name, "total_mb": g.total_mb,
                                                "used_mb": g.used_mb, "processes": g.processes},
                "workers": installed, "steps": [{"name": s, "title": TITLES[s]} for s in STEP_NAMES],
                "counts": _counts(), "paused": svc.paused, "draining": svc.draining}

    def _counts() -> dict:
        """What the header shows: jobs in the queue, and what waits for the user."""
        active = svc.store.list(J.ACTIVE)
        return {"queue": len(active), "review": sum(j["status"] == J.REVIEW for j in active),
                "check": sum((j.get("record") or {}).get("verify") == "pending" for j in svc.store.list({J.DONE})),
                "originals": len(svc.store.originals())}

    # Browsing --------------------------------------------------------------------------------
    def dubbed_paths() -> set[str]:
        """Delivered by a job whose dub wasn't undone afterwards (its original may be gone)."""
        return {j["path"] for j in svc.store.list({J.DONE})
                if (j.get("record") or {}).get("delivered") and (j.get("record") or {}).get("verify") not in ("restored", "redo")}

    def file_entry(e: Path, name: str, queued: set[str], dubbed: set[str]) -> dict | None:
        try:
            size = e.stat().st_size
        except OSError:
            return None  # a broken link or a file that vanished
        return {"name": name, "path": str(e), "dir": False, "size": size, "queued": str(e) in queued,
                "set_aside": originals.aside_name(e).exists(), "dubbed": str(e) in dubbed}

    @app.get("/api/browse")
    def browse(path: str = ""):
        if not path:
            return {"path": "", "parent": None, "entries": [
                {"name": m["name"], "path": m["path"], "dir": True} for m in cfg.media_roots]}
        try:
            p = svc.check_path(path)
        except PermissionError:
            bad(403, "outside the media folders")
        if not p.is_dir():
            bad(404, "not a folder")
        queued = {j["path"] for j in svc.store.list(J.ACTIVE)}
        dubbed = dubbed_paths()
        entries = []
        try:
            items = sorted(p.iterdir(), key=lambda x: (not x.is_dir(), x.name.lower()))
        except OSError as exc:
            bad(500, str(exc))
        for e in items:
            if e.name.startswith("."):
                continue
            if e.is_dir():
                entries.append({"name": e.name, "path": str(e), "dir": True})
            elif e.suffix.lower() in media.VIDEO_EXT:
                f = file_entry(e, e.name, queued, dubbed)
                if f:
                    entries.append(f)
        roots = [str(r.resolve()) for r in svc.media_roots()]
        parent = None if str(p) in roots else str(p.parent)
        # The media folder this is in, by its configured name, for the breadcrumbs.
        root = next(({"name": m["name"], "path": str(Path(m["path"]).resolve())} for m in cfg.media_roots
                     if p.is_relative_to(Path(m["path"]).resolve())), None)
        return {"path": str(p), "parent": parent, "entries": entries, "root": root}

    @app.get("/api/browse/tracks")
    def browse_tracks(path: str):
        """The audio and subtitle tracks of every video in a folder and in the folders just
        below it (cached). Files not read yet are read in the background: `pending` says
        how many are left, and asking again returns what's been read since."""
        try:
            p = svc.check_path(path)
        except PermissionError:
            bad(403, "outside the media folders")
        if not p.is_dir():
            bad(404, "not a folder")
        files, folders = [], {}
        for e in sorted(p.iterdir()):
            if e.name.startswith("."):
                continue
            if e.is_dir():
                # A film's folder or a show's seasons: filtered by the videos inside.
                folders[str(e)] = [str(v) for v in tracks_mod.videos_in(e)]
            elif e.suffix.lower() in media.VIDEO_EXT:
                files.append(e)
        every = files + [Path(v) for vs in folders.values() for v in vs]
        info, pending = tracks.lookup(every, wait=3.0)
        # In the queue or dubbed: the language filter treats these as having English, even
        # while a line redo has the original back in place.
        handled = {j["path"] for j in svc.store.list(J.ACTIVE)} | dubbed_paths()
        info = {k: {**v, "handled": True} if k in handled else v for k, v in info.items()}
        return {"files": info, "folders": folders, "pending": pending,
                "names": {c: tracks_mod.language_name(c) for c in media.LANGUAGES}}

    @app.get("/api/search")
    def search(q: str = "", limit: int = 300):
        """Videos anywhere in the media folders whose path below its media folder has every
        word of q ("woman in the dunes" finds Woman.in.the.Dunes.1964.mkv, or any file in a
        folder of that name), with their tracks as /api/browse/tracks gives them, so the
        browser's language filter applies to the results too. Names are the path below the
        media folder; `more` says how many matched past the limit."""
        names = {c: tracks_mod.language_name(c) for c in media.LANGUAGES}
        if not tracks_mod.words(q):
            return {"q": q, "entries": [], "files": {}, "pending": 0, "more": 0, "names": names}
        queued = {j["path"] for j in svc.store.list(J.ACTIVE)}
        dubbed = dubbed_paths()
        entries, more = [], 0
        for root in svc.media_roots():
            root = root.resolve()
            for v in tracks_mod.all_videos(root):
                rel = str(v.relative_to(root))
                if not tracks_mod.search_matches(rel, q):
                    continue
                if len(entries) >= limit:
                    more += 1
                    continue
                f = file_entry(v, rel, queued, dubbed)
                if f:
                    entries.append(f)
        info, pending = tracks.lookup([Path(e["path"]) for e in entries], wait=3.0)
        handled = queued | dubbed
        info = {k: {**v, "handled": True} if k in handled else v for k, v in info.items()}
        return {"q": q, "entries": entries, "files": info, "pending": pending, "more": more, "names": names}

    @app.post("/api/inspect")
    def inspect(path: str = Body(..., embed=True)):
        try:
            return svc.inspect(path)
        except PermissionError:
            bad(403, "outside the media folders")
        except Exception as exc:
            bad(400, str(exc))

    # Jobs ----------------------------------------------------------------------------------
    def _job_view(j: dict) -> dict:
        live = svc.live.get(j["id"], {})
        out = {**j, "live": live, "step_title": TITLES.get(j.get("step", ""), j.get("step", ""))}
        if j["status"] in (J.FAILED, J.CANCELLED):
            out["work_bytes"] = svc.work_size(j["id"])
        return out

    @app.get("/api/jobs")
    def list_jobs(view: str = "queue"):
        statuses = J.ACTIVE if view == "queue" else {J.DONE, J.SKIPPED, J.FAILED, J.CANCELLED}
        rows = svc.store.list(statuses)
        if view == "queue":
            # Time left, from earlier jobs' step times (a pause for review isn't counted).
            from . import eta
            per, every = eta.rates(svc.store.list({J.DONE}))
            out = []
            for j in rows:
                v = _job_view(j)
                if j["status"] != J.REVIEW:
                    try:
                        v["eta"] = eta.remaining(j, svc.live.get(j["id"], {}), cfg.work / f"job-{j['id']}", per, every)
                    except Exception:
                        v["eta"] = None
                out.append(v)
            return out
        if view != "queue":
            rows.sort(key=lambda j: -(j.get("finished") or j.get("created") or 0))
        return [_job_view(j) for j in rows]

    @app.post("/api/jobs")
    def add_jobs(paths: list[str] = Body(...), profile: str | None = Body(None), audio_stream: int | None = Body(None),
                 language: str | None = Body(None), redo: bool = Body(False), review: str | None = Body(None),
                 show_review: bool = Body(False), voice: str | None = Body(None)):
        added, errors = [], []
        if review is not None and review not in ("off", "unsure", "always"):
            bad(400, "review must be off, unsure or always")
        if voice is not None and voice not in ("clone", "house"):
            bad(400, "voice must be clone or house")
        for p in paths:
            # voice: this title's own choice of the actors' cloned voices or house voices (over the show's).
            opts = {k: v for k, v in {"audio_stream": audio_stream, "language": language, "redo": redo,
                                      "review": review, "voice": voice}.items() if v}
            try:
                added.append(svc.add(p, profile or None, opts))
            except Exception as exc:
                errors.append({"path": p, "error": str(exc)})
        if show_review and review:
            # "Use for every episode of this show": the show's own review setting.
            for slug in {svc.store.get(jid)["profile"] for jid in added}:
                prof = svc.profiles.get(slug)
                if prof:
                    prof.data.setdefault("rules", {})["review"] = review
                    prof.save()
        return {"added": added, "errors": errors}

    @app.get("/api/expand")
    def expand(path: str, audio: str = "", hide: str = ""):
        """Every video under a folder (a show's seasons too) that isn't queued or dubbed yet.
        audio / hide (comma-separated language codes) apply the browser's language filter."""
        try:
            root = svc.check_path(path)
        except PermissionError:
            bad(403, "outside the media folders")
        if not root.is_dir():
            bad(404, "not a folder")
        queued = {j["path"] for j in svc.store.list(J.ACTIVE)}
        dubbed = dubbed_paths()
        out, skipped = [], 0
        for f in sorted(root.rglob("*"), key=lambda x: str(x).lower()):
            if f.name.startswith(".") or not f.is_file() or f.suffix.lower() not in media.VIDEO_EXT:
                continue
            if str(f) in queued or str(f) in dubbed or originals.aside_name(f).exists():
                skipped += 1
                continue
            out.append({"path": str(f), "name": f.name, "size": f.stat().st_size})
        want, drop = ({x for x in v.split(",") if x} for v in (audio, hide))
        filtered = 0
        if want or drop:
            info = tracks.many([Path(f["path"]) for f in out])
            keep = [f for f in out if tracks_mod.matches(info.get(f["path"], {}), want, drop)]
            filtered, out = len(out) - len(keep), keep
        return {"files": out, "skipped": skipped, "filtered": filtered}

    @app.post("/api/jobs/{jid}/lines/{lid}/as-voice")
    def line_as_voice(jid: int, lid: int, character: str = Body("", embed=True)):
        try:
            return svc.line_as_voice(jid, lid, character)
        except KeyError:
            bad(404, "no such job")
        except ValueError as exc:
            bad(409, str(exc))

    @app.post("/api/jobs/{jid}/lines/redo")
    def redo_lines(jid: int, lines: dict = Body(..., embed=True)):
        try:
            return {"ok": True, "message": svc.redo_lines(jid, {int(k): (v or {}) for k, v in lines.items()})}
        except KeyError:
            bad(404, "no such job")
        except (ValueError, OSError) as exc:
            bad(409, str(exc))

    @app.post("/api/jobs/{jid}/cancel")
    def cancel(jid: int):
        svc.cancel(jid)
        return {"ok": True}

    @app.post("/api/jobs/{jid}/retry")
    def retry(jid: int):
        svc.retry(jid)
        return {"ok": True}

    @app.post("/api/jobs/{jid}/rerun")
    def rerun(jid: int, body: dict = Body(...)):
        """Run a job again from a step ({"from": "translate"}): that step and the ones after it."""
        try:
            return {"ok": True, "message": svc.rerun(jid, str(body.get("from", "")))}
        except KeyError:
            bad(404, "no such job")
        except (ValueError, OSError) as exc:
            bad(409, str(exc))

    @app.post("/api/jobs/{jid}/start-now")
    def start_now(jid: int, on: bool = Body(True, embed=True)):
        try:
            svc.start_now(jid, on)
        except ValueError as exc:
            raise HTTPException(409, str(exc))
        return {"ok": True}

    @app.post("/api/jobs/{jid}/move")
    def move(jid: int, direction: int = Body(..., embed=True)):
        svc.store.move(jid, -1 if direction < 0 else 1)
        return {"ok": True}

    @app.delete("/api/jobs/{jid}")
    def remove(jid: int):
        svc.remove(jid)
        return {"ok": True}

    # Review ---------------------------------------------------------------------------------
    @app.get("/api/jobs/{jid}/review")
    def review_get(jid: int):
        try:
            return svc.review_view(jid)
        except KeyError:
            bad(404, "no such job")

    @app.put("/api/jobs/{jid}/review")
    def review_put(jid: int, body: dict = Body(...)):
        try:
            svc.review_save(jid, body, start=False)
        except KeyError:
            bad(404, "no such job")
        except ValueError as exc:
            bad(409, str(exc))
        return {"ok": True}

    @app.put("/api/jobs/{jid}/review/redo")
    def review_redo(jid: int, body: dict = Body(...)):
        """{"changes": {line id: what to do with it, or null to take it off the list}}"""
        try:
            return {"ok": True, "redo": svc.review_redo(jid, body.get("changes") or {})}
        except KeyError:
            bad(404, "no such job")
        except (ValueError, TypeError):
            bad(400, "not a list of lines")

    @app.put("/api/jobs/{jid}/review/locked")
    def review_locked(jid: int, body: dict = Body(...)):
        try:
            return {"ok": True, "locked": svc.review_lock(jid, body.get("locked") or [])}
        except KeyError:
            bad(404, "no such job")
        except ValueError as exc:
            bad(409, str(exc))

    @app.post("/api/jobs/{jid}/subtitles/{action}")
    def job_subtitles(jid: int, action: str, body: dict = Body(default={})):
        try:
            if action == "dub-from-speech":
                svc.allow_speech(jid)
            elif action == "recheck":
                svc.recheck_subtitles(jid)
            elif action == "use":
                svc.use_subtitle(jid, str(body.get("subtitle", "")))
            elif action == "search":
                svc.search_subtitles(jid, str(body.get("language", "")))
            else:
                bad(404, "no such action")
        except KeyError:
            bad(404, "no such job")
        except ValueError as exc:
            bad(409, str(exc))
        return {"ok": True}

    @app.post("/api/jobs/{jid}/review/start")
    def review_start(jid: int, body: dict = Body(...)):
        try:
            svc.review_save(jid, body, start=True)
        except KeyError:
            bad(404, "no such job")
        except ValueError as exc:
            bad(409, str(exc))
        return {"ok": True}

    @app.post("/api/jobs/{jid}/review/redub")
    def review_redub(jid: int, body: dict = Body(...)):
        try:
            return {"ok": True, "message": svc.review_redub(jid, body)}
        except KeyError:
            bad(404, "no such job")
        except (ValueError, OSError) as exc:
            bad(409, str(exc))

    @app.post("/api/jobs/{jid}/review/redub-plan")
    def review_redub_plan(jid: int, body: dict = Body(...)):
        try:
            return svc.redub_plan(jid, body)
        except KeyError:
            bad(404, "no such job")

    @app.post("/api/jobs/{jid}/review/hold")
    def review_hold(jid: int):
        try:
            return {"ok": True, "message": svc.review_hold(jid)}
        except KeyError:
            bad(404, "no such job")
        except ValueError as exc:
            bad(409, str(exc))

    @app.post("/api/jobs/{jid}/review/media")
    def review_media(jid: int):
        try:
            return svc.review_media(jid)
        except KeyError:
            bad(404, "no such job")
        except ValueError as exc:
            bad(409, str(exc))

    @app.get("/api/jobs/{jid}/review/media/{name}")
    def review_file(jid: int, name: str):
        from . import review
        if name not in review.MEDIA:
            bad(404, "not found")
        f = cfg.work / f"job-{jid}" / "review" / name
        if not f.is_file():
            bad(404, "not ready")
        return FileResponse(f, media_type=review.MEDIA[name], headers={"Cache-Control": "no-cache"})

    # Checking finished dubs ---------------------------------------------------------------
    @app.get("/api/verify")
    def verify_list():
        return svc.verify_list()

    @app.get("/api/jobs/{jid}/verify")
    def verify_get(jid: int):
        try:
            return svc.verify_view(jid)
        except KeyError:
            bad(404, "no such job")

    @app.post("/api/jobs/{jid}/verify")
    def verify_post(jid: int, verdict: str = Body(..., embed=True)):
        try:
            return svc.verify_verdict(jid, verdict)
        except KeyError:
            bad(404, "no such job")
        except (ValueError, OSError) as exc:
            bad(409, str(exc))

    @app.get("/api/jobs/{jid}/verify/media/{name}")
    def verify_file(jid: int, name: str):
        from . import verify
        if name not in verify.MEDIA:
            bad(404, "not found")
        f = cfg.work / f"job-{jid}" / "verify" / name
        if not f.is_file():
            bad(404, "not ready")
        return FileResponse(f, media_type=verify.MEDIA[name], headers={"Cache-Control": "no-cache"})

    @app.get("/api/jobs/{jid}/log", response_class=PlainTextResponse)
    def job_log(jid: int, lines: int = 200):
        p = cfg.work / f"job-{jid}" / "job.log"
        if not p.exists():
            return ""
        return "\n".join(p.read_text(errors="replace").splitlines()[-lines:])

    # Profiles ------------------------------------------------------------------------------
    def _profile(slug: str):
        prof = svc.profiles.get(slug)
        if not prof:
            bad(404, "no such profile")
        return prof

    @app.get("/api/profiles")
    def profiles():
        return [{"slug": p.slug, "name": p.name, "size": p.size(), "characters": len(p.characters),
                 "glossary": len(p.glossary), "episodes": len(p.data.get("episodes", [])),
                 "updated": p.data.get("updated")} for p in svc.profiles.list()]

    @app.get("/api/profiles/{slug}")
    def profile(slug: str):
        p = _profile(slug)
        chars = []
        for cid, ch in p.characters.items():
            chars.append({"id": cid, **{k: v for k, v in ch.items() if k not in ("embedding", "house", "examples", "not_examples")},
                          "review_examples": len(ch.get("examples") or []), "review_not": len(ch.get("not_examples") or []),
                          "house": {k: v for k, v in (ch.get("house") or {}).items() if k != "embedding"} or None,
                          "refs": [{k: v for k, v in r.items() if k != "embedding"} for r in ch.get("refs", [])],
                          "clean_seconds": round(p.clean_seconds(cid), 1)})
        chars.sort(key=lambda c: -c["clean_seconds"])
        return {"slug": p.slug, "name": p.name, "settings": p.settings, "glossary": p.glossary,
                "default_voice": default_mode(cfg),
                "characters": chars, "episodes": p.data.get("episodes", []), "size": p.size()}

    @app.get("/api/profiles/{slug}/episodes")
    def profile_episodes(slug: str):
        """Every video in the show's folders, with how far each is: not dubbed, queued,
        waiting for review, dubbed (checked or not), failed."""
        p = _profile(slug)
        mine = [j for j in svc.store.list() if j["profile"] == p.slug]
        folders = set()
        for j in mine:
            d = Path(j["path"]).parent
            if re.fullmatch(r"(?i)(season|series|s)\s*\d+|specials", d.name):
                d = d.parent
            folders.add(d)
        latest: dict[str, dict] = {}
        for j in sorted(mine, key=lambda x: x["id"]):
            latest[j["path"]] = j
        out = []
        for d in sorted(folders):
            if not d.is_dir():
                continue
            for f in sorted(d.rglob("*"), key=lambda x: str(x).lower()):
                if f.name.startswith(".") or not f.is_file() or f.suffix.lower() not in media.VIDEO_EXT:
                    continue
                j = latest.get(str(f))
                r = (j or {}).get("record") or {}
                if not j:
                    state = "dubbed" if originals.aside_name(f).exists() else "not dubbed"
                elif j["status"] in J.ACTIVE:
                    state = {"review": "waiting for review", "queued": "queued"}.get(j["status"], "dubbing")
                elif j["status"] == J.DONE:
                    state = {"pending": "to check", "restored": "not dubbed", "redo": "not dubbed"}.get(r.get("verify"), "dubbed")
                else:
                    state = j["status"]
                out.append({"path": str(f), "name": f.name, "folder": str(f.parent.relative_to(d)) if f.parent != d else "",
                            "state": state, "job": j["id"] if j else None, "size": f.stat().st_size})
        return {"episodes": out}

    @app.get("/api/profiles/{slug}/similar")
    def profile_similar(slug: str, small_s: float = 8.0, min_score: float = 0.6):
        """Small voices (few seconds of audio) that sound like a bigger one: merge suggestions.
        Voices this alike are linked automatically from about 0.62, so suggestions start just
        under that; the user listens before merging."""
        from .speakers import cosine
        p = _profile(slug)
        info = {cid: (ch, p.clean_seconds(cid)) for cid, ch in p.characters.items() if ch.get("embedding")}
        out = []
        for cid, (ch, secs) in info.items():
            if secs >= small_s:
                continue
            best = max(((cosine(ch["embedding"], o["embedding"]), oid) for oid, (o, osecs) in info.items()
                        if oid != cid and osecs > secs), default=None)
            if best and best[0] >= min_score:
                out.append({"small": cid, "small_name": ch.get("name", cid), "small_seconds": round(secs, 1),
                            "target": best[1], "target_name": p.characters[best[1]].get("name", best[1]),
                            "score": round(best[0], 2)})
        out.sort(key=lambda x: -x["score"])
        return {"suggestions": out}

    @app.patch("/api/profiles/{slug}")
    def update_profile(slug: str, body: dict = Body(...)):
        p = _profile(slug)
        if "name" in body:
            p.data["name"] = str(body["name"]).strip() or p.name
        if "settings" in body and isinstance(body["settings"], dict):
            allowed = {"honorifics", "style", "reflect", "voice"}
            if body["settings"].get("voice") not in (None, "", "clone", "house"):
                bad(400, "voice must be clone or house")
            p.settings.update({k: v for k, v in body["settings"].items() if k in allowed})
        p.save()
        return {"ok": True}

    @app.delete("/api/profiles/{slug}")
    def delete_profile(slug: str, confirm: bool = Query(False)):
        if not confirm:
            bad(400, "confirmation required")
        _profile(slug)
        svc.profiles.delete(slug)
        return {"ok": True}

    @app.post("/api/profiles/{slug}/characters/{cid}")
    def character_action(slug: str, cid: str, body: dict = Body(...)):
        p = _profile(slug)
        if cid not in p.characters:
            bad(404, "no such character")
        action = body.get("action")
        if action == "rename":
            p.rename(cid, str(body.get("name", "")))
        elif action == "merge":
            other = body.get("other")
            if other not in p.characters or other == cid:
                bad(400, "pick another character to merge")
            p.merge(cid, other)
        elif action == "split":
            p.split(cid, list(body.get("refs", [])), str(body.get("name", "")))
        elif action == "delete":
            if not body.get("confirm"):
                bad(400, "confirmation required")
            p.delete_character(cid)
        elif action == "remove_ref":
            p.remove_ref(cid, str(body.get("ref")))
        elif action == "lock_ref":
            p.lock_ref(cid, str(body.get("ref")), bool(body.get("locked", True)))
        elif action == "recast":
            from .house import recast
            recast(p, cid)
        elif action == "set":
            changed = False
            for k in ("gender", "age"):
                if k in body and str(body[k]) != p.characters[cid].get(k, ""):
                    p.characters[cid][k] = str(body[k])
                    changed = True
            if "gender" in body:
                p.characters[cid]["gender_by_user"] = True  # your word stands: the episodes' vote never overrules it
            if changed and p.characters[cid].get("house"):
                from .house import recast
                recast(p, cid)  # its house voice was made for the other gender or age
        else:
            bad(400, "unknown action")
        p.save()
        return {"ok": True}

    @app.get("/api/profiles/{slug}/rules")
    def rules_get(slug: str):
        p = _profile(slug)
        rules = p.data.get("rules") or {}
        return {"review": rules.get("review", ""), "habits": {**HABITS, **(rules.get("habits") or {})},
                "regions": rules.get("regions", []), "default_review": cfg.get("review.mode", "off")}

    @app.put("/api/profiles/{slug}/rules")
    def rules_put(slug: str, body: dict = Body(...)):
        p = _profile(slug)
        rules = p.data.setdefault("rules", {})
        if "review" in body:
            if body["review"] not in ("", "off", "unsure", "always"):
                bad(400, "review must be off, unsure or always")
            rules["review"] = body["review"]
        if isinstance(body.get("habits"), dict):
            rules["habits"] = {k: bool(v) for k, v in body["habits"].items() if k in HABITS}
        if isinstance(body.get("remove_regions"), list):
            from .recurring import rule_file
            gone = {str(x) for x in body["remove_regions"]}
            for rid in gone:
                rule_file(p, rid).unlink(missing_ok=True)
            rules["regions"] = [r for r in rules.get("regions", []) if r.get("id") not in gone]
        p.save()
        return {"ok": True}

    @app.get("/api/profiles/{slug}/ref")
    def ref_audio(slug: str, file: str):
        p = _profile(slug)
        target = (p.root / file).resolve()
        if p.root.resolve() not in target.parents or not target.exists():
            bad(404, "not found")
        return FileResponse(target, media_type="audio/wav" if target.suffix == ".wav" else "audio/flac")

    @app.put("/api/profiles/{slug}/glossary")
    def glossary_put(slug: str, source: str = Body(...), en: str = Body(...)):
        p = _profile(slug)
        e = p.glossary.setdefault(source.strip(), {"count": 0, "type": "term"})
        e.update({"en": en.strip(), "edited": True})
        p.save()
        return {"ok": True}

    @app.delete("/api/profiles/{slug}/glossary")
    def glossary_delete(slug: str, source: str = Query(...)):
        p = _profile(slug)
        p.glossary.pop(source, None)
        p.save()
        return {"ok": True}

    # Originals pending deletion ---------------------------------------------------------------
    @app.get("/api/originals")
    def originals_list():
        out = originals.listing(svc.store)
        # An original whose dub hasn't been checked yet: listen before deleting it.
        pending = {j["id"] for j in svc.store.list({J.DONE}) if (j.get("record") or {}).get("verify") == "pending"}
        for o in out["items"]:
            o["check_pending"] = o.get("job_id") in pending
        # Free space on the media shares (one entry per disk).
        seen, free = set(), []
        for m in cfg.media_roots:
            try:
                st = os.stat(m["path"])
                if st.st_dev in seen:
                    continue
                seen.add(st.st_dev)
                du = shutil.disk_usage(m["path"])
                free.append({"name": m["name"], "free": du.free, "total": du.total})
            except OSError:
                continue
        out["disks"] = free
        return out

    # Queue pause ------------------------------------------------------------------------------
    @app.get("/api/queue")
    def queue_state():
        return {"paused": svc.paused, "draining": svc.draining}

    @app.post("/api/queue")
    def queue_set(paused: bool = Body(..., embed=True)):
        svc.set_paused(paused)
        return {"paused": svc.paused}  # (resuming also ends a drain)

    # Restarting when idle: pause after this step, then wait until nothing runs.
    @app.post("/api/queue/drain")
    def queue_drain():
        return svc.drain()

    @app.get("/api/queue/idle")
    def queue_idle():
        return svc.idle()

    # Recent events, for the header's notifications -------------------------------------------------
    @app.get("/api/events")
    def events(limit: int = 30):
        out = []
        for j in svc.store.list():
            r = j.get("record") or {}
            name = Path(j["path"]).name
            if j["status"] == J.REVIEW:
                out.append({"t": r.get("paused_at") or j.get("started") or j.get("created"),
                            "kind": "subtitles" if r.get("needs_subtitles") else "review", "id": j["id"],
                            "name": name, "text": j.get("message") or "waiting for review"})
            elif j["status"] == J.DONE and j.get("finished"):
                v = r.get("verify")
                out.append({"t": j["finished"], "kind": "check" if v == "pending" else "done", "id": j["id"], "name": name,
                            "text": "dubbed: ready to check" if v == "pending" else (j.get("message") or "dubbed")})
            elif j["status"] in (J.FAILED, J.SKIPPED) and j.get("finished"):
                out.append({"t": j["finished"], "kind": j["status"], "id": j["id"], "name": name, "text": j.get("message", "")})
        out.sort(key=lambda e: -(e["t"] or 0))
        return out[:limit]

    # Bazarr ------------------------------------------------------------------------------------
    @app.post("/api/bazarr/test")
    def bazarr_test(url: str = Body("", embed=True)):
        from .subtitles.bazarr import Bazarr
        url = (url or cfg.get("subtitles.providers.bazarr.url", "") or "").strip()
        key = cfg.get("subtitles.providers.bazarr.api_key", "") or ""
        if not url:
            return {"ok": False, "message": "enter Bazarr's address first"}
        if not key or key.startswith("${"):
            return {"ok": False, "message": "no Bazarr API key is set (Keys, below)"}
        bz = Bazarr(url, key, timeout=8)
        try:
            st = bz.status()
            return {"ok": True, "message": f"connected to Bazarr {st.get('bazarr_version', '')}".strip()}
        except Exception as exc:
            text = str(exc)
            if "401" in text or "403" in text:
                text = "Bazarr refused the API key"
            return {"ok": False, "message": text[:200]}
        finally:
            bz.close()

    @app.post("/api/originals/scan")
    def originals_scan():
        return {"added": originals.scan(svc.store, svc.media_roots())}

    @app.post("/api/originals/{oid}/restore")
    def originals_restore(oid: int):
        try:
            return {"message": originals.restore(svc.store, oid)}
        except Exception as exc:
            bad(400, str(exc))

    @app.post("/api/originals/delete")
    def originals_delete(ids: list[int] = Body(...), confirm: bool = Body(False)):
        if not confirm:
            bad(400, "confirmation required")
        n, freed = originals.delete(svc.store, ids)
        return {"deleted": n, "freed": freed}

    # Models --------------------------------------------------------------------------------
    @app.get("/api/models")
    def models():
        return installer.listing()

    @app.post("/api/models/install")
    def models_install(names: list[str] = Body(default_factory=list, embed=True)):
        try:
            started = [installer.request(n) or n for n in names] if names else installer.request_missing()
        except KeyError as exc:
            bad(404, f"unknown model {exc}")
        return {"queued": started}

    @app.get("/api/models/{name}/log", response_class=PlainTextResponse)
    def models_log(name: str):
        return installer.log(name)

    @app.post("/api/voices/design")
    def voices_design(force: bool = Body(False, embed=True)):
        from .voices import design_library
        installer.logs.setdefault("voicedesign", collections.deque(maxlen=400))
        threading.Thread(target=lambda: _safe(design_library, cfg, force=force,
                                              log=installer.logs["voicedesign"].append), daemon=True).start()
        return {"started": True}

    # Settings --------------------------------------------------------------------------------
    @app.get("/api/settings")
    def settings():
        return {"overrides": _redact(cfg.user_overrides()), "effective": _redact(cfg.data),
                "secrets": {n: n in cfg.secret_names() for n in SECRET_NAMES}}

    @app.post("/api/settings")
    def save_settings(overrides: dict = Body(..., embed=True)):
        current = cfg.user_overrides()
        overrides = _unredact(overrides, current)
        # Media folders and paths are set in config.yaml by hand, never through the page:
        # they decide what the app may read and write.
        for k in LOCKED_SETTINGS:
            overrides.pop(k, None)
            if k in current:
                overrides[k] = current[k]
        problem = check_shape(overrides)
        if problem:
            bad(400, problem)
        cfg.save_overrides(overrides)
        return {"ok": True, "note": "saved; restart the container to apply"}

    @app.post("/api/secrets")
    def save_secret(name: str = Body(...), value: str = Body("")):
        if name not in SECRET_NAMES:
            bad(400, "unknown secret")
        cfg.save_secret(name, value)
        return {"ok": True}

    # Listening pages -------------------------------------------------------------------------
    # Review pages (comparison tests, preview dubs) are written to <work>/listen on the server
    # and opened from there; they are deleted when the review is over.
    # A page that loads /listen-feedback.js gets an Acceptable/Poor choice and a comment
    # per row, saved next to the page as feedback.json.
    feedback_lock = threading.Lock()

    def listen_path(rel: str) -> Path:
        root = (cfg.work / "listen").resolve()
        target = (root / rel).resolve()
        if not target.is_relative_to(root) or not target.exists():
            bad(404, "not found")
        return target

    def feedback_file(page: str) -> Path:
        d = listen_path(page.strip("/"))
        if not d.is_dir() or d == (cfg.work / "listen").resolve():
            bad(404, "not a listening page")
        return d / "feedback.json"

    @app.get("/api/listen/feedback")
    def get_feedback(page: str):
        f = feedback_file(page)
        return json.loads(f.read_text()) if f.exists() else {}

    @app.post("/api/listen/feedback")
    def save_feedback(page: str = Body(...), item: str = Body(...), verdict: str = Body(""),
                      comment: str = Body("")):
        if verdict not in ("", "acceptable", "poor") or not 0 < len(item) <= 100 or len(comment) > 4000:
            bad(400, "bad feedback")
        f = feedback_file(page)
        with feedback_lock:
            data = json.loads(f.read_text()) if f.exists() else {}
            if verdict or comment.strip():
                data[item] = {"verdict": verdict, "comment": comment.strip(),
                              "at": time.strftime("%Y-%m-%d %H:%M:%S")}
            else:
                data.pop(item, None)
            tmp = f.with_suffix(".tmp")
            tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1))
            tmp.replace(f)
        return {"ok": True}

    @app.get("/listen/{rel:path}")
    def listen(request: Request, rel: str = ""):
        target = listen_path(rel)
        if target.is_file():
            return FileResponse(target)
        if not request.url.path.endswith("/"):
            return RedirectResponse(request.url.path + "/")  # relative links need the slash
        if (target / "index.html").is_file():
            return FileResponse(target / "index.html")
        entries = sorted(p for p in target.iterdir() if not p.name.startswith("."))
        items = "".join(f'<li><a href="{html.escape(p.name)}{"/" if p.is_dir() else ""}">{html.escape(p.name)}</a></li>'
                        for p in entries)
        title = html.escape("listen/" + rel)
        return HTMLResponse(f"<!doctype html><meta charset=utf-8><title>{title}</title>"
                            f"<style>body{{font:15px system-ui;margin:20px}}</style><h1>{title}</h1>"
                            f"<ul>{items or '<li>nothing here</li>'}</ul>")

    @app.middleware("http")
    async def _no_stale_ui(request, call_next):
        # The UI is plain files; make browsers re-check them so an update shows at once.
        resp = await call_next(request)
        if not request.url.path.startswith("/api/"):
            resp.headers["Cache-Control"] = "no-cache"
        return resp

    if WEB_DIR.exists():
        app.mount("/", StaticFiles(directory=str(WEB_DIR), html=True), name="web")
    return app


def _safe(fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except Exception as exc:
        log = kwargs.get("log")
        if log:
            log(f"FAILED: {exc}")


def _secret_key(k) -> bool:
    return any(s in str(k).lower() for s in ("key", "password", "token", "secret"))


def _unredact(new, old):
    """Put back stored values the page only saw as the redaction mark."""
    if isinstance(new, dict):
        old = old if isinstance(old, dict) else {}
        return {k: (old.get(k) if v == REDACTED and _secret_key(k) else _unredact(v, old.get(k)))
                for k, v in new.items()}
    if isinstance(new, list):
        old = old if isinstance(old, list) else []
        return [_unredact(v, old[i] if i < len(old) else None) for i, v in enumerate(new)]
    return new


def _redact(d):
    if isinstance(d, dict):
        return {k: (REDACTED if _secret_key(k) and v and not _is_var(v) else _redact(v))
                for k, v in d.items()}
    if isinstance(d, list):
        return [_redact(v) for v in d]
    return d
