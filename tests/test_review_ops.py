"""Review and queue operations: an earlier review of the same file reused, a redub that
keeps what didn't change, running again from a step, Cancel keeping the work, pausing for
a restart, learning from speaker changes and show rules anywhere in an episode."""

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

import synth
from aidub import corrections, jobs as J, lines as L, profiles, recurring, review
from aidub.api import create_app
from aidub.service import Service

needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")


@pytest.fixture
def client(cfg):
    svc = Service(cfg)  # not started: tests drive the queue directly
    return TestClient(create_app(cfg, svc)), svc


def _takes_logged(work: Path, after: str = "") -> int:
    """How many takes voicing asked for (after a line of the job log), from "takes: 12/12"."""
    log = (work / "job.log").read_text()
    log = log.split(after, 1)[1] if after else log
    return max([int(x.rsplit("/", 1)[1]) for x in log.splitlines() if "] takes: " in x] or [0])


# 1. An earlier review of the same file -------------------------------------------------------------
def test_latest_corrections_match_by_name_and_length(tmp_path):
    d = corrections.folder(tmp_path)
    d.mkdir(parents=True)
    rows = [{"name": "Ep 01.mkv", "job": 1, "saved": 10, "duration": 1400.0, "decisions": {"regions": [1]}},
            {"name": "Ep 01.mkv", "job": 2, "saved": 20, "duration": 1400.5, "decisions": {"regions": [2]}},
            {"name": "Ep 01.mkv", "job": 3, "saved": 30, "duration": 1300.0, "decisions": {"regions": [3]}},  # another cut
            {"name": "Ep 01.mkv", "job": 4, "saved": 40, "duration": 1400.0},                                 # never reviewed
            {"name": "Ep 02.mkv", "job": 5, "saved": 50, "duration": 1400.0, "decisions": {"regions": [5]}}]
    for r in rows:
        (d / f"job-{r['job']}.json").write_text(json.dumps(r))
    assert corrections.latest_for(tmp_path, "Ep 01.mkv", 1400.0)["job"] == 2
    assert corrections.latest_for(tmp_path, "Ep 01.mkv")["job"] == 3          # length unknown: the newest
    assert corrections.latest_for(tmp_path, "Ep 03.mkv") is None


def test_line_choices_follow_the_line_by_time_and_words():
    lines = [L.Line(id=1, start=10.0, end=12.0, source_text="おはよう"), L.Line(id=2, start=12.5, end=15.0, source_text="行こうか")]
    assert review.match_line({"start": 10.1, "end": 12.1, "source_text": "おはよう"}, lines).id == 1
    assert review.match_line({"start": 12.4, "end": 15.0, "source_text": "行こうかな"}, lines).id == 2   # a word heard differently
    assert review.match_line({"start": 12.4, "end": 15.0, "source_text": "全然違う言葉です"}, lines) is None
    assert review.match_line({"start": 30.0, "end": 31.0, "source_text": "おはよう"}, lines) is None


def test_reused_choices_survive_a_save_and_undo_clears_the_marker(tmp_path):
    work = tmp_path / "job-1"
    work.mkdir()
    review.save_decisions(work, {"regions": [], "cues": {"12.00": "keep"}, "lines": {}, "locked": [],
                                 "reused": {"job": 7, "count": 1, "cues": ["12.00"]}})
    review.save_decisions(work, {"regions": [], "cues": {"12.00": "keep"}, "lines": {}})  # the page's own save
    assert review.load_decisions(work)["reused"]["job"] == 7
    review.save_decisions(work, {"regions": [], "cues": {}, "lines": {}, "reused": None})  # Undo
    assert "reused" not in review.load_decisions(work)


@needs_ffmpeg
def test_redo_from_the_check_page_starts_from_the_earlier_review(client, cfg, media_root):
    c, svc = client
    ep = synth.episode(media_root / "Again Show - S01E01.mkv")
    jid = c.post("/api/jobs", json={"paths": [str(ep)], "review": "always"}).json()["added"][0]
    svc.run_one(svc.store.next_queued())
    r = c.get(f"/api/jobs/{jid}/review").json()
    spoken = [ln for ln in r["lines"] if ln["kind"] == "speech"]
    first, second = spoken[0], spoken[-1]
    choice = {"regions": [{"id": "u-1", "start": first["start"] - 0.05, "end": first["end"] + 0.05, "kind": "song",
                           "action": "keep", "source": "user"}],
              "cues": {}, "lines": {str(second["id"]): {"character": "own"}}}
    assert c.post(f"/api/jobs/{jid}/review/start", json=choice).status_code == 200
    svc.run_one(svc.store.next_queued())
    assert svc.store.get(jid)["status"] == J.DONE
    saved = corrections.latest_for(cfg.appdata, ep.name)
    assert saved["job"] == jid and saved["duration"] > 10 and saved["decisions"]["lines"]
    # Redo from the check page: the original back, a new job, which stops for review with the
    # earlier choices already made.
    out = c.post(f"/api/jobs/{jid}/verify", json={"verdict": "redo"}).json()
    new = int(out["message"].rsplit("job ", 1)[1].rstrip(")"))
    svc.run_one(svc.store.next_queued())
    assert svc.store.get(new)["status"] == J.REVIEW
    v = c.get(f"/api/jobs/{new}/review").json()
    dec = v["decisions"]
    assert dec["reused"]["job"] == jid and dec["reused"]["count"] == 2
    assert dec["regions"][0]["action"] == "keep" and dec["regions"][0]["source"] == "user"
    again = next(ln for ln in v["lines"] if ln["kind"] == "speech" and abs(ln["start"] - second["start"]) < 0.3)
    assert dec["lines"][str(again["id"])]["character"] == "own"
    assert {"speaker", "scene"} <= set(again)   # the page needs both to move a voice's other lines


# 2. A redub keeps what didn't change ------------------------------------------------------------------
@needs_ffmpeg
def test_a_redub_keeps_the_takes_of_lines_nothing_changed(client, cfg, media_root):
    c, svc = client
    ep = synth.episode(media_root / "Keep Show - S01E01.mkv")
    jid = c.post("/api/jobs", json={"paths": [str(ep)], "review": "off"}).json()["added"][0]
    svc.run_one(svc.store.next_queued())
    work = cfg.work / f"job-{jid}"
    first_round = _takes_logged(work)
    r = c.get(f"/api/jobs/{jid}/review").json()
    voiced = [ln for ln in r["lines"] if ln["kind"] == "speech" and ln["en"] and ln["outcome"] != "japanese"]
    assert len(voiced) >= 2
    first = voiced[0]
    choice = {"regions": [{"start": first["start"] - 0.05, "end": first["end"] + 0.05, "kind": "song",
                           "action": "keep", "source": "user"}], "cues": {}, "lines": {}}
    # The page asks first how many lines are voiced again.
    plan = c.post(f"/api/jobs/{jid}/review/redub-plan", json=choice).json()
    assert plan["kept"] >= 1 and plan["again"] >= 1
    assert c.post(f"/api/jobs/{jid}/review/redub-plan", json={"regions": [], "cues": {}, "lines": {}}).json()["kept"] > plan["kept"]
    assert c.post(f"/api/jobs/{jid}/review/redub", json=choice).status_code == 200
    assert (work / "review" / review.PREV_LINES).exists() and (work / "review" / review.PREV_TAKES).is_dir()
    assert not (work / "lines").exists()
    svc.run_one(svc.store.next_queued())
    j = svc.store.get(jid)
    assert j["status"] == J.DONE, j["message"]
    state = json.loads((work / "state.json").read_text())
    kept = set(state["data"][review.KEPT_DUB])
    assert kept and first["id"] not in kept
    assert j["record"]["qc"]["review"]["kept_from_last_dub"] == len(kept)
    assert not (work / "review" / review.PREV_LINES).exists()    # what wasn't kept is gone
    # Only the lines that changed or weren't kept were voiced again.
    assert first_round and _takes_logged(work, after="redub: ") < first_round


def test_carry_over_needs_the_line_unchanged(cfg, tmp_path):
    """Same id, times and words, speech, speaker and voice, no new English, no changed region."""
    from aidub.job import Job
    job = Job(cfg, 1, tmp_path / "ep.mkv", None, {})
    rv = review.folder(job.work)
    prev = [L.Line(id=i, start=i * 3.0, end=i * 3.0 + 2, character="c1", voice="v.flac", en=f"Line {i}.", take=f"t{i}.wav",
                   source_text=f"台詞{i}") for i in range(1, 6)]
    L.save(prev, rv / review.PREV_LINES)
    for ln in prev:
        (rv / review.PREV_TAKES / f"{ln.id:05d}").mkdir(parents=True)
        (rv / review.PREV_TAKES / f"{ln.id:05d}" / "take_0.wav").write_bytes(b"x")
    (rv / review.PREV_DECISIONS).write_text(json.dumps({"regions": [], "cues": {}, "lines": {"4": {"en": "Old."}}}))
    now = [L.Line(id=p.id, start=p.start, end=p.end, character=p.character, voice=p.voice, source_text=p.source_text)
           for p in prev]
    now[0].character = "c2"                         # 1: another speaker now
    now[1].kind = L.SONG                            # 2: kept as a song now
    d = {"regions": [{"start": 8.5, "end": 11.5, "kind": "song", "action": "keep"}],   # 3: inside a new region
         "cues": {}, "lines": {"4": {"en": "New words."}}}                              # 4: your new English
    kept = review.carry_over(job, now, d)
    assert kept == {5}
    five = now[4]
    assert five.en == "Line 5." and five.en_from == "kept" and five.take == "t5.wav"
    assert (job.work / "lines" / "00005" / "take_0.wav").exists() and not (job.work / "lines" / "00004").exists()
    assert review.kept_from_last_dub(job) == {5}
    assert not (rv / review.PREV_TAKES).exists()


# 3. Running again from a step --------------------------------------------------------------------------
@needs_ffmpeg
def test_run_again_from_a_step(client, cfg, media_root):
    import hashlib
    from aidub import originals
    c, svc = client
    ep = synth.episode(media_root / "Rerun Show - S01E01.mkv")
    digest = hashlib.sha256(ep.read_bytes()).hexdigest()
    jid = c.post("/api/jobs", json={"paths": [str(ep)], "review": "off"}).json()["added"][0]
    svc.run_one(svc.store.next_queued())
    assert svc.store.get(jid)["status"] == J.DONE
    assert c.post(f"/api/jobs/{jid}/rerun", json={"from": "nonsense"}).status_code == 409
    assert c.post(f"/api/jobs/{jid}/rerun", json={"from": "mix"}).status_code == 200
    j = svc.store.get(jid)
    assert j["status"] == J.QUEUED and "Mix" in j["message"]
    assert hashlib.sha256(ep.read_bytes()).hexdigest() == digest and not originals.aside_name(ep).exists()
    state = json.loads((cfg.work / f"job-{jid}" / "state.json").read_text())
    assert "condense" in state["done"] and "mix" not in state["done"] and "deliver" not in state["done"]
    assert c.post(f"/api/jobs/{jid}/rerun", json={"from": "mix"}).status_code == 409   # already queued
    svc.run_one(svc.store.next_queued())
    j = svc.store.get(jid)
    assert j["status"] == J.DONE and j["record"]["verify"] == "pending", j["message"]
    # From 'Deliver' (to deliver the subtitles again): the mix was cleaned away, so from the mix.
    assert c.post(f"/api/jobs/{jid}/rerun", json={"from": "deliver"}).status_code == 200
    assert "Mix" in svc.store.get(jid)["message"]
    svc.run_one(svc.store.next_queued())
    j = svc.store.get(jid)
    assert j["status"] == J.DONE and j["record"]["verify"] == "pending", j["message"]
    # From the English script: back to the lines as they reached the review.
    assert c.post(f"/api/jobs/{jid}/rerun", json={"from": "translate"}).status_code == 200
    state = json.loads((cfg.work / f"job-{jid}" / "state.json").read_text())
    assert "voicebank" in state["done"] and "review" not in state["done"] and "translate" not in state["done"]
    svc.run_one(svc.store.next_queued())
    assert svc.store.get(jid)["status"] == J.DONE


# 4. Cancel keeps the working folder ---------------------------------------------------------------------
@needs_ffmpeg
def test_cancel_keeps_the_work_and_remove_deletes_it(client, cfg, media_root):
    c, svc = client
    ep = synth.episode(media_root / "Stop Show - S01E01.mkv")
    jid = c.post("/api/jobs", json={"paths": [str(ep)], "review": "always"}).json()["added"][0]
    svc.run_one(svc.store.next_queued())
    assert svc.store.get(jid)["status"] == J.REVIEW
    work = cfg.work / f"job-{jid}"
    assert c.post(f"/api/jobs/{jid}/cancel").status_code == 200
    j = svc.store.get(jid)
    assert j["status"] == J.CANCELLED and work.exists() and "Retry" in j["message"]
    hist = {x["id"]: x for x in c.get("/api/jobs", params={"view": "history"}).json()}
    assert hist[jid]["work_bytes"] > 0                        # the history shows what Remove frees
    # Retry carries on from the last finished step: the analysis isn't done again.
    svc.retry(jid)
    svc.run_one(svc.store.next_queued())
    assert svc.store.get(jid)["status"] == J.REVIEW
    assert sum(x.endswith("[ingest] Ingest") for x in (work / "job.log").read_text().splitlines()) == 1
    svc.cancel(jid)
    assert c.delete(f"/api/jobs/{jid}").status_code == 200
    assert not work.exists() and svc.store.get(jid) is None


# 5. Pausing for a restart ---------------------------------------------------------------------------------
@needs_ffmpeg
def test_pause_after_this_step_for_a_restart(client, cfg, media_root, monkeypatch):
    from aidub import pipeline
    c, svc = client
    ep = synth.episode(media_root / "Drain Show - S01E01.mkv")
    jid = c.post("/api/jobs", json={"paths": [str(ep)], "review": "off"}).json()["added"][0]
    i = pipeline.STEP_NAMES.index("scenes")
    name, title, fn = pipeline.STEPS[i]

    def scenes_then_drain(job):  # the deploy script asks for a restart while this step runs
        fn(job)
        c.post("/api/queue/drain")
        assert c.get("/api/queue/idle").json()["idle"] is False

    steps = list(pipeline.STEPS)
    steps[i] = (name, title, scenes_then_drain)
    monkeypatch.setattr(pipeline, "STEPS", steps)
    svc.run_one(svc.store.next_queued())
    j = svc.store.get(jid)
    assert j["status"] == J.QUEUED and "restart" in j["message"]
    state = json.loads((cfg.work / f"job-{jid}" / "state.json").read_text())
    assert state["done"][-1] == "scenes"                    # saved up to the step that was running
    idle = c.get("/api/queue/idle").json()
    assert idle["idle"] is True and idle["draining"] is True and idle["running"] is None
    assert c.get("/api/queue").json() == {"paused": True, "draining": True}
    # After the restart the queue is as it was before the drain (not paused).
    Service(cfg)._end_drain()
    assert c.get("/api/queue").json() == {"paused": False, "draining": False}


# 7. Learning from speaker changes ---------------------------------------------------------------------------
def _unit(v):
    v = np.asarray(v, dtype=np.float32)
    return (v / np.linalg.norm(v)).tolist()


def test_a_line_moved_to_another_speaker_is_remembered(tmp_path):
    prof = profiles.Profiles(tmp_path).get_or_create("Learn Show")
    a = prof.new_character("Aki", embedding=_unit([1, 0, 0, 0]))
    b = prof.new_character("Ben", embedding=_unit([0, 1, 0, 0]))
    voice = _unit([0.9, 0.1, 0.42, 0])        # sounds most like Aki overall ...
    assert prof.match(voice, 0.5)[0] == a
    prof.note_move(a, b, voice, episode="E01.mkv", line=12)  # ... but you said it is Ben
    assert prof.match(voice, 0.5)[0] == b
    assert prof.match(_unit([1, 0, 0, 0]), 0.5)[0] == a      # Aki's own voice is still Aki
    prof.note_move(a, b, voice, episode="E01.mkv", line=12)  # the same line again: one note
    assert len(prof.characters[b]["examples"]) == 1 and len(prof.characters[a]["not_examples"]) == 1
    prof.note_move(b, a, voice, episode="E01.mkv", line=12)  # moved back: it isn't "not Aki" any more
    assert not prof.characters[a]["not_examples"] and prof.characters[b]["not_examples"]
    prof.merge(a, b)
    assert not prof.characters[a]["not_examples"]            # a move between the two says nothing now


def test_review_apply_learns_from_a_speaker_change(cfg, tmp_path):
    from aidub.job import Job
    prof = profiles.Profiles(cfg.appdata).get_or_create("Apply Show")
    a = prof.new_character("Aki", embedding=_unit([1, 0, 0, 0]))
    b = prof.new_character("Ben", embedding=_unit([0, 1, 0, 0]))
    prof.save()
    job = Job(cfg, 5, tmp_path / "Apply Show - 01.mkv", prof, {})
    job.set("diarization", {"segments": [{"start": 0.0, "end": 3.0, "speaker": "S1", "emb": _unit([0.9, 0.1, 0.42, 0])},
                                          {"start": 3.0, "end": 6.0, "speaker": "S2", "emb": _unit([0, 0, 0, 1])}]})
    lines = [L.Line(id=1, start=0.5, end=2.5, speaker="S1", character=a, source_text="はい"),
             L.Line(id=2, start=3.5, end=5.5, speaker="S2", character=a, source_text="うん")]
    n = review.apply(job, lines, {"regions": [], "cues": {}, "lines": {"1": {"character": b}}})
    assert n == 1 and lines[0].character == b
    saved = profiles.Profiles(cfg.appdata).get(prof.slug)
    ex = saved.characters[b]["examples"][0]
    assert ex["line"] == 1 and ex["episode"] == "Apply Show - 01.mkv" and ex["from"] == a
    assert saved.characters[a]["not_examples"][0]["to"] == b
    assert np.allclose(ex["embedding"], _unit([0.9, 0.1, 0.42, 0]), atol=1e-4)  # the voice of S1 under the line


# 8. Show rules anywhere in an episode ---------------------------------------------------------------------------
def test_windows_cover_the_whole_episode():
    w = recurring.windows(1500.0)
    assert w[0] == (0.0, 600.0) and w[-1][0] + w[-1][1] == 1500.0
    assert all(b[0] < a[0] + a[1] - 100 for a, b in zip(w, w[1:]))  # overlapping
    assert recurring.windows(300.0) == [(0.0, 300.0)]


def test_a_show_rule_is_found_mid_episode(cfg, tmp_path, monkeypatch):
    import soundfile as sf
    from aidub.job import Job
    monkeypatch.setattr(recurring, "RULE_WINDOW_S", 80.0)
    monkeypatch.setattr(recurring, "RULE_OVERLAP_S", 35.0)
    prof = profiles.Profiles(cfg.appdata).get_or_create("Rule Show")
    rng = np.random.default_rng(3)
    song = rng.standard_normal(30 * recurring.SR).astype(np.float32) * 0.3

    def episode(n: int, at: float, seconds: float = 200.0) -> Job:
        job = Job(cfg, n, tmp_path / f"Rule Show - 0{n}.mkv", prof, {})
        x = rng.standard_normal(int(seconds * recurring.SR)).astype(np.float32) * 0.3
        x[int(at * recurring.SR):int(at * recurring.SR) + len(song)] = song
        sf.write(str(job.path("audio", "source.wav")), x, recurring.SR)
        job.set("ingest", {"duration": seconds})
        return job

    one = episode(1, 20.0)
    recurring.save_rule(one, 20.0, 50.0, "song", "Insert song")
    two = episode(2, 110.0)        # the same song, mid-episode (where openings and endings never are)
    found = recurring.match_rules(two)
    assert len(found) == 1
    a, b, rule = found[0]
    assert abs(a - 110.0) < 2.0 and abs(b - 140.0) < 2.0 and rule["label"] == "Insert song"


def test_a_redub_that_cant_put_the_original_back_moves_nothing(client, cfg, media_root):
    # The Old Woman with the Knife: an older dub sat where the current one goes, the first try
    # stopped after its takes were set aside, and the second try found none to keep.
    c, svc = client
    ep = synth.episode(media_root / "Stuck Show - S01E01.mkv")
    jid = c.post("/api/jobs", json={"paths": [str(ep)], "review": "off"}).json()["added"][0]
    svc.run_one(svc.store.next_queued())
    work = cfg.work / f"job-{jid}"
    choice = {"regions": [], "cues": {}, "lines": {}}
    in_the_way = ep.with_name(ep.name + ".aidub-dubbed")
    in_the_way.write_bytes(b"an older dub")
    assert c.post(f"/api/jobs/{jid}/review/redub", json=choice).status_code != 200
    assert (work / "lines").is_dir() and not (work / "review" / review.PREV_TAKES).exists()  # nothing moved
    in_the_way.unlink()
    assert c.post(f"/api/jobs/{jid}/review/redub", json=choice).status_code == 200
    assert (work / "review" / review.PREV_LINES).exists() and (work / "review" / review.PREV_TAKES).is_dir()


def test_setting_the_last_dub_aside_twice_keeps_the_first(tmp_path):
    work = tmp_path / "job"
    (work / "lines" / "00001").mkdir(parents=True)
    (work / "lines" / "00001" / "take_0.wav").write_bytes(b"x")
    L.save([L.Line(id=1, start=0, end=1, en="Hi.", take=str(work / "lines/00001/take_0.wav"))], work / "lines.json")
    assert review.keep_last_dub(work, {}) == 1
    assert review.keep_last_dub(work, {}) == 1     # a second try: the takes set aside stay
    assert (work / "review" / review.PREV_TAKES / "00001" / "take_0.wav").exists()
