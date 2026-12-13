"""What you type for a line stays: the Redo list is kept with the job, a page left open doesn't
put older English back, and your words are said as you wrote them."""

import json
import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from aidub import fit as F
from aidub import lines as L
from aidub import review
from aidub import speak as S
from aidub.api import create_app
from aidub.service import Service
from test_check_lines import _dubbed

needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")


@pytest.fixture
def client(cfg):
    svc = Service(cfg)
    return TestClient(create_app(cfg, svc)), svc


@needs_ffmpeg
def test_the_redo_list_outlives_the_page_and_a_redo_of_other_lines(client, cfg, media_root):
    c, svc = client
    jid, spoken = _dubbed(c, svc, media_root, "List Show - S01E01.mkv")
    work = cfg.work / f"job-{jid}"
    a, b = str(spoken[0]["id"]), str(spoken[1]["id"])
    url = f"/api/jobs/{jid}/review"
    put = lambda ch: c.put(url + "/redo", json={"changes": ch})
    assert put({a: {"en": "Typed for a.", "typed": True, "junk": 1}}).status_code == 200
    assert put({b: {"en": "Typed for b."}}).status_code == 200  # another page: only what it changed
    want = {a: {"en": "Typed for a.", "typed": True}, b: {"en": "Typed for b."}}
    assert c.get(url).json()["redo"] == want and c.get(f"/api/jobs/{jid}/verify").json()["redo"] == want
    old_page = c.get(url).json()["decisions"]
    assert c.post(f"/api/jobs/{jid}/lines/redo", json={"lines": {a: {"en": "Typed for a."}}}).status_code == 200
    assert put({"999": {"remove": True}}).status_code == 200 and put({"999": None}).status_code == 200  # while it runs
    svc.run_one(svc.store.next_queued())
    assert c.get(url).json()["redo"] == {b: {"en": "Typed for b."}}
    # A page open since before that redo saves what it knew: the new English stays.
    old_page["lines"] = {b: {"character": "x"}}
    assert c.put(url, json=old_page).status_code == 200
    d = review.load_decisions(work)
    assert d["lines"][a]["en"] == "Typed for a." and d["lines"][b] == {"character": "x"}
    # Opened since, it can take it out again.
    assert c.put(url, json={**c.get(url).json()["decisions"], "lines": {}}).status_code == 200
    assert review.load_decisions(work)["lines"] == {}
    # A redub of the whole film says what's on the list too.
    assert c.post(url + "/redub", json=c.get(url).json()["decisions"]).status_code == 200
    assert review.load_decisions(work)["lines"][b]["en"] == "Typed for b." and review.load_redo(work) == {}
    svc.run_one(svc.store.next_queued())
    ln = {x.id: x for x in L.load(work / "lines.json")}[int(b)]
    assert ln.en == "Typed for b." and ln.take
    assert put({"x": {}}).status_code == 400 and c.put("/api/jobs/999/review/redo", json={"changes": {}}).status_code == 404


@needs_ffmpeg
def test_voicing_a_line_again_says_the_english_you_gave_it(client, cfg, media_root):
    c, svc = client
    jid, spoken = _dubbed(c, svc, media_root, "Back Show - S01E01.mkv")
    work, lid = cfg.work / f"job-{jid}", spoken[0]["id"]
    redo = lambda ch: c.post(f"/api/jobs/{jid}/lines/redo", json={"lines": {str(lid): ch}})
    assert redo({"en": "My own words."}).status_code == 200
    svc.run_one(svc.store.next_queued())
    lines = L.load(work / "lines.json")
    for ln in lines:
        if ln.id == lid:
            ln.en, ln.en_from = "Reworded.", "kept"
    L.save(lines, work / "lines.json")
    assert redo({}).status_code == 200
    ln = {x.id: x for x in L.load(work / "lines.json")}[lid]
    assert ln.en == "My own words." and ln.en_from == "user"


def test_your_english_is_said_however_long_and_though_no_take_passed(tmp_path, monkeypatch):
    class Job:
        cfg = type("C", (), {"get": staticmethod(lambda k, d=None: d)})()
        state = {"scenes": {"cuts": []}, "ingest": {"duration": 60.0}}
        def __getitem__(self, k): return self.state[k]
        def log(self, *a): pass
    made = []
    monkeypatch.setattr(S, "_passes", lambda s, cfg: False)
    monkeypatch.setattr(S, "_line_dir", lambda job, ln: tmp_path)
    monkeypatch.setattr(S.F, "time_stretch", lambda p, out, t: made.append((Path(p).name, t)))
    monkeypatch.setattr(S.media, "duration", lambda p: 9.0)
    rules = F.FitRules()
    for who, kept in (("user", ""), ("script", "too long")):
        (tmp_path / "take_0.wav").write_bytes(b"x")
        (tmp_path / "take_1.wav").write_bytes(b"x")
        ln = L.Line(id=1, start=1, end=2, kind=L.SPEECH, source_text="x", en="Mine.", en_from=who, fallback="too long")
        ln.take_scores = {str(tmp_path / "take_0.wav"): {"wer": 0.8}, str(tmp_path / "take_1.wav"): {"wer": 0.5}}
        nxt = L.Line(id=2, start=3, end=4, kind=L.SPEECH, source_text="y", en="Y.")
        S._force_fit(Job(), [ln, nxt], {}, {}, rules)
        assert ln.fallback == kept and ln.en == "Mine."
    assert [m[0] for m in made] == ["take_1.wav"]
