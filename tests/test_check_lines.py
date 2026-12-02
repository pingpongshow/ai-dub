"""The check page's line fixes: a line taken out of the dub, English typed for a line left
in the original, and every line kept in the original that says real words is flagged,
in the film's own language ("Kept in Korean", not "Left in Japanese")."""

import json
import shutil

import pytest
from fastapi.testclient import TestClient

import synth
from aidub import jobs as J
from aidub import lines as L
from aidub import review, verify
from aidub.api import create_app
from aidub.service import Service

needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")


@pytest.fixture
def client(cfg):
    svc = Service(cfg)  # not started: tests drive the queue directly
    return TestClient(create_app(cfg, svc)), svc


def _dubbed(c, svc, media_root, name):
    ep = synth.episode(media_root / name)
    jid = c.post("/api/jobs", json={"paths": [str(ep)], "review": "off"}).json()["added"][0]
    svc.run_one(svc.store.next_queued())
    assert svc.store.get(jid)["status"] == J.DONE
    spoken = [ln for ln in c.get(f"/api/jobs/{jid}/review").json()["lines"] if ln["kind"] == "speech" and ln["en"]]
    assert len(spoken) >= 2
    return jid, spoken


def _mixed(work):
    return [x for x in (work / "job.log").read_text().splitlines() if "mixed " in x and " dubbed lines" in x]


@needs_ffmpeg
def test_a_line_taken_out_keeps_the_original_and_the_dub_is_mixed_again(client, cfg, media_root):
    c, svc = client
    jid, spoken = _dubbed(c, svc, media_root, "Out Show - S01E01.mkv")
    work = cfg.work / f"job-{jid}"
    one = spoken[0]
    mixes = len(_mixed(work))
    res = c.post(f"/api/jobs/{jid}/lines/redo", json={"lines": {str(one["id"]): {"remove": True}}})
    assert res.status_code == 200, res.text
    assert "taking 1 line out of the dub" in res.json()["message"]
    state = json.loads((work / "state.json").read_text())
    assert "mix" not in state["done"] and str(one["id"]) not in state["data"].get("redo_rounds", {})
    svc.run_one(svc.store.next_queued())
    j = svc.store.get(jid)
    assert j["status"] == J.DONE and j["record"]["verify"] == "pending", j["message"]
    ln = {x.id: x for x in L.load(work / "lines.json")}[one["id"]]
    assert ln.kind == L.WORDLESS and ln.kept_why == review.REMOVED and ln.decided == "keep" and not ln.take
    assert not list((work / "lines" / f"{one['id']:05d}").glob("take_*.wav"))
    # Nothing was voiced, but the dub was put together again without it.
    assert len(_mixed(work)) == mixes + 1
    r = c.get(f"/api/jobs/{jid}/review").json()
    assert next(x for x in r["lines"] if x["id"] == one["id"])["outcome"] == "removed"
    # Kept for a redub of the whole episode; not flagged as left in the original.
    assert r["decisions"]["lines"][str(one["id"])] == {"remove": True}
    v = c.get(f"/api/jobs/{jid}/verify").json()
    assert not [m for m in v["moments"] if m.get("line") == one["id"] and m["kind"] == "kept"]
    # Dubbed again, with the English it had: back in.
    res = c.post(f"/api/jobs/{jid}/lines/redo", json={"lines": {str(one["id"]): {"en": "Back in the dub."}}})
    assert res.status_code == 200, res.text
    assert "remove" not in json.loads((work / "review" / "decisions.json").read_text())["lines"][str(one["id"])]
    svc.run_one(svc.store.next_queued())
    ln = {x.id: x for x in L.load(work / "lines.json")}[one["id"]]
    assert ln.kind == L.SPEECH and ln.take and ln.en == "Back in the dub."


@needs_ffmpeg
def test_english_typed_for_a_line_kept_as_a_sound_dubs_it(client, cfg, media_root):
    c, svc = client
    jid, spoken = _dubbed(c, svc, media_root, "Kept Show - S01E01.mkv")
    work = cfg.work / f"job-{jid}"
    one = spoken[-1]
    lines = L.load(work / "lines.json")
    for ln in lines:  # as if the dub had kept it as a sound
        if ln.id == one["id"]:
            ln.kind, ln.kept_why, ln.en, ln.take = L.WORDLESS, "", "", ""
    L.save(lines, work / "lines.json")
    shutil.rmtree(work / "lines" / f"{one['id']:05d}", ignore_errors=True)
    # With nothing typed it stays as it was.
    assert c.post(f"/api/jobs/{jid}/lines/redo", json={"lines": {str(one["id"]): {}}}).status_code == 200
    svc.run_one(svc.store.next_queued())
    assert {x.id: x for x in L.load(work / "lines.json")}[one["id"]].kind == L.WORDLESS
    res = c.post(f"/api/jobs/{jid}/lines/redo", json={"lines": {str(one["id"]): {"en": "Over here!"}}})
    assert res.status_code == 200 and "voicing 1 line again" in res.json()["message"]
    svc.run_one(svc.store.next_queued())
    assert svc.store.get(jid)["status"] == J.DONE
    ln = {x.id: x for x in L.load(work / "lines.json")}[one["id"]]
    assert ln.kind == L.SPEECH and ln.decided == "dub" and ln.en == "Over here!" and ln.take and not ln.fallback


def test_lines_kept_in_the_original_with_words_are_flagged_in_the_films_language():
    # The Old Woman with the Knife: 그냥 진짜 kept as a sound, and the check page said "Left in Japanese".
    kept = lambda i, a, kind, text, why="", **kw: L.Line(id=i, start=a, end=a + 1.5, kind=kind, source_text=text,
                                                        source_lang="ko", kept_why=why, **kw)
    lines = [kept(1, 10, L.WORDLESS, "그냥 진짜 왜 그래"),
             kept(2, 12, L.WORDLESS, "얼레짐 봤다고"),            # 0.5 s after the first: one row
             kept(3, 30, L.WORDLESS, "하하"),                      # a laugh: no words
             kept(4, 40, L.BACKGROUND, "다음 역은 서울역입니다"),
             kept(5, 50, L.CROWD, "빨리 와 여기"),
             kept(6, 60, L.WORDLESS, "멍멍 멍멍", "an animal sound"),
             kept(7, 70, L.WORDLESS, "이건 빼줘", review.REMOVED, decided="keep"),   # you took it out
             kept(8, 80, L.SONG, "사랑해 너를", "kept by you", decided="keep"),
             kept(9, 90, L.SONG, "별이 빛나는 밤에", "opening or end credits"),
             kept(10, 100, L.SONG, "그대 없이는 못 살아", "heard as singing"),
             L.Line(id=11, start=110, end=112, kind=L.SPEECH, source_text="안녕하세요", source_lang="ko",
                    en="Hello.", fallback="every take failed")]
    got = verify.moments(lines, 200.0)
    rows = [m for m in got if m["kind"] == "kept"]
    assert [(m["line"], m["group"]) for m in rows] == [(1, "check"), (4, "check"), (5, "check"), (10, "songs"), (11, "check")]
    assert rows[0]["title"] == "Kept in Korean (2 lines)" and rows[0]["lines"] == [1, 2] and "그냥 진짜" in rows[0]["detail"]
    assert rows[1]["title"] == "Kept in Korean" and "background" in rows[1]["detail"]
    assert rows[-1]["title"] == "Left in Korean"
    assert "Japanese" not in json.dumps(got, ensure_ascii=False)

    class Job:  # the subtitles step's language wins over the lines'
        qc = {}
        def get(self, k):
            return {"subtitles": {"source_language": "ja"}}.get(k)
    assert verify.language(Job(), lines) == "ja" and verify.language(None, lines) == "ko"
    assert verify.language_name("ko") == "Korean"


def test_a_line_taken_out_stays_out_in_a_redub_of_the_whole_episode():
    ln = L.Line(id=3, start=1, end=2, kind=L.SPEECH, en="Hi.", take="t.wav")
    assert review.choose_voice(None, ln, {"remove": True})
    assert ln.kind == L.WORDLESS and ln.kept_why == review.REMOVED and ln.decided == "keep" and not ln.take
    assert review.outcome(ln) == "removed"
    # English written for it before it was taken out doesn't dub it again.
    assert review.user_english({"lines": {"3": {"en": "Hi.", "remove": True}, "4": {"en": "Yes."}}}) == {4: "Yes."}
    assert "remove" in review.LINE_CHOICE  # carried to a later job of the same file


def test_the_check_list_puts_doubts_first_and_folds_what_asks_nothing():
    # 60 % of every check list was notes that ask nothing; the misheard flags were among them.
    from aidub import lines as L, verify as V
    from aidub.translate import MISHEARD
    lines = []
    for i in range(12):
        lines.append(L.Line(id=i + 1, start=10.0 * i, end=10.0 * i + 2, kind=L.SPEECH, en="Fine.", take="x.wav",
                            source_text="はい", check_note="the subtitle says something different from the speech"))
    lines[3].check_note = f"{MISHEARD} (삼촌 may be 삼천; the English follows that)"
    lines.append(L.Line(id=20, start=300.0, end=301.0, kind=L.SONG, english_ref="400...", kept_why="kept by you", sung=0.2))
    lines.append(L.Line(id=21, start=310.0, end=311.0, kind=L.SONG, english_ref="Music by MASARU SATO", kept_why="kept by you"))
    ms = V.moments(lines, 400.0)
    words = [m for m in ms if m["kind"] == "words"]
    assert len(words) == 1 and words[0]["group"] == V.CHECK and "삼촌 may be 삼천" in words[0]["detail"]
    assert not any("English follows that)" in m["title"] for m in ms)          # one note, not split in two
    folded = [m for m in ms if m["title"].startswith("The subtitle says something different")]
    assert len(folded) == 1 and folded[0]["title"].endswith("(11 lines)") and len(folded[0]["lines"]) == 11
    dlg = [m for m in ms if m["title"] == "Dialogue kept as a song"]
    assert [m["line"] for m in dlg] == [20]                                      # credits aren't dialogue
    songs = [m for m in ms if m["kind"] == "song"]
    assert len(songs) == 1 and "(2 parts)" in songs[0]["title"]                  # 10 s apart: one row
