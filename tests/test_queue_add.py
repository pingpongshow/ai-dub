"""Adding films to the queue: no stop for review unless asked (the English-subtitle
question still comes), untagged audio stays visible under a language filter, and a
search finds films anywhere in the library."""

import shutil
import subprocess

import pytest
from fastapi.testclient import TestClient

import synth
from aidub import jobs as J
from aidub import tracks
from aidub.api import create_app
from aidub.service import Service

pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")


@pytest.fixture
def client(cfg):
    svc = Service(cfg)  # not started: tests drive the queue directly
    return TestClient(create_app(cfg, svc)), svc


def _requiring_subtitles(cfg):
    cfg.data["subtitles"]["require"] = True
    return Service(cfg)


# Review off by default ---------------------------------------------------------------------
def test_review_is_off_unless_a_job_or_show_asks(cfg):
    from aidub import review

    class Fake:
        options, profile = {}, None
    Fake.cfg = cfg
    assert cfg.get("review.mode") == "off" and review.mode(Fake) == "off"
    Fake.options = {"review": "always"}
    assert review.mode(Fake) == "always"


def test_a_film_with_english_subtitles_is_dubbed_straight_through(cfg, media_root):
    ep = synth.episode(media_root / "Subbed (2020).mkv")
    synth.srt(media_root / "Subbed (2020).en.srt", offset=1.5)
    svc = _requiring_subtitles(cfg)
    jid = svc.add(str(ep))
    svc.run_one(svc.store.next_queued())
    j = svc.store.get(jid)
    assert j["status"] == J.DONE, j["message"]  # one run: no pause for review on the way
    assert j["record"]["qc"]["review"]["mode"] == "off"


def test_a_film_without_english_subtitles_still_stops_and_asks(cfg, media_root):
    ep = synth.episode(media_root / "Unsubbed (2020).mkv")
    svc = _requiring_subtitles(cfg)
    jid = svc.add(str(ep))
    svc.run_one(svc.store.next_queued())
    j = svc.store.get(jid)
    assert j["status"] == J.REVIEW and "No English subtitles" in j["record"]["needs_subtitles"]
    svc.allow_speech(jid)  # "Dub from the speech"
    svc.run_one(svc.store.next_queued())
    assert svc.store.get(jid)["status"] == J.DONE


def test_subtitles_that_dont_follow_the_speech_still_ask_with_review_off(cfg, media_root):
    ep = synth.episode(media_root / "Wrong Subs (2020).mkv")
    ep.with_suffix(".en.srt").write_text("1\n00:00:01,000 --> 00:00:02,000\nNothing like what is said\n")
    svc = _requiring_subtitles(cfg)
    jid = svc.add(str(ep))
    svc.run_one(svc.store.next_queued())
    j = svc.store.get(jid)
    assert j["status"] == J.REVIEW and j["record"].get("needs_subtitles")


# Untagged audio ----------------------------------------------------------------------------
def test_untagged_audio_has_its_own_filter():
    def info(*langs):
        return {"audio": [{"lang": x, "aidub": False, "commentary": False} for x in langs]}
    for unknown in ("", "und", "unknown"):
        assert not tracks.matches(info(unknown), {"ja"}, set())
        assert tracks.matches(info(unknown), {"und"}, set())
        assert not tracks.matches(info(unknown), set(), {"und"})  # unless untagged is hidden
    assert not tracks.matches(info("ko"), {"ja"}, set()) and not tracks.matches(info("ja"), {"und"}, set())
    assert tracks.matches(info("", "ja"), {"ja"}, set()) and tracks.matches(info("", "ja"), {"und"}, set())
    assert not tracks.matches(info("", "en"), {"ja"}, {"en"})  # hiding still wins


def test_add_all_takes_untagged_films_under_unknown_only(client, media_root, tmp_path):
    c, _ = client
    show = media_root / "Mixed"
    show.mkdir()
    synth.episode(show / "Mixed - S01E01.mkv")  # Japanese
    tagged = synth.episode(tmp_path / "tmp.mkv")
    untagged = show / "Mixed - S01E02.mkv"
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(tagged), "-map", "0", "-c", "copy",
                    "-metadata:s:a:0", "language=und", str(untagged)], check=True)
    files = c.get("/api/browse/tracks", params={"path": str(show)}).json()["files"]
    assert [a["lang"] for a in files[str(untagged)]["audio"]] == [""]
    r = c.get("/api/expand", params={"path": str(show), "audio": "ja"}).json()
    assert [f["name"] for f in r["files"]] == ["Mixed - S01E01.mkv"] and r["filtered"] == 1
    r = c.get("/api/expand", params={"path": str(show), "audio": "und"}).json()
    assert [f["name"] for f in r["files"]] == ["Mixed - S01E02.mkv"]
    assert c.get("/api/expand", params={"path": str(show), "audio": "ko"}).json()["filtered"] == 2


# Search ------------------------------------------------------------------------------------
def test_search_words_ignore_dots_and_case():
    assert tracks.words("Woman.in.the.Dunes.1964.1080p") == "woman in the dunes 1964 1080p"
    assert tracks.search_matches("Films/Woman.in.the.Dunes.1964.mkv", "woman in the dunes")
    assert tracks.search_matches("Suna_no_Onna/Woman_In_The_Dunes.mkv", "DUNES woman")
    assert not tracks.search_matches("Films/Woman.in.the.Dunes.1964.mkv", "woman in the sand")


def test_search_covers_the_whole_library(client, media_root):
    c, svc = client
    deep = media_root / "Films" / "Teshigahara"
    deep.mkdir(parents=True)
    film = deep / "Woman.in.the.Dunes.1964.mkv"
    film.write_bytes(b"x")
    (media_root / "Films" / "Pitfall.1962.mkv").write_bytes(b"x")
    (deep / "notes.txt").write_text("woman in the dunes")
    hidden = media_root / ".trash"
    hidden.mkdir()
    (hidden / "Woman in the Dunes.mkv").write_bytes(b"x")
    r = c.get("/api/search", params={"q": "woman in the dunes"}).json()
    assert [e["name"] for e in r["entries"]] == ["Films/Teshigahara/Woman.in.the.Dunes.1964.mkv"]
    assert r["entries"][0]["path"] == str(film) and str(film) in r["files"] and r["more"] == 0
    # A folder's name counts, and the results say what's queued already.
    svc.store.add(str(film), "Films", {})
    tracks._listing.clear()
    r = c.get("/api/search", params={"q": "teshigahara"}).json()
    assert [e["queued"] for e in r["entries"]] == [True]
    assert len(c.get("/api/search", params={"q": "19", "limit": 1}).json()["entries"]) == 1
    assert c.get("/api/search", params={"q": "19", "limit": 1}).json()["more"] == 1
    assert c.get("/api/search", params={"q": " . "}).json()["entries"] == []
