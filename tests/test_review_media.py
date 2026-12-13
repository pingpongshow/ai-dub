"""The review page's video and sound are made before a dub is marked done, not on the first
visit, and a build cut short by a restart doesn't leave the page waiting."""

import json
import subprocess
import time
from types import SimpleNamespace

import pytest

from aidub import review, verify


def _job(tmp_path, kept=True):
    work = tmp_path / "job-1"
    (work / "audio").mkdir(parents=True)
    (work / "review").mkdir()
    (work / "mix").mkdir()
    film = tmp_path / "film.mkv"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=s=128x72:r=10:d=2", "-f", "lavfi", "-i",
                    "sine=d=2", "-c:v", "libx264", "-c:a", "aac", str(film)], check=True)
    for name in ("audio/dialogue.wav", "audio/mne.wav", "audio/dialogue16k.wav", "mix/dub.wav"):
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "sine=d=2:r=16000", str(work / name)], check=True)
    (work / "audio" / "stems.json").write_text(json.dumps(
        {"main": {"dialogue": str(work / "audio/dialogue.wav"), "mne": str(work / "audio/mne.wav")}}))
    (work / "lines.json").write_text("[]")
    (work / "state.json").write_text("{}")
    if kept:
        (work / "review" / review.KEPT).write_text(json.dumps(["audio", "lines.json", "state.json"]))
    data = {"ingest": {"source": str(film), "audio_index": 1, "has_video": True, "duration": 2.0}}
    said = []
    return SimpleNamespace(work=work, src=film, id=1, state={"data": data}, qc={}, log=said.append,
                           status=lambda m, *a, **k: said.append(m), cfg=SimpleNamespace(appdata=tmp_path, get=lambda k, d=None: d))


@pytest.fixture(autouse=True)
def _plain(monkeypatch):
    monkeypatch.setattr(verify, "moments", lambda *a: [])
    monkeypatch.setattr(verify.corrections, "save", lambda *a: None)


def test_review_media_is_ready_when_the_dub_is_done(tmp_path):
    job = _job(tmp_path)
    verify.prepare(job, {})
    assert review.media_status(job.work)["state"] == "ready"
    for name in ("preview.mp4", "voices.m4a", "music.m4a", "peaks.json"):
        assert (job.work / "review" / name).stat().st_size > 0
    assert (job.work / "verify" / "preview.mp4").exists() and (job.work / "verify" / "dub.m4a").exists()
    assert not (job.work / "mix").exists()


def test_no_review_media_for_a_dub_that_cannot_be_reopened(tmp_path):
    job = _job(tmp_path, kept=False)
    verify.prepare(job, {})
    assert not (job.work / "review").exists() and (job.work / "verify" / "preview.mp4").exists()


def test_a_build_cut_short_by_a_restart_is_not_waited_for(tmp_path):
    f = tmp_path / "review" / "media.json"
    f.parent.mkdir()
    f.write_text(json.dumps({"state": "building", "updated": review._STARTED - 5}))
    assert review.media_status(tmp_path)["state"] == "missing"
    f.write_text(json.dumps({"state": "building", "updated": time.time()}))
    assert review.media_status(tmp_path)["state"] == "building"
