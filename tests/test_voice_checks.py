"""Checking takes and the finished track without redoing work: scores and listen-backs
kept while their audio is unchanged, the gender check, rewording a line no seed can say,
and ducking the music under a line the mix lost."""

import shutil

import numpy as np
import pytest

import synth
from aidub import lines as L
from aidub import media
from aidub import mix as M
from aidub import readback as R
from aidub import speak as S

needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")


def _job(cfg, media_root, name, until):
    from aidub import pipeline
    from aidub.job import Job
    from aidub.profiles import Profiles
    ep = synth.episode(media_root / f"{name}.mkv")
    prof = Profiles(cfg.appdata).get_or_create(name)
    job = Job(cfg, name.lower(), ep, prof, {})
    pipeline.run(job, until=until)
    return job


def _log(job) -> str:
    return job.log_file.read_text()


# units ----------------------------------------------------------------------------------------
def test_a_confident_wrong_gender_fails_the_take(cfg):
    assert S._gender_verdict({"female": 0.93, "male": 0.05}, "male", 0.8)["wrong_gender"]
    assert not S._gender_verdict({"female": 0.6, "male": 0.4}, "male", 0.8)["wrong_gender"]  # not sure enough
    assert not S._gender_verdict({"female": 0.93, "male": 0.05}, "", 0.8)["wrong_gender"]   # gender not set
    assert not S._gender_verdict({"female": 0.05, "male": 0.93}, "male", 0.8)["wrong_gender"]
    assert S._gender_verdict({}, "male", 0.8) == {}  # under a second: not judged
    clean = {"wer": 0.0, "missed": [], "words": 4, "sim": 0.3, "sim_median": 0.3, "seconds": 2.0}
    assert S._passes(clean, cfg) and not S._passes({**clean, "wrong_gender": True}, cfg)
    # Every word right: better than the original, flagged (a whole character heard so is in doubt instead).
    assert S._rescue({**clean, "wrong_gender": True}, cfg)
    assert not S._rescue({**clean, "wer": 0.25, "missed": ["x"], "wrong_gender": True}, cfg)


def test_a_word_every_take_misses_is_found():
    mine = {"a": {"missed": ["whatchya"]}, "b": {"missed": ["whatchya", "doing"]}, "c": {"missed": ["whatchya"]}}
    assert S.stuck_on(mine) == ["whatchya"]
    assert S.stuck_on({**mine, "d": {"missed": []}}) == []  # a take missed nothing (it failed on the voice)
    assert S.stuck_on({"a": {"missed": ["car"]}, "b": {"missed": ["nguyen"]}}) == []


def test_a_score_holds_only_while_its_file_is_unchanged(tmp_path):
    p = tmp_path / "take_0.wav"
    media.write_wav(p, np.zeros((2400, 1), np.float32), 24000)
    ln = L.Line(1, 0, 1, en="Hello there.", take_scores={str(p): {"wer": 0.0, "file": S._stamp(p)}})
    assert S.kept_score(ln, str(p))
    media.write_wav(p, np.zeros((4800, 1), np.float32), 24000)
    assert S.kept_score(ln, str(p)) is None
    assert S.kept_score(L.Line(2, 0, 1, take_scores={str(p): {"wer": 0.0}}), str(p)) is None  # scored before stamps


def test_ducking_one_span_eases_in_and_out():
    x = np.ones((1000, 2), np.float32)
    M.duck_span(x, 400, 600, 0.5, 100)
    assert x[500, 0] == pytest.approx(0.5) and x[0, 1] == 1.0 and x[999, 0] == 1.0
    assert 0.5 < x[350, 0] < 1.0 and 0.5 < x[650, 1] < 1.0


# end to end -----------------------------------------------------------------------------------
@needs_ffmpeg
def test_unchanged_lines_keep_their_listen_back_and_takes_their_scores(cfg, media_root):
    cfg.data["readback"].update({"skip_clear_db": None, "fix_duck_db": 0})  # listen to every line
    job = _job(cfg, media_root, "Again", "listen")
    n = job.qc["readback"]["lines"]
    assert n > 3 and job.qc["readback"]["listened"] == n
    # Nothing changed: nothing is listened to again.
    R.run(job)
    assert job.qc["readback"]["listened"] == 0 and job.qc["readback"]["reused"] == n
    # One line's audio changed: it and the lines either side of it.
    lines = sorted((l for l in L.load(job.path("lines.json")) if l.take and not l.fallback), key=R.placed)
    mid = lines[len(lines) // 2]
    x, sr = media.read_wav(mid.take)
    media.write_wav(mid.take, x * 0.5, sr)
    R.run(job)
    assert job.qc["readback"]["listened"] == 3
    # The takes were checked once: checking again loads no checking model.
    takes = sum(len(l.take_scores) for l in L.load(job.path("lines.json")))
    S.run_check(job)
    assert job.qc["check_reused"] >= takes > 0
    assert f"checking {job.qc['check_reused'] - takes}" in _log(job) or "checking 0" in _log(job)
    assert "back-check 1/" not in _log(job).split("keep their scores")[-1]


@needs_ffmpeg
def test_clear_lines_are_not_listened_to(cfg, media_root):
    job = _job(cfg, media_root, "Clear", "listen")
    rb = job.qc["readback"]
    # The stand-in music sits about 25 dB under the voices: every line that passed is clear.
    assert rb["skipped_clear"] == rb["lines"] > 0 and rb["listened"] == 0 and rb["hard_to_hear"] == 0
    assert all(l.fit["bed_below_db"] > 15 for l in L.load(job.path("lines.json")) if l.take and not l.fallback)


@needs_ffmpeg
def test_lines_lost_in_the_mix_get_the_music_under_them_lowered_once(cfg, media_root):
    cfg.data["readback"].update({"skip_clear_db": None})
    job = _job(cfg, media_root, "Lost", "mix")
    before = {l.id: l.fit["bed_below_db"] for l in L.load(job.path("lines.json")) if "bed_below_db" in l.fit}
    from aidub import pipeline
    pipeline.run(job, until="listen")
    # The stand-in recogniser hears no English in a mix: every line is lost, ducked, mixed again, still lost.
    fixed = job.qc["mix_fixed"]
    assert fixed["lines"] == len(before) > 0 and fixed["now_clear"] == 0 and job.qc["lines_ducked"] == len(before)
    after = {l.id: l for l in L.load(job.path("lines.json")) if l.id in before}
    assert all(l.fit["extra_duck_db"] == 6 and l.fit.get("mix_missed") for l in after.values())
    assert all(after[i].fit["bed_below_db"] >= before[i] + 3 for i in before)
    assert "mixing again" in _log(job)
    # Only one round: listening back again doesn't duck them further.
    R.run(job)
    assert "mix_fixed" in job.qc and _log(job).count("mixing again") == 1


@needs_ffmpeg
def test_a_character_set_to_the_wrong_gender_is_flagged_and_still_dubbed(cfg, media_root, monkeypatch):
    # The Old Woman with the Knife: Character 18, marked female, had 3 lines said word for word
    # right left in Korean because the gender model heard a man in every take.
    monkeypatch.setenv("FAKE_GENDER", "pitch")
    job = _job(cfg, media_root, "Gender", "speak")
    for ch in job.profile.characters.values():  # every character set to the other gender
        ch["gender"] = {"male": "female", "female": "male"}.get(ch.get("gender"), "")
    job.profile.save()
    from aidub import pipeline
    pipeline.run(job, until="check")
    doubted = job.qc.get("gender_in_doubt") or {}
    assert doubted
    lines = L.load(job.path("lines.json"))
    theirs = [l for l in lines if l.character in doubted and l.kind == L.SPEECH and l.en]
    assert theirs and all(l.take and not l.fallback and S.GENDER_DOUBT in l.check_note for l in theirs)


@needs_ffmpeg
def test_gender_check_passes_takes_in_the_right_gender(cfg, media_root, monkeypatch):
    monkeypatch.setenv("FAKE_GENDER", "pitch")
    job = _job(cfg, media_root, "Right", "check")
    assert job.qc["takes_wrong_gender"] == 0 and job.qc["failed_takes"] == 0
    assert any(s.get("gender") for l in L.load(job.path("lines.json")) for s in l.take_scores.values())


@needs_ffmpeg
def test_a_word_no_seed_can_say_goes_to_rewording(cfg, media_root, monkeypatch):
    monkeypatch.setenv("FAKE_TTS_GARBLE", "all")  # every take mumbles: "word" is never heard
    cfg.data["speak"].update({"takes": 1, "retakes": 2, "retake_rounds": 3})
    cfg.data.setdefault("fit", {})["timing"] = "window"  # (free timing asks the stand-in translator for any length)
    job = _job(cfg, media_root, "Stuck", "condense")
    log = _log(job)
    assert "retakes, round 1:" in log and "retakes, round 2:" not in log
    assert "reworded, not voiced again" in log
    rt = job.qc["retakes"]
    assert rt["saved_by_round"] == [0] and rt["reworded_instead"] == rt["lines"] > 0
    lines = L.load(job.path("lines.json"))
    stuck = [l for l in lines if l.fit.get("stuck_words")]
    assert stuck and all(l.fit["stuck_words"] == ["word"] and l.fit.get("retaken") for l in stuck)
    # Condense doesn't voice the same words with new seeds again.
    d = job.path("lines")
    assert not list(d.glob("*/cond0r_*.wav")) and list(d.glob("*/cond0a_*.wav"))


def test_a_character_heard_as_the_other_gender_is_flagged_not_failed():
    # Character 18 of The Old Woman with the Knife: marked female, 29 of 33 takes heard as a man.
    from aidub import lines as L, speak

    class J:
        def __init__(self):
            self.cfg = {}
    a, b = L.Line(id=1, start=0, end=2, character="c18"), L.Line(id=2, start=3, end=5, character="c1")
    items = [(a, "x", f"a{i}") for i in range(5)] + [(b, "x", f"b{i}") for i in range(5)]
    scores = {f"a{i}": {"gender_p": 0.95, "wrong_gender": i < 4, "wer": 0.0} for i in range(5)}
    scores.update({f"b{i}": {"gender_p": 0.9, "wrong_gender": i == 0, "wer": 0.0} for i in range(5)})
    assert speak._gender_in_doubt(J(), items, scores) == {"c18": 0.8}
    assert not any(scores[f"a{i}"]["wrong_gender"] for i in range(5))   # its takes aren't failed for it
    assert scores["b0"]["wrong_gender"]                                  # one stray take still is
    # Asked again (after retakes), the doubt holds.
    assert speak._gender_in_doubt(J(), items, scores) == {"c18": 0.8}
    # A take heard in the wrong gender but with every word right is still better than the original.
    assert speak._rescue({"wer": 0.0, "missed": [], "wrong_gender": True}, {})
    assert not speak._rescue({"wer": 0.2, "missed": ["x"], "wrong_gender": True}, {})
