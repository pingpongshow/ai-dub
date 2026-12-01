"""Translation and analysis speed-ups: the review's draft reused by the translation, the
show's translation memory, rewriting only flagged lines, a per-batch glossary, shot
changes found beside separation, faces read forward, Drama 3's expert slots and the
waiting job's audio kept as 16-bit."""

import importlib.util
import json
import sys
import threading
import time
import types
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

import synth
from aidub import lines as L


def _worker_module(path: Path, name: str):
    """A worker's code without its runtime (which takes over stdout)."""
    stub = types.ModuleType("aidub_worker")
    for k in ("log", "model_dir", "serve", "torch_info", "device"):
        setattr(stub, k, lambda *a, **kw: None)
    sys.modules.setdefault("aidub_worker", stub)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ROOT = Path(__file__).resolve().parent.parent


# 1 and 2: the draft is the first pass, and what the user writes is remembered -------------------
def test_the_review_draft_is_translated_from_the_mended_transcript_and_reused(cfg, media_root, monkeypatch):
    from fastapi.testclient import TestClient

    from aidub import jobs as J, translate as T
    from aidub.api import create_app
    from aidub.service import Service
    monkeypatch.setenv("FAKE_LLM_REPAIR", "1")
    sent: list[tuple[str, bool]] = []
    chat = T.LLM.chat_many

    def spy(self, convs, max_tokens=4096):
        import hashlib
        for c in convs:
            key = hashlib.sha256(json.dumps([c, max_tokens], ensure_ascii=False).encode()).hexdigest()
            sent.append((c[0]["content"] + c[-1]["content"], key in self.cache))
        return chat(self, convs, max_tokens)
    monkeypatch.setattr(T.LLM, "chat_many", spy)
    svc = Service(cfg)
    c = TestClient(create_app(cfg, svc))
    ep = synth.episode(media_root / "Speed Show - S01E01.mkv")
    jid = c.post("/api/jobs", json={"paths": [str(ep)], "review": "always"}).json()["added"][0]
    svc.run_one(svc.store.next_queued())
    assert svc.store.get(jid)["status"] == J.REVIEW
    work = cfg.work / f"job-{jid}"
    state = json.loads((work / "state.json").read_text())
    assert state["data"]["transcript_repaired"] == "with brief"   # (corrected knowing the story)
    lines = [ln for ln in L.load(work / "lines.json") if ln.kind == L.SPEECH]
    assert lines and all(ln.source_text.endswith("よ") and ln.en_draft for ln in lines)
    assert any(T.REPAIR_SYSTEM in s for s, _ in sent)
    # Waiting, the job's audio is kept as 16-bit.
    assert sf.info(str(work / "audio" / "dialogue16k.wav")).subtype == "PCM_16"
    drafted = len(sent)

    one = lines[0]
    choice = {"regions": [], "cues": {}, "lines": {str(one.id): {"en": "Words of my own, here."}}}
    assert c.put(f"/api/jobs/{jid}/review", json=choice).status_code == 200
    assert c.post(f"/api/jobs/{jid}/review/start", json=choice).status_code == 200
    svc.run_one(svc.store.next_queued())
    assert svc.store.get(jid)["status"] == J.DONE, svc.store.get(jid)["message"]
    after = sent[drafted:]
    assert not any(T.REPAIR_SYSTEM in s for s, _ in after)            # not mended twice
    first = [hit for s, hit in after if "Lines to dub, in order." in s]
    assert first and all(first)                                         # the first pass came from the cache
    done = {ln.id: ln for ln in L.load(work / "lines.json")}
    assert done[one.id].en == "Words of my own, here." and done[one.id].en_from == "user"
    prof = svc.profiles.get(svc.store.get(jid)["profile"])
    mem = prof.data["memory"]
    assert [(m["source"], m["en"], m["episode"]) for m in mem] == [(one.source_text, "Words of my own, here.", ep.name)]


def _job(cfg, tmp_path, data=None):
    from aidub.job import Job
    from aidub.profiles import Profile
    prof = Profile(tmp_path / "prof", data or {})
    return Job(cfg, "mem", tmp_path / "Show - S01E02.mkv", prof)


def test_translation_memory_gives_the_same_words_their_english_and_near_ones_a_hint(cfg, tmp_path):
    from aidub import translate as T
    job = _job(cfg, tmp_path)
    assert T.remember(job, [("先生、おはようございます！", "Morning, Professor!"), ("はい", "Yes, sir.")]) == 1
    T.remember(job, [("先生、おはようございます", "Good morning, Professor.")])     # the newest wins
    assert [m["en"] for m in job.profile.data["memory"]] == ["Good morning, Professor."]
    assert json.loads((tmp_path / "prof" / "profile.json").read_text())["memory"]
    lines = [L.Line(1, 0, 1, source_text="先生 おはようございます。"),       # same words, other punctuation
             L.Line(2, 2, 3, source_text="先生、おはようございます。ね"),     # nearly
             L.Line(3, 4, 5, source_text="全然違う話をしているよ"),
             L.Line(4, 6, 7, source_text="はい")]
    exact, near = T.recall(job, lines)
    assert set(exact) == {1} and set(near) == {2}
    p = T.translate_prompt(lines, [], "", 4.3, {}, memory=near)[1]["content"]
    assert "memory_hint" in p and "Good morning, Professor." in p and T.MEMORY_NOTE in p
    assert "memory_hint" not in T.translate_prompt(lines, [], "", 4.3, {})[1]["content"]
    T.remember_in(job.profile, [(f"台詞その{i}です", f"Line {i}.") for i in range(10)], "ep", keep=4)
    assert [m["en"] for m in job.profile.data["memory"]] == ["Line 6.", "Line 7.", "Line 8.", "Line 9."]


# 3: only flagged lines are rewritten -----------------------------------------------------------
def test_only_lines_the_review_noted_are_rewritten():
    from aidub import translate as T
    assert T.note_ok("ok") and T.note_ok("OK.") and T.note_ok(" Fine ") and not T.note_ok("wrong pronoun: she")
    batch = [L.Line(1, 0, 1, source_text="行こう"), L.Line(2, 1, 2, source_text="彼が来た")]
    draft = {1: {"en": "Let's go."}, 2: {"en": "She came."}}
    conv = T.rewrite_prompt(batch, "", 4.3, {}, draft, {2: "wrong pronoun"}, todo={2})[1]["content"]
    listed = json.loads(conv[conv.rindex("[\n"):conv.index("\n\nReturn")])
    assert [it["id"] for it in listed] == [2]
    assert "context only" in conv and "Let's go." in conv              # its neighbour, read only
    whole = T.rewrite_prompt(batch, "", 4.3, {}, draft, {})[1]["content"]
    assert "native English screenplay" in whole and "context only" not in whole  # every line made natural


# 4: the glossary a batch uses, and honorifics only for Japanese --------------------------------
def test_each_batch_gets_the_glossary_terms_it_says():
    from aidub import translate as T
    from aidub.profiles import Profile
    prof = Profile(Path("/nonexistent"), {
        "characters": {"c1": {"name": "Mina"}},
        "glossary": {"東京": {"en": "Tokyo", "count": 9}, "怪獣": {"en": "kaiju", "count": 5},
                     "ミナ": {"en": "Mina", "count": 1}}})
    ctx = T._context_block(prof, {"c1"}, "ja", False, "東京へ行こう")
    assert "Tokyo" in ctx and "kaiju" not in ctx and "ミナ = Mina" in ctx and "Honorifics" in ctx
    assert "kaiju" in T._context_block(prof, set(), "ja")                # no text: the show's top terms
    ko = T._context_block(prof, set(), "ko", False, "")
    assert "anime" not in ko and "Honorifics" not in ko
    assert "Forms of address: exactly as the English subtitles" in T._context_block(prof, set(), "ko", True, "")


# 5: shot changes beside separation -------------------------------------------------------------
def test_shot_changes_found_in_the_background_are_used_by_the_scenes_step(cfg, tmp_path, monkeypatch):
    from aidub import media, scenes
    job = _job(cfg, tmp_path)
    media.write_wav(job.path("audio", "dialogue.wav"), np.zeros((16000 * 30, 1), np.float32), 16000)
    job.set("ingest", {"has_video": True, "source": str(tmp_path / "film.mkv"), "duration": 30.0})
    calls = []
    gate = threading.Event()

    def slow(src, threshold, duration=None, stop=None):
        calls.append(stop is not None)
        gate.wait(5)
        return [3.0, 12.5]
    monkeypatch.setattr(scenes, "shot_cuts", slow)
    assert scenes.start_shots(job) and not scenes.start_shots(job)    # once
    threading.Timer(0.3, gate.set).start()
    scenes.run(job)                                                     # waits for it
    assert calls == [True] and job["scenes"]["cuts"] == [3.0, 12.5]
    assert not scenes.start_shots(job)                                  # the answer is on disk
    # A restart with nothing found yet: the step finds them itself.
    (job.work / scenes.SHOTS).unlink()
    gate.set()
    scenes.run(job)
    assert calls == [True, False]


# 6: faces read forward ------------------------------------------------------------------------
class _Cap:
    """A 25 fps film whose frames are their own index; counts seeks."""

    def __init__(self, n=2000, fps=25.0):
        self.n, self.fps, self.i, self.seeks = n, fps, 0, 0

    def set(self, prop, msec):
        self.seeks += 1
        self.i = int(round(msec / 1000 * self.fps))

    def read(self):
        if self.i >= self.n:
            return False, None
        self.i += 1
        return True, self.i - 1

    def get(self, prop):
        return (self.i - 1) / self.fps * 1000


def test_faces_read_on_to_the_next_line_with_the_same_frames():
    fw = _worker_module(ROOT / "workers" / "faces" / "worker.py", "faces_worker_under_test")
    spans = [(1.0, 3.0), (4.2, 6.0), (6.0, 7.5), (7.0, 8.0), (20.0, 21.0), (21.5, 22.0), (79.9, 81.0)]
    sought = fw._Video(_Cap(), 0, forward_s=-1)                         # always seeks, as before
    on = fw._Video(_Cap(), 0)
    for a, b in spans:
        assert on.frames(a, b) == sought.frames(a, b)
    assert sought.seeks == len(spans) and on.seeks == 4 and on.forwards == 3  # (7.0 overlaps: sought)


# 7: Drama 3's expert slots -------------------------------------------------------------------
def test_expert_slots_keep_recent_experts_and_never_evict_a_steps_own():
    d3 = _worker_module(ROOT / "workers" / "tts-drama3" / "worker.py", "drama3_worker_under_test")
    s = d3.ExpertSlots(4)
    where, copies = s.place(0, [5, 9])
    assert sorted(where) == [0, 1] and copies == [(5, where[0]), (9, where[1])]
    where2, copies2 = s.place(0, [9, 5])                                # all already there
    assert copies2 == [] and where2 == [where[1], where[0]] and s.hits == 2
    s.place(1, [5, 7])                                                  # another layer's expert 5 is another slot
    assert len(set(s.where.values())) == 4 and s.free == []
    w, c = s.place(1, [7, 2])                                           # evicts the oldest not in this step: (0, 9)
    assert (0, 9) not in s.where and (1, 7) in s.where and c == [(2, w[1])]
    assert len(set(s.where.values())) == len(s.where) == 4
    assert s.place(0, [1, 2, 3, 4, 6]) is None                         # too many: the old copy
    assert d3.pool_slots(3, 18 * 2 ** 20) == 170 and d3.pool_slots(0, 18 * 2 ** 20) == d3.MIN_SLOTS


# 8: kept audio as 16-bit ----------------------------------------------------------------------
def test_a_waiting_jobs_audio_is_kept_as_16_bit_unless_it_would_clip(tmp_path):
    from aidub import media
    t = np.linspace(0, 1, 48000, dtype=np.float32)
    quiet = (0.5 * np.sin(2 * np.pi * 440 * t))[:, None].repeat(2, axis=1)
    media.write_wav(tmp_path / "audio" / "source.wav", quiet, 48000)
    media.write_wav(tmp_path / "audio" / "dialogue.wav", quiet * 2.2, 48000)    # past full scale
    before = (tmp_path / "audio" / "source.wav").stat().st_size
    saved = media.compact(tmp_path)
    assert saved == before - (tmp_path / "audio" / "source.wav").stat().st_size and saved > before * 0.45
    assert sf.info(str(tmp_path / "audio" / "source.wav")).subtype == "PCM_16"
    assert sf.info(str(tmp_path / "audio" / "dialogue.wav")).subtype == "FLOAT"
    back, sr = media.read_wav(tmp_path / "audio" / "source.wav")
    assert sr == 48000 and back.shape == quiet.shape and np.abs(back - quiet).max() < 1e-4
    assert media.compact(tmp_path) == 0                                 # once


def test_lines_a_scene_answer_leaves_out_are_asked_for_one_by_one(cfg, media_root, monkeypatch):
    # The Old Woman with the Knife: two scenes came back without their lines, asked twice, and
    # 13 lines stayed in Korean.
    from aidub import jobs as J, lines as L
    from aidub.service import Service
    from tests.test_pipeline import run_service_job
    from tests import synth
    monkeypatch.setenv("FAKE_LLM_DROP", "1")
    job = run_service_job(Service(cfg), synth.episode(media_root / "Drop (2020).mkv"))
    assert job["status"] == J.DONE, job["message"]
    lines = L.load(cfg.work / f"job-{job['id']}" / "lines.json")
    speech = [l for l in lines if l.kind == L.SPEECH]
    assert speech and not [l.id for l in speech if l.fallback == "no translation"]
    assert "translation one by one" in (cfg.work / f"job-{job['id']}" / "job.log").read_text()


def test_the_whole_film_is_read_before_any_line_is_translated(cfg, media_root):
    # The Old Woman with the Knife read as translated Korean: each scrap of speech was translated
    # knowing only its scene. The brief gives every scene the story and its people.
    import json
    from aidub import jobs as J
    from aidub.service import Service
    from tests.test_pipeline import run_service_job
    from tests import synth
    job = run_service_job(Service(cfg), synth.episode(media_root / "Brief (2020).mkv"))
    assert job["status"] == J.DONE, job["message"]
    work = cfg.work / f"job-{job['id']}"
    state = json.loads((work / "state.json").read_text())["data"]
    assert state["film_brief"]["synopsis"].startswith("A cook")
    assert (work / "job.log").read_text().count("read the whole film first:") == 1  # once, not again after


def test_a_scene_is_told_the_story_its_people_and_its_neighbours():
    from aidub import lines as L, translate as T
    brief = {"synopsis": "An aging assassin trains her successor.",
             "characters": {"Character 1": "Hornclaw, a veteran killer, curt", "Character 2": "a vet, gentle"},
             "scenes": {"4": "a clinic visit", "5": "a haggle over organs, played as a joke", "6": "a fight"}}
    batch = [L.Line(id=1, start=0, end=1, character="c2", scene=5, source_text="한 짝에 얼마인데요")]
    block = T.brief_block(brief, batch, {"c1": "Character 1", "c2": "Character 2"})
    assert "aging assassin" in block and block.index("Character 2") < block.index("Character 1")
    assert "scene 5 (this one): a haggle" in block and "scene 4" in block and "scene 6" in block
    assert T.brief_block({}, batch, {}) == ""


def test_the_brief_knows_each_speakers_gender_and_the_repair_reads_it(cfg, tmp_path):
    # The brief called The Old Woman with the Knife's lead, an old woman, "him"; and a transcript
    # corrected before the brief existed kept "uncle" for "three thousand".
    from aidub import lines as L, translate as T
    from aidub.job import Job
    from aidub.profiles import Profiles
    prof = Profiles(cfg.appdata).get_or_create("Knife")
    prof.characters["c1"] = {"name": "Character 1", "gender": "female"}
    prof.characters["c2"] = {"name": "Character 2", "gender": ""}
    job = Job(cfg, 1, tmp_path / "ep.mkv", prof, {})
    names = {"c1": "Character 1", "c2": "Character 2"}
    assert T._label(job, L.Line(id=1, start=0, end=1, character="c1"), names) == "Character 1 [woman]"
    assert T._label(job, L.Line(id=2, start=0, end=1, character="c2"), names) == "Character 2"
    brief = {"synopsis": "An aging assassin trains her successor."}
    assert T._repair_wanted(job, brief)                       # never corrected
    job.set("transcript_repaired", True)
    assert T._repair_wanted(job, brief) and not T._repair_wanted(job, {})   # corrected without a brief
    job.set("transcript_repaired", "with brief")
    assert not T._repair_wanted(job, brief)


def test_the_finished_english_is_read_back_and_mended(cfg, media_root, monkeypatch):
    # Nothing read the English after its last rewrite: a line that made no sense went to voicing.
    from aidub import jobs as J, lines as L, translate as T
    monkeypatch.setenv("FAKE_LLM_FINAL", "1")
    # (the stand-in translator's "word word word" has no full stop: every line would read as a fragment)
    monkeypatch.setattr(T, "_part_of_sentence", lambda *a: False)
    from aidub.service import Service
    from tests.test_pipeline import run_service_job
    from tests import synth
    job = run_service_job(Service(cfg), synth.episode(media_root / "Readback (2020).mkv"))
    assert job["status"] == J.DONE, job["message"]
    qc = job["record"]["qc"]["final_check"]
    assert qc["fixed"] >= 1 and qc["unclear"] >= 1
    lines = L.load(cfg.work / f"job-{job['id']}" / "lines.json")
    assert any(l.en == "Mended line here." for l in lines)
    assert any(T.UNCLEAR_EN in l.check_note for l in lines)


def test_a_misheard_word_is_flagged_and_translated_for_what_was_likely_said(cfg, media_root, monkeypatch):
    # "Uncle, you're in trouble" is good English: only the story shows 삼촌 should have been 삼천.
    from aidub import jobs as J, lines as L, translate as T
    monkeypatch.setenv("FAKE_LLM_MISHEAR", "1")
    from aidub.service import Service
    from tests.test_pipeline import run_service_job
    from tests import synth
    job = run_service_job(Service(cfg), synth.episode(media_root / "Misheard (2020).mkv"))
    assert job["status"] == J.DONE, job["message"]
    qc = job["record"]["qc"]["misheard_check"]
    assert qc["flagged"] >= 1 and qc["mended"] >= 1
    lines = L.load(cfg.work / f"job-{job['id']}" / "lines.json")
    hit = [l for l in lines if T.MISHEARD in l.check_note and "may be" in l.check_note]
    assert hit and any(l.en == "The likely words." for l in hit)


def test_the_read_back_holds_back_polish_and_fragments():
    from aidub import translate as T
    assert T._small_change("Nobody.", "nobody")                         # case and punctuation
    assert T._small_change("You have no talent for it.", "I have no talent for it.")   # I/you swapped
    assert not T._small_change("He's here.", "She's here.")             # a he/she fixed
    assert not T._small_change("Uncle, you're in trouble.", "Three thousand is a bit much.")
    by_id = {k: None for k in range(1, 6)}
    final = {1: {"en": "Our life is..."}, 2: {"en": "short and cruel."}, 3: {"en": "Rio."},
             4: {"en": "Watching cola ads?"}, 5: {"en": "and then"}}
    assert T._part_of_sentence(1, by_id, final)      # trails off
    assert T._part_of_sentence(2, by_id, final)      # finishes the line before
    assert T._part_of_sentence(3, by_id, final)      # a name called out
    assert not T._part_of_sentence(4, by_id, final)  # a whole line that may not make sense
    assert T._part_of_sentence(5, by_id, final)


def test_the_second_recogniser_is_offered_where_it_heard_the_film_language_differently(cfg, tmp_path):
    from aidub import translate as T
    from aidub.job import Job
    from aidub.profiles import Profiles
    job = Job(cfg, 1, tmp_path / "ep.mkv", Profiles(cfg.appdata).get_or_create("Knife"), {})
    job.set("diarization", {"segments": [{"start": 0.0, "end": 1.0}, {"start": 2.0, "end": 3.0},
                                         {"start": 4.0, "end": 5.0}]})
    job.set("events", [{"language": "ko", "text": "린도 봤어요"}, {"language": "ko", "text": "삼촌 좀 그런데."},
                       {"language": "ja", "text": "ほラボロ。"}])
    lines = [L.Line(id=1, start=0.0, end=1.0, kind=L.SPEECH, source_text="그림 도 박사 님", text_origin="asr"),
             L.Line(id=2, start=2.0, end=3.0, kind=L.SPEECH, source_text="삼촌 좀 그런데", text_origin="asr"),
             L.Line(id=3, start=4.0, end=5.0, kind=L.SPEECH, source_text="콜라 보는", text_origin="asr")]
    got = T.also_heard(job, lines, "ko")
    assert got == {1: "린도 봤어요"}   # the same words aren't offered, nor another language's


def test_the_misheard_note_names_just_the_words():
    from aidub import translate as T
    assert T._may_be("삼촌 좀 그런데", "삼천 좀 그런데") == "삼촌 may be 삼천"
    assert T._may_be("아 그림 도 박사 님 그 새끼 보냈 어요", "아 구름도 박사님 그 새끼 보냈어요") == "그림 도 박사 님 may be 구름도 박사님"
