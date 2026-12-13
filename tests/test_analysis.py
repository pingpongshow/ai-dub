"""Analysis before the review: songs and credits judged on the line itself, unsubtitled
chatter, speakers too short to embed, gender by vote, fewer empty characters, SenseVoice
told the film's language, and the faster speaker linking."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from aidub import lines as L
from aidub import profiles, speakers
from aidub.subtitles.model import DIALOGUE


class Job:
    """Just enough of a job for the analysis steps."""
    def __init__(self, data=None, cfg=None):
        self.data, self.qc, self._cfg = dict(data or {}), {}, cfg or {}
        self.cfg = SimpleNamespace(get=lambda k, d=None: self._cfg.get(k, d))
        self.logs = []

    def __getitem__(self, k):
        return self.data[k]

    def get(self, k, d=None):
        return self.data.get(k, d)

    def set(self, k, v):
        self.data[k] = v

    def log(self, m):
        self.logs.append(m)


def f0(*parts):
    """Pitch track (Hz every 10 ms) from (seconds, kind, semitones over 55 Hz): 'sing' holds
    notes, 'speak' glides, 'rest' is silent."""
    out = []
    for seconds, kind, st in parts:
        t = np.arange(int(seconds * 100)) * 0.01
        if kind == "rest":
            out.append(np.zeros(t.size))
            continue
        if kind == "sing":
            curve = st + 2 * (np.floor(t / 0.6) % 3) + 0.4 * np.sin(2 * np.pi * 6 * t)
        else:
            curve = st + 4 * np.sin(2 * np.pi * 2.5 * t)
        f = 55 * 2 ** (curve / 12)
        if kind == "speak":
            f[(t % 0.3) > 0.24] = 0
        out.append(f)
    return np.concatenate(out).astype(np.float32)


def pitch_job(tmp_path, track, data=None, cfg=None):
    np.save(tmp_path / "pitch.npy", track)
    return Job({"pitch": {"path": str(tmp_path / "pitch.npy"), "hop": 0.01}, **(data or {})}, cfg)


def cue(a, b, text="Hello."):
    return SimpleNamespace(start=a, end=b, text=text, kind=DIALOGUE)


# --- speaker linking ----------------------------------------------------------------------

def link_reference(vectors, threshold, cannot_link=None, must_link=None):
    """speakers.link as it was: every pair's mean recomputed after each merge."""
    n = len(vectors)
    if n == 0:
        return []
    x = speakers.normalize(vectors)
    sim = x @ x.T
    clusters = {i: [i] for i in range(n)}
    forbid = cannot_link or set()

    def blocked(a, b):
        return any((i, j) in forbid or (j, i) in forbid for i in a for j in b)

    home = list(range(n))
    for i, j in must_link or []:
        a, b = home[i], home[j]
        if a == b or blocked(clusters[a], clusters[b]):
            continue
        for k in clusters[b]:
            home[k] = a
        clusters[a].extend(clusters.pop(b))
    while len(clusters) > 1:
        best, pair = -2.0, None
        keys = list(clusters)
        for ai in range(len(keys)):
            for bi in range(ai + 1, len(keys)):
                a, b = clusters[keys[ai]], clusters[keys[bi]]
                s = float(sim[np.ix_(a, b)].mean())
                if s > best and not blocked(a, b):
                    best, pair = s, (keys[ai], keys[bi])
        if pair is None or best < threshold:
            break
        a, b = pair
        clusters[a].extend(clusters.pop(b))
    labels = [0] * n
    for c, (_, members) in enumerate(sorted(clusters.items(), key=lambda kv: -len(kv[1]))):
        for i in members:
            labels[i] = c
    return labels


def test_fast_link_gives_the_same_clusters_as_before():
    rng = np.random.default_rng(7)
    for t in range(150):
        n, d = int(rng.integers(1, 35)), int(rng.integers(2, 12))
        v = rng.normal(size=(n, d))
        if t % 3 == 0:  # repeated voices: exact ties
            v = v[rng.integers(0, n, n)]
        win = rng.integers(0, max(1, n // 3), n)
        cannot = {(i, j) for i in range(n) for j in range(n) if i != j and win[i] == win[j]} if t % 2 else set()
        must = [(int(rng.integers(0, n)), int(rng.integers(0, n))) for _ in range(int(rng.integers(0, 4)))]
        thr = float(rng.uniform(-0.2, 0.7))
        assert speakers.link(v.tolist(), thr, cannot, must) == link_reference(v.tolist(), thr, cannot, must), t


def test_fast_link_is_fast():
    import time
    rng = np.random.default_rng(1)
    v = rng.normal(size=(300, 32))
    v[:, :4] += 3
    win = np.arange(300) // 3
    cannot = {(i, j) for i in range(300) for j in range(300) if i != j and win[i] == win[j]}
    t = time.time()
    speakers.link(v.tolist(), 0.3, cannot)
    assert time.time() - t < 5.0  # the all-pairs search took about 25 s


# --- songs and credits judged on the line itself ------------------------------------------

def test_dialogue_over_the_credits_is_dubbed_and_the_song_stays(tmp_path, monkeypatch):
    from aidub import align
    # 0-10 s sung, 10-20 s spoken: all inside the opening credits.
    job = pitch_job(tmp_path, f0((10, "sing", 20), (10, "speak", 10)))
    monkeypatch.setattr(align, "load_chosen", lambda j, w: [])

    def ln(i, a, b, text, why="opening or end credits", **kw):
        return L.Line(i, a, b, source_text=text, kind=L.SONG, kept_why=why, source_lang="ko", **kw)
    lines = [ln(1, 2, 6, "사랑해 너를"),                  # sung
             ln(2, 12, 15, "그냥 진짜 가자"),               # spoken words over the credits
             ln(3, 15.5, 16.0, "가자고"),                   # too short to be sure
             ln(4, 16.5, 18.5, "아"),                       # no words
             ln(5, 12, 14, "어디 가는 거야", decided="keep"),  # you kept it
             ln(6, 12, 15, "그냥 진짜 가자", why="show rule: Opening (set on E01)")]
    assert align.spoken_under_titles(job, lines, [], "ko") == 1
    assert [x.kind for x in lines] == [L.SONG, L.SPEECH, L.SONG, L.SONG, L.SONG, L.SONG]
    assert job.qc["spoken_under_titles_unsubtitled"] == 1


def test_context_songs_need_the_lines_own_held_notes():
    from aidub import align

    def ln(i, a, b, own, kind=L.SPEECH, spk="S1"):
        return L.Line(i, a, b, source_text="行き当たり", speaker=spk, events=["BGM"], music_db=-2.0,
                      kind=kind, sung_own=own)
    # A sung line, then a spoken one beside it: not carried into the song.
    lines = [ln(1, 0, 3, 0.8, L.SONG), ln(2, 4, 6, 0.1), ln(3, 4.5, 6.5, -1.0)]
    align.extend_songs(lines, "ja", pitched=True)
    assert [x.kind for x in lines] == [L.SONG, L.SPEECH, L.SONG]  # too little voice to judge: as before
    # A line joined through a neighbour carries the song on only if it holds notes itself.
    lines = [ln(1, 0, 3, 0.8, L.SONG), ln(2, 5, 7, -1.0), ln(3, 12, 13.5, -1.0)]
    align.extend_songs(lines, "ja", pitched=True)
    assert [x.kind for x in lines] == [L.SONG, L.SONG, L.SPEECH]
    lines = [ln(1, 0, 3, 0.8, L.SONG), ln(2, 5, 7, 0.7), ln(3, 12, 13.5, -1.0)]
    align.extend_songs(lines, "ja", pitched=True)
    assert [x.kind for x in lines] == [L.SONG, L.SONG, L.SONG]
    # Without a pitch track, as before: neighbours chain.
    lines = [ln(1, 0, 3, 0.8, L.SONG), ln(2, 5, 7, -1.0), ln(3, 12, 13.5, -1.0)]
    align.extend_songs(lines, "ja")
    assert [x.kind for x in lines] == [L.SONG, L.SONG, L.SONG]


def test_held_notes_around_a_line_dont_make_a_spoken_line_sung(tmp_path, monkeypatch):
    from aidub import align
    # Singing all around 20-22 s, which is spoken.
    job = pitch_job(tmp_path, f0((20, "sing", 20), (2, "speak", 10), (20, "sing", 20)))
    monkeypatch.setattr(align, "load_chosen", lambda j, w: [cue(100, 101)] if w == "english" else [])
    lines = [L.Line(1, 20.2, 21.8, source_text="x", music_db=-3), L.Line(2, 5, 9, source_text="x", music_db=-3)]
    align.mark_singing(job, lines)
    assert lines[0].sung >= 0.4 and lines[0].sung_own < 0.4
    assert [x.kind for x in lines] == [L.SPEECH, L.SONG]


def classify_job(turns, events, **data):
    return Job({"diarization": {"segments": turns}, "events": events, "ingest": data.pop("ingest", {}),
                "subtitles": {"source_language": data.pop("lang", "ko")}, **data})


def test_a_turns_tags_count_only_over_most_of_the_line(monkeypatch):
    from aidub import align
    monkeypatch.setattr(align, "load_chosen", lambda j, w: [])
    turns = [{"start": 0.0, "end": 10.0, "speaker": "S1"}, {"start": 9.0, "end": 13.0, "speaker": "S2"}]
    events = [{"events": ["Sing"]}, {"events": []}]
    lines = [L.Line(1, 9.2, 12.0, source_text="어디 가는 거야"),          # the singer's turn brushes it
             L.Line(2, 2.0, 6.0, source_text="사랑해 너를", sung_own=0.7),  # sung
             L.Line(3, 6.0, 8.0, source_text="그냥 진짜 가자", sung_own=0.1)]  # tagged, but spoken
    align.classify(classify_job(turns, events), lines)
    assert [x.kind for x in lines] == [L.SPEECH, L.SONG, L.SPEECH]
    assert lines[1].kept_why == "heard as singing"


def test_a_laugh_tag_over_real_words_stays_speech(monkeypatch):
    from aidub import align
    monkeypatch.setattr(align, "load_chosen", lambda j, w: [])
    turns = [{"start": 0.0, "end": 10.0, "speaker": "S1"}]
    lines = [L.Line(1, 1, 2, source_text="그냥 진짜", heard_chars=4), L.Line(2, 3, 4, source_text="흐흐흐", heard_chars=3)]
    align.classify(classify_job(turns, [{"events": ["Laughter"]}]), lines)
    assert [x.kind for x in lines] == [L.SPEECH, L.WORDLESS]


def test_english_lines_come_from_recognitions_language(monkeypatch):
    from aidub import align
    monkeypatch.setattr(align, "load_chosen", lambda j, w: [])
    turns = [{"start": 0.0, "end": 20.0, "speaker": "S1"}]
    asr = {"segments": [{"start": 0.0, "end": 5.0, "language": "en"}, {"start": 5.0, "end": 20.0, "language": "ko"}]}
    lines = [L.Line(1, 1, 3, source_text="Thank you so much"), L.Line(2, 6, 8, source_text="OK"),
             L.Line(3, 9, 11, source_text="정말 고마워")]
    # SenseVoice was told Korean: its language says nothing.
    job = classify_job(turns, [{"language": "en"}], asr=asr, events_language="ko")
    align.classify(job, lines)
    assert [x.kind for x in lines] == [L.ENGLISH, L.SPEECH, L.SPEECH]
    # Recognition told the language: two English words in Latin letters are English.
    lines = [L.Line(1, 6, 8, source_text="Thank you"), L.Line(2, 9, 11, source_text="OK")]
    align.classify(classify_job(turns, [{"language": "ko"}], asr=asr, events_language="ko",
                                ingest={"language": "ko"}), lines)
    assert [x.kind for x in lines] == [L.ENGLISH, L.SPEECH]
    # An older job, SenseVoice guessing per turn: its "en" still counts.
    lines = [L.Line(1, 6, 8, source_text="Yes")]
    align.classify(classify_job(turns, [{"language": "en"}], asr=asr), lines)
    assert lines[0].kind == L.ENGLISH


# --- unsubtitled chatter ------------------------------------------------------------------

def test_unsubtitled_speech_is_chatter_unless_plainly_dialogue():
    from aidub import align

    def ln(i, a, b, db=-30.0, music=-10.0, **kw):
        return L.Line(i, a, b, source_text="何か", loudness_db=db, music_db=music, **kw)
    talk = [cue(k * 2, k * 2 + 1.5) for k in range(8)]
    subbed = [ln(k + 11, k * 2, k * 2 + 1.5) for k in range(8)]
    rest = [ln(5, 20, 22.5),                       # long, at the usual level, music quieter: dialogue
            ln(6, 23, 24),                         # short
            ln(7, 25, 28, db=-40.0),               # quiet: someone in the background
            ln(8, 29, 31, music=2.0),              # under music louder than the voice
            ln(9, 32, 34, agree=0.05),             # SenseVoice heard other words
            ln(10, 35, 36, decided="dub")]         # you dub it
    lines = subbed + rest
    assert align.unsubtitled_chatter(lines, talk) == 4
    assert [x.kind for x in rest] == [L.SPEECH, L.BACKGROUND, L.BACKGROUND, L.BACKGROUND, L.BACKGROUND, L.SPEECH]
    assert rest[1].kept_why == align.CHATTER_WHY
    assert all(x.kind == L.SPEECH for x in subbed)
    # No English subtitles, or a track carrying little of the speech: nothing is kept for that.
    lines = [ln(1, 0, 1), ln(2, 3, 4)]
    assert align.unsubtitled_chatter(lines, []) == 0
    lines = [ln(1, 0, 2), ln(2, 23, 24), ln(3, 25, 26), ln(4, 27, 28)]
    assert align.unsubtitled_chatter(lines, [cue(0, 2)]) == 0


def test_agreement_between_the_two_recognisers():
    from aidub import align
    turns = [{"start": 0.0, "end": 5.0, "speaker": "S1"}, {"start": 5.0, "end": 9.0, "speaker": "S2"}]
    events = [{"text": "今日はいい天気ですね。"}, {"text": ""}]
    job = Job({"diarization": {"segments": turns}, "events": events})
    lines = [L.Line(1, 0.5, 2.5, source_text="今日はいい天気"), L.Line(2, 3, 4, source_text="ばかやろう"),
             L.Line(3, 6, 8, source_text="行くぞ"),                              # SenseVoice wrote nothing
             L.Line(4, 1, 2, source_text="今日", english_ref="Today", text_origin="asr")]
    assert align.agreement(job, lines) == 2
    assert lines[0].agree == 1.0 and lines[1].agree < 0.2
    assert lines[2].agree == -1.0 and lines[3].agree == -1.0


# --- speakers -----------------------------------------------------------------------------

def test_a_short_window_speaker_never_joins_someone_in_its_own_window():
    from aidub import diarize
    locals_ = ["0:spk0", "0:spk1", "1:spk0"]
    vecs = [[1, 0, 0], [0, 1, 0], [0.9, 0.1, 0]]
    labels = [0, 1, 0]                       # S1 in windows 0 and 1, S2 in window 0
    global_of = {loc: f"S{lab + 1}" for loc, lab in zip(locals_, labels)}
    # Sounds like S1, but S1 talks in window 0: not S1, and nobody else is alike enough.
    assert diarize.short_speaker("0:spk2", [1, 0, 0], locals_, vecs, labels, global_of, 0.45) == "S3"
    # In window 2 it is S1.
    assert diarize.short_speaker("2:spk0", [1, 0.05, 0], locals_, vecs, labels, global_of, 0.45) == "S1"
    # Nothing to embed: a speaker of its own.
    global_of["2:spk1"] = "S3"
    assert diarize.short_speaker("2:spk2", [], locals_, vecs, labels, global_of, 0.45) == "S4"


@pytest.mark.parametrize("faces", [False, True])
def test_relink_places_a_speaker_too_short_to_embed_by_pitch(tmp_path, faces):
    from aidub import config, identity
    # Window 0: a man (S1, 10-20 s, low) and a woman (S2, 30-40 s, high). Window 1: a short
    # speaker (S3, 50-51.5 s, low): the man by pitch. Window 1 also: S4 (60-61 s, high), the
    # only high voice of another window being the woman... who is S2: joined. S5, mid pitch
    # between them in window 2: left alone, under a name nobody else has.
    track = f0((10, "rest", 0), (10, "speak", 14), (10, "rest", 0), (10, "speak", 27), (10, "rest", 0),
               (1.5, "speak", 14), (8.5, "rest", 0), (1, "speak", 27), (9, "rest", 0), (1, "speak", 20.7))
    job = pitch_job(tmp_path, track)
    job.cfg = config.Config(config._merge(__import__("yaml").safe_load(config.DEFAULTS_FILE.read_text()), {}), None, {})
    job.path = lambda *p: tmp_path.joinpath(*p)
    job.cfg.data["speakers"]["absorb_s"] = 0
    # With a face clearly talking too: its print once took the pitch track's name, and the film
    # stopped here ("A Honeymoon in Hell": 'list' object has no attribute 'voiced_st').
    job.cfg.data["speakers"]["face_links"] = faces
    (tmp_path / "faces.json").write_text(json.dumps(
        [{"id": i, "faces": [{"score": 1.0, "print": [float(i == 1), float(i == 2)]}]} for i in (1, 2)]))
    segs = [{"start": 10, "end": 20, "speaker": "S1", "window": 0, "local": "0:a", "emb": [1, 0, 0]},
            {"start": 30, "end": 40, "speaker": "S2", "window": 0, "local": "0:b", "emb": [0, 1, 0]},
            {"start": 50, "end": 51.5, "speaker": "S3", "window": 1, "local": "1:a"},
            {"start": 60, "end": 61, "speaker": "S4", "window": 1, "local": "1:b"},
            {"start": 70, "end": 71, "speaker": "S5", "window": 2, "local": "2:a"}]
    for s in segs:
        s["overlap"] = False
    job.data["diarization"] = {"segments": segs, "speakers": {f"S{i}": {"gender": ""} for i in range(1, 6)}}
    lines = [L.Line(i + 1, s["start"], s["end"], speaker=s["speaker"]) for i, s in enumerate(segs)]
    identity.relink(job, lines)
    who = [ln.speaker for ln in lines]
    assert who[2] == who[0] and who[3] == who[1]
    assert who[4] not in who[:4]
    assert job.qc["speakers_placed_by_pitch"] == 2


def test_a_speaker_with_nothing_to_dub_gets_no_character(tmp_path):
    from aidub import voicebank
    prof = profiles.Profiles(tmp_path).get_or_create("Crowd")
    job = Job({"diarization": {"speakers": {"S1": {"embedding": [1, 0, 0, 0], "seconds": 30},
                                            "S2": {"embedding": [0, 1, 0, 0], "seconds": 1.2},
                                            "S3": {"embedding": [0, 0, 1, 0], "seconds": 1.0},
                                            "S4": {"embedding": [0, 0, 0, 1], "seconds": 5.0}}}})
    lines = [L.Line(1, 0, 2, speaker="S1"), L.Line(2, 3, 4, speaker="S2", kind=L.WORDLESS),
             L.Line(3, 5, 6, speaker="S3"), L.Line(4, 7, 8, speaker="S4", kind=L.BACKGROUND)]
    mapping = voicebank.link_characters(job, prof, lines)
    assert set(mapping) == {"S1", "S3", "S4"}         # S3 has a line to dub, S4 five seconds of speech
    assert lines[1].character == "" and len(prof.characters) == 3
    assert job.qc["speakers_without_character"] == 1


def test_gender_is_voted_over_all_lines_and_pitch(tmp_path):
    from aidub import voicebank
    prof = profiles.Profiles(tmp_path / "p").get_or_create("Votes")
    man, woman, unsure, mine = (prof.new_character(n, gender="female") for n in ("Man", "Woman", "Unsure", "Mine"))
    prof.characters[mine]["gender_by_user"] = True
    # 0-20 s a low voice, 20-40 s a high one, 40-60 s in between.
    job = pitch_job(tmp_path, f0((20, "speak", 14), (20, "speak", 27), (20, "speak", 20.7)))
    job.src = SimpleNamespace(name="E01.mkv")

    def ln(i, a, b, cid):
        return L.Line(i, a, b, character=cid)
    lines = [ln(1, 1, 5, man), ln(2, 6, 9, man), ln(3, 21, 25, woman), ln(4, 41, 45, unsure), ln(5, 10, 12, mine)]
    p = {"male": 0.7, "female": 0.3, "child": 0.0}
    voices = {1: {"gender_p": {"male": 0.3, "female": 0.7}}, 2: {"gender_p": p},      # one guess wrong
              3: {"gender": "female"}, 4: {"gender_p": {"male": 0.5, "female": 0.5}}, 5: {"gender_p": p}}
    changed = voicebank.vote_genders(job, prof, lines, voices)
    assert prof.characters[man]["gender"] == "male"
    assert prof.characters[woman]["gender"] == "female"
    assert prof.characters[unsure]["gender"] == ""           # too close to call: unknown, rules nothing out
    assert prof.characters[mine]["gender"] == "female"       # you set it
    assert changed == {man: "male", unsure: ""}
    # The votes add up over episodes: one episode of the other gender's guesses doesn't flip it.
    job.src = SimpleNamespace(name="E02.mkv")
    job.data["pitch"] = None
    voicebank.vote_genders(job, prof, [ln(1, 1, 3, man)], {1: {"gender_p": {"male": 0.4, "female": 0.6}}})
    assert prof.characters[man]["gender"] == "male" and set(prof.characters[man]["gender_votes"]) == {"E01.mkv", "E02.mkv"}


def test_sensevoice_is_told_the_films_language():
    from aidub import events
    assert events.film_language(Job({"asr": {"language": "ko"}})) == "ko"
    assert events.film_language(Job({"asr": {"language": ""}, "ingest": {"language": "ja"}})) == "ja"
    assert events.film_language(Job({"asr": {"language": "th"}})) == ""     # one it doesn't know: it guesses
