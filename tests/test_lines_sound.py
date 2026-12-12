"""What a listener hears that the words alone don't show: takes drawn out into groans, names
recognition can't spell, room tone made of speech, and a speaker's voice changing mid-scene."""

import numpy as np

from aidub import lines as L
from aidub import mix, speak, voicebank, voiced


def test_a_take_drawn_out_into_a_groan_does_not_pass():
    assert speak.dragged("So that's him...", 3.09, 1.12)      # Midnight Diner 2, 89:35
    assert speak.dragged("That boy!", 2.55, 1.1)
    assert not speak.dragged("So that's him...", 1.3, 1.12)
    assert not speak.dragged("Are you tired, Mother? Shall I massage your shoulders?", 2.62, 2.88)
    assert not speak.dragged("Noooo!", 2.4, 2.3)               # the original draws it out as long
    cfg = {}
    fine = {"wer": 0.0, "missed": [], "words": 3, "sim": None, "score": 0.5}
    slow = {**fine, "dragged": True, "score": 0.9}
    assert speak._passes(fine, cfg) and not speak._passes(slow, cfg)
    assert speak._verdict({"slow": slow, "fine": fine}, cfg) == ("fine", "pass")
    assert speak._verdict({"slow": slow}, cfg) == ("slow", "rescue")  # still better than the original


def test_a_name_recognition_spells_its_own_way_passes():
    assert speak.name_alike("It's Carven Ma Griffe.", "It's Carvin McGriff.", [])
    assert not speak.name_alike("It's Carven Ma Griffe.", "It's Kevin.", [])
    assert not speak.name_alike("It's Carven Ma Griffe.", "It's Carvin McGriff.", ["it's"])
    assert not speak.name_alike("It is cold today.", "It is gold today.", [])  # no name in it
    s = {"wer": 0.4, "missed": [], "words": 5, "sim": None, "name_alike": True}
    assert speak._passes(s, {}) and not speak._passes({**s, "name_alike": False}, {})


def test_room_tone_is_never_made_of_a_voice_no_line_covers():
    n = 10 * mix.SR
    on = np.zeros(1000, bool)
    on[300:500] = True  # someone speaks at 3-5 s, and no line says so
    lines = [L.Line(id=1, start=6.0, end=7.0)]
    free = mix.between_lines(n, lines, voice=voiced.Voice(on, 0.01))
    assert not free[int(3.0 * mix.SR): int(5.0 * mix.SR)].any() and free[int(1.0 * mix.SR)]
    assert mix.between_lines(n, lines)[int(4.0 * mix.SR)]


class _Prof:
    root = None

    def __init__(self, root):
        self.root = root

    def refs(self, cid):
        return [{"file": "bank.flac"}]


def test_a_narrators_lines_take_the_voice_of_the_one_beside_them(tmp_path):
    def line(i, a, b, note="", **kw):
        return L.Line(id=i, start=a, end=b, kind=L.SPEECH, character="c2", voice_note=note, **kw)
    # Midnight Diner 2, 103:37: the first line of the narration from its own clip, the rest given
    # to the same speaker by hand and voiced from his conversation voice.
    first = line(1, 10.0, 14.5, "own line as reference (voice didn't match Character 2)")
    rest = [line(2, 15.0, 17.7, "your choice", voice="bank.flac"), line(3, 19.0, 22.5)]
    far = line(4, 90.0, 92.0)
    every = [first, *rest, far]
    for ln in (*rest, far):
        voicebank.voice_for(_Prof(tmp_path), ln, every)
    assert all(ln.voice == "" and ln.voice_at == [10.0, 14.5] and "your choice" in ln.voice_note for ln in rest)
    assert far.voice.endswith("bank.flac") and far.voice_at == []
    # Their usual voice next to it: the bank clip as before.
    first.voice_note = "own line as reference"
    voicebank.voice_for(_Prof(tmp_path), rest[0], every)
    assert rest[0].voice.endswith("bank.flac") and rest[0].voice_at == []
