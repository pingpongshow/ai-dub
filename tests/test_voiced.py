import numpy as np
import pytest

from aidub import lines as L
from aidub import voiced as V


class FakeJob:
    def __init__(self):
        self.qc, self.logs = {}, []

    def log(self, m):
        self.logs.append(m)


def _voice(spans, total=10.0, hop=0.01):
    on = np.zeros(int(total / hop), bool)
    for a, b in spans:
        on[int(a / hop): int(b / hop)] = True
    return V.Voice(on, hop)


def _line(i, a, b, text="", kind=L.SPEECH):
    return L.Line(id=i, start=a, end=b, source_text=text, kind=kind)


def test_how_long_a_line_takes_to_say():
    assert 0.8 < V.needed_s("何するんだい") < 1.0       # 7 morae
    assert V.needed_s("ね") < 0.5
    assert 0.3 < V.needed_s("What are you doing?") < 1.2


def test_a_line_is_muted_over_the_voice_that_runs_on_from_it():
    v = _voice([(1.0, 3.2)])
    # The aligner gave 1.6-2.5: the voice runs from 1.0 to 3.2.
    assert v.joined(1.6, 2.5, 0.0, 9.0) == (1.0, 3.2)
    # Never into the lines either side.
    assert v.joined(1.6, 2.5, 1.3, 2.9) == (1.3, 2.9)
    # Voice after a real pause is someone else's (or nothing to do with the line).
    v = _voice([(0.2, 0.6), (1.6, 2.5)])
    assert v.joined(1.6, 2.5, 0.0, 9.0) == (1.6, 2.5)


def test_a_line_timed_far_too_short_takes_its_times_from_the_voice():
    # Woman in the Dunes: 何するんだい at 3857.24-3857.56, said from 3855.92 to 3856.96.
    v = _voice([(5.92, 6.96)])
    lines = [_line(1, 2.0, 3.0, "はい"), _line(2, 7.24, 7.56, "何するんだい"), _line(3, 8.5, 9.0, "うん")]
    lines[1].words = [L.Word(text="何するんだい", start=7.24, end=7.56)]
    job = FakeJob()
    assert V.retime(job, lines, v) == 1
    assert (lines[1].start, lines[1].end) == (5.92, 7.56)
    assert lines[1].words == []  # misplaced: sync timing must not follow them
    assert job.qc["lines_retimed_by_voice"] == 1
    # Already right: left alone, and asking again changes nothing.
    assert V.retime(job, lines, v) == 0 and lines[0].start == 2.0


def test_retiming_never_reaches_back_into_the_line_before():
    v = _voice([(1.0, 3.0)])
    lines = [_line(1, 1.0, 2.0, "そうです", kind=L.WORDLESS), _line(2, 2.6, 2.7, "何するんだい")]
    V.retime(FakeJob(), lines, v)
    assert lines[1].start >= 2.0 + V.GAP_S - 1e-9


def test_a_line_far_shorter_than_the_voice_under_its_own_subtitle_takes_that_voice():
    # Woman in the Dunes: ワン (0.2 s) under "You idiot!", said from 7476.99 to 7479.33.
    v = _voice([(1.0, 3.3)])
    lines = [_line(1, 2.1, 2.3, "ワン"), _line(2, 5.0, 6.0, "はい")]
    job = FakeJob()
    assert V.retime(job, lines, v, cues=[(0.9, 3.5)]) == 1
    assert (lines[0].start, lines[0].end) == (1.0, 3.3)
    # A subtitle over two lines says nothing of either's voice.
    lines = [_line(1, 2.1, 2.3, "ワン"), _line(2, 3.0, 3.2, "うん")]
    assert V.retime(FakeJob(), lines, v, cues=[(0.9, 3.5)]) == 0


def test_a_shout_with_no_pitch_counts_as_voice():
    # バカバカしい at 53:54: loud, but the pitch tracker found no pitch in it.
    sr, hop = 16000, 0.01
    x = np.zeros(sr * 4, np.float32)
    x[int(1.0 * sr): int(1.6 * sr)] = 0.3 * np.random.default_rng(0).standard_normal(int(0.6 * sr))  # the shout
    x[int(1.6 * sr): int(2.4 * sr)] = 0.3 * np.sin(np.arange(int(0.8 * sr)) / sr * 2 * np.pi * 150)  # its line
    x[int(3.0 * sr): int(3.4 * sr)] = 0.003 * np.random.default_rng(1).standard_normal(int(0.4 * sr))  # quiet noise
    pitched = np.zeros(400, bool)
    pitched[160:240] = True
    v = V.Voice.from_signal(x, sr, pitched, hop, [_line(1, 1.6, 2.4, "バカバカしい")])
    assert v.joined(1.6, 2.4, 0.0, 9.0) == (1.0, 2.4)
    assert not v.runs(2.9, 3.5)  # quiet and unpitched: not voice


def test_a_line_on_a_murmur_takes_the_loud_voice_under_its_subtitle():
    # Woman in the Dunes 84:40: よっ ("Clear!") was put on a murmur at 5081.2; the shout at
    # 5080.1, 16 dB louder, played in Japanese.
    on = np.zeros(1000, bool)
    db = np.full(1000, -90.0)
    on[208:240], db[208:240] = True, -24.0   # the shout
    on[343:364], db[343:364] = True, -41.0   # the murmur the line got
    v = V.Voice(on, 0.01, db)
    lines = [_line(1, 3.235, 3.795, "よっ"), _line(2, 4.8, 5.8, "はい")]
    assert V.retime(FakeJob(), lines, v, cues=[(1.72, 3.8)]) == 1
    assert (lines[0].start, lines[0].end) == (2.08, 3.795)
    # Voice as quiet as the line's own is someone else's (or nothing to do with it).
    db[208:240] = -38.0
    lines = [_line(1, 3.235, 3.795, "よっ"), _line(2, 4.8, 5.8, "はい")]
    assert V.retime(FakeJob(), lines, V.Voice(on, 0.01, db), cues=[(1.72, 3.8)]) == 0


def test_a_line_that_only_touches_a_subtitle_does_not_make_it_shared():
    # Midnight Diner 2, 4:29: the line before ran 0.3 s into the subtitle, so the next line kept
    # its 1.6 s of the 4.2 s said there, and the rest played in Japanese.
    v = _voice([(1.0, 3.0), (4.5, 7.0), (7.4, 9.0)])
    lines = [_line(1, 1.0, 4.6, "ダメなこと自分で分かってたみたいで"), _line(2, 7.42, 9.0, "きちんとたたんであった")]
    cues = [(0.9, 4.3), (4.3, 9.6)]
    assert V.retime(FakeJob(), lines, v, cues=cues, keep={2}) == 0  # a reviewed line stays as it was heard
    assert V.retime(FakeJob(), lines, v, cues=cues) == 1
    assert lines[1].start < 4.7 and lines[1].end == 9.0


def test_the_rest_of_what_a_subtitle_says_does_not_play_in_the_original():
    # A second or more left out: the line is timed from all of its voice, though it covers over half.
    v = _voice([(4.6, 5.4), (5.9, 6.9), (7.4, 9.0)])
    lines = [_line(1, 1.0, 4.5, "みたいで"), _line(2, 7.4, 9.0, "きちんとたたんであった")]
    assert V.left_over(None, lines, [lines[1]], v, cues=[(4.4, 9.6)]) == [
        pytest.approx((4.6, 5.4), abs=0.02), pytest.approx((5.9, 6.9), abs=0.02)]
    assert V.retime(FakeJob(), lines, v, cues=[(4.4, 9.6)]) == 1
    assert (lines[1].start, lines[1].end) == pytest.approx((4.6, 9.0), abs=0.02)
    # Less than that: its times hold, and the scrap is muted. Another line's voice never is.
    v = _voice([(1.0, 3.0), (3.5, 4.1), (4.6, 5.0)])
    lines = [_line(1, 1.0, 3.0, "三回目だよ今日"), _line(2, 4.6, 5.0, "うん", kind=L.WORDLESS)]
    assert V.retime(FakeJob(), lines, v, cues=[(0.9, 5.2)]) == 0
    assert V.left_over(None, lines, lines[:1], v, cues=[(0.9, 5.2)]) == [pytest.approx((3.5, 4.1), abs=0.02)]
