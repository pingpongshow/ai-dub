"""A film's sound can start after its picture, or have a hole in it. Hope's starts 15.06 s in: read
as it comes, its dub played 15 s ahead of the film."""

import subprocess

import numpy as np
import pytest

from aidub import audit, media, review

RATE = 48000


def ff(*args):
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", *map(str, args)], check=True)


def beeps(path):
    """(start of every beep) in a file's first audio track, as read by Ai Dub."""
    x, sr = media.read_wav(path, mono=True)
    e = np.abs(x[: len(x) // 480 * 480, 0]).reshape(-1, 480).max(axis=1) > 0.05
    return [round(i * 480 / sr, 2) for i in np.flatnonzero(e & ~np.concatenate([[False], e[:-1]]))]


@pytest.fixture
def late(tmp_path):
    """8 s of picture; the sound starts at 3 s, with a beep 1 s into it (4 s into the film)."""
    tone = tmp_path / "tone.wav"
    ff("-f", "lavfi", "-i", "aevalsrc='0.5*sin(2*PI*800*t)*between(t,1,1.5)':s=48000:d=5", "-ac", "6", tone)
    film = tmp_path / "late.mkv"
    ff("-f", "lavfi", "-i", "testsrc=s=128x72:r=24:d=8", "-itsoffset", "3", "-i", tone, "-map", "0:v", "-map", "1:a",
       "-c:v", "libx264", "-c:a", "ac3", film)
    return film


def test_sound_that_starts_late_stays_at_its_time(tmp_path, late):
    wav = media.extract_audio(late, 1, tmp_path / "a.wav")
    assert beeps(wav) == pytest.approx([4.0], abs=0.03)
    info = media.read_wav(wav)[0]
    assert info.shape[1] == 6 and abs(len(info) / RATE - 8) < 0.1
    assert beeps(media.extract_audio(late, 1, tmp_path / "b.wav", channels=1)) == pytest.approx([4.0], abs=0.03)
    assert beeps(audit.extract(late, 1, tmp_path / "c.wav")) == pytest.approx([4.0], abs=0.03)


def test_a_part_of_the_film_is_cut_where_asked(tmp_path, late):
    assert beeps(media.extract_audio(late, 1, tmp_path / "a.wav", start=3.5, duration=3)) == pytest.approx([0.5], abs=0.05)


def test_the_preview_keeps_the_sound_at_its_time(tmp_path, late):
    out = tmp_path / "preview.mp4"
    review._preview(late, 1, True, out)
    start = [s for s in media.probe(out).streams if s.type == "audio"]
    assert start and beeps(media.extract_audio(out, start[0].index, tmp_path / "p.wav")) == pytest.approx([4.0], abs=0.05)


def test_a_hole_in_the_sound_is_silence(tmp_path):
    parts = []
    for i, at in enumerate((0, 5)):   # 2 s of sound at 0 s and at 5 s, each starting with a beep
        p = tmp_path / f"p{i}.mka"
        ff("-f", "lavfi", "-i", "aevalsrc='0.5*sin(2*PI*800*t)*between(t,0.5,1)':s=48000:d=2", "-c:a", "ac3", p)
        parts.append(f"file '{p}'\nduration {5 if i == 0 else 2}\n")
    (tmp_path / "list.txt").write_text("".join(parts))
    ff("-f", "concat", "-safe", "0", "-i", tmp_path / "list.txt", "-c", "copy", tmp_path / "hole.mka")
    assert beeps(media.extract_audio(tmp_path / "hole.mka", 0, tmp_path / "h.wav")) == pytest.approx([0.5, 5.5], abs=0.05)


def test_ordinary_sound_is_read_as_before(tmp_path):
    f = tmp_path / "plain.mkv"
    ff("-f", "lavfi", "-i", "testsrc=s=128x72:r=24:d=4", "-f", "lavfi", "-i", "anoisesrc=d=4:r=48000:seed=3", "-c:v", "libx264",
       "-c:a", "flac", f)
    ff("-i", f, "-map", "0:1", "-c:a", "pcm_f32le", tmp_path / "was.wav")
    a, b = media.read_wav(media.extract_audio(f, 1, tmp_path / "now.wav"))[0], media.read_wav(tmp_path / "was.wav")[0]
    assert a.shape == b.shape and np.abs(a - b).max() < 1e-4
