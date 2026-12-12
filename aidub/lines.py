"""The per-line table: the central data structure of a job.

Every step after alignment works line by line, and each line's audio is its own
file until the mix.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

SPEECH, ENGLISH, WORDLESS, SONG, CROWD, BACKGROUND = "speech", "english", "wordless", "song", "crowd", "background"
# crowd: several people talking at once; background: speech that is part of the background
# sound (a station announcement, a TV across the room), so it stays in the music & effects.


@dataclass
class Word:
    text: str
    start: float
    end: float


@dataclass
class Line:
    id: int
    start: float
    end: float
    speaker: str = ""                 # diarization cluster id ("S3")
    character: str = ""               # profile character id
    name_hint: str = ""               # character name from the subtitle, when it gives one
    kind: str = SPEECH
    source_text: str = ""
    source_lang: str = ""
    text_origin: str = "asr"          # "asr", "subtitle:<label>", "subtitle-en:<label>"
    english_ref: str = ""             # English subtitle for this line, when it agrees with the speech
    english_context: str = ""         # nearby subtitle text that may not match this line exactly (hint only)
    words: list[Word] = field(default_factory=list)
    heard_chars: int = -1              # characters speech recognition heard in this span (-1: not measured)
    relisten: str = ""                # what recognition heard re-listening to this line alone (wordless check)
    subtitle_text: str = ""           # the source subtitle's wording, where recognition heard something else
    music_db: float = -99.0           # music & effects level under the line, relative to the voice
    sung: float = 0.0                 # share of the voice around the line (±10 s) on held notes (singing)
    sung_own: float = -1.0            # share of the line's own voice on held notes (-1: too little voice, or no pitch)
    agree: float = -1.0               # how much of what recognition heard here SenseVoice heard too, 0..1 (-1: not measured)
    scene: int = 0
    overlap: bool = False
    emotion: str = ""                 # SenseVoice emotion tag
    events: list[str] = field(default_factory=list)
    loudness_db: float = -30.0
    pan: float = 0.0                  # -1 left .. +1 right
    en: str = ""                      # dubbed English line
    en_short: str = ""                # shorter alternative for overruns
    en_draft: str = ""                # a first translation shown on the review screen (no English subtitles)
    en_doubt: str = ""                # why that draft may be wrong (the words misheard, nothing came back)
    en_from: str = ""                 # "subtitle": written from the English subtitle (checked against the speech);
                                      # "script": from the subtitles as the script (translate.lead: subtitle_only)
    check_note: str = ""              # why a reviewer should listen to this line (subtitle differs from the speech...)
    voice: str = ""                   # reference clip used
    voice_note: str = ""              # minor-speaker substitution, if any
    voice_at: list[float] = field(default_factory=list)  # [from, to] of the original the voice is cloned from,
                                      # when that is another line's clip (a narrator's lines in one voice)
    take: str = ""                    # chosen fitted audio file
    take_scores: dict = field(default_factory=dict)
    fit: dict = field(default_factory=dict)
    fallback: str = ""                # why the original audio was kept, if it was
    kept_why: str = ""                # why a song / titles line keeps the original (for the review screen)
    decided: str = ""                 # "keep" or "dub" when the review screen decided it; nothing overrules it
    tone: str = ""                    # the emotion the review asked for ("angry", ...; speak.EMOTIONS), in place of
                                      # the original line's: "" voices it as the original says it

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    @property
    def dubbed(self) -> bool:
        return self.kind == SPEECH and not self.fallback


def save(lines: list[Line], path: Path) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps([asdict(l) for l in lines], ensure_ascii=False, indent=1))
    tmp.replace(path)


def load(path: Path) -> list[Line]:
    out = []
    for d in json.loads(path.read_text()):
        d["words"] = [Word(**w) for w in d.get("words", [])]
        out.append(Line(**d))
    return out
