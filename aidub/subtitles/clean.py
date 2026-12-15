"""Reading subtitle files and setting aside what isn't spoken dialogue.

Hearing-impaired tags, speaker labels, song lyrics, karaoke and on-screen sign
lines are kept out of the dub script. A subtitle added as a track keeps its
own text; this cleaning is only for the script.
"""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path

import pysubs2

from .model import DIALOGUE, HI, SIGN, SONG, Cue

ASS_TAG = re.compile(r"\{[^}]*\}")
HI_BRACKETS = re.compile(r"[\[\(（【][^\]\)）】]{0,150}[\]\)）】]")  # sound tags and translator's notes
SPEAKER_LABEL = re.compile(r"^\s*-?\s*([A-Z][A-Z0-9 .'\-]{0,24})\s*:\s+|^\s*([^\s:：a-z]{1,8})[：]\s*")
JP_SPEAKER = re.compile(r"^\s*[（(]([^）)]{1,12})[）)]\s*")
MUSIC = re.compile(r"[♪♫♬]")
SIGN_STYLES = re.compile(r"sign|title|note|screen|caption|text|card|eyecatch|logo", re.I)
SONG_STYLES = re.compile(r"(?<![a-z])(op|ed)(?![a-z])|^(op|ed)\d|song|karaoke|kfx|lyric|insert|opening|ending|romaji|kanji",
                         re.I)
POSITIONED = re.compile(r"\\pos\(|\\move\(|\\an[789]")
KARAOKE = re.compile(r"\\k[fo]?\d", re.I)
# Plain-text subtitles (SRT, VTT) carry no styles, so songs and on-screen text are told by
# what they say: a lyric written in romaji (often with its translation under it), a title
# naming the song, credits, "~ sign text ~" and episode title cards.
_SYL = r"(?:([kgsztdhbpmcj])(?=\1))?(?:[kgsztdnhbpmrwyfjv]?y?|ch|sh|ts)[aiueo]|n(?![aiueoy])"
ROMAJI_WORD = re.compile(rf"(?:{_SYL})+", re.I)
SONG_TITLE = re.compile(r"^\s*(?:(?:opening|ending|closing|theme|insert|image)\s+(?:song|theme)|(?:op|ed)\s*[:：])", re.I)
CREDIT = re.compile(r"^\s*(?:starring|(?:directed|written|produced|composed|performed|sung)\s+by|music\s+by|"
                    r"screenplay|original\s+(?:story|work)|executive\s+producer|lyrics\s+by|"
                    r"(?:main\s+)?cast\s*:|(?:series\s+)?director\s*:)", re.I)
TILDE_SIGN = re.compile(r"^\s*~[^~]+~")
NAME_ONLY = re.compile(r"(?:[A-Z][a-z'’\-]+\s+){0,3}[A-Z][a-z'’\-]+")  # "Ando Tamae": a credit, next to other credits
CREDIT_REACH_S = 8.0
FLASH_S = 1.0
TITLE_CARD = re.compile(r"^\s*(?:episode|ep\.?|chapter|part)\s*\d+\b|^\s*to\s+be\s+continued\b", re.I)


def decode(data: bytes) -> str:
    """Subtitle file text in whatever encoding it was saved in: UTF-8/16 (by BOM),
    else UTF-8, else the legacy encoding that reads cleanest (Shift-JIS, GBK, Big5,
    Korean, Windows Latin): a wrong guess shows up as half-width katakana, private-use
    or control characters."""
    for bom, enc in ((b"\xef\xbb\xbf", "utf-8-sig"), (b"\xff\xfe", "utf-16"), (b"\xfe\xff", "utf-16")):
        if data.startswith(bom):
            return data.decode(enc, errors="replace")
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        pass
    best, fewest = None, None
    for enc in ("cp932", "gb18030", "big5", "cp949", "cp1252"):
        try:
            text = data.decode(enc)
        except UnicodeDecodeError:
            continue
        odd = sum(1 for ch in text if "\uff61" <= ch <= "\uff9f" or "\ue000" <= ch <= "\uf8ff"
                  or (unicodedata.category(ch) == "Cc" and ch not in "\r\n\t"))
        if fewest is None or odd < fewest:
            best, fewest = text, odd
    return best if best is not None else data.decode("utf-8", errors="replace")


def load(path: str | Path, fmt: str | None = None, habits: dict | None = None) -> list[Cue]:
    """`habits`: a show's subtitle habits switched off on its Show rules (romaji_lyrics,
    tilde_signs: False), else every rule applies."""
    subs = pysubs2.SSAFile.from_string(decode(Path(path).read_bytes()), format_=fmt)
    is_ass = subs.format in ("ass", "ssa") or str(path).lower().endswith((".ass", ".ssa"))
    out = []
    turns: set[int] = set()  # cues split from a conversation: a shouted turn in capitals is still said
    for ev in subs.events:
        if ev.is_comment or ev.end <= ev.start:
            continue
        raw = ev.text
        kind = DIALOGUE
        italic = False
        if not is_ass:
            raw = without_signs(spoken_rows(raw))
            rows = italic_rows(raw)
            italic = bool(rows) and all(i for _, i in rows)
        if is_ass:
            if SONG_STYLES.search(ev.style or "") or KARAOKE.search(raw):
                kind = SONG
            elif SIGN_STYLES.search(ev.style or "") or (POSITIONED.search(raw) and not (ev.name or "").strip()):
                kind = SIGN
        start, end = ev.start / 1000.0, ev.end / 1000.0
        shown = INVISIBLE.sub("", ASS_TAG.sub("", raw)).replace("\\N", "\n").replace("\\n", "\n")
        parts = speaker_turns(shown) if kind == DIALOGUE else []
        if len(parts) >= 2:
            # "- Line one / - Line two": two speakers in one subtitle. Split it, sharing
            # the time by text length; alignment later snaps each half to the speech.
            total = sum(len(p) for p in parts)
            t = start
            for p in parts:
                d = (end - start) * len(p) / total
                text, name, k2 = clean_text(p, habits)
                out.append(Cue(start=round(t, 3), end=round(t + d, 3), text=text if k2 == DIALOGUE else "",
                               raw=p, name=name, style=ev.style or "", kind=k2))
                turns.add(id(out[-1]))
                t += d
            continue
        text, name, k2 = clean_text(raw, habits)
        if k2 != DIALOGUE and kind == DIALOGUE:
            kind = k2
        out.append(Cue(start=start, end=end, text=text if kind == DIALOGUE else "",
                       raw=shown, name=(ev.name or name or "").strip(), style="italic" if italic else ev.style or "",
                       kind=kind))
    out.sort(key=lambda c: (c.start, c.end))
    # A flash between two subtitles that only repeats their words (an authoring slip: 0.35 s
    # showing "But I love salty foods... / they really don't need that much salt.") would be
    # dubbed twice.
    rows = lambda c: {re.sub(r"\W+", " ", r).strip().lower() for r in re.sub(r"<[^>]+>", "", c.raw).split("\n")} - {""}
    out = [c for i, c in enumerate(out)
           if not (c.end - c.start <= FLASH_S and 0 < i < len(out) - 1 and rows(c)
                   and rows(c) <= rows(out[i - 1]) | rows(out[i + 1]))]
    # A subtitle all in capitals, in a file written in ordinary case, is an on-screen sign
    # ("WARNING: WILD ANIMALS / MINES IN AREA / REPORT SPIES"), not dialogue.
    said = [c for c in out if c.kind == DIALOGUE and len(LETTERS.findall(c.raw)) >= 4]
    if said and sum(1 for c in said if not is_caps(c.raw)) / len(said) >= MIXED_CASE_SHARE:
        for c in said:
            if is_caps(c.raw) and id(c) not in turns:
                c.kind, c.text, c.name = SIGN, "", ""
    # A bare name shown among credits or over a song (opening titles) is a credit too.
    last = None
    for c in out:
        if c.kind in (SONG, SIGN):
            last = c.end
        elif (c.kind == DIALOGUE and last is not None and c.start - last <= CREDIT_REACH_S
              and NAME_ONLY.fullmatch(re.sub(r"<[^>]+>", "", c.raw).strip())):
            c.kind, c.text, last = SIGN, "", c.end
    return out


def italic_rows(raw: str) -> list[tuple[str, bool]]:
    """The visible rows of a subtitle and whether each is in italics."""
    out, state = [], False
    for row in raw.split("\\N"):
        seen = []
        for part in re.split(r"(\{[^}]*\})", row):
            if part.startswith("{"):
                flags = re.findall(r"\\i([01])", part)
                state = flags[-1] == "1" if flags else state
            elif part.strip():
                seen.append(state)
        if seen:
            out.append((row, all(seen)))
    return out


def spoken_rows(raw: str) -> str:
    """A plain-text subtitle mixing upright and italic rows shows two voices at once:
    someone on screen and an off-screen one (a song playing, a TV). The italic rows are
    left out so the on-screen speaker isn't given the other voice's words."""
    rows = italic_rows(raw)
    if any(i for _, i in rows) and not all(i for _, i in rows):
        return "\\N".join(r for r, i in rows if not i)
    return raw


LETTERS = re.compile(r"[^\W\d_]")
MIXED_CASE_SHARE = 0.8


def is_caps(text: str) -> bool:
    """Written all in capitals, two words of three letters or more ("REPORT SPIES: CALL 113";
    not "OK, OK." or "NO WAY!", which are said)."""
    t = re.sub(r"<[^>]+>", "", ASS_TAG.sub("", text))
    letters = LETTERS.findall(t)
    return (len(letters) >= 4 and len(re.findall(r"[^\W\d_]{3,}", t)) >= 2
            and all(ch.isupper() for ch in letters if ch.isupper() or ch.islower())
            and any(ch.isupper() for ch in letters))


def without_signs(raw: str) -> str:
    """A plain-text subtitle showing a sign above the line said under it ("REPORT SPIES: CALL 113\\N
    Well, shit."): the sign's row, all in capitals beside a row in ordinary case, is left out, so
    its words aren't dubbed and "REPORT SPIES:" isn't taken for the speaker's name. (Hope.)"""
    rows = re.split(r"\\N|\n", raw)
    plain = [r for r in rows if LETTERS.search(r) and not is_caps(r)]
    if not plain or len(plain) == len([r for r in rows if r.strip()]):
        return raw
    keep = [r for r in rows if not (is_caps(r) and not DASH_TURN.match(re.sub(r"<[^>]+>", "", ASS_TAG.sub("", r))))]
    return "\\N".join(keep) if any(r.strip() for r in keep) else raw


DASH_TURN = re.compile(r"^\s*[-–—‐]\s*")
REPLY_DASH = re.compile(r"(?<=[.!?…\"”])\s+[-–—‐]\s*(?=[A-Z\"“'])")


def speaker_turns(shown: str) -> list[str]:
    """The parts of a two-speaker subtitle ("- Hi.\\n- Hello."), or [] for one speaker."""
    rows = [r for r in re.sub(r"<[^>]+>", "", shown).split("\n") if r.strip()]
    if len(rows) >= 2 and sum(1 for r in rows if DASH_TURN.match(r)) >= 2:
        parts, cur = [], ""
        for r in rows:
            if DASH_TURN.match(r):
                if cur:
                    parts.append(cur)
                cur = DASH_TURN.sub("", r)
            else:
                cur = f"{cur} {r.strip()}".strip()
        if cur:
            parts.append(cur)
        return parts
    one = re.split(r"\s+[-–—]\s+(?=\S)", " ".join(rows))  # "- A. - B." on a single row
    if len(rows) == 1 and DASH_TURN.match(rows[0]) and len(one) >= 2:
        return [DASH_TURN.sub("", x) for x in one]
    # Only the reply marked: "Who are you?\n-I'm Mio." or "Who? -Dad. Repeat." ("Special -
    # like hell." is one speaker: the dash doesn't follow a finished sentence.)
    if len(rows) >= 2 and sum(1 for r in rows[1:] if DASH_TURN.match(r)) == 1 and DASH_TURN.match(rows[-1]):
        return [" ".join(r.strip() for r in rows[:-1]), DASH_TURN.sub("", rows[-1])]
    parts = REPLY_DASH.split(" ".join(rows))
    return [DASH_TURN.sub("", p) for p in parts] if len(parts) >= 2 else []


INVISIBLE = re.compile("[\u200b-\u200f\u202a-\u202e\u2060-\u2064\ufeff]")


def is_romaji(row: str) -> bool:
    """A row of romanized Japanese ("kimi ga haita shiroi iki ga"), as karaoke-style
    subtitles write song lyrics: three or more words, every one made of Japanese
    syllables, most of them not English words."""
    words = re.findall(r"[^\W\d_]+", row.lower())
    if len(words) < 3 or not all(ROMAJI_WORD.fullmatch(w) for w in words):
        return False
    return sum(w not in ENGLISH_COMMON for w in words) / len(words) >= 0.6


def text_kind(raw: str, habits: dict | None = None) -> str:
    """SONG or SIGN when a plain-text subtitle's words say so, else DIALOGUE."""
    habits = habits or {}
    rows = [r for r in re.split(r"\\[Nn]|\n", re.sub(r"<[^>]+>", "", ASS_TAG.sub("", INVISIBLE.sub("", raw))))
            if r.strip()]
    if (habits.get("romaji_lyrics", True) and any(is_romaji(r) for r in rows)) or (rows and SONG_TITLE.match(rows[0])):
        return SONG
    tilde = habits.get("tilde_signs", True) and bool(rows) and TILDE_SIGN.match(rows[0])
    if rows and (CREDIT.match(rows[0]) or tilde or TITLE_CARD.match(rows[0])):
        return SIGN
    return DIALOGUE


OCR_I = re.compile(r"(?<![\w'’])l(?=(?:[ntsf]|['’](?:m|ll|ve|d))?(?![\w'’]))")  # "ln the end", "l'm": OCR's I


def clean_text(raw: str, habits: dict | None = None) -> tuple[str, str, str]:
    """Return (spoken text, speaker name if labelled, kind)."""
    kind = text_kind(raw, habits)
    if kind != DIALOGUE:
        return "", "", kind
    t = ASS_TAG.sub("", INVISIBLE.sub("", raw)).replace("\\N", " ").replace("\\n", " ").replace("\\h", " ")
    t = re.sub(r"<[^>]+>", "", t)  # srt/vtt markup
    if MUSIC.search(t):
        return "", "", SONG
    name = ""
    m = JP_SPEAKER.match(t)
    if m and re.search(r"[^\x00-\x7f]", m.group(1)):  # "（健太）"; "(SIGHS)" is a hearing-impaired tag
        name, t = m.group(1), t[m.end():]
    t = HI_BRACKETS.sub(" ", t)
    t = re.sub(r"(?<=\w)\*+|\*+(?=\w)", "", t)  # footnote marks ("Tonjiru*"); the note itself is in brackets
    m = SPEAKER_LABEL.match(t)
    if m and m.group(1) and is_caps(t[m.end():]):
        m = None  # "WARNING: WILD ANIMALS": a sign in capitals, not a speaker's name
    if m:
        label = m.group(1) or m.group(2)
        name = name or (label.title() if m.group(1) else label)
        t = t[m.end():]
    t = OCR_I.sub("I", re.sub(r"\s+", " ", t).strip(" -–—"))
    if not t:
        return "", name, HI
    return t, name, DIALOGUE


def script_language(texts: list[str]) -> str:
    """Guess the language of subtitle text from its writing system."""
    counts = {"kana": 0, "hangul": 0, "han": 0, "latin": 0, "other": 0}
    for ch in "".join(texts)[:20000]:
        if not ch.strip() or not ch.isalpha():
            continue
        name = unicodedata.name(ch, "")
        if "HIRAGANA" in name or "KATAKANA" in name:
            counts["kana"] += 1
        elif "HANGUL" in name:
            counts["hangul"] += 1
        elif "CJK UNIFIED" in name:
            counts["han"] += 1
        elif "LATIN" in name:
            counts["latin"] += 1
        else:
            counts["other"] += 1
    total = sum(counts.values()) or 1
    if counts["kana"] / total > 0.05:
        return "ja"
    if counts["hangul"] / total > 0.2:
        return "ko"
    if counts["han"] / total > 0.3:
        return "zh"
    if counts["latin"] / total > 0.6 and looks_english(texts):
        return "en"  # (Italian or Indonesian is Latin script too: only English words make it English)
    return ""


ENGLISH_WORDS = set("the you and is it that what this we my your are was have do i i'm it's don't not with "
                    "for of to be he she they me him her".split())
ENGLISH_COMMON = ENGLISH_WORDS | set("a an no so go do to on in at oh hey yes yeah okay ok mom dad".split())


def looks_english(texts: list[str]) -> bool:
    words = re.findall(r"[a-z']+", " ".join(texts)[:20000].lower().replace("’", "'"))
    return bool(words) and sum(w in ENGLISH_WORDS for w in words) / len(words) >= 0.15


def norm_chars(text: str) -> str:
    """Characters used for comparing texts: no spaces or punctuation, folded width/case."""
    t = unicodedata.normalize("NFKC", text).lower()
    return "".join(ch for ch in t if ch.isalnum())
