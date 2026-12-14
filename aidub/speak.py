"""Steps 7-8: voice-cloned takes, back-check scoring and timing fit.

Each step loads its models once and does all of their work (no switching back
and forth): the voice model voices everything, then the checking models score
everything, then the choice needs no model.

  speak    - one take per line (speak.takes) at natural speed: character's voice reference,
             the original line as emotion reference (or a detected-emotion vector);
             for lines that miss their window, a speed factor (models that have
             one) and the shorter wording, in the same session
  check    - score takes and refits: recognition back-check (did it say the
             words?) and speaker similarity; keep the best take. Lines with no
             take that passes get new takes (speak.retakes, new seeds), checked
             again, up to speak.retake_rounds times
  finalize - choose per line in order of quality cost: fitted take, shorter
             wording, time-stretch up to the limit, or the original audio
             (listed in the QC summary)
  condense - lines still in the original language: shorter English, voiced and
             checked again
"""

from __future__ import annotations

import difflib
import queue
import re
import threading
import unicodedata
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from pathlib import Path

import numpy as np

from . import fit as F
from . import gpu, house, voiced
from . import lines as L
from . import media
from . import pronounce
from .job import Job
from .workers import Worker

EMOTIONS = ["happy", "angry", "sad", "afraid", "disgusted", "melancholic", "surprised", "calm"]
SENSEVOICE_TO_VECTOR = {"HAPPY": "happy", "ANGRY": "angry", "SAD": "sad", "FEARFUL": "afraid",
                        "DISGUSTED": "disgusted", "SURPRISED": "surprised", "NEUTRAL": "calm"}


RAISED = {"ANGRY", "SURPRISED", "FEARFUL", "DISGUSTED", "HAPPY"}  # said louder than a speaker's usual


def usual_db(lines: list[L.Line]) -> dict[str, float]:
    """Each speaker's usual level (median over their speech lines); "" is the film's."""
    by: dict[str, list[float]] = {}
    for l in lines:
        if l.kind == L.SPEECH and l.loudness_db is not None:
            by.setdefault(l.character or l.speaker or "", []).append(l.loudness_db)
            by.setdefault("", []).append(l.loudness_db)
    film = by.get("", [])
    return {k: float(np.median(v if len(v) >= 3 else film)) for k, v in by.items() if film}


def direction(ln: L.Line, usual: dict[str, float], lift_db: float = 3.0) -> str:
    """The emotion a line is said with, only where its sound bears it out. The tagger's word
    alone is often wrong: 辺鄙な田舎で珍しいでしょ ("That's what we use out here in the
    boonies", Woman in the Dunes 11:58), said quietly and calmly, was tagged ANGRY, and the
    dub shouted it. An angry, surprised, afraid, disgusted or excited line is said at least
    lift_db louder than the speaker's usual; a sad one no louder."""
    e = (ln.emotion or "").upper().strip("<|>")
    if e in ("", "NEUTRAL", "EMO_UNKNOWN"):
        return "NEUTRAL" if e == "NEUTRAL" else ""
    u = usual.get(ln.character or ln.speaker or "", usual.get(""))
    if u is None or ln.loudness_db is None:
        return "" if e in RAISED else e
    lift = ln.loudness_db - u
    if e in RAISED:
        return e if lift >= lift_db else ""
    return e if lift <= 0 else ""


def _direction(job: Job, ln: L.Line) -> str:
    usual = getattr(job, "_usual_db", None)
    if usual is None:
        path = job.path("lines.json")
        usual = usual_db(L.load(path)) if path.exists() else {}
        try:
            job._usual_db = usual
        except AttributeError:
            pass
    lift = job.cfg.get("speak.emotion_lift_db")
    return direction(ln, usual, float(3.0 if lift in (None, "") else lift))


def tone_vector(tone: str, strength: float = 0.75) -> list[float] | None:
    """The emotion chosen on the review page ("angry"), as the voice model's vector."""
    if (tone or "").lower() not in EMOTIONS:
        return None
    v = [0.0] * len(EMOTIONS)
    v[EMOTIONS.index(tone.lower())] = strength
    return v


def emo_vector(tag: str, strength: float = 0.7) -> list[float] | None:
    name = SENSEVOICE_TO_VECTOR.get((tag or "").upper().strip("<|>"))
    if not name:
        return None
    v = [0.0] * len(EMOTIONS)
    v[EMOTIONS.index(name)] = strength
    return v


CONTRACTIONS = {"it's": "it is", "i'm": "i am", "you're": "you are", "we're": "we are", "they're": "they are",
                "that's": "that is", "what's": "what is", "there's": "there is", "he's": "he is", "she's": "she is",
                "don't": "do not", "doesn't": "does not", "didn't": "did not", "can't": "cannot", "won't": "will not",
                "isn't": "is not", "aren't": "are not", "wasn't": "was not", "i'll": "i will", "you'll": "you will",
                "we'll": "we will", "i've": "i have", "you've": "you have", "i'd": "i would", "let's": "let us",
                "o'clock": "oclock", "gonna": "going to", "wanna": "want to", "gotta": "got to", "outta": "out of", "kinda": "kind of",
                "sorta": "sort of", "lemme": "let me", "gimme": "give me", "dunno": "do not know",
                "alright": "all right", "ok": "okay", "dammit": "damn it", "goddammit": "god damn it", "c'mon": "come on"}


IS_CONTRACTED = {"who", "what", "where", "when", "why", "how", "that", "there", "here", "it", "he", "she", "this"}
SUFFIXES = (("n't", " not"), ("'re", " are"), ("'ll", " will"), ("'ve", " have"), ("'m", " am"))


CLIPPED_FULL = {"bout": "about", "em": "them", "cause": "because", "cos": "because", "til": "until",
                "round": "around", "fraid": "afraid", "nother": "another"}
CLIPPED = re.compile(r"(?<![A-Za-z])['’](" + "|".join(CLIPPED_FULL) + r")\b", re.I)
INTERJECTIONS = set("ah ahh ahhh aah oh ohh ooh uh uhh um umm hm hmm huh eh mm mmm ugh whoa wow ha haha heh hey oops "
                    "phew tsk nah yeah yep nope yo ho ow ouch oi yay aw yoohoo".split())
REDUCED = re.compile(r"^([a-z]+)'(d|ll|ve)$")  # "you'd let" said quickly is heard "you let"


SOUND_ALIKE = {"we're": ("were",), "you're": ("your", "yore"), "they're": ("their", "there"), "it's": ("its",),
               "who's": ("whose",), "there's": ("theirs",), "he'll": ("heel",), "we'll": ("wheel",)}


def _full(word: str) -> str:
    full = CLIPPED_FULL[word.lower()]
    return full.capitalize() if word[0].isupper() else full


UNITS = {"cm": "centimeter", "mm": "millimeter", "km": "kilometer", "m": "meter", "kg": "kilogram", "g": "gram",
         "mg": "milligram", "ml": "milliliter"}
UNIT_RE = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)\s*(cm|mm|km|kg|mg|ml|mph|kph)\b|(?<![\w.])(\d+(?:\.\d+)?)(m|g)\b")


def _unit(m: re.Match) -> str:
    n, u = (m.group(1), m.group(2)) if m.group(1) else (m.group(3), m.group(4))
    if u in ("mph", "kph"):
        return f"{n} {'miles' if u == 'mph' else 'kilometers'} per hour"
    return f"{n} {UNITS[u]}{'' if n == '1' else 's'}"


def said_as(text: str) -> str:
    """Symbols and numbers as words, the way the voice should read them and the
    back-check should compare them: "84%" is "84 percent" (the voice read a bare "84%"
    in Chinese), "9.0" is "9 point 0" (it said "nine point"), "12.75" is "12 point 7 5"
    (not "twelve point seventy-five"), "$4.99" is "4 dollars 99", "1,000" is "1000",
    "No. 12" is "Number 12", "25cm" is "25 centimeters", "¥1,000 Yen" is "1000 yen".
    Clipped words are said in full ("How 'bout it?" is read "How about it?", and
    recognition hears "about")."""
    text = CLIPPED.sub(lambda m: _full(m.group(1)), text)
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)
    text = re.sub(r"¥\s*(\d+)(?:\s+yen\b)?", r"\1 yen", text, flags=re.I)
    text = UNIT_RE.sub(_unit, text)
    text = re.sub(r"(?<![\d:])(\d{1,2}):00\b(?!:)", r"\1 o'clock", text)
    text = re.sub(r"\$(\d+)\.(\d\d)\b", r"\1 dollars \2", text)
    text = re.sub(r"\$(\d+)\b", lambda m: m.group(1) + (" dollar" if m.group(1) == "1" else " dollars"), text)
    text = re.sub(r"(?<=\d)\.(\d+)", lambda m: " point " + " ".join(m.group(1)), text)
    text = re.sub(r"\s*%", " percent", text)
    return re.sub(r"\bNo\.\s*(?=\d)", "Number ", text)


def _plain(text: str) -> str:
    """Without accents: "Consommé" is one word to compare, not "consomm"."""
    return "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))


def _words(text: str) -> list[str]:
    out = []
    for w in re.findall(r"[a-z0-9']+", _plain(said_as(text)).lower().replace("’", "'")):
        if w not in CONTRACTIONS:
            if w.endswith("'s") and w[:-2] in IS_CONTRACTED:  # "who's" = "who is" (not a possessive)
                w = w[:-2] + " is"
            for suf, full in SUFFIXES:
                if w.endswith(suf) and len(w) > len(suf):
                    w = w[: -len(suf)] + full
                    break
        out.extend(CONTRACTIONS.get(w, w).split())
    return out


ONES = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
        "sixteen seventeen eighteen nineteen").split()
TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()


def number_words(n: int) -> list[str]:
    """212 as said: "two hundred twelve" (an "and" heard after "hundred" is dropped)."""
    if n >= 1000000:
        return number_words(n // 1000000) + ["million"] + (number_words(n % 1000000) if n % 1000000 else [])
    if n >= 1000:
        return number_words(n // 1000) + ["thousand"] + (number_words(n % 1000) if n % 1000 else [])
    if n >= 100:
        return [ONES[n // 100], "hundred"] + (number_words(n % 100) if n % 100 else [])
    if n >= 20:
        return [TENS[n // 10]] + ([ONES[n % 10]] if n % 10 else [])
    return [ONES[n]]


ORDINAL = {"one": "first", "two": "second", "three": "third", "five": "fifth", "eight": "eighth",
           "nine": "ninth", "twelve": "twelfth"}
ORDINAL_RE = re.compile(r"(\d{1,6})(?:st|nd|rd|th)")


def ordinal_words(n: int) -> list[str]:
    """21 as "twenty first", 30 as "thirtieth"."""
    ws = number_words(n)
    last = ws[-1]
    ws[-1] = ORDINAL.get(last) or (last[:-1] + "ieth" if last.endswith("y") else last + "th")
    return ws


def _numbers(words: list[str], digitwise: bool) -> list[str]:
    """Numbers in the script as the voice may read them: as a number or digit by digit."""
    out = []
    for w in words:
        if ORDINAL_RE.fullmatch(w):
            out.extend(ordinal_words(int(ORDINAL_RE.fullmatch(w).group(1))))
        elif w.isdigit() and len(w) <= 9:
            out.extend([ONES[int(d)] for d in w] if digitwise else number_words(int(w)))
        else:
            out.append(w)
    return out


NAME_LIKE = 0.4  # letters a name heard on its own must share with it ("Alua" for "Alois", "Hello" for "Nello")


def show_names(prof) -> frozenset[str]:
    """The show's names and places as words ("Nello", "Alois", "Antwerp"): from its
    glossary (taken from the subtitles) and the characters the user named.
    Recognition spells a made-up name its own way, wherever it stands in a line."""
    if not prof:
        return frozenset()
    out = set()
    for k, v in (prof.glossary or {}).items():
        if (v or {}).get("type") in ("name", "place"):
            out.update(re.findall(r"[a-z']+", str(v.get("en") or k).lower()))
    for ch in (prof.characters or {}).values():
        name = str(ch.get("name") or "")
        if name and not re.fullmatch(r"Character \d+", name):
            out.update(re.findall(r"[a-z']+", name.lower()))
    return frozenset(w.removesuffix("'s") for w in out if len(w) >= 3)


def _name_heard(name: str, heard: str) -> bool:
    return difflib.SequenceMatcher(None, name, heard).ratio() >= NAME_LIKE


def wer(ref: str, hyp: str, names: frozenset = frozenset()) -> float:
    """Back-check error rate. Short lines (names, one or two words) are compared
    letter by letter, so "Kikoru" heard as "Kikaru" is a small error, not 100%.
    A number counts read either way ("212": "two hundred and twelve", "two one two").
    A contraction heard for the word it sounds like counts as that word ("were all
    teachers" heard as "We're all teachers")."""
    said = set(re.findall(r"[a-z']+", said_as(ref).lower().replace("’", "'")))
    hyp = re.sub(r"[A-Za-z]+['’][a-z]+", lambda m: next(
        (w for w in SOUND_ALIKE.get(m.group(0).lower().replace("’", "'"), ()) if w in said), m.group(0)), hyp)
    # ... and the other way round ("You're centurions" heard as "Your centurions").
    for contraction, alike in SOUND_ALIKE.items():
        if contraction in said:
            hyp = re.sub(r"\b(?:" + "|".join(alike) + r")\b", contraction, hyp, flags=re.I)
    a, b = _words(ref), _words(hyp)
    if names and a and all(w.removesuffix("'s") in names for w in a):
        # Only names ("Nello!", "Alois?"): heard as about as many words, roughly alike.
        return 0.0 if 1 <= len(b) <= len(a) + 1 and _name_heard("".join(a), "".join(b)) else 1.0
    # Two script words heard as one ("some time" as "sometime[s]") are those words.
    joined = {a[i] + a[i + 1]: [a[i], a[i + 1]] for i in range(len(a) - 1)}
    b = [x for h in b for x in (joined.get(h) or joined.get(h.removesuffix("s")) or [h])] if joined else b
    # A show's name heard with another spelling ("Alwa, are you all right?") is that name.
    b = [next((n for n in a if n in names and n not in b and _name_heard(n, h)), h) if h not in a else h for h in b]
    b = [w for i, w in enumerate(b) if not (w == "and" and i and b[i - 1] in ("hundred", "thousand"))]
    b = ["zero" if w == "oh" and i and b[i - 1] == "point" else w for i, w in enumerate(b)]  # "nine point oh"
    # A hyphenated name heard as one word ("Kikoru-chan" as "Kikorichan") is that name.
    for name in re.findall(r"[A-Za-z']+(?:-[A-Za-z']+)+", ref):
        parts = name.lower().split("-")
        joined = "".join(parts)
        if joined in pronounce.LEXICON:
            continue
        k = next((i for i, h in enumerate(b) if pronounce.same_sound(joined, h) or pronounce.near(joined, h)
                  or pronounce.near_name(joined, h)), None)
        if k is not None:
            b[k:k + 1] = parts
    # A name and the word next to it heard as one word ("Erect Ohki's" as "Erectokey's").
    if pronounce.LEXICON:
        for i in range(len(a) - 1):
            x, y = a[i], a[i + 1]
            if x in pronounce.LEXICON and y.removesuffix("'s") in pronounce.LEXICON:
                continue
            joined = (x + y).removesuffix("'s")
            k = next((j for j, h in enumerate(b) if h not in a and pronounce.near(joined, h.removesuffix("'s"))), None)
            if k is not None:
                b[k:k + 1] = [x, y]
    if any(w[0].isdigit() for w in a):
        return min(_wer(_numbers(a, d), _numbers(b, d)) for d in (False, True))
    return _wer(a, b)


def _wer(a: list[str], b: list[str]) -> float:
    if not a:
        return 0.0 if not b else 1.0
    # A heard word that sounds like the script's word is that word ("breaks" for "brakes").
    b = [h if h in a else next((w for w in a if pronounce.same_sound(w, h)), h) for h in b]
    # Two short heard words that are pieces of one ("No yen" for "Nguyen") are that word.
    i = 0
    while i + 1 < len(b):
        w = next((w for w in a if w not in b and pronounce.heard_split(w, b[i], b[i + 1])), None)
        if w:
            b[i:i + 2] = [w]
        i += 1
    if len(a) <= 2:
        ca, cb = "".join(a), "".join(b)
        sm = difflib.SequenceMatcher(None, ca, cb, autojunk=False)
        return 1.0 - sum(bl.size for bl in sm.get_matching_blocks()) / max(len(ca), len(cb), 1)
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    matched = sum(bl.size for bl in sm.get_matching_blocks())
    return 1.0 - matched / max(len(a), len(b))


STOPWORDS = set("""a an the and or but so if then of to in on at by for with from up out off over into onto as is am
are was were be been being do does did have has had will would shall should can could may might must yes
i you he she it we they me him her us them my your his its our their this that these those there here what who whom
which when where why how all any some just very too also only own same such than now oh ah uh um huh hey okay ok
well right yeah let go get got come came say said""".split())


# Said or not, these turn a line around ("Men aren't dogs" heard "Men are dogs"; "You can go"
# heard "You can't go"). "know" sounds like "no", and "nah" is said for it.
NEGATIONS = {"no", "not", "never", "cannot", "none", "nobody", "nothing", "nope", "nah", "know", "knot"}


def _negations(words: list[str]) -> int:
    return sum(w in NEGATIONS for w in words)


def missed_words(text: str, heard: str, names: frozenset = frozenset()) -> list[str]:
    """Key words of the line the back-check didn't hear ("shady" heard as "shoddy").
    Names (capitalised mid-sentence) are left out: recognition spells them its own
    way. A word heard with another spelling that sounds the same counts as heard
    (see pronounce). A negation lost or added counts as missed."""
    found = list(re.finditer(r"[A-Za-z0-9'’]+(?:-[A-Za-z0-9'’]+)*", _plain(text)))
    raw = [m.group(0) for m in found]

    def opens_sentence(pos: int) -> bool:
        before = text[:pos].rstrip(" \"'“‘(—–-")
        return not before or before[-1] in ".!?…"

    # Every part of a hyphenated name ("Ga-yeong", "Ok-hui") is the name. A capitalised
    # word opening any sentence is checked like the line's first word ("Wait. Brakes
    # failed": "Brakes" must be heard).
    show = names
    names = {p.lower() for m, w in zip(found, raw) if w[0].isupper()
             and (not opens_sentence(m.start()) or "-" in w) for p in w.split("-")}
    heard_words = _words(heard)
    heard_set = set(heard_words)
    # Made-up words heard as one word: a hyphenated one ("ten-pent" as "tenpence"), or a
    # name and surname run together ("Anya Levski" as "Anielewski").
    lower = [w.lower().replace("’", "'") for w in raw]
    groups = [w.split("-") for w in lower if "-" in w and w.replace("-", "") not in pronounce.LEXICON]
    groups += [[a, b] for a, b in zip(lower, lower[1:]) if not (a in pronounce.LEXICON and b in pronounce.LEXICON)]
    # ... or heard as two words ("ten pents" as "ten pence"), which excuses only the made-up part.
    heard_pairs = [x + y for x, y in zip(heard_words, heard_words[1:])]
    for parts in groups:
        joined = "".join(parts)
        if not pronounce.LEXICON:
            continue
        if any(pronounce.near(joined, h) or pronounce.same_sound(joined, h) for h in heard_words):
            heard_set.update(parts)
        elif any(pronounce.near(joined, h) or pronounce.same_sound(joined, h) for h in heard_pairs):
            heard_set.update(p for p in parts if p not in pronounce.LEXICON)
    said = _words(text)
    lost, added = _negations(heard_words) < _negations(said), not _negations(said) and _negations(heard_words)
    # (A made-up word can be heard as one: "Nguyen" as "No yen".)
    negations = lost or (added and not any(w not in heard_set and pronounce.heard_as(w, heard_words) for w in said))
    pairs = {x for a, b in zip(said, said[1:]) if (a + b) in heard_set or (a + b) + "s" in heard_set for x in (a, b)}
    out = []
    for w in said:
        base = re.sub(r"'s$", "", w)  # "West's" heard as "West", "how's" as "how is"
        if REDUCED.match(w) and REDUCED.match(w).group(1) in heard_set:
            continue  # the 'd, 'll or 've of a quick contraction is barely voiced
        if w.isdigit() or ORDINAL_RE.fullmatch(w):  # a number must be heard whole, as a number or digit by digit
            said = [x for i, x in enumerate(heard_words) if not (x == "and" and i and heard_words[i - 1] in ("hundred", "thousand"))]
            said = ["zero" if x == "oh" and i and said[i - 1] == "point" else x for i, x in enumerate(said)]
            joined = f" {' '.join(said)} "
            if not any(f" {' '.join(_numbers([w], d))} " in joined for d in (False, True)) and w not in heard_set:
                out.append(w)
            continue
        if w in INTERJECTIONS or w in NEGATIONS:  # "Ahh... Well, I let the ecstasy...": a sigh isn't a word to hear back
            continue
        if len(w) < 3 or base in STOPWORDS or w in names or base in names or w in heard_set or base in heard_set \
                or w in show or base in show \
                or pronounce.heard_as(w, heard_words) or pronounce.heard_as(base, heard_words):
            continue
        # Two words heard as one ("some time" as "sometime", "any way" as "anyway").
        if w in pairs:
            continue
        # Plural, possessive and simple tense endings still count as heard.
        if any(h.rstrip("s") == w.rstrip("s") or h.rstrip("ed") == w.rstrip("ed") for h in heard_set):
            continue
        out.append(w)
    return out + ["not"] * negations


def missed_by_voice(ln: L.Line) -> list[str]:
    """Words of the line the back-check didn't hear in some take."""
    scores = list(ln.take_scores.values()) + list((ln.fit or {}).get("scores", {}).values())
    return sorted({w for s in scores for w in s.get("missed", [])})


def respelled(ln: L.Line) -> str:
    """The line with the words its takes missed spelled as they sound, where their
    spelling doesn't show it ("Nguyen!" as "noo yen!"), and its romanised Japanese
    names ("Kikoru-chan" as "kee koh roo chahn"; the back-check doesn't list names
    as missed, as recognition spells them its own way)."""
    text = ln.en
    names = [w for w in re.findall(r"[A-Za-z]+", text) if pronounce.romaji_respell(w)
             and (w[0].isupper() or w.lower() in ("chan", "kun", "san", "sama", "senpai"))]
    for w in list(dict.fromkeys(missed_by_voice(ln) + names)):
        sound = pronounce.respell(w)
        if sound:
            text = re.sub(rf"(?<![\w']){re.escape(w)}(?![\w'])", sound, text, flags=re.I)
    return text


def _line_dir(job: Job, ln: L.Line) -> Path:
    return job.dir("lines", f"{ln.id:05d}")


def _orig_clip(job: Job, ln: L.Line, dlg: np.ndarray, sr: int) -> Path:
    p = _line_dir(job, ln) / "orig.wav"
    if not p.exists():
        a, b = int(max(0, ln.start - 0.05) * sr), int((ln.end + 0.05) * sr)
        media.write_wav(p, dlg[a:b], sr)
    return p


def _clip_at(job: Job, ln: L.Line, dlg: np.ndarray, sr: int) -> Path:
    """The stretch of the original this line is cloned from, when that is another line's."""
    a, b = float(ln.voice_at[0]), float(ln.voice_at[1])
    p = _line_dir(job, ln) / f"ref-{a:.2f}.wav"
    if not p.exists():
        media.write_wav(p, dlg[int(max(0, a - 0.05) * sr): int((b + 0.05) * sr)], sr)
    return p


COUNT = re.compile(r"[\d\s.,:!?…-]+")
DIGITS = re.compile(r"(?<!\d)(\d{1,2}):(\d{2})(?!\d)|(\d+)")


def spoken(text: str) -> str:
    """The line as the voice model should read it: it garbles hyphenated words
    ("self-esteem" came out as "self in Spain" in 4 of 4 takes, right in 4 of 4 as
    "self esteem"), so hyphens between letters become spaces. A long run of dots is
    one pause, and a count ("3..... 4....", a referee) is said in words."""
    text = re.sub(r"\.{4,}", "...", re.sub(r"(?<=[A-Za-z])-(?=[A-Za-z])", " ", text))
    return _past_cleanup(said_as(text))


def _own_sayings(job: Job) -> dict[str, str]:
    """The user's pronunciations (Settings), as saved now: no restart needed."""
    try:
        own = (job.cfg.user_overrides().get("speak") or {}).get("say_as")
    except Exception:  # (a settings file being written, or a job without one)
        own = None
    own = job.cfg.get("speak.say_as") if own is None else own
    return own if isinstance(own, dict) else {}


def _digits_said(m: re.Match) -> str:
    if m.group(1):  # 7:00, 7:30
        hour, minute = int(m.group(1)), int(m.group(2))
        said = " ".join(number_words(hour)) + (" o’clock" if not minute else " " + " ".join(
            (["oh"] if minute < 10 else []) + number_words(minute)))
    else:
        n = int(m.group(3))
        said = " ".join(number_words(n // 100) + (["hundred"] if not n % 100 else (["oh"] if n % 100 < 10 else [])
                                                  + number_words(n % 100))) if 1100 <= n < 2100 else " ".join(number_words(n))
    return said.capitalize()


def _past_cleanup(text: str) -> str:
    """The voice model rewrites text before reading it, in ways that change the line
    (tested against its normaliser): "No." is read "number" and "Gen." "general"; "Sat
    down" "Saturday down"; "TV" "television"; "it's", "what's", "that's" (and "she's
    gotten") "it is", "what is", "she is gotten" (stopped in the voice worker); a line of
    only digits is read in Chinese ("73000." came out "seventy-three zero"). These forms
    get past the rest."""
    text = re.sub(r"\b(No|NO)(\.+)", r"\1 \2", text)
    text = re.sub(r"\bGen\.(?=\s*$|\s+[a-z]|\s+(?:" + "|".join(sorted(w.capitalize() for w in STOPWORDS)) + r")\b)", "Gen .", text)
    text = re.sub(r"\b(Sat|Sun|Mon|Wed|Fri|Tu|Th|Thur|Thurs)\b", lambda m: m.group(1).lower(), text)
    text = re.sub(r"\bTV\b", "T V", text)
    text = re.sub(r"\b[A-Z](?:\.[A-Z])+\.?", lambda m: " ".join(m.group(0).replace(".", "")), text)  # "G.I." came out "gee"
    if re.search(r"\d", text) and COUNT.fullmatch(text):
        text = DIGITS.sub(_digits_said, text)
    return text


def _requests(job: Job, ln: L.Line, text: str, takes: int, tag: str, dlg, sr, factor: float | None = None,
              seed_offset: int = 0, voice: str = "", first: int = 0) -> list[dict]:
    caps = job.get("tts_caps", {})
    orig = _orig_clip(job, ln, dlg, sr)
    min_emo = float(job.cfg.get("speak.min_emotion_ref_s", 1.0))
    # A voice-bank clip can be dropped by another episode's run while this job waits.
    ref = next((v for v in (voice, ln.voice) if v and Path(v).exists()), "")
    if not ref:
        if ln.voice_note.startswith("house voice"):
            raise RuntimeError(f"line {ln.id}: its house voice {ln.voice} is gone (recast while this job ran?)")
        ref = str(_clip_at(job, ln, dlg, sr) if ln.voice_at else orig)
    req_base = {"text": spoken(pronounce.say_as(text, _own_sayings(job))), "speaker_ref": ref}
    if ln.voice_note.startswith("house voice") and ref == ln.voice:
        req_base["speaker_text"] = house.sample_text(job, ref)  # the words the voice file says
    tone = tone_vector(ln.tone, float(job.cfg.get("speak.tone_strength") or 0.75))
    if tone and caps.get("emotion_tags"):
        req_base["emotion"] = {**{v: k for k, v in SENSEVOICE_TO_VECTOR.items()}, "melancholic": "SAD"}.get(ln.tone.lower(), "")
    elif tone and caps.get("emotion_vector", True):
        # Your choice, in place of the original line's delivery (which was wrong for it).
        req_base["emo_vector"], req_base["emo_alpha"] = tone, 1.0
    elif caps.get("emotion_tags"):
        emo = _direction(job, ln)
        if emo:
            req_base["emotion"] = emo  # said as a direction ([angry])
    elif caps.get("emotion_ref", True) and ln.duration >= min_emo and not ln.overlap:
        req_base["emotion_ref"] = str(orig)
        alpha = job.cfg.get("voice.house.emo_alpha") if ln.voice_note.startswith("house voice") else None
        req_base["emo_alpha"] = float(alpha if alpha not in (None, "") else job.cfg.get("speak.emo_alpha", 0.6))
    else:
        vec = emo_vector(_direction(job, ln))
        if vec and caps.get("emotion_vector", True):
            req_base["emo_vector"] = vec
    if factor is not None:
        req_base["duration_factor"] = factor
    for key in ("num_beams", "diffusion_steps"):  # voice-model speed settings (unset: the model's own)
        if job.cfg.get(f"speak.{key}"):
            req_base[key] = int(job.cfg.get(f"speak.{key}"))
    out = []
    for t in range(first, first + takes):
        out.append({**req_base, "seed": 1000 + ln.id * 7 + t + seed_offset,
                    "out": str(_line_dir(job, ln) / f"{tag}_{t}.wav")})
    return out


def _synthesize(job: Job, w, reqs: list[dict], label: str) -> None:
    """Voice the requests in groups of 8, shared between the voice processes (`w`
    is one worker or a list). Each take has its own seed, so who voices it doesn't
    change it."""
    ws = w if isinstance(w, list) else [w]
    parts: queue.Queue = queue.Queue()
    for i in range(0, len(reqs), 8):
        parts.put(reqs[i:i + 8])
    done, errors, stop = [0], [], threading.Event()

    def run(worker) -> None:
        while not stop.is_set():
            try:
                part = parts.get_nowait()
            except queue.Empty:
                return
            try:
                worker.call("synthesize", {"items": part})
            except Exception as exc:
                errors.append(exc)
                stop.set()
                return
            done[0] += len(part)

    threads = [threading.Thread(target=run, args=(x,), daemon=True) for x in ws]
    for t in threads:
        t.start()
    while any(t.is_alive() for t in threads):
        for t in threads:
            t.join(timeout=0.5)
        if job.cancel_event.is_set():
            stop.set()
        job.status(f"{label}: {done[0]}/{len(reqs)}", progress=min(1.0, done[0] / max(1, len(reqs))))
    if errors:
        raise errors[0]
    job.check()


@contextmanager
def _voices(job: Job, most: int = 0):
    """The voice model, loaded in up to `speak.processes` processes sharing the GPU:
    one voice process leaves most of the card idle (it voices one line at a time).
    Extra processes start only while there is room for them; never waits for one.
    most: at most this many (a few retakes don't need a second process loaded)."""
    stage = tts_stage(job)
    want = max(1, int(job.cfg.get(f"stages.{stage}.processes") or job.cfg.get("speak.processes", 2)))
    if most:
        want = min(want, most)
    need = int((job.cfg.get("gpu.min_free_mb") or {}).get(stage, 4000))
    with ExitStack() as stack:
        ws = [stack.enter_context(job.worker(stage))]
        _load_tts(job, ws[0], stage)
        for _ in range(want - 1):
            st = gpu.query()
            if st.present and st.free_mb < need:
                break
            w = stack.enter_context(Worker(job.cfg, ws[0].name, log=job.log))
            w.call("load", _stage_args(job, stage))
            ws.append(w)
        if len(ws) > 1:
            job.log(f"voicing with {len(ws)} voice-model processes")
        yield ws


def tts_stage(job: Job) -> str:
    """Which voice model speaks this job: house voices are spoken by the model family that
    designed them (voice.house.speaker: qwen), unless set to be spoken by the cloning model."""
    from .workers import env_ready
    if house.mode(job) != "house":
        return "speak"
    want = str(job.cfg.get("voice.house.speaker") or "drama3")
    order = {"drama3": ["house_drama3", "house_speak"], "qwen": ["house_speak"]}.get(want, [])
    for stage in order:
        name = job.cfg.get(f"stages.{stage}.worker")
        if name and env_ready(job.cfg, name):
            if stage != order[0]:
                job.log(f"house voices: {want} isn't installed (Models page); spoken by {stage} instead")
            return stage
    return "speak"


def _stage_args(job: Job, stage: str) -> dict:
    cfg = dict(job.cfg.get(f"stages.{stage}") or {})
    return {k: v for k, v in cfg.items() if k not in ("worker", "processes")}


def _load_tts(job: Job, w, stage: str = "speak") -> dict:
    cfg = job.cfg.get(f"stages.{stage}")
    info = w.call("load", _stage_args(job, stage))
    job.models["voice"] = info.get("model", cfg.get("model", ""))
    caps = {"duration_control": bool(info.get("duration_control")), "emotion_ref": bool(info.get("emotion_ref", True)),
            "emotion_vector": bool(info.get("emotion_vector", True)), "emotion_tags": bool(info.get("emotion_tags")),
            "sample_rate": int(info.get("sample_rate", 24000))}
    job.set("tts_caps", caps)
    return caps


# speak --------------------------------------------------------------------------------------
def run_speak(job: Job) -> None:
    """All voicing in one load of the voice model: the takes, then for lines that
    run long or short, speed-factor versions and the shorter wording. The checks
    for all of them come next, in one load of the checking models."""
    lines = L.load(job.path("lines.json"))
    kept = _kept(job)  # a redub: lines nothing changed keep the dub before's takes
    todo = [ln for ln in lines if ln.dubbed and ln.en and ln.id not in kept]
    takes = max(1, int(job.cfg.get("speak.takes", 2)))
    # Lines you asked to voice again get more takes, with seeds of their own.
    rounds = job.get("redo_rounds", {}) or {}
    redo_takes = max(takes, int(job.cfg.get("speak.redo_takes", 4)))
    rules = F.FitRules.from_config(job.cfg)
    dlg, sr = media.read_wav(job.path("audio", "dialogue.wav"), mono=True)
    if voiced.retime(job, lines):  # times far too short for the words: the voice's own
        L.save(lines, job.path("lines.json"))
    if house.settle(job, lines) == "house":
        house.cast(job, lines)  # every line in its character's designed voice, never the actor's
        L.save(lines, job.path("lines.json"))
    with _voices(job) as w:
        caps = job.get("tts_caps", {})
        reqs = []
        for ln in todo:
            rnd = int(rounds.get(str(ln.id), 0))
            reqs += [r for r in _requests(job, ln, ln.en, redo_takes if rnd else takes, "take", dlg, sr,
                                          seed_offset=100003 * rnd) if not Path(r["out"]).exists()]
        # Same speaker reference back to back: the model reuses that voice's analysis.
        reqs.sort(key=lambda r: r["speaker_ref"])
        _synthesize(job, w, reqs, "takes")
        plan = _plan_fit(job, lines, rules)
        if F.free_timing(job):  # natural length: nothing to refit
            for ln in plan:
                ln.fit["state"] = "fits"
            plan = []
        if plan:
            _fit(job, w, caps, plan, dlg, sr, rules)
    L.save(lines, job.path("lines.json"))
    job.status(f"{len(todo) * takes} takes for {len(todo)} lines; {len(plan)} refitted")


# check ----------------------------------------------------------------------------------------
def _stamp(p) -> list[int]:
    """A take file as it is now (modified time, size): a score made for the same stamp still holds."""
    st = Path(p).stat()
    return [st.st_mtime_ns, st.st_size]


def kept_score(ln: L.Line, p: str) -> dict | None:
    """The score a take already has, if its file hasn't changed since. After "redo lines" on
    3 lines of a film the other 400 lines' takes are the same files: checking them again
    loaded both checking models over every take for nothing."""
    s = (ln.take_scores or {}).get(p) or ((ln.fit or {}).get("scores") or {}).get(p)
    if not s or not s.get("file"):
        return None
    try:
        return s if list(s["file"]) == _stamp(p) else None
    except OSError:
        return None


def character_gender(prof, ln: L.Line) -> str:
    """The gender the line's character is set to ("male", "female"), or "" if unknown."""
    if not prof or not ln.character:
        return ""
    g = str((prof.characters.get(ln.character) or {}).get("gender") or "").lower()
    return g if g in ("male", "female") else ""


def _gender_verdict(probs: dict, want: str, sure: float) -> dict:
    """{"gender", "gender_p", "wrong_gender"} from the gender model's probabilities. Only a
    confident answer counts: "Character 8 is a man", voiced as a woman (p 0.93), fails; a low
    voice the model calls a woman at 0.6 doesn't."""
    if not probs:
        return {}
    f, m = float(probs.get("female", 0)), float(probs.get("male", 0))
    heard = "female" if f >= m else "male"
    p = max(f, m)
    return {"gender": heard, "gender_p": round(p, 3), "wrong_gender": bool(want and heard != want and p >= sure)}


def _settle(items: list[tuple[L.Line, str, str]], out: dict[str, dict], by_char: dict[str, list[float]]) -> None:
    """Each take's character median likeness and its score (back-check and likeness together)."""
    for (ln, _, p) in items:
        if p not in out:
            continue
        sims = by_char.get(ln.character)
        out[p]["sim_median"] = round(float(np.median(sims)), 3) if sims else None
        sim = out[p]["sim"] if out[p].get("sim") is not None else (out[p]["sim_median"] or 0.0)
        out[p]["score"] = round(0.6 * (1 - out[p].get("wer", 1)) + 0.4 * sim, 4)


def score_files(job: Job, items: list[tuple[L.Line, str, str]],
                known: dict[str, list[float]] | None = None) -> dict[str, dict]:
    """items: (line, text it should say, wav path). Returns path -> {wer, sim, score}.
    known: each character's similarities from takes already scored, so a few retakes
    are held to the character's usual likeness, not only to each other's."""
    if not items:
        return {}
    prof = job.profile
    out: dict[str, dict] = {}
    pronounce.load(job.cfg.models / "lexicon" / "cmudict.dict")
    names = show_names(prof)
    asr_cfg = job.cfg.get("stages.recognize")
    batch = max(1, int(job.cfg.get("speak.check_batch") or 16))
    with job.worker("recognize") as w:
        # Without word timings: the forced aligner isn't needed (nor loaded).
        w.call("load", {"model": asr_cfg.get("model"), "timestamps": False, "batch": batch})
        for i in range(0, len(items), batch):
            job.check()
            part = items[i:i + batch]
            res = w.call("transcribe", {"items": [{"path": p} for _, _, p in part], "language": "en",
                                        "timestamps": False})
            for (ln, text, p), r in zip(part, res["results"]):
                ws = _words(text)
                sounds = pronounce.only_sounds(ws)  # "Shh.", "Mm-hmm.": nothing recognition can spell
                out[p] = {"wer": 0.0 if sounds else round(wer(text, r.get("text", ""), names), 3), "heard": r.get("text", ""),
                          "missed": [] if sounds else missed_words(text, r.get("text", ""), names), "words": len(ws),
                          "interjection": (len(ws) == 1 and len(ws[0]) <= 4) or bool(ws) and all(x in INTERJECTIONS for x in ws),
                          "seconds": round(media.duration(p), 2), "own_ref": not ln.voice,
                          "not_character": "didn't match" in ln.voice_note or bool(ln.voice_at)}
                out[p]["dragged"] = dragged(text, out[p]["seconds"], ln.duration)
                out[p]["name_alike"] = name_alike(text, r.get("text", ""), out[p]["missed"])
            job.status(f"back-check {min(i + batch, len(items))}/{len(items)}",
                       progress=0.5 * min(1.0, (i + batch) / len(items)))
    genders: dict[str, dict] = {}
    with job.worker("speaker") as w:
        w.call("load", {})
        paths = [p for _, _, p in items]
        embs = []
        for i in range(0, len(paths), 64):
            embs += w.call("embed_files", {"paths": paths[i:i + 64]})["embeddings"]
        if job.cfg.get("speak.check_gender", True):
            # Likeness to a designed house voice runs 0.2-0.4, so a take in the wrong gender
            # passes it; the gender model tells a man from a woman. A second or more only.
            want = [p for ln, _, p in items if out[p]["seconds"] >= 1.0 and character_gender(prof, ln)]
            try:
                for i in range(0, len(want), 64):
                    res = w.call("gender_files", {"paths": want[i:i + 64]})["genders"]
                    genders.update(zip(want[i:i + 64], res))
            except Exception as exc:  # an older speaker worker: no gender check, as before
                job.log(f"gender check skipped: {str(exc)[:120]}")
    from .speakers import cosine
    sure = float(job.cfg.get("speak.gender_confidence") or 0.8)
    by_char: dict[str, list[float]] = {k: list(v) for k, v in (known or {}).items()}
    for (ln, _, p), e in zip(items, embs):
        ch = prof.characters.get(prof.voice_source(ln.character), {})
        # In a house voice the take should sound like that voice, not like the actor.
        target = house.house_embedding(prof, ln.voice) if ln.voice_note.startswith("house voice") else ch.get("embedding")
        if target and e:
            sim = cosine(e, target)
            by_char.setdefault(ln.character, []).append(sim)
            out[p]["sim"] = round(sim, 3)
        else:
            out[p]["sim"] = None  # no voiceprint to compare with: not held against the take
        out[p].update(_gender_verdict(genders.get(p) or {}, character_gender(prof, ln), sure))
        out[p]["file"] = _stamp(p)
    _settle(items, out, by_char)
    return out


GENDER_DOUBT = "the voice model hears most of this character's takes as the other gender: check their gender"
GENDER_DOUBT_SHARE = 0.5   # this share of a character's judged takes heard as the other gender ...
GENDER_DOUBT_MIN = 4       # ... of at least this many: the character's gender is in doubt, not each take


def _gender_in_doubt(job: Job, items, scores: dict) -> dict[str, float]:
    """Characters most of whose takes the gender model hears as the other gender. Then the
    character's gender (or its voice) is what's wrong, not every take: The Old Woman with the
    Knife's Character 18, marked female, failed 29 of 33 takes so, and 3 lines said word for
    word right stayed in Korean. Their takes aren't failed for gender; their lines are flagged."""
    judged: dict[str, list[bool]] = {}
    for ln, _, p in items:
        sc = scores.get(p) or {}
        if "gender_p" in sc:
            judged.setdefault(ln.character, []).append(bool(sc.get("wrong_gender") or sc.get("gender_doubted")))
    out = {}
    for cid, flags in judged.items():
        share = sum(flags) / len(flags)
        if cid and len(flags) >= GENDER_DOUBT_MIN and share >= GENDER_DOUBT_SHARE:
            out[cid] = round(share, 2)
    if out:
        for ln, _, p in items:
            sc = scores.get(p) or {}
            if ln.character in out and sc.get("wrong_gender"):
                sc["wrong_gender"], sc["gender_doubted"] = False, True
    return out


def short_text(text: str) -> bool:
    return len(_words(text)) <= 2


DRAG_RATIO = 2.5   # a take this many times as long as its words need ...
DRAG_ORIGINAL = 1.3  # ... and this much longer than the original line, is groaned, not spoken


def dragged(text: str, seconds: float, original: float) -> bool:
    """The voice model drew the words out, with breaths and noises between and after them. The
    back-check still hears the words: "So that's him..." (Midnight Diner 2, 89:35) took 3.1 s,
    and to a listener it wasn't words."""
    pauses = max(0, len(re.findall(r"[.!?,;:…—]+", text)) - 1)
    need = max(1, sum(len(re.findall(r"[aeiouy]+", w, re.I)) or 1 for w in _words(text))) / 5.0 + 0.3 + 0.3 * pauses
    return seconds > DRAG_RATIO * need and seconds > DRAG_ORIGINAL * original


NAME_ALIKE = 0.75


def name_alike(text: str, heard: str, missed: list[str]) -> bool:
    """A line with a name in it, heard as nearly the same letters: recognition can't spell the
    name ("It's Carven Ma Griffe." as "It's Carvin McGriff."), and every other word was right.
    Every take of that line failed, so it stayed in Japanese."""
    from difflib import SequenceMatcher
    if missed or not re.search(r"[\w,'’]\s+[\"“']?[A-Z][a-z]", text):
        return False
    a, b = ("".join(re.findall(r"[a-z0-9]", t.lower())) for t in (text, heard))
    return len(a) >= 6 and SequenceMatcher(None, a, b, autojunk=False).ratio() >= NAME_ALIKE


def _rescue(s: dict, cfg) -> bool:
    """No take passed, but this one is nearly right: at most one key word unclear and
    the rest heard back ("Dammit" heard as "Damn it" failed both takes and left the
    line in Japanese). Nearly right English beats keeping the original, in a doubtful voice
    too ("Be my guest." at likeness 0.04): a burst of Japanese stands out far more to a viewer
    (recognition can't spell "peep-oo-pee-oo" or "Tanabe"), and it is flagged for a listen."""
    return (s.get("wer", 1) <= float(cfg.get("speak.rescue_wer", 0.35)) or bool(s.get("name_alike"))) \
        and len(s.get("missed", [])) <= 1 \
        and (not s.get("wrong_gender") or s.get("wer", 1) <= CLEAR_WER)  # every word right beats the original


def _passes(s: dict, cfg) -> bool:
    """Intelligible, and the voice isn't clearly someone else's. Cross-lingual
    similarity runs low (about 0.2-0.4), so a take is only rejected when it falls
    well below that character's own takes or under an absolute floor; clips under
    a second are too short to embed reliably, so only the back-check applies. A single
    interjection ("Huh?", "Hm.") is hard to recognise back, so it gets more slack."""
    if s.get("rescued"):
        return True  # chosen by _rescue when no take passed
    if s.get("wrong_gender"):
        return False  # a man's line said in a woman's voice (or the other way), whatever the likeness
    if s.get("dragged"):
        return False  # (used after all, flagged, when no retake is better: _rescue)
    max_wer = float(cfg.get("speak.max_wer", 0.35))
    if s.get("interjection"):
        max_wer = max(max_wer, 0.7)
    if s.get("wer", 1) > max_wer and not s.get("name_alike"):
        return False
    # Every key word of a short line must come out right; a longer line may slip on one.
    if len(s.get("missed", [])) > (0 if s.get("words", 0) <= int(cfg.get("speak.strict_words_max", 12)) else 1):
        return False
    sim, med = s.get("sim"), s.get("sim_median")
    if sim is None or s.get("seconds", 99) < float(cfg.get("speak.min_similarity_seconds", 1.0)):
        return True  # no voiceprint, or too short for a reliable voice embedding
    if s.get("own_ref") and s.get("not_character"):
        return True  # voiced from its own audio because it isn't that character: their voiceprint says nothing
    # The floor is for a borrowed voice that came out as someone else. A line cloned from
    # its own audio can't be someone else's voice; its likeness to the character's
    # voiceprint runs low when that print comes from a few noisy clips (0.05 on average).
    if not s.get("own_ref") and sim < float(cfg.get("speak.min_similarity", 0.10)):
        return False
    return med is None or sim >= med - float(cfg.get("speak.max_similarity_drop", 0.25))


UNCLEAR = "voiced with one word unclear"
VOICE_DOUBT = "the voice may not sound like this character"
USER_DOUBT = "your English, voiced though no take passed the check"
CLEAR_WER = 0.05
FIT_FILES = (("fit1_0.wav", "en"), ("fit0_0.wav", "en"), ("short_0.wav", "en_short"), ("shortfit_0.wav", "en_short"))


def _take_items(job: Job, ln: L.Line) -> list[tuple[L.Line, str, str]]:
    out = []
    for p in sorted(_line_dir(job, ln).glob("take_*.wav")):
        if not kept_score(ln, str(p)):  # (trimmed when it was scored; trimming again would rewrite it)
            F.trim(p)
        out.append((ln, ln.en, str(p)))
    return out


def _verdict(mine: dict[str, dict], cfg) -> tuple[str, str]:
    """(take, how): the best take that passes ("pass"), else a nearly right one ("rescue"),
    else none ("fail", with the best of them). Not the best-scoring take: a near-perfect
    take with one missed word must not hide a clean one with a weaker voice match."""
    if not mine:
        return "", "none"
    passing = [p for p in mine if _passes({**mine[p], "rescued": False}, cfg)]
    if passing:
        return max(passing, key=lambda p: mine[p].get("score", 0)), "pass"
    rescue = [p for p in mine if _rescue(mine[p], cfg)]
    if rescue:
        return max(rescue, key=lambda p: (not mine[p].get("dragged"), mine[p].get("score", 0))), "rescue"
    return max(mine, key=lambda p: mine[p].get("score", 0)), "fail"


HIGH_VOICE_ST = 19.0  # about 165 Hz, between most men's and most women's voices (pitch.Pitch's scale)


def steady_voice(job: Job, ln: L.Line) -> tuple[str, str]:
    """(clip, note): a clean voice for a line whose own came out groaned in every take: the
    speaker's usual clip, else a generic one of their gender and age. Such a speaker's only clip
    is a scrap (1 s of voice in 2.4 s, whispered), and new seeds of it groan the same."""
    from . import voicebank
    from .pitch import Pitch
    prof = job.profile
    refs = prof.refs(ln.character) if prof and ln.character else []
    clip = str(prof.root / refs[0]["file"]) if refs else ""
    if clip and clip != ln.voice:
        return clip, "voice bank (its own clip came out unclear)"
    ch = (prof.characters.get(prof.voice_source(ln.character)) if prof and ln.character else None) or {}
    gender, age = ch.get("gender", ""), ch.get("age", "") or "adult"
    if not gender:
        p = Pitch.load(job)
        st = p.median(ln.start, ln.end) if p else None
        gender = "" if st is None else "female" if st >= HIGH_VOICE_ST else "male"
    voices = [v for v in voicebank.generic_voices(job) if v["path"] != ln.voice]
    fits = [v for v in voices if v.get("gender") == gender and v.get("age") == age] \
        or [v for v in voices if v.get("gender") == gender]
    if not gender or not fits:
        return "", ""
    return fits[0]["path"], f"generic voice {fits[0].get('name', '')} (its own clip came out unclear)".replace("  ", " ")


def _retakes(job: Job, bad: list[L.Line], n: int) -> list[tuple[L.Line, str, str]]:
    """New takes (new seeds) of lines with no take that passed, in one load of the voice model."""
    dlg, sr = media.read_wav(job.path("audio", "dialogue.wav"), mono=True)
    rounds = job.get("redo_rounds", {}) or {}
    reqs = []
    for ln in bad:
        first = len(list(_line_dir(job, ln).glob("take_*.wav")))
        reqs += _requests(job, ln, ln.en, n, "take", dlg, sr, first=first,
                          seed_offset=100003 * int(rounds.get(str(ln.id), 0)))
    reqs.sort(key=lambda r: r["speaker_ref"])
    with _voices(job, most=-(-len(reqs) // 8)) as w:
        _synthesize(job, w, reqs, "retakes")
    want = {r["out"] for r in reqs}
    return [it for ln in bad for it in _take_items(job, ln) if it[2] in want]


def stuck_on(mine: dict[str, dict]) -> list[str]:
    """Words every take of a line missed ("whatchya" in all five takes of "Whatchya doing?").
    New seeds of the same text say them no better: the line is reworded instead."""
    missed = [set(s.get("missed") or []) for s in mine.values()]
    if not missed or not all(missed):
        return []
    return sorted(set.intersection(*missed))


def run_check(job: Job) -> None:
    """Back-check and voice-match every take and every fitted version at once; lines
    with no take that passes are voiced again (speak.retakes new takes) and checked
    again, up to speak.retake_rounds times. A take whose file hasn't changed since it
    was checked keeps its score. A line whose takes all miss the same word after a
    round of retakes goes on to be reworded (condense) rather than voiced again."""
    lines = L.load(job.path("lines.json"))
    kept = _kept(job)  # a redub's unchanged lines keep their take and its scores
    todo = [ln for ln in lines if ln.dubbed and ln.en and ln.id not in kept]
    items, fitted = [], []
    for ln in todo:
        items += _take_items(job, ln)
        d = _line_dir(job, ln)
        for name, field in FIT_FILES:
            if (d / name).exists():
                fitted.append((ln, getattr(ln, field), str(d / name)))
    every = items + fitted
    scores: dict[str, dict] = {}
    for ln, _, p in every:
        kept = kept_score(ln, p)
        if kept:
            scores[p] = {k: v for k, v in kept.items() if k != "rescued"}
    reused = set(scores)
    known: dict[str, list[float]] = {}
    for ln, _, p in every:
        if p in reused and scores[p].get("sim") is not None:
            known.setdefault(ln.character, []).append(scores[p]["sim"])
    if reused:
        job.log(f"{len(reused)} takes unchanged since they were checked keep their scores; "
                f"checking {len(every) - len(reused)}")
    scores.update(score_files(job, [it for it in every if it[2] not in reused], known))
    if reused:  # the character medians now take in every take, old and new
        by_char: dict[str, list[float]] = {}
        for ln, _, p in every:
            if scores.get(p, {}).get("sim") is not None:
                by_char.setdefault(ln.character, []).append(scores[p]["sim"])
        _settle([it for it in every if it[2] in reused], scores, by_char)
    for ln, _, p in fitted:
        ln.fit.setdefault("scores", {})[p] = scores.get(p, {})

    def verdicts() -> dict[int, tuple[dict, str, str]]:
        doubted.update(_gender_in_doubt(job, items, scores))
        mine: dict[int, dict] = {ln.id: {} for ln in todo}
        for ln, _, p in items:
            mine[ln.id][p] = scores.get(p, {})
        return {i: (m, *_verdict(m, job.cfg)) for i, m in mine.items()}

    doubted: dict[str, float] = {}

    v = verdicts()
    first_failed = sum(1 for _, _, how in v.values() if how != "pass")
    retaken: set[int] = set()
    stuck: dict[int, list[str]] = {}
    saved_by_round: list[int] = []
    n = max(1, int(job.cfg.get("speak.retakes", 3)))
    for rnd in range(int(job.cfg.get("speak.retake_rounds", 2))):
        bad = [ln for ln in todo if v[ln.id][2] != "pass" and ln.id not in stuck]
        if rnd:
            # After a round of new seeds, takes that all miss the same word won't say it with more.
            now = {ln.id: w for ln in bad if ln.id in retaken and (w := stuck_on(v[ln.id][0]))}
            if now:
                stuck.update(now)
                eg = "; ".join(f"line {i}: {', '.join(w)}" for i, w in list(now.items())[:3])
                job.log(f"{len(now)} lines miss the same words in every take ({eg}): reworded, not voiced again")
                bad = [ln for ln in bad if ln.id not in stuck]
        if not bad:
            break
        job.log(f"retakes, round {rnd + 1}: {len(bad)} lines with no take that passed, {n} new takes each")
        known = {}
        for ln, _, p in items + fitted:
            if scores.get(p, {}).get("sim") is not None:
                known.setdefault(ln.character, []).append(scores[p]["sim"])
        for ln in bad:
            mine = v[ln.id][0]
            if mine and all(s.get("dragged") for s in mine.values()) and not ln.voice_note.startswith("house voice"):
                clip, note = steady_voice(job, ln)
                if clip:
                    job.log(f"line {ln.id}: every take was drawn out ({ln.voice_note or 'voice bank'}); now {note}")
                    ln.voice, ln.voice_at, ln.voice_note = clip, [], note
        new = _retakes(job, bad, n)
        if not new:
            break
        scores.update(score_files(job, new, known))
        items += new
        retaken |= {ln.id for ln in bad}
        v = verdicts()
        saved_by_round.append(sum(1 for ln in bad if v[ln.id][2] == "pass"))
    for ln in todo:
        if ln.id in retaken:
            ln.fit["retaken"] = True  # (condense won't try the same words with new seeds again)
        if ln.id in stuck and v[ln.id][2] != "pass":
            ln.fit["stuck_words"] = stuck[ln.id]
        else:
            ln.fit.pop("stuck_words", None)

    failed = rescued = 0
    asked = job.get("redo_rounds") or {}  # lines the user asked to hear again
    for ln in todo:
        mine, best, how = v[ln.id]
        if how == "none":  # the voice model gave nothing for it
            ln.take, ln.fallback = "", "no take was voiced"
            failed += 1
            continue
        for s_ in mine.values():
            s_.pop("rescued", None)
        ln.take_scores = mine
        if how == "pass":
            ln.take, ln.fallback = best, ""  # (a resumed job may carry an earlier run's verdict)
        elif how == "rescue":
            mine[best]["rescued"] = True
            ln.take, ln.fallback = best, ""
            note = VOICE_DOUBT if mine[best].get("wer", 1) <= CLEAR_WER and not mine[best].get("missed") else \
                f"{UNCLEAR}: “{', '.join(mine[best].get('missed', [])) or '?'}” (heard “{mine[best].get('heard', '')}”)"
            ln.check_note = f"{ln.check_note}; {note}" if ln.check_note else note
            rescued += 1
        elif ln.en_from == "user" or str(ln.id) in asked:
            # English the user wrote, or a line they asked to have voiced again, is what they asked
            # to hear: its best take, flagged, not the original ("You've got a guest!" at 11:37 of Woman in the Dunes stayed in Japanese).
            ln.take, ln.fallback = best, ""
            note = f"{USER_DOUBT} (heard “{mine[best].get('heard', '')}”)"
            ln.check_note = f"{ln.check_note}; {note}" if ln.check_note else note
            rescued += 1
        else:
            ln.take = ""
            ln.fallback = f"every take failed the back-check (best: WER {mine[best].get('wer')}, " \
                          f"similarity {mine[best].get('sim')})"
            failed += 1
    if doubted:
        prof = job.profile
        for ln in todo:
            if ln.character in doubted and GENDER_DOUBT not in ln.check_note:
                note = f"{GENDER_DOUBT}: {prof.characters.get(ln.character, {}).get('name', ln.character)}"
                ln.check_note = f"{ln.check_note}; {note}" if ln.check_note else note
        job.qc["gender_in_doubt"] = doubted
    L.save(lines, job.path("lines.json"))
    job.qc["failed_takes"] = failed
    if rescued:
        job.qc["nearly_right_takes"] = rescued
    if retaken:
        job.qc["retakes"] = {"lines": len(retaken), "first_take_failed": first_failed,
                             "saved": sum(1 for i in retaken if v[i][2] == "pass"), "saved_by_round": saved_by_round,
                             "reworded_instead": len(stuck)}
    job.qc["check_reused"] = len(reused)
    if job.cfg.get("speak.check_gender", True):
        job.qc["takes_wrong_gender"] = sum(1 for _, _, p in items if scores.get(p, {}).get("wrong_gender"))
    job.status(f"{failed} lines with no usable take" if failed else "all lines have a usable take")


# fit ----------------------------------------------------------------------------------------
# What the last listen-back found (and the ducking it asked for) outlives voicing again: after
# "redo lines" on 3 lines the other lines' listen-back still holds if their audio is the same.
KEPT_FIT = ("readback_sig", "mix_heard", "mix_wer", "mix_missed", "extra_duck_db")


def _kept(job: Job) -> set[int]:
    """Lines a redub keeps exactly as the dub before had them (review.kept_from_last_dub)."""
    from .review import kept_from_last_dub
    return kept_from_last_dub(job)


def _plan_fit(job: Job, lines: list[L.Line], rules: F.FitRules) -> list[L.Line]:
    """Each line's window and how its first take compares; the lines needing a
    speed factor or shorter wording. The first take is the one a speed-factor
    version re-voices (same seed), so its length sets the factor."""
    win = F.windows([l for l in lines if l.kind == L.SPEECH], job["scenes"]["cuts"], rules, job["ingest"]["duration"])
    job.set("fit_windows", {str(k): v for k, v in win.items()})
    plan = []
    kept = _kept(job)
    for ln in lines:
        first = _line_dir(job, ln) / "take_0.wav"
        if ln.id in kept or not (ln.dubbed and ln.en and first.exists()):
            continue
        # A take already checked was trimmed then; trimming it again would rewrite it (and its score go stale).
        measured = media.duration(first) if kept_score(ln, str(first)) else F.trim(first)
        state = F.needs_fit(measured, win[ln.id], ln.duration, rules)
        old = ln.fit or {}
        ln.fit = {"window": win[ln.id], "measured": round(measured, 3), "state": state or "fits",
                  **{k: old[k] for k in KEPT_FIT if k in old}}
        if state:
            plan.append(ln)
    return plan


def _fit(job: Job, w, caps: dict, plan: list[L.Line], dlg, sr: int, rules: F.FitRules) -> None:
    """Speed-factor versions (measured and corrected once) and the shorter wording
    (fitted too if needed) for the planned lines, in the open voice-model session."""
    if caps["duration_control"]:
        # Up to two factor passes: the factor isn't exact, so measure and correct once.
        for attempt in range(2):
            reqs = []
            for ln in plan:
                measured = ln.fit.get(f"factor{attempt - 1}_measured") if attempt else ln.fit["measured"]
                prev = ln.fit.get(f"factor{attempt - 1}", 1.0) if attempt else 1.0
                if measured is None:
                    continue
                target = ln.fit["window"] if ln.fit["state"] == "over" else max(ln.duration * 0.92, measured)
                if attempt and F.needs_fit(measured, ln.fit["window"], ln.duration, rules) == "":
                    continue
                f = F.factor_for(measured, target - rules.tolerance / 2, rules)
                if f is None:
                    continue
                ln.fit[f"factor{attempt}"] = round(prev * f, 4)
                reqs += _requests(job, ln, ln.en, 1, f"fit{attempt}", dlg, sr, factor=ln.fit[f"factor{attempt}"])
            _synthesize(job, w, reqs, f"speed-factor pass {attempt + 1}")
            for ln in plan:
                p = _line_dir(job, ln) / f"fit{attempt}_0.wav"
                if p.exists() and f"factor{attempt}" in ln.fit:
                    ln.fit[f"factor{attempt}_measured"] = round(F.trim(p), 3)
    # Shorter wording for overruns, at natural speed (and fitted if possible).
    reqs = []
    for ln in plan:
        if ln.fit["state"] == "over" and ln.en_short and ln.en_short != ln.en:
            reqs += _requests(job, ln, ln.en_short, 1, "short", dlg, sr)
    _synthesize(job, w, reqs, "shorter wording")
    if caps["duration_control"]:
        reqs = []
        for ln in plan:
            p = _line_dir(job, ln) / "short_0.wav"
            if p.exists():
                m = F.trim(p)
                ln.fit["short_measured"] = round(m, 3)
                f = F.factor_for(m, ln.fit["window"] - rules.tolerance / 2, rules)
                if m > ln.fit["window"] + rules.tolerance and f is not None:
                    ln.fit["short_factor"] = f
                    reqs += _requests(job, ln, ln.en_short, 1, "shortfit", dlg, sr, factor=f)
        _synthesize(job, w, reqs, "fitting shorter wording")


# finalize ---------------------------------------------------------------------------------------
def choose(options: list[tuple[str, Path]], scores: dict, window: float, rules: F.FitRules,
           cfg) -> tuple[str, Path, float] | None:
    """First option (in order of quality cost) that passed the back-check and fits
    its window, else the first that fits with an allowed time-stretch."""
    usable = [(how, p) for how, p in options
              if p.exists() and not (str(p) in scores and not _passes(scores[str(p)], cfg))]
    for how, p in usable:
        if media.duration(p) <= window + rules.tolerance:
            return how, p, 1.0
    for how, p in usable:
        r = F.stretch_ratio(media.duration(p), window, rules)
        if r is not None:
            return "stretched", p, r
    return None


def _shorter_takes(job: Job, lines: list[L.Line]) -> int:
    """Free timing: a line that would run into the next one uses its shortest take that
    passed the checks. Unlike speeding up, this costs nothing in the voice."""
    dubbed = sorted((l for l in lines if l.kind == L.SPEECH and l.take and not l.fallback), key=lambda l: l.start)
    gap = float(job.cfg.get("fit.free_gap_ms", 120)) / 1000
    used = 0
    for ln, nxt in zip(dubbed, dubbed[1:]):
        room = nxt.start - ln.start - gap
        now = float(ln.fit.get("final") or 0)
        if now <= room:
            continue
        good = [(float(s.get("seconds") or 99), p) for p, s in ln.take_scores.items()
                if _passes(s, job.cfg) and Path(p).exists()]
        if not good or min(good)[0] >= now - 0.05:
            continue
        seconds, p = min(good)
        F.time_stretch(Path(p), Path(ln.take), 1.0)
        ln.fit.update({"final": round(media.duration(ln.take), 3), "source": Path(p).name, **_heard(ln.take_scores[p])})
        used += 1
    return used


def _heard(score: dict | None) -> dict:
    """What the audio in use was heard saying (take_scores keeps the earlier takes)."""
    return {"heard": score.get("heard", ""), "wer": score.get("wer")} if score else {}


def _qc_fallbacks(job: Job, lines: list[L.Line]) -> None:
    dubbed = sum(1 for l in lines if l.kind == L.SPEECH)
    fallback = [l for l in lines if l.kind == L.SPEECH and l.fallback]
    job.qc.setdefault("fit", {})["fallback"] = len(fallback)
    job.qc["fallback_rate"] = round(len(fallback) / dubbed, 4) if dubbed else 0.0
    job.qc["fallback_lines"] = [{"id": l.id, "start": l.start, "reason": l.fallback} for l in fallback][:200]


def run_finalize(job: Job) -> None:
    from . import translate as T
    lines = L.load(job.path("lines.json"))
    rules = F.FitRules.from_config(job.cfg)
    word_for_word = T.verbatim(job)
    stretch = float(job.cfg.get("fit.force_stretch_max", 1.3))
    over = float(job.cfg.get("fit.force_overrun_s", 0.8))
    roomy = F.windows([l for l in lines if l.kind == L.SPEECH], job["scenes"]["cuts"],
                      replace(rules, borrow=rules.short_borrow), job["ingest"]["duration"])
    counts = {"fits": 0, "speed_factor": 0, "shorter": 0, "stretched": 0, "fallback": 0, "padded": 0}
    free = F.free_timing(job)
    kept = _kept(job)
    for ln in lines:
        if not ln.take:
            if ln.kind == L.SPEECH and ln.fallback:
                counts["fallback"] += 1
            continue
        if ln.id in kept and Path(ln.take).exists():  # a redub's unchanged line: its final take as it was
            counts["fits"] += 1
            continue
        d = _line_dir(job, ln)
        if free:  # the best take as it came out; the mix starts it with the original line
            final = d / "final.wav"
            F.time_stretch(Path(ln.take), final, 1.0)
            ln.fit.update({"method": "natural", "tempo": 1.0, "final": round(media.duration(final), 3),
                           **_heard(ln.take_scores.get(ln.take))})
            ln.take = str(final)
            counts["fits"] += 1
            continue
        window = ln.fit.get("window", ln.duration + rules.borrow)
        # Candidates in order of quality cost.
        factor = [("speed_factor", d / name) for name in ("fit1_0.wav", "fit0_0.wav")]
        # The best-scoring take first, then any other take that passed the back-check.
        others = sorted((p for p, sc in ln.take_scores.items() if p != ln.take and _passes(sc, job.cfg)),
                        key=lambda p: -ln.take_scores[p].get("score", 0))
        natural = [("fits", Path(ln.take))] + [("fits", Path(p)) for p in others]
        # An underrun prefers the slower regenerated take; otherwise the natural take comes first.
        options: list[tuple[str, Path]] = factor + natural if ln.fit.get("state") == "under" else natural + factor
        whole = list(options)
        options += [("shorter", d / "shortfit_0.wav"), ("shorter", d / "short_0.wav")]
        all_scores = {**ln.take_scores, **ln.fit.get("scores", {})}
        chosen = None
        if word_for_word and ln.en_from == "script":
            # Word for word first: faster or running on into the silence after the line
            # (as a last resort does), before any word of the subtitle is left out.
            chosen = choose(whole, all_scores, window, rules, job.cfg)
            if chosen is None:
                room = max(window, roomy.get(ln.id, window))
                fast = replace(rules, stretch_max=stretch)
                # Faster within the line's time and the silence after it, or running on a little.
                chosen = (choose(whole, all_scores, room, fast, job.cfg)
                          or choose(whole, all_scores, room + over, fast, job.cfg))
                if chosen is not None:
                    late = media.duration(chosen[1]) / chosen[2] - room
                    if late > rules.tolerance:
                        ln.check_note = ln.check_note or f"runs {late:.1f} s past the original line's time"
                    window = room
                    ln.fit["window"] = window
        if chosen is None:
            chosen = choose(options, all_scores, window, rules, job.cfg)
        if chosen is None and short_text(ln.en):  # one- or two-word lines may go a little faster
            chosen = choose(options, all_scores, window, rules.for_short_text(), job.cfg)
        if chosen is None and roomy.get(ln.id, 0) > window:
            # Still too long: use the silence after the line, as for a very short line.
            window = roomy[ln.id]
            ln.fit["window"] = window
            chosen = choose(options, all_scores, window, rules, job.cfg)
        if chosen is None:
            ln.fallback = f"too long for its {window:.2f} s window even after fitting"
            ln.take = ""
            counts["fallback"] += 1
            continue
        how, p, tempo = chosen
        final = d / "final.wav"
        F.time_stretch(p, final, tempo)
        m = media.duration(final)
        if how == "fits" and m < 0.8 * ln.duration:
            counts["padded"] += 1
        counts[how] += 1
        ln.take = str(final)
        ln.fit.update({"method": how, "tempo": tempo, "final": round(m, 3), "source": p.name,
                       "timing_error": round(max(0.0, m - window), 3), **_heard(all_scores.get(str(p)))})
        if p.name.startswith("short"):
            ln.en = ln.en_short
    if free:
        counts["shorter_take"] = _shorter_takes(job, lines)
    L.save(lines, job.path("lines.json"))
    dubbed = sum(1 for l in lines if l.kind == L.SPEECH)
    job.qc["fit"] = counts
    job.qc["stretched_rate"] = round(counts["stretched"] / dubbed, 4) if dubbed else 0.0
    _qc_fallbacks(job, lines)
    job.status(", ".join(f"{k} {v}" for k, v in counts.items() if v))


def _force_fit(job: Job, lines: list[L.Line], texts: dict[str, tuple[L.Line, str]], scores: dict[str, dict],
               rules: F.FitRules) -> int:
    """Subtitles as the script: a subtitled line isn't left in the original only for
    being long. Its shortest take the back-check passed is sped up (at most
    `fit.force_stretch_max`) and may run on past its window, into the silence after it
    or the next line, by up to `fit.force_overrun_s`: saying the line matters more than
    exact timing. A line needing more than that stays in the original."""
    roomy = F.windows([l for l in lines if l.kind == L.SPEECH], job["scenes"]["cuts"],
                      replace(rules, borrow=rules.short_borrow), job["ingest"]["duration"])
    stretch = float(job.cfg.get("fit.force_stretch_max", 1.3))
    over = float(job.cfg.get("fit.force_overrun_s", 0.8))
    forced = 0
    for ln in lines:
        if not (ln.kind == L.SPEECH and ln.fallback.startswith("too long") and ln.en_from in ("script", "user")):
            continue
        cands = [(Path(p), ln.fit.get("long_en", ln.en)) for p, sc in ln.take_scores.items() if _passes(sc, job.cfg)]
        cands += [(Path(p), t) for p, (l, t) in texts.items() if l is ln and _passes(scores.get(p, {}), job.cfg)]
        cands = [(p, t) for p, t in cands if p.exists()]
        if not cands and ln.en_from == "user":  # your English: its clearest take, though none passed
            best = sorted((sc.get("wer") if sc.get("wer") is not None else 9, p) for p, sc in ln.take_scores.items() if Path(p).exists())
            cands = [(Path(p), ln.en) for _, p in best[:1]]
        if not cands:
            continue
        p, text = min(cands, key=lambda c: media.duration(c[0]))
        window = max(roomy.get(ln.id, ln.duration), float(ln.fit.get("window", 0)))
        m = media.duration(p)
        tempo = min(stretch, max(1.0, m / window))
        late = m / tempo - window
        if late > over + rules.tolerance and ln.en_from != "user":  # (yours is said, however long)
            continue
        final = _line_dir(job, ln) / "final.wav"
        F.time_stretch(p, final, tempo)
        ln.en, ln.take, ln.fallback = text, str(final), ""
        ln.fit.update({"window": window, "method": "forced", "tempo": round(tempo, 4), "source": p.name,
                       "final": round(media.duration(final), 3), "timing_error": round(max(0.0, late), 3)})
        if late > rules.tolerance:
            ln.check_note = ln.check_note or f"runs {late:.1f} s past the original line's time"
        forced += 1
    if forced:
        job.log(f"{forced} long subtitled lines sped up or run on instead of kept in the original")
    return forced


# condense ---------------------------------------------------------------------------------------
def _pace(job: Job, ln: L.Line) -> float:
    """This voice's speaking pace (syllables a second) from the line's own takes,
    never faster than the configured pace."""
    from .translate import syllables
    rate = float(job.cfg.get("translate.syllables_per_second", 4.3))
    measured = ln.fit.get("measured")
    if measured and ln.en:
        rate = min(rate, syllables(ln.en) / max(0.3, measured - 0.15))
    return max(2.5, rate)


COND_TAGS = {"a": "shorter", "b": "shortest", "r": "same words, new seed", "v": "voice bank",
             "p": "spelled as it sounds"}


def run_condense(job: Job) -> None:
    """Lines still in the original language get shorter English that keeps the
    meaning, sized to the time available from the voice's measured pace, then
    are voiced, back-checked and fitted again. Each round loads every model once
    (translation, voice, checks), so a round voices several takes of every option
    rather than coming back for another round. Up to `condense.rounds` rounds."""
    from . import translate as T
    lines = L.load(job.path("lines.json"))
    rules = F.FitRules.from_config(job.cfg)
    rounds = int(job.cfg.get("condense.rounds", 1))
    takes = max(1, int(job.cfg.get("condense.takes", 2)))
    if not job.cfg.get("condense.enabled", True):
        rounds = 0  # (a subtitled line that is only too long is still sped up below)
    win = F.windows([l for l in lines if l.kind == L.SPEECH], job["scenes"]["cuts"], rules, job["ingest"]["duration"])
    if F.free_timing(job):  # only lines the voice garbled come here; any length will do
        win = {k: 1e6 for k in win}
    dlg, sr = media.read_wav(job.path("audio", "dialogue.wav"), mono=True)
    prof = job.profile
    names = {cid: ch["name"] for cid, ch in prof.characters.items()}
    lang = job["subtitles"].get("source_language", "")
    overhead = float(job.cfg.get("condense.line_overhead_s", 0.25))
    script = T.lead_used(job) in T.SCRIPT_LEADS
    word_for_word = T.verbatim(job)
    rescued = 0
    wins: dict[str, int] = {}
    seen_texts: dict[str, tuple[L.Line, str]] = {}
    seen_scores: dict[str, dict] = {}
    for rnd in range(rounds):
        todo = [ln for ln in lines if ln.kind == L.SPEECH and ln.fallback and ln.en]
        if not todo:
            break
        job.check()
        items = []
        for ln in todo:
            window = win.get(ln.id, ln.duration + rules.borrow)
            pace = _pace(job, ln) * (0.85 if rnd else 1.0)  # aim a little shorter on the second round
            limit = max(1, int((window * rules.stretch_max - overhead) * pace))
            ln.fit.setdefault("long_en", ln.en)
            item = {"id": ln.id, "speaker": names.get(ln.character, ln.character), "text": ln.source_text,
                    "subtitle_hint": ln.english_ref, "current": ln.en, "max_syllables": limit}
            # Came out garbled ("comm" as "con", "Eeny, meeny" as "Do you have any mini?"): reworded
            # around what the voice can't say.
            if missed_by_voice(ln):
                # Words every take missed first: no seed said them ("Whatchya", a name).
                stuck = list((ln.fit or {}).get("stuck_words") or [])
                item["voice_could_not_say"] = stuck + [w for w in missed_by_voice(ln) if w not in stuck]
            heard = list(dict.fromkeys(s_["heard"] for s_ in ln.take_scores.values() if s_.get("heard")))
            if heard and "back-check" in ln.fallback:
                item["voice_heard_as"] = heard[:3]
            item.update(T.flags(ln))
            if word_for_word and ln.en_from == "script":
                item["trim_only"] = True
            items.append(item)
        job.status(f"round {rnd + 1}: shortening {len(todo)} lines")
        by_id = {ln.id: ln for ln in todo}
        with T.LLM(job) as llm:
            convs = []
            for i in range(0, len(items), 30):
                part = items[i:i + 30]
                ctx = T._context_block(prof, {by_id[it["id"]].character for it in part}, lang, script,
                                       text=T._said([by_id[it["id"]] for it in part]))
                convs.append(T.condense_prompt(part, ctx, T.system_for(job)))
            short: dict[int, dict] = {}
            for reply in llm.chat_many(convs, max_tokens=2048):
                try:
                    for it in T.parse_json(reply).get("lines", []):
                        short[int(it["id"])] = {"a": str(it.get("en", "")).strip(),
                                                "b": str(it.get("shortest", "")).strip()}
                    if word_for_word:  # a subtitle line may only lose words
                        for i, opts in short.items():
                            if i in by_id and by_id[i].en_from == "script":
                                for k in ("a", "b"):
                                    if opts[k] and not T.only_deletes(opts[k], by_id[i].en):
                                        opts[k] = ""
                except Exception as exc:
                    job.log(f"condense reply unusable: {exc}")
            for ln in todo:  # the user's own English is never reworded: only new takes of it
                if ln.en_from == "user":
                    short.pop(ln.id, None)
            # Meaning check: a shortened line is used only if it still says the same thing.
            checks = [{"id": i, "text": by_id[i].source_text,
                       "full_english": by_id[i].fit.get("long_en", by_id[i].en),
                       "options": {k: v for k, v in opts.items() if v and v != by_id[i].en},
                       **{k: v for k, v in T.flags(by_id[i]).items() if k != "subtitle_hint"}}
                      for i, opts in short.items() if i in by_id]
            checks = [c for c in checks if c["options"]]
            ok: dict[int, set] = {}
            for i in range(0, len(checks), 30):
                part = checks[i:i + 30]
                ctx = T._context_block(prof, {by_id[c["id"]].character for c in part}, lang, script,
                                       text=T._said([by_id[c["id"]] for c in part]))
                try:
                    reply = llm.chat_many([T.meaning_check_prompt(part, ctx, T.system_for(job))], max_tokens=1024)[0]
                    for it in T.parse_json(reply).get("lines", []):
                        ok[int(it["id"])] = {str(x) for x in it.get("ok", [])}
                except Exception as exc:
                    job.log(f"meaning check unusable, rejecting those options: {exc}")
            rejected = sum(len(c["options"]) - len(ok.get(c["id"], set()) & set(c["options"])) for c in checks)
            if rejected:
                job.log(f"meaning check rejected {rejected} shortened options")
        texts: dict[str, tuple[L.Line, str]] = {}
        said: dict[str, tuple[str, str]] = {}  # take -> (text the voice read, voice clip) when not the line's own
        pronounce.load(job.cfg.models / "lexicon" / "cmudict.dict")
        with _voices(job) as w:
            caps = job.get("tts_caps", {})
            reqs = []
            for ln in todo:
                alts = [(f"cond{rnd}{k}", short.get(ln.id, {}).get(k)) for k in ("a", "b")]
                alts = [(tag, t, t, "") for tag, t in alts if t and t != ln.en and tag[-1] in ok.get(ln.id, set())]
                # Nothing shorter that keeps the meaning: try the current line again with new seeds
                # (not for a line the check already voiced again: more seeds of it are no use).
                if not ln.fit.get("retaken"):
                    alts.append((f"cond{rnd}r", ln.en, ln.en, ""))
                # Voiced from its own short clip, it came out unclear: the character's voice bank too.
                bank = prof.refs(ln.character) if ln.character and not ln.voice else []
                if bank:
                    alts.append((f"cond{rnd}v", ln.en, ln.en, str(prof.root / bank[0]["file"])))
                # A word the voice model can't read ("Nguyen" as "Chen"): spelled as it sounds.
                spelled = respelled(ln)
                if spelled != ln.en:
                    alts.append((f"cond{rnd}p", ln.en, spelled, ""))
                for tag, text, say, voice in alts:
                    for r in _requests(job, ln, say, takes, tag, dlg, sr, seed_offset=100 * (rnd + 1), voice=voice):
                        reqs.append(r)
                        texts[r["out"]] = (ln, text)
                        said[r["out"]] = (say, voice)
            reqs.sort(key=lambda r: r["speaker_ref"])
            _synthesize(job, w, reqs, f"voicing shorter lines (round {rnd + 1})")
            if caps["duration_control"]:  # a speed factor for near misses (more for one- or two-word lines)
                reqs = []
                for out, (ln, text) in list(texts.items()):
                    p = Path(out)
                    if not p.exists():
                        continue
                    m = F.trim(p)
                    window = win.get(ln.id, ln.duration + rules.borrow)
                    r_ = rules.for_short_text() if short_text(text) else rules
                    f = F.factor_for(m, window - rules.tolerance / 2, r_)
                    if m > window + rules.tolerance and f is not None:
                        base, k = p.stem.rsplit("_", 1)
                        say, voice = said.get(out, (text, ""))
                        r = _requests(job, ln, say, 1, f"{base}f{k}", dlg, sr, factor=f,
                                      seed_offset=100 * (rnd + 1) + int(k), voice=voice)[0]
                        reqs.append(r)
                        texts[r["out"]] = (ln, text)
                        said[r["out"]] = (say, voice)
                _synthesize(job, w, reqs, "fitting shorter lines")
        items_to_score = []
        for out, (ln, text) in texts.items():
            p = Path(out)
            if p.exists():
                F.trim(p)
                items_to_score.append((ln, text, out))
        scores = score_files(job, items_to_score)
        seen_texts.update(texts)
        seen_scores.update(scores)
        # A line that ran long: shorter wording first (a, then the shortest b), then the
        # current line retried (as it was, in the voice bank's voice, then spelled as it
        # sounds). A line that had the time but came out unclear keeps its wording if a
        # retry says it clearly. Each option's natural takes before its speed-factor
        # versions (cond0a_1, cond0af1_0).
        prefix = f"cond{rnd}"

        def rank(p: Path, order: str) -> tuple:
            base, k = p.stem.rsplit("_", 1)
            tag = base[len(prefix):]
            return order.index(tag[0]), len(tag) > 1, int(tag[2:] or 0) if len(tag) > 1 else int(k)

        for ln in todo:
            d = _line_dir(job, ln)
            window = win.get(ln.id, ln.duration + rules.borrow)
            order = "abrvp" if ln.fit.get("state") == "over" else "rvpab"
            mine = sorted((Path(o) for o, (l, _) in texts.items() if l is ln and Path(o).name.startswith(prefix)),
                          key=lambda p: rank(p, order))
            opts = [("condensed" if p.name[len(prefix)] in "ab" else "retried", p) for p in mine]
            # Looser fitting only applies to one- or two-word lines.
            chosen = choose(opts, scores, window, rules, job.cfg)
            if chosen is None:
                short_opts = [(h, p) for h, p in opts if short_text(texts[str(p)][1])]
                if short_text(ln.en):  # earlier takes of the same short line count too
                    for p_ in ln.take_scores:
                        short_opts.append(("retried", Path(p_)))
                        texts.setdefault(p_, (ln, ln.en))
                chosen = choose(short_opts, {**ln.take_scores, **scores}, window, rules.for_short_text(), job.cfg)
            if chosen is None:
                continue
            how, p, tempo = chosen
            tag = COND_TAGS.get(p.name[len(prefix)], "earlier take") if p.name.startswith(prefix) else "earlier take"
            wins[tag] = wins.get(tag, 0) + 1
            final = d / "final.wav"
            F.time_stretch(p, final, tempo)
            ln.en = texts[str(p)][1]
            ln.take = str(final)
            ln.fallback = ""
            if said.get(str(p), ("", ""))[1]:
                ln.voice, ln.voice_note = said[str(p)][1], "voice bank (its own clip came out unclear)"
            ln.fit.update({"window": window, "method": "condensed", "tempo": tempo, "source": p.name,
                           "final": round(media.duration(final), 3), "round": rnd + 1,
                           **_heard({**ln.take_scores, **scores}.get(str(p)))})
            rescued += 1
        L.save(lines, job.path("lines.json"))
    counts = job.qc.setdefault("fit", {})
    counts["condensed"] = rescued
    if wins:
        job.qc["condense_wins"] = wins
        job.log("condense: " + ", ".join(f"{k} {v}" for k, v in sorted(wins.items(), key=lambda x: -x[1])))
    if script or any(l.en_from == "user" and l.fallback for l in lines):
        counts["forced"] = _force_fit(job, lines, seen_texts, seen_scores, rules)
    _qc_fallbacks(job, lines)
    L.save(lines, job.path("lines.json"))
    job.status(f"shortened {rescued} lines; {counts['fallback']} still in the original language")
