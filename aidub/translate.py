"""Step 5: the English script.

Free, natural dubbing English sized to each line, using the scene as context,
the characters (names, genders, ages), the show's glossary and honorific
setting. Recipe: translate -> reflect (critique) -> rewrite for speech at the
target length, with a shorter alternative for overruns. Answers are cached for
the life of the job so a retry doesn't run the model again. Afterwards the
show's glossary is updated with names and terms from this episode.
"""

from __future__ import annotations

import difflib
import hashlib
import json
import re
import time
from dataclasses import replace as dc_replace

import httpx

from . import lines as L
from . import media
from .align import ANIMAL_SOUND, is_animal_sound
from .job import Job
from .profiles import Profile
from .workers import WorkerError

BATCH = 36
LANG_NAMES = {"ja": "Japanese", "ko": "Korean", "zh": "Mandarin Chinese", "yue": "Cantonese", "es": "Spanish",
              "fr": "French", "de": "German", "en": "English", "ar": "Arabic"}
LANG_NAMES.update({c: n.title() for c, (_, n) in media.LANGUAGES.items() if c not in LANG_NAMES})
THINK = re.compile(r"<think>.*?</think>", re.S)


def syllables(text: str) -> int:
    n = 0
    for word in re.findall(r"[a-zA-Z']+|\d+", text):
        if word.isdigit():
            n += max(1, len(word))  # rough: numbers are read out
            continue
        w = word.lower().strip("'")
        groups = re.findall(r"[aeiouy]+", w)
        c = len(groups)
        if w.endswith("e") and c > 1 and not w.endswith(("le", "ee", "ye")):
            c -= 1
        n += max(1, c)
    return n


def _length(ln: L.Line, rate: float | None) -> dict:
    """The time a line has and the syllables that fit it; nothing with free timing."""
    return {} if rate is None else {"seconds": round(ln.duration, 2),
                                    "target_syllables": target_syllables(ln.duration, rate)}


FREE_NOTE = ("Length is free: each English line starts with the original and may run longer, so say the line's "
             "full meaning naturally, without squeezing it into the original's time and without padding. ")


def target_syllables(seconds: float, rate: float, overhead: float = 0.25, borrow: float = 0.25) -> int:
    """Syllables that fit a line: the voice model speaks at about `rate`
    syllables a second plus a fixed `overhead` per line, and a line may borrow
    a little following silence."""
    return max(1, round((seconds + borrow - overhead) * rate))


# LLM backends ---------------------------------------------------------------------------
LOAD_TRIES = 3
LOAD_WAIT_S = 30


class LLM:
    def __init__(self, job: Job):
        self.job = job
        self.cache_file = job.path("translate_cache.json")
        self.cache: dict = json.loads(self.cache_file.read_text()) if self.cache_file.exists() else {}
        self.worker = None
        self.endpoint = job.cfg.get("llm_endpoint") or {}

    def __enter__(self):
        if not self.endpoint.get("enabled"):
            stage = dict(self.job.cfg.get("stages.translate") or {})
            # The model before this one can take a moment to give its memory back.
            for attempt in range(LOAD_TRIES):
                self.worker = self.job.worker("translate").__enter__()
                try:
                    info = self.worker.call("load", stage)
                    break
                except WorkerError as exc:
                    self.worker.__exit__(None, None, None)
                    if "Free memory" not in str(exc) and "Engine core initialization" not in str(exc) or attempt == LOAD_TRIES - 1:
                        raise
                    self.job.log(f"translator couldn't start yet ({str(exc)[:80]}); trying again")
                    time.sleep(LOAD_WAIT_S)
            self.job.models["translation"] = info.get("model", stage.get("model", ""))
        else:
            self.job.models["translation"] = f"{self.endpoint.get('model')} (local endpoint)"
        return self

    def __exit__(self, *exc):
        if self.worker:
            self.worker.__exit__(*exc)

    def chat_many(self, conversations: list[list[dict]], max_tokens: int = 4096) -> list[str]:
        keys = [hashlib.sha256(json.dumps([c, max_tokens], ensure_ascii=False).encode()).hexdigest()
                for c in conversations]
        todo = [i for i, k in enumerate(keys) if k not in self.cache]
        if todo:
            if self.worker:
                res = self.worker.call("chat", {"conversations": [conversations[i] for i in todo],
                                                "max_tokens": max_tokens, "temperature": 0.3})
                outs = res["outputs"]
            else:
                outs = [self._endpoint_chat(conversations[i], max_tokens) for i in todo]
            for i, text in zip(todo, outs):
                self.cache[keys[i]] = THINK.sub("", text).strip()
            tmp = self.cache_file.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.cache, ensure_ascii=False))
            tmp.replace(self.cache_file)
        return [self.cache[k] for k in keys]

    def _endpoint_chat(self, messages: list[dict], max_tokens: int) -> str:
        url = self.endpoint["url"].rstrip("/") + "/chat/completions"
        headers = {"Authorization": f"Bearer {self.endpoint.get('api_key')}"} if self.endpoint.get("api_key") else {}
        r = httpx.post(url, headers=headers, timeout=600, json={
            "model": self.endpoint.get("model"), "messages": messages, "max_tokens": max_tokens,
            "temperature": 0.3, "chat_template_kwargs": {"enable_thinking": False}})
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]


def parse_json(text: str) -> dict:
    """The JSON in a model reply: the first object or list of objects (a list comes back
    as {"lines": ...}), skipping brackets in prose before it ("Notes [1]: {...}")."""
    t = text.strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", t, re.S)
    if m:
        t = m.group(1)
    # The model can forget the last entry's closing brace: {"lines": [{...}, {"i": 9, "en": "Oh."]}.
    # Scanning on from there would return one entry as if it were the reply, and a whole batch is lost.
    start = t.find("{")
    if start >= 0:
        try:
            json.loads(t[start:])
        except json.JSONDecodeError:
            mended = re.sub(r'"\s*\]\s*\}\s*$', '"}]}', t[start:])
            try:
                return json.loads(mended)
            except json.JSONDecodeError:
                pass
    dec = json.JSONDecoder()
    found_list = None
    for i, ch in enumerate(t):
        if ch not in "{[":
            continue
        try:
            v, _ = dec.raw_decode(t, i)
        except json.JSONDecodeError:
            continue
        if isinstance(v, dict):
            return v
        if v and all(isinstance(x, dict) for x in v):
            return {"lines": v}
        if found_list is None:
            found_list = v
    if found_list is not None:
        return {"lines": found_list}
    raise ValueError("no JSON in reply")


# Prompts ---------------------------------------------------------------------------------
GLOSSARY_MAX = 120


def _context_block(prof: Profile, chars_in_batch: set[str], lang: str, script: bool = False,
                   text: str | None = None) -> str:
    """What every prompt of a batch is told about the show. With the batch's own text, only
    the glossary terms said in it (and the names of its speakers) go along: a show's 120
    terms with every scene of 36 lines were most of each prompt, and terms the scene never
    says only invite the model to use them. Honorifics are a Japanese matter: a Korean
    drama was told to keep "-san, -kun" "as anime fans expect"."""
    settings = prof.settings
    hon = "subtitle" if script else settings.get("honorifics", "keep")
    cast, names = [], set()
    for cid in sorted(chars_in_batch):
        ch = prof.characters.get(cid)
        if ch:
            bits = [b for b in (ch.get("gender"), ch.get("age")) if b]
            cast.append(f"- {ch['name']}" + (f" ({', '.join(bits)})" if bits else ""))
            names.add(str(ch["name"]).casefold())
    terms = sorted(prof.glossary.items(), key=lambda kv: -kv[1].get("count", 0))
    if text is not None:
        terms = [(k, v) for k, v in terms
                 if k in text or k.casefold() in names or str(v.get("en", "")).casefold() in names]
    gl = [f"- {k} = {v['en']}" for k, v in terms[:GLOSSARY_MAX] if v.get("en")]
    parts = [f"Source language: {LANG_NAMES.get(lang, lang or 'unknown')}."]
    if lang == "ja":
        parts.append("Honorifics (-san, -kun, -chan, -senpai, -sama...): " +
                     ("exactly as the English subtitles write them." if hon == "subtitle"
                      else "keep them attached to names, as anime fans expect." if hon == "keep"
                      else "drop them and express the politeness naturally in English."))
    elif hon == "subtitle":
        parts.append("Forms of address: exactly as the English subtitles write them.")
    if not script and settings.get("style") == "close":
        parts.append("Style: stay close to the original wording and sentence order wherever natural English allows.")
    if cast:
        parts.append("Speakers (use the right pronouns for each):\n" + "\n".join(cast))
    if gl:
        parts.append("Glossary (always use these English renderings):\n" + "\n".join(gl))
    return "\n\n".join(parts)


def _said(batch: list[L.Line]) -> str:
    """A batch's original text, for picking the glossary terms it uses."""
    return "\n".join(ln.source_text for ln in batch)


SYSTEM_FREE_NOTE = "Lines start with the original but may run longer, so keep each line's full meaning. "
PLAIN = ("Keep numbers and units as said (kilometers stay kilometers), and use no slang, jargon, abbreviations "
         "or clipped words the original doesn't (\"klicks\", \"calc\"). ")
SYSTEM = (
    "You are an expert dubbing script writer. You turn foreign-language dialogue into English that "
    "voice actors will speak over the original picture. Write free, natural spoken English the way a "
    "professional dub reads: keep meaning, tone, character and intent; do not translate word for word, and never mirror the "
    "source language's grammar, word order or idioms. "
    "Each line must be speakable in the given time, so aim for the target syllable count. "
    "The source-language text is what was actually spoken and is authoritative. A subtitle hint is "
    "a human translation that may be inaccurate, cut differently or belong to a neighbouring line: "
    "use it for names and nuance only where it agrees with the source text, and for who is meant "
    "(he, she, they) where the source leaves the person unsaid. " + PLAIN +
    "Reply with JSON only."
)
SYSTEM_FREE = SYSTEM.replace("Each line must be speakable in the given time, so aim for the target syllable count. ",
                             SYSTEM_FREE_NOTE)


def source_unsure(ln: L.Line) -> bool:
    """Recognition caught this line only when listening again on its own (a child's
    "Daddy!" under music): its text may be misheard (ちち as おじい), so the line's own
    English subtitle carries its meaning."""
    return bool(ln.relisten and ln.english_ref)


UNSURE = {"source_unsure": True}
UNSURE_NOTE = ("source_unsure marks a line recognition barely heard: its source text may be misheard, so "
               "subtitle_hint carries the meaning there. ")

# Subtitle-led translation (translate.lead: subtitle): a line's English subtitle, when the
# translator finds it means what was said, is what the dub says, fitted to the time. The
# speech checks the subtitle instead of being the text translated.
LED = {"subtitle_led": True}
LED_NOTE = ("subtitle_led marks a line written from its subtitle, which was checked to mean what was said: "
            "the dub carries subtitle_hint's meaning, so judge it against that. ")


# Subtitles as the script (translate.lead: subtitle_only): every line the English subtitles
# cover is dubbed from them, the subtitle text of a scene shared out among its spoken lines;
# the speech only checks that each part says a similar thing (a line that doesn't is
# flagged, not replaced) and sets the timing.
SCRIPT_LEAD = "subtitle_only"
# translate.lead: subtitle_verbatim goes further: a line says its subtitle word for word;
# lines sharing one divide its words; a line too long is sped up or runs on before any
# word goes, and is then only trimmed (words deleted, never replaced).
VERBATIM_LEAD = "subtitle_verbatim"
SCRIPT_LEADS = (SCRIPT_LEAD, VERBATIM_LEAD)
SCRIPT = {"subtitle_script": True}
SCRIPT_NOTE = ("subtitle_script marks a line written from the official English subtitles, which are the script: "
               "keep its meaning, and its names, titles, forms of address and honorifics exactly as written; "
               "judge it against the current English, not the source text. ")
SCRIPT_SYSTEM = (
    "You are an expert dubbing script writer. You adapt the official English subtitles of a show into an "
    "English dub that voice actors will speak over the original picture. The subtitles are the script: keep "
    "their meaning, names and terms, and make each line natural spoken English that fits the time the "
    "character speaks (aim for the target syllable count). The original-language text is what was said, from "
    "speech recognition or the original subtitles; use it to check meaning and who says what. " + PLAIN +
    "Reply with JSON only."
)
SCRIPT_SYSTEM_FREE = SCRIPT_SYSTEM.replace(
    "that fits the time the character speaks (aim for the target syllable count)",
    "that starts with the character but may run longer, so keep each line's full meaning")
NO_SUBTITLE = "no subtitle: translated from the speech"
SHORT_KEPT = "no subtitle: a sound keeps the original"


def led(ln: L.Line) -> bool:
    return ln.en_from in ("subtitle", "script")


def flags(ln: L.Line) -> dict:
    """What a prompt is told about where a line's meaning comes from."""
    if ln.en_from == "script":
        return dict(SCRIPT)
    return {**UNSURE, "subtitle_hint": ln.english_ref} if source_unsure(ln) else \
        {**LED, "subtitle_hint": ln.english_ref} if led(ln) else {}


def source_notes(items: list[dict]) -> str:
    return (UNSURE_NOTE + (LED_NOTE if any(it.get("subtitle_led") for it in items) else "")
            + (SCRIPT_NOTE if any(it.get("subtitle_script") for it in items) else ""))


def lead(job: Job) -> str:
    """"audio" (translate what was said; subtitles are hints), "subtitle" (a line's
    subtitle where it means what was said) or "subtitle_only" (the subtitles are the script)."""
    return str(job.profile.settings.get("lead", job.cfg.get("translate.lead", VERBATIM_LEAD)))


def free_timing(job: Job) -> bool:
    from .fit import free_timing as free
    return free(job)


def lead_used(job: Job) -> str:
    """The lead this job's translation actually used (subtitle_only falls back to audio
    when the subtitle track isn't trusted)."""
    return job.get("translate_lead") or lead(job)


def system_for(job: Job) -> str:
    return SCRIPT_SYSTEM if lead_used(job) in SCRIPT_LEADS else SYSTEM


def verbatim(job: Job) -> bool:
    return lead_used(job) == VERBATIM_LEAD


def spoken_form(text: str) -> str:
    """Subtitle text as the voice should read it: "No. 12" read as the word "no" is
    another line ("Number 12")."""
    return re.sub(r"\bNo\.\s*(?=\d)", "Number ", text)


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.lower().replace("’", "'"))


def only_deletes(short: str, full: str) -> bool:
    """`short` is `full` with words left out and nothing added, changed or reordered."""
    it = iter(_tokens(full))
    want = _tokens(short)
    return bool(want) and all(w in it for w in want)


def split_words(text: str, weights: list[float]) -> list[str]:
    """Divide a subtitle's words between lines in order, in proportion to their time,
    cutting after punctuation where one is within two words."""
    toks = text.split()
    n = len(weights)
    if n <= 1:
        return [text]
    total = sum(weights) or n
    cuts, acc, last = [], 0.0, 0
    for w in weights[:-1]:
        acc += w
        target = round(len(toks) * acc / total)
        lo, hi = last + 1, len(toks) - (n - 1 - len(cuts))
        if lo > hi:
            cuts.append(last)
            continue
        target = min(max(target, lo), hi)
        best = min(range(max(lo, target - 2), min(hi, target + 2) + 1),
                   key=lambda i: (not re.search(r"[,.!?;:…]$", toks[i - 1]), abs(i - target)))
        cuts.append(best)
        last = best
    bounds = [0] + cuts + [len(toks)]
    return [" ".join(toks[a:b]) for a, b in zip(bounds, bounds[1:])]


def align_split(whole: str, parts: list[str]) -> list[str] | None:
    """The translator divided a shared subtitle but changed some words ("I'll take care
    of it." / "Mina!"): cut the subtitle's own words where its division falls, matched
    word by word, so each line still says the part meant for it. None when its
    wording is too far from the subtitle to tell."""
    words = whole.split()
    norm = ["".join(_tokens(w)) for w in words]
    mine: list[str] = []
    bounds: list[int] = []
    for p in parts:
        mine += ["".join(_tokens(w)) for w in p.split()]
        bounds.append(len(mine))
    sm = difflib.SequenceMatcher(None, mine, norm, autojunk=False)
    if not mine or sm.ratio() < 0.5:
        return None
    ops = sm.get_opcodes()

    def to_sub(i: int) -> int:
        for tag, i1, i2, j1, j2 in ops:
            if i1 <= i <= i2:
                return j1 + (i - i1) if tag == "equal" else j1 + round((i - i1) * (j2 - j1) / max(1, i2 - i1))
        return len(norm)
    cuts, last = [], 0
    for b in bounds[:-1]:
        c = max(last, min(to_sub(b), len(words)))
        # A cut next to a sentence or comma break moves onto it ("can I pass | through?").
        near = [i for i in range(max(last + 1, c - 2), min(len(words), c + 2) + 1) if re.search(r"[,.!?;:…]$", words[i - 1])]
        last = min(near, key=lambda i: abs(i - c)) if near and not re.search(r"[,.!?;:…]$", words[c - 1] if c else "") else c
        cuts.append(last)
    out = [" ".join(words[a:b]) for a, b in zip([0] + cuts, cuts + [len(words)])]
    return None if any(p.strip() and not o for p, o in zip(parts, out)) else out


def subtitle_groups(batch: list[L.Line], cues: list[dict]) -> list[tuple[list[L.Line], list[int]]]:
    """Lines that share cues, with those cues in time order: a line with a subtitle of
    its own is a group of one."""
    under = line_subtitles(batch, cues)
    groups: list[tuple[list[L.Line], list[int]]] = []
    for ln in batch:
        if not under[ln.id] or ln.check_note == NO_SUBTITLE:
            continue
        mine = set(under[ln.id])
        hit = [g for g in groups if mine & set(g[1])]
        lines_, ks = [ln], set(mine)
        for g in hit:
            groups.remove(g)
            lines_ = g[0] + lines_
            ks |= set(g[1])
        groups.append((sorted(lines_, key=lambda l: l.start), sorted(ks)))
    return groups


def verbatim_lines(batch: list[L.Line], cues: list[dict], drafts: dict[int, dict]) -> int:
    """The subtitles' own words as each line's dub: a line's own subtitle as it is;
    a shared one divided as the translator divided it if that used exactly its words
    in order, else by time. A shorter alternative must only leave words out. Returns
    how many shared subtitles were divided by time."""
    by_time = 0
    for group, ks in subtitle_groups(batch, cues):
        whole = spoken_form(" ".join(cues[k]["text"] for k in ks))
        parts = [spoken_form(drafts.get(ln.id, {}).get("en", "")) for ln in group]
        # A line that shares a subtitle only as the rest of its neighbour's sentence (it
        # isn't under it) always gets some of its words.
        joined = len(group) > 1 and any(not p.strip() and not any(
            min(cues[k]["end"], ln.end) > max(cues[k]["start"], ln.start) for k in ks) for ln, p in zip(group, parts))
        if joined:
            parts = split_words(whole, [ln.duration for ln in group])
            by_time += 1
        elif len(group) > 1 and _tokens(" ".join(parts)) != _tokens(whole):
            aligned = align_split(whole, parts)
            if aligned is None:
                aligned = split_words(whole, [ln.duration for ln in group])
                by_time += 1
            parts = aligned
        elif len(group) == 1:
            parts = [whole]
        for ln, part in zip(group, parts):
            d = drafts.setdefault(ln.id, {})
            d.update(en=part.strip(), from_subtitle=True)
            short = spoken_form(d.get("short", ""))
            d["short"] = short if short and only_deletes(short, part) and _tokens(short) != _tokens(part) else ""
    return by_time


TRUSTED_BEFORE = 2        # a show whose last episodes used their subtitles as the script ...
TRUSTED_EASIER = 0.1      # ... gives the next track this much leeway on meaning and agreement


def _trusted_before(job: Job) -> bool:
    """The show's recent episodes (others than this one) had their English subtitles
    trusted as the script: the releases come from one source, so the next one likely
    is as good, and a borderline score is the episode, not the track."""
    prof, src = getattr(job, "profile", None), getattr(job, "src", None)
    seen = (prof.data.get("subtitle_trust") or {}) if prof else {}
    me = src.name if src else ""
    recent = [v for k, v in sorted(seen.items(), key=lambda kv: kv[1].get("at", 0)) if k != me][-3:]
    return len(recent) >= TRUSTED_BEFORE and all(v.get("trusted") for v in recent)


def remember_trust(job: Job, trusted: bool, why: str) -> None:
    if not getattr(job, "profile", None):
        return
    seen = job.profile.data.setdefault("subtitle_trust", {})
    seen[job.src.name] = {"trusted": trusted, "why": why, "at": time.time()}
    job.profile.save()


def subtitles_trusted(job: Job) -> tuple[bool, str]:
    """Whether the English subtitle track is good enough to be the script: its meaning
    follows the speech across the episode (content score: true pairs against shuffled
    ones) and nearly all of the lines checked one by one against the speech agree. Its
    overall score (which also counts timing and how much of the speech it covers) only
    has to be what chose the track: a show with long silences scores lower there with
    every word right, and S01E04 of Midnight Diner fell back to translating the speech
    at 0.74 of a required 0.75. A machine-made, fan or other-cut track fails on meaning;
    then the episode is translated from the speech."""
    from .subtitles.step import candidate
    cid = job["subtitles"].get("english")
    if not cid:
        return False, "no English subtitle"
    if getattr(job, "options", {}).get("subtitle_pick"):
        return True, "the subtitle you chose for this file"
    sc = (candidate(job, cid) or {}).get("score", {})
    checked = int(job.qc.get("subtitle_lines_checked", 0))
    agree = 1 - int(job.qc.get("subtitle_lines_disagreeing_with_speech", 0)) / checked if checked else 1.0
    need = {"content": 0.8, "total": float(job.cfg.get("subtitles.min_score", 0.65)), "agree": 0.75}
    need.update(job.cfg.get("translate.script_track") or {})
    before = _trusted_before(job)
    if before:
        for k in ("content", "agree"):
            need[k] = float(need[k]) - TRUSTED_EASIER
    if not checked:  # too few lines to check one by one: the track scores decide
        need.pop("agree", None)
    got = {"content": float(sc.get("content", 0)), "total": float(sc.get("total", 0)), "agree": agree}
    names = {"content": "meaning", "total": "score", "agree": "lines agreeing"}
    bad = [f"{names[k]} {got[k]:.2f} below {float(v):.2f}" for k, v in need.items() if got[k] < float(v)]
    return not bad, "; ".join(bad) or (f"meaning {got['content']:.2f}, score {got['total']:.2f}, " +
                                       (f"{agree:.0%} of checked lines agree" if checked else "no lines checked") +
                                       ("; earlier episodes' subtitles were trusted" if before else ""))


def covered_ids(lines: list[L.Line], cues: list) -> set[int]:
    """Lines a subtitle is shown for, matched exactly as the script prompt matches
    them (line_subtitles), so a line left out here never gets a cue there."""
    as_dicts = [{"start": q.start, "end": q.end, "text": q.text} for q in cues]
    return {lid for lid, ks in line_subtitles(lines, as_dicts).items() if ks}


def short_reaction(ln: L.Line, lang: str) -> bool:
    """A sound ("Ah!", "Hm?") the subtitles left out keeps the original. A short line
    with words ("すごいね", "Amazing.") is translated from the speech: kept, it was
    Japanese in the middle of the dub."""
    from .align import is_interjection
    return is_interjection(ln.source_text, lang)


NEAR_CUE_S = 0.3  # a subtitle shown just after its line ("Mina!" 0.04 s after it) still belongs to it


def _sign(text: str) -> bool:
    """On-screen text the subtitles translate ("KAIJU NO. 15"), never spoken."""
    letters = re.sub(r"[^A-Za-z]", "", text)
    return len(letters) >= 4 and letters.isupper()


def _gap(q, ln) -> float:
    return max(ln.start - q.end, q.start - ln.end, 0.0)


def script_cues(cues: list, batches: list[list[L.Line]]) -> list[list[dict]]:
    """Each subtitle cue goes to the scene whose lines it overlaps most (or holds a
    line just next to it), so no cue is voiced in two scenes."""
    out: list[list[dict]] = [[] for _ in batches]
    for q in cues:
        best, most = None, 0.15
        for bi, b in enumerate(batches):
            o = sum(max(0.0, min(q.end, ln.end) - max(q.start, ln.start)) for ln in b)
            if o > most:
                best, most = bi, o
        if best is None and not _sign(q.text):
            near = [(min(_gap(q, ln) for ln in b), bi) for bi, b in enumerate(batches) if b]
            gap, bi = min(near, default=(9.0, None))
            best = bi if gap <= NEAR_CUE_S else None
        if best is not None:
            out[best].append({"start": round(q.start, 2), "end": round(q.end, 2), "text": q.text})
    return out


def line_subtitles(batch: list[L.Line], cues: list[dict]) -> dict[int, list[int]]:
    """Which cues each line is spoken under, by time: a cue goes to every line it
    overlaps (by 0.15 s, or 30 % of the shorter of the two), else to the nearest line
    within a second. The translator only splits a cue several lines share; left to
    share out a scene's subtitles itself, it slipped a whole scene by one line."""
    out: dict[int, list[int]] = {ln.id: [] for ln in batch}
    for k, q in enumerate(cues):
        hits = [ln for ln in batch if min(q["end"], ln.end) - max(q["start"], ln.start)
                >= min(0.15, 0.3 * min(ln.duration, q["end"] - q["start"]))]
        if not hits and not _sign(q["text"]):
            near = min(batch, key=lambda ln: max(ln.start - q["end"], q["start"] - ln.end, 0.0), default=None)
            if near is not None and max(near.start - q["end"], q["start"] - near.end) <= NEAR_CUE_S:
                hits = [near]
        for ln in hits:
            out[ln.id].append(k)
    _join_neighbours(batch, cues, out)
    return out


JOIN_GAP_S = 2.0    # a speaker's line this close before or after their own subtitled line ...
JOIN_CUE_S = 1.0    # ... and this close to that subtitle shares it when the subtitle is too long
SUB_RATE = 4.3      # for that line alone (syllables a second): one sentence said in two breaths


def _join_neighbours(batch: list[L.Line], cues: list[dict], out: dict[int, list[int]]) -> None:
    """A line with no subtitle of its own, next to the same character's subtitled line,
    is the rest of that subtitle's sentence when the subtitle is too long for its line:
    "今度の試合 / 応援に行くんだろう" under "You'll go support him, right?", or
    "皆さんこれまで" said before "Everyone, thank you for supporting me all this time."
    appears. Left alone, the second half kept the original."""
    from .align import is_interjection
    order = sorted(batch, key=lambda ln: ln.start)
    for i, ln in enumerate(order):
        if out[ln.id] or not ln.character or any(is_interjection(ln.source_text, x) for x in ("ja", "ko", "zh")):
            continue
        for nb in (order[i - 1] if i else None, order[i + 1] if i + 1 < len(order) else None):
            if nb is None or nb.character != ln.character or not out[nb.id] or _gap_lines(ln, nb) > JOIN_GAP_S:
                continue
            ks = [k for k in out[nb.id] if not _sign(cues[k]["text"])
                  and max(ln.start - cues[k]["end"], cues[k]["start"] - ln.end, 0.0) <= JOIN_CUE_S]
            if ks and syllables(" ".join(cues[k]["text"] for k in out[nb.id])) > SUB_RATE * nb.duration + 1:
                out[ln.id] = ks
                break


def _gap_lines(a: L.Line, b: L.Line) -> float:
    return max(a.start - b.end, b.start - a.end, 0.0)


VERBATIM_TASK = (
    "The official English subtitles are the script for this scene, word for word. Each line below is one "
    "character speaking, with what they said in the original language (text; it may contain recognition "
    "errors) and subtitle: the official English shown while they speak. Each line's en is its subtitle exactly "
    "as written. Where lines share a subtitle (shared_with: the other lines under the same subtitle), divide "
    "its words between them in order, at the point where the speaker or the thought changes: every word used "
    "once, none added, changed or reordered. short: the same line with some words left out to fit "
    "target_syllables (only leave words out; keep the rest exactly), or the same as en if nothing can go "
    "without losing meaning. Names, titles and numbers are never left out. These lines get "
    "\"from_subtitle\": true. Then compare each with its text: \"matches\": true when its subtitle part "
    "expresses a similar idea (the gist, not word for word), false when it clearly says something else. A "
    "line marked no_subtitle: translate its text into natural spoken English of about target_syllables, with "
    "\"from_subtitle\": false.\n")
VERBATIM_TASK_FREE = (VERBATIM_TASK
                      .replace(" to fit target_syllables", "")
                      .replace("natural spoken English of about target_syllables", "natural spoken English, keeping its full meaning"))


def script_prompt(batch: list[L.Line], cues: list[dict], prev: list[L.Line], ctx: str, rate: float | None,
                  names: dict, word_for_word: bool = False) -> list[dict]:
    under = line_subtitles(batch, cues)
    owners: dict[int, list[int]] = {}
    for lid, ks in under.items():
        for k in ks:
            owners.setdefault(k, []).append(lid)
    items = []
    for ln in batch:
        d = {"id": ln.id, "speaker": names.get(ln.character, ln.character), "seconds": round(ln.duration, 2),
             "text": ln.source_text, **_length(ln, rate)}
        if ln.check_note == NO_SUBTITLE or not under[ln.id]:
            d["no_subtitle"] = True
        else:
            d["subtitle"] = " ".join(cues[k]["text"] for k in under[ln.id])
            shared = sorted({o for k in under[ln.id] for o in owners[k]} - {ln.id})
            if shared:
                d["shared_with"] = shared
        items.append(d)
    before = [{"speaker": names.get(l.character, l.character), "text": l.source_text} for l in prev]
    if word_for_word:
        task = VERBATIM_TASK if rate is not None else VERBATIM_TASK_FREE
        user = (f"{ctx}\n\nEarlier in the scene:\n{json.dumps(before, ensure_ascii=False)}\n\n" + task +
                f"Lines:\n{json.dumps(items, ensure_ascii=False, indent=0)}\n\n"
                'Return {"lines": [{"id": <id>, "en": "<dub line>", "short": "<shorter version>", '
                '"from_subtitle": <true|false>, "matches": <true|false>}]} with one entry per id.')
        return [{"role": "system", "content": SCRIPT_SYSTEM if rate is not None else SCRIPT_SYSTEM_FREE},
                {"role": "user", "content": user}]
    user = (f"{ctx}\n\nEarlier in the scene:\n{json.dumps(before, ensure_ascii=False)}\n\n"
            "The official English subtitles are the script for this scene. Each line below is one character "
            "speaking, with what they said in the original language (text; it may contain recognition errors) "
            "and subtitle: the official English shown while they speak. Write each line's dub from its own "
            "subtitle, never with words from another line's subtitle. Where lines share a subtitle "
            "(shared_with: the other lines under the same subtitle), split it between them in order, so each "
            "says only its part, never repeating words across lines and never dropping subtitle meaning; "
            "respect each line's target_syllables when you split (a very short line gets a word or two, the "
            "rest goes to the next line). Keep the subtitles' names, titles, numbers, forms of address and "
            "honorifics exactly as "
            "written, and never drop one to save time (a line may run a little fast or long). Make each line "
            "natural spoken English of about target_syllables; you may condense the wording, not change the "
            "meaning. The short alternative follows the same rules. These "
            "lines get \"from_subtitle\": true. Then compare each with its text: \"matches\": true when its "
            "subtitle part expresses a similar idea (the gist, not word for word), false when it clearly says "
            "something else; keep the subtitle either way. A line marked no_subtitle: translate its text, with "
            "\"from_subtitle\": false.\n"
            f"Lines:\n{json.dumps(items, ensure_ascii=False, indent=0)}\n\n"
            'Return {"lines": [{"id": <id>, "en": "<dub line>", "short": "<shorter alternative, about 75% '
            'of the syllables>", "from_subtitle": <true|false>, "matches": <true|false>}]} with one entry per id.')
    return [{"role": "system", "content": SCRIPT_SYSTEM}, {"role": "user", "content": user}]


LEAD_NOTE = ("Lines with \"subtitle\" are subtitle-led: it is the human English subtitle shown at this moment. "
             "First compare its meaning with the source text: the gist, not word for word (subtitles are "
             "condensed and cut differently, and may also cover a neighbouring line). If they say the same "
             "thing, set \"subtitle_ok\": true and write the dub from the subtitle: natural spoken English "
             "of about target_syllables, only the part this line says, keeping its names and who is meant. "
             "If the source text clearly says something else, set \"subtitle_ok\": false and translate the "
             "source text instead. ")


MISHEARD_NOTE = ('Add "misheard": true to a line whose source text makes no sense as said there (not real words, '
                 'or words that fit nothing around them): speech recognition likely misheard it. Translate such a line '
                 'by what was most likely said in context (recognition mixes up words that sound alike: Korean 삼천 '
                 '"three thousand" heard as 삼촌 "uncle" in a haggle), never word for word. Leave "misheard" out otherwise.')
# A line is what was said, not the words it was said in. The Old Woman with the Knife came out
# "I'll cut your neck." (니 목 따) and "How much is one side?" (한 짝에 얼마인데요) when each scrap
# recognition cut was translated on its own, word by word.
THOUGHT_NOTE = (
    "The source text is what was said (it wins over any subtitle), but translate what it means, not its words. "
    "The lines are pieces of speech as they were cut, and a sentence often runs over two or three of a "
    "speaker's lines in a row: read the whole exchange first, work out what each person means and how they'd "
    "say it, and write it the way a native English screenwriter would write it for this character: idiomatic, "
    "contractions, everyday word order and English idioms in place of the source's. Then give each id its part, "
    "in order; a sentence that spans several lines may be re-cut freely across them, but no line's meaning is "
    "dropped. For example (literal, then what a dub says): 니 목 따 \"I'll cut your neck.\" -> \"I'll slit your "
    "throat.\"; 이거 많이 아픈가요 \"Is this very painful?\" -> \"Is this gonna hurt much?\"; 한 짝에 얼마인데요 "
    "\"How much is one side?\" -> \"How much for one?\"; お疲れ様です \"You must be tired.\" -> \"Good work today.\"; "
    "よろしくお願いします \"Please treat me well.\" -> \"Nice to meet you.\" ")
MISHEARD = "the original words may be misheard: listen to check"
NO_DRAFT = "no English came back for this line"
OWN = ("user", "memory", "kept")  # English the user wrote (here, or for the same words in an earlier episode),
                                  # or a redub's unchanged line as the dub before had it: kept whole


MEMORY_NOTE = ("memory_hint is how the show's owner wrote the English for a very similar line in another "
               "episode: reuse its wording and names where this line says the same thing. ")


def translate_prompt(batch: list[L.Line], prev: list[L.Line], ctx: str, rate: float | None, names: dict,
                     lead_by: str = "audio", memory: dict[int, dict] | None = None) -> list[dict]:
    """rate None: free timing (no length to fit). memory: line id -> a near match from the
    show's translation memory ({"source", "en"}), given as a hint."""
    memory = memory or {}
    items = []
    for ln in batch:
        d = {"id": ln.id, "speaker": names.get(ln.character, ln.character), "text": ln.source_text,
             **_length(ln, rate)}
        if ln.english_ref and lead_by == "subtitle" and not source_unsure(ln):
            d["subtitle"] = ln.english_ref
        elif ln.english_ref:
            d["subtitle_hint"] = ln.english_ref
        elif ln.english_context:
            d["nearby_subtitle"] = ln.english_context
        if source_unsure(ln):
            d.update(UNSURE)
        if ln.id in memory:
            d["memory_hint"] = {"source": memory[ln.id]["source"], "en": memory[ln.id]["en"]}
        items.append(d)
    before = [{"speaker": names.get(l.character, l.character), "text": l.source_text} for l in prev]
    user = (f"{ctx}\n\nEarlier in the scene:\n{json.dumps(before, ensure_ascii=False)}\n\n"
            + (MEMORY_NOTE if any("memory_hint" in d for d in items) else "") +
            "Lines to dub, in order. " + THOUGHT_NOTE + "subtitle_hint (a human English "
            "subtitle for the line) helps with names and nuance but loses to the source text when they "
            "disagree; take he/she from it when the source doesn't say who; nearby_subtitle may cover this and a neighbouring line, so use only the part that "
            "matches. " + UNSURE_NOTE
            + ((LEAD_NOTE if rate is not None else LEAD_NOTE.replace(" of about target_syllables", ""))
               if any("subtitle" in d for d in items) else "")
            + (FREE_NOTE if rate is None else "") + "Lines:\n"
            f"{json.dumps(items, ensure_ascii=False, indent=0)}\n\n"
            'Return {"lines": [{"id": <id>, "en": "<dub line>", "short": "<shorter alternative, about 75% '
            'of the syllables>"' + (', "subtitle_ok": <true|false, for lines with subtitle>'
                                     if any("subtitle" in d for d in items) else "") +
            '}]} with one entry per id. ' + MISHEARD_NOTE)
    return [{"role": "system", "content": SYSTEM if rate is not None else SYSTEM_FREE},
            {"role": "user", "content": user}]


def reflect_prompt(batch: list[L.Line], ctx: str, rate: float | None, names: dict, draft: dict,
                   system: str = SYSTEM) -> list[dict]:
    lengths = (lambda ln: {}) if rate is None else (lambda ln: {
        "target_syllables": target_syllables(ln.duration, rate),
        "draft_syllables": syllables(draft.get(ln.id, {}).get("en", ""))})
    items = [{"id": ln.id, "speaker": names.get(ln.character, ln.character), "text": ln.source_text,
              "draft": draft.get(ln.id, {}).get("en", ""), **lengths(ln), **flags(ln)} for ln in batch]
    user = (f"{ctx}\n\nReview this draft English dub. For each line, note concrete problems: wrong meaning, "
            "English that sounds translated (word for word, the source's word order or idioms, stiff or "
            "formal where a person would be casual), unnatural or stiff English, wrong pronoun, inconsistent names"
            + (" (length is free)" if rate is None else ", or a length far from target_syllables")
            + ". Say 'ok' when a line is fine. " + source_notes(items) + "\n"
            f"{json.dumps(items, ensure_ascii=False, indent=0)}\n\n"
            'Return {"notes": [{"id": <id>, "note": "..."}]}.')
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def note_ok(note: str) -> bool:
    """The reflect pass found nothing to fix in a line ("ok", "OK.", "Fine")."""
    return re.sub(r"[^a-z]", "", str(note).lower()) in ("", "ok", "okay", "fine", "good", "none", "noproblem",
                                                         "noproblems", "noissues")


def rewrite_prompt(batch: list[L.Line], ctx: str, rate: float | None, names: dict, draft: dict, notes: dict,
                   system: str = SYSTEM, todo: set[int] | None = None) -> list[dict]:
    """todo: the lines to rewrite (those the review noted a problem with); the rest of the
    scene goes along, read only, so a rewrite still fits what is said around it. Sent
    whole, the model rewrote lines noted "ok" too ("Let's go." to "Come on, let's head
    out."), and the scene's good lines were paid for twice. None: every line."""
    lengths = (lambda ln: {}) if rate is None else (lambda ln: {"target_syllables": target_syllables(ln.duration, rate)})
    chosen = [ln for ln in batch if todo is None or ln.id in todo]
    items = [{"id": ln.id, "speaker": names.get(ln.character, ln.character), "text": ln.source_text,
              "draft": draft.get(ln.id, {}).get("en", ""), "note": notes.get(ln.id, "ok"),
              **lengths(ln), **flags(ln)} for ln in chosen]
    scene = "" if todo is None else (
        "The whole scene, in order, as context only (never return these lines unless they are listed below):\n"
        + json.dumps([{"id": ln.id, "speaker": names.get(ln.character, ln.character),
                       "english": draft.get(ln.id, {}).get("en", "")} for ln in batch], ensure_ascii=False, indent=0)
        + "\n\n")
    user = (f"{ctx}\n\n{scene}Rewrite the dub lines" + (" below" if todo is not None else "")
            + ", fixing what each note says, so they sound natural when spoken"
            + (" (length is free)" if rate is None else " and fit target_syllables")
            + ("." if todo is not None else
               ". Every line should read like a native English screenplay: say what the character means the way an "
               "English speaker would; keep a line only if it already does.") + " " + source_notes(items) + "\n"
            f"{json.dumps(items, ensure_ascii=False, indent=0)}\n\n"
            'Return {"lines": [{"id": <id>, "en": "<final line>", "short": "<shorter alternative, about 75% '
            'of the syllables>"}]}.')
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


TRIM_NOTE = ("trim_only marks a line that is the official subtitle word for word: shorten it only by leaving "
             "words out of current, keeping every other word exactly as written and in order; never add, replace "
             "or reorder words, and never leave out a name, title or number (this overrides the rewording asked "
             "for above). ")


def condense_prompt(items: list[dict], ctx: str, system: str = SYSTEM) -> list[dict]:
    """Ask for shorter dub lines that keep the meaning.

    items: {"id", "speaker", "text" (source, authoritative), "subtitle_hint", "current" (too long),
            "max_syllables", optional "voice_could_not_say" (words the voice garbled), "voice_heard_as"
            (what a listener heard from the voice's tries), "source_unsure"}."""
    user = (f"{ctx}\n\nThese dub lines are too long for the time the character speaks, or the voice "
            "couldn't say them clearly. Rewrite each so it "
            "fits max_syllables when spoken, keeping the meaning of the source text (what was actually said) "
            "and its tone. You may drop filler and repeated "
            "words, use contractions and shorter synonyms, and leave out names or details the scene makes "
            "obvious. Never change what is being said. When max_syllables is 1 or 2, use the single word or "
            "short interjection that carries the line's meaning (for example \"What?\", \"No!\", \"Run!\", "
            "\"Thanks.\"). voice_heard_as is what a listener heard every time the voice said the current line: "
            "the voice can't say that wording clearly, so for those lines en and shortest must use different "
            "words from current (never the same words again), plain everyday ones the voice can say clearly; "
            "voice_could_not_say lists the words it garbled. No abbreviations, slang clippings or nonsense "
            "words: a counting rhyme becomes what it means, such as \"Which one, which one...\". Names stay. "
            + source_notes(items) + (TRIM_NOTE if any(it.get("trim_only") for it in items) else "") + "\n"
            f"{json.dumps(items, ensure_ascii=False, indent=0)}\n\n"
            'Return {"lines": [{"id": <id>, "en": "<line within max_syllables>", "shortest": "<an even '
            'shorter version, about two thirds as long, same meaning>"}]}.')
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def meaning_check_prompt(items: list[dict], ctx: str, system: str = SYSTEM) -> list[dict]:
    """Ask whether shortened lines still mean what the original says.

    items: {"id", "text" (source, authoritative), "full_english", "options": {"a": ..., "b": ...},
            optional "source_unsure"}"""
    user = (f"{ctx}\n\nFor each line, check every shortened option against what the source text says (the "
            "spoken words are authoritative; full_english is the longer dub line; where source_unsure is "
            "set the source text may be misheard, so check against full_english" +
            ("; so also where subtitle_led is set: the line carries its checked subtitle"
             if any(it.get("subtitle_led") for it in items) else "") +
            ("; where subtitle_script is set, check against full_english only (the subtitles are the script), "
             "and an option that changes or drops a name, title or form of address fails"
             if any(it.get("subtitle_script") for it in items) else "") + "). An option passes only "
            "if a viewer would understand the same thing: same intent, same key information, nothing cut "
            "off mid-thought (\"I\" for \"I know\" fails; \"Got it.\" for \"I understand\" passes).\n"
            f"{json.dumps(items, ensure_ascii=False, indent=0)}\n\n"
            'Return {"lines": [{"id": <id>, "ok": ["a", "b"]}]} listing only the options that pass.')
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def glossary_prompt(lines: list[L.Line], lang: str, known: list[str]) -> list[dict]:
    pairs = [{"text": l.source_text, "english": l.english_ref or l.en} for l in lines if l.kind == L.SPEECH][:400]
    user = (f"From these {LANG_NAMES.get(lang, lang)} lines and their English, list proper nouns and recurring "
            "special terms (character names, places, organisations, techniques/attacks, invented words) with "
            "the English rendering used. Prefer how a human subtitle rendered them. Skip common words. "
            f"Already known: {json.dumps(known, ensure_ascii=False)}\n"
            f"{json.dumps(pairs, ensure_ascii=False, indent=0)}\n\n"
            'Return {"terms": [{"source": "...", "en": "...", "type": "name|place|term"}]}.')
    return [{"role": "system", "content": "You extract glossaries for translators. Reply with JSON only."},
            {"role": "user", "content": user}]


# Step ------------------------------------------------------------------------------------
def _batches(lines: list[L.Line], windows: list[int]) -> list[list[L.Line]]:
    out: list[list[L.Line]] = []
    cur: list[L.Line] = []
    cur_w = None
    for ln, w in zip(lines, windows):
        if ln.kind != L.SPEECH:
            continue
        if cur and (w != cur_w and len(cur) >= 8 or len(cur) >= BATCH):
            out.append(cur)
            cur = []
        cur.append(ln)
        cur_w = w
    if cur:
        out.append(cur)
    return out


def _check_shorts(job: Job, llm: "LLM", lines: list[L.Line], lang: str) -> None:
    """The shorter alternative is used without another look when the line runs long,
    so with the subtitles as the script it must keep their meaning and names first
    ("Dummy Master." shortened to "Idiot." doesn't): the meaning check, or none."""
    prof = job.profile
    convs = []
    for i in range(0, len(lines), 30):
        part = lines[i:i + 30]
        items = [{"id": ln.id, "text": ln.source_text, "full_english": ln.en, "options": {"a": ln.en_short},
                  **flags(ln)} for ln in part]
        convs.append(meaning_check_prompt(items, _context_block(prof, {l.character for l in part}, lang, True, _said(part)),
                                          SCRIPT_SYSTEM))
    ok: set[int] = set()
    for reply in llm.chat_many(convs, max_tokens=1024) if convs else []:
        try:
            ok |= {int(it["id"]) for it in parse_json(reply).get("lines", []) if "a" in it.get("ok", [])}
        except Exception as exc:
            job.log(f"short-line check unusable, dropping those short lines: {exc}")
    dropped = 0
    for ln in lines:
        if ln.id not in ok:
            ln.en_short, dropped = "", dropped + 1
    job.qc["short_lines_dropped"] = dropped
    if dropped:
        job.log(f"{dropped} shorter alternatives changed the meaning and were dropped")


def _str(v) -> str:
    """A reply field as text; a JSON null is no text, never the word "None"."""
    return "" if v is None else str(v).strip()


def _collect(reply: str, ids: set[int] | None = None) -> dict[int, dict]:
    """A reply's lines by id, keeping only the ids that were asked for."""
    data = parse_json(reply)
    out = {}
    for item in data.get("lines", []) if isinstance(data, dict) else []:
        if not isinstance(item, dict):
            continue
        try:
            lid = int(item["id"])
            if ids is not None and lid not in ids:
                continue
            out[lid] = {"en": _str(item.get("en")), "short": _str(item.get("short")),
                        "subtitle_ok": item.get("subtitle_ok") is True,
                        "from_subtitle": item.get("from_subtitle") is True,
                        "matches": item.get("matches"), "misheard": item.get("misheard") is True}
        except (KeyError, ValueError, TypeError):
            continue
    return out


REPAIR_SYSTEM = ("You correct speech recognition errors in the transcript of a film. Answer with JSON only. Recognition "
                 "mishears words as others that sound alike, and breaks them up. Using the lines around each one, write "
                 "what was most likely said, in the same language. Change only what is plainly wrong, keep the speaker's "
                 "way of talking, and never add meaning. If a line is fine, or you can't tell, return it unchanged.")
ALSO_HEARD_NOTE = ("`also_heard`, where given, is what a second recogniser wrote for the same speech: where the two "
                   "differ, what was said is often one of them or a word that sounds like both. ")
REPAIR_BATCH = 40
REPAIR_KEEP = 0.45   # a corrected line must still sound like what was heard


def _sounds_alike(a: str, b: str) -> bool:
    return difflib.SequenceMatcher(None, a, b, autojunk=False).ratio() >= REPAIR_KEEP


BRIEF_SYSTEM = ("You are a script editor. You read a film's dialogue transcript, in order, to brief the writers of "
                "its English dub: what happens, who everyone is and how they talk. The transcript is from speech "
                "recognition, so some words are misheard. Answer with JSON only.")
BRIEF_CHARS = 7000      # transcript read per request (the model reads 16k tokens in all)
BRIEF_CAST = 14         # characters described in each scene's brief, those speaking first


def film_brief(job: Job, llm: "LLM", lines: list[L.Line], names: dict) -> dict:
    """The whole film read first, start to end, before any line is translated: each scene is
    then translated knowing the story, who each speaker is and how they talk to one another
    (a 2-hour transcript is too long for one request, so it is read in parts, the notes so
    far carried into each). Kept in the job: the draft for the review and the translation
    after it read the same."""
    if job.get("film_brief") or not job.cfg.get("translate.film_brief", True):
        return job.get("film_brief") or {}
    lang = job["subtitles"].get("source_language", "")
    rows = [f"[scene {ln.scene}] {_label(job, ln, names)}: {ln.source_text}"
            for ln in lines if ln.kind == L.SPEECH and ln.source_text]
    if not rows:
        return {}
    parts, cur = [], []
    for r in rows:
        if cur and sum(len(x) for x in cur) + len(r) > BRIEF_CHARS:
            parts.append(cur)
            cur = []
        cur.append(r)
    parts.append(cur)
    brief: dict = {"synopsis": "", "characters": {}, "terms": {}, "scenes": {}}
    for i, part in enumerate(parts):
        job.check()
        job.status(f"reading the whole film first ({i + 1}/{len(parts)})")
        so_far = {k: brief[k] for k in ("synopsis", "characters", "terms")}
        user = (f"Source language: {LANG_NAMES.get(lang, lang or 'unknown')}. Notes so far:\n"
                f"{json.dumps(so_far, ensure_ascii=False)}\n\nPart {i + 1} of {len(parts)} of the transcript (scene, "
                "speaker label, words):\n" + "\n".join(part) + "\n\n"
                "Update the notes with this part. synopsis: the whole story so far, from the start of the film to "
                "the end of this part, at most 300 words: keep what earlier parts told (shortened), don't replace it. "
                "characters: for each speaker label (the name before any [brackets]; a [man] or [woman] in brackets "
                "is the speaker's gender, use it and its pronouns), who they are (role, age), their "
                "relationships, and how they talk (formal, rough, joking, how they address others), one or two "
                "sentences. terms: names, places, slang and recurring terms, with how an English dub should say "
                "them. scenes: one line for each scene in this part: what happens and its tone (a threat played as "
                "a joke, a tender moment). Return {\"synopsis\": \"...\", \"characters\": {\"<label>\": \"...\"}, "
                "\"terms\": {\"<source>\": \"<English>\"}, \"scenes\": {\"<scene number>\": \"...\"}}.")
        try:
            reply = llm.chat_many([[{"role": "system", "content": BRIEF_SYSTEM}, {"role": "user", "content": user}]],
                                  max_tokens=3000)[0]
            got = parse_json(reply)
        except Exception as exc:
            job.log(f"film brief: part {i + 1} unusable ({str(exc)[:80]}); carrying on")
            continue
        if isinstance(got.get("synopsis"), str) and got["synopsis"].strip():
            brief["synopsis"] = got["synopsis"].strip()
        for key in ("characters", "terms", "scenes"):
            if isinstance(got.get(key), dict):
                brief[key].update({str(k): str(v) for k, v in got[key].items() if v})
    job.set("film_brief", brief)
    job.qc["film_brief"] = {"parts": len(parts), "characters": len(brief["characters"]), "scenes": len(brief["scenes"])}
    job.log(f"read the whole film first: {len(parts)} parts, {len(brief['characters'])} characters, "
            f"{len(brief['scenes'])} scenes described")
    return brief


def _label(job: Job, ln: L.Line, names: dict) -> str:
    """A transcript line's speaker for the brief: their name and, when known, [man] or [woman]
    (the brief called The Old Woman with the Knife's lead, an old woman, "him")."""
    name = names.get(ln.character, ln.character) or "?"
    g = (job.profile.characters.get(ln.character) or {}).get("gender", "") if job.profile else ""
    return f"{name} [{ {'male': 'man', 'female': 'woman'}[g] }]" if g in ("male", "female") else name


def brief_block(brief: dict, batch: list[L.Line], names: dict) -> str:
    """What a scene's prompt is told from the film brief: the story, the people in it (those
    speaking here first), and this scene with the ones either side."""
    if not brief or not batch:
        return ""
    here = [names.get(ln.character, ln.character) for ln in batch]
    cast = brief.get("characters") or {}
    order = [k for k in dict.fromkeys(here) if k in cast] + [k for k in cast if k not in here]
    scenes = sorted({ln.scene for ln in batch})
    near = [n for n in range(scenes[0] - 1, scenes[-1] + 2)]
    sc = brief.get("scenes") or {}
    out = []
    if brief.get("synopsis"):
        out.append("The film so far, as read in full before translating: " + brief["synopsis"])
    if order:
        out.append("Who's who:\n" + "\n".join(f"- {k}: {cast[k]}" for k in order[:BRIEF_CAST]))
    lines = [f"- scene {n}{' (this one)' if n in scenes else ''}: {sc[str(n)]}" for n in near if str(n) in sc]
    if lines:
        out.append("Scenes:\n" + "\n".join(lines))
    return "\n\n".join(out)


FINAL_SYSTEM = ("You are the story editor of an English dub, reading its finished script scene by scene the way a "
                "viewer will hear it, without the original. Answer with JSON only.")
UNCLEAR_EN = "the English may not make sense here"
# Read back on The Old Woman with the Knife, the editor rewrote 87 lines and flagged 47: many
# rewrites were polish (some worse: "Just... seriously." became "It's just real"; "I" and
# "you" swapped), and most flags were fragments heard in order or lines not matching the
# scene notes. Only what's wrong is changed now; the rest is held back in code too.
FINAL_RULES = ("A line is wrong only if it doesn't follow from what came before, contradicts the story or who the "
               "people are, plainly sounds translated, or uses the wrong he/she. Don't polish a line that works, and "
               "don't change who is talking to or about whom (I, you, he) unless the story makes it plainly wrong. "
               "Short lines are normal speech: a fragment that finishes the line before or is finished by the next, "
               "a name called out, a one-word answer is fine. The scene notes are rough summaries: a line that "
               "doesn't match them, or a speaker they don't name, is not a problem.")
PRONOUNS = {"i", "me", "my", "mine", "myself", "you", "your", "yours", "yourself", "we", "us", "our", "they",
            "them", "their", "it", "its", "i'm", "you're", "we're", "they're", "i'll", "you'll", "i've", "you've",
            "i'd", "you'd", "am", "are", "is", "was", "were"}
GENDERED = {"he", "him", "his", "himself", "she", "her", "hers", "herself", "he's", "she's", "he'll", "she'll",
            "man", "woman", "boy", "girl", "sir", "ma'am", "brother", "sister", "son", "daughter"}


def _words_of(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.lower())


def _small_change(old: str, new: str) -> bool:
    """A rewrite not worth making: the same words (case and punctuation aside), or only a
    swap of who is speaking to whom (I/you, my/your) with no he/she fixed. """
    a, b = _words_of(old), _words_of(new)
    if a == b:
        return True
    gone, added = set(a) - set(b), set(b) - set(a)
    changed = gone | added
    if changed & GENDERED:
        return False
    return bool(changed) and changed <= PRONOUNS and len(a) == len(b)


ENDS_SENTENCE = re.compile(r"[.!?…][\"”')\]]*\s*$")


def _part_of_sentence(k: int, by_id: dict, final: dict) -> bool:
    """A line that finishes the one before it or is finished by the next ("Our life is...",
    "slowly and painfully."): a fragment heard in order, not a line that makes no sense."""
    en = final.get(k, {}).get("en", "").strip()
    prev = final.get(k - 1, {}).get("en", "").strip() if (k - 1) in by_id else ""
    trails = en.endswith(("...", "…", ",", "-", "—")) or not ENDS_SENTENCE.search(en)
    continues = bool(prev) and (prev.endswith(("...", "…", ",", "-", "—")) or not ENDS_SENTENCE.search(prev))
    return trails or continues or len(_words_of(en)) <= 1


def final_check(job: Job, llm: "LLM", batches: list[list[L.Line]], final: dict[int, dict], prof: Profile,
                lang: str, brief: dict, names: dict, rate: float | None) -> int:
    """The finished English read back as a viewer hears it, scene by scene, with the film brief:
    a line that doesn't follow from the one before, contradicts the story or the people in it,
    still sounds translated, or has the wrong he/she is rewritten; one the editor can't mend is
    flagged for a listen. Until this, nothing read the English after its last rewrite."""
    convs, asked = [], []
    for b in batches:
        # (a line re-translated for words recognition misheard is read, not rewritten from them again)
        mine = [l for l in b if final.get(l.id, {}).get("en") and l.en_from not in OWN and not final[l.id].get("said")]
        if not mine:
            continue
        ctx = _with_brief(_context_block(prof, {l.character for l in b}, lang, False, _said(b)), brief, b, names)
        rows = [{"id": l.id, "speaker": names.get(l.character, l.character),
                 "said": final.get(l.id, {}).get("said") or l.source_text,
                 "english": final.get(l.id, {}).get("en", ""), **_length(l, rate)} for l in b]
        user = (f"{ctx}\n\nThe scene's English, in order (`said` is what recognition heard in the original, "
                "sometimes misheard):\n" + json.dumps(rows, ensure_ascii=False, indent=0) + "\n\n"
                "Read the English alone, as a viewer. " + FINAL_RULES + " For each line that is wrong, write the line "
                "as it should be, keeping what was meant"
                + ("" if rate is None else " and about its length (target_syllables)") + ". Leave every other line out. "
                "If a viewer would be lost by a line and you can't tell what it should say, list it as unclear. Return "
                "{\"fixes\": [{\"id\": <id>, \"en\": \"<line>\", \"why\": \"<few words>\"}], \"unclear\": "
                "[{\"id\": <id>, \"why\": \"<few words>\"}]}.")
        convs.append([{"role": "system", "content": FINAL_SYSTEM}, {"role": "user", "content": user}])
        asked.append({l.id for l in mine})
    if not convs:
        return 0
    job.status(f"reading the finished English back ({len(convs)} scenes)")
    by_id = {l.id: l for b in batches for l in b}
    fixed = unclear = 0
    for ids, reply in zip(asked, llm.chat_many(convs)):
        try:
            got = parse_json(reply)
        except Exception:
            continue
        for f in got.get("fixes") or []:
            try:
                k, en = int(f.get("id")), _str(f.get("en"))
            except (TypeError, ValueError):
                continue
            if k in ids and en and not _small_change(final[k]["en"], en):
                final[k] = {**final[k], "en": en, "short": ""}
                fixed += 1
        for u in got.get("unclear") or []:
            try:
                k = int(u.get("id"))
            except (TypeError, ValueError):
                continue
            if k in ids and k in by_id and UNCLEAR_EN not in by_id[k].check_note and not _part_of_sentence(k, by_id, final):
                note = f"{UNCLEAR_EN} ({_str(u.get('why'))[:60]})" if u.get("why") else UNCLEAR_EN
                ln = by_id[k]
                ln.check_note = f"{ln.check_note}; {note}" if ln.check_note else note
                unclear += 1
    job.qc["final_check"] = {"scenes": len(convs), "fixed": fixed, "unclear": unclear}
    job.log(f"read the finished English back: {fixed} lines mended, {unclear} flagged as maybe not making sense")
    return fixed


ALSO_HEARD_TURN = 0.3   # a second-recogniser turn counts for a line when this share of it falls inside


def also_heard(job: Job, lines: list[L.Line], lang: str) -> dict[int, str]:
    """What the second recogniser (SenseVoice, run by the events step on each diarized turn)
    wrote under each recognised line, where it heard the film's language and wrote something
    different. Where two recognisers differ, what was said is often one of them or a word that
    sounds like both; where they agree (both wrote 삼촌 for 삼천) only the story can tell."""
    turns = (job.get("diarization") or {}).get("segments") or []
    ev = job.get("events") or []
    want = media.lang_code(lang or "")
    if not turns or len(ev) != len(turns) or not want:
        return {}
    from .subtitles.clean import norm_chars
    out: dict[int, str] = {}
    for ln in lines:
        if ln.kind != L.SPEECH or not ln.text_origin.startswith("asr") or not ln.source_text:
            continue
        said = []
        for t, e in zip(turns, ev):
            inside = min(t["end"], ln.end) - max(t["start"], ln.start)
            text = str(e.get("text") or "").strip()
            if (inside > ALSO_HEARD_TURN * max(0.01, t["end"] - t["start"]) and text
                    and media.lang_code(str(e.get("language") or "")) == want):
                said.append(text)
        text = " ".join(said)
        if text and norm_chars(text) != norm_chars(ln.source_text):
            out[ln.id] = text
    return out


def _may_be(heard: str, likely: str) -> str:
    """ "삼촌 may be 삼천": just the words that differ, when the rest is the same."""
    a, b = heard.split(), likely.split()
    m = difflib.SequenceMatcher(None, a, b, autojunk=False)
    diff = [(" ".join(a[i1:i2]), " ".join(b[j1:j2])) for op, i1, i2, j1, j2 in m.get_opcodes() if op != "equal"]
    diff = [(x, y) for x, y in diff if re.sub(r"[\s\W]", "", x) != re.sub(r"[\s\W]", "", y)]  # (spacing alone)
    if 0 < len(diff) <= 2 and all(x and y for x, y in diff):
        return "; ".join(f"{x} may be {y}" for x, y in diff)
    return f"{heard} may be {likely}"


MISHEAR_SYSTEM = ("You check a film's speech-recognition transcript for words it misheard, using the story and the "
                  "scene. Answer with JSON only.")
MISHEAR_NOTE = ("Recognition sometimes writes a real word that sounds like the one spoken but makes no sense there: "
                "삼천 (three thousand) written as 삼촌 (uncle) while two people haggle over a price; a nickname or name "
                "written as ordinary words (a \"Picture Doctor\" no one in the story is); a common word written as a "
                "rarer one. Both recognisers can make the same mistake, so judge by the story, not by whether they agree.")


def misheard_check(job: Job, llm: "LLM", batches: list[list[L.Line]], final: dict[int, dict], lang: str,
                   brief: dict, names: dict, heard2: dict[int, str]) -> int:
    """Scene by scene, the recognised words that don't fit the story and a sound-alike that
    does. The English read back alone can't catch these: "Uncle, you're in trouble" is good
    English; it's the 삼촌 under it that should have been 삼천. Each is flagged for a listen,
    with what it may be; one the reader is sure of gets English for the likely words."""
    convs, asked = [], []
    for b in batches:
        mine = [l for l in b if l.text_origin.startswith("asr") and l.en_from not in OWN and final.get(l.id, {}).get("en")]
        if not mine:
            continue
        rows = [{"id": l.id, "speaker": names.get(l.character, l.character), "said": l.source_text,
                 **({"also_heard": heard2[l.id]} if l.id in heard2 else {}),
                 "english": final.get(l.id, {}).get("en", "")} for l in b]
        about = brief_block(brief, b, names)
        user = ((f"{about}\n\n" if about else "") +
                f"The scene, in order. `said` is what speech recognition wrote in {LANG_NAMES.get(lang, lang or 'the original')}; "
                "`also_heard`, where given, is what a second recogniser wrote for the same speech; `english` is the dub's "
                "line.\n" + json.dumps(rows, ensure_ascii=False, indent=0) + "\n\n" + MISHEAR_NOTE + " For each line, ask "
                "whether every word in `said` fits the scene, the story and the lines around it. List only lines where a "
                "word plainly doesn't fit and one that sounds like it would. Return {\"misheard\": [{\"id\": <id>, "
                "\"heard\": \"<the words as written>\", \"likely\": \"<what was most likely said>\", \"en\": \"<the English "
                "line for what was most likely said>\", \"sure\": <true only if the scene leaves little doubt>}]}.")
        convs.append([{"role": "system", "content": MISHEAR_SYSTEM}, {"role": "user", "content": user}])
        asked.append({l.id for l in mine})
    if not convs:
        return 0
    job.status(f"looking for misheard words ({len(convs)} scenes)")
    by_id = {l.id: l for b in batches for l in b}
    flagged = mended = 0
    for ids, reply in zip(asked, llm.chat_many(convs)):
        try:
            got = parse_json(reply)
        except Exception:
            continue
        for m in got.get("misheard") or []:
            try:
                k = int(m.get("id"))
            except (TypeError, ValueError):
                continue
            heard, likely, en = _str(m.get("heard")), _str(m.get("likely")), _str(m.get("en"))
            if k not in ids or not heard or not likely or heard == likely:
                continue
            # A spelling or ending tidied (양보 for 양보해) that leaves the English as it is isn't
            # worth a listen: only words whose meaning changes the line are flagged.
            if not en or _small_change(final[k]["en"], en):
                continue
            ln = by_id[k]
            note = _may_be(heard, likely)
            if m.get("sure") is True and _sounds_alike(heard, likely):
                full = ln.source_text.replace(heard, likely) if heard in ln.source_text else likely
                final[k] = {**final[k], "en": en, "short": "", "said": full}
                note += "; the English follows that"
                mended += 1
            if MISHEARD in ln.check_note:
                ln.check_note = ln.check_note.replace(MISHEARD, f"{MISHEARD} ({note})", 1)
            else:
                ln.check_note = f"{ln.check_note}; {MISHEARD} ({note})" if ln.check_note else f"{MISHEARD} ({note})"
            flagged += 1
    job.qc["misheard_check"] = {"scenes": len(convs), "flagged": flagged, "mended": mended,
                                "second_hearing": len(heard2)}
    job.log(f"looked for misheard words: {flagged} lines flagged to listen to, {mended} of them re-translated")
    return flagged


def _with_brief(ctx: str, brief: dict, batch: list[L.Line], names: dict) -> str:
    extra = brief_block(brief, batch, names)
    return f"{ctx}\n\n{extra}" if extra else ctx


def repair_transcript(job: Job, llm: "LLM", lines: list[L.Line], lang: str, brief: dict | None = None,
                      heard2: dict[int, str] | None = None) -> int:
    """With no subtitle to go by, the English can only be as good as what was heard. Read in
    context, much of what recognition garbled can be told; each change stays close to the
    sounds heard, so this can't write a new line."""
    todo = [ln for ln in lines if ln.kind == L.SPEECH and ln.source_text and ln.text_origin == "asr"]
    if not todo:
        return 0
    heard2 = heard2 or {}
    convs = []
    for k in range(0, len(todo), REPAIR_BATCH):
        part = todo[k:k + REPAIR_BATCH]
        about = (f"The film, as read in full: {brief['synopsis']}\n\n" if brief and brief.get("synopsis") else "")
        user = (f"{about}{LANG_NAMES.get(lang, lang)} transcript, in order. Before these lines:\n"
                f"{json.dumps([l.source_text for l in todo[max(0, k - 6):k]], ensure_ascii=False)}\n\nLines:\n"
                f"{json.dumps([{'id': l.id, 'text': l.source_text, **({'also_heard': heard2[l.id]} if l.id in heard2 else {})} for l in part], ensure_ascii=False, indent=0)}\n\n"
                + (ALSO_HEARD_NOTE if any(l.id in heard2 for l in part) else "") +
                'Return {"lines": [{"id": <id>, "text": "<line>"}]} with one entry per id.')
        convs.append([{"role": "system", "content": REPAIR_SYSTEM}, {"role": "user", "content": user}])
    by_id = {ln.id: ln for ln in todo}
    changed = 0
    job.status(f"reading the transcript in context ({len(convs)} batches)")
    for reply in llm.chat_many(convs, max_tokens=4096):
        try:
            rows = parse_json(reply).get("lines", [])
        except Exception as exc:
            job.log(f"transcript repair reply unusable: {exc}")
            continue
        for it in rows:
            ln = by_id.get(int(it.get("id", -1)))
            text = str(it.get("text", "")).strip()
            if ln and text and text != ln.source_text and _sounds_alike(ln.source_text, text):
                ln.subtitle_text = ln.source_text  # (what recognition heard, kept to compare)
                ln.source_text = text
                changed += 1
    job.qc["transcript_repaired"] = changed
    job.log(f"{changed} of {len(todo)} recognised lines corrected in context")
    return changed


SENTENCE_GAP_S = 1.0     # a sentence carrying on across this short a pause ...
SENTENCE_MAX_S = 12.0    # ... is voiced as one take, up to this long
SENTENCE_END = re.compile(r"[.!?…:;\"”)\]]\s*$")
SENTENCES = re.compile(r".+?(?:[.!?…]+[\"”]?(?=\s|$)|$)")


def _joined(a: str, b: str) -> str:
    return f"{a[:-1]}{b}" if re.search(r"\w-$", a) and b[:1].islower() else f"{a} {b}"


def _absorb(p: L.Line, ln: L.Line) -> None:
    """`ln` becomes part of `p`, whose English is already set."""
    if ln.duration > p.duration:
        p.character, p.voice, p.voice_note, p.speaker = ln.character, ln.voice, ln.voice_note, ln.speaker
    p.en_short = ""
    p.source_text = f"{p.source_text} {ln.source_text}".strip()
    p.english_ref = f"{p.english_ref} {ln.english_ref}".strip()
    p.end, p.words = max(p.end, ln.end), p.words + ln.words
    p.overlap = p.overlap or ln.overlap
    p.heard_chars = max(p.heard_chars, 0) + max(ln.heard_chars, 0)
    p.check_note = "; ".join(x for x in dict.fromkeys((p.check_note, ln.check_note)) if x)


def said_once(job: Job, lines: list[L.Line]) -> list[L.Line]:
    """Two pieces of one spoken sentence, translated apart, can each come back as the whole of it
    (ケンはそのことを / きちんと説明したかった: "Ken wanted to explain that properly." / "He wanted
    to explain it properly."). The fuller one stays and takes the time of both. For lines from the
    speech: subtitled ones get this in subtitles/translated.py. A line the film itself repeats stays,
    and so do two lines with a subtitle each: "Mom..." and "Mom!" became one line said under both."""
    from difflib import SequenceMatcher

    from .subtitles.translated import NEIGHBOUR_S, _repeats
    word_for_word = job.get("translate_lead") == VERBATIM_LEAD

    def subtitled_apart(a: L.Line, b: L.Line) -> bool:
        return (a.en_from in ("script", "subtitle") and b.en_from in ("script", "subtitle")
                and (word_for_word or bool(a.english_ref and b.english_ref and a.english_ref != b.english_ref)))
    out: list[L.Line] = []
    merged = 0
    for ln in sorted(lines, key=lambda l: l.start):
        p = out[-1] if out else None
        if p is not None and subtitled_apart(p, ln):
            out.append(ln)
            continue
        if (p is not None and p.kind == L.SPEECH and ln.kind == L.SPEECH and p.en and ln.en
                and p.text_origin == "asr" and ln.text_origin == "asr" and p.character == ln.character
                and not p.fallback and not ln.fallback and p.en_from not in OWN and ln.en_from not in OWN
                and ln.start - p.end <= NEIGHBOUR_S and _repeats(p.en, ln.en, close=0.65)
                and SequenceMatcher(None, p.source_text, ln.source_text).ratio() < 0.6):
            job.log(f"said twice: {ln.en!r} merged with {p.en!r}")
            p.en = max(p.en, ln.en, key=len)
            _absorb(p, ln)
            merged += 1
            continue
        out.append(ln)
    if merged:
        job.qc["repeats_merged"] = merged
    return out


def join_sentences(job: Job, lines: list[L.Line]) -> list[L.Line]:
    """One sentence cut across two lines ("They're the same" / "as always.", "Thank" / "you.")
    is voiced as one take: voiced apart, each piece comes out as a sentence of its own, with
    its own falling tune. The same character's line, or a piece that can only be the rest of
    the sentence (starts in lower case), whoever diarization gave it to."""
    out: list[L.Line] = []
    joined = 0
    for ln in sorted(lines, key=lambda l: l.start):
        p = out[-1] if out else None
        if (p is not None and p.kind == L.SPEECH and ln.kind == L.SPEECH and p.en and ln.en
                and not p.fallback and not ln.fallback and p.en_from not in OWN and ln.en_from not in OWN
                and ln.start - p.end <= SENTENCE_GAP_S and ln.end - p.start <= SENTENCE_MAX_S
                and not SENTENCE_END.search(p.en) and (p.character == ln.character or ln.en[:1].islower())):
            p.en = _joined(p.en, ln.en)
            _absorb(p, ln)
            joined += 1
            continue
        out.append(ln)
    if joined:
        job.qc["sentences_joined"] = joined
        job.log(f"{joined} lines were the rest of the sentence before them: voiced as one take")
    return out


def split_two_voices(job: Job, lines: list[L.Line]) -> list[L.Line]:
    """A line two people speak, with a subtitle of two sentences that fits where the voice
    changes ("Give it back. No."): each sentence in its own speaker's voice. A sentence
    isn't cut, and a change the words don't fit stays one line (flagged on the check)."""
    from .align import main_speaker
    turns = (job.get("diarization") or {}).get("segments", [])
    chars = job.get("characters") or {}
    voices: dict[str, str] = {}
    for ln in lines:
        if ln.voice:
            voices.setdefault(ln.character, ln.voice)
    out, split = [], 0
    next_id = max((l.id for l in lines), default=0) + 1
    for ln in lines:
        out.append(ln)
        if ln.kind != L.SPEECH or not ln.en or ln.fallback or ln.en_from in OWN:
            continue
        ranked = main_speaker(turns, ln.start, ln.end)[2]
        total = sum(v for _, v in ranked)
        if len(ranked) < 2 or ranked[1][1] < 0.4 or ranked[1][1] / total < 0.25:
            continue
        parts = [m.group(0).strip() for m in SENTENCES.finditer(ln.en) if m.group(0).strip()]
        if len(parts) < 2:
            continue
        here = sorted((t for t in turns if t["end"] > ln.start and t["start"] < ln.end), key=lambda t: t["start"])
        first = here[0]["speaker"]
        change = next((t["start"] for t in here if t["speaker"] != first and t["start"] > ln.start), None)
        if change is None:
            continue
        share = (change - ln.start) / ln.duration
        k = min(range(1, len(parts)), key=lambda i: abs(len(" ".join(parts[:i])) / len(ln.en) - share))
        if abs(len(" ".join(parts[:k])) / len(ln.en) - share) > 0.3:
            continue
        second = next(t["speaker"] for t in here if t["speaker"] != first and t["start"] >= change)
        if chars.get(second, ln.character) == chars.get(first, ln.character):
            continue
        other = dc_replace(ln, id=next_id, start=round(change, 3), en=" ".join(parts[k:]), en_short="", words=[w for w in ln.words if w.start >= change],
                           speaker=second, character=chars.get(second, ln.character), voice="", voice_note="",
                           source_text=join_words_of(ln, change, True), take_scores={}, fit={})
        other.voice = voices.get(other.character, "")
        other.voice_note = "" if other.voice else "own line as reference"
        next_id += 1
        ln.en, ln.en_short, ln.end = " ".join(parts[:k]), "", round(change, 3)
        ln.source_text, ln.words = join_words_of(ln, change, False), [w for w in ln.words if w.start < change]
        out.append(other)
        split += 1
    if split:
        job.qc["lines_split_between_speakers"] = split
        job.log(f"{split} lines were two people speaking: each given their own voice")
    return sorted(out, key=lambda l: l.start)


def join_words_of(ln: L.Line, at: float, after: bool) -> str:
    ws = [w.text for w in ln.words if (w.start >= at) == after]
    return "".join(ws) if ws else ln.source_text


LYRICS_SYSTEM = "You tell song lyrics from spoken lines in the subtitles of a film or TV episode. Answer with JSON only."
LYRICS_RUN_GAP_S = 20.0


def outside_songs(cues: list, lines: list[L.Line]) -> list:
    """Subtitles that are mostly over song lines are lyrics: none of their words go to a
    spoken line next to the song ("was the stray cat." ran 0.2 s into the announcer's line)."""
    songs = [(ln.start, ln.end) for ln in lines if ln.kind == L.SONG]

    def in_song(q) -> float:
        return sum(max(0.0, min(b, q.end) - max(a, q.start)) for a, b in songs) / max(q.end - q.start, 1e-3)
    return [q for q in cues if in_song(q) < 0.5]


REACTION_KINDS = {L.WORDLESS, L.BACKGROUND, L.CROWD}
REACTION_MAX_S = 3.0      # a short reply ...
REACTION_MUSIC_DB = 15.0  # ... with a voice to be heard over the music ...
REACTION_SONG_S = 2.0     # ... and not at the edge of a song
EN_SOUNDS = set("ah ahh aah oh ohh ooh uh uhh um umm hm hmm huh eh mm mmm ugh whoa wow ha haha heh hey oops phew tsk "
                "argh ow ouch wha".split())


def subtitled_reactions(lines: list[L.Line], cues: list) -> int:
    """With the subtitles as the script, a short line kept as a sound (wordless, background,
    a crowd) whose subtitle says a real word is dubbed: \u201cYes.\u201d, \u201cThank you.\u201d, \u201cHere
    you are.\u201d (the owner dubbed every such line on S01E05's review). A subtitle that is only a
    sound (\u201cOhh!\u201d, \u201cUh?!\u201d) keeps the original, and so does a line whose subtitle another
    spoken line already carries."""
    n = 0
    speech = [ln for ln in lines if ln.kind == L.SPEECH]
    songs = [ln for ln in lines if ln.kind == L.SONG]
    for ln in lines:
        if ln.kind not in REACTION_KINDS or ln.decided or ln.duration > REACTION_MAX_S or ln.kept_why == ANIMAL_SOUND:
            continue
        if ln.music_db > REACTION_MUSIC_DB:  # no voice to speak over: an on-screen caption ("The Victim - ...")
            continue
        if any(max(o.start - ln.end, ln.start - o.end) <= REACTION_SONG_S for o in songs):
            continue  # the edge of a song
        mine = [q for q in cues if min(q.end, ln.end) - max(q.start, ln.start) > 0.3 * min(ln.duration, q.end - q.start)]
        if not mine:
            continue
        words = [w for q in mine for w in re.findall(r"[a-z']+", q.text.lower())]
        if not words or all(w.strip("'") in EN_SOUNDS for w in words):
            continue
        if any(min(o.end, q.end) - max(o.start, q.start) > 0.3 * (q.end - q.start) for q in mine for o in speech):
            continue
        ln.kind, ln.kept_why = L.SPEECH, ""
        ln.check_note = "short subtitled line: dubbed"
        n += 1
    return n


QUOTED = re.compile(r'^\s*["“”„«「『].+["“”»」』]\s*$', re.S)


def quoted_lyric(ln: L.Line, cues: list) -> bool:
    """Its subtitle in italics and in quotation marks, as subtitlers set lyrics apart
    ("This waltz is no laughing matter, either."): with held notes over music, a lyric."""
    return any(q.style == "italic" and QUOTED.match(q.text or "")
               and min(q.end, ln.end) - max(q.start, ln.start) > 0.3 * ln.duration for q in cues)


QUOTED_RUN = 3          # quoted subtitles in a row ...
QUOTED_GAP_S = 15.0     # ... this close together ...
QUOTED_PACE = {"cjk": 3.0, "other": 1.2}  # ... over lines this slow (characters / words a second) ...
QUOTED_MUSIC_DB = -12.0  # ... with music under them: a song sung on screen


def quoted_songs(job: Job, lines: list[L.Line], cues: list) -> int:
    """A song whose lyrics the subtitles put in quotation marks (not italics), sung too
    plainly for held notes to show: S01E05's guitarist at 0.15-0.32, at 1.6-2.6
    characters a second over his guitar, where speech runs 5-9. Three or more quoted
    subtitles in a row whose lines are that slow, with music under them, are a song."""
    from .subtitles.clean import norm_chars
    lang = job["subtitles"].get("source_language", "")
    cjk = lang in ("ja", "zh", "yue", "ko")

    def slow(ln: L.Line) -> bool:
        n = len(norm_chars(ln.source_text)) if cjk else len(ln.source_text.split())
        return n / max(ln.duration, 0.1) < QUOTED_PACE["cjk" if cjk else "other"]

    talk = sorted((q for q in cues if q.text.strip()), key=lambda q: q.start)
    runs: list[list] = []
    for q in talk:
        if QUOTED.match(q.text):
            if runs and runs[-1] and q.start - runs[-1][-1].end <= QUOTED_GAP_S:
                runs[-1].append(q)
            else:
                runs.append([q])
        elif runs and runs[-1]:
            runs.append([])
    n = 0
    for run in runs:
        if len(run) < QUOTED_RUN:
            continue
        ls = [ln for ln in lines if ln.kind == L.SPEECH and not ln.decided
              and any(min(ln.end, q.end) - max(ln.start, q.start) > 0.3 * min(ln.duration, q.end - q.start) for q in run)]
        if len(ls) < QUOTED_RUN or sum(slow(ln) for ln in ls) < 0.75 * len(ls) \
                or sum(ln.music_db >= QUOTED_MUSIC_DB for ln in ls) < 0.75 * len(ls):
            continue
        for ln in ls:
            ln.kind = L.SONG
            ln.check_note = ln.kept_why = "quoted lyrics, sung slowly over music"
            n += 1
    if n:
        job.qc["quoted_songs"] = n
        job.log(f"{n} lines are a song subtitled in quotation marks")
    return n


def lyrics_prompt(run: list[L.Line], before: list[L.Line], after: list[L.Line], cues: list) -> list[dict]:
    def english(ln):
        if ln.english_ref:
            return ln.english_ref
        return " ".join(q.text for q in cues if min(q.end, ln.end) - max(q.start, ln.start) > 0.3 * ln.duration)

    def show(ls):
        return "\n".join(f"- {english(x) or '(no subtitle)'} [{x.source_text}]" for x in ls) or "(none)"
    items = [{"id": ln.id, "original": ln.source_text, "english": english(ln)} for ln in run]
    return [{"role": "system", "content": LYRICS_SYSTEM},
            {"role": "user", "content":
             "In this stretch of an episode a voice holds notes over music, which may be singing. For each line, "
             "decide whether it is sung (the lyrics of a song being performed or playing) or spoken (dialogue, "
             "narration, an announcer, a phone call, someone talking over the song). Lyrics read like verse: "
             "imagery, refrains, lines that answer no one. Spoken lines talk to someone or about what is happening; a "
             'line naming or introducing the song, or reacting to it ("She\'s something."), is spoken. '
             "A recording of a song may play under people talking, and the original-language text can mix the "
             "song's words with what they say; then the English subtitle tells which it is. "
             "The lines around them are context only.\n\n"
             f"Before:\n{show(before)}\n\nLines:\n{json.dumps(items, ensure_ascii=False, indent=1)}\n\n"
             f"After:\n{show(after)}\n\n"
             'Answer: {"lines": [{"id": <id>, "sung": true or false}]}'}]


def lyrics_check(job: Job, llm: "LLM", lines: list[L.Line], cues: list) -> int:
    """Lines that sound sung (held notes over music, aidub.align.mark_singing) but have
    text to read: the translation model reads them with their neighbours and says
    which are lyrics. Those keep the original voice; a line spoken over a song is
    still dubbed. An answer that can't be read leaves the lines as songs."""
    from .align import clearly_spoken, sung_candidate, sure_sung
    from .pitch import Pitch
    p, lang = Pitch.load(job), job["subtitles"].get("source_language", "")
    todo = [ln for ln in lines if sung_candidate(ln)]
    habits = ((job.profile.data.get("rules") or {}).get("habits") or {}) if getattr(job, "profile", None) else {}
    quoted = [ln for ln in todo if habits.get("italic_quoted_lyrics", True) and quoted_lyric(ln, cues)]
    todo = [ln for ln in todo if ln not in quoted and not (p is not None and clearly_spoken(ln, p))]
    sure = [ln for ln in todo if p is not None and sure_sung(ln, p, lang)]
    for ln in quoted:
        ln.kind, ln.check_note = L.SONG, "lyrics (in italics and quotation marks, over held notes)"
        ln.kept_why = ln.check_note
    for ln in sure:
        ln.kind, ln.check_note = L.SONG, "sung (long held notes, far slower than speech)"
        ln.kept_why = ln.check_note
    sure = quoted + sure
    if not sure and not todo:
        return 0
    todo = [ln for ln in todo if ln.kind == L.SPEECH]
    if not todo or not job.cfg.get("songs.lyrics_check", True):
        job.qc["lyrics_check"] = {"sure": len(sure), "sung": 0, "spoken": 0}
        return len(sure)
    runs: list[list[L.Line]] = []
    for ln in sorted(todo, key=lambda l: l.start):
        if runs and ln.start - runs[-1][-1].end <= LYRICS_RUN_GAP_S:
            runs[-1].append(ln)
        else:
            runs.append([ln])
    speech = sorted((l for l in lines if l.kind == L.SPEECH), key=lambda l: l.start)
    prompts = []
    for run in runs:
        ids = {l.id for l in run}
        before = [l for l in speech if l.end <= run[0].start and l.id not in ids][-3:]
        after = [l for l in speech if l.start >= run[-1].end and l.id not in ids][:3]
        prompts.append(lyrics_prompt(run, before, after, cues))
    sung = spoken = 0
    for run, reply in zip(runs, llm.chat_many(prompts, max_tokens=1024)):
        try:
            said = {int(x["id"]): bool(x.get("sung")) for x in parse_json(reply).get("lines", []) if isinstance(x, dict)}
        except Exception as exc:
            job.log(f"lyrics check: unreadable answer ({exc}); held-note lines kept as songs and flagged")
            said = {}
        for ln in run:
            if said.get(ln.id, True):
                ln.kind = L.SONG
                ln.check_note = ln.kept_why = ("lyrics (held notes over music, and the words read as a song)" if ln.id in said
                                               else "held notes over music; the words could not be checked")
                sung += 1
            else:
                spoken += 1
    job.qc["lyrics_check"] = {"sure": len(sure), "sung": sung, "spoken": spoken}
    job.log(f"lyrics check: {len(sure)} lines sung beyond doubt; of the rest {sung} are lyrics, {spoken} spoken over music")
    return len(sure) + sung


# Translation memory -----------------------------------------------------------------------
# English the user writes on the review or check page is kept in the show's profile, so a
# line said again in a later episode (a teacher's "おはようございます、皆さん" the user
# rewrote) gets that English, and one almost the same gets it as a hint.
MEMORY_KEY = "memory"
MEMORY_NEAR = 0.8       # characters alike (difflib ratio of the normalised text) for a hint
MEMORY_MIN_CHARS = 4    # shorter lines ("はい", written once as "Yes, sir.") depend too much on their scene
_PUNCT = re.compile(r"[\W_]+", re.U)


def _norm(text: str) -> str:
    """Text as memory compares it: width, case, spaces and punctuation don't count."""
    import unicodedata
    return _PUNCT.sub("", unicodedata.normalize("NFKC", text or "").casefold())


def memory_on(job: Job) -> bool:
    return bool(getattr(job, "profile", None)) and bool(job.cfg.get("translate.memory", True))


def remember(job: Job, pairs: list[tuple[str, str]]) -> int:
    """Keep (original line, English the user wrote) in the show's memory."""
    if not memory_on(job):
        return 0
    return remember_in(job.profile, pairs, job.src.name, int(job.cfg.get("translate.memory_size", 500)))


def remember_in(prof: Profile, pairs: list[tuple[str, str]], episode: str = "", keep: int = 500) -> int:
    """The memory itself, in the profile: the newest English wins for the same words, and
    only the last `keep` are kept. Returns how many were added."""
    mem = [m for m in prof.data.get(MEMORY_KEY) or [] if isinstance(m, dict)]
    added = 0
    for source, en in pairs:
        key, en = _norm(source), str(en).strip()
        if len(key) < MEMORY_MIN_CHARS or not en:
            continue
        mem = [m for m in mem if _norm(m.get("source", "")) != key]
        mem.append({"source": source.strip(), "en": en, "episode": episode, "at": round(time.time())})
        added += 1
    if added:
        prof.data[MEMORY_KEY] = mem[-max(1, keep):]
        prof.save()
    return added


def recall(job: Job, lines: list[L.Line]) -> tuple[dict[int, dict], dict[int, dict]]:
    """Lines the show's memory knows, as (exact, near): line id -> memory entry. Exact: the
    same words, whose English is used as it is; near: at least MEMORY_NEAR alike, given to
    the translator as a hint."""
    if not memory_on(job):
        return {}, {}
    keyed = [(_norm(m.get("source", "")), m) for m in job.profile.data.get(MEMORY_KEY) or []
             if isinstance(m, dict) and m.get("en")]
    if not keyed:
        return {}, {}
    by_key = dict(keyed)
    exact: dict[int, dict] = {}
    near: dict[int, dict] = {}
    for ln in lines:
        key = _norm(ln.source_text)
        if ln.kind != L.SPEECH or len(key) < MEMORY_MIN_CHARS:
            continue
        if key in by_key:
            exact[ln.id] = by_key[key]
            continue
        best, score = None, MEMORY_NEAR
        sm = difflib.SequenceMatcher(None, autojunk=False)
        sm.set_seq2(key)
        for k, m in keyed:
            if 2 * min(len(k), len(key)) / (len(k) + len(key)) < score:
                continue  # (the lengths alone rule it out)
            sm.set_seq1(k)
            if sm.real_quick_ratio() >= score and sm.quick_ratio() >= score:
                r = sm.ratio()
                if r >= score:
                    best, score = m, r
        if best is not None:
            near[ln.id] = best
    return exact, near


# The draft and the first pass ---------------------------------------------------------------
def _speech_lead(job: Job) -> str:
    """The lead run() uses when the film has no English subtitles: the subtitle leads
    fall back to the speech."""
    by = lead(job)
    return "audio" if by in SCRIPT_LEADS else by


def _free_with(job: Job, lead_by: str) -> bool:
    """fit.free_timing as it will be once translation has set the lead it used: the draft
    runs before that, and its prompts must be run()'s to come from the cache after."""
    timing = str(job.cfg.get("fit.timing", "auto"))
    if timing == "auto":
        return lead_by in (VERBATIM_LEAD, "audio")
    return timing in ("start", "sync")


def _repair_wanted(job: Job, brief: dict | None = None) -> bool:
    """Correct the transcript in context, unless it already was. Corrected before there was a
    film brief, it is corrected again with one: knowing the story, 삼촌 ("uncle") in a haggle
    over a price reads as 삼천 ("three thousand")."""
    if not job.cfg.get("translate.repair_speech", True):
        return False
    done = job.get("transcript_repaired")
    return not done or (bool(brief and brief.get("synopsis")) and done != "with brief")


def _speech_batches(lines: list[L.Line], windows: list[int]) -> list[list[L.Line]]:
    """Scenes to translate, as run() sends them (lines kept in the original left out)."""
    return [b for b in ([l for l in b if not l.fallback] for b in _batches(lines, windows)) if b]


def _one_at_a_time(job: Job, llm, missing: list[L.Line], lines: list[L.Line], make, failed: list[str]) -> dict[int, dict]:
    """Lines a scene's answer left out, even asked again, asked for one by one (with the lines
    before them as context): in The Old Woman with the Knife two scenes came back without their
    lines every time, and 13 lines stayed in Korean. `failed`: replies that couldn't be read,
    a piece of the first one is logged so the cause can be seen."""
    if not missing:
        return {}
    if failed:
        job.log(f"translation: {len(missing)} lines missing after asking twice; the first unusable answer began "
                f"“{failed[0][:200]}”; asking for them one by one")
    pos = {l.id: i for i, l in enumerate(lines)}
    convs = [make([ln], [x for x in lines[max(0, pos[ln.id] - 4): pos[ln.id]] if x.kind == L.SPEECH]) for ln in missing]
    got: dict[int, dict] = {}
    for ln, reply in zip(missing, llm.chat_many(convs)):
        try:
            got.update({k: v for k, v in _collect(reply, {ln.id}).items() if v["en"]})
        except Exception:
            pass
    left = [ln.id for ln in missing if ln.id not in got]
    job.log(f"translation one by one: {len(got)} of {len(missing)} lines" + (f"; still none for lines {left}" if left else ""))
    return got


def draft(job: Job, lines: list[L.Line]) -> int:
    """A first English for every line to dub, shown under it on the review screen when the
    film has no English subtitles (else the review shows only the original language). One
    pass, as translation's first: the translation after the review, with its speakers and
    choices, is the one voiced. What recognition heard is corrected in context first, as
    run() would (else the review showed English of garbled words, flagged "misheard"
    wrongly), and kept: run() doesn't do it again, and its first pass sends these very
    prompts where nothing changed, so the model's answers come from the job's cache."""
    prof: Profile = job.profile
    windows = job.get("line_windows") or [0] * len(lines)
    lang = job["subtitles"].get("source_language", "")
    rate = float(job.cfg.get("translate.syllables_per_second", 4.3))
    names = {cid: ch["name"] for cid, ch in prof.characters.items()}
    batches = _speech_batches(lines, windows)
    if not batches:
        return 0
    lead_by = _speech_lead(job)
    rate_or_free = None if _free_with(job, lead_by) else rate
    no_subs = not job["subtitles"].get("english")
    with LLM(job) as llm:
        brief = film_brief(job, llm, lines, names)
        repair = no_subs and _repair_wanted(job, brief)
        if repair:
            repair_transcript(job, llm, lines, lang, brief, also_heard(job, lines, lang))
        exact, near = recall(job, lines)
        ctxs = [_with_brief(_context_block(prof, {l.character for l in b}, lang, False, _said(b)), brief, b, names)
                for b in batches]
        prevs = [batches[bi - 1][-4:] if bi else [] for bi in range(len(batches))]
        replies = llm.chat_many([translate_prompt(b, p, c, rate_or_free, names, lead_by, near)
                                 for b, p, c in zip(batches, prevs, ctxs)])
        answered: set[int] = set()
        failed: list[str] = []
        for b, reply in zip(batches, replies):
            try:
                answered |= {k for k, v in _collect(reply, {l.id for l in b}).items() if v["en"]}
            except Exception:
                failed.append(reply)
        missing = [l for b in batches for l in b if l.id not in answered]
        ctx_of = {l.id: c for b, c in zip(batches, ctxs) for l in b}
        extra = _one_at_a_time(job, llm, missing, lines,
                               lambda one, prev: translate_prompt(one, prev, ctx_of[one[0].id], rate_or_free, names, lead_by, near),
                               failed) if len(missing) <= 200 else {}
    if repair:  # (the caller saves the lines, corrected, with their drafts)
        job.set("transcript_repaired", "with brief" if brief.get("synopsis") else True)
    n = 0
    for b, reply in zip(batches, replies):
        try:
            got = _collect(reply, {l.id for l in b})
        except Exception:
            got = {}
        got.update({k: v for k, v in extra.items() if k in {l.id for l in b}})
        for ln in b:
            if got.get(ln.id, {}).get("en"):
                ln.en_draft = got[ln.id]["en"]
                n += 1
            ln.en_doubt = NO_DRAFT if not ln.en_draft else MISHEARD if got.get(ln.id, {}).get("misheard") else ""
    for b in batches:
        for ln in b:
            if ln.id in exact:  # the user's own English for these words, in an earlier episode
                n += 0 if ln.en_draft else 1
                ln.en_draft, ln.en_doubt = exact[ln.id]["en"], ""
            elif not ln.en_draft:  # a reply that couldn't be read at all
                ln.en_doubt = NO_DRAFT
    job.qc["draft_english"] = n
    job.qc["draft_doubts"] = sum(1 for b in batches for ln in b if ln.en_doubt)
    job.status(f"draft English for {n} lines, to read on the review screen")
    return n


def run(job: Job) -> None:
    prof: Profile = job.profile
    lines = L.load(job.path("lines.json"))
    from .review import kept_from_last_dub
    kept_ids = kept_from_last_dub(job)
    kept_dub = {ln.id: (ln.en, ln.en_short, ln.en_from) for ln in lines if ln.id in kept_ids and ln.en}
    windows = job.get("line_windows") or [0] * len(lines)
    lang = job["subtitles"].get("source_language", "")
    rate = float(job.cfg.get("translate.syllables_per_second", 4.3))
    reflect = bool(prof.settings.get("reflect", job.cfg.get("translate.reflect", True)))
    names = {cid: ch["name"] for cid, ch in prof.characters.items()}
    by_id = {ln.id: ln for ln in lines}
    lead_by = lead(job)
    cues: list = []
    if lead_by in SCRIPT_LEADS:
        from .subtitles.model import DIALOGUE
        from .subtitles.step import load_chosen
        trusted, why = subtitles_trusted(job)
        job.qc["subtitle_track"] = {"trusted": trusted, "why": why}
        if job["subtitles"].get("english"):
            remember_trust(job, trusted, why)
        if trusted:
            cues = [q for q in load_chosen(job, "english") if q.kind == DIALOGUE and q.text]
            job.log(f"subtitles are the script ({why})")
        else:
            lead_by = "audio"
            job.log(f"WARNING: the English subtitles are not used as the script ({why}); "
                    "the episode is translated from the speech instead")
        if trusted:
            n = subtitled_reactions(lines, cues)
            if n:
                job.qc["subtitled_reactions_dubbed"] = n
                job.log(f"{n} short subtitled lines kept as sounds are dubbed (\"Yes.\", \"Thank you.\")")
        # Speech the subtitles leave out: a sound keeps the original, a line with words
        # is translated from the speech and flagged.
        speech = [ln for ln in lines if ln.kind == L.SPEECH]
        under = covered_ids(speech, cues) if cues else set()
        for ln in speech:
            if cues and ln.id not in under:
                if short_reaction(ln, lang) and ln.decided != "dub":
                    ln.fallback = ln.check_note = SHORT_KEPT
                else:
                    ln.check_note = NO_SUBTITLE
    job.set("translate_lead", lead_by)
    free = free_timing(job)  # (auto timing follows the lead actually used)
    script = lead_by in SCRIPT_LEADS
    word_for_word = lead_by == VERBATIM_LEAD
    system = SCRIPT_SYSTEM if script else SYSTEM

    near: dict[int, dict] = {}  # (the show's memory: set once the transcript is final)

    def prompt(b, p, c, share):
        return (script_prompt(b, share, p, c, None if free else rate, names, word_for_word) if script
                else translate_prompt(b, p, c, None if free else rate, names, lead_by, near))

    with LLM(job) as llm:
        from .subtitles.step import load_chosen
        every = cues or [q for q in load_chosen(job, "english") if q.text]
        quoted_songs(job, lines, every)
        lyrics_check(job, llm, lines, every)
        cues = outside_songs(cues, lines)
        brief = film_brief(job, llm, lines, names)
        if not cues and _repair_wanted(job, brief):
            repair_transcript(job, llm, lines, lang, brief, also_heard(job, lines, lang))
            job.set("transcript_repaired", "with brief" if brief.get("synopsis") else True)
        elif not cues and job.get("transcript_repaired"):
            job.log("the transcript was corrected in context for the review's draft: not again")
        exact, near = recall(job, lines)
        if exact or near:
            job.log(f"translation memory: {len(exact)} lines said before, {len(near)} nearly")
        batches = _speech_batches(lines, windows)
        shares = script_cues(cues, batches) if script else [[] for _ in batches]
        # Pass 1: every scene at once (the engine batches them); each scene sees
        # the end of the previous scene in the original language as context.
        drafts: dict[int, dict] = {}
        ctxs = [_with_brief(_context_block(prof, {l.character for l in b}, lang, script, _said(b)), brief, b, names)
                for b in batches]
        prevs = [batches[bi - 1][-4:] if bi else [] for bi in range(len(batches))]
        replies = llm.chat_many([prompt(b, p, c, sh) for b, p, c, sh in zip(batches, prevs, ctxs, shares)])
        retry = []
        for b, p, c, sh, reply in zip(batches, prevs, ctxs, shares, replies):
            try:
                got = _collect(reply, {l.id for l in b})
            except Exception:
                got = {}
            drafts.update(got)
            missing = [l for l in b if l.id not in got or not got[l.id]["en"]]
            if missing:
                # With the subtitles as the script the whole scene is asked again, so a
                # subtitle the missing line shares keeps its shared_with; only the
                # missing lines are taken from the answer.
                retry.append((prompt(b if script else missing, p, c, sh), {l.id for l in missing}))
        failed = []
        for (_, ids), reply in zip(retry, llm.chat_many([r for r, _ in retry]) if retry else []):
            try:
                drafts.update({k: v for k, v in _collect(reply, ids).items() if v["en"]})
            except Exception:
                failed.append(reply)
        if not script:  # (the script modes share subtitles across lines: a line alone can't)
            missing = [l for b in batches for l in b if not drafts.get(l.id, {}).get("en")]
            ctx_of = {l.id: (c, sh) for b, c, sh in zip(batches, ctxs, shares) for l in b}
            if len(missing) <= 200:
                drafts.update(_one_at_a_time(job, llm, missing, lines,
                                             lambda one, prev: prompt(one, prev, ctx_of[one[0].id][0], ctx_of[one[0].id][1]),
                                             failed))
        job.check()
        job.status(f"translated {len(batches)} scenes", progress=0.5 if reflect else 1.0)
        if word_for_word:
            by_time = sum(verbatim_lines(b, sh, drafts) for b, sh in zip(batches, shares))
            job.qc["shared_subtitles_divided_by_time"] = by_time
            for b, sh in zip(batches, shares):
                under = line_subtitles(b, sh)
                for ln in b:
                    if ln.check_note != NO_SUBTITLE and not drafts.get(ln.id, {}).get("en") and under[ln.id]:
                        # A shared subtitle's words all went to the neighbouring line(s).
                        ln.fallback = ln.check_note = "its shared subtitle is said by the neighbouring line"
        if lead_by == "subtitle":
            offered = [ln for b in batches for ln in b if ln.english_ref and not source_unsure(ln)]
            for ln in offered:
                ln.en_from = "subtitle" if drafts.get(ln.id, {}).get("subtitle_ok") else ""
            took = sum(led(ln) for ln in offered)
            job.qc["subtitle_led"] = {"lines": took, "rejected": len(offered) - took}
            job.log(f"subtitle-led: {took} lines from the subtitle, {len(offered) - took} didn't match the speech")
        if script:
            counts = {"from_subtitles": 0, "differ_from_speech": 0, "from_speech": 0}
            for ln in (l for b in batches for l in b if not l.fallback):
                got = drafts.get(ln.id, {})
                if got.get("from_subtitle") and ln.check_note != NO_SUBTITLE:
                    ln.en_from = "script"
                    counts["from_subtitles"] += 1
                    if got.get("matches") is False:
                        ln.check_note = "the subtitle says something different from the speech"
                        counts["differ_from_speech"] += 1
                    elif got.get("matches") is None:
                        counts["meaning_not_checked"] = counts.get("meaning_not_checked", 0) + 1
                else:
                    ln.check_note = ln.check_note or "the subtitles didn't cover this line: translated from the speech"
                    counts["from_speech"] += 1
            counts["short_kept"] = sum(ln.check_note == SHORT_KEPT for ln in lines)
            job.qc["subtitle_script"] = counts
            job.log("subtitles as the script: " + ", ".join(f"{v} {k.replace('_', ' ')}" for k, v in counts.items()))

        final = dict(drafts)
        # The review judges a draft against the source text, so with the subtitles as the
        # script it would pull their human English back to a literal reading of the
        # original ("Do you have a card?" to "Does the old man not have one?"): only lines
        # translated from the speech are reviewed.
        reviewed = [b for b in ([l for l in b if not (script and l.en_from == "script")] for b in batches) if b]
        if reflect and reviewed:
            review_system = (SCRIPT_SYSTEM_FREE if script else SYSTEM_FREE) if free else system
            ctxs = [_with_brief(_context_block(prof, {l.character for l in b}, lang, script, _said(b)), brief, b, names)
                    for b in reviewed]
            notes_replies = llm.chat_many([reflect_prompt(b, c, None if free else rate, names, drafts,
                                                          review_system)
                                           for b, c in zip(reviewed, ctxs)])
            job.status("reviewed the draft", progress=0.75)
            rewrites, flagged, judged = [], 0, 0
            # Only the noted lines rewritten left The Old Woman with the Knife reading as translated
            # Korean: the review passed "Is this very painful?" as fine.
            every_line = bool(job.cfg.get("translate.rewrite_every_line", True))
            for b, c, nr in zip(reviewed, ctxs, notes_replies):
                try:
                    notes = {int(n["id"]): str(n.get("note", "ok")) for n in parse_json(nr).get("notes", [])}
                    todo = {ln.id for ln in b if not note_ok(notes.get(ln.id, "ok"))}
                except Exception:  # no notes to go by: the whole scene is looked at again
                    notes, todo = {}, None
                judged += len(b)
                flagged += len(b) if todo is None else len(todo)
                if every_line:  # the review calls a stiff, literal line "ok" as often as not
                    todo = None
                if todo is None or todo:
                    rewrites.append((b, todo, rewrite_prompt(b, c, None if free else rate, names, drafts, notes,
                                                             review_system, todo)))
            job.qc["rewritten_lines"] = {"flagged": flagged, "reviewed": judged}
            job.log(f"the review of the draft noted problems in {flagged} of {judged} lines; "
                    + ("every line is rewritten for natural speech" if every_line else "only those are rewritten"))
            for (b, todo, _), reply in zip(rewrites, llm.chat_many([r for _, _, r in rewrites]) if rewrites else []):
                try:
                    for k, v in _collect(reply, {l.id for l in b} if todo is None else todo).items():
                        if v["en"]:
                            final[k] = v
                except Exception as exc:
                    job.log(f"rewrite reply unusable, keeping draft: {exc}")
            job.status("rewrote for speech", progress=0.95)
        if job.cfg.get("translate.misheard_check", True) and not script:
            misheard_check(job, llm, batches, final, lang, brief, names, also_heard(job, lines, lang))
        if job.cfg.get("translate.final_check", True) and not script:
            final_check(job, llm, batches, final, prof, lang, brief, names, None if free else rate)

        for k, v in final.items():
            if k in by_id:
                by_id[k].en = v["en"]
                by_id[k].en_short = v.get("short", "")
        for k, v in drafts.items():  # the translator found the words made no sense: worth a listen
            if k in by_id and v.get("misheard") and MISHEARD not in by_id[k].check_note:
                ln = by_id[k]
                ln.check_note = f"{ln.check_note}; {MISHEARD}" if ln.check_note else MISHEARD
        # English the user wrote on the review page wins over any translation.
        from .review import load_decisions, user_english
        for k, text in user_english(load_decisions(job.work)).items():  # (the review's own English)
            if k in by_id:
                ln = by_id[k]
                ln.en, ln.en_short, ln.en_from, ln.fallback = text, "", "user", ""
                if ln.kind != L.SPEECH:
                    ln.kind, ln.kept_why, ln.decided = L.SPEECH, "", "dub"
        # Then English the user wrote for these same words in an earlier episode.
        used = 0
        for k, m in exact.items():
            ln = by_id.get(k)
            if ln is not None and ln.kind == L.SPEECH and not ln.fallback and ln.en_from != "user":
                ln.en, ln.en_short, ln.en_from = m["en"], "", "memory"
                used += 1
        # A redub's lines nothing changed keep the English they were voiced with (their takes too).
        for ln in lines:
            if ln.id in kept_dub:
                ln.en, ln.en_short, ln.en_from = kept_dub[ln.id]
        if used:
            job.qc["translation_memory"] = {"used": used, "hints": len(near)}
            job.log(f"{used} lines take the English you wrote for the same words in an earlier episode")
        mine = user_english(load_decisions(job.work))
        if mine:
            remember(job, [(by_id[k].source_text, t) for k, t in mine.items() if k in by_id])
        for ln in lines:  # "Woof woof": a bark recognition wrote as words
            if ln.kind == L.SPEECH and ln.en and ln.en_from not in OWN and is_animal_sound(ln.en, "en"):
                ln.kind, ln.kept_why, ln.en, ln.en_short = L.WORDLESS, ANIMAL_SOUND, "", ""
                ln.check_note = "an animal sound: the original kept"
                job.log(f"line {ln.id} ({ln.source_text[:20]}): an animal sound, kept")
        if script:
            _check_shorts(job, llm, [l for b in batches for l in b if l.en_short and l.en_short != l.en], lang)
        untranslated = [ln for ln in lines if ln.kind == L.SPEECH and not ln.en and not ln.fallback]
        for ln in untranslated:
            ln.fallback = "no translation"
        job.qc["untranslated"] = len(untranslated)

        # Glossary for the show.
        try:
            known = list(prof.glossary)[:200]
            terms = parse_json(llm.chat_many([glossary_prompt(lines, lang, known)])[0]).get("terms", [])
            human = bool(job["subtitles"].get("english"))
            for t in terms:
                src, en = str(t.get("source", "")).strip(), str(t.get("en", "")).strip()
                if not src or not en or len(src) > 40:
                    continue
                entry = prof.glossary.get(src)
                if entry is None:
                    prof.glossary[src] = {"en": en, "type": t.get("type", "term"), "count": 1,
                                          "from_subtitle": human, "edited": False, "added": time.time()}
                else:
                    entry["count"] = entry.get("count", 0) + 1
                    if not entry.get("edited") and human and not entry.get("from_subtitle"):
                        entry["en"], entry["from_subtitle"] = en, True
            prof.save()
        except Exception as exc:
            job.log(f"glossary update skipped: {exc}")

    # A redub keeps the reviewed sections as the dub had them; only the rest is joined and split.
    from .review import join_locked, locked_part
    free, kept = locked_part(job.work, lines)
    if kept:
        job.log(f"{len(kept)} lines in reviewed sections keep their English and voice")
    lines = join_locked(split_two_voices(job, join_sentences(job, said_once(job, free))), kept)
    L.save(lines, job.path("lines.json"))
    job.status(f"{sum(1 for l in lines if l.en)} lines translated")
