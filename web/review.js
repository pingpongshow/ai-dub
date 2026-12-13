"use strict";
// Review screen: watch an episode, see what keeps the original and who speaks each
// line, and change it before the job translates and voices anything.

const RV_COLORS = ["#7d9bff", "#f0a35e", "#5fb3d9", "#e889b5", "#7fc8a9", "#c49bff", "#d9b44a", "#ff8a7a", "#62c3c3", "#b9a17a"];
const RV_KINDS = { song: "Song", opening: "Opening", ending: "Ending", credits: "Credits", ignore: "Don't dub" };
const RV_LANES = [["", 18], ["Voices", 46], ["Keep original", 26], ["Subtitles", 22], ["Speakers", 22], ["Your marks", 24]];
// A finished dub adds what came out of each line: dubbed, one word unclear, left in Japanese, kept.
function rvLanes() { return RV && RV.data && RV.data.redub ? [...RV_LANES, ["Dub result", 22]] : RV_LANES; }
const RV_OUTCOME = { dubbed: "Dubbed", unclear: "Dubbed, one word may be unclear", japanese: "Left in the original", kept: "Kept the original",
  removed: "Removed: nobody speaks here" };
const RV_REMOVED = "removed by you";  // aidub.review.REMOVED
// "Left in Korean" for a Korean film (it once said Japanese for every film).
function rvOutcomeLabel(o) { return o === "japanese" ? `Left in ${rvLangName()}` : RV_OUTCOME[o] || ""; }
// A line the dub left in the original that has words to it (kept as background talk, a crowd,
// a sound, or one you took out): English typed for it dubs it.
// A line on the Redo list to be silent ("remove") or left in the original ("keep"): not voiced.
function rvOff(r) { return !!(r && (r.remove || r.keep)); }
function rvOffWords(r) { return r.remove ? "✕ Removed on Redo: nobody speaks here" : `Left in ${rvLangName()} on Redo`; }
function rvKeptWords(l) { return !!(RV.data.redub && l.kind !== "speech" && l.kind !== "english" && (l.source || "").trim()); }
const RV_GAP = 6;
const RV_KEPT_WHY = { wordless: "No words to dub", background: "Voice is under the music and effects", crowd: "Several people at once", english: "Already in English", song: "Song" };
const RV_SONG_KINDS = new Set(["song", "opening", "ending"]);
const RV_SONG_GAP_S = 8;  // lyric subtitles this close together are one section
let RV = null;

const rvClone = (o) => JSON.parse(JSON.stringify(o));
function fmtT(t, tenths = true) {
  t = Math.max(0, t || 0);
  const m = Math.floor(t / 60), s = t - m * 60;
  return `${m}:${tenths ? s.toFixed(1).padStart(4, "0") : String(Math.floor(s)).padStart(2, "0")}`;
}
function parseT(s) {
  const m = String(s).trim().match(/^(?:(\d+):)?(\d+(?:\.\d+)?)$/);
  return m ? Number(m[1] || 0) * 60 + Number(m[2]) : null;
}
const rvCss = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const overlap = (a0, a1, b0, b1) => Math.max(0, Math.min(a1, b1) - Math.max(a0, b0));

// Model ---------------------------------------------------------------------------------------
function rvSpeaker(cid) { return RV.data.speakers.find((s) => s.id === cid); }
function rvColor(cid) {
  const i = RV.data.speakers.findIndex((s) => s.id === cid);
  return i < 0 ? "#9aa3b2" : RV_COLORS[i % RV_COLORS.length];
}
function lineWho(ln) {
  const d = RV.dec.lines[String(ln.id)];
  return d ? d.character : ln.character;
}
function whoLabel(cid) {
  if (cid === "own") return "Its own voice";
  if (cid && cid.startsWith("new:")) return `${cid.slice(4)} (new)`;
  const s = rvSpeaker(cid);
  return s ? s.name : cid || "nobody";
}
function linesIn(a, b) {
  return RV.data.lines.filter((l) => overlap(l.start, l.end, a, b) > 0.3 * Math.min(l.end - l.start, b - a));
}
function regionsNow() {
  const byId = new Map(RV.dec.regions.map((r) => [r.id, r]));
  const out = [];
  for (const r of RV.data.regions) {
    const o = byId.get(r.id);
    out.push(o ? { ...r, ...o, source: "ai", edited: o.start !== r.start || o.end !== r.end } : { ...r, action: "keep" });
  }
  for (const r of RV.dec.regions) if (r.source === "user") out.push(r);
  return out.sort((a, b) => a.start - b.start);
}
function regionAt(t, user) {
  return regionsNow().find((r) => (user ? r.source === "user" : r.source !== "user") && t >= r.start && t <= r.end);
}
function flaggedLine(id) { return RV.data.flags.some((f) => f.lines.includes(id) && f.kind === "lyrics"); }
function cueState(q) {
  // A finished dub shows what came out: a line meant to be dubbed that stayed in Japanese.
  if (RV.data.redub && linesIn(q.start, q.end).some((l) => l.kind === "speech" && l.fallback)) return ["look", `Left in ${rvLangName()}`];
  const d = RV.dec.cues[q.key];
  if (d) return d === "keep" ? ["mine", "Keep (you)"] : ["mine", "Dub (you)"];
  if (q.kind === "sign") return ["sign", "Sign"];
  if (q.kind === "hi") return ["sign", "Sound"];
  const kept = regionsNow().find((r) => overlap(r.start, r.end, q.start, q.end) > 0.5 * (q.end - q.start));
  if (kept) return kept.action === "dub" ? ["dub", "Dub (you)"] : ["keep", RV_KINDS[kept.kind] || "Song"];
  if (q.kind === "song") return ["keep", "Song"];
  const ls = linesIn(q.start, q.end);
  if (ls.some((l) => flaggedLine(l.id))) return ["look", "Check"];
  if (ls.some((l) => l.kind === "song")) return ["keep", "Song"];
  if (ls.some((l) => l.kind === "speech")) return ["dub", "Dub"];
  return ["plain", ls.length && !ls.every((l) => l.missing) ? "Kept" : "No line"];
}
// Everything that stays in the original, as the Kept tab lists it: regions, subtitles you kept,
// subtitles with no line under them, and lines Ai Dub leaves alone or couldn't dub.
function rvKeptItems() {
  const d = RV.data, regs = regionsNow();
  const keeps = regs.filter((r) => r.action === "keep");
  const dubs = [...regs.filter((r) => r.action === "dub"), ...RV.dec.regions.filter((r) => r.source === "hidden")];
  const over = (x, list) => list.some((r) => overlap(x.start, x.end, r.start, r.end) >= 0.5 * (x.end - x.start));
  const marked = (ln, action) => d.cues.some((q) => RV.dec.cues[q.key] === action && overlap(ln.start, ln.end, q.start, q.end) >= 0.3 * (ln.end - ln.start));
  const items = keeps.map((r) => ({ type: "region", start: r.start, r }));
  for (const q of d.cues) {
    if (q.kind === "sign" || q.kind === "hi" || over(q, keeps)) continue;
    const mine = RV.dec.cues[q.key];
    if (mine === "keep") items.push({ type: "cue", start: q.start, end: q.end, id: q.key, title: "Kept by you", cls: "mine", text: q.text });
    else if (!mine && !over(q, dubs) && !linesIn(q.start, q.end).length) {
      items.push({ type: "cue", start: q.start, end: q.end, id: q.key, title: q.kind === "song" ? "Lyric subtitle" : "Subtitle with no line", cls: "plain",
        why: q.kind === "song" ? "Subtitled as a song; no voice was found under it" : "No voice was found under this subtitle", text: q.text });
    }
  }
  for (const ln of d.lines) {
    if (over(ln, keeps) || marked(ln, "keep")) continue;
    const text = ln.english || ln.source;
    if (ln.kind === "speech") {
      if (ln.fallback) items.push({ type: "line", start: ln.start, end: ln.end, id: ln.id, title: RV_OUTCOME.japanese, cls: "look", why: ln.fallback, text });
    } else if (ln.kind === "english" || !(over(ln, dubs) || marked(ln, "dub"))) {
      items.push({ type: "line", start: ln.start, end: ln.end, id: ln.id, title: RV_KEPT_WHY[ln.kind] || "Kept", cls: "keep", why: ln.kept_why, text });
    }
  }
  return items.sort((a, b) => a.start - b.start);
}
// The sections tagged as songs: regions, plus runs of lyric subtitles with no region around them.
function rvSongSections() {
  const regs = regionsNow();
  const out = regs.filter((r) => RV_SONG_KINDS.has(r.kind)).map((r) => ({ start: r.start, end: r.end, r }));
  let run = null;
  for (const q of RV.data.cues) {
    if (q.kind !== "song" || regs.some((r) => overlap(r.start, r.end, q.start, q.end) > 0) || linesIn(q.start, q.end).some((l) => l.kind === "speech")) continue;
    if (run && q.start - run.end <= RV_SONG_GAP_S) { run.end = q.end; }
    else { run = { start: q.start, end: q.end, key: q.key }; out.push(run); }
  }
  return out.sort((a, b) => a.start - b.start);
}
function rvSpanText(a, b) {
  const qs = RV.data.cues.filter((q) => q.kind !== "sign" && q.kind !== "hi" && overlap(q.start, q.end, a, b) > 0).map((q) => q.text);
  const t = (qs.length ? qs : linesIn(a, b).map((l) => l.source)).filter(Boolean).join(" · ");
  return t.length > 140 ? `${t.slice(0, 140)}…` : t;
}
function cueLine(q) { return linesIn(q.start, q.end).find((l) => l.kind === "speech" || l.kind === "song"); }
function setDirty() {
  RV.dirty = true;
  const s = $("#rvSave");
  if (s) s.textContent = "Save";
  rvAutosaveSoon();
}
// Your choices are saved in the background a moment after each change, so leaving the page
// (or the browser closing) doesn't lose them. Save still saves at once.
const RV_AUTOSAVE_MS = 2500;
function rvAutosaveSoon() {
  if (!RV || !RV.data || !RV.data.editable) return;
  clearTimeout(RV.autoTimer);
  RV.autoTimer = setTimeout(rvAutosave, RV_AUTOSAVE_MS);
}
async function rvAutosave() {
  if (!RV || !RV.dirty || !RV.data.editable || RV.autoBusy) return;
  RV.autoBusy = true;
  const id = RV.id, sent = JSON.stringify(decisionsOut());
  try {
    await api(`/jobs/${id}/review`, { method: "PUT", body: JSON.parse(sent) });
    if (RV && RV.id === id && JSON.stringify(decisionsOut()) === sent) {  // nothing changed meanwhile
      RV.dirty = false;
      const s = $("#rvSave");
      if (s) s.textContent = "Saved";
    }
  } catch (e) { /* Save shows the error; the next change tries again */ }
  finally { if (RV) RV.autoBusy = false; }
}
function rvFlushSave() {
  if (RV && RV.redoSaved) redoSend(RV, true);
  // Leaving the page: whatever isn't saved yet goes now, even as the page closes.
  if (!RV || !RV.dirty || !RV.data || !RV.data.editable) return;
  clearTimeout(RV.autoTimer);
  try {
    fetch(`/api/jobs/${RV.id}/review`, { method: "PUT", keepalive: true, headers: { "Content-Type": "application/json" },
      body: JSON.stringify(decisionsOut()) });
    RV.dirty = false;
  } catch (e) { /* the browser refused: the leave warning still shows */ }
}
window.addEventListener("hashchange", (ev) => { if (String(ev.oldURL || "").includes("#review/")) rvFlushSave(); });
window.addEventListener("pagehide", rvFlushSave);
// Reviewed sections -----------------------------------------------------------------------------
// A stretch you marked reviewed is locked: nothing in it can be changed here, its lines aren't
// voiced again, and a redub keeps them as the dub has them. Saved at once, not with Save.
function rvLockAt(t) { return RV.locks.find((x) => t >= x.start && t <= x.end) || null; }
function rvLineLocked(l) { return !!rvLockAt((l.start + l.end) / 2); }
function rvSpanLocked(a, b) { return RV.locks.find((x) => overlap(a, b, x.start, x.end) > Math.min(0.5 * (b - a), 0.5)) || null; }
function rvGuard(a, b) {
  if (!rvSpanLocked(a, b)) return false;
  toast("🔒 This part is marked reviewed. Unlock it to change it.");
  return true;
}
// The stretches not marked reviewed: the gaps between reviewed parts.
function rvOpenParts() {
  const out = [], d = RV.data.duration;
  let t = 0;
  for (const x of RV.locks.slice().sort((p, q) => p.start - q.start)) { if (x.start > t + 0.05) out.push([t, x.start]); t = Math.max(t, x.end); }
  if (d > t + 0.05) out.push([t, d]);
  return out;
}
function rvMergeLocks(list) {
  const out = [];
  for (const x of list.slice().sort((p, q) => p.start - q.start)) {
    const last = out[out.length - 1];
    if (last && x.start <= last.end + 0.3) { last.end = Math.max(last.end, x.end); last.at = Math.min(last.at, x.at); }
    else out.push({ ...x });
  }
  return out;
}
// The stretch you have been watching without jumping away: playing on, skipping a little ahead
// or going back within it keeps it; a jump anywhere else starts a new one. So after skipping
// part of the film, "Reviewed to here" locks only what you watched, and the parts you skipped
// stay open: several reviewed parts with gaps between them.
const WATCH_SKIP_S = 15;
function rvWatch(t) {
  const w = RV.watched;
  if (!w) {
    const ends = RV.locks.filter((x) => x.end <= t).map((x) => x.end);
    RV.watched = [ends.length ? Math.max(...ends) : 0, t];
  } else if (t >= w[0] - 1 && t <= w[1] + WATCH_SKIP_S) w[1] = Math.max(w[1], t);
  else RV.watched = [t, t];
}
// What "Reviewed to here" would lock: from where you started watching (or where the last
// reviewed part ends, if later, or the start you set) to the playhead, finishing the line
// that's playing rather than cutting through it.
function rvLockRange() {
  const t = rvNow();
  if (rvLockAt(t)) return null;
  const inLine = (u) => RV.data.lines.find((l) => (l.kind === "speech" || l.kind === "song") && u > l.start && u < l.end);
  const ends = RV.locks.filter((x) => x.end <= t).map((x) => x.end);
  const from = Math.max(ends.length ? Math.max(...ends) : 0, RV.watched && RV.watched[0] <= t ? RV.watched[0] : 0);
  let a = RV.lockFrom != null && RV.lockFrom < t ? RV.lockFrom : from;
  let b = t;
  const lb = inLine(b), la = a > 0 && !ends.includes(a) ? inLine(a) : null;
  if (lb) b = lb.end + 0.05;
  if (la) a = la.start - 0.05;
  a = Math.max(0, +a.toFixed(2)); b = Math.min(RV.data.duration, +b.toFixed(2));
  return b - a >= 0.5 ? [a, b] : null;
}
function rvLockButton() {
  const b = $("#rvLock");
  if (!b) return;
  const here = rvLockAt(rvNow()), r = here ? null : rvLockRange();
  b.textContent = here ? "🔒 Reviewed here" : r ? `✓ Reviewed ${fmtT(r[0], false)} → here` : "✓ Reviewed to here";
  b.disabled = !r;
  const un = $("#rvLockUndo");
  if (un) { const u = RV.lockUndo[RV.lockUndo.length - 1]; un.disabled = !u; un.title = u ? `Open ${fmtT(u.start, false)}–${fmtT(u.end, false)} again: undo the last part you marked reviewed (X)` : "Undo the last part you marked reviewed (X)"; }
  const f = $("#rvLockFrom");
  if (f) f.classList.toggle("on", RV.lockFrom != null);
}
async function rvSaveLocks(locks, msg) {
  try {
    const r = await api(`/jobs/${RV.id}/review/locked`, { method: "PUT", body: { locked: locks } });
    RV.locks = r.locked;
    if (msg) toast(msg);
  } catch (e) { toast(e.message); }
  rvList(); rvInspector(); rvDraw(); rvLockButton();
}
async function rvLockHere() {
  if (!RV.data.editable) return toast(RV_READONLY);
  const r = rvLockRange();
  if (!r) return toast(rvLockAt(rvNow()) ? "This part is already marked reviewed" : "Play a little further first");
  const [a, b] = r;
  const mid = (l) => (l.start + l.end) / 2;
  const redo = Object.keys(RV.redo).filter((id) => { const l = RV.data.lines.find((x) => x.id === Number(id)); return l && mid(l) >= a && mid(l) <= b; });
  if (redo.length && !confirm(`${redo.length} line${redo.length === 1 ? " in this part is" : "s in this part are"} on the Redo list. Mark it reviewed anyway? `
    + "They come off the list and keep the voice they have.")) return;
  const took = Object.fromEntries(redo.map((id) => [id, RV.redo[id]]));
  redo.forEach((id) => delete RV.redo[id]);
  rvRedoButton();
  if (RV.dirty) await rvSave(false);  // what you decided in it is what stays
  const from = RV.lockFrom;
  RV.lockFrom = null;
  RV.lockUndo.push({ start: a, end: b, redo: took, from });
  await rvSaveLocks(rvMergeLocks([...RV.locks, { start: a, end: b, at: Date.now() / 1000 }]),
    `✓ ${fmtT(a, false)}–${fmtT(b, false)} marked reviewed: locked. X undoes it`);
}
// Undo the last V (X): only the stretch that press added is opened again, so a part it joined
// onto stays reviewed, and lines it took off the Redo list go back on.
async function rvUndoLock() {
  if (!RV.data.editable) return toast(RV_READONLY);
  const u = RV.lockUndo.pop();
  if (!u) return toast("Nothing to undo: no part marked reviewed since this page opened");
  const out = [];
  for (const x of RV.locks) {
    if (x.end <= u.start || x.start >= u.end) { out.push(x); continue; }
    if (u.start - x.start >= 0.5) out.push({ ...x, end: u.start });
    if (x.end - u.end >= 0.5) out.push({ ...x, start: u.end });
  }
  Object.assign(RV.redo, u.redo);
  rvRedoButton();
  RV.lockFrom = u.from;
  if (RV.sel && RV.sel.type === "lock") RV.sel = null;
  await rvSaveLocks(out, `↶ ${fmtT(u.start, false)}–${fmtT(u.end, false)} is open again`);
}
function rvLockStart() {
  const t = rvNow();
  RV.lockFrom = RV.lockFrom != null && Math.abs(RV.lockFrom - t) < 0.2 ? null : t;
  toast(RV.lockFrom == null ? "Start cleared: the reviewed part starts where you started watching"
    : `The next reviewed part starts at ${fmtT(t, false)}. Play to its end, then press V to mark the end.`);
  rvLockButton(); rvDraw();
}
async function rvUnlock(lock) {
  if (!confirm(`Unlock ${fmtT(lock.start, false)}–${fmtT(lock.end, false)}? It can be changed again${RV.data.redub ? ", and a redub dubs it again with the rest" : ""}.`)) return;
  if (RV.sel && RV.sel.type === "lock") RV.sel = null;
  await rvSaveLocks(RV.locks.filter((x) => x.start !== lock.start), "Unlocked");
}
// Unlock only part of a reviewed part: from the playhead to its end ("from"), or from its start
// to the playhead ("to"). The cut keeps the line that's playing on the open side, so it can be
// changed. For a part marked reviewed in an earlier visit, where Undo no longer reaches.
async function rvUnlockPart(lock, side) {
  if (!RV.data.editable) return toast(RV_READONLY);
  let t = rvNow();
  if (!lock) lock = rvLockAt(t);
  if (!lock || t <= lock.start + 0.3 || t >= lock.end - 0.3) return toast("Play or click to a moment inside the reviewed part first");
  const ln = RV.data.lines.find((l) => (l.kind === "speech" || l.kind === "song") && t > l.start && t < l.end);
  if (ln) t = side === "from" ? ln.start - 0.05 : ln.end + 0.05;
  t = +Math.min(lock.end, Math.max(lock.start, t)).toFixed(2);
  const [a, b] = side === "from" ? [t, lock.end] : [lock.start, t];
  if (!confirm(`Unlock ${fmtT(a, false)}–${fmtT(b, false)}? ${side === "from" ? `${fmtT(lock.start, false)}–${fmtT(a, false)}` : `${fmtT(b, false)}–${fmtT(lock.end, false)}`} stays reviewed.`)) return;
  const keep = side === "from" ? { ...lock, end: a } : { ...lock, start: b };
  if (RV.sel && RV.sel.type === "lock") RV.sel = null;
  await rvSaveLocks(RV.locks.filter((x) => x !== lock).concat(keep.end - keep.start >= 0.5 ? [keep] : []).sort((p, q) => p.start - q.start),
    `🔓 ${fmtT(a, false)}–${fmtT(b, false)} is open again`);
}
function rvUnlockButtons(lock) {
  return `<button class="sm" data-unlock="${lock.start}">Unlock</button>
    <button class="sm ghost" data-unlock-from="${lock.start}" title="Open the part from the playhead to its end; what comes before stays reviewed (Shift+X)">Unlock from here on</button>
    <button class="sm ghost" data-unlock-to="${lock.start}" title="Open the part from its start to the playhead; what comes after stays reviewed">Unlock up to here</button>`;
}
function rvLockNote(lock) {
  return `<div class="rv-locked"><span>🔒 <b>Reviewed</b> ${fmtT(lock.start, false)}–${fmtT(lock.end, false)}: locked, so nothing here changes${RV.data.redub ? ", and a redub keeps it as it is" : ""}.</span>
    ${RV.data.editable ? `<div class="rv-unlock">${rvUnlockButtons(lock)}</div>` : ""}</div>`;
}
function rvWireUnlock(box) {
  box.querySelectorAll("[data-unlock]").forEach((b) => (b.onclick = (e) => {
    e.stopPropagation();
    const lock = RV.locks.find((x) => String(x.start) === b.dataset.unlock);
    if (lock) rvUnlock(lock);
  }));
  for (const side of ["from", "to"]) box.querySelectorAll(`[data-unlock-${side}]`).forEach((b) => (b.onclick = (e) => {
    e.stopPropagation();
    rvUnlockPart(RV.locks.find((x) => String(x.start) === b.dataset[side === "from" ? "unlockFrom" : "unlockTo"]), side);
  }));
}
function decisionsOut() {
  const regs = RV.dec.regions.slice().sort((a, b) => (a.source === "hidden" ? 0 : 1) - (b.source === "hidden" ? 0 : 1));
  return { regions: regs, cues: RV.dec.cues, lines: RV.dec.lines, reused: RV.dec.reused || null, redone: RV.dec.redone || 0 };
}
// Choices carried over from an earlier review of this file (the check page's Redo, or the file
// added again): how many are still as they came, and Undo to clear them.
function rvReusedLeft() {
  const u = RV.dec.reused;
  if (!u) return 0;
  return (u.regions || []).filter((id) => RV.dec.regions.some((r) => r.id === id && r.source !== "hidden")).length
    + (u.cues || []).filter((k) => RV.dec.cues[k]).length + (u.lines || []).filter((id) => RV.dec.lines[String(id)]).length;
}
function rvReusedBanner() {
  const n = rvReusedLeft();
  if (!n || !RV.data.editable) return "";
  return `<div class="rv-note rv-reused" id="rvReused"><span>↺ <b>${n} choice${n === 1 ? "" : "s"} from your earlier review of this file applied.</b>
    Songs kept, subtitles and speakers as you set them last time.</span> <button class="sm" id="rvReusedUndo">Undo</button></div>`;
}
function rvReusedUndo() {
  const u = RV.dec.reused;
  if (!u || !confirm("Clear the choices carried over from your earlier review? Ai Dub's own decisions apply to them again.")) return;
  const regs = new Set(u.regions || []);
  RV.dec.regions = RV.dec.regions.filter((r) => !regs.has(r.id) || rvSpanLocked(r.start, r.end));
  for (const k of u.cues || []) delete RV.dec.cues[k];
  for (const id of u.lines || []) delete RV.dec.lines[String(id)];
  RV.dec.reused = null;
  setDirty(); rvAutosave();
  const b = $("#rvReused");
  if (b) b.remove();
  rvList(); rvInspector(); rvDraw();
  toast("Cleared the choices from your earlier review");
}
// `chosen`: you pressed Keep (or Dub) yourself. Agreeing with Ai Dub's own keep is then still your
// decision: the flag over it turns green rather than looking undecided.
function setRegion(r, patch, chosen = false) {
  if (patch.kind && RV_RULE_KINDS.has(patch.kind) && r.show_rule === undefined && !("show_rule" in patch) && ruleable(r)) {
    patch = { ...patch, show_rule: true, label: RV_KINDS[patch.kind] };  // ticked from the start: the same music every episode
  }
  if (rvGuard(Math.min(r.start, patch.start ?? r.start), Math.max(r.end, patch.end ?? r.end))) return;
  const list = RV.dec.regions;
  if (r.source === "user") {
    Object.assign(list.find((x) => x.id === r.id), patch);
  } else {
    const ai = RV.data.regions.find((x) => x.id === r.id);
    let o = list.find((x) => x.id === r.id);
    if (!o) { o = { id: r.id, start: ai.start, end: ai.end, kind: ai.kind, action: "keep", source: "ai" }; list.push(o); }
    Object.assign(o, patch);
    if (chosen) o.confirmed = true;
    const moved = o.start !== ai.start || o.end !== ai.end;
    RV.dec.regions = list.filter((x) => x.id !== r.id + "~was");
    if (moved && o.action === "keep") {
      // The part of Ai Dub's region you trimmed off is dubbed.
      RV.dec.regions.push({ id: r.id + "~was", start: ai.start, end: ai.end, kind: ai.kind, action: "dub", source: "hidden" });
    }
    if (!moved && o.action === "keep" && !o.show_rule && o.kind === ai.kind && !o.confirmed) RV.dec.regions = RV.dec.regions.filter((x) => x.id !== r.id);
  }
  setDirty();
}
function removeRegion(r) {
  if (rvGuard(r.start, r.end)) return;
  if (r.source === "user") RV.dec.regions = RV.dec.regions.filter((x) => x.id !== r.id);
  else setRegion(r, { action: "dub", start: RV.data.regions.find((x) => x.id === r.id).start, end: RV.data.regions.find((x) => x.id === r.id).end });
  if (RV.sel && RV.sel.id === r.id) RV.sel = null;
  setDirty();
}
// Show rules are looked for anywhere in an episode (aidub.recurring.match_rules). An opening or
// ending you mark is kept for every episode unless you untick it; a song only if you tick it.
function ruleable(r) { return r.end - r.start >= 5; }
const RV_RULE_KINDS = new Set(["opening", "ending"]);
function addRegion(a, b, kind = "song") {
  if (b - a < 0.3 || rvGuard(a, b)) return null;
  const r = { id: `u-${Date.now()}`, start: +a.toFixed(2), end: +b.toFixed(2), kind, action: "keep", source: "user" };
  RV.dec.regions.push(r);
  setDirty();
  return r;
}

// Page --------------------------------------------------------------------------------------------
async function pageReview(id, lineId) {
  main.classList.add("wide");
  const data = await api(`/jobs/${id}/review`);
  if (!data.ready) {
    main.innerHTML = `<p><a href="#queue">← Queue</a></p><div class="panel"><h2>${esc(data.name)}</h2>
      <p class="muted">${esc(data.why || "Not ready for review yet.")} Come back once the job is past "Align lines".</p></div>`;
    return;
  }
  const keep = RV && RV.id === Number(id) ? RV : null;
  // A dub waiting to be checked: its check list, Keep the dub and Put the original back are here too.
  const vf = data.redub ? await api(`/jobs/${id}/verify`).catch(() => null) : null;
  RV = {
    id: Number(id), data, vf: vf && vf.ready ? vf : null, dec: keep && keep.dirty ? keep.dec : rvClone(data.decisions || {}),
    dirty: keep ? keep.dirty : false, tab: keep ? keep.tab : vf && vf.ready ? "check" : "subs", sel: keep ? keep.sel : null, hear: "orig",
    search: "", spk: null, follow: true, view: keep ? keep.view : [0, Math.min(240, data.duration)], markIn: null, flag: -1,
    redo: {},
    ticks: new Set(store.get(`ticks.${id}`, [])), m: -1, ab: null,
    locks: (data.decisions && data.decisions.locked) || [], lockFrom: keep ? keep.lockFrom : null, watched: keep ? keep.watched : null, lockUndo: keep && keep.lockUndo ? keep.lockUndo : [],
  };
  redoLoad(RV, data.redo);
  if (RV.vf) RV.vgroup = keep && keep.vgroup || VF_TABS.map(([g]) => g).find((g) => RV.vf.moments.some((m) => m.group === g)) || "check";
  for (const k of ["regions", "cues", "lines"]) if (!RV.dec[k]) RV.dec[k] = k === "regions" ? [] : {};
  // Opened at a line (the check page's Fix): that line selected, the video just before it.
  const at = lineId && data.lines.find((l) => l.id === Number(lineId));
  if (at) { RV.sel = { type: "line", id: at.id }; RV.tab = "subs"; RV.pendingShow = true; RV.t = Math.max(0, at.start - 1); RV.view = [Math.max(0, at.start - 20), Math.max(0, at.start - 20) + 60]; }
  rvShell();
  rvMedia();
  rvList();
  rvInspector();
  rvDraw();
  if (at) { const v = $("#rvv"); const go = () => rvSeek(Math.max(0, at.start - 1)); if (v.readyState) go(); else v.addEventListener("loadedmetadata", go, { once: true }); }
}

function rvShell() {
  const d = RV.data, base = `/api/jobs/${RV.id}/review/media/`;
  // On a finished dub's check the count is of what's on the "To check" list and not yet ticked
  // (it showed the analysis flags: "7 to check" over a list of 71).
  const nLook = RV.vf ? rvMoments("check").filter((i) => !rvMomentDone(i)).length : d.flags.length;
  const statusChip = RV.vf ? `<span class="chip keep">Dubbed: not checked yet</span>` : d.redub ? `<span class="chip dub">Dubbed: change anything, then redub</span>`
    : d.editable ? `<span class="chip keep">Waiting for review</span>` : `<span class="chip plain">${esc(d.job.status)}</span>`;
  main.innerHTML = `
  <div class="rv ${d.editable ? "editable" : ""}">
    <div class="rv-title">
      <div class="crumbs"><a href="#queue">Queue</a><span class="faint">›</span><b title="${esc(d.name)}">${epLabel(d.name)}</b>${episode(d.name).show ? `<span class="muted">${esc(episode(d.name).show)}</span>` : ""}</div>
      ${statusChip}${nLook ? `<span class="chip look" id="rvLookN">${nLook} to check</span>` : `<span class="chip dub" id="rvLookN">Nothing flagged</span>`}
      <span class="grow"></span>
      ${d.editable ? `<button id="rvDiscard">Discard my changes</button><button id="rvSave">${RV.dirty ? "Save" : "Saved"}</button>
        ${d.redub ? `<button class="primary" id="rvRedo" hidden title="Voice just these lines again; every other line keeps its voice"></button>
          <button id="rvRedub" title="Put the original back and dub again from here with your changes">Redub with these changes ›</button>`
          : `<button class="primary" id="rvStart">Start dubbing ›</button>`}` : ""}
      ${RV.vf ? `<span class="vsep"></span><button class="ghost" id="rvRestore" title="Delete the dub and put the original file back">Put the original back</button>
        <button class="primary" id="rvGood" title="Keep the dub; the original and the working files are deleted for good">✓ Keep the dub${rvFrees() ? ` · frees ${rvGB(rvFrees())}` : ""}</button>` : ""}
      ${d.can_hold ? `<button class="primary" id="rvHold" title="The job stops here before anything is translated">Stop for review</button>` : ""}
    </div>
    ${RV.vf ? `<div class="rv-note">This episode is dubbed and waiting for your check. <b>Check</b> lists what's worth a listen: <b>A/B</b> plays each moment as the original, then the dub.
      To fix a line, click it and change its English, speaker or voice in <b>Details</b>, then press <b>↻ Redo</b>: only those lines are voiced again.
      <b>Keep the dub</b> once you're happy. <b>Redub with these changes</b> dubs the whole episode again, for changes to songs or subtitles.</div>`
      : d.redub ? `<div class="rv-note">This episode is dubbed. Everything here can still be changed: <b>Redub with these changes</b> puts the original back and dubs again from this point, keeping the analysis (no need to wait for it again). Hear <b>Dub</b> to listen to the current dub.</div>`
      : d.editable ? "" : d.can_hold ? `<div class="rv-note">You can look now. To change anything before it's dubbed, press <b>Stop for review</b>: the job pauses here even with nothing flagged.</div>`
      : `<div class="rv-note">This job is past its review step, so you can look but not change anything yet. Once it's dubbed, open the review again from its check page to change anything and redub.</div>`}
    ${rvReusedBanner()}
    <div class="rv-body">
      <div class="rv-left">
        <div class="rv-video">
          <video id="rvv" preload="auto" playsinline crossorigin="anonymous">
            <track kind="subtitles" srclang="en" label="English" src="${base}subs.en.vtt" default>
            <track kind="subtitles" srclang="ja" label="${esc(rvLangName())}" src="${base}subs.ja.vtt">
          </video>
          <div class="tag" id="rvTag"></div>
          <div class="wait" id="rvWait" hidden></div>
        </div>
        <audio id="rvVoices" preload="auto" src="${base}voices.m4a"></audio>
        <audio id="rvMusic" preload="auto" src="${base}music.m4a"></audio>
        ${d.redub ? `<audio id="rvDub" preload="auto" src="/api/jobs/${RV.id}/verify/media/dub.m4a"></audio>` : ""}
        <div class="rv-transport">
          <button class="play" id="rvPlay" title="Play / pause (Space)">▶</button>
          <button id="rvBack" title="Back 5 s (Shift+←)">−5 s</button><button id="rvFwd" title="Forward 5 s (Shift+→)">+5 s</button>
          <span class="rv-time" id="rvTime">0:00.0 / ${fmtT(d.duration, false)}</span>
          <span class="grow" style="flex:1"></span>
          <span class="muted small">Hear</span>
          <div class="seg" id="rvHear">${d.redub ? `<button data-v="dub">Dub</button>` : ""}<button data-v="orig" class="on">Original</button><button data-v="voices">Voices only</button><button data-v="music">Music only</button></div>
          <div class="seg" id="rvRate"><button data-v="0.75">0.75×</button><button data-v="1" class="on">1×</button><button data-v="1.5">1.5×</button></div>
          <div class="seg" id="rvSubs"><button data-v="en" class="on">English subs</button><button data-v="both">+ ${esc(rvLangName())}</button><button data-v="none">Off</button></div>
        </div>
      </div>
      <div class="rv-right">
        <div class="rv-tabs" id="rvTabs"></div>
        <div class="rv-filter" id="rvFilter"><input type="text" id="rvSearch" placeholder="Search subtitles…">
          <button id="rvFollow" class="on">Follow video ✓</button></div>
        <div class="rv-list" id="rvList"></div>
        <div class="rv-ins" id="rvIns"></div>
      </div>
    </div>
    <div class="rv-tl">
      <div class="rv-tl-top">
        <b>Timeline</b><span class="rv-time muted" id="rvRange"></span>
        <div class="seg" id="rvZoom"><button data-v="all">Whole episode</button><button data-v="240">4 min</button><button data-v="30">30 s</button></div>
        <span class="grow" style="flex:1"></span>
        ${nLook ? `<span class="chip look" id="rvFlagPos">${RV.vf ? `To check ${nLook}` : `Needs a look ${nLook}`}</span><button id="rvPrev">‹ Prev</button><button id="rvNext">Next ›</button>` : ""}
        ${d.editable ? `<button class="sm ghost" id="rvLockFrom" title="Mark the start of the next reviewed part here, instead of where you started watching; press again here to clear it (C)">⇤ Start here (C)</button>
          <button id="rvLock" title="Mark what you watched, from where you started (or the last reviewed part) to here, as reviewed: locked against changes, and kept as it is in a redub. Skip ahead and it starts a new part, leaving the skipped stretch open. C marks the start yourself (V)">✓ Reviewed to here</button>
          <button class="sm ghost" id="rvLockUndo" disabled>↶ Undo (X)</button>` : ""}
        ${d.editable ? `<button id="rvMarkCancel" hidden>Cancel</button><button class="primary" id="rvMark" title="Press at the song's start, play or seek to its end, press again (keys I and O)">♪ Mark a song</button>` : ""}
      </div>
      <div class="rv-lanes">
        <div class="rv-lane-names">${rvLanes().map(([n, h], i, all) => `<span style="height:${h}px;margin-bottom:${i < all.length - 1 ? RV_GAP : 0}px">${n}</span>`).join("")}</div>
        <div class="rv-canvas-wrap"><canvas id="rvTl"></canvas></div>
      </div>
      <div class="rv-overview"><canvas id="rvOv" title="The whole episode: drag the box to move"></canvas></div>
      <div class="rv-keys">
        <span><kbd>Space</kbd> play / pause</span><span><kbd>←</kbd><kbd>→</kbd> 1 s</span><span><kbd>Shift</kbd>+<kbd>←</kbd><kbd>→</kbd> 5 s</span>
        ${d.editable ? `<span><kbd>I</kbd> <kbd>O</kbd> song starts / ends here</span><span><kbd>K</kbd> keep original</span><span><kbd>D</kbd> dub</span><span><kbd>S</kbd> song</span><span><kbd>Delete</kbd> remove line or region</span>` : ""}
        ${d.editable ? `<span><kbd>C</kbd> <kbd>V</kbd> reviewed part starts / ends here</span><span><kbd>X</kbd> undo the last reviewed part · <kbd>Shift</kbd>+<kbd>X</kbd> unlock from here on</span><span><kbd>1</kbd>–<kbd>9</kbd> speaker of the selected line</span><span><kbd>Shift</kbd>+click select lines</span>` : ""}<span><kbd>N</kbd> <kbd>P</kbd> next / previous to check</span>${RV.vf ? `<span><kbd>A</kbd> A/B: original, then dub</span>` : ""}<span><kbd>Z</kbd> zoom</span>
      </div>
    </div>
  </div>`;
  rvTabs();
  rvWire();
}

function rvTabs() {
  const d = RV.data;
  const main = RV.vf ? rvMoments("check") : [];
  const tabs = [...(RV.vf ? [["check", "Check", `${main.filter(rvMomentDone).length}/${main.length}`]] : []), ["subs", "Subtitles", d.cues.length || d.lines.length], ["voices", "Voices", d.speakers.length],
    ["look", "Needs a look", d.flags.length], ["kept", "Kept", rvKeptItems().length], ["songs", "Songs", rvSongSections().length],
    ["rules", "Show rules", (d.rules.regions || []).length]];
  $("#rvTabs").innerHTML = tabs.map(([k, t, n]) => `<button data-tab="${k}" class="${RV.tab === k ? "on" : ""}">${t}<span class="n">${n}</span></button>`).join("");
  $("#rvTabs").querySelectorAll("button").forEach((b) => (b.onclick = () => { RV.tab = b.dataset.tab; rvTabs(); rvList(); rvListToNow(); }));
  $("#rvFilter").hidden = RV.tab !== "subs";
}

// Media and playback ----------------------------------------------------------------------------------
function rvMedia() {
  const st = RV.data.media || {}, v = $("#rvv"), wait = $("#rvWait");
  if (st.state === "ready") {
    wait.hidden = true;
    v.src = `/api/jobs/${RV.id}/review/media/preview.mp4`;
    rvSubsMode("en");
    return;
  }
  wait.hidden = false;
  if (st.state === "building") {
    wait.innerHTML = `<div>Preparing the preview video… this takes a minute or two.</div>`;
    setTimeout(async () => {
      if (!location.hash.startsWith(`#review/${RV.id}`)) return;
      const d = await api(`/jobs/${RV.id}/review`).catch(() => null);
      if (d && d.media) { RV.data.media = d.media; rvMedia(); }
    }, 4000);
  } else if (st.state !== "failed" && RV.data.redub && !RV.autoMedia) {
    RV.autoMedia = true;  // a finished dub: its preview is already made, the rest takes a minute
    api(`/jobs/${RV.id}/review/media`, { body: {} }).then((m) => { RV.data.media = m; rvMedia(); }).catch((e) => toast(e.message));
    wait.innerHTML = `<div>Preparing the review audio… this takes a minute.</div>`;
  } else {
    wait.innerHTML = `<div>${st.state === "failed" ? `The preview couldn't be made: ${esc(st.error || "")}` : "No preview video yet."}</div>
      <div><button class="primary" id="rvPrep">Prepare preview</button></div>`;
    $("#rvPrep").onclick = async () => {
      try { RV.data.media = await api(`/jobs/${RV.id}/review/media`, { body: {} }); } catch (e) { toast(e.message); }
      rvMedia();
    };
  }
}
function rvSubsMode(mode) {
  const tt = $("#rvv").textTracks;
  for (let i = 0; i < tt.length; i++) {
    const lang = tt[i].language;
    tt[i].mode = (mode === "en" && lang === "en") || (mode === "both") ? "showing" : "hidden";
  }
}
function rvSeek(t) {
  rvStopAB();
  const v = $("#rvv");
  t = Math.max(0, Math.min(RV.data.duration, t));
  if (v && v.readyState) pairedSeek(v, rvAudio(RV.hear), t);
  RV.t = t;
  rvKeepInView(t);
  rvDraw();
  rvClock();
}
// A video with a separate sound track heard in its place (the dub, voices, music) --------------
// Re-seeking a sound that is still on its way restarts it: over a slow link each correction
// took longer than the next timeupdate, so after a jump while playing the sound never came
// back. Instead the picture waits for the sound, then both start together.
const PAIR_DRIFT_S = 0.3;
function pairedSeek(v, a, t) {
  const playing = !v.paused || !!v._pairBusy && !!v._pairResume;
  v._pairBusy = (v._pairBusy || 0) + 1;
  const mine = v._pairBusy;
  v._pairResume = playing;
  if (!v.paused) v.pause();
  if (a && !a.paused) a.pause();
  v.currentTime = t;
  if (a) a.currentTime = t;
  const there = (el) => new Promise((res) => {
    if (!el || !el.seeking) return res();
    el.addEventListener("seeked", res, { once: true });
    setTimeout(res, 8000);  // a sound that never arrives doesn't hold the picture for ever
  });
  Promise.all([there(v), there(a)]).then(() => {
    if (v._pairBusy !== mine) return;  // a newer jump took over
    v._pairBusy = 0;
    if (v._pairResume) { v.play().catch(() => {}); if (a) a.play().catch(() => {}); }
  });
}
function pairedSync(v, a, on, force) {
  if (!a) return;
  if (!on) { if (!a.paused) a.pause(); return; }
  if (v._pairBusy || a.seeking) return;
  a.playbackRate = v.playbackRate;
  if (force || Math.abs(a.currentTime - v.currentTime) > PAIR_DRIFT_S) {
    if (!v.paused) { pairedSeek(v, a, v.currentTime); return; }
    a.currentTime = v.currentTime;
  }
  if (v.paused && !a.paused) a.pause();
  if (!v.paused && a.paused) a.play().catch(() => {});
}
function pairedToggle(v) {
  if (v._pairBusy) { v._pairResume = !v._pairResume; return v._pairResume; }  // waiting for the sound
  if (v.paused) v.play().catch(() => {}); else v.pause();
  return v.paused;
}

function rvNow() { const v = $("#rvv"); return v && v.readyState ? v.currentTime : (RV.t || 0); }
function rvAudio(k) { return { voices: $("#rvVoices"), music: $("#rvMusic"), dub: $("#rvDub") }[k] || null; }
function rvSync(force) {
  const v = $("#rvv");
  if (!v) return;
  for (const k of ["voices", "music", "dub"]) pairedSync(v, rvAudio(k), RV.hear === k, force);
  v.muted = RV.hear !== "orig";
}
function rvLoading(on) { RV.loading = on; rvClock(); }
function rvClock() {
  const t = rvNow();
  rvWatch(t);
  $("#rvTime").textContent = `${fmtT(t)} / ${fmtT(RV.data.duration, false)}${RV.loading ? " · loading…" : ""}`;
  rvLockButton();
  const r = regionsNow().find((x) => t >= x.start && t <= x.end && x.action === "keep");
  const ln = RV.data.lines.find((l) => t >= l.start && t <= l.end && (l.kind === "speech" || l.kind === "song"));
  $("#rvTag").innerHTML = RV.ab ? (RV.ab.phase === "A" ? `<span class="chip plain">A · original</span>` : `<span class="chip dub">B · the dub</span>`)
    : r ? `<span class="chip keep">♪ ${esc(RV_KINDS[r.kind] || "Song")} · keeps original</span>`
    : ln && ln.kind === "speech" ? `<span class="chip dub">Dubbed · <span class="vdot" style="background:${rvColor(lineWho(ln))}"></span>${esc(whoLabel(lineWho(ln)))}</span>` : "";
  if (RV.follow && RV.tab === "subs") {
    const rows = $("#rvList").querySelectorAll(".srow");
    let cur = null;
    rows.forEach((row) => {
      const on = t >= Number(row.dataset.a) && t <= Number(row.dataset.b) + 0.3;
      row.classList.toggle("cur", on);
      if (on && !cur) cur = row;
    });
    if (cur && !RV.listHover && Date.now() > (RV.holdList || 0)) cur.scrollIntoView({ block: "nearest" });
  }
}
function rvKeepInView(t) {
  const [a, b] = RV.view, w = b - a;
  if (t < a || t > b) {
    const s = Math.max(0, Math.min(RV.data.duration - w, t - w * 0.2));
    RV.view = [s, s + w];
  }
}
function rvZoom(span) {
  const d = RV.data.duration, t = rvNow();
  if (span === "all") RV.view = [0, d];
  else {
    const w = Math.min(d, Number(span));
    const s = Math.max(0, Math.min(d - w, t - w / 2));
    RV.view = [s, s + w];
  }
  rvDraw();
}

// Lists ----------------------------------------------------------------------------------------------
function rvList() {
  const box = $("#rvList");
  const tab = RV.tab;
  const keepScroll = RV.listTab === tab ? box.scrollTop : 0;
  RV.listTab = tab;
  if (tab === "check") box.innerHTML = rvCheckRows();
  else if (tab === "subs") box.innerHTML = rvSubRows();
  else if (tab === "voices") box.innerHTML = rvVoiceRows();
  else if (tab === "look") {
    const n = RV.data.flags.filter(flagDecided).length;
    box.innerHTML = RV.data.flags.length ? `<div class="rv-empty" style="padding:8px 10px">${n} of ${RV.data.flags.length} decided.
        Red still needs your decision; green has one. Starting the dub leaves the rest to Ai Dub.</div>` + RV.data.flags.map((f, i) => {
      const done = flagDecided(f);
      return `<div class="frow ${done ? "done" : "open"} ${RV.selFlag === i ? "sel" : ""}" data-flag="${i}" data-a="${f.start}" data-b="${f.end}"><span class="rv-time muted">${fmtT(f.start, false)}</span>
        <div><b>${esc(f.title)}</b><span class="d">${esc(f.detail)}</span>
          <span class="chip ${done ? "dub" : "look"}" style="margin-top:4px">${done ? "✓ " + esc(flagDecision(f)) : "Needs your decision"}</span></div></div>`;
    }).join("")
    : `<div class="rv-empty">Nothing flagged. Ai Dub was sure of every decision in this episode.</div>`;
  }
  else if (tab === "kept") {
    const items = rvKeptItems(), dubs = regionsNow().filter((r) => r.action === "dub");
    box.innerHTML = (items.length ? `<div class="rv-empty" style="padding:8px 10px">Everything that stays in the original: ${items.length} in this episode.</div>`
        + items.map((it) => (it.type === "region" ? rvRegionRow(it.r) : rvKeptRow(it))).join("")
      : `<div class="rv-empty">Nothing keeps the original in this episode.</div>`)
      + (dubs.length ? `<div class="rv-empty" style="padding:8px 10px">Set to be dubbed, so not kept:</div>${dubs.map(rvRegionRow).join("")}` : "");
  } else if (tab === "songs") {
    const songs = rvSongSections();
    box.innerHTML = songs.length ? `<div class="rv-empty" style="padding:8px 10px">${songs.length === 1 ? "1 section tagged as a song" : `${songs.length} sections tagged as songs`}, ${fmtT(songs.reduce((n, s) => n + s.end - s.start, 0), false)} in all.</div>`
      + songs.map((s) => (s.r ? rvRegionRow(s.r) : rvKeptRow({ type: "cue", start: s.start, end: s.end, id: s.key, title: "Lyric subtitles", cls: "plain",
        why: "Subtitled as a song; no voice was found under it", text: rvSpanText(s.start, s.end) }))).join("")
      : `<div class="rv-empty">Nothing is tagged as a song in this episode.</div>`;
  } else if (tab === "rules") box.innerHTML = rvRulesHtml();
  box.scrollTop = keepScroll;
  rvTabs();  // the counts follow your changes
  rvListWire();
  rvClock();
  rvShowSelected();
}
// Check: what's worth a listen in the finished dub ---------------------------------------------------
// Nothing is left out: what most needs a listen first, each song as one row, then every other note.
function rvMoments(group) {
  return RV.vf.moments.map((m, i) => (m.group === group ? i : -1)).filter((i) => i >= 0);
}
function rvMomentLocked(m) { return !!rvSpanLocked(m.t - 0.5, (m.end || m.t + 1)); }
function rvMomentDone(i) { return RV.ticks.has(i) || rvMomentLocked(RV.vf.moments[i]); }
function rvFrees() { return RV.vf ? (RV.vf.original.exists ? RV.vf.original.size : 0) + (RV.vf.work_size || 0) : 0; }
function rvGB(n) { return (n / 1e9).toFixed(2) + " GB"; }
function rvCheckRows() {
  const ms = RV.vf.moments, ids = rvMoments(RV.vgroup);
  const groups = VF_TABS.map(([g, label]) => {
    const all = rvMoments(g);
    return `<button data-vgroup="${g}" class="${RV.vgroup === g ? "on" : ""}">${label} ${all.filter(rvMomentDone).length}/${all.length}</button>`;
  }).join("");
  const rows = ids.map((i) => {
    const m = ms[i], ln = m.line != null && RV.data.lines.find((l) => l.id === m.line);
    const sel = RV.m === i || (ln && RV.sel && RV.sel.type === "line" && RV.sel.id === ln.id);
    const shut = rvMomentLocked(m);
    return `<div class="frow vfm ${RV.ticks.has(i) || shut ? "ticked" : ""} ${sel ? "sel" : ""}" data-m="${i}" data-a="${m.t}" data-b="${m.end || m.t + 4}">
      <button class="tick" data-tick="${i}" title="Tick it off once you've listened" aria-label="Listened">✓</button>
      <div><span class="rv-time muted">${fmtT(m.t, false)}</span>${shut ? ` <span class="lk" title="In a reviewed part: locked">🔒</span>` : ""} <b>${esc(m.title)}</b>${m.detail ? `<span class="d">${esc(m.detail)}</span>` : ""}
        <div class="row" style="margin-top:6px;gap:6px"><button class="sm" data-ab="${i}" title="Play these few seconds as the original, then as the dub (A)">A/B</button>
          ${ln && !shut ? (RV.redo[ln.id] ? (rvOff(RV.redo[ln.id]) ? `<span class="chip plain">${esc(rvOffWords(RV.redo[ln.id]))}</span>` : `<span class="chip dub">↻ On the Redo list</span>`)
            : `<span class="small muted">Click to fix this line in Details</span>`) : ""}</div></div></div>`;
  }).join("");
  return `<div class="seg rv-vgroups">${groups}</div>` + (rows || `<div class="rv-empty">${ms.length ? "Nothing here." : "Nothing stood out. Play a few scenes to be sure."}</div>`);
}
function rvGoMoment(i, noSeek = false) {
  const m = RV.vf.moments[i];
  if (!m) return;
  rvStopAB();
  RV.m = i;
  const ln = m.line != null && RV.data.lines.find((l) => l.id === m.line);
  RV.sel = ln ? { type: "line", id: ln.id } : null;
  if (!noSeek) rvSeek(Math.max(0, m.t - 2));
  rvList(); rvInspector();
  const row = document.querySelector(`#rvList .vfm[data-m="${i}"]`);
  if (row) { row.scrollIntoView({ block: "nearest" }); RV.holdList = Date.now() + 4000; }
}
function rvHearSet(h) {
  RV.hear = h;
  $("#rvHear").querySelectorAll("button").forEach((b) => b.classList.toggle("on", b.dataset.v === h));
  rvSync(true);
}
// A/B: the same few seconds as the original, then as the dub.
function rvAB(i) {
  const m = RV.vf.moments[i], v = $("#rvv");
  if (!m || !v || !v.readyState) return;
  const a = Math.max(0, m.t - 1.5), b = Math.min(RV.data.duration, m.t + 4.5);
  rvGoMoment(i, true);
  RV.ab = { phase: "A", a, b };
  rvHearSet("orig");
  pairedSeek(v, null, a);
  v.play().catch(() => {});
  clearInterval(RV.abTimer);
  RV.abTimer = setInterval(() => {
    if (!RV || !RV.ab) return clearInterval(RV && RV.abTimer);
    if (v.paused && !v._pairBusy) return;
    if (v.currentTime < RV.ab.b) return;
    if (RV.ab.phase === "A") {
      RV.ab.phase = "B";
      rvHearSet("dub");
      pairedSeek(v, $("#rvDub"), RV.ab.a);
    } else { v.pause(); rvStopAB(); }
    rvClock();
  }, 100);
  rvClock();
}
function rvStopAB() { if (RV && RV.ab) { RV.ab = null; clearInterval(RV.abTimer); } }
function rvTick(i) {
  RV.ticks.has(i) ? RV.ticks.delete(i) : RV.ticks.add(i);
  store.set(`ticks.${RV.id}`, [...RV.ticks]);
  const left = rvMoments("check").filter((k) => !rvMomentDone(k)).length, chip = $("#rvLookN");
  if (chip) { chip.textContent = left ? `${left} to check` : "All checked"; chip.className = `chip ${left ? "look" : "dub"}`; }
  rvList();
}
async function rvDecide(verdict, question, done) {
  const n = Object.keys(RV.redo).length;
  const lost = [n ? `${n} line${n === 1 ? " is" : "s are"} on the Redo list` : "", RV.dirty ? "you have unsaved changes" : ""].filter(Boolean).join(" and ");
  if (!confirm((lost ? `${lost[0].toUpperCase() + lost.slice(1)}; they're dropped.\n\n` : "") + question)) return;
  try {
    const r = await api(`/jobs/${RV.id}/verify`, { body: { verdict } });
    redoSent(RV, Object.keys(RV.redo)); RV.dirty = false;
    toast(r.message || done);
    location.hash = "#queue";
  } catch (e) { toast(e.message); }
}
function rvCheckSummary() {
  const v = RV.vf, q = v.qc;
  return `<h4>When you're happy with it</h4>
    <div class="grid">
      <span class="lab">Original</span><span>${v.original.exists ? `${rvGB(v.original.size)}, set aside next to the dub` : "already gone"}</span>
      <span class="lab">Dubbed lines</span><span>${q.dubbed_lines ?? "?"}${q.fallback_rate != null ? ` · ${(q.fallback_rate * 100).toFixed(1)} % left in ${esc(rvLangName())}` : ""}</span>
      ${q.readback && q.readback.lines ? `<span class="lab">Listened back</span><span>${q.readback.lines - q.readback.hard_to_hear} of ${q.readback.lines} lines heard clearly in the finished track${q.dub_channels === 6 ? " · 5.1" : ""}</span>` : ""}
      ${q.free_timing ? `<span class="lab">Timing</span><span>latest start ${q.free_timing.max_wait_s} s after its original</span>` : ""}
      <span class="lab">Working files</span><span>${rvGB(v.work_size || 0)}, kept so you can change and redo</span>
    </div>
    <p class="muted small" style="margin:8px 0 0"><b>Keep the dub</b> deletes the original and the working files, for good.
      <b>Put the original back</b> deletes the dub instead. Click a moment to fix its line here.</p>`;
}
function rvRegionRow(r) {
  const sel = RV.sel && RV.sel.type === "region" && RV.sel.id === r.id;
  const text = rvSpanText(r.start, r.end);
  return `<div class="frow ${sel ? "sel" : ""}" data-region="${esc(r.id)}"><span class="rv-time muted">${fmtT(r.start, false)}</span>
    <div><b>${esc(RV_KINDS[r.kind] || "Song")} · ${fmtT(r.start)}–${fmtT(r.end)}
      ${r.action === "dub" ? `<span class="chip dub">will be dubbed</span>` : r.source === "user" ? `<span class="chip mine">your mark</span>` : ""}</b>
      <span class="d">${esc((r.reasons || ["marked by you"]).join(" · "))}</span>${text ? `<span class="d">${esc(text)}</span>` : ""}</div></div>`;
}
function rvKeptRow(it) {
  const sel = RV.sel && RV.sel.type === it.type && RV.sel.id === it.id;
  return `<div class="frow ${sel ? "sel" : ""}" data-kept-${it.type}="${esc(String(it.id))}" data-a="${it.start}"><span class="rv-time muted">${fmtT(it.start, false)}</span>
    <div><b>${fmtT(it.start)}–${fmtT(it.end)}</b><span class="chip ${it.cls}">${esc(it.title)}</span>
      ${it.why ? `<span class="d">${esc(it.why)}</span>` : ""}${it.text ? `<span class="d">${esc(it.text)}</span>` : ""}</div></div>`;
}
// On changing tabs, the list opens where you are: at what's selected (a flag, line, subtitle or
// region), or else where the video is, rather than at the top.
function rvSelTime() {
  const s = RV.sel, d = RV.data;
  if (s && s.type === "line") { const l = d.lines.find((x) => x.id === s.id); if (l) return l.start; }
  if (s && s.type === "cue") { const q = d.cues.find((x) => x.key === s.id); if (q) return q.start; }
  if (s && s.type === "region") { const r = regionsNow().find((x) => x.id === s.id); if (r) return r.start; }
  if (RV.selFlag != null && d.flags[RV.selFlag]) return d.flags[RV.selFlag].start;
  return rvNow();
}
function rvListToNow() {
  const rows = [...document.querySelectorAll("#rvList [data-a]")];
  if (!rows.length) return;
  const t = rvSelTime();
  const row = rows.find((r) => t >= Number(r.dataset.a) - 0.05 && t <= Number(r.dataset.b) + 0.05)
    || rows.filter((r) => Number(r.dataset.a) <= t).pop() || rows[0];
  row.scrollIntoView({ block: "center" });
  RV.holdList = Date.now() + 4000;  // (and the list doesn't jump back to follow the video at once)
}
function rvShowSelected() {
  // A row chosen from the timeline or "Needs a look" is brought into view, and the list
  // stops following the video for a moment so it stays there.
  const s = RV.sel;
  if (!s || !RV.pendingShow) return;
  RV.pendingShow = false;
  const row = s.type === "cue" ? document.querySelector(`#rvList .srow[data-key="${CSS.escape(String(s.id))}"]`)
    : s.type === "speaker" ? document.querySelector(`#rvList .vrow[data-spk="${CSS.escape(String(s.id))}"]`)
    : s.type === "line" ? (document.querySelector(`#rvList .who[data-line="${s.id}"]`) || {}).parentElement : null;
  if (row) {
    row.scrollIntoView({ block: "center" });
    RV.holdList = Date.now() + 4000;
  }
}
function rvSubRows() {
  const d = RV.data, q = RV.search.toLowerCase();
  let items = d.cues.length ? d.cues.map((c) => ({ ...c, cue: true }))
    : d.lines.filter((l) => l.source).map((l) => ({ key: `l${l.id}`, start: l.start, end: l.end, text: l.source, line: l }));
  if (q) items = items.filter((c) => c.text.toLowerCase().includes(q));
  if (RV.spk) items = items.filter((c) => { const l = c.line || cueLine(c); return l && lineWho(l) === RV.spk; });
  if (!items.length) return `<div class="rv-empty">No subtitles match.</div>`;
  RV.rowOf = RV.data.redub ? rvRowsOf(items.filter((c) => c.cue)) : null;
  const filt = RV.spk ? `<div class="rv-empty" style="padding:8px 10px">Lines of ${esc(whoLabel(RV.spk))} · <a href="#" id="rvAll">show all</a></div>` : "";
  return filt + items.map((c) => {
    const [cls, label] = c.cue ? cueState(c) : [c.line.kind === "speech" ? "dub" : "keep", c.line.kind === "speech" ? "Dub" : "Kept"];
    const ln = c.line || cueLine(c);
    const who = ln ? lineWho(ln) : "";
    const sel = RV.sel && RV.sel.type === "cue" && RV.sel.id === c.key;
    const text = c.italic ? `<i>${esc(c.text)}</i>` : esc(c.text);
    const at = c.cue && RV.rowOf ? rvElsewhere(c) : "";
    const said = RV.data.redub ? linesIn(c.start, c.end).filter((l) => l.kind === "speech" && (!c.cue || rvHere(c, l))) : [];
    const saidCls = said.some((l) => l.outcome === "japanese") ? "japanese" : said.some((l) => l.outcome === "unclear") ? "unclear" : "";
    const saidText = said.map((l) => l.en).filter(Boolean).join(" ");
    const dubSays = at ? `<span class="said muted">${at === "above" ? "↑" : "↓"} One line with the subtitle ${at}: change it there</span>` : said.length ? `<span class="said ${saidCls}">${saidCls === "japanese" ? `Left in ${esc(rvLangName())}` : `🔊 ${esc(saidText)}`}</span>` : "";
    const shut = rvSpanLocked(c.start, c.end), ed = d.editable && !shut;
    // No English subtitles: a first translation under each line (the one voiced comes after the review).
    const draft = !c.cue && !RV.data.redub && ln && ln.draft && ln.kind === "speech"
      ? `<span class="draft ${ln.doubt ? "doubt" : ""}" title="A first translation; the dub's is made after the review, with your changes">${esc(ln.draft)}${ln.doubt ? ` <b>⚠ ${esc(ln.doubt)}</b>` : ""}</span>`
      : !c.cue && !RV.data.redub && ln && ln.doubt && ln.kind === "speech" ? `<span class="draft doubt"><b>⚠ ${esc(ln.doubt)}</b></span>` : "";
    // Lines to fix right here: dubbed ones, and those left in the original with words (a song's too:
    // Son of Godzilla's "400..." at 19:18 was kept as a song and couldn't be dubbed from the list).
    const fixable = !RV.data.redub ? [] : c.cue ? rvRowLines(c).filter((l) => rvHere(c, l)) : [c.line];
    const change = ed && d.redo_lines ? fixable.filter((l) => !rvLineLocked(l)).map((l) => rvEnglishHere(l)).join("") : "";
    const why = ln ? `<span class="why"><button class="who" data-line="${ln.id}" title="${RV.data.editable ? "Change whose voice says this line" : "Speakers can't be changed right now"}"><span class="vdot" style="background:${rvColor(who)}"></span>${esc(whoLabel(who))}${RV.data.editable ? ` <span class="faint">▾</span>` : ""}</button>
      ${ln.kept_why && (ln.kind === "song" || ln.kept_why === RV_REMOVED) ? `<span>· ${esc(ln.kept_why)}</span>` : ""}${flaggedLine(ln.id) ? `<span>· sounds sung</span>` : ""}
      ${ln.voice_note === "moved by pitch" ? `<span>· moved by pitch</span>` : ""}
      ${ln.fallback && ln.kind === "speech" ? `<span style="color:var(--bad)" title="${esc(ln.fallback)}">· left in ${esc(rvLangName())} in the dub</span>` : ""}</span>` : "";
    return `<div class="srow ${sel ? "sel" : ""} ${shut ? "locked" : "open"} ${ln && RV.multi && RV.multi.has(ln.id) ? "multi" : ""}" data-key="${esc(c.key)}" data-a="${c.start}" data-b="${c.end}">
      <span class="t">${fmtT(c.start, false)}${shut ? `<span class="lk" title="Reviewed: locked">🔒</span>` : ""}</span><div class="x">${text}${draft}${dubSays}${change}${why}</div>
      ${c.cue && ed && RV.data.redub ? rvAfterChip(c)
        : c.cue && ed ? `<button class="chip ${cls}" data-cycle="${esc(c.key)}" title="Click: keep original / dub / Ai Dub decides">${esc(label)}</button>`
        : `<span class="chip ${cls}">${esc(label)}</span>`}</div>`;
  }).join("");
}
// After the dub, a subtitle's chip acts on the finished dub through the Redo list: a dubbed line
// is removed (nobody speaks there), a kept one is dubbed with the subtitle's English. Before,
// it cycled the pre-dub choice, which a finished dub never reads: clicking it did nothing.
// The lines a subtitle's row can fix: those voiced, and those kept in the original with words
// heard; with neither, whatever was kept there, as the subtitle says there are words ("What does
// that mean?", nothing heard, couldn't be dubbed from anywhere).
function rvRowLines(c) {
  const all = linesIn(c.start, c.end), ls = all.filter((l) => l.kind === "speech" || rvKeptWords(l));
  return ls.length || !RV.data.redub ? ls : all.filter((l) => l.kind !== "english");
}
// A line said under two subtitles has one row, the one whose words it says, else the one it overlaps most: shown on both, "Mom..."
// looked dubbed twice. The other row says which way to look. Worked out from the rows on show.
function rvRowsOf(items) {
  const best = new Map(), words = (t) => ` ${(t || "").toLowerCase().replace(/[^\p{L}\p{N}]+/gu, " ").trim()} `;
  for (const c of items) for (const l of rvRowLines(c)) {
    const says = c.text && words(l.en).includes(words(c.text)) ? 1000 : 0;
    const o = overlap(l.start, l.end, c.start, c.end) + says, b = best.get(l.id);
    if (!b || o > b.o + 0.01) best.set(l.id, { o, key: c.key, start: c.start });
  }
  return best;
}
function rvHere(c, l) { const b = RV.rowOf && RV.rowOf.get(l.id); return !b || b.key === c.key; }
function rvElsewhere(c) {
  const ls = rvRowLines(c);
  if (!ls.length || ls.some((l) => rvHere(c, l))) return "";
  return RV.rowOf.get(ls[0].id).start < c.start ? "above" : "below";
}
function rvAfterLines(c) { return rvRowLines(c).filter((l) => rvHere(c, l) && !rvLineLocked(l)); }
// "Dub it" and "Keep original" (D and K) on a finished dub: on the Redo list at once. They only
// changed what a redub of the whole film would do, so here they did nothing.
function rvRedoChoice(ls, dub, text = "") {
  if (!RV.data.redub || !RV.data.redo_lines) return false;
  let n = 0;
  const open = ls.filter((l) => !rvLineLocked(l));
  open.forEach((l, i) => {
    const cur = RV.redo[l.id], voiced = l.kind === "speech" && l.outcome !== "japanese";
    if (dub && voiced) { if (rvOff(cur)) { delete RV.redo[l.id]; n++; } }
    else if (dub) {
      if (cur && !rvOff(cur)) return;
      const en = l.en || (i === 0 ? text : "");
      if (l.kind !== "speech" && !en) return;
      RV.redo[l.id] = l.kind === "speech" ? { en: "" } : { en, typed: true }; n++;
    } else if (voiced || l.outcome === "removed") { if (!cur || !cur.keep) { RV.redo[l.id] = { keep: true }; n++; } }
    else if (cur) { delete RV.redo[l.id]; n++; }
  });
  if (n) { rvRedoButton(); toast(dub ? "It's dubbed when you press “↻ Redo” at the top" : "It's left in the original when you press “↻ Redo” at the top"); }
  return n > 0;
}
// Remove: nobody speaks there, neither the dub nor the original voice (the music and the effects
// stay). On a finished dub it goes on the Redo list; before the dub it is one of your choices.
// Again, it's put back.
function rvRemoveLines(ls) {
  const open = ls.filter((l) => !rvLineLocked(l) && !l.missing && l.kind !== "english");
  if (!open.length) return;
  if (RV.data.redub) {
    if (!RV.data.redo_lines) return;
    const now = open.filter((l) => l.outcome !== "removed" || RV.redo[l.id]), undo = now.length && now.every((l) => RV.redo[l.id] && RV.redo[l.id].remove);
    now.forEach((l) => {
      if (undo || l.outcome === "removed") delete RV.redo[l.id]; else RV.redo[l.id] = { remove: true };
    });
    if (now.length) toast(undo ? "It stays as it is" : "Nobody speaks here once you press “↻ Redo” at the top: no English, and the original voice is taken out too");
    rvRedoButton();
  } else {
    const undo = open.every((l) => (RV.dec.lines[String(l.id)] || {}).remove);
    open.forEach((l) => {
      const mine = { ...(RV.dec.lines[String(l.id)] || {}) };
      if (undo) delete mine.remove; else { mine.remove = true; delete mine.keep; }
      if (Object.keys(mine).length) RV.dec.lines[String(l.id)] = mine; else delete RV.dec.lines[String(l.id)];
    });
    toast(undo ? "It's back in" : "Nobody speaks here in the dub: no English, and the original voice is taken out too");
    setDirty();
  }
  rvList(); rvInspector(); rvDraw();
}
const RV_REMOVE_TIP = "No English and no original voice here: nobody speaks. The music and the effects stay (Delete)";
function rvAfterChip(c) {
  const ls = rvAfterLines(c), k = esc(c.key), at = rvElsewhere(c);
  if (at) return `<span class="chip plain">With the line ${at}</span>`;
  if (!ls.length || !RV.data.redo_lines) return `<span class="chip plain">${ls.length ? "Dubbed" : "Kept"}</span>`;
  const voiced = ls.filter((l) => l.kind === "speech" && l.outcome !== "removed");
  if (ls.some((l) => RV.redo[l.id])) {
    const out = ls.every((l) => rvOff(RV.redo[l.id]));
    const tone = rvToneOf(ls);
    const chip = `<button class="chip mine" data-after="${k}" title="Click to undo">${out ? (ls.some((l) => RV.redo[l.id].remove) ? "✕ Removed on Redo" : `Left in ${esc(rvLangName())} on Redo`) : tone ? `↻ Revoiced ${esc(rvToneWord(tone))} on Redo` : "↻ Dubbed on Redo"}</button>`;
    return out || !voiced.length ? chip : `<div class="rv-after">${chip}${rvToneMenu(voiced, k)}</div>`;
  }
  if (voiced.length && voiced.every((l) => l.outcome === "japanese")) {
    return `<div class="rv-after"><button class="chip look" data-after="${k}" title="No take of it passed the check, so the original plays here. Click to voice it again">In ${esc(rvLangName())} · ↻ try again</button>${rvToneMenu(voiced, k)}</div>`;
  }
  if (voiced.length) {
    return `<div class="rv-after"><button class="chip dub" data-after="${k}" title="${RV_REMOVE_TIP}">Dubbed · ✕ remove</button>${rvToneMenu(voiced, k)}</div>`;
  }
  const now = ls.every((l) => l.missing) ? "Not dubbed" : ls.every((l) => l.outcome === "removed") ? "Removed" : "Kept";
  return `<button class="chip keep" data-after="${k}" title="Click to dub this line with the subtitle's English">${now} · ↻ dub it</button>`;
}
// Revoicing a dubbed line in another tone: the original line's delivery was wrong for it (a
// quiet line said angrily, a joke said flat). Redo voices it with the emotion chosen here in
// place of the original's; "as the original" just gives it a new take, and puts back the
// original's delivery after a tone was chosen before.
const RV_TONES = [["same", "the original's tone (new take)"], ["calm", "calm"], ["happy", "happy"], ["sad", "sad"],
  ["melancholic", "melancholic"], ["angry", "angry"], ["afraid", "afraid"], ["surprised", "surprised"], ["disgusted", "disgusted"]];
function rvToneWord(t) { return t === "same" ? "as the original" : t; }
function rvToneOf(ls) { const t = ls.map((l) => (RV.redo[l.id] || {}).tone).filter(Boolean); return t.length ? t[0] : ""; }
function rvToneMenu(ls, key) {
  const now = rvToneOf(ls), was = ls.map((l) => l.tone).find(Boolean) || "";
  const opts = RV_TONES.map(([v, w]) => `<option value="${v}" ${now === v ? "selected" : ""}>${esc(w)}${v === was ? " (now)" : ""}</option>`).join("");
  return `<select class="tone" data-tone="${esc(key)}" title="Voice this line again in another tone or emotion: it's redone when you press “↻ Redo” at the top">
    <option value="">${now ? "✕ Keep its tone" : was ? `🎭 Tone: ${esc(was)}` : "🎭 Revoice…"}</option>${opts}</select>`;
}
function rvSetTone(ls, tone) {
  for (const l of ls) {
    const cur = RV.redo[l.id] && !rvOff(RV.redo[l.id]) ? { ...RV.redo[l.id] } : null;
    if (tone) RV.redo[l.id] = { en: "", ...(cur || {}), tone };
    else if (cur) {
      delete cur.tone;
      if (cur.en || cur.other_voice || cur.typed) RV.redo[l.id] = cur; else delete RV.redo[l.id];
    }
  }
  if (tone) toast(`${ls.length > 1 ? `${ls.length} lines are` : "It's"} voiced again ${tone === "same" ? "as the original says it" : `sounding ${tone}`} when you press “↻ Redo” at the top`);
  rvRedoButton(); rvList(); rvInspector(); rvDraw();
}
function rvWireTone(box) {
  box.querySelectorAll("[data-tone]").forEach((x) => {
    x.onclick = (ev) => ev.stopPropagation();
    x.onchange = () => {
      const k = x.dataset.tone, id = Number(k);
      const c = RV.data.cues.find((q) => q.key === k);
      const ls = c && String(id) !== k ? rvAfterLines(c).filter((l) => l.kind === "speech" && l.outcome !== "removed")
        : RV.data.lines.filter((l) => l.id === id);
      rvSetTone(ls, x.value);
    };
  });
}
function rvAfterClick(key) {
  const c = RV.data.cues.find((x) => x.key === key);
  if (!c) return;
  const ls = rvAfterLines(c);
  if (ls.some((l) => RV.redo[l.id])) ls.forEach((l) => delete RV.redo[l.id]);
  else if (ls.length && ls.every((l) => l.kind === "speech" && l.outcome === "japanese")) {
    ls.forEach((l) => (RV.redo[l.id] = { en: "" }));
    toast("It's voiced again when you press “↻ Redo” at the top");
  } else if (ls.some((l) => l.kind === "speech" && l.outcome !== "removed")) {
    return rvRemoveLines(ls.filter((l) => l.kind === "speech"));
  } else {
    ls.forEach((l, i) => (RV.redo[l.id] = { en: (ls.length === 1 || i === 0 ? c.text : "") || l.en || "", typed: true }));
    toast("It's dubbed with the subtitle's English when you press “↻ Redo” at the top");
  }
  rvRedoButton(); rvList(); rvInspector(); rvDraw();
}
// Changing what a dubbed line says, right in the list: the English to voice, then Redo voices it.
// The film's own language by name ("Korean"), for the subtitle switch.
function rvLangName() {
  const code = ((RV.data && RV.data.subtitles) || {}).source_language || "ja";
  try { return new Intl.DisplayNames(["en"], { type: "language" }).of(code) || code; } catch (e) { return code; }
}
// Typing English is enough: the line goes on the Redo list with it (and off again if the
// English goes back to what it was). Before, the words had to be confirmed too.
function rvTypedEnglish(id, text) {
  const l = RV.data.lines.find((x) => x.id === Number(id)) || {}, en = (text || "").trim(), cur = RV.redo[id];
  const out = l.outcome === "removed";
  // (the same English counts for a line that isn't voiced now: typing "Yes?" for the "Yes?" you
  // took out dropped it from the list without a word)
  if (en && (en !== (l.en || "") || l.kind !== "speech")) RV.redo[id] = { ...(cur && !rvOff(cur) ? cur : {}), en, typed: true };
  else if (cur && out && !rvOff(cur)) RV.redo[id] = { ...cur, en: "" };  // back in, with the English it had
  else if (cur && cur.typed && !cur.other_voice && !cur.tone) delete RV.redo[id];
  else if (cur && !rvOff(cur)) cur.en = "";
  rvRedoButton(); rvDraw();
}
function rvEnglishHere(l) {
  const pending = RV.redo[l.id], kept = l.kind !== "speech";
  const remove = `<button class="sm ghost" data-lremove="${l.id}" title="${RV_REMOVE_TIP}">✕ Remove</button>`;
  if (rvOff(pending)) {
    return `<span class="row" style="gap:6px;align-items:center"><span class="chip plain">${esc(rvOffWords(pending))}</span>
      <button class="sm ghost" data-lundo="${l.id}">Undo</button></span>`;
  }
  if (RV.editing === l.id) {
    return `<span class="said-edit"><textarea rows="2" data-ledit-text="${l.id}" placeholder="${l.outcome === "removed" && l.en ? `Leave it empty to say “${esc(l.en)}” again` : kept ? `English to dub it with (it's in ${esc(rvLangName())} now)` : "What the dub should say here"}">${esc((pending && pending.en) || (kept ? "" : l.en) || "")}</textarea>
      <span class="row" style="gap:6px"><button class="sm primary" data-ledit-ok="${l.id}">Done</button>
        <button class="sm ghost" data-ledit-cancel="${l.id}">Cancel</button>
        <span class="small muted">On the Redo list as soon as you type.</span></span></span>`;
  }
  if (pending) {
    return `<span class="row" style="gap:6px;align-items:center"><span class="chip dub">↻ Will be redone${pending.tone ? ` ${esc(pending.tone === "same" ? "as the original says it" : `sounding ${pending.tone}`)}` : ""}${pending.en ? `: “${esc(pending.en)}”` : ""}</span>
      <button class="sm ghost" data-ledit="${l.id}">✎ Change English</button><button class="sm ghost" data-lundo="${l.id}">Don't redo</button></span>`;
  }
  if (l.outcome === "removed") {
    return `<span class="row" style="gap:6px"><span class="chip plain">Removed: nobody speaks here</span>
      <button class="sm ghost" data-ledit="${l.id}" title="Put it back in the dub: it's voiced with the English it had, or what you type">✎ Dub it again</button></span>`;
  }
  if (l.missing) {
    return `<span class="row" style="gap:6px"><span class="chip look">No voice was found under this subtitle</span>
      <button class="sm ghost" data-ledit="${l.id}" title="Type English for this subtitle and it's dubbed when you press Redo">✎ Type English to dub it</button></span>`;
  }
  if (kept) {
    return `<span class="row" style="gap:6px"><span class="chip look">Kept in ${esc(rvLangName())}</span>
      <button class="sm ghost" data-ledit="${l.id}" title="Type English for this line and it's dubbed when you press Redo">✎ Type English to dub it</button>${remove}</span>`;
  }
  return `<span class="row" style="gap:6px"><button class="sm ghost" data-ledit="${l.id}" title="Change what the dub says here, then voice just this line again">✎ Change English</button>
    ${remove}<button class="sm ghost" data-lkeep="${l.id}" title="Leave this line in ${esc(rvLangName())}: the original voice plays (K)">Keep in ${esc(rvLangName())}</button></span>`;
}
function rvVoiceRows() {
  const sp = RV.data.speakers;
  if (!sp.length) return `<div class="rv-empty">No speakers found yet.</div>`;
  return sp.map((s) => {
    const sel = RV.sel && RV.sel.type === "speaker" && RV.sel.id === s.id;
    const sex = s.age === "child" ? "Child" : s.gender === "male" ? "Man" : s.gender === "female" ? "Woman" : "Man or woman unsure";
    const borrowed = /^voice of|^generic voice/.test(s.voice);
    const num = s.name.match(/^Character\s+(\d+)$/);
    const initials = num ? num[1] : s.name.split(/\s+/).map((w) => w[0]).join("").slice(0, 2).toUpperCase();
    return `<div class="vrow ${sel ? "sel" : ""}" data-spk="${esc(s.id)}">
      <span class="vav" style="background:${rvColor(s.id)}">${esc(initials)}</span>
      <div><div class="vname">${esc(s.name)}</div><div class="vmeta"><span>${sex}${s.age && s.age !== "child" ? ` · ${esc(s.age)}` : ""}</span>
        <span>${s.lines} line${s.lines === 1 ? "" : "s"} · ${dur(s.seconds)}</span><span>${esc(s.voice)}</span></div></div>
      <div class="row">${s.sample ? `<button class="vplay" data-sample="${esc(s.sample)}" title="Play a sample of the original voice">▶</button>` : ""}
        ${s.moved_here ? `<span class="chip look">${s.moved_here} moved here</span>` : ""}${borrowed || !s.gender ? `<span class="chip look">Check</span>` : ""}</div></div>`;
  }).join("");
}
function rvRulesHtml() {
  const r = RV.data.rules || {}, habits = { romaji_lyrics: true, italic_quoted_lyrics: true, tilde_signs: true, narrator_dubbed: true, ...(r.habits || {}) };
  const names = {
    romaji_lyrics: ["Romaji lines are lyrics", "A subtitle written in romanised Japanese is a song."],
    italic_quoted_lyrics: ["Italics in quotation marks are lyrics", "Over singing, such a subtitle keeps the original."],
    tilde_signs: ["“~ text ~” is a sign", "Shown on screen, not spoken."],
    narrator_dubbed: ["The narrator's opening is dubbed", "Subtitled lines inside the shared opening are dubbed."],
  };
  const regs = r.regions || [];
  return `<div class="switch"><div style="flex:1"><b>Review this show</b><small>When to stop before dubbing its episodes.</small></div>
      <select id="rvRuleMode"><option value="">Use the default</option><option value="off">Off</option><option value="unsure">When unsure</option><option value="always">Always</option></select></div>
    ${Object.entries(names).map(([k, [t, s]]) => `<label class="switch"><input type="checkbox" data-habit="${k}" ${habits[k] ? "checked" : ""}>
      <span><b>${t}</b><small>${s}</small></span></label>`).join("")}
    <div class="rv-empty" style="padding:10px 10px 4px"><b style="color:var(--text)">Openings, endings and songs for every episode</b><br>
      Mark one as Opening or Ending and keep it: it is kept in every episode of this show, wherever the same music plays.
      For a song, tick "Keep it in every episode of this show".</div>
    ${regs.map((x) => `<div class="frow"><span class="rv-time muted">${fmtT(x.start, false)}</span><div><b>${esc(x.label || x.kind)} · ${x.seconds} s</b>
      <span class="d">set on ${esc(x.episode || "")}</span> <button class="small" data-unrule="${esc(x.id)}">Remove</button></div></div>`).join("")}`;
}
function rvListWire() {
  const box = $("#rvList"), d = RV.data;
  box.onmouseenter = () => (RV.listHover = true);
  box.onmouseleave = () => (RV.listHover = false);
  box.querySelectorAll(".srow").forEach((row) => (row.onclick = (ev) => {
    if (ev.target.closest("button, textarea")) return;
    const a = Number(row.dataset.a), b = Number(row.dataset.b);
    if (ev.shiftKey && RV.anchor) {
      // Shift-click: every line from the last clicked row to this one, for one speaker change.
      const lo = Math.min(RV.anchor[0], a), hi = Math.max(RV.anchor[1], b);
      RV.multi = new Set(RV.data.lines.filter((l) => (l.kind === "speech" || l.kind === "song") && l.start >= lo - 0.05 && l.end <= hi + 0.05)
        .map((l) => l.id));
      window.getSelection && window.getSelection().removeAllRanges();
      rvList();
      if (RV.multi.size > 1) toast(`${plural(RV.multi.size, "line")} selected: choose a speaker for all of them (a number key, or a line's speaker menu). Esc clears.`);
      return;
    }
    RV.anchor = [a, b];
    RV.multi = null;
    RV.sel = { type: "cue", id: row.dataset.key };
    rvSeek(Number(row.dataset.a));
    rvList(); rvInspector();
  }));
  box.querySelectorAll("[data-ledit]").forEach((b) => (b.onclick = () => {
    RV.editing = Number(b.dataset.ledit);
    RV.editWas = RV.redo[RV.editing] ? { ...RV.redo[RV.editing] } : null;
    const l = RV.data.lines.find((x) => x.id === RV.editing);
    if (l && l.outcome === "removed" && !RV.redo[l.id]) RV.redo[l.id] = { en: "" };  // back in, with the English it had
    rvRedoButton(); rvList();
    const t = box.querySelector(`[data-ledit-text="${RV.editing}"]`);
    if (t) { t.focus(); t.setSelectionRange(t.value.length, t.value.length); }
  }));
  const cancelEdit = () => {
    const id = RV.editing;
    if (id != null) { if (RV.editWas) RV.redo[id] = RV.editWas; else delete RV.redo[id]; }
    RV.editing = null; rvRedoButton(); rvList(); rvInspector(); rvDraw();
  };
  box.querySelectorAll("[data-ledit-cancel]").forEach((b) => (b.onclick = cancelEdit));
  box.querySelectorAll("[data-ledit-ok]").forEach((b) => (b.onclick = () => {
    const id = Number(b.dataset.leditOk);
    RV.editing = null;
    rvRedoButton(); rvList(); rvInspector(); rvDraw();
    if (RV.redo[id]) toast("On the Redo list: press “↻ Redo” at the top to voice it");
  }));
  box.querySelectorAll("[data-ledit-text]").forEach((t) => (t.oninput = () => rvTypedEnglish(Number(t.dataset.leditText), t.value)));
  box.querySelectorAll("[data-lundo]").forEach((b) => (b.onclick = () => {
    delete RV.redo[Number(b.dataset.lundo)]; rvRedoButton(); rvList(); rvInspector(); rvDraw();
  }));
  box.querySelectorAll("[data-lremove]").forEach((b) => (b.onclick = () => {
    rvRemoveLines(RV.data.lines.filter((l) => l.id === Number(b.dataset.lremove)));
  }));
  box.querySelectorAll("[data-lkeep]").forEach((b) => (b.onclick = () => {
    rvRedoChoice(RV.data.lines.filter((l) => l.id === Number(b.dataset.lkeep)), false); rvList(); rvInspector(); rvDraw();
  }));
  box.querySelectorAll("[data-ledit-text]").forEach((t) => (t.onkeydown = (ev) => {
    if (ev.key === "Enter" && !ev.shiftKey) { ev.preventDefault(); box.querySelector(`[data-ledit-ok="${t.dataset.leditText}"]`).click(); }
    if (ev.key === "Escape") cancelEdit();
  }));
  box.querySelectorAll("[data-after]").forEach((b) => (b.onclick = (ev) => { ev.stopPropagation(); rvAfterClick(b.dataset.after); }));
  rvWireTone(box);
  box.querySelectorAll("[data-cycle]").forEach((b) => (b.onclick = () => {
    const k = b.dataset.cycle, now = RV.dec.cues[k], q = RV.data.cues.find((c) => c.key === k);
    if (q && rvGuard(q.start, q.end)) return;
    if (!now) RV.dec.cues[k] = "keep"; else if (now === "keep") RV.dec.cues[k] = "dub"; else delete RV.dec.cues[k];
    setDirty(); rvList(); rvInspector(); rvDraw();
  }));
  box.querySelectorAll(".who").forEach((b) => (b.onclick = (ev) => { if (d.editable) rvWhoMenu(ev, Number(b.dataset.line)); else toast(RV_READONLY); }));
  const all = $("#rvAll");
  if (all) all.onclick = (e) => { e.preventDefault(); RV.spk = null; rvList(); };
  box.querySelectorAll(".vrow").forEach((row) => (row.onclick = (ev) => {
    if (ev.target.closest("button")) return;
    RV.sel = { type: "speaker", id: row.dataset.spk }; rvList(); rvInspector();
  }));
  box.querySelectorAll("[data-sample]").forEach((b) => (b.onclick = () => {
    const a = new Audio(`/api/profiles/${encodeURIComponent(d.job.profile)}/ref?file=${encodeURIComponent(b.dataset.sample)}`);
    a.play().catch(() => toast("Couldn't play the sample"));
  }));
  box.querySelectorAll("[data-flag]").forEach((row) => (row.onclick = () => rvGoFlag(Number(row.dataset.flag))));
  box.querySelectorAll(".vfm[data-m]").forEach((row) => (row.onclick = () => rvGoMoment(Number(row.dataset.m))));
  box.querySelectorAll("[data-tick]").forEach((b) => (b.onclick = (e) => { e.stopPropagation(); rvTick(Number(b.dataset.tick)); }));
  box.querySelectorAll("[data-ab]").forEach((b) => (b.onclick = (e) => { e.stopPropagation(); rvAB(Number(b.dataset.ab)); }));
  box.querySelectorAll("[data-vgroup]").forEach((b) => (b.onclick = () => { RV.vgroup = b.dataset.vgroup; RV.m = -1; rvList(); box.scrollTop = 0; }));
  box.querySelectorAll("[data-region]").forEach((row) => (row.onclick = () => {
    const r = regionsNow().find((x) => x.id === row.dataset.region);
    RV.sel = { type: "region", id: r.id }; rvSeek(r.start); rvList(); rvInspector();
  }));
  box.querySelectorAll("[data-kept-line], [data-kept-cue]").forEach((row) => (row.onclick = () => {
    RV.sel = row.dataset.keptLine ? { type: "line", id: Number(row.dataset.keptLine) } : { type: "cue", id: row.dataset.keptCue };
    rvSeek(Number(row.dataset.a)); rvList(); rvInspector();
  }));
  const mode = $("#rvRuleMode");
  if (mode) {
    mode.value = (d.rules || {}).review || "";
    mode.onchange = () => rvSaveRules({ review: mode.value });
    box.querySelectorAll("[data-habit]").forEach((cb) => (cb.onchange = () => {
      const habits = {};
      box.querySelectorAll("[data-habit]").forEach((x) => (habits[x.dataset.habit] = x.checked));
      rvSaveRules({ habits });
    }));
    box.querySelectorAll("[data-unrule]").forEach((b) => (b.onclick = () => {
      if (confirm("Remove this opening/ending rule? Later episodes won't look for it.")) rvSaveRules({ remove_regions: [b.dataset.unrule] });
    }));
  }
}
async function rvSaveRules(body) {
  try {
    await api(`/profiles/${encodeURIComponent(RV.data.job.profile)}/rules`, { method: "PUT", body });
    const r = await api(`/profiles/${encodeURIComponent(RV.data.job.profile)}/rules`);
    RV.data.rules = { review: r.review, habits: r.habits, regions: r.regions };
    toast("Saved for every episode of this show"); rvTabs(); rvList();
  } catch (e) { toast(e.message); }
}
// A flag is decided once you made any choice about what it covers: its subtitles, a region
// over it, or its lines' speaker.
function flagDecisions(f) {
  const a = f.start - 0.05, b = Math.max(f.end, f.start + 0.1) + 0.05, out = [];
  if (rvSpanLocked(f.start, Math.max(f.end, f.start + 0.3))) out.push("Reviewed");
  for (const [k, v] of Object.entries(RV.dec.cues)) {
    const q = RV.data.cues.find((c) => c.key === k);
    if (q && overlap(q.start, q.end, a, b) > 0) out.push(v === "keep" ? "Keep original" : "Dub it");
  }
  for (const r of RV.dec.regions) {
    if (r.source === "hidden" || overlap(r.start, r.end, a, b) <= 0) continue;
    out.push(r.action === "dub" ? "Dub it" : r.kind === "song" ? "Song" : "Keep original");
  }
  if (f.lines.some((id) => (RV.dec.lines[String(id)] || {}).character)) out.push("Speaker");
  if (f.lines.some((id) => (RV.dec.lines[String(id)] || {}).en)) out.push("Your English");
  if (f.lines.some((id) => RV.redo && RV.redo[id])) out.push("Redo");
  return out;
}
function flagDecided(f) { return flagDecisions(f).length > 0; }
function flagDecision(f) { return [...new Set(flagDecisions(f))].join(", "); }

// Keep, dub or song for a stretch with no subtitle of its own (a line, a flag): your region over it.
function spanChoice(a, b) {
  const r = RV.dec.regions.find((x) => x.source === "user" && x.start <= a + 0.01 && x.end >= b - 0.01);
  return r ? (r.action === "dub" ? "dub" : r.kind === "song" ? "song" : "keep") : "";
}
function setSpan(a, b, choice) {
  if (rvGuard(a, b)) return;
  RV.dec.regions = RV.dec.regions.filter((x) => !(x.source === "user" && x.start >= a - 0.01 && x.end <= b + 0.01));
  if (choice) {
    const r = addRegion(a, b, choice === "song" ? "song" : "ignore");
    if (r) r.action = choice === "dub" ? "dub" : "keep";
  }
  setDirty(); rvInspector(); rvList(); rvDraw();
}
function spanButtons(a, b) {
  const c = spanChoice(a, b);
  return `<div class="row"><button class="btn-keep ${c === "keep" ? "on" : ""}" data-span="keep">Keep original</button>
    <button class="btn-dub ${c === "dub" ? "on" : ""}" data-span="dub">Dub it</button>
    <button class="btn-keep ${c === "song" ? "on" : ""}" data-span="song">♪ It's a song</button>
    ${c ? `<button data-span="">Let Ai Dub decide</button>` : ""}</div>`;
}
function wireSpan(box, a, b, ln = null) {
  box.querySelectorAll("[data-span]").forEach((x) => (x.onclick = () => {
    if (ln && (x.dataset.span === "dub" || x.dataset.span === "keep") && !rvLineLocked(ln)) rvRedoChoice([ln], x.dataset.span === "dub");
    setSpan(a, b, x.dataset.span);
  }));
}

// A line's English: before the dub, your own instead of the translation; after it, what
// the dub says, with new English and Redo this line.
function englishRow(l, ed) {
  if (RV.data.redub) {
    const pending = RV.redo[l.id], kept = l.kind !== "speech", out = rvOff(pending);
    const can = ed && RV.data.redo_lines && l.kind !== "english";
    const cls = { dubbed: "dub", unclear: "keep", japanese: "look", kept: "plain", removed: "plain" }[l.outcome] || "plain";
    const label = l.missing ? "No line here yet" : l.outcome ? rvOutcomeLabel(l.outcome) : kept ? `Kept in ${rvLangName()}` : "";
    const hint = l.missing ? "Type English to dub this subtitle" : kept && l.outcome !== "removed" ? `Type English to dub this line (it's in ${rvLangName()} now)` : "New English for this line: it's voiced again with it";
    return `<span class="lab">Dub says</span><span class="said-box">
      ${label ? `<span class="chip ${cls}">${esc(label)}</span>` : ""}
      <span>${l.en && !kept ? `“${esc(l.en)}”` : l.outcome === "removed" && l.en ? `<i class="muted">nothing (it said “${esc(l.en)}”)</i>` : `<i class="muted">nothing: no English was voiced</i>`}</span>
      ${can && out ? `<span class="row" style="gap:6px"><span class="chip plain">${esc(rvOffWords(pending))}</span>
          <button class="sm ghost" data-unredo="${l.id}">Undo</button></span>` : ""}
      ${can && !out ? `<textarea data-redo-en="${l.id}" rows="2" placeholder="${esc(hint)}">${esc((pending && pending.en) || "")}</textarea>
        <span class="row" style="gap:6px" data-redo-state="${l.id}">${rvRedoState(l)}</span>
        ${l.kind === "speech" ? `<span class="muted">Voice: ${esc(voiceFrom(l.voice_note || ""))}</span>
        ${/^house voice/.test(l.voice_note || "") ? "" : `<span class="row"><button class="sm ${pending && pending.other_voice ? "primary" : ""}" data-other="${l.id}"
          title="Voice it from ${/^own line/.test(l.voice_note || "") ? "the speaker's usual voice" : "this line's own clip"} instead">${pending && pending.other_voice ? "✓ Other voice" : "Try the other voice"}</button>
          ${l.end - l.start >= 1.5 ? `<button class="sm ghost" data-asvoice="${l.id}" title="This line's original audio becomes the clip ${esc(whoLabel(lineWho(l)))} is voiced from, here and in later episodes">Make this line ${esc(whoLabel(lineWho(l)))}'s voice</button>` : ""}</span>`}` : ""}` : ""}</span>`;
  }
  if (!ed || !(l.missing || l.kind === "speech" || l.kind === "song" || l.kind === "wordless")) return "";
  const gone = (RV.dec.lines[String(l.id)] || {}).remove;
  const remove = l.missing ? "" : `<button class="sm ghost" data-remove="${l.id}" title="${RV_REMOVE_TIP}">${gone ? "↶ Put it back" : "✕ Remove this line"}</button>`;
  if (gone) return `<span class="lab">English</span><span class="row" style="gap:6px"><span class="chip plain">Removed: nobody speaks here in the dub</span>${remove}</span>`;
  return `<span class="lab">English</span><span><textarea data-en-pre="${l.id}" rows="2"
    placeholder="Ai Dub translates this line. Type here to use your own English instead.">${esc((RV.dec.lines[String(l.id)] || {}).en || "")}</textarea>${remove}</span>`;
}
function rvRedoState(l) {
  const pending = RV.redo[l.id], kept = l.kind !== "speech" && l.outcome !== "removed";
  const take = l.outcome === "removed" || l.missing ? "" : `<button class="sm ghost" data-remove="${l.id}" title="${RV_REMOVE_TIP}">✕ Remove</button>`;
  const tone = l.kind === "speech" && l.outcome !== "removed" ? rvToneMenu([l], String(l.id)) : "";
  if (pending) {
    const how = [pending.en ? "with this English" : "", pending.tone ? (pending.tone === "same" ? "as the original says it" : `sounding ${pending.tone}`) : ""].filter(Boolean).join(", ");
    return `<span class="chip dub">✓ Will be redone${how ? ` ${how}` : ""}</span><button class="sm ghost" data-unredo="${l.id}">Don't redo</button>${tone}${take}`;
  }
  if (kept) return `<span class="small muted">Once you type, it's on the Redo list.</span>${take}`;
  return `<button class="sm" data-redo="${l.id}">${l.outcome === "removed" ? "↻ Dub it again" : "↻ Redo this line"}</button>${tone}${take}`;
}
function rvWireRedoState(box) {
  rvWireTone(box);
  box.querySelectorAll("[data-redo]").forEach((b) => (b.onclick = () => {
    const id = Number(b.dataset.redo), t = box.querySelector(`[data-redo-en="${id}"]`);
    RV.redo[id] = { en: t ? t.value.trim() : "" };
    rvRedoButton(); rvInspector(); rvList(); rvDraw();
  }));
  box.querySelectorAll("[data-unredo]").forEach((b) => (b.onclick = () => {
    delete RV.redo[Number(b.dataset.unredo)];
    rvRedoButton(); rvInspector(); rvList(); rvDraw();
  }));
  box.querySelectorAll("[data-remove]").forEach((b) => (b.onclick = () => {
    rvRemoveLines(RV.data.lines.filter((l) => l.id === Number(b.dataset.remove)));
  }));
}
function wireEnglish(box) {
  box.querySelectorAll("[data-en-pre]").forEach((t) => {
    t.oninput = () => {
      const key = t.dataset.enPre, mine = { ...(RV.dec.lines[key] || {}) };
      if (t.value.trim()) mine.en = t.value; else delete mine.en;
      if (Object.keys(mine).length) RV.dec.lines[key] = mine; else delete RV.dec.lines[key];
      setDirty();
    };
    t.onchange = () => { rvList(); rvDraw(); };
  });
  box.querySelectorAll("[data-redo-en]").forEach((t) => {
    t.oninput = () => {
      const id = Number(t.dataset.redoEn), l = RV.data.lines.find((x) => x.id === id), st = box.querySelector(`[data-redo-state="${id}"]`);
      rvTypedEnglish(id, t.value);
      if (st && l) { st.innerHTML = rvRedoState(l); rvWireRedoState(st); }
    };
    t.onchange = () => rvList();
  });
  rvWireRedoState(box);
  box.querySelectorAll("[data-asvoice]").forEach((b) => (b.onclick = async () => {
    const id = Number(b.dataset.asvoice), l = RV.data.lines.find((x) => x.id === id);
    b.disabled = true;
    try {
      const r = await api(`/jobs/${RV.id}/lines/${id}/as-voice`, { body: { character: lineWho(l) || "" } });
      const open = r.usual.filter((x) => { const o = RV.data.lines.find((y) => y.id === Number(x)); return !o || !rvLineLocked(o); });
      for (const x of [id, ...open]) RV.redo[x] = { ...(RV.redo[x] || { en: "" }) };
      const shut = r.usual.length - open.length;
      toast(`${r.message}: ${open.length + 1 > 1 ? `${open.length + 1} lines` : "the line"} put on the Redo list`
        + (shut ? ` (${shut} in reviewed parts left as they are)` : ""));
      rvRedoButton(); rvInspector(); rvList(); rvDraw();
    } catch (e) { toast(e.message); b.disabled = false; }
  }));
  box.querySelectorAll("[data-other]").forEach((b) => (b.onclick = () => {
    const id = Number(b.dataset.other), t = box.querySelector(`[data-redo-en="${id}"]`);
    const was = RV.redo[id] || { en: t ? t.value.trim() : "" };
    RV.redo[id] = { ...was, other_voice: !was.other_voice };
    rvRedoButton(); rvInspector(); rvList(); rvDraw();
  }));
}
// Where a dubbed line's voice came from, in words.
function voiceFrom(note) {
  const mine = /your choice/.test(note) ? " (your choice)" : "";
  if (/^house voice/.test(note)) return note;
  if (/^own line/.test(note)) return `this line's own clip${mine}`;
  if (/^(voice of|generic voice)/.test(note)) return note;
  return `the speaker's usual voice${mine}`;
}
function rvRedoButton() {
  redoSync(RV);
  const b = $("#rvRedo");
  if (!b) return;
  const n = Object.keys(RV.redo).length;
  b.hidden = !n;
  b.textContent = `↻ Redo ${n} line${n === 1 ? "" : "s"} ›`;
}
async function rvRedoLines() {
  for (const id of Object.keys(RV.redo)) {
    const l = RV.data.lines.find((x) => x.id === Number(id));
    if (l && rvLineLocked(l)) delete RV.redo[id];
  }
  rvRedoButton();
  const ids = Object.keys(RV.redo);
  if (!ids.length) return;
  const changes = {};
  let removed = 0, left = 0, mute = 0;
  for (const id of ids) {
    const l = RV.data.lines.find((x) => x.id === Number(id)) || {};
    if (RV.redo[id].remove) { changes[id] = { remove: true }; removed++; continue; }
    if (RV.redo[id].keep) { changes[id] = { keep: true }; left++; continue; }
    if (l.kind && l.kind !== "speech" && !RV.redo[id].en && !l.en) { mute++; continue; }  // kept, and nothing typed to say
    const ch = {};
    if (RV.redo[id].en) ch.en = RV.redo[id].en;
    const who = RV.redo[id].character || (RV.dec.lines[id] || {}).character;
    if (who) ch.character = who;
    if (RV.redo[id].other_voice) ch.other_voice = true;
    if (RV.redo[id].tone) ch.tone = RV.redo[id].tone;
    changes[id] = ch;
  }
  const voiced = Object.keys(changes).length - removed - left;
  if (!voiced && !removed && !left) return toast("Type English for the lines kept in the original first");
  const what = [voiced ? `Voice ${voiced} line${voiced === 1 ? "" : "s"} again${Object.values(changes).some((c) => c.en) ? " with your English" : ""}` : "",
    removed ? `${voiced ? "remove" : "Remove"} ${removed} line${removed === 1 ? "" : "s"} (nobody speaks there)` : "",
    left ? `${voiced || removed ? "leave" : "Leave"} ${left} line${left === 1 ? "" : "s"} in ${rvLangName()}` : ""].filter(Boolean).join(" and ");
  if (!confirm(`${what}? ` + (mute ? `(${mute} line${mute === 1 ? " has" : "s have"} no English yet and ${mute === 1 ? "stays" : "stay"} as ${mute === 1 ? "it is" : "they are"}.) ` : "")
    + "The original goes back while it's redone; every other line keeps its voice, so this takes minutes, not a whole redub.")) return;
  try {
    const r = await api(`/jobs/${RV.id}/lines/redo`, { body: { lines: changes } });
    redoSent(RV, Object.keys(changes)); RV.dirty = false;
    toast(r.message || "Redoing");
    location.hash = "#queue";
  } catch (e) { toast(e.message); }
}

// Next or previous flag, passing over those in reviewed sections (all of them, if that's all there is).
function rvStepFlag(dir) {
  if (RV.vf) {  // the check: Prev / Next walk the "To check" list, the moments not yet ticked first
    const all = rvMoments("check"), open = all.filter((i) => !rvMomentDone(i)), ids = open.length ? open : all, n = ids.length;
    if (!n) return;
    const at = dir > 0 ? ids.findIndex((i) => i > RV.m) : ids.length - 1 - ids.slice().reverse().findIndex((i) => i < RV.m);
    const i = ids[dir > 0 ? (at < 0 ? 0 : at) : (at >= n || at < 0 ? n - 1 : at)];
    rvGoMoment(i);
    const pos = $("#rvFlagPos");
    if (pos) pos.textContent = `To check ${ids.indexOf(i) + 1} of ${n}`;
    return;
  }
  const fs = RV.data.flags, n = fs.length;
  if (!n) return;
  for (let k = 1; k <= n; k++) {
    const i = (((RV.flag + dir * k) % n) + n) % n;
    if (!rvSpanLocked(fs[i].start, Math.max(fs[i].end, fs[i].start + 0.3))) return rvGoFlag(i);
  }
  rvGoFlag(((RV.flag + dir) % n + n) % n);
}
function rvGoFlag(i) {
  const f = RV.data.flags[i];
  if (!f) return;
  RV.flag = i;
  const reg = regionsNow().find((r) => f.lines.some((id) => r.lines && r.lines.includes(id)));
  const cue = RV.data.cues.find((q) => overlap(q.start, q.end, f.start, f.end) > 0);
  // A voice flag lists every line of that speaker: the one it points at is the line at its own time
  // (the first in the list can be minutes away, and K or D would then act on that one).
  const here = f.lines.map((id) => RV.data.lines.find((l) => l.id === id)).filter(Boolean)
    .find((l) => overlap(l.start, l.end, f.start - 0.05, f.end + 0.05) > 0);
  const lineId = here ? here.id : f.lines[0];
  RV.sel = (f.kind === "voice" || f.kind === "nosub" || f.kind === "heard") && f.lines.length ? { type: "line", id: lineId }
    : reg ? { type: "region", id: reg.id } : cue ? { type: "cue", id: cue.key }
    : f.lines.length ? { type: "line", id: lineId } : { type: "flag", id: i };
  RV.selFlag = i;
  RV.pendingShow = true;
  rvSeek(Math.max(0, f.start - 1));
  const pos = $("#rvFlagPos");
  if (pos) pos.textContent = `Needs a look ${i + 1} of ${RV.data.flags.length}`;
  rvList();
  rvInspector();
}

// Speaker menu ------------------------------------------------------------------------------------------
// Faster speaker changes: keys 1–9 give the selected line (or every line selected with
// shift-click) to the episode's nine most-heard speakers, numbered in this menu; after a change,
// the other lines of that voice in the same scene can follow with one click.
function rvTopSpeakers() { return RV.data.speakers.slice(0, 9); }
function rvSelectedLines(lineId) {
  // The lines a speaker change applies to: the shift-click range, if this line is in it.
  const many = RV.multi && RV.multi.size > 1 && (lineId == null || RV.multi.has(lineId)) ? [...RV.multi] : lineId != null ? [lineId] : [];
  return many.map((id) => RV.data.lines.find((l) => l.id === id)).filter((l) => l && !rvLineLocked(l));
}
function rvSetWho(ids, character) {
  for (const id of ids) {
    const key = String(id), mine = { ...(RV.dec.lines[key] || {}) };
    if (character) mine.character = character; else delete mine.character;
    if (Object.keys(mine).length) RV.dec.lines[key] = mine; else delete RV.dec.lines[key];
    // On a finished dub a new speaker only takes effect once the line is voiced again: put it on
    // the list for Redo, which voices just these lines (a whole redub isn't needed for this).
    if (RV.data.redub && RV.data.redo_lines) RV.redo[key] = { ...(RV.redo[key] || { en: "" }) };
  }
  if (RV.data.redub && RV.data.redo_lines) rvRedoButton();
}
function rvGiveTo(lines, character) {
  // Give these lines to `character`, then offer the rest of the voice they came from in this scene.
  if (!lines.length) return;
  const was = lines.length === 1 ? lineWho(lines[0]) : null;
  rvSetWho(lines.map((l) => l.id), character);
  setDirty(); rvClosePop(); rvList(); rvInspector(); rvDraw();
  if (lines.length > 1) toast(`${plural(lines.length, "line")} given to ${whoLabel(character)}`);
  else if (character) rvOfferSameVoice(lines[0], was, character);
}
function rvOfferSameVoice(ln, was, character) {
  // The other lines Ai Dub heard as the same voice (its own speaker label) in this scene, still
  // with the speaker this line had: most often the same person throughout the scene.
  document.querySelectorAll(".rv-also").forEach((x) => x.remove());
  if (!ln.speaker) return;
  const others = RV.data.lines.filter((l) => l.id !== ln.id && l.speaker === ln.speaker && l.scene === ln.scene
    && (l.kind === "speech" || l.kind === "song") && lineWho(l) === was && !rvLineLocked(l));
  if (!others.length) return;
  const bar = document.createElement("div");
  bar.className = "rv-also";
  bar.innerHTML = `<span>Also give the other ${plural(others.length, "line")} of this voice in this scene to <b>${esc(whoLabel(character))}</b>?</span>
    <button class="sm primary" data-also="yes">Move ${others.length === 1 ? "it" : "them"}</button><button class="sm ghost" data-also="no">No</button>`;
  document.body.appendChild(bar);
  const close = () => { clearTimeout(bar.timer); bar.remove(); };
  bar.querySelector('[data-also="yes"]').onclick = () => {
    close();
    rvSetWho(others.map((l) => l.id), character);
    setDirty(); rvList(); rvInspector(); rvDraw();
    toast(`${plural(others.length + 1, "line")} now ${whoLabel(character)}'s`);
  };
  bar.querySelector('[data-also="no"]').onclick = close;
  bar.timer = setTimeout(close, 12000);
}
function rvWhoMenu(ev, lineId) {
  rvClosePop();
  const l = RV.data.lines.find((x) => x.id === lineId);
  if (l && rvLineLocked(l)) return toast("🔒 This line is in a part marked reviewed. Unlock it to change it.");
  const targets = rvSelectedLines(lineId);
  const pop = document.createElement("div");
  pop.className = "rv-pop";
  const now = lineWho(l);
  const top = new Map(rvTopSpeakers().map((s, i) => [s.id, i + 1]));
  pop.innerHTML = (targets.length > 1 ? `<div class="muted small" style="padding:4px 8px">${plural(targets.length, "selected line")}:</div>` : "")
    + RV.data.speakers.map((s) => `<div class="pop-row"><button data-who="${esc(s.id)}">${top.has(s.id) ? `<kbd class="pop-key" title="Press ${top.get(s.id)} with the line selected">${top.get(s.id)}</kbd>` : `<span class="pop-key"></span>`}<span class="vdot" style="background:${rvColor(s.id)}"></span>${esc(s.name)}
      <span class="muted small">${s.gender === "male" ? "man" : s.gender === "female" ? "woman" : ""}</span>${s.id === now ? " ✓" : ""}</button>
      ${s.sample ? `<button class="pop-play" data-play="${esc(s.sample)}" title="Hear ${esc(s.name)}'s voice">▶</button>` : ""}</div>`).join("")
    + `<hr><button data-who="own">Its own voice (this line's audio)</button><button data-who="new">New speaker…</button>`
    + (targets.some((t) => (RV.dec.lines[String(t.id)] || {}).character) ? `<button data-who="undo">Back to Ai Dub's choice</button>` : "");
  document.body.appendChild(pop);
  const r = (ev.currentTarget || ev.target).getBoundingClientRect();
  pop.style.left = `${Math.min(window.innerWidth - 240, r.left)}px`;
  pop.style.top = `${Math.min(window.innerHeight - 330, r.bottom + 4)}px`;
  pop.querySelectorAll("[data-play]").forEach((b) => (b.onclick = (e) => {
    e.stopPropagation();
    rvPlaySample(b.dataset.play, b);
  }));
  pop.querySelectorAll("[data-who]").forEach((b) => (b.onclick = () => {
    const w = b.dataset.who;
    if (w === "undo") rvGiveTo(targets, "");
    else if (w === "new") {
      const name = prompt("Name for the new speaker", "");
      if (!name) return rvClosePop();
      rvGiveTo(targets, `new:${name.trim()}`);
    } else rvGiveTo(targets, w);
  }));
}
function rvNumberKey(n) {
  // 1–9: the selected line(s) to the nth most-heard speaker.
  const sp = rvTopSpeakers()[n - 1], s = RV.sel;
  if (!sp) return;
  let lineId = null;
  if (s && s.type === "line") lineId = s.id;
  else if (s && s.type === "cue") { const q = RV.data.cues.find((c) => c.key === s.id); const l = q && cueLine(q); lineId = l ? l.id : null; }
  const lines = rvSelectedLines(lineId);
  if (!lines.length) return toast("Select a line first (click it in the list)");
  rvGiveTo(lines, sp.id);
  if (lines.length === 1) toast(`Now ${sp.name}`);
}
const RV_READONLY = "Speakers can be changed while an episode waits for review, or once it's dubbed and not yet checked (then redub it).";
let rvSampleAudio = null;
function rvPlaySample(file, btn) {
  if (rvSampleAudio) { rvSampleAudio.pause(); if (rvSampleAudio.btn) rvSampleAudio.btn.textContent = "▶"; }
  if (rvSampleAudio && rvSampleAudio.file === file) { rvSampleAudio = null; return; }
  const a = new Audio(`/api/profiles/${encodeURIComponent(RV.data.job.profile)}/ref?file=${encodeURIComponent(file)}`);
  Object.assign(a, { file, btn });
  a.onended = () => { if (btn) btn.textContent = "▶"; rvSampleAudio = null; };
  if (btn) btn.textContent = "■";
  a.play().catch(() => { toast("Couldn't play the sample"); if (btn) btn.textContent = "▶"; });
  rvSampleAudio = a;
}
function rvClosePop() { document.querySelectorAll(".rv-pop").forEach((p) => p.remove()); }
document.addEventListener("click", (ev) => {
  // A click anywhere but in a menu or on what opened it closes the menu.
  if (!ev.target.closest || ev.target.closest(".rv-pop, .who, .rv-who-btn, #rvSpSame")) return;
  rvClosePop();
});

// Inspector ------------------------------------------------------------------------------------------------
// What's selected, if it lies in a reviewed section: shown read-only, with Unlock.
function rvSelLock() {
  const s = RV.sel, d = RV.data;
  if (!s) return null;
  if (s.type === "region") { const r = regionsNow().find((x) => x.id === s.id); return r ? rvSpanLocked(r.start, r.end) : null; }
  if (s.type === "cue") { const q = d.cues.find((x) => x.key === s.id); return q ? rvSpanLocked(q.start, q.end) : null; }
  if (s.type === "line") { const l = d.lines.find((x) => x.id === s.id); return l ? rvLockAt((l.start + l.end) / 2) : null; }
  if (s.type === "flag") { const f = d.flags[s.id]; return f ? rvSpanLocked(f.start, Math.max(f.end, f.start + 0.3)) : null; }
  return null;
}
function rvInspector() {
  const box = $("#rvIns");
  if (!box) return;
  const s = RV.sel;
  if (s && s.type === "lock") {
    const lock = RV.locks.find((x) => x.start === s.id);
    if (!lock) { RV.sel = null; return rvInspector(); }
    const n = RV.data.lines.filter((l) => l.kind === "speech" && rvLineLocked(l) && rvLockAt((l.start + l.end) / 2) === lock).length;
    box.innerHTML = `<h4>Reviewed ${fmtT(lock.start)} – ${fmtT(lock.end)} <span class="chip dub">🔒 locked</span></h4>
      <div class="grid"><span class="lab">Marked</span><span>${new Date(lock.at * 1000).toLocaleString()}</span>
        <span class="lab">Lines</span><span>${n} spoken line${n === 1 ? "" : "s"}</span></div>
      <p class="muted small" style="margin:8px 0 0">Nothing in it can be changed here, and its lines aren't voiced again.
        ${RV.data.redub ? "<b>Redub with these changes</b> keeps its English and voices as they are in this dub; only the rest is dubbed again." : "It's dubbed as you left it."}</p>
      ${RV.data.editable ? `<div class="row" style="margin-top:8px">${rvUnlockButtons(lock)}</div>` : ""}`;
    rvWireUnlock(box);
    return;
  }
  const lock = rvSelLock();
  rvInspectorBody(!!lock);
  if (lock) { box.insertAdjacentHTML("afterbegin", rvLockNote(lock)); rvWireUnlock(box); }
}
function rvInspectorBody(locked) {
  const box = $("#rvIns"), d = RV.data, s = RV.sel, ed = d.editable && !locked;
  if (!s && RV.tab === "check" && RV.vf) { box.innerHTML = rvCheckSummary(); return; }
  if (!s) {
    box.innerHTML = `<h4>Details</h4><div class="muted small">Click a region, a subtitle or a speaker to see why Ai Dub decided what it did${ed ? " and change it" : ""}.
      ${d.flags.length ? `Start with <a href="#" id="rvFirst">the first thing to check</a>.` : ""}</div>`;
    const f = $("#rvFirst");
    if (f) f.onclick = (e) => { e.preventDefault(); rvGoFlag(0); };
    return;
  }
  if (s.type === "region") {
    const r = regionsNow().find((x) => x.id === s.id);
    if (!r) { RV.sel = null; return rvInspector(); }
    const ai = r.source !== "user";
    box.innerHTML = `<h4>Region ${fmtT(r.start)} – ${fmtT(r.end)} <span class="chip ${r.action === "dub" ? "dub" : "keep"}">${r.action === "dub" ? "Dubbed" : esc(RV_KINDS[r.kind] || "Song")}</span>
        <span class="chip ${ai ? "plain" : "mine"}">${ai ? (r.edited ? "found by Ai Dub, changed by you" : "found by Ai Dub") : "your mark"}</span></h4>
      <div class="grid"><span class="lab">Type</span><select id="rvKind" ${ed ? "" : "disabled"}>${Object.entries(RV_KINDS).map(([k, t]) => `<option value="${k}" ${r.kind === k ? "selected" : ""}>${t}</option>`).join("")}</select>
        <span class="lab">From / to</span><span class="row"><input class="time" id="rvFrom" value="${fmtT(r.start)}" ${ed ? "" : "disabled"}> → <input class="time" id="rvTo" value="${fmtT(r.end)}" ${ed ? "" : "disabled"}>
          <span class="muted small">or drag the edges on the timeline</span></span></div>
      ${r.reasons ? `<ul>${r.reasons.map((x) => `<li>${esc(x)}</li>`).join("")}</ul>` : `<ul><li>Marked by you: everything inside keeps the original.</li></ul>`}
      ${ed ? `<div class="row"><button class="btn-keep ${r.action === "keep" ? "on" : ""}" id="rvKeep">Keep original</button>
        <button class="btn-dub ${r.action === "dub" ? "on" : ""}" id="rvDub">Dub it</button>
        ${!ai ? `<button id="rvRemove">Remove region</button>` : ""}</div>
        <div class="row" style="margin-top:6px"><span class="muted small">Grow to the</span><button class="sm" id="rvGrowB">‹ previous subtitle</button><button class="sm" id="rvGrowA">next subtitle ›</button></div>
        ${r.action === "keep" && ["opening", "ending", "song"].includes(r.kind) ? (ruleable(r)
          ? `<label class="row small" style="margin-top:8px"><input type="checkbox" id="rvRule" ${r.show_rule ? "checked" : ""}> Keep it in every episode of this show (Ai Dub finds the same music)</label>`
          : `<p class="muted small" style="margin:8px 0 0">A stretch this short is too little to find again in other episodes.</p>`) : ""}` : ""}`;
    if (!ed) return;
    $("#rvKind").onchange = (e) => { setRegion(r, { kind: e.target.value }); rvInspector(); rvDraw(); };
    const setTimes = () => {
      const a = parseT($("#rvFrom").value), b = parseT($("#rvTo").value);
      if (a == null || b == null || b <= a) return toast("Times look like 12:44.8");
      setRegion(r, { start: a, end: b }); rvInspector(); rvDraw();
    };
    $("#rvFrom").onchange = setTimes; $("#rvTo").onchange = setTimes;
    $("#rvKeep").onclick = () => { setRegion(r, { action: "keep" }, true); rvInspector(); rvDraw(); rvList(); };
    $("#rvDub").onclick = () => { setRegion(r, { action: "dub" }, true); rvInspector(); rvDraw(); rvList(); };
    if ($("#rvRemove")) $("#rvRemove").onclick = () => { removeRegion(r); rvInspector(); rvDraw(); rvList(); };
    if ($("#rvRule")) $("#rvRule").onchange = (e) => { setRegion(r, { show_rule: e.target.checked, label: RV_KINDS[r.kind] }); };
    $("#rvGrowB").onclick = () => rvGrow(r, -1);
    $("#rvGrowA").onclick = () => rvGrow(r, 1);
    return;
  }
  if (s.type === "cue" || s.type === "line") {
    const q = s.type === "cue" ? d.cues.find((x) => x.key === s.id) : null;
    const ln = s.type === "line" ? d.lines.find((l) => l.id === s.id) : q && cueLine(q);
    const [cls, label] = q ? cueState(q) : [ln && ln.kind === "speech" ? "dub" : "keep", ln && ln.kind === "speech" ? "Dub" : "Kept"];
    // Every line spoken under the subtitle, each with its own speaker: a subtitle two
    // people share needs both changeable.
    const lns = q ? (RV.data.redub ? rvRowLines(q) : linesIn(q.start, q.end).filter((l) => l.kind === "speech" || l.kind === "song" || l.missing)) : ln ? [ln] : [];
    const voice = (l) => {
      const who = lineWho(l);
      const name = `<span class="vdot" style="background:${rvColor(who)}"></span>${esc(whoLabel(who))}`;
      return `${ed ? `<button class="sm rv-who-btn" data-wl="${l.id}" title="Change whose voice says this line">${name} <span class="faint">▾</span></button>`
        : `<span class="row" style="gap:5px">${name}</span>`}${(RV.dec.lines[String(l.id)] || {}).character ? ` <span class="chip mine">your choice</span>` : ""}
        ${l.voice_note ? `<span class="muted small">${esc(l.voice_note)}</span>` : ""}`;
    };
    box.innerHTML = `<h4>${q ? "Subtitle" : "Line"} ${fmtT((q || ln).start)} <span class="chip ${cls}">${esc(label)}</span></h4>
      <div class="grid">
        ${q ? `<span class="lab">Subtitle</span><span>${q.italic ? `<i>${esc(q.text)}</i>` : esc(q.text)}</span>` : ""}
        ${lns.map((l) => `<span class="lab">${lns.length > 1 ? `Heard ${fmtT(l.start, false)}` : "Heard"}</span><span>${esc(l.source || "—")}</span>
          <span class="lab">Speaker</span><span class="row" style="gap:6px">${voice(l)}</span>${englishRow(l, ed)}`).join("")}
        ${ln ? `<span class="lab">Why</span><span class="muted small">${esc(rvWhy(q, ln))}</span>` : ""}
      </div>
      ${!ed && !locked && lns.length ? `<p class="muted small" style="margin:8px 0 0">${RV_READONLY}</p>` : ""}
      ${ed && q ? `<div class="row"><button class="btn-keep ${RV.dec.cues[q.key] === "keep" ? "on" : ""}" id="rvCKeep">Keep original</button>
        <button class="btn-dub ${RV.dec.cues[q.key] === "dub" ? "on" : ""}" id="rvCDub">Dub it</button>
        ${RV.dec.cues[q.key] ? `<button id="rvCAuto">Let Ai Dub decide</button>` : ""}
        <button id="rvCSong" title="Keep the original for this subtitle as part of a song; grow it to the next ones after">♪ It's a song</button></div>` : ""}
      ${ed && !q && ln ? spanButtons(+(ln.start - 0.05).toFixed(2), +(ln.end + 0.05).toFixed(2)) : ""}`;
    if (!ed) return;
    if (!q && ln) wireSpan(box, +(ln.start - 0.05).toFixed(2), +(ln.end + 0.05).toFixed(2), ln);
    box.querySelectorAll("[data-wl]").forEach((b) => (b.onclick = (ev) => rvWhoMenu(ev, Number(b.dataset.wl))));
    wireEnglish(box);
    if (q) {
      $("#rvCKeep").onclick = () => { rvRedoChoice(rvRowLines(q), false); RV.dec.cues[q.key] = "keep"; setDirty(); rvList(); rvInspector(); rvDraw(); };
      $("#rvCDub").onclick = () => { rvRedoChoice(rvRowLines(q), true, q.text); RV.dec.cues[q.key] = "dub"; setDirty(); rvList(); rvInspector(); rvDraw(); };
      if ($("#rvCAuto")) $("#rvCAuto").onclick = () => { delete RV.dec.cues[q.key]; setDirty(); rvList(); rvInspector(); rvDraw(); };
      $("#rvCSong").onclick = () => rvSongFromCue(q);
    }
    return;
  }
  if (s.type === "speaker") {
    const sp = rvSpeaker(s.id);
    if (!sp) { RV.sel = null; return rvInspector(); }
    const sex = sp.age === "child" ? "child" : sp.gender;
    box.innerHTML = `<h4><span class="vdot" style="background:${rvColor(sp.id)}"></span>${esc(sp.name)}</h4>
      <div class="grid">
        <span class="lab">Name</span><input type="text" id="rvSpName" value="${esc(sp.name)}" ${ed ? "" : "disabled"}>
        <span class="lab">Voice</span><div class="seg" id="rvSpSex">${[["male", "Man"], ["female", "Woman"], ["child", "Child"]].map(([v, t]) =>
          `<button data-v="${v}" class="${sex === v ? "on" : ""}" ${ed ? "" : "disabled"}>${t}</button>`).join("")}</div>
        <span class="lab">Age</span><div class="seg" id="rvSpAge">${[["young", "Young"], ["adult", "Adult"], ["senior", "Older"]].map(([v, t]) =>
          `<button data-v="${v}" class="${sp.age === v ? "on" : ""}" ${ed ? "" : "disabled"}>${t}</button>`).join("")}</div>
        <span class="lab">Dubbed with</span><span class="muted small">${esc(sp.voice)}</span>
      </div>
      <div class="row" style="margin-top:8px"><button id="rvSpLines">Show lines</button>
        ${ed && d.speakers.length > 1 ? `<button id="rvSpSame">Same person as…</button>` : ""}</div>
      <p class="muted small" style="margin:8px 0 0">Names, man / woman and merges are kept for every episode of this show.</p>`;
    $("#rvSpLines").onclick = () => { RV.spk = sp.id; RV.tab = "subs"; rvTabs(); rvList(); };
    if (!ed) return;
    const act = async (body, msg) => {
      try {
        await api(`/profiles/${encodeURIComponent(d.job.profile)}/characters/${encodeURIComponent(sp.id)}`, { body });
        const fresh = await api(`/jobs/${RV.id}/review`);
        RV.data.speakers = fresh.speakers; RV.data.lines = fresh.lines;
        if (msg) toast(msg);
        rvList(); rvInspector(); rvDraw();
      } catch (e) { toast(e.message); }
    };
    const name = $("#rvSpName");
    name.onchange = () => act({ action: "rename", name: name.value }, "Renamed");
    name.onkeydown = (e) => { if (e.key === "Enter") name.blur(); };
    $("#rvSpSex").querySelectorAll("button").forEach((b) => (b.onclick = () => act(b.dataset.v === "child"
      ? { action: "set", age: "child" } : { action: "set", gender: b.dataset.v, ...(sp.age === "child" ? { age: "young" } : {}) })));
    $("#rvSpAge").querySelectorAll("button").forEach((b) => (b.onclick = () => act({ action: "set", age: b.dataset.v })));
    const same = $("#rvSpSame");
    if (same) same.onclick = (ev) => {
      rvClosePop();
      const pop = document.createElement("div");
      pop.className = "rv-pop";
      pop.innerHTML = `<div class="muted small" style="padding:4px 8px">${esc(sp.name)} is the same person as:</div>` + d.speakers.filter((x) => x.id !== sp.id)
        .map((x) => `<button data-other="${esc(x.id)}"><span class="vdot" style="background:${rvColor(x.id)}"></span>${esc(x.name)}</button>`).join("");
      document.body.appendChild(pop);
      const r = (ev.currentTarget || ev.target).getBoundingClientRect();
      pop.style.left = `${Math.min(window.innerWidth - 240, r.left)}px`;
      pop.style.top = `${Math.max(8, r.top - 330)}px`;
      pop.querySelectorAll("[data-other]").forEach((b) => (b.onclick = () => {
        const other = rvSpeaker(b.dataset.other);
        rvClosePop();
        if (!confirm(`Merge ${other.name} into ${sp.name}? Their voice clips join ${sp.name}'s, for every episode of this show.`)) return;
        act({ action: "merge", other: other.id }, `${other.name} is now ${sp.name}`);
      }));
    };
    return;
  }
  if (s.type === "flag") {
    const f = d.flags[s.id];
    const span = f.end > f.start + 0.2;
    box.innerHTML = `<h4>${esc(f.title)}</h4><div class="muted small">${esc(f.detail)}</div>
      ${ed && span && f.kind !== "subtitles" ? spanButtons(f.start, f.end) : ""}`;
    if (ed && span && f.kind !== "subtitles") wireSpan(box, f.start, f.end);
  }
}

function rvWhy(q, ln) {
  // What will happen to this line, and why, in the same terms as its chip.
  const span = q || ln;
  if (q && RV.dec.cues[q.key]) return RV.dec.cues[q.key] === "keep" ? "You set this subtitle to keep the original." : "You set this subtitle to be dubbed.";
  const r = regionsNow().find((x) => overlap(x.start, x.end, span.start, span.end) > 0.5 * (span.end - span.start));
  if (r && r.source === "user" && r.end - r.start <= span.end - span.start + 0.5) {  // a choice for just this line
    return r.action === "dub" ? "You set this to be dubbed." : r.kind === "song" ? "You marked this as a song: it keeps the original."
      : "You set this to keep the original.";
  }
  if (r) {
    const who = r.source === "user" ? "your" : r.edited ? "Ai Dub's (changed by you)" : "Ai Dub's";
    return r.action === "dub" ? `Inside ${who} ${(RV_KINDS[r.kind] || "song").toLowerCase()} region, which you set to be dubbed.`
      : `Inside ${who} ${(RV_KINDS[r.kind] || "song").toLowerCase()} region: keeps the original.`;
  }
  if (ln.kept_why === RV_REMOVED) return "You removed this line: nobody speaks here, in either language. Type English for it to dub it again.";
  if (ln.missing) return "No voice was found under this subtitle. Type English for it, or press D, to dub it; the nearest speaker says it unless you choose another.";
  if (ln.kind === "song") return ln.kept_why || "Kept as a song.";
  if (ln.kind === "speech" && ln.fallback) return `Meant to be dubbed, but left in ${rvLangName()} in the finished dub: ${ln.fallback}.`;
  if (flaggedLine(ln.id)) return `Held notes over music (${ln.sung.toFixed(2)}): the lyrics check decides unless you choose.`;
  if (ln.kind === "speech" && RV.data.flags.some((f) => f.kind === "nosub" && f.lines.includes(ln.id)))
    return "No English subtitle here: translated from what was heard.";
  return ln.kind === "speech" ? "Spoken line: dubbed." : `Kept in the original. ${RV_KEPT_WHY[ln.kind] || "No words to dub"}.`;
}

// Timeline ---------------------------------------------------------------------------------------------------
function rvLaneY() {
  const ys = [];
  let y = 0;
  for (const [, h] of rvLanes()) { ys.push([y, h]); y += h + RV_GAP; }
  return { ys, height: y - RV_GAP };
}
function rvDraw() {
  const cv = $("#rvTl");
  if (!cv || !RV) return;
  const dpr = window.devicePixelRatio || 1, W = cv.clientWidth, { ys, height } = rvLaneY();
  cv.style.height = `${height}px`;
  if (cv.width !== Math.round(W * dpr) || cv.height !== Math.round(height * dpr)) { cv.width = Math.round(W * dpr); cv.height = Math.round(height * dpr); }
  const g = cv.getContext("2d");
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, W, height);
  const [v0, v1] = RV.view, X = (t) => ((t - v0) / (v1 - v0)) * W;
  const C = { line: rvCss("--line"), bar: rvCss("--bg"), muted: rvCss("--muted"), text: rvCss("--text"), accent: rvCss("--accent"),
    keep: rvCss("--keep") || rvCss("--warn"), dub: rvCss("--ok"), look: rvCss("--bad"), show: rvCss("--show"), keepBg: rvCss("--keep-bg"),
    showBg: rvCss("--show-bg"), mineBg: rvCss("--mine-bg") };
  for (let i = 1; i < ys.length; i++) { g.fillStyle = C.bar; rr(g, 0, ys[i][0], W, ys[i][1], 4); g.fill(); }
  // Ruler
  const span = v1 - v0, steps = [1, 2, 5, 10, 15, 30, 60, 120, 300, 600];
  const step = steps.find((s) => (s / span) * W >= 70) || 600;
  g.fillStyle = C.muted; g.font = "10.5px system-ui, sans-serif"; g.textAlign = "center";
  for (let t = Math.ceil(v0 / step) * step; t <= v1; t += step) {
    const x = X(t);
    g.textAlign = x < 18 ? "left" : x > W - 18 ? "right" : "center";
    g.fillText(fmtT(t, step < 1), x, 11);
    g.fillRect(x, 13, 1, 5);
  }
  g.textAlign = "center";
  const regs = regionsNow();
  const keptAt = (t) => regs.some((r) => r.action === "keep" && t >= r.start && t <= r.end);
  // Waveform
  const pk = RV.peaks, [wy, wh] = ys[1];
  if (pk) {
    const n = pk.peaks.length, mid = wy + wh / 2;
    for (let x = 0; x < W; x += 2) {
      const t0 = v0 + (x / W) * span, t1 = v0 + ((x + 2) / W) * span;
      let m = 0;
      for (let i = Math.floor(t0 / pk.step); i <= Math.min(n - 1, Math.floor(t1 / pk.step)); i++) m = Math.max(m, pk.peaks[i] || 0);
      const h = Math.max(1, (m / 100) * (wh / 2 - 2));
      g.fillStyle = keptAt(t0) ? C.keep : C.accent; g.globalAlpha = keptAt(t0) ? 0.75 : 0.6;
      g.fillRect(x, mid - h, 1.5, h * 2);
    }
    g.globalAlpha = 1;
  }
  // Keep original
  const [ky, kh] = ys[2];
  for (const r of regs.filter((x) => x.source !== "user")) {
    const x0 = X(r.start), x1 = X(r.end);
    if (x1 < 0 || x0 > W) continue;
    const shared = /shared|show rule/.test((r.reasons || []).join(" "));
    const col = r.action === "dub" ? C.muted : shared ? C.show : C.keep;
    g.fillStyle = r.action === "dub" ? "transparent" : shared ? C.showBg : C.keepBg;
    rr(g, x0, ky + 3, Math.max(2, x1 - x0), kh - 6, 4); g.fill();
    g.strokeStyle = col; g.lineWidth = 1; g.setLineDash(r.action === "dub" ? [4, 3] : []); g.stroke(); g.setLineDash([]);
    label(g, x0, x1, ky + kh / 2, `${r.action === "dub" ? "dubbed" : "♪ " + (RV_KINDS[r.kind] || "Song")}`, col);
    if (RV.sel && RV.sel.type === "region" && RV.sel.id === r.id) handles(g, x0, x1, ky, kh, col);
  }
  // Subtitles
  const [sy, sh] = ys[3];
  const colOf = { dub: C.dub, keep: C.keep, look: C.look, sign: C.muted, plain: C.muted, mine: C.accent };
  for (const q of RV.data.cues) {
    const x0 = X(q.start), x1 = X(q.end);
    if (x1 < 0 || x0 > W) continue;
    g.fillStyle = colOf[cueState(q)[0]]; g.globalAlpha = 0.85;
    rr(g, x0, sy + 6, Math.max(2, x1 - x0 - 1), sh - 12, 2); g.fill(); g.globalAlpha = 1;
    if (RV.sel && RV.sel.type === "cue" && RV.sel.id === q.key) { g.strokeStyle = C.text; g.lineWidth = 1.5; g.stroke(); }
  }
  g.fillStyle = C.look;
  for (const f of RV.data.flags) {
    const x = X(f.start);
    if (x < -6 || x > W + 6) continue;
    g.beginPath(); g.moveTo(x - 5, sy); g.lineTo(x + 5, sy); g.lineTo(x, sy + 7); g.closePath(); g.fill();
  }
  // Speakers
  const [py, ph] = ys[4];
  for (const ln of RV.data.lines) {
    if (ln.kind !== "speech" && ln.kind !== "song") continue;
    const x0 = X(ln.start), x1 = X(ln.end);
    if (x1 < 0 || x0 > W) continue;
    const who = lineWho(ln);
    g.fillStyle = rvColor(who); g.globalAlpha = ln.kind === "song" ? 0.35 : 0.8;
    rr(g, x0, py + 5, Math.max(2, x1 - x0 - 1), ph - 10, 2); g.fill(); g.globalAlpha = 1;
    if (RV.dec.lines[String(ln.id)] || ln.voice_note === "moved by pitch") { g.strokeStyle = C.text; g.lineWidth = 1; g.stroke(); }
    if (x1 - x0 > 60) label(g, x0, x1, py + ph / 2, whoLabel(who), C.text, true);
  }
  // Your marks
  const [my, mh] = ys[5];
  for (const r of regs.filter((x) => x.source === "user")) {
    const x0 = X(r.start), x1 = X(r.end);
    if (x1 < 0 || x0 > W) continue;
    g.fillStyle = C.mineBg; rr(g, x0, my + 3, Math.max(2, x1 - x0), mh - 6, 4); g.fill();
    g.strokeStyle = C.accent; g.setLineDash([4, 3]); g.stroke(); g.setLineDash([]);
    label(g, x0, x1, my + mh / 2, RV_KINDS[r.kind] || "keep", C.accent);
    if (RV.sel && RV.sel.type === "region" && RV.sel.id === r.id) handles(g, x0, x1, my, mh, C.accent);
  }
  if (RV.markIn != null) { g.fillStyle = C.accent; g.fillRect(X(RV.markIn), my, 2, mh); }
  if (RV.drag && RV.drag.kind === "new") {
    const a = Math.min(RV.drag.t0, RV.drag.t1), b = Math.max(RV.drag.t0, RV.drag.t1);
    g.fillStyle = C.mineBg; g.fillRect(X(a), my + 3, X(b) - X(a), mh - 6);
  }
  // Dub result (a finished dub)
  if (ys[6]) {
    const [oy, oh] = ys[6];
    const col = { dubbed: C.dub, unclear: rvCss("--warn"), japanese: C.look, kept: C.keep, removed: C.muted };
    for (const ln of RV.data.lines) {
      if (!ln.outcome) continue;
      const x0 = X(ln.start), x1 = X(ln.end);
      if (x1 < 0 || x0 > W) continue;
      g.fillStyle = col[ln.outcome] || C.muted; g.globalAlpha = ln.outcome === "kept" ? 0.45 : 0.9;
      rr(g, x0, oy + 5, Math.max(2, x1 - x0 - 1), oh - 10, 2); g.fill(); g.globalAlpha = 1;
      if (RV.redo && RV.redo[ln.id]) { g.strokeStyle = C.accent; g.lineWidth = 2; g.stroke(); }
    }
  }
  // Not reviewed yet: yellow over every lane, so what's left to watch stands out
  const top0 = ys[1][0], unCol = rvCss("--unrev");
  for (const [a, b] of rvOpenParts()) {
    const x0 = Math.max(0, X(a)), x1 = Math.min(W, X(b));
    if (x1 <= x0) continue;
    g.fillStyle = unCol; g.globalAlpha = 0.15; g.fillRect(x0, top0, x1 - x0, height - top0);
    g.globalAlpha = 1; g.fillRect(x0, top0 - 3, x1 - x0, 3);
  }
  // Reviewed sections: a band over every lane, and where the next one would start
  const okCol = C.dub;
  for (const x of RV.locks) {
    const x0 = X(x.start), x1 = X(x.end);
    if (x1 < 0 || x0 > W) continue;
    const top = ys[1][0], sel = RV.sel && RV.sel.type === "lock" && RV.sel.id === x.start;
    g.fillStyle = okCol; g.globalAlpha = sel ? 0.16 : 0.09;
    g.fillRect(x0, top, x1 - x0, height - top); g.globalAlpha = 1;
    g.fillRect(x0, top - 3, x1 - x0, 3);
    if (sel) { g.strokeStyle = okCol; g.lineWidth = 1.5; g.strokeRect(x0 + 0.75, top, x1 - x0 - 1.5, height - top - 0.75); }
    label(g, x0, x1, ys[1][0] + 9, "🔒 Reviewed", okCol, true);
  }
  if (RV.lockFrom != null) { const xf = X(RV.lockFrom); g.fillStyle = okCol; g.fillRect(xf - 1, ys[1][0] - 3, 2, height - ys[1][0] + 3); }
  // Playhead
  const xp = X(rvNow());
  if (xp >= 0 && xp <= W) { g.fillStyle = C.text; g.fillRect(xp - 1, 0, 2, height); }
  $("#rvRange").textContent = `${fmtT(v0, false)} – ${fmtT(v1, false)}`;
  rvOverview(C);
}
function rr(g, x, y, w, h, r) {
  g.beginPath(); r = Math.min(r, w / 2, h / 2);
  g.moveTo(x + r, y); g.arcTo(x + w, y, x + w, y + h, r); g.arcTo(x + w, y + h, x, y + h, r); g.arcTo(x, y + h, x, y, r); g.arcTo(x, y, x + w, y, r); g.closePath();
}
function label(g, x0, x1, y, text, col, small) {
  const w = x1 - x0;
  if (w < 34) return;
  g.save(); g.beginPath(); g.rect(Math.max(0, x0), y - 10, w, 20); g.clip();
  g.fillStyle = col; g.font = `${small ? 10.5 : 11}px system-ui, sans-serif`; g.textAlign = "left"; g.textBaseline = "middle";
  g.fillText(text, Math.max(0, x0) + 6, y + 0.5); g.restore();
}
function handles(g, x0, x1, y, h, col) {
  g.fillStyle = col;
  for (const x of [x0, x1]) { rr(g, x - 3, y + 4, 6, h - 8, 2); g.fill(); }
  g.lineWidth = 2; g.strokeStyle = col; rr(g, x0, y + 2, x1 - x0, h - 4, 4); g.stroke();
}
function rvOverview(C) {
  const cv = $("#rvOv");
  if (!cv) return;
  const dpr = window.devicePixelRatio || 1, W = cv.clientWidth, H = 18, d = RV.data.duration;
  if (cv.width !== Math.round(W * dpr)) { cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr); }
  const g = cv.getContext("2d");
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, W, H);
  g.fillStyle = C.bar; rr(g, 0, 0, W, H, 4); g.fill();
  for (const r of regionsNow()) {
    if (r.action !== "keep") continue;
    const shared = /shared|show rule/.test((r.reasons || []).join(" "));
    g.fillStyle = r.source === "user" ? C.accent : shared ? C.show : C.keep;
    g.fillRect((r.start / d) * W, 4, Math.max(2, ((r.end - r.start) / d) * W), H - 8);
  }
  g.fillStyle = rvCss("--unrev");
  for (const [a, b] of rvOpenParts()) g.fillRect((a / d) * W, H - 3, Math.max(1, ((b - a) / d) * W), 3);
  g.fillStyle = C.dub;
  for (const x of RV.locks) g.fillRect((x.start / d) * W, H - 3, Math.max(2, ((x.end - x.start) / d) * W), 3);
  g.fillStyle = C.look;
  for (const f of RV.data.flags) g.fillRect((f.start / d) * W, 0, 2, 4);
  const [v0, v1] = RV.view;
  g.strokeStyle = C.accent; g.lineWidth = 1.5; rr(g, (v0 / d) * W, 0.75, Math.max(4, ((v1 - v0) / d) * W), H - 1.5, 3); g.stroke();
  g.fillStyle = C.text; g.fillRect((rvNow() / d) * W, 0, 1.5, H);
}

// Wiring -------------------------------------------------------------------------------------------------------
function rvWire() {
  const v = $("#rvv"), d = RV.data;
  v.onplay = () => { $("#rvPlay").textContent = "❚❚"; rvSync(false); if (!RV.looping) rvLoop(); };
  v.onplaying = () => { rvLoading(false); if (!RV.looping) rvLoop(); };
  v.onwaiting = () => rvLoading(true);
  v.onpause = () => { if (v._pairBusy) return; $("#rvPlay").textContent = "▶"; rvSync(false); rvDraw(); };
  v.onseeked = () => rvSync(false);
  v.ontimeupdate = () => { rvSync(false); rvClock(); if (!RV.looping) { try { rvDraw(); } catch (e) { /* drawn next time */ } } };
  v.onloadedmetadata = () => { if (RV.t) v.currentTime = RV.t; };
  $("#rvPlay").onclick = () => { rvStopAB(); if (v._pairBusy) $("#rvPlay").textContent = pairedToggle(v) ? "❚❚" : "▶"; else pairedToggle(v); };
  $("#rvBack").onclick = () => rvSeek(rvNow() - 5);
  $("#rvFwd").onclick = () => rvSeek(rvNow() + 5);
  segWire("#rvHear", (val) => { rvStopAB(); RV.hear = val; rvSync(true); });
  segWire("#rvRate", (val) => { v.playbackRate = Number(val); rvSync(false); });
  segWire("#rvSubs", (val) => rvSubsMode(val));
  segWire("#rvZoom", (val) => rvZoom(val));
  const search = $("#rvSearch");
  search.oninput = () => { RV.search = search.value; rvList(); };
  $("#rvFollow").onclick = (e) => { RV.follow = !RV.follow; e.target.textContent = RV.follow ? "Follow video ✓" : "Follow video"; };
  if ($("#rvNext")) { $("#rvNext").onclick = () => rvStepFlag(1); $("#rvPrev").onclick = () => rvStepFlag(-1); }
  if ($("#rvLock")) { $("#rvLock").onclick = () => rvLockHere(); $("#rvLockFrom").onclick = () => rvLockStart(); $("#rvLockUndo").onclick = () => rvUndoLock(); rvLockButton(); }
  if ($("#rvMark")) { $("#rvMark").onclick = () => rvMarkKey(); $("#rvMarkCancel").onclick = () => { RV.markIn = null; rvMarkButton(); rvDraw(); }; rvMarkButton(); }
  if ($("#rvReusedUndo")) $("#rvReusedUndo").onclick = () => rvReusedUndo();
  if (d.editable) {
    $("#rvSave").onclick = () => rvSave(false);
    if ($("#rvStart")) $("#rvStart").onclick = () => rvSave(true);
    if ($("#rvRedub")) $("#rvRedub").onclick = () => rvRedub();
    if ($("#rvRedo")) { $("#rvRedo").onclick = () => rvRedoLines(); rvRedoButton(); }
    $("#rvDiscard").onclick = async () => {
      if (!confirm("Go back to Ai Dub's own decisions for this episode? Your marks and choices here are cleared, except in the parts marked reviewed. (Speaker names and merges are kept: they belong to the show.)")) return;
      // (what's in a reviewed part stays: it's locked)
      const cue = (k) => { const q = RV.data.cues.find((c) => c.key === k); return q && rvSpanLocked(q.start, q.end); };
      const line = (id) => { const l = RV.data.lines.find((x) => x.id === Number(id)); return l && rvLineLocked(l); };
      await api(`/jobs/${RV.id}/review`, { method: "PUT", body: {
        regions: RV.dec.regions.filter((r) => rvSpanLocked(r.start, r.end)),
        cues: Object.fromEntries(Object.entries(RV.dec.cues).filter(([k]) => cue(k))),
        lines: Object.fromEntries(Object.entries(RV.dec.lines).filter(([id]) => line(id))) } });
      const fresh = await api(`/jobs/${RV.id}/review`);
      RV.dec = rvClone(fresh.decisions); RV.dirty = false; RV.data = fresh;
      rvShell(); rvMedia(); rvList(); rvInspector(); rvDraw();
    };
  }
  if ($("#rvGood")) $("#rvGood").onclick = () => {
    const main = rvMoments("check"), left = main.filter((i) => !rvMomentDone(i)).length, o = RV.vf.original;
    rvDecide("good", (left > 0 ? `You haven't ticked ${left} of the ${main.length} moments to check yet.\n\n` : "")
      + `Keep this dub and permanently delete the original${o.exists ? ` (${rvGB(o.size)})` : ""} and the working files? This can't be undone.`, "Kept");
  };
  if ($("#rvRestore")) $("#rvRestore").onclick = () => rvDecide("restore", "Put the original back and delete this dub?", "Original put back");
  if ($("#rvHold")) $("#rvHold").onclick = async () => {
    try {
      const r = await api(`/jobs/${RV.id}/review/hold`, { body: {} });
      toast(`Will stop for review: ${r.message}`);
      RV.data = await api(`/jobs/${RV.id}/review`);
      rvShell(); rvMedia(); rvList(); rvInspector(); rvDraw();
    } catch (e) { toast(e.message); }
  };
  fetch(`/api/jobs/${RV.id}/review/media/peaks.json`).then((r) => (r.ok ? r.json() : null)).then((p) => { RV.peaks = p; rvDraw(); }).catch(() => {});
  rvTimelineWire();
  window.onresize = () => rvDraw();
}
function segWire(sel, fn) {
  const box = $(sel);
  box.querySelectorAll("button").forEach((b) => (b.onclick = () => {
    box.querySelectorAll("button").forEach((x) => x.classList.toggle("on", x === b));
    fn(b.dataset.v);
  }));
}
function rvLoop() {
  const v = $("#rvv");
  if (!v || v.paused || !location.hash.startsWith("#review/")) { RV.looping = false; return; }
  RV.looping = true;
  try {
    const t = v.currentTime;
    if (RV.follow && (t > RV.view[1] || t < RV.view[0])) rvKeepInView(t);
    rvDraw();
  } catch (e) {
    if (!RV.drawFailed) { RV.drawFailed = true; console.error("review timeline", e); }  // keep going: one bad frame mustn't stop the bar
  }
  requestAnimationFrame(rvLoop);
}
async function rvRedub() {
  const n = Object.keys(RV.dec.cues).length + RV.dec.regions.filter((r) => r.source !== "hidden").length + Object.keys(RV.dec.lines).length;
  const locked = RV.locks.length ? ` The ${RV.locks.length === 1 ? "part" : `${RV.locks.length} parts`} you marked reviewed keep${RV.locks.length === 1 ? "s" : ""} the English and voices of this dub.` : "";
  // How many lines are voiced again: the others keep their English and takes from this dub.
  const plan = await api(`/jobs/${RV.id}/review/redub-plan`, { body: decisionsOut() }).catch(() => null);
  const again = plan ? ` ${plural(plan.again, "line")} will be voiced again${plan.kept ? `; the other ${plural(plan.kept, "line")} keep${plan.kept === 1 ? "s" : ""} the English and voice they have now` : ""}.` : "";
  if (!confirm(`Put the original back, delete this dub and dub the episode again${n ? ` with your ${n} change${n === 1 ? "" : "s"}` : ""}? `
    + "The analysis is kept, so it starts from translating." + again + locked)) return;
  try {
    const r = await api(`/jobs/${RV.id}/review/redub`, { body: decisionsOut() });
    RV.dirty = false;
    toast(r.message || "Dubbing again");
    location.hash = "#queue";
  } catch (e) { toast(e.message); }
}
async function rvSave(start) {
  try {
    if (start) {
      const n = Object.keys(RV.dec.cues).length + RV.dec.regions.filter((r) => r.source !== "hidden").length + Object.keys(RV.dec.lines).length;
      if (!confirm(n ? `Start dubbing with your ${n} change${n === 1 ? "" : "s"}?` : "Start dubbing with Ai Dub's decisions?")) return;
      await api(`/jobs/${RV.id}/review/start`, { body: decisionsOut() });
      RV.dirty = false;
      toast("Dubbing continues: the job is back at the front of the queue");
      location.hash = "#queue";
      return;
    }
    await api(`/jobs/${RV.id}/review`, { method: "PUT", body: decisionsOut() });
    RV.dirty = false;
    $("#rvSave").textContent = "Saved";
    toast("Saved");
  } catch (e) { toast(e.message); }
}
function rvMarkKey() {
  const t = rvNow();
  if (RV.markIn != null && rvGuard(Math.min(RV.markIn, t), Math.max(RV.markIn, t))) return;
  if (RV.markIn == null) { RV.markIn = t; toast("Song start marked. Play or seek to where it ends, then press “End song here”."); }
  else {
    const r = addRegion(Math.min(RV.markIn, t), Math.max(RV.markIn, t));
    RV.markIn = null;
    if (r) { RV.sel = { type: "region", id: r.id }; rvInspector(); rvList(); toast("Song marked: everything in it keeps the original"); }
    else toast("That's too short for a song: move to where it ends first");
  }
  rvMarkButton();
  rvDraw();
}
function rvMarkButton() {
  const b = $("#rvMark"), c = $("#rvMarkCancel");
  if (!b) return;
  b.textContent = RV.markIn == null ? "♪ Mark a song" : `■ End song here (from ${fmtT(RV.markIn)})`;
  c.hidden = RV.markIn == null;
}
// A song from the subtitles: this one, then grown a subtitle at a time.
function rvSongFromCue(q) {
  const r = addRegion(Math.max(0, q.start - 0.3), q.end + 0.3);
  if (!r) return;
  RV.sel = { type: "region", id: r.id };
  rvInspector(); rvList(); rvDraw();
}
function rvGrow(r, dir) {
  const cues = RV.data.cues.filter((c) => c.kind !== "sign" && (dir < 0 ? c.end <= r.start + 0.31 : c.start >= r.end - 0.31));
  const q = dir < 0 ? cues[cues.length - 1] : cues[0];
  if (!q) return toast(dir < 0 ? "No subtitle before this" : "No subtitle after this");
  setRegion(r, dir < 0 ? { start: Math.max(0, q.start - 0.3) } : { end: q.end + 0.3 });
  rvInspector(); rvDraw(); rvList();
}
function rvTimelineWire() {
  const cv = $("#rvTl"), ov = $("#rvOv");
  const at = (ev) => {
    const r = cv.getBoundingClientRect(), x = ev.clientX - r.left, y = ev.clientY - r.top;
    const t = RV.view[0] + (x / r.width) * (RV.view[1] - RV.view[0]);
    const { ys } = rvLaneY();
    const lane = ys.findIndex(([y0, h]) => y >= y0 && y <= y0 + h);
    return { x, t, lane, pxPerS: r.width / (RV.view[1] - RV.view[0]) };
  };
  cv.onpointerdown = (ev) => {
    const p = at(ev), ed = RV.data.editable;
    cv.setPointerCapture(ev.pointerId);
    if (p.lane === 2 || p.lane === 5) {
      const user = p.lane === 5;
      const sel = RV.sel && RV.sel.type === "region" ? regionsNow().find((r) => r.id === RV.sel.id) : null;
      if (ed && sel && (sel.source === "user") === user && !rvSpanLocked(sel.start, sel.end)) {
        for (const edge of ["start", "end"]) {
          if (Math.abs((sel[edge] - p.t) * p.pxPerS) < 7) { RV.drag = { kind: "edge", edge, r: sel }; return; }
        }
      }
      const hit = regionAt(p.t, user);
      if (hit) { RV.sel = { type: "region", id: hit.id }; rvInspector(); rvDraw(); RV.drag = { kind: "seek" }; rvSeek(p.t); return; }
      if (user && ed) { RV.drag = { kind: "new", t0: p.t, t1: p.t }; return; }
    }
    if (p.lane === 1 || p.lane === 0) {
      const lock = rvLockAt(p.t);
      if (lock) { RV.sel = { type: "lock", id: lock.start }; rvInspector(); }
    }
    if (p.lane === 3) {
      const q = RV.data.cues.find((c) => p.t >= c.start - 0.05 && p.t <= c.end + 0.05);
      if (q) { RV.sel = { type: "cue", id: q.key }; RV.pendingShow = true; RV.tab = "subs"; rvTabs(); rvList(); rvInspector(); }
    }
    if (p.lane === 4 || p.lane === 6) {
      const ln = RV.data.lines.find((l) => p.t >= l.start && p.t <= l.end && (l.kind === "speech" || l.kind === "song"));
      if (ln) { RV.sel = { type: "line", id: ln.id }; rvInspector(); }
    }
    RV.drag = { kind: "seek" };
    rvSeek(p.t);
  };
  cv.onpointermove = (ev) => {
    const p = at(ev);
    if (!RV.drag) {
      const sel = RV.sel && RV.sel.type === "region" ? regionsNow().find((r) => r.id === RV.sel.id) : null;
      const near = sel && RV.data.editable && !rvSpanLocked(sel.start, sel.end) && (p.lane === 2 || p.lane === 5) && ["start", "end"].some((e) => Math.abs((sel[e] - p.t) * p.pxPerS) < 7);
      cv.style.cursor = near ? "ew-resize" : p.lane === 5 && RV.data.editable ? "copy" : "crosshair";
      return;
    }
    if (RV.drag.kind === "seek") rvSeek(p.t);
    else if (RV.drag.kind === "new") { RV.drag.t1 = p.t; rvDraw(); }
    else if (RV.drag.kind === "edge") {
      const r = RV.drag.r;
      const t = Math.max(0, Math.min(RV.data.duration, p.t));
      if (RV.drag.edge === "start") r.start = Math.min(t, r.end - 0.3); else r.end = Math.max(t, r.start + 0.3);
      RV.drag.moved = true;
      rvDrawDragged(r);
    }
  };
  cv.onpointerup = () => {
    const dr = RV.drag;
    RV.drag = null;
    if (!dr) return;
    if (dr.kind === "new") {
      const r = addRegion(Math.min(dr.t0, dr.t1), Math.max(dr.t0, dr.t1));
      if (r) { RV.sel = { type: "region", id: r.id }; rvInspector(); rvTabs(); }
    } else if (dr.kind === "edge" && dr.moved) {
      setRegion(dr.r, { start: +dr.r.start.toFixed(2), end: +dr.r.end.toFixed(2) });
      rvInspector(); rvList();
    }
    rvDraw();
  };
  cv.onwheel = (ev) => {
    const span = RV.view[1] - RV.view[0], d = RV.data.duration;
    if (ev.ctrlKey || ev.metaKey) {
      ev.preventDefault();
      const p = at(ev), k = ev.deltaY > 0 ? 1.25 : 0.8;
      const w = Math.max(5, Math.min(d, span * k));
      const s = Math.max(0, Math.min(d - w, p.t - (p.t - RV.view[0]) * (w / span)));
      RV.view = [s, s + w];
    } else if (Math.abs(ev.deltaX) > Math.abs(ev.deltaY) || ev.shiftKey) {
      ev.preventDefault();
      const dx = (ev.shiftKey ? ev.deltaY : ev.deltaX) / cv.clientWidth * span;
      const s = Math.max(0, Math.min(d - span, RV.view[0] + dx));
      RV.view = [s, s + span];
    } else return;
    rvDraw();
  };
  const ovMove = (ev) => {
    const r = ov.getBoundingClientRect(), d = RV.data.duration, span = RV.view[1] - RV.view[0];
    const t = ((ev.clientX - r.left) / r.width) * d;
    const s = Math.max(0, Math.min(d - span, t - span / 2));
    RV.view = [s, s + span];
    rvDraw();
  };
  ov.onpointerdown = (ev) => { ov.setPointerCapture(ev.pointerId); RV.ovDrag = true; ovMove(ev); };
  ov.onpointermove = (ev) => { if (RV.ovDrag) ovMove(ev); };
  ov.onpointerup = () => (RV.ovDrag = false);
}
function rvDrawDragged(r) {
  // The region being dragged is drawn from the live copy until the pointer lets go.
  const saved = RV.dec.regions;
  const live = saved.filter((x) => x.id !== r.id);
  live.push({ ...r, source: r.source === "user" ? "user" : "ai" });
  RV.dec.regions = live;
  rvDraw();
  RV.dec.regions = saved;
}
const RV_ACTED = { keep: "✓ Keeps the original", dub: "✓ Will be dubbed", song: "✓ Marked as a song" };
document.addEventListener("keydown", (ev) => {
  if (!RV || !location.hash.startsWith("#review/")) return;
  if ((ev.target.closest && ev.target.closest("input, select, textarea")) || ev.metaKey || ev.ctrlKey || ev.altKey) return;
  const v = $("#rvv"), ed = RV.data.editable, k = ev.key;
  const sel = RV.sel;
  // K, D and S act on whatever is selected: a subtitle, a region, a line or a flagged stretch.
  const act = (action) => {
    if (!ed || !sel) return;
    if (sel.type === "region") {
      const r = regionsNow().find((x) => x.id === sel.id);
      if (!r) return;
      setRegion(r, action === "song" ? { action: "keep", kind: "song" } : { action }, true);
    } else if (sel.type === "cue") {
      const q = RV.data.cues.find((c) => c.key === sel.id);
      if (q && rvGuard(q.start, q.end)) return;
      if (action === "song") { if (q) rvSongFromCue(q); return; }
      RV.dec.cues[sel.id] = action;
      if (q && rvRedoChoice(rvRowLines(q), action === "dub", q.text)) { setDirty(); rvList(); rvInspector(); rvDraw(); return; }
    } else if (sel.type === "line") {
      const ln = RV.data.lines.find((l) => l.id === sel.id);
      if (!ln || rvGuard(ln.start, ln.end)) return;
      const onList = action !== "song" && rvRedoChoice([ln], action === "dub");
      setSpan(+(ln.start - 0.05).toFixed(2), +(ln.end + 0.05).toFixed(2), action);
      if (!onList) toast(RV_ACTED[action]);
      return;
    } else if (sel.type === "flag") {
      const f = RV.data.flags[sel.id];
      if (f && rvGuard(f.start, Math.max(f.end, f.start + 0.3))) return;
      if (f) setSpan(f.start, Math.max(f.end, f.start + 0.3), action);  // (a flag at one moment: a short stretch)
      toast(RV_ACTED[action]);
      return;
    } else return;
    setDirty(); rvList(); rvInspector(); rvDraw();
    toast(RV_ACTED[action]);
  };
  if (/^[1-9]$/.test(k) && ed) { ev.preventDefault(); rvNumberKey(Number(k)); }
  else if (k === " ") { ev.preventDefault(); $("#rvPlay").click(); }
  else if (k === "ArrowLeft" || k === "ArrowRight") { ev.preventDefault(); rvSeek(rvNow() + (k === "ArrowLeft" ? -1 : 1) * (ev.shiftKey ? 5 : 1)); }
  else if ((k === "i" || k === "I") && ed) { RV.markIn = null; rvMarkKey(); }
  else if ((k === "o" || k === "O") && ed && RV.markIn != null) rvMarkKey();
  else if (k === "k" || k === "K") act("keep");
  else if (k === "d" || k === "D") act("dub");
  else if (k === "s" || k === "S") act("song");
  else if ((k === "n" || k === "N" || k === "p" || k === "P") && RV.tab === "check" && RV.vf) {
    const all = rvMoments(RV.vgroup), open = all.filter((i) => !rvMomentLocked(RV.vf.moments[i]));
    const ids = open.length ? open : all, n = ids.length, fwd = k === "n" || k === "N";
    const at = fwd ? ids.findIndex((i) => i > RV.m) : ids.length - 1 - ids.slice().reverse().findIndex((i) => i < RV.m);
    if (n) rvGoMoment(ids[fwd ? (at < 0 ? 0 : at) : (at >= n ? n - 1 : at)]);
  } else if ((k === "a" || k === "A") && RV.vf) rvAB(RV.m >= 0 ? RV.m : rvMoments(RV.vgroup)[0]);
  else if (k === "n" || k === "N") rvStepFlag(1);
  else if (k === "p" || k === "P") rvStepFlag(-1);
  else if ((k === "c" || k === "C") && ed) rvLockStart();
  else if ((k === "v" || k === "V") && ed) { if (ev.shiftKey) rvLockStart(); else rvLockHere(); }
  else if ((k === "x" || k === "X") && ed) { if (ev.shiftKey) rvUnlockPart(null, "from"); else rvUndoLock(); }
  else if (k === "z" || k === "Z") {
    const span = RV.view[1] - RV.view[0], d = RV.data.duration;
    const next = span >= d - 1 ? 240 : span > 60 ? 30 : "all";
    rvZoom(next);
    $("#rvZoom").querySelectorAll("button").forEach((b) => b.classList.toggle("on", b.dataset.v === String(next)));
  } else if ((k === "Delete" || k === "Backspace") && ed && sel && sel.type === "region") {
    const r = regionsNow().find((x) => x.id === sel.id);
    if (r) { removeRegion(r); rvInspector(); rvDraw(); rvList(); }
  } else if ((k === "Delete" || k === "Backspace") && ed && sel && (sel.type === "cue" || sel.type === "line")) {
    const q = sel.type === "cue" ? RV.data.cues.find((x) => x.key === sel.id) : null;
    const ls = q ? (RV.data.redub ? rvAfterLines(q) : linesIn(q.start, q.end)) : RV.data.lines.filter((l) => l.id === sel.id);
    if (ls.length) { ev.preventDefault(); rvRemoveLines(ls); }
  } else if (k === "Escape") { rvClosePop(); RV.sel = null; RV.markIn = null; if (RV.multi) { RV.multi = null; rvList(); } rvInspector(); rvDraw(); }
});
window.addEventListener("beforeunload", () => {
  if (RV && RV.dirty && location.hash.startsWith("#review/")) rvFlushSave();  // saved, so nothing to warn about
});
