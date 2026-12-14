"use strict";
// Ai Dub web UI: plain JavaScript, no build step.

const $ = (sel, el = document) => el.querySelector(sel);
const main = $("#main");
let timer = null;
let status = null;

const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const gb = (n) => (n >= 1e12 ? (n / 1e12).toFixed(1) + " TB" : n >= 1e9 ? (n / 1e9).toFixed(2) + " GB" : n >= 1e6 ? (n / 1e6).toFixed(1) + " MB" : Math.round((n || 0) / 1e3) + " kB");
const when = (t) => (t ? new Date(t * 1000).toLocaleString([], { dateStyle: "medium", timeStyle: "short" }) : "");
const counts = (o) => Object.entries(o || {}).filter(([, v]) => v).map(([k, v]) => `${v} ${k.replace(/_/g, " ")}`).join(", ") || "none";
const dur = (s) => { s = Math.round(s || 0); const h = Math.floor(s / 3600), m = Math.floor(s / 60) % 60; return h ? `${h}h ${m}m` : `${m}m ${s % 60}s`; };
const mins = (s) => { const m = Math.max(1, Math.round((s || 0) / 60)); return m >= 60 ? `${Math.floor(m / 60)} h ${m % 60} min` : `${m} min`; };
const plural = (n, one, many = one + "s") => `${n} ${n === 1 ? one : many}`;
const ago = (t) => { const s = Date.now() / 1000 - t; return s < 90 ? "just now" : s < 3600 ? `${Math.round(s / 60)} min ago` : s < 86400 ? `${Math.round(s / 3600)} h ago` : when(t); };

const ICON = {
  folder: `<svg width="18" height="18" viewBox="0 0 24 24" fill="currentColor"><path d="M3 6.5A2.5 2.5 0 0 1 5.5 4h3.6c.7 0 1.3.3 1.8.8L12.3 6H18.5A2.5 2.5 0 0 1 21 8.5v9a2.5 2.5 0 0 1-2.5 2.5h-13A2.5 2.5 0 0 1 3 17.5z"/></svg>`,
  film: `<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><rect x="3.5" y="4.5" width="17" height="15" rx="2.5"/><path d="M7.5 4.5v15M16.5 4.5v15M3.5 9.5h4M3.5 14.5h4M16.5 9.5h4M16.5 14.5h4"/></svg>`,
};

// "Midnight Diner - S01E07 - Egg Sandwich Bluray-1080p.mkv" as its show, episode code and title.
function episode(path) {
  const file = String(path).split("/").pop();
  let base = file.replace(/\.[A-Za-z0-9]+$/, "");
  const dotted = !/\s/.test(base);
  if (dotted) base = base.replace(/[._]+/g, " ");  // "ONE.PIECE.S01E01.2023.1080p…"
  base = base.replace(/\s+(Bluray|BluRay|WEBDL|WEB-DL|WEB|WEBRip|HDTV|DVD|DVDRip|BDRip|Remux|\d{3,4}p)\b.*$/i, "").trim();
  // "Show - S01E02 - Title", "Show S01E02 Title", "Show.S01E02.Title"
  const m = base.match(/^(.*?)[\s-]+(S\d+E\d+(?:-?E\d+)?)(?:[\s-]+(.*))?$/i);
  if (m) return { show: m[1].replace(/[\s-]+$/, ""), code: m[2].toUpperCase(), title: (m[3] || "").replace(/^[\s-]+/, "").replace(/^(19|20)\d{2}$|\s+(19|20)\d{2}$/, ""), file };
  return { show: "", code: "", title: dotted ? base.replace(/\s+((?:19|20)\d{2})\b.*$/, " ($1)") : base, file };
}
const showName = (path, fallback = "") => { const e = episode(path); return e.show || (e.code ? "" : e.title) || fallback; };
const epLabel = (path) => { const e = episode(path); return e.code ? `${esc(e.code)}${e.title ? ` · ${esc(e.title)}` : ""}` : esc(e.title); };

async function api(path, opts = {}) {
  const init = { method: opts.method || (opts.body !== undefined ? "POST" : "GET"), headers: {} };
  if (opts.body !== undefined) { init.headers["Content-Type"] = "application/json"; init.body = JSON.stringify(opts.body); }
  const r = await fetch("/api" + path, init);
  const text = await r.text();
  let data = text;
  try { data = JSON.parse(text); } catch { /* plain text */ }
  if (!r.ok) throw new Error((data && data.detail) || r.statusText);
  return data;
}

function toast(msg, bad = false) {
  const t = $("#toast");
  t.textContent = msg; t.hidden = false; t.classList.toggle("bad", bad);
  clearTimeout(toast._t); toast._t = setTimeout(() => (t.hidden = true), bad ? 6000 : 4000);
}
const fail = (e) => toast(e.message || String(e), true);

async function refreshStatus() {
  try {
    status = await api("/status");
    // Ai Dub was updated while this page stayed open: reload, so the page and the server
    // match (unless the review page has unsaved changes).
    if (refreshStatus.ui && status.ui && status.ui !== refreshStatus.ui) {
      if (typeof RV !== "undefined" && RV && RV.dirty && location.hash.startsWith("#review/")) toast("Ai Dub was updated: save your changes, then reload the page.");
      else { location.reload(); return; }
    }
    refreshStatus.ui = refreshStatus.ui || status.ui;
    const g = status.gpu, pct = g.total_mb ? g.used_mb / g.total_mb : 0;
    $("#gpu").innerHTML = g.present ? `<span title="${esc(g.name)}">${esc(g.name.replace(/^NVIDIA\s+(GeForce\s+)?/, ""))}</span>
      <span class="meter ${pct > 0.85 ? "hot" : ""}" title="GPU memory in use"><div style="width:${Math.round(pct * 100)}%"></div></span>
      <span class="num">${Math.round(g.used_mb / 1024)} / ${Math.round(g.total_mb / 1024)} GB</span>` : `<span>No GPU visible</span>`;
    const c = status.counts || {}, mine = (c.review || 0) + (c.check || 0);
    const nq = $("#nQueue");
    nq.textContent = mine || c.queue || "";
    nq.className = "count" + (mine ? " warn" : "");
    nq.title = mine ? `${plural(mine, "thing")} waiting for you` : `${plural(c.queue || 0, "job")} in the queue`;
    $("#nOrig").textContent = c.originals || "";
    pauseView();
  } catch { $("#gpu").innerHTML = `<span class="tag bad">server unreachable</span>`; }
}

// Notifications: what finished, failed or waits for you, newest first ---------------------------
const store = {  // per-browser conveniences; the page works without them
  get(k, d) { try { const v = localStorage.getItem("aidub." + k); return v == null ? d : JSON.parse(v); } catch { return d; } },
  set(k, v) { try { localStorage.setItem("aidub." + k, JSON.stringify(v)); } catch { /* private window */ } },
};
// The Redo list of a dub (the lines to voice again and the English typed for them) is kept with the
// job on the server, saved as you type: the review and the check page show the same list, after a
// reload, an update or on another computer too. `st` is the page's state: {id, redo, redoSaved}.
// Only what changed is sent; until the server has it, it waits in this browser.
const REDO_SAVE_MS = 400;
function redoLoad(st, server) {
  st.redoSaved = JSON.parse(JSON.stringify(server || {}));
  st.redo = JSON.parse(JSON.stringify(server || {}));
  const waiting = store.get(`redoUnsaved.${st.id}`, {});
  for (const [k, v] of Object.entries(waiting)) { if (v) st.redo[k] = v; else delete st.redo[k]; }
  if (Object.keys(waiting).length) redoSync(st);
}
function redoChanges(st) {
  const out = {};
  for (const k of new Set([...Object.keys(st.redo), ...Object.keys(st.redoSaved)])) {
    if (JSON.stringify(st.redo[k]) !== JSON.stringify(st.redoSaved[k])) out[k] = st.redo[k] || null;
  }
  return out;
}
function redoSync(st, wait = REDO_SAVE_MS) {
  if (!st || !st.redoSaved) return;
  const ch = redoChanges(st);
  store.set(`redoUnsaved.${st.id}`, ch);
  clearTimeout(st.redoTimer);
  if (Object.keys(ch).length) st.redoTimer = setTimeout(() => redoSend(st), wait);
}
async function redoSend(st, leaving = false) {
  clearTimeout(st.redoTimer);
  const ch = redoChanges(st);
  if (!Object.keys(ch).length || (st.redoBusy && !leaving)) return;
  const body = JSON.stringify({ changes: ch });
  st.redoBusy = true;
  try {
    const r = await fetch(`/api/jobs/${st.id}/review/redo`, { method: "PUT", keepalive: leaving, headers: { "Content-Type": "application/json" }, body });
    if (r.status === 404) { store.set(`redoUnsaved.${st.id}`, {}); return; }  // the job is gone
    if (!r.ok) throw new Error(r.status);
    for (const [k, v] of Object.entries(JSON.parse(body).changes)) { if (v) st.redoSaved[k] = v; else delete st.redoSaved[k]; }
    st.redoBusy = false;
    redoSync(st);  // what was typed meanwhile
  } catch (e) { st.redoBusy = false; redoSync(st, 5000); }  // (the server is restarting: again in a moment)
  finally { st.redoBusy = false; }
}
// After Redo was pressed: the lines sent are off the list, here as on the server.
function redoSent(st, ids) {
  clearTimeout(st.redoTimer);
  for (const k of ids) { delete st.redo[k]; delete st.redoSaved[k]; }
  redoSync(st);
}
const EVENT = { review: ["warn", "Waiting for your review"], subtitles: ["warn", "Needs subtitles"], check: ["ok", "Dubbed: ready to check"], done: ["", "Dubbed"],
  failed: ["bad", "Failed"], skipped: ["", "Skipped"] };
async function refreshEvents() {
  const ev = await api("/events").catch(() => null);
  if (!ev) return;
  refreshEvents.list = ev;
  const seen = store.get("seen", 0);
  const n = ev.filter((e) => (e.t || 0) > seen && e.kind !== "done").length;
  $("#nBell").textContent = n || "";
  if (!$("#bellpop").hidden) renderBell();
}
function renderBell() {
  const ev = refreshEvents.list || [], seen = store.get("seen", 0);
  const href = (e) => (e.kind === "subtitles" ? "#queue" : e.kind === "review" ? `#review/${e.id}` : e.kind === "check" ? `#verify/${e.id}` : "#history");
  $("#bellpop").innerHTML = `<div class="bellpop-head"><b>Lately</b></div>` + (ev.length ? ev.map((e) => `
    <a class="bell-item ${(e.t || 0) > seen ? "new" : ""}" href="${href(e)}"><span class="tag ${EVENT[e.kind][0]}">${EVENT[e.kind][1]}</span>
      <span class="bell-name">${epLabel(e.name)}</span><span class="small muted">${esc(ago(e.t))}${e.kind === "failed" || e.kind === "skipped" ? ` · ${esc(e.text)}` : ""}</span></a>`).join("")
    : `<div class="empty"><b>Nothing yet</b>Finished, failed and waiting episodes show up here.</div>`);
}
$("#bell").onclick = (ev) => {
  ev.stopPropagation();
  const pop = $("#bellpop");
  pop.hidden = !pop.hidden;
  if (!pop.hidden) { renderBell(); store.set("seen", Date.now() / 1000); $("#nBell").textContent = ""; }
};
document.addEventListener("click", (ev) => { if (!ev.target.closest("#bellpop, #bell")) $("#bellpop").hidden = true; });

// A job's log, in a panel that stays open (and keeps up) until you close it -------------------------
const LOG = { id: null, timer: null };
async function openLog(id, name) {
  LOG.id = id;
  $("#logtitle").innerHTML = `Log · ${epLabel(name)}`;
  $("#logpanel").hidden = false;
  $("#logtext").textContent = "Loading…";
  clearInterval(LOG.timer);
  const pull = async () => {
    if (LOG.id !== id) return;
    const pre = $("#logtext");
    const atEnd = pre.scrollTop + pre.clientHeight >= pre.scrollHeight - 30;
    try { pre.textContent = (await api(`/jobs/${id}/log`)) || "Nothing logged yet."; } catch (e) { pre.textContent = e.message; }
    if ($("#logfollow").checked && atEnd) pre.scrollTop = pre.scrollHeight;
  };
  await pull();
  $("#logtext").scrollTop = $("#logtext").scrollHeight;
  LOG.timer = setInterval(pull, 4000);
}
$("#logclose").onclick = () => { LOG.id = null; clearInterval(LOG.timer); $("#logpanel").hidden = true; };

// Queue ------------------------------------------------------------------------------------
let browsePath = store.get("browse", "");
let selected = new Set();
// The browser's language filter: only files with audio in `audio`, none with audio in `hide`.
let trackFilter = { audio: "", hide: [], ...store.get("trackFilter", {}) };
let polls = 0;

async function pageQueue() {
  main.innerHTML = `
    <div class="page-head"><div class="grow"><h1>Queue</h1>
      <p>Pick episodes to dub. Ai Dub works through them one at a time and asks you when it needs a look.</p></div></div>
    <div id="needs"></div>
    <div class="section-head"><h2>In the queue</h2><span class="grow"></span><span class="small muted" id="qtotal"
      title="From how long earlier episodes took for each step; a stop for review isn't counted"></span>
      <button class="sm ghost" id="qdrain" title="For a restart or an update: the episode being dubbed stops when its current step is done and carries on from there later; nothing new starts">Pause after this step</button>
      <button class="sm" id="qpause"></button></div>
    <div id="qpaused"></div>
    <div id="jobs"></div>
    <div class="section-head fold" id="addhead" role="button" tabindex="0"><span class="chev">▸</span><h2>Add episodes</h2>
      <span class="small muted" id="addhint"></span></div>
    <div class="panel flush" id="addpanel">
      <div class="browser-bar"><div class="crumbs grow" id="crumbs"></div>
        <input type="search" id="bsearch" class="bsearch" placeholder="Search for a film or show…" aria-label="Search every media folder by name"
          title="Finds videos in every media folder whose file or folder name has all the words you type"></div>
      <div class="browser-bar tfilter" id="tfilter"></div>
      <div class="browser" id="browser"></div>
      <div class="browser-bar">
        <span class="grow small muted" id="selcount">Nothing selected</span>
        <button class="ghost sm" id="selall">Select all here</button>
        <button class="primary" id="add" disabled>Add to queue…</button>
      </div>
      <div class="addform" id="addform" hidden></div>
    </div>`;
  $("#add").onclick = () => showAddForm();
  const fold = (open) => {
    $("#addpanel").hidden = !open; $("#addhead").classList.toggle("open", open); store.set("addOpen", open);
    $("#addhint").textContent = open ? "" : "Pick episodes, a season or a whole show to dub";
  };
  fold(store.get("addOpen", true));
  $("#addhead").onclick = () => fold($("#addpanel").hidden);
  $("#addhead").onkeydown = (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); fold($("#addpanel").hidden); } };
  $("#qpause").onclick = async () => {
    const now = !!(status && status.paused);
    if (!now && !confirm("Pause the queue? The episode being dubbed now finishes; nothing new starts until you resume.")) return;
    try { Object.assign(status, await api("/queue", { body: { paused: !now } }), { draining: false }); } catch (e) { return fail(e); }
    pauseView();
  };
  $("#qdrain").onclick = async () => {
    if (!confirm("Pause after this step? The episode being dubbed stops as soon as its current step is done, and carries on from the next step when the queue runs again. Nothing new starts until then.")) return;
    try { const r = await api("/queue/drain", { body: {} }); Object.assign(status, { paused: r.paused, draining: r.draining }); } catch (e) { return fail(e); }
    pauseView(); loadQueue();
  };
  pauseView();
  $("#selall").onclick = () => {
    const free = (renderBrowser.visible || []).filter((e) => !e.dir && !e.queued);
    const all = free.length && free.every((e) => selected.has(e.path));
    free.forEach((e) => (all ? selected.delete(e.path) : selected.add(e.path)));
    renderBrowser(); toggle();
  };
  let typing;
  $("#bsearch").oninput = () => {
    clearTimeout(typing);
    typing = setTimeout(() => reloadBrowser().catch(fail), 300);
  };
  polls = 0;
  await Promise.all([loadBrowser(browsePath), loadQueue(), loadNeeds()]);
  timer = setInterval(() => { loadQueue(); if (++polls % 4 === 0) loadNeeds(); }, 2500);
}

function pauseView() {
  const on = !!(status && status.paused), b = $("#qpause");
  if (!b) return;
  b.textContent = on ? "▶ Resume the queue" : "⏸ Pause the queue";
  b.classList.toggle("primary", on);
  const draining = !!(status && status.draining), d = $("#qdrain");
  if (d) d.hidden = on;
  $("#qpaused").innerHTML = draining ? `<div class="callout warn" style="margin-bottom:12px"><b>Pausing after this step.</b> The episode being
    dubbed stops when its current step is done, and nothing new starts, so Ai Dub can be restarted safely. After a restart the queue runs as before; or press Resume.</div>`
    : on ? `<div class="callout warn" style="margin-bottom:12px"><b>The queue is paused.</b> The episode being dubbed
    finishes; only titles you press Start now on run until you resume.</div>` : "";
}

async function loadBrowser(path) {
  const data = await api("/browse?path=" + encodeURIComponent(path)).catch((e) => (path ? null : Promise.reject(e)));
  if (!data) return loadBrowser("");  // a remembered folder that's gone
  browsePath = data.path;
  store.set("browse", data.path);
  loadBrowser.entries = data.entries;
  loadBrowser.data = data;
  loadBrowser.tracks = null;
  loadBrowser.folders = {};
  loadBrowser.pending = 0;
  renderBrowser();
  if (!data.path || !data.entries.length) return;
  // Every video here and in the folders just below (a film's folder, a show's seasons).
  // The first time, a big library is read in the background: the list fills in as it goes.
  for (let round = 0; loadBrowser.data === data; round++) {
    const t = await api("/browse/tracks?path=" + encodeURIComponent(data.path)).catch(() => null);
    if (!t || loadBrowser.data !== data) return;
    loadBrowser.tracks = t.files;
    loadBrowser.folders = t.folders || {};
    loadBrowser.pending = t.pending || 0;
    langNames = { ...langNames, ...t.names };
    renderBrowser();
    if (!t.pending) return;
    await new Promise((r) => setTimeout(r, 1500));
  }
}

// The search box: films anywhere in the media folders whose file or folder name has every
// word typed ("woman in the dunes" finds Woman.in.the.Dunes.1964.mkv); the language filter
// applies to the results as it does to a folder.
const searchText = () => ($("#bsearch") ? $("#bsearch").value.trim() : "");
const reloadBrowser = () => (searchText() ? loadSearch(searchText()) : loadBrowser(browsePath));

async function loadSearch(q) {
  const data = { path: "", search: q, entries: [], root: null, searching: true };
  Object.assign(loadBrowser, { data, entries: data.entries, tracks: null, folders: {}, pending: 0 });
  renderBrowser();
  for (let round = 0; loadBrowser.data === data; round++) {
    const r = await api("/search?q=" + encodeURIComponent(q)).catch(() => null);
    if (!r || loadBrowser.data !== data) return;
    Object.assign(data, { entries: r.entries, more: r.more, searching: false });
    Object.assign(loadBrowser, { entries: r.entries, tracks: r.files, pending: r.pending || 0 });
    langNames = { ...langNames, ...r.names };
    renderBrowser();
    if (!r.pending) return;
    await new Promise((res) => setTimeout(res, 1500));
  }
}

let langNames = {};
const langName = (c) => (c ? langNames[c] || c.toUpperCase() : "Unknown");

// A track that says nothing about its language: "und" from here on.
const langOrUnknown = (l) => (["", "und", "unknown", "unk"].includes((l || "").toLowerCase()) ? "und" : l);
// Which of a file's own dialogue tracks are in which languages ("und": untagged).
function audioLangs(info) {
  return new Set((info.audio || []).filter((a) => !a.aidub && !a.commentary).map((a) => langOrUnknown(a.lang)));
}
// What "Hide if it already has audio in" looks at: a dub Ai Dub added counts, and a title in
// the queue or already dubbed has, or is getting, English.
function hideLangs(info) {
  const langs = new Set((info.audio || []).filter((a) => !a.commentary).map((a) => langOrUnknown(a.lang)));
  if (info.handled) langs.add("en");
  return langs;
}

// A folder passes when any video in it does (a film's folder: its film).
function folderPasses(e) {
  const vids = (loadBrowser.folders || {})[e.path];
  if (!loadBrowser.tracks || !vids) return true;  // not listed yet
  if (!vids.length) return !(trackFilter.audio || trackFilter.hide.length);  // nothing in it can match
  return vids.some((v) => passesFilter(loadBrowser.tracks[v]));
}
function folderLine(e) {
  const vids = (loadBrowser.folders || {})[e.path];
  if (!vids) return "";
  if (!vids.length) return `<div class="tracks faint">No videos in this folder</div>`;
  const infos = vids.map((v) => (loadBrowser.tracks || {})[v]);
  if (vids.length === 1) return trackLine(infos[0]);
  const read = infos.filter(Boolean);
  if (!read.length) return `<div class="tracks faint">${vids.length} videos · reading tracks…</div>`;
  const langs = new Set();
  read.forEach((i) => audioLangs(i).forEach((l) => langs.add(l)));
  const on = trackFilter.audio || trackFilter.hide.length;
  const match = read.filter((i) => passesFilter(i)).length;
  return `<div class="tracks"><span class="tk">${vids.length} videos</span><span class="tk">Audio</span>
    ${[...langs].map((l) => `<span class="tl">${esc(l === "und" ? "Unknown" : langName(l))}</span>`).join("")}
    ${on ? `<span class="tk">${match} match${read.length < vids.length ? ` (${vids.length - read.length} still reading)` : ""}</span>` : ""}</div>`;
}

function passesFilter(info) {
  if (!info) return true;  // not read yet
  const had = hideLangs(info);
  if (trackFilter.hide.some((l) => had.has(l))) return false;
  if (info.error) return !trackFilter.audio;
  // (untagged audio has its own choice, "Unknown": it isn't shown under every language)
  return !trackFilter.audio || audioLangs(info).has(trackFilter.audio);
}

function trackLine(info) {
  if (!info) return `<div class="tracks faint">Reading tracks…</div>`;
  if (info.error) return `<div class="tracks faint" title="${esc(info.error)}">Couldn't read the tracks</div>`;
  const nm = (x) => (langOrUnknown(x.lang) === "und" ? "Language unknown" : langName(x.lang));
  const audio = (info.audio || []).map((a) => a.aidub ? `<span class="tl dub">${esc(nm(a))} · AI dub</span>`
    : `<span class="tl${a.commentary ? " faint" : ""}" title="${esc(a.title || "")}">${esc(nm(a))}${a.commentary ? " (commentary)" : ""}</span>`);
  const subs = [
    ...(info.subs || []).filter((x) => !x.aidub).map((x) => `<span class="tl" title="${esc(x.title || "")}">${esc(nm(x))}${x.forced ? " (forced)" : ""}${x.picture ? " (picture)" : ""}</span>`),
    ...(info.subs || []).filter((x) => x.aidub).map((x) => `<span class="tl dub">${esc(nm(x))} · AI</span>`),
    ...(info.external || []).map((x) => `<span class="tl" title="${esc(x.file)}">${esc(nm(x))}${x.forced ? " (forced)" : ""}${x.picture ? " (picture)" : ""} · file</span>`),
  ];
  return `<div class="tracks"><span class="tk">Audio</span>${audio.join("") || `<span class="faint">none</span>`}
    <span class="tk">Subtitles</span>${subs.join("") || `<span class="faint">none</span>`}</div>`;
}

function renderFilter() {
  const bar = $("#tfilter");
  if (!bar) return;
  const data = loadBrowser.data;
  const hasFiles = data && (data.path || data.search) && data.entries.length;
  const on = trackFilter.audio || trackFilter.hide.length;
  if (!hasFiles && !on) { bar.hidden = true; return; }
  bar.hidden = false;
  // Languages offered: the common ones, what this folder has, and what the filter already uses.
  const seen = new Set(["ja", "zh", "ko", "en", "und"]);
  Object.values(loadBrowser.tracks || {}).forEach((i) => i && audioLangs(i).forEach((l) => seen.add(l)));
  if (trackFilter.audio) seen.add(trackFilter.audio);
  trackFilter.hide.forEach((l) => seen.add(l));
  const order = (a, b) => (a === "und") - (b === "und") || langName(a).localeCompare(langName(b));
  const langs = [...seen].sort(order);
  const label = (l) => (l === "und" ? "Unknown" : langName(l));
  bar.innerHTML = `<label class="opt">Audio in<select id="tfaudio"><option value="">Any language</option>
      ${langs.map((l) => `<option value="${esc(l)}" ${trackFilter.audio === l ? "selected" : ""}>${esc(label(l))}</option>`).join("")}</select></label>
    <span class="tfhide"><span class="small muted">Hide if it already has audio in</span>
      ${langs.filter((l) => l !== trackFilter.audio).map((l) => `<label class="chk ${trackFilter.hide.includes(l) ? "on" : ""}"><input type="checkbox" data-hide="${esc(l)}"
        ${trackFilter.hide.includes(l) ? "checked" : ""}>${esc(label(l))}</label>`).join("")}</span>
    <span class="grow"></span><span class="small muted" id="tfcount"></span>
    ${on ? `<button class="sm ghost" id="tfclear">Clear filter</button>` : ""}`;
  const save = () => { store.set("trackFilter", trackFilter); renderBrowser(); };
  $("#tfaudio").onchange = (e) => {
    trackFilter.audio = e.target.value;
    trackFilter.hide = trackFilter.hide.filter((l) => l !== trackFilter.audio);
    save();
  };
  bar.querySelectorAll("[data-hide]").forEach((cb) => (cb.onchange = () => {
    const l = cb.dataset.hide;
    trackFilter.hide = cb.checked ? [...new Set([...trackFilter.hide, l])] : trackFilter.hide.filter((x) => x !== l);
    save();
  }));
  if ($("#tfclear")) $("#tfclear").onclick = () => { trackFilter = { audio: "", hide: [] }; save(); };
}

function renderBrowser() {
  const data = loadBrowser.data;
  if (!data || !$("#crumbs")) return;
  // Breadcrumbs: every folder above is a step back.
  // Media › the media folder by its name › the folders below it.
  let html = `<button data-go="">Media</button>`;
  const root = data.root;
  if (root) {
    const parts = data.path.slice(root.path.length).split("/").filter(Boolean);
    const step = (name, path, last) => `<span class="sep">›</span>` + (last ? `<b>${esc(name)}</b>` : `<button data-go="${esc(path)}">${esc(name)}</button>`);
    html += step(root.name, root.path, !parts.length);
    let acc = root.path;
    parts.forEach((p, i) => { acc += "/" + p; html += step(p, acc, i === parts.length - 1); });
  }
  // Searching: the results instead of a folder; any step back clears the search.
  if (data.search) html = `<button data-go="${esc(browsePath)}">‹ Back to the folders</button><span class="sep">›</span><b>Search: “${esc(data.search)}”</b>`;
  $("#crumbs").innerHTML = html;
  $("#crumbs").querySelectorAll("[data-go]").forEach((b) => (b.onclick = () => {
    if ($("#bsearch")) $("#bsearch").value = "";
    loadBrowser(b.dataset.go).catch(fail);
  }));
  renderFilter();
  const box = $("#browser");
  const tracks = loadBrowser.tracks;
  const info = (e) => (tracks ? tracks[e.path] || null : null);
  const shown = data.entries.map((e, i) => [e, i]).filter(([e]) => (e.dir ? folderPasses(e) : passesFilter(info(e))));
  renderBrowser.visible = shown.map(([e]) => e);
  const hidden = data.entries.length - shown.length;
  const left = loadBrowser.pending;
  const unknown = trackFilter.audio && trackFilter.audio !== "und"
    ? data.entries.filter((e) => !renderBrowser.visible.includes(e) && (e.dir ? ((loadBrowser.folders || {})[e.path] || []).map((v) => (tracks || {})[v]) : [info(e)])
      .some((i) => i && !i.error && audioLangs(i).has("und"))).length : 0;
  if ($("#tfcount")) $("#tfcount").textContent = [hidden ? `${hidden} hidden by the filter${unknown ? ` (${unknown} under “Unknown”)` : ""}` : "",
    data.more ? `${data.more} more found: add a word to narrow the search` : "",
    left ? `reading tracks: ${left} left` : ""].filter(Boolean).join(" · ");
  const keep = box.scrollTop;  // refreshes while tracks are read shouldn't jump the list
  $("#selall").hidden = !renderBrowser.visible.some((e) => !e.dir && !e.queued);
  box.innerHTML = shown.length ? shown.map(([e, i]) => e.dir
    ? `<div class="entry dir" data-i="${i}"><span class="ico">${ICON.folder}</span><span class="name">${esc(e.name)}${data.path ? folderLine(e) : ""}</span>
        <span>${data.path && (loadBrowser.folders || {})[e.path]?.length !== 0 ? `<button class="sm ghost" data-addall="${i}" title="Every episode in this folder and its season folders that isn't queued or dubbed yet (and matches the language filter)">Add all…</button>` : ""}</span><span class="size"></span></div>`
    : `<div class="entry ${selected.has(e.path) ? "on" : ""} ${e.queued ? "disabled" : ""}" data-i="${i}">
        <input type="checkbox" ${selected.has(e.path) ? "checked" : ""} ${e.queued ? "disabled" : ""} aria-label="Select ${esc(e.name)}">
        <span class="name">${esc(e.name)}${data.path || data.search ? trackLine(info(e)) : ""}</span>
        <span>${e.queued ? `<span class="tag accent">in the queue</span>` : ""}${e.set_aside || e.dubbed ? `<span class="tag ok" title="${e.set_aside ? "Dubbed; its original is set aside next to it" : "Dubbed by Ai Dub"}">dubbed</span>` : ""}</span>
        <span class="size">${gb(e.size)}</span></div>`).join("")
    : hidden ? `<div class="empty"><b>Nothing matches the filter</b>${hidden} here ${hidden === 1 ? "is" : "are"} hidden by the language filter.</div>`
    : data.search ? (data.searching ? `<div class="empty"><b>Searching…</b>Looking through every media folder.</div>`
      : `<div class="empty"><b>Nothing found</b>No video whose file or folder name has every word of “${esc(data.search)}”.</div>`)
    : `<div class="empty"><b>This folder is empty</b>No video files here.</div>`;
  box.scrollTop = keep;
  box.querySelectorAll(".entry").forEach((div) => {
    const e = data.entries[Number(div.dataset.i)];
    if (e.dir) {
      div.onclick = (ev) => { if (!ev.target.closest("[data-addall]")) loadBrowser(e.path).catch(fail); };
      const all = div.querySelector("[data-addall]");
      if (all) all.onclick = () => addFolder(e).catch(fail);
      return;
    }
    if (e.queued) return;
    div.onclick = () => { selected.has(e.path) ? selected.delete(e.path) : selected.add(e.path); renderBrowser(); toggle(); };
  });
}

async function addFolder(e) {
  // A whole show or season: every episode under the folder that isn't queued or dubbed yet.
  const q = new URLSearchParams({ path: e.path, audio: trackFilter.audio, hide: trackFilter.hide.join(",") });
  if (trackFilter.audio || trackFilter.hide.length) toast(`Reading the tracks of every file in ${e.name}…`);
  const r = await api("/expand?" + q);
  if (!r.files.length) return toast(r.filtered ? `Nothing in ${e.name} matches the language filter`
    : r.skipped ? `Every episode in ${e.name} is already queued or dubbed` : `No video files in ${e.name}`);
  selected = new Set(r.files.map((f) => f.path));
  addFolder.from = { name: e.name, n: r.files.length, skipped: r.skipped, filtered: r.filtered };
  toggle();
  renderBrowser();
  await showAddForm();
  $("#addform").scrollIntoView({ block: "center", behavior: "smooth" });
}

function toggle() {
  $("#selcount").textContent = selected.size ? `${plural(selected.size, "episode")} selected` : "Nothing selected";
  $("#add").disabled = !selected.size;
  if (!selected.size) $("#addform").hidden = true;
}

async function showAddForm() {
  const form = $("#addform");
  const paths = [...selected];
  form.hidden = false;
  form.innerHTML = `<span class="muted small">Checking ${plural(paths.length, "file")}…</span>`;
  const first = await api("/inspect", { body: { path: paths[0] } }).catch((e) => ({ error: e.message }));
  const profiles = await api("/profiles");
  if (first.error) { form.innerHTML = `<div class="callout bad">${esc(first.error)}</div>`; return; }
  const tracks = first.foreign_tracks || [];
  const note = first.english_audio ? `<div class="callout warn" style="margin-top:10px">This file already has English audio: it is skipped unless you tick Redo.</div>`
    : first.aidub_present ? `<div class="callout warn" style="margin-top:10px">This file already has an Ai Dub track. Tick Redo to rebuild it.</div>` : "";
  form.innerHTML = `
    <div class="opts">
      <label class="opt">Show<input type="text" id="prof" list="proflist" value="${esc(first.profile_guess)}" style="min-width:200px"></label>
      <datalist id="proflist">${profiles.map((p) => `<option value="${esc(p.slug)}">${esc(p.name)}</option>`).join("")}</datalist>
      ${tracks.length > 1 ? `<label class="opt">Audio track<select id="track"><option value="">Default</option>${tracks.map((t) =>
        `<option value="${t.index}">#${t.index} ${esc(t.language || "?")} ${esc(t.title)} ${t.channels}ch</option>`).join("")}</select></label>` : ""}
      <label class="opt">Language<select id="lang"><option value="">Detect</option><option value="ja">Japanese</option><option value="ko">Korean</option>
        <option value="zh">Mandarin</option><option value="yue">Cantonese</option></select></label>
      <label class="opt" title="The actors' own voices are cloned from the film; house voices are designed to suit each character and copy nothing of the actors">Dub voices<select id="voice"><option value="">Show's setting</option>
        <option value="clone">Actors' own voices</option><option value="house">House voices</option></select></label>
      <label style="padding-bottom:7px"><input type="checkbox" id="redo"> Redo</label>
      <span class="grow"></span>
      <button class="ghost" id="canceladd">Cancel</button>
      <button class="primary" id="confirmadd">Add ${plural(paths.length, "episode")}</button>
    </div>
    <details class="addmore small"><summary>More choices</summary>
      <div class="opts">
        <label class="opt" title="Normally a film is dubbed straight through and checked once it's dubbed">Stop to review before dubbing<select id="review">
          <option value="">Show's setting</option><option value="off">No</option>
          <option value="unsure">Only if something needs a look</option><option value="always">Always</option></select></label>
        <label style="padding-bottom:7px" title="Saves this choice as the show's setting, so later episodes use it too"><input type="checkbox" id="showrev" disabled> Use it for every episode of the show</label>
      </div></details>
    ${addFolder.from && addFolder.from.n === paths.length ? `<div class="callout" style="margin-top:10px">All of <b>${esc(addFolder.from.name)}</b>: ${plural(paths.length, "episode")}${addFolder.from.skipped ? `, leaving out ${addFolder.from.skipped} already queued or dubbed` : ""}${addFolder.from.filtered ? `${addFolder.from.skipped ? " and" : ", leaving out"} ${addFolder.from.filtered} hidden by the language filter` : ""}. They are dubbed one at a time, in order.</div>` : ""}
    <p class="small muted" style="margin:10px 0 0">The show is guessed from the folder name${paths.length > 1 ? " of the first file; leave it to let each file use its own show" : ""}.
      ${esc(dur(first.duration))} long, ${esc(first.container)}.</p>
    ${note}`;
  $("#canceladd").onclick = () => (form.hidden = true);
  $("#review").onchange = () => { $("#showrev").disabled = !$("#review").value; if (!$("#review").value) $("#showrev").checked = false; };
  $("#confirmadd").onclick = async () => {
    const prof = $("#prof").value.trim();
    const body = { paths, profile: paths.length > 1 && prof === first.profile_guess ? null : prof || null,
      audio_stream: $("#track") && $("#track").value !== "" ? Number($("#track").value) : null,
      language: $("#lang").value || null, redo: $("#redo").checked, review: $("#review").value || null,
      show_review: $("#showrev").checked, voice: $("#voice").value || null };
    try {
      const res = await api("/jobs", { body });
      toast(`Added ${plural(res.added.length, "episode")}` + (res.errors.length ? `; ${res.errors.length} not added: ${res.errors[0].error}` : ""), !!res.errors.length);
    } catch (e) { return fail(e); }
    selected.clear(); addFolder.from = null; toggle(); form.hidden = true;
    await reloadBrowser(); await loadQueue(); refreshStatus();
  };
}

const SUB_LANGS = [["ja", "Japanese"], ["en", "English"], ["zh", "Chinese"], ["ko", "Korean"], ["es", "Spanish"], ["fr", "French"], ["de", "German"], ["pt", "Portuguese"], ["ru", "Russian"], ["it", "Italian"]];
const subLabel = (c) => [SUB_LANGS.find(([v]) => v === c.language)?.[1] || c.language || "Unknown language", c.title, c.picture ? "pictures, read by OCR" : "", c.where].filter(Boolean).join(" · ");

async function loadNeeds() {
  // What waits for the user: episodes stopped for review, and finished dubs to check.
  const [items, jobs] = await Promise.all([api("/verify").catch(() => []), api("/jobs?view=queue").catch(() => [])]);
  const box = $("#needs");
  if (!box) return;
  const reviews = jobs.filter((j) => j.status === "review");
  if (!items.length && !reviews.length) { box.innerHTML = ""; return; }
  box.innerHTML = `<div class="section-head"><h2>Waiting for you</h2><span class="tag warn">${items.length + reviews.length}</span></div>
    <div class="needs-list">
    ${reviews.map((j) => (j.record || {}).needs_subtitles ? `<div class="panel job needs" data-id="${j.id}">
      <div><div class="title">${epLabel(j.path)}</div>
        <div class="sub">${episode(j.path).show ? `<span class="ep-show">${esc(episode(j.path).show)}</span>` : ""}<span class="tag warn">Needs subtitles</span>
          <span>${esc(j.record.needs_subtitles)}.${j.record.subtitle_search ? ` <b>Asking Bazarr for ${esc(j.record.subtitle_search)} subtitles…</b>` : ""}${j.record.subtitle_search_result ? ` ${esc(j.record.subtitle_search_result)}.` : ""}</span></div>
        <div class="row" style="gap:6px;margin-top:8px;flex-wrap:wrap">
          ${(j.record.subtitle_choices || []).length ? `<select data-pick-for="${j.id}" aria-label="Subtitle to use">${j.record.subtitle_choices.map((c) => `<option value="${esc(c.id)}">${esc(subLabel(c))}</option>`).join("")}</select>
          <button class="sm" data-use="${j.id}" title="Translate this subtitle into English and dub from it. Nearly as good as an English subtitle when it is a person's translation.">Use this subtitle</button>` : `<span class="muted small">No subtitles in other languages yet.</span>`}
          <span class="vsep"></span>
          <select data-lang-for="${j.id}" aria-label="Language to search for">${SUB_LANGS.map(([v, n]) => `<option value="${v}">${n}</option>`).join("")}</select>
          <button class="sm" data-search="${j.id}" title="Ask Bazarr to search its providers. It saves what it finds next to the file.">Search Bazarr</button>
        </div></div>
      <div class="btn-group"><button class="ghost sm" data-act="cancel" data-id="${j.id}">Remove</button>
        ${j.started ? `<button class="sm" data-log="${j.id}" data-name="${esc(j.path)}">Log</button>` : ""}
        <button class="sm" data-speech="${j.id}" title="Dub this file by translating what recognition hears. Much less accurate than any subtitle.">Dub from the speech anyway…</button>
        <button class="sm" data-recheck="${j.id}" title="Add a subtitle next to the file or in Bazarr first. The analysis so far is kept.">Look for English again</button></div></div>` : `<div class="panel job needs" data-id="${j.id}">
      <div><div class="title">${epLabel(j.path)}</div>
        <div class="sub">${episode(j.path).show ? `<span class="ep-show">${esc(episode(j.path).show)}</span>` : ""}<span class="tag warn">Review before dubbing</span>
          <span>${esc(j.message.replace(/^waiting for review:?\s*/, "") || "nothing flagged")}</span></div></div>
      <div class="btn-group"><button class="ghost sm" data-act="cancel" data-id="${j.id}">Remove</button>
        <button class="sm" data-log="${j.id}" data-name="${esc(j.path)}">Log</button>
        ${rerunMenu(j.id)}<a class="button primary" href="#review/${j.id}">Review</a></div></div>`).join("")}
    ${items.map((x) => `<div class="panel job needs">
      <div><div class="title">${epLabel(x.name)}</div>
        <div class="sub"><span class="ep-show">${esc(episode(x.name).show)}</span><span class="tag ok">Dubbed</span>
          <span>finished ${esc(ago(x.finished))} · ${plural(x.moments, "moment")} to listen to · original (${gb(x.original_size)}) set aside</span></div></div>
      <div class="btn-group"><a class="button primary" href="#verify/${x.id}" title="Listen to the dub, fix any line, then keep it or put the original back">Check the dub</a></div></div>`).join("")}
    </div>`;
  loadNeeds.jobs = jobs;
  wireRerun(box, () => { loadNeeds(); loadQueue(); refreshStatus(); });
  box.querySelectorAll("[data-log]").forEach((b) => (b.onclick = () => openLog(Number(b.dataset.log), b.dataset.name)));
  box.querySelectorAll("[data-use]").forEach((b) => (b.onclick = async () => {
    const subtitle = box.querySelector(`[data-pick-for="${b.dataset.use}"]`).value;
    await api(`/jobs/${b.dataset.use}/subtitles/use`, { body: { subtitle } }).catch(fail);
    loadNeeds(); loadQueue(); refreshStatus();
  }));
  box.querySelectorAll("[data-search]").forEach((b) => (b.onclick = async () => {
    const language = box.querySelector(`[data-lang-for="${b.dataset.search}"]`).value;
    await api(`/jobs/${b.dataset.search}/subtitles/search`, { body: { language } }).catch(fail);
    loadNeeds();
  }));
  box.querySelectorAll("[data-recheck]").forEach((b) => (b.onclick = async () => {
    await api(`/jobs/${b.dataset.recheck}/subtitles/recheck`, { method: "POST" }).catch(fail);
    loadNeeds(); loadQueue(); refreshStatus();
  }));
  box.querySelectorAll("[data-speech]").forEach((b) => (b.onclick = async () => {
    if (!confirm("Dub this file from the speech, with no subtitles to follow?\n\nThe English comes from what speech recognition hears, which is much less accurate. This applies to this file only.")) return;
    await api(`/jobs/${b.dataset.speech}/subtitles/dub-from-speech`, { method: "POST" }).catch(fail);
    loadNeeds(); loadQueue(); refreshStatus();
  }));
  box.querySelectorAll("[data-act=cancel]").forEach((b) => (b.onclick = async () => {
    if (!confirm("Remove this episode from the queue? Its working files are deleted.")) return;
    await api(`/jobs/${b.dataset.id}`, { method: "DELETE" }).catch(fail);
    loadNeeds(); loadQueue(); refreshStatus();
  }));
}

const AFTER_REVIEW = ["review", "translate", "speak", "check", "finalize", "condense", "bwe", "mix", "listen", "deliver"];

async function loadQueue() {
  const all = await api("/jobs?view=queue");
  const box = $("#jobs");
  if (!box) return;
  const jobs = all.filter((j) => j.status !== "review");
  const total = jobs.reduce((a, j) => a + (j.eta || 0), 0);
  const head = $("#qtotal");
  if (head) head.textContent = total ? `about ${mins(total)} for everything in the queue` : "";
  if (!jobs.length) {
    box.innerHTML = `<div class="panel empty"><b>Nothing is being dubbed</b>${all.length ? "Episodes waiting for your review are above." : "Pick episodes below and add them to the queue."}</div>`;
    return;
  }
  let qpos = 0;
  box.innerHTML = jobs.map((j, i) => {
    const live = j.live || {}, pct = Math.round((j.progress || 0) * 100);
    const st = j.status === "waiting" ? `<span class="tag warn"><span class="dot"></span>Waiting for the GPU</span>`
      : j.status === "running" ? `<span class="tag ok live"><span class="dot"></span>Dubbing</span>`
      : `<span class="tag">${(qpos = jobs.slice(0, i).filter((x) => x.status === "queued").length) ? `${qpos + 1}${["st", "nd", "rd"][qpos] || "th"} in line` : "Next up"}</span>`;
    const early = !AFTER_REVIEW.includes(j.step || "");
    const holding = (j.options || {}).review === "always";
    const step = live.steps ? `Step ${live.step_index + 1} of ${live.steps}: <b>${esc(j.step_title)}</b>` : j.step_title ? `<b>${esc(j.step_title)}</b>` : "";
    return `<div class="panel job" data-id="${j.id}">
      <div><div class="title">${epLabel(j.path)}</div>
        <div class="sub">${episode(j.path).show ? `<span class="ep-show">${esc(episode(j.path).show)}</span>` : ""}${st}
          ${j.status === "queued" && j.eta != null ? `<span>about ${mins(j.eta)}</span>` : ""}
          ${j.status === "queued" && j.options && j.options.start_now ? `<span class="tag accent" title="It runs even while the queue is paused">Starting next</span>` : ""}
          ${j.options && j.options.voice === "house" ? `<span class="tag" title="Dubbed in house voices designed for each character, not the actors' own">House voices</span>` : ""}
          ${holding && early ? `<span class="tag accent" title="It pauses for your review before anything is translated">Will stop for review</span>` : ""}</div>
        ${j.status !== "queued" ? `<div class="meta"><span>${step}${j.message ? ` · ${esc(j.message)}` : ""}</span>
          <span class="num nowrap">${j.eta != null ? `about ${mins(j.eta)} left · ` : ""}${pct} %</span></div>
          <div class="progress"><div style="width:${pct}%"></div></div>` : ""}</div>
      <div class="btn-group">
        ${j.status === "running" ? `<a class="button sm" href="#review/${j.id}" title="See what Ai Dub has decided so far">Look</a>` : ""}
        ${j.status === "queued" ? (j.options && j.options.start_now
          ? `<button class="sm" data-act="unstart" title="Back to waiting its turn">Don't start</button>`
          : `<button class="sm" data-act="start" title="Run this one next, even while the queue is paused">Start now</button>`) : ""}
        ${j.status === "queued" ? `<button class="sm" data-act="up" title="Move up" ${i === 0 || jobs[i - 1].status !== "queued" ? "disabled" : ""}>↑</button><button class="sm" data-act="down" title="Move down" ${i === jobs.length - 1 ? "disabled" : ""}>↓</button>` : ""}
        <button class="sm" data-act="log">Log</button>
        <button class="sm ghost" data-act="cancel" style="color:var(--bad)">${j.status === "queued" && !j.started ? "Remove" : "Cancel"}</button>
      </div>
      </div>`;
  }).join("");
  box.querySelectorAll("button[data-act]").forEach((b) => {
    const id = Number(b.closest(".job").dataset.id);
    b.onclick = async () => {
      const act = b.dataset.act;
      try {
        if (act === "up" || act === "down") await api(`/jobs/${id}/move`, { body: { direction: act === "up" ? -1 : 1 } });
        if (act === "cancel") {
          const j = jobs.find((x) => x.id === id) || {};
          if (j.status === "queued" && !j.started) {
            if (!confirm("Remove this episode from the queue?")) return;
            await api(`/jobs/${id}`, { method: "DELETE" });
          } else {
            if (!confirm("Stop this episode? What it has done so far is kept: Retry in History carries on from the last finished step, and Remove there deletes its working files.")) return;
            await api(`/jobs/${id}/cancel`, { body: {} });
            toast("Stopped; its working files are kept in History");
          }
        }
        if (act === "start" || act === "unstart") await api(`/jobs/${id}/start-now`, { body: { on: act === "start" } });
        if (act === "hold") { await api(`/jobs/${id}/review/hold`, { body: {} }); toast("It will stop for review before anything is translated"); }
        if (act === "log") { openLog(id, (jobs.find((x) => x.id === id) || {}).path || ""); return; }
      } catch (e) { fail(e); }
      loadQueue(); refreshStatus();
    };
  });
}
loadQueue.n = 0;

// History ------------------------------------------------------------------------------------
const HIST = { filter: "all", q: "", open: new Set(), shut: new Set(store.get("histShut", [])), older: new Set() };

async function pageHistory() {
  const jobs = await api("/jobs?view=history");
  pageHistory.jobs = jobs;
  const n = (f) => jobs.filter(f).length;
  const junk = jobs.filter((j) => j.status === "skipped" || j.status === "cancelled");
  main.innerHTML = `
    <div class="page-head"><div class="grow"><h1>History</h1><p>Every episode Ai Dub has finished, skipped or stopped, by show.</p></div>
      <div class="filters">
        <div class="seg" id="hfilter">${[["all", "All", jobs.length], ["check", "To check", n((j) => (j.record || {}).verify === "pending")],
          ["done", "Done", n((j) => j.status === "done")], ["failed", "Failed", n((j) => j.status === "failed")]]
          .map(([k, t, c]) => `<button data-v="${k}" class="${HIST.filter === k ? "on" : ""}">${t} <span class="faint">${c}</span></button>`).join("")}</div>
        <input type="search" id="hsearch" placeholder="Search episodes…" value="${esc(HIST.q)}">
        ${junk.length ? `<button class="sm ghost" id="hclear" title="Remove skipped and cancelled episodes from the list">Clear ${junk.length} skipped / cancelled</button>` : ""}</div></div>
    <div id="hgroups"></div>`;
  $("#hfilter").querySelectorAll("button").forEach((b) => (b.onclick = () => { HIST.filter = b.dataset.v; pageHistory(); }));
  $("#hsearch").oninput = (e) => { HIST.q = e.target.value; renderHistory(); };
  if ($("#hclear")) $("#hclear").onclick = async () => {
    if (!confirm(`Remove ${plural(junk.length, "skipped or cancelled episode")} from the history? Nothing was dubbed for them.`)) return;
    for (const j of junk) await api(`/jobs/${j.id}`, { method: "DELETE" }).catch(() => {});
    toast(`Cleared ${plural(junk.length, "entry", "entries")}`);
    pageHistory();
  };
  renderHistory();
}

function historyResult(j) {
  const r = j.record || {};
  const v = { pending: `<span class="tag warn">Not checked yet</span>`, good: `<span class="tag ok">Kept · original deleted</span>`,
    restored: `<span class="tag">Original put back</span>`, redo: `<span class="tag">Replaced by a redo</span>` }[r.verify];
  const st = { done: `<span class="tag ok">Dubbed</span>`, failed: `<span class="tag bad">Failed</span>`, skipped: `<span class="tag">Skipped</span>`,
    cancelled: `<span class="tag">Cancelled</span>` }[j.status] || `<span class="tag">${esc(j.status)}</span>`;
  return v && j.status === "done" ? v : st;
}

function renderHistory() {
  const jobs = (pageHistory.jobs || []).filter((j) => {
    const r = j.record || {};
    if (HIST.filter === "check" && r.verify !== "pending") return false;
    if (HIST.filter === "done" && j.status !== "done") return false;
    if (HIST.filter === "failed" && j.status !== "failed") return false;
    return !HIST.q || j.path.toLowerCase().includes(HIST.q.toLowerCase());
  });
  const box = $("#hgroups");
  if (!jobs.length) { box.innerHTML = `<div class="panel empty"><b>Nothing here</b>${HIST.q || HIST.filter !== "all" ? "No episode matches." : "Finished episodes appear here."}</div>`; return; }
  // By show; within a show, one row per episode (its latest attempt) with earlier attempts folded under it.
  const shows = new Map();
  for (const j of jobs) {
    const key = j.profile;
    if (!shows.has(key)) shows.set(key, { name: showName(j.path, j.profile), eps: new Map() });
    const g = shows.get(key);
    if (!g.eps.has(j.path)) g.eps.set(j.path, []);
    g.eps.get(j.path).push(j);  // newest first: the list comes sorted by finish time
  }
  box.innerHTML = [...shows.entries()].map(([key, g]) => {
    const latest = [...g.eps.values()].map((a) => a[0]);
    const done = latest.filter((j) => j.status === "done" && (j.record || {}).qc);
    const avgLeft = done.length ? done.reduce((a, j) => a + ((j.record.qc.fallback_rate) || 0), 0) / done.length : null;
    const timed = latest.filter((j) => j.started && j.finished);
    const avgTook = timed.length ? timed.reduce((a, j) => a + (j.finished - j.started), 0) / timed.length : null;
    const shut = HIST.shut.has(key);
    return `<div class="panel flush hgroup">
      <div class="hgroup-head ${shut ? "" : "open"}" data-show="${esc(key)}" role="button" tabindex="0"><span class="chev">▸</span>
        <b>${esc(g.name)}</b><span class="tag">${plural(g.eps.size, "episode")}</span>
        <span class="stats grow">${avgTook ? `<span>about <b>${mins(avgTook)}</b> each</span>` : ""}${avgLeft != null ? `<span><b>${(avgLeft * 100).toFixed(1)} %</b> left in original on average</span>` : ""}</span>
        <a class="button sm ghost" href="#profiles/${encodeURIComponent(key)}" title="The show's page">Show page</a></div>
      ${shut ? "" : `<div class="tablewrap"><table class="hist"><thead><tr><th>Episode</th><th>Result</th><th>Dub</th><th>Finished</th><th></th></tr></thead><tbody>
        ${[...g.eps.values()].map((attempts) => attempts.map((j, i) => historyRow(j, i, attempts.length)).join("")).join("")}</tbody></table></div>`}
    </div>`;
  }).join("");
  box.querySelectorAll(".hgroup-head").forEach((h) => {
    const flip = (e) => { if (e.target.closest("a")) return; const k = h.dataset.show; HIST.shut.has(k) ? HIST.shut.delete(k) : HIST.shut.add(k); store.set("histShut", [...HIST.shut]); renderHistory(); };
    h.onclick = flip;
    h.onkeydown = (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); flip(e); } };
  });
  box.querySelectorAll("button[data-act]").forEach((b) => {
    const id = Number(b.closest("tr").dataset.id);
    b.onclick = async () => {
      const act = b.dataset.act;
      if (act === "details") { HIST.open.has(id) ? HIST.open.delete(id) : HIST.open.add(id); renderHistory(); return; }
      if (act === "older") { HIST.older.has(id) ? HIST.older.delete(id) : HIST.older.add(id); renderHistory(); return; }
      try {
        if (act === "retry") { await api(`/jobs/${id}/retry`, { body: {} }); toast("Queued again from the failed step"); }
        if (act === "remove") {
          const j = pageHistory.jobs.find((x) => x.id === id);
          const pending = (j.record || {}).verify === "pending";
          if (!confirm(pending ? "Remove this episode from history? Its check and review files are deleted (the dub and the set-aside original stay; manage the original under Originals)."
            : j.work_bytes ? `Remove this episode from history and delete its working files (${gb(j.work_bytes)})? Retry can't carry on from them after that.`
            : "Remove this episode from history? Any working files left are deleted.")) return;
          await api(`/jobs/${id}`, { method: "DELETE" });
        }
      } catch (e) { return fail(e); }
      pageHistory(); refreshStatus();
    };
  });
  wireRerun(box, () => { pageHistory(); refreshStatus(); });
}

// Run a job again from one of its steps: that step and the ones after it are done again.
function canRerun(j) {
  const r = j.record || {};
  if (j.status === "done") return r.verify === "pending";   // its working files are kept until the check
  return ["failed", "cancelled", "review"].includes(j.status) && (j.status === "review" || j.work_bytes > 0);
}
function rerunMenu(id) {
  const steps = (status && status.steps) || [];
  return `<select class="sm" data-rerun="${id}" title="Run this episode again from a step: what that step and the ones after it made is done again; the steps before it are kept" aria-label="Run again from a step">
    <option value="">Run again from…</option>${steps.map((s) => `<option value="${esc(s.name)}">${esc(s.title)}</option>`).join("")}</select>`;
}
function wireRerun(box, after) {
  box.querySelectorAll("[data-rerun]").forEach((sel) => (sel.onchange = async () => {
    const step = sel.value, title = sel.options[sel.selectedIndex].text;
    sel.value = "";
    if (!step) return;
    const j = ((pageHistory.jobs || []).concat(loadNeeds.jobs || [])).find((x) => x.id === Number(sel.dataset.rerun)) || {};
    const pending = j.status === "done";
    if (!confirm(`Run this episode again from “${title}”? What that step and the ones after it made is done again; the steps before it are kept.`
      + (pending ? " The original goes back in place of the dub first." : ""))) return;
    try {
      const r = await api(`/jobs/${sel.dataset.rerun}/rerun`, { body: { from: step } });
      toast(`Queued: ${r.message}`);
    } catch (e) { return fail(e); }
    after();
  }));
}

// One attempt at an episode: the latest is a full row; earlier ones fold under it.
function historyRow(j, i, n) {
  const r = j.record || {}, qc = r.qc || {};
  const head = i === 0, showingOlder = HIST.older.has(j.id);
  if (!head) {
    const latest = (pageHistory.jobs || []).find((x) => x.path === j.path);
    if (!latest || !HIST.older.has(latest.id)) return "";
  }
  const took = j.started && j.finished ? mins(j.finished - j.started) : "";
  const stats = j.status === "done" && qc.dubbed_lines != null
    ? `<div class="stats"><span><b>${qc.dubbed_lines}</b> lines</span><span><b>${((qc.fallback_rate || 0) * 100).toFixed(1)} %</b> left in original</span>${took ? `<span>took <b>${took}</b></span>` : ""}</div>` : "";
  const open = HIST.open.has(j.id);
  return `<tr data-id="${j.id}" class="${head ? "" : "older"}"><td>${head ? `<div class="ep">${epLabel(j.path)}</div>`
      : `<div class="msg">↳ earlier attempt (job ${j.id})</div>`}
      <div class="msg">${j.status !== "done" || r.verify === "redo" ? esc(j.message) : ""}</div>
      ${head && n > 1 ? `<button class="sm ghost" data-act="older" style="margin-top:4px">${showingOlder ? "Hide" : "Show"} ${plural(n - 1, "earlier attempt")}</button>` : ""}
      ${qc.subtitle_track && qc.subtitle_track.trusted === false
        ? `<div class="msg" style="color:var(--warn)">Dubbed from the speech: ${qc.subtitle_track.why === "no English subtitle" ? "no English subtitle was used" : `the English subtitles weren't good enough (${esc(qc.subtitle_track.why)})`}</div>` : ""}
      ${r.check_error ? `<div class="msg" style="color:var(--warn)">The check files couldn't be kept: ${esc(r.check_error)}</div>` : ""}</td>
    <td>${historyResult(j)}</td><td>${stats}</td><td class="small muted nowrap">${esc(when(j.finished))}</td>
    <td class="actions"><div class="btn-group">
      ${r.verify === "pending" ? `<a class="button sm primary" href="#verify/${j.id}">Check</a>` : ""}
      ${j.status === "failed" ? `<button class="sm" data-act="retry" title="Continue from the step that failed">Retry</button>` : ""}
      ${j.status === "cancelled" && j.work_bytes ? `<button class="sm" data-act="retry" title="Carry on from the last finished step">Retry</button>` : ""}
      ${head && canRerun(j) ? rerunMenu(j.id) : ""}
      <button class="sm ghost" data-act="details">${open ? "Hide" : "Details"}</button>
      <button class="sm ghost" data-act="remove" title="Remove from history (deletes its working files${j.work_bytes ? `, ${gb(j.work_bytes)}` : ""})">✕${j.work_bytes ? ` <span class="faint">${gb(j.work_bytes)}</span>` : ""}</button></div></td></tr>
    ${open ? `<tr class="detail"><td colspan="5">${historyDetail(j)}</td></tr>` : ""}`;
}

function historyDetail(j) {
  const r = j.record || {}, qc = r.qc || {};
  if (!r.version) return `<div class="kv"><span>Message</span><span>${esc(j.message)}</span>
    ${j.status === "failed" ? `<span>Working files kept</span><span>${gb(j.work_bytes || 0)}</span>` : ""}</div>${r.error ? `<pre>${esc(r.error)}</pre>` : ""}`;
  return `<div class="kv">
      <span>File</span><span style="overflow-wrap:anywhere">${esc(j.path)}</span>
      <span>Message</span><span>${esc(j.message)}</span>
      <span>Show profile</span><span><a href="#profiles/${encodeURIComponent(j.profile)}">${esc(j.profile)}</a></span>
      <span>Text from</span><span>${esc(r.text_source || "")}</span>
      <span>Lines</span><span>${esc(counts(qc.lines))}</span>
      <span>Timing</span><span>${esc(counts(qc.fit))}</span>
      <span>Left in the original</span><span>${((qc.fallback_rate || 0) * 100).toFixed(1)} %</span>
      <span>Minor-speaker voices</span><span>${esc(counts(qc.minor_speaker_substitutions))}</span>
      <span>Subtitle tracks added</span><span>${esc(((r.delivered || {}).subtitle_tracks || []).map((s) => s.title).join(", ") || "none")}</span>
      <span>Step times</span><span>${esc(Object.entries(r.timings || {}).map(([k, v]) => `${k} ${dur(v)}`).join(", "))}</span>
      <span>Ai Dub</span><span>${esc(r.version)}</span>
      <span>Models</span><span class="small">${esc(Object.entries(r.models || {}).map(([k, v]) => `${k}: ${v}`).join("; "))}</span>
    </div>
    ${(qc.fallback_lines || []).length ? `<details style="margin-top:10px"><summary>${plural(qc.fallback_lines.length, "line")} kept in the original language</summary>
      <pre>${esc(qc.fallback_lines.map((l) => `${dur(l.start).padStart(7)}  ${l.reason}`).join("\n"))}</pre></details>` : ""}
    ${r.error ? `<pre>${esc(r.error)}</pre>` : ""}`;
}

// Shows (profiles) ------------------------------------------------------------------------------
async function pageProfiles(slug) {
  if (slug) return pageProfile(slug);
  const list = await api("/profiles");
  main.innerHTML = `<div class="page-head"><div class="grow"><h1>Shows</h1>
      <p>What Ai Dub remembers per show: voices, names and terms, and its rules. Each dubbed episode adds to it.</p></div></div>` +
    (list.length ? `<div class="panel flush tablewrap"><table>
    <thead><tr><th>Show</th><th>Episodes</th><th>Voices</th><th>Glossary</th><th>Size</th></tr></thead><tbody>
    ${list.map((p) => `<tr style="cursor:pointer" data-slug="${esc(p.slug)}"><td><a href="#profiles/${encodeURIComponent(p.slug)}"><b>${esc(p.name)}</b></a></td>
      <td class="num">${p.episodes}</td><td class="num">${p.characters}</td><td class="num">${p.glossary} terms</td><td class="num muted">${gb(p.size)}</td></tr>`).join("")}</tbody></table></div>`
      : `<div class="panel empty"><b>No shows yet</b>One is made for each show you dub.</div>`);
  main.querySelectorAll("tr[data-slug]").forEach((tr) => (tr.onclick = (e) => { if (e.target.tagName !== "A") location.hash = `#profiles/${encodeURIComponent(tr.dataset.slug)}`; }));
}

const VOICES_SHOWN = 12;
const SMALL_S = 8;  // a voice with less clean audio than this is "small": worth merging into a bigger one
const PROF = { tab: store.get("profTab", "settings"), all: false, small: false };
const EP_STATE = { "not dubbed": "", queued: "accent", dubbing: "accent", "waiting for review": "warn", "to check": "warn",
  dubbed: "ok", failed: "bad", skipped: "", cancelled: "" };

async function pageProfile(slug) {
  const p = await api("/profiles/" + encodeURIComponent(slug));
  pageProfile.p = p;
  const gloss = Object.entries(p.glossary);
  const tabs = [["settings", "Settings"], ["episodes", "Episodes"], ["voices", `Voices <span class="faint">${p.characters.length}</span>`],
    ["glossary", `Glossary <span class="faint">${gloss.length}</span>`]];
  main.innerHTML = `
    <div class="page-head"><div class="grow"><div class="small"><a href="#profiles">Shows</a> <span class="faint">›</span></div><h1>${esc(p.name)}</h1>
      <p>${plural(p.episodes.length, "episode")} dubbed · ${plural(p.characters.length, "voice")} · ${plural(gloss.length, "glossary term")} · ${gb(p.size)}</p></div>
      <button class="danger" id="delprof">Delete show</button></div>
    <div class="tabs" id="ptabs">${tabs.map(([k, t]) => `<button data-tab="${k}" class="${PROF.tab === k ? "on" : ""}">${t}</button>`).join("")}</div>
    <div id="ptab"></div>`;
  $("#ptabs").querySelectorAll("button").forEach((b) => (b.onclick = () => { PROF.tab = b.dataset.tab; store.set("profTab", PROF.tab); pageProfile(slug); }));
  $("#delprof").onclick = async () => {
    if (!confirm(`Delete everything Ai Dub remembers about "${p.name}"? Its voices and glossary are removed and the next episode starts fresh.`)) return;
    await api(`/profiles/${encodeURIComponent(slug)}?confirm=true`, { method: "DELETE" }).catch(fail);
    location.hash = "#profiles";
  };
  await ({ settings: profileSettings, episodes: profileEpisodes, voices: profileVoices, glossary: profileGlossary }[PROF.tab] || profileSettings)(slug, p);
}

function profileSettings(slug, p) {
  $("#ptab").innerHTML = `
    <div class="panel"><h3>Voices</h3>
      <div class="field-grid" style="margin-top:10px">
        <span class="lab">Dub voices</span><span><select id="vmode"><option value="">As in Settings (${p.default_voice === "house" ? "house voices" : "the actors' own"})</option>
          <option value="clone">The actors' own voices, cloned from the film</option><option value="house">House voices, designed to suit each character</option></select></span>
        <span class="help">House voices copy nothing of the actors: each character gets a voice of its own made to match their gender, age, pitch, pace and manner, kept for every episode. The original's emotion and timing are still followed. Applies to episodes dubbed from now on.</span>
      </div></div>
    <div class="panel"><h3>Translation</h3>
      <div class="field-grid" style="margin-top:10px">
        <span class="lab">Honorifics</span><span><select id="hon"><option value="keep">Keep them (-san, -kun…)</option><option value="drop">Drop them</option></select></span>
        <span class="lab">Style</span><span><select id="style"><option value="natural">Natural English</option><option value="close">Close to the original</option></select></span>
        <span class="help">Both apply to lines translated from the speech. Lines dubbed from English subtitles keep the subtitles' own wording.</span>
      </div></div>
    <div class="panel"><h3>Show rules</h3><div id="rules"><span class="muted small">Loading…</span></div></div>`;
  showRules(slug);
  $("#hon").value = p.settings.honorifics || "keep";
  $("#style").value = p.settings.style || "natural";
  $("#vmode").value = p.settings.voice || "";
  const save = () => api("/profiles/" + encodeURIComponent(slug), { method: "PATCH", body: { settings: { honorifics: $("#hon").value, style: $("#style").value, voice: $("#vmode").value } } }).then(() => toast("Saved")).catch(fail);
  $("#hon").onchange = save; $("#style").onchange = save; $("#vmode").onchange = save;
}

// Every episode in the show's folders and how far it is; the rest can be queued from here.
async function profileEpisodes(slug) {
  $("#ptab").innerHTML = `<div class="loading">Looking through the show's folders…</div>`;
  const eps = (await api(`/profiles/${encodeURIComponent(slug)}/episodes`)).episodes;
  const can = (e) => ["not dubbed", "failed", "skipped", "cancelled"].includes(e.state);
  const by = {};
  for (const e of eps) by[e.state] = (by[e.state] || 0) + 1;
  const pick = new Set();
  $("#ptab").innerHTML = eps.length ? `<div class="panel flush">
      <div class="browser-bar"><span class="stats grow">${Object.entries(by).map(([k, n]) => `<span><b>${n}</b> ${esc(k)}</span>`).join("")}</span>
        <button class="sm ghost" id="epall" ${eps.some(can) ? "" : "disabled"}>Select all not dubbed</button>
        <button class="sm primary" id="epqueue" disabled>Queue selected</button></div>
      <div class="tablewrap" style="max-height:640px;overflow:auto"><table><thead><tr><th style="width:36px"></th><th>Episode</th><th>Status</th><th>Size</th><th></th></tr></thead><tbody>
      ${eps.map((e, i) => `<tr data-i="${i}"><td>${can(e) ? `<input type="checkbox" class="eppick" aria-label="Select ${esc(e.name)}">` : ""}</td>
        <td><b>${epLabel(e.name)}</b>${e.folder ? `<div class="small faint">${esc(e.folder)}</div>` : ""}</td>
        <td><span class="tag ${EP_STATE[e.state] ?? ""}">${esc(e.state)}</span></td><td class="num muted nowrap">${gb(e.size)}</td>
        <td class="actions">${e.state === "to check" ? `<a class="button sm primary" href="#verify/${e.job}">Check</a>`
          : e.state === "waiting for review" ? `<a class="button sm primary" href="#review/${e.job}">Review</a>` : ""}</td></tr>`).join("")}
      </tbody></table></div></div>`
    : `<div class="panel empty"><b>No episodes found</b>Episodes show up here once one of the show's files has been queued.</div>`;
  if (!eps.length) return;
  const sync = () => { $("#epqueue").disabled = !pick.size; $("#epqueue").textContent = pick.size ? `Queue ${plural(pick.size, "episode")}` : "Queue selected"; };
  $("#ptab").querySelectorAll(".eppick").forEach((cb) => (cb.onchange = () => {
    const e = eps[Number(cb.closest("tr").dataset.i)];
    cb.checked ? pick.add(e.path) : pick.delete(e.path); sync();
  }));
  $("#epall").onclick = () => { $("#ptab").querySelectorAll(".eppick").forEach((cb) => { cb.checked = true; pick.add(eps[Number(cb.closest("tr").dataset.i)].path); }); sync(); };
  $("#epqueue").onclick = async () => {
    if (!confirm(`Queue ${plural(pick.size, "episode")} of ${pageProfile.p.name}? They use the show's settings, including its review setting.`)) return;
    try {
      const r = await api("/jobs", { body: { paths: [...pick], profile: slug } });
      toast(`Queued ${plural(r.added.length, "episode")}` + (r.errors.length ? `; ${r.errors.length} not added: ${r.errors[0].error}` : ""), !!r.errors.length);
    } catch (e) { return fail(e); }
    refreshStatus(); profileEpisodes(slug);
  };
}

async function profileVoices(slug, p) {
  const others = (cid) => p.characters.filter((c) => c.id !== cid).map((c) => `<option value="${c.id}">${esc(c.name)}</option>`).join("");
  const chars = [...p.characters].sort((a, b) => (b.clean_seconds || 0) - (a.clean_seconds || 0));
  const small = (c) => (c.clean_seconds || 0) < SMALL_S || (c.refs || []).length <= 1;
  const shown = chars.filter((c) => !PROF.small || small(c));
  const nSmall = chars.filter(small).length;
  $("#ptab").innerHTML = `
    <div id="suggest"></div>
    <div class="section-head" style="margin-top:6px"><div class="seg" id="vkind"><button data-v="all" class="${PROF.small ? "" : "on"}">All <span class="faint">${chars.length}</span></button>
      <button data-v="small" class="${PROF.small ? "on" : ""}" title="Less than ${SMALL_S} s of clean audio, or a single clip">Small voices <span class="faint">${nSmall}</span></button></div>
      <span class="faint small grow">Clips each character's dub voice is cloned from; most audio first</span>
      <input type="search" id="vfind" placeholder="Find a voice…"></div>
    <div class="chars">${shown.map((c, i) => `
      <div class="panel char" data-cid="${c.id}" data-name="${esc(c.name.toLowerCase())}" ${i >= VOICES_SHOWN && !PROF.all ? "hidden" : ""}>
        <div class="head"><input type="text" value="${esc(c.name)}" class="cname" aria-label="Name"><button class="sm" data-act="rename">Rename</button></div>
        <div class="small muted" style="margin-top:6px">${esc([c.gender, c.age].filter(Boolean).join(", ") || "Gender and age unknown")} · ${c.clean_seconds} s of clean audio
          ${c.voice_of ? ` · speaks with ${esc((p.characters.find((x) => x.id === c.voice_of) || {}).name || c.voice_of)}'s voice` : ""}</div>
        ${c.house ? `<div class="ref house" title="${esc(c.house.description || "")}"><span class="tag accent">House voice</span>
          <audio controls preload="none" src="/api/profiles/${encodeURIComponent(p.slug)}/ref?file=${encodeURIComponent(c.house.file)}"></audio>
          <button class="sm ghost" data-act="recast" title="Design a different voice for this character in the next dub">Recast</button></div>
          <div class="small faint">${esc(c.house.description || "")}</div>` : ""}
        <div class="refs">${(c.refs || []).map((r) => `<div class="ref" data-ref="${esc(r.file)}">
          <audio controls preload="none" src="/api/profiles/${encodeURIComponent(p.slug)}/ref?file=${encodeURIComponent(r.file)}"></audio>
          <span class="small muted num nowrap">${Number(r.duration).toFixed(1)} s</span>
          <label class="small" title="Keep: never replace this clip with a newer one"><input type="checkbox" data-act="lock" ${r.locked ? "checked" : ""}> Keep</label>
          <input type="checkbox" class="pick" title="Select, to split selected clips off as another character" aria-label="Select clip">
          <button data-act="rmref" class="sm ghost" title="Remove this clip">✕</button></div>`).join("") || `<p class="small muted">No clean clips yet.</p>`}</div>
        <div class="tools">
          ${p.characters.length > 1 ? `<select class="other sm" style="max-width:150px">${others(c.id)}</select><button class="sm" data-act="merge">Merge into this</button>` : ""}
          <button class="sm" data-act="split" title="Make the selected clips a new character">Split off selected</button>
          <span class="grow"></span><button data-act="delchar" class="sm ghost" style="color:var(--bad)">Delete</button>
        </div>
      </div>`).join("") || `<div class="panel empty"><b>No voices here</b>${PROF.small ? "No small voices: every voice has enough audio." : "They are made from the first dubbed episode."}</div>`}</div>
    ${shown.length > VOICES_SHOWN ? `<div class="row" style="justify-content:center"><button id="vall">${PROF.all ? "Show fewer" : `Show all ${shown.length} voices`}</button></div>` : ""}`;
  $("#vkind").querySelectorAll("button").forEach((b) => (b.onclick = () => { PROF.small = b.dataset.v === "small"; profileVoices(slug, p); }));
  $("#vfind").oninput = (e) => {
    const q = e.target.value.toLowerCase().trim();
    $("#ptab").querySelectorAll(".char[data-cid]").forEach((c, i) => (c.hidden = q ? !c.dataset.name.includes(q) : i >= VOICES_SHOWN && !PROF.all));
    if ($("#vall")) $("#vall").hidden = !!q;
  };
  if ($("#vall")) $("#vall").onclick = () => { PROF.all = !PROF.all; profileVoices(slug, p); };
  $("#ptab").querySelectorAll("[data-cid]").forEach((card) => {
    const cid = card.dataset.cid;
    const act = (body) => api(`/profiles/${encodeURIComponent(slug)}/characters/${cid}`, { body }).then(() => pageProfile(slug)).catch(fail);
    card.querySelectorAll("[data-act]").forEach((el) => {
      const a = el.dataset.act;
      const ref = el.closest(".ref") ? el.closest(".ref").dataset.ref : null;
      if (a === "lock") el.onchange = () => act({ action: "lock_ref", ref, locked: el.checked });
      else el.onclick = () => {
        if (a === "rename") act({ action: "rename", name: $(".cname", card).value });
        if (a === "rmref" && confirm("Remove this clip?")) act({ action: "remove_ref", ref });
        if (a === "merge" && confirm("Merge the chosen character into this one? Their clips join this voice.")) act({ action: "merge", other: $(".other", card).value });
        if (a === "split") {
          const refs = [...card.querySelectorAll(".ref")].filter((r) => $(".pick", r).checked).map((r) => r.dataset.ref);
          if (!refs.length) return toast("Select the clips that belong to another character first");
          act({ action: "split", refs, name: prompt("Name for the new character", "") || "" });
        }
        if (a === "delchar" && confirm("Delete this character and its clips?")) act({ action: "delete", confirm: true });
        if (a === "recast" && confirm("Design a different house voice for this character? The next dub of this show uses it.")) act({ action: "recast" });
      };
    });
    $(".cname", card).onkeydown = (e) => { if (e.key === "Enter") act({ action: "rename", name: e.target.value }); };
  });
  // Small voices that sound like a bigger one: one click to merge.
  const sug = (await api(`/profiles/${encodeURIComponent(slug)}/similar`).catch(() => ({ suggestions: [] }))).suggestions;
  if (!sug.length || !$("#suggest")) return;
  const sample = (cid) => { const c = p.characters.find((x) => x.id === cid); return c && c.refs && c.refs[0] ? c.refs[0].file : ""; };
  $("#suggest").innerHTML = `<div class="panel flush"><div class="browser-bar"><h3 class="grow" style="margin:0">Sound like the same person?</h3>
      <span class="small muted">Small voices that sound like a bigger one. Merging gives the line its voice from more audio.</span></div>
    <table><tbody>${sug.slice(0, 12).map((x, i) => `<tr data-i="${i}"><td><b>${esc(x.small_name)}</b> <span class="small muted">${x.small_seconds} s</span></td>
      <td class="small muted">sounds like</td><td><b>${esc(x.target_name)}</b></td><td class="num small muted">${Math.round(x.score * 100)} % alike</td>
      <td class="actions"><div class="btn-group">${sample(x.small) ? `<button class="sm ghost" data-hear="${esc(sample(x.small))}" title="Hear ${esc(x.small_name)}">▶ ${esc(x.small_name)}</button>` : ""}
        ${sample(x.target) ? `<button class="sm ghost" data-hear="${esc(sample(x.target))}" title="Hear ${esc(x.target_name)}">▶ ${esc(x.target_name)}</button>` : ""}
        <button class="sm" data-merge="${i}">Merge into ${esc(x.target_name)}</button></div></td></tr>`).join("")}</tbody></table></div>`;
  let playing = null;
  $("#suggest").querySelectorAll("[data-hear]").forEach((b) => (b.onclick = () => {
    if (playing) playing.pause();
    playing = new Audio(`/api/profiles/${encodeURIComponent(slug)}/ref?file=${encodeURIComponent(b.dataset.hear)}`);
    playing.play().catch(() => toast("Couldn't play the sample"));
  }));
  $("#suggest").querySelectorAll("[data-merge]").forEach((b) => (b.onclick = async () => {
    const x = sug[Number(b.dataset.merge)];
    if (!confirm(`Merge ${x.small_name} into ${x.target_name}? ${x.small_name}'s clips and lines join ${x.target_name}, for every episode of this show.`)) return;
    try { await api(`/profiles/${encodeURIComponent(slug)}/characters/${x.target}`, { body: { action: "merge", other: x.small } }); toast(`${x.small_name} is now ${x.target_name}`); } catch (e) { return fail(e); }
    pageProfile(slug);
  }));
}

// The glossary: click a term's English to change it in place.
function profileGlossary(slug, p) {
  const gloss = Object.entries(p.glossary).sort((a, b) => (b[1].count || 0) - (a[1].count || 0));
  $("#ptab").innerHTML = `<div class="panel flush">
      <div class="browser-bar"><input type="text" id="gsrc" placeholder="Term as said (e.g. 吾郎)"><input type="text" id="gen" placeholder="English (e.g. Goro)">
        <button id="gadd">Add</button><span class="grow"></span><input type="search" id="gfind" placeholder="Filter…"></div>
      <div class="tablewrap" style="max-height:640px;overflow:auto"><table id="gtable"><thead><tr><th>Term</th><th>English <span class="faint" style="text-transform:none;letter-spacing:0">(click to change)</span></th><th>Kind</th><th>Seen</th><th></th></tr></thead><tbody>
      ${gloss.map(([k, v]) => `<tr data-g="${esc((k + " " + v.en).toLowerCase())}" data-term="${esc(k)}"><td>${esc(k)}</td>
        <td class="gedit" tabindex="0" title="Click to change">${esc(v.en)}${v.edited ? ' <span class="tag accent">yours</span>' : ""}</td>
        <td class="small muted">${esc(v.type || "")}</td><td class="num muted">${v.count || 0}×</td>
        <td class="actions"><button class="sm ghost" data-gdel="${esc(k)}" title="Remove">✕</button></td></tr>`).join("")
        || `<tr><td colspan="5" class="muted">No terms yet.</td></tr>`}</tbody></table></div>
    </div>`;
  const put = (source, en) => api(`/profiles/${encodeURIComponent(slug)}/glossary`, { method: "PUT", body: { source, en } });
  $("#gfind").oninput = (e) => { const q = e.target.value.toLowerCase(); $("#gtable").querySelectorAll("tr[data-g]").forEach((tr) => (tr.hidden = !!q && !tr.dataset.g.includes(q))); };
  $("#gadd").onclick = async () => {
    if (!$("#gsrc").value.trim()) return toast("Enter the term as it's said first");
    try { await put($("#gsrc").value, $("#gen").value); } catch (e) { return fail(e); }
    pageProfile(slug);
  };
  $("#ptab").querySelectorAll(".gedit").forEach((td) => {
    const start = () => {
      if (td.querySelector("input")) return;
      const term = td.closest("tr").dataset.term, was = p.glossary[term].en;
      td.innerHTML = `<input type="text" value="${esc(was)}" style="width:100%">`;
      const inp = td.querySelector("input");
      inp.focus(); inp.select();
      let done = false;
      const finish = async (keep) => {
        if (done) return;
        done = true;
        const now = inp.value.trim();
        if (keep && now && now !== was) {
          try { await put(term, now); p.glossary[term] = { ...p.glossary[term], en: now, edited: true }; toast("Saved"); } catch (e) { fail(e); }
        }
        profileGlossary(slug, p);
      };
      inp.onkeydown = (e) => { if (e.key === "Enter") finish(true); if (e.key === "Escape") finish(false); };
      inp.onblur = () => finish(true);
    };
    td.onclick = start;
    td.onkeydown = (e) => { if (e.key === "Enter") start(); };
  });
  $("#ptab").querySelectorAll("[data-gdel]").forEach((b) => (b.onclick = async () => {
    if (!confirm(`Remove “${b.dataset.gdel}” from the glossary?`)) return;
    await api(`/profiles/${encodeURIComponent(slug)}/glossary?source=${encodeURIComponent(b.dataset.gdel)}`, { method: "DELETE" }).catch(fail);
    pageProfile(slug);
  }));
}

async function showRules(slug) {
  const box = $("#rules");
  const r = await api(`/profiles/${encodeURIComponent(slug)}/rules`);
  const names = { romaji_lyrics: "Romaji lines are lyrics", italic_quoted_lyrics: "Italics in quotation marks are lyrics",
    tilde_signs: "“~ text ~” is a sign, not spoken", narrator_dubbed: "The narrator's opening is dubbed" };
  box.innerHTML = `<div class="field-grid" style="margin-top:10px">
      <span class="lab">Review before dubbing</span><span><select id="ruleMode"><option value="">Default (${esc(r.default_review)})</option>
        <option value="off">Off: never stop</option><option value="unsure">When unsure</option><option value="always">Always</option></select></span>
      <span class="lab">How its subtitles are written</span><span class="row" style="gap:6px 18px">${Object.entries(names).map(([k, t]) =>
        `<label class="small"><input type="checkbox" data-habit="${k}" ${r.habits[k] ? "checked" : ""}> ${t}</label>`).join("")}</span>
      <span class="lab">Opening and ending</span><span>${r.regions.length ? `<table class="small"><tbody>
        ${r.regions.map((x) => `<tr><td>${esc(x.label || x.kind)}</td><td class="num">${x.seconds} s</td><td class="muted">from ${esc(x.episode)}</td>
          <td class="actions"><button class="sm ghost" data-unrule="${esc(x.id)}" title="Remove">✕</button></td></tr>`).join("")}</tbody></table>`
      : `<span class="small muted">None marked yet. Mark one on an episode's review page and tick “Use for every episode”.</span>`}</span>
    </div>`;
  $("#ruleMode").value = r.review || "";
  const save = (body) => api(`/profiles/${encodeURIComponent(slug)}/rules`, { method: "PUT", body }).then(() => toast("Saved")).catch(fail);
  $("#ruleMode").onchange = () => save({ review: $("#ruleMode").value });
  box.querySelectorAll("[data-habit]").forEach((cb) => (cb.onchange = () => {
    const habits = {};
    box.querySelectorAll("[data-habit]").forEach((x) => (habits[x.dataset.habit] = x.checked));
    save({ habits });
  }));
  box.querySelectorAll("[data-unrule]").forEach((b) => (b.onclick = async () => {
    if (!confirm("Remove this rule? Later episodes won't look for it.")) return;
    await save({ remove_regions: [b.dataset.unrule] });
    showRules(slug);
  }));
}

// Originals ------------------------------------------------------------------------------------
async function pageOriginals() {
  const data = await api("/originals");
  main.innerHTML = `<div class="page-head"><div class="grow"><h1>Originals</h1>
      <p>Each dubbed file's original is kept next to it as <code>.aidub-original</code> until you delete it: from the check page once you've listened
        to the dub, or here. Restore puts an original back under its own name and sets the dubbed copy aside.</p></div></div>
    <div class="panel flush">
      <div class="browser-bar"><span class="grow"><b>${plural(data.items.length, "file")}</b> <span class="muted">· ${gb(data.total)} in total</span>
          ${(data.disks || []).map((d) => `<span class="disk" title="${esc(d.name)}: ${gb(d.free)} free of ${gb(d.total)}"><span class="meter ${d.free / d.total < 0.1 ? "hot" : ""}"><div style="width:${Math.round((1 - d.free / d.total) * 100)}%"></div></span>${gb(d.free)} free</span>`).join("")}</span>
        <button class="sm" id="scan" title="Find set-aside files in the media folders">Rescan folders</button>
        <button class="sm danger" id="delsel" disabled>Delete selected</button>
        <button class="sm danger" id="delall" ${data.items.length ? "" : "disabled"}>Delete all</button></div>
      ${data.items.length ? `<div class="tablewrap"><table><thead><tr><th style="width:36px"><input type="checkbox" id="pickall" aria-label="Select all"></th>
        <th>File</th><th>Kind</th><th>Size</th><th>Set aside</th><th></th></tr></thead><tbody>
      ${data.items.map((o) => `<tr data-id="${o.id}"><td><input type="checkbox" class="pick"></td>
        <td style="overflow-wrap:anywhere"><b>${epLabel(o.path)}</b><div class="small faint">${esc(o.path)}</div>
          ${o.check_pending ? `<a class="tag warn" href="#verify/${o.job_id}" title="Listen to the dub before deleting its original">Dub not checked yet · Check it</a>` : ""}</td>
        <td><span class="tag ${o.kind === "original" ? "" : "accent"}">${esc(o.kind)}</span></td><td class="num nowrap">${gb(o.size)}</td>
        <td class="small muted nowrap">${esc(when(o.created))}</td>
        <td class="actions"><button class="sm" data-act="restore">Restore</button></td></tr>`).join("")}</tbody></table></div>`
        : `<div class="empty"><b>Nothing set aside</b>Originals show up here after a dub, until you delete them.</div>`}
    </div>`;
  const picks = () => [...main.querySelectorAll("tr[data-id]")].filter((r) => $(".pick", r).checked).map((r) => Number(r.dataset.id));
  const sync = () => { const n = picks().length; $("#delsel").disabled = !n; $("#delsel").textContent = n ? `Delete ${n} selected` : "Delete selected"; };
  main.querySelectorAll(".pick").forEach((cb) => (cb.onchange = sync));
  if ($("#pickall")) $("#pickall").onchange = (e) => { main.querySelectorAll(".pick").forEach((cb) => (cb.checked = e.target.checked)); sync(); };
  const del = async (ids) => {
    const size = data.items.filter((o) => ids.includes(o.id)).reduce((a, o) => a + o.size, 0);
    const unchecked = data.items.filter((o) => ids.includes(o.id) && o.check_pending).length;
    if (!confirm(`Permanently delete ${plural(ids.length, "file")}, ${gb(size)}? This cannot be undone.`
      + (unchecked ? `\n\n${plural(unchecked, "of them belongs", "of them belong")} to a dub you haven't checked yet.` : ""))) return;
    try { const r = await api("/originals/delete", { body: { ids, confirm: true } }); toast(`Deleted ${plural(r.deleted, "file")}, freed ${gb(r.freed)}`); } catch (e) { fail(e); }
    pageOriginals(); refreshStatus();
  };
  $("#delsel").onclick = () => del(picks());
  $("#delall").onclick = () => del(data.items.map((o) => o.id));
  $("#scan").onclick = async () => { try { const r = await api("/originals/scan", { body: {} }); toast(r.added ? `Found ${r.added} more` : "Nothing new found"); } catch (e) { fail(e); } pageOriginals(); refreshStatus(); };
  main.querySelectorAll("[data-act=restore]").forEach((b) => (b.onclick = async () => {
    if (!confirm("Restore this file under its own name? The current file is set aside in its place.")) return;
    try { toast((await api(`/originals/${b.closest("tr").dataset.id}/restore`, { body: {} })).message); } catch (e) { fail(e); }
    pageOriginals();
  }));
}

// Models ------------------------------------------------------------------------------------
async function pageModels() {
  const list = await api("/models");
  const busy = list.some((m) => m.job === "queued" || m.job === "installing");
  const missing = list.filter((m) => !(m.installed && m.weights)).length;
  main.innerHTML = `<div class="page-head"><div class="grow"><h1>Models</h1>
      <p>Nothing is bundled with Ai Dub. Each model is downloaded from its official source into the models folder and runs in its own
        environment; downloads total tens of GB, and each model keeps its own licence.</p></div>
      <button id="voices" title="Design the small library of generic voices used when a speaker has too little audio">Make generic voices</button>
      <button class="primary" id="installall" ${missing && !busy ? "" : "disabled"}>Install all missing</button></div>
    <div class="callout ${missing ? "warn" : ""}" style="margin-bottom:14px">${missing ? `${missing} of ${list.length} models aren't installed yet: episodes can't be dubbed until they are.`
      : `All ${list.length} models are installed and ready.`}</div>
    <div class="panel flush tablewrap"><table>
      <thead><tr><th>Step</th><th>Model</th><th>Licence</th><th>Size</th><th>Status</th><th></th></tr></thead><tbody>
      ${list.map((m) => {
        const st = m.job === "installing" ? `<span class="tag warn live"><span class="dot"></span>Installing</span>` : m.job === "queued" ? `<span class="tag">Queued</span>`
          : m.job === "failed" ? `<span class="tag bad">Failed</span>` : m.installed && m.weights ? `<span class="tag ok">Ready</span>`
          : m.installed ? `<span class="tag warn">Weights missing</span>` : `<span class="tag">Not installed</span>`;
        return `<tr data-name="${esc(m.name)}"><td><b>${esc(m.title)}</b></td><td class="small">${esc(m.models)}<div class="faint">${esc(m.model)}</div></td>
          <td class="small muted">${esc(m.licence)}</td><td class="small muted nowrap">${esc(m.download)}</td><td>${st}</td>
          <td class="actions"><div class="btn-group"><button class="sm ghost" data-act="log">Log</button>
          <button class="sm" data-act="install" ${m.job === "installing" || m.job === "queued" ? "disabled" : ""}>${m.installed && m.weights ? "Reinstall" : "Install"}</button></div></td></tr>
          <tr hidden class="logrow"><td colspan="6"><pre></pre></td></tr>`;
      }).join("")}</tbody></table></div>`;
  $("#installall").onclick = async () => { await api("/models/install", { body: { names: [] } }).catch(fail); pageModels(); };
  $("#voices").onclick = async () => {
    if (!confirm("Design the small library of generic voices (needs the voice-design model installed)?")) return;
    try { await api("/voices/design", { body: { force: false } }); toast("Started; see the voice-design log"); } catch (e) { fail(e); }
  };
  main.querySelectorAll("tr[data-name] button").forEach((b) => (b.onclick = async () => {
    const tr = b.closest("tr"), name = tr.dataset.name;
    if (b.dataset.act === "install") {
      if (b.textContent === "Reinstall" && !confirm("Download and install this model again?")) return;
      await api("/models/install", { body: { names: [name] } }).catch(fail); pageModels(); return;
    }
    const row = tr.nextElementSibling; row.hidden = !row.hidden;
    b.textContent = row.hidden ? "Log" : "Hide log";
    if (!row.hidden) $("pre", row).textContent = (await api(`/models/${name}/log`).catch(() => "")) || "No log yet.";
  }));
  if (busy) timer = setTimeout(() => location.hash === "#models" && pageModels(), 4000);
}

// Settings ------------------------------------------------------------------------------------
async function pageSettings() {
  const s = await api("/settings");
  const bz = ((s.effective.subtitles || {}).providers || {}).bazarr || {};
  main.innerHTML = `<div class="page-head"><div class="grow"><h1>Settings</h1><p>Changes are saved to config.yaml in the app data folder.
      Models are installed and chosen on the <a href="#models">Models</a> page.</p></div></div>
    <div class="section-head"><h2>Dubbing</h2><span class="faint small">How every episode is dubbed unless its show or the episode says otherwise</span></div>
    <div class="panel"><h3>Dub voices</h3>
      <p class="small muted">The actors' own: each actor's voice is cloned from the film. House voices: each character gets a voice of Ai Dub's own,
        made to match their gender, age, pitch and manner, and nothing of the actor is copied. Each show (on its page) and each title (when you add it)
        can choose differently. A film already dubbed keeps the voices it has, also for lines you redo; add it again with Redo to change them.</p>
      <div class="row" style="margin-top:10px"><select id="voiceMode" aria-label="Dub voices"><option value="clone">The actors' own voices, cloned from the film</option>
        <option value="house">House voices, designed to suit each character</option></select></div></div>
    <div class="panel"><h3>Review before dubbing</h3>
      <p class="small muted">Off: films are dubbed straight through, and checked on their review page once dubbed. A film without English
        subtitles still waits to ask whether to dub it from the speech. An episode can instead stop once Ai Dub has worked out its songs and speakers,
        so you can check them before anything is translated or voiced. Each show (on its page) and each episode (when you add it) can choose differently.</p>
      <div class="row" style="margin-top:10px"><select id="revMode"><option value="off">Off: never stop</option><option value="unsure">When unsure: stop only if something needs a look</option>
        <option value="always">Always: stop for every episode</option></select></div></div>
    <div class="panel"><h3>Pronunciation</h3>
      <p class="small muted">Words the voice says wrongly, in every title. Write each as it sounds, one per line: <code>word = how it sounds</code>.
        Only the voice changes: the English and the subtitles keep the word. Lines already dubbed change when you redo them.</p>
      <textarea id="sayAs" rows="4" placeholder="gyoza = gyoh zah" style="width:min(460px,100%);margin-top:10px"></textarea>
      <p class="small muted">“sake” (the drink, not “for my sake”) is built in.</p>
      <div class="row"><button class="primary" id="saySave">Save pronunciations</button></div></div>
    <div class="section-head"><h2>Subtitles</h2><span class="faint small">Where Ai Dub looks for English subtitles besides the episode's own</span></div>
    <div class="panel"><h3>Bazarr</h3>
      <p class="small muted">Ai Dub can ask Bazarr for English subtitles it doesn't find next to the episode.</p>
      <div class="field-grid" style="margin-top:12px">
        <span class="lab">Use Bazarr</span><span><label><input type="checkbox" id="bzon" ${bz.enabled ? "checked" : ""}> Ask Bazarr for missing subtitles</label></span>
        <span class="lab">Address</span><span class="row"><input type="text" id="bzurl" value="${esc(bz.url || "")}" placeholder="http://bazarr:6767" style="width:min(360px,100%)">
          <button class="sm" id="bztest" title="Try the address and the API key now">Test</button><span id="bzres" class="small"></span></span>
        <span class="lab">Folder map</span><span><textarea id="bzmap" rows="3">${esc((bz.path_map || []).map((m) => `${m.aidub} = ${m.bazarr}`).join("\n"))}</textarea></span>
        <span class="help">How Bazarr sees the same folders, one per line: <code>ai-dub path = bazarr path</code>.</span>
        <span></span><span><button class="primary" id="bzsave">Save Bazarr settings</button></span>
      </div></div>
    <div class="section-head"><h2>Keys</h2><span class="faint small">Secrets for services Ai Dub talks to; never shown back</span></div>
    <div class="panel"><p class="small muted">Keys can be entered or replaced, but are never shown back. A restart applies them.</p>
      <div class="field-grid" style="margin-top:12px">
      ${Object.entries(s.secrets).map(([k, set]) => `<span class="lab"><code>${esc(k)}</code></span>
        <span class="row"><span class="tag ${set ? "ok" : ""}">${set ? "Set" : "Not set"}</span>
          <input type="password" data-secret="${esc(k)}" placeholder="${set ? "Replace with…" : "Enter value…"}" autocomplete="off" style="width:min(280px,100%)">
          <button class="sm" data-save="${esc(k)}">Save</button>${set ? `<button class="sm ghost" data-clear="${esc(k)}">Clear</button>` : ""}</span>`).join("")}
      </div></div>
    <div class="section-head"><h2>Advanced</h2></div>
    <div class="panel"><details><summary>Effective configuration (everything, after config.yaml and secrets)</summary><pre>${esc(JSON.stringify(s.effective, null, 1))}</pre></details></div>`;
  const own = (s.overrides || {}).voice || {}, voiceNow = own.mode || (s.effective.voice || {}).mode || "clone";
  $("#voiceMode").value = voiceNow;
  $("#voiceMode").onchange = async () => {
    const o = s.overrides || {}, was = o.voice;
    o.voice = { ...(o.voice || {}), mode: $("#voiceMode").value };
    try { await api("/settings", { body: { overrides: o } }); toast("Saved: used for every film dubbed from now on"); }
    catch (e) { if (was) o.voice = was; else delete o.voice; $("#voiceMode").value = (was || {}).mode || voiceNow; fail(e); }
  };
  $("#revMode").value = (s.effective.review || {}).mode || "off";
  $("#revMode").onchange = async () => {
    const o = s.overrides || {};
    o.review = { ...(o.review || {}), mode: $("#revMode").value };
    try { toast((await api("/settings", { body: { overrides: o } })).note || "Saved"); } catch (e) { fail(e); }
  };
  $("#sayAs").value = Object.entries(((s.overrides || {}).speak || {}).say_as || {}).map(([a, b]) => `${a} = ${b}`).join("\n");
  $("#saySave").onclick = async () => {
    const rows = $("#sayAs").value.split("\n").map((l) => l.trim()).filter(Boolean);
    const bad = rows.find((l) => !/^[^=]+=/.test(l));
    if (bad) return toast(`“${bad}” needs an = between the word and how it sounds`, true);
    const o = s.overrides || {};
    o.speak = { ...(o.speak || {}), say_as: Object.fromEntries(rows.map((l) => [l.slice(0, l.indexOf("=")).trim().toLowerCase(), l.slice(l.indexOf("=") + 1).trim()])) };
    try { await api("/settings", { body: { overrides: o } }); toast("Saved: used for every line voiced from now on"); } catch (e) { fail(e); }
  };
  $("#bztest").onclick = async () => {
    const res = $("#bzres");
    res.className = "small muted"; res.textContent = "Trying…";
    try {
      const r = await api("/bazarr/test", { body: { url: $("#bzurl").value.trim() } });
      res.className = "tag " + (r.ok ? "ok" : "bad"); res.textContent = r.ok ? `✓ ${r.message}` : r.message;
    } catch (e) { res.className = "tag bad"; res.textContent = e.message; }
  };
  $("#bzsave").onclick = async () => {
    const o = s.overrides || {};
    o.subtitles = o.subtitles || {}; o.subtitles.providers = o.subtitles.providers || {};
    const map = $("#bzmap").value.split("\n").map((l) => l.split("=").map((x) => x.trim())).filter((p) => p.length === 2 && p[0] && p[1]).map(([a, b]) => ({ aidub: a, bazarr: b }));
    o.subtitles.providers.bazarr = { ...(o.subtitles.providers.bazarr || {}), enabled: $("#bzon").checked, url: $("#bzurl").value.trim(), path_map: map, api_key: "${BAZARR_API_KEY}" };
    try { toast((await api("/settings", { body: { overrides: o } })).note || "Saved"); } catch (e) { fail(e); }
  };
  main.querySelectorAll("[data-save]").forEach((b) => (b.onclick = async () => {
    const v = $(`[data-secret="${b.dataset.save}"]`).value;
    if (!v) return toast("Enter a value first");
    try { await api("/secrets", { body: { name: b.dataset.save, value: v } }); toast("Saved; restart Ai Dub to apply"); } catch (e) { fail(e); }
    pageSettings();
  }));
  main.querySelectorAll("[data-clear]").forEach((b) => (b.onclick = async () => {
    if (!confirm("Clear this key?")) return;
    await api("/secrets", { body: { name: b.dataset.clear, value: "" } }).catch(fail); pageSettings();
  }));
}

// Routing ------------------------------------------------------------------------------------
// A dub waiting to be checked is checked on its review page (Check tab), where its lines can be
// fixed too. Only a dub without its review files still has the check page of its own.
async function pageCheck(id) {
  const r = await api(`/jobs/${id}/review`).catch(() => null);
  if (r && r.redub) { location.replace(`#review/${id}`); return; }
  return pageVerify(id);
}
async function route() {
  clearInterval(timer); clearTimeout(timer);
  const [page, arg, extra] = (location.hash.slice(1) || "queue").split("/");
  main.classList.remove("wide");
  document.querySelectorAll(".rv-pop").forEach((p) => p.remove());
  document.querySelectorAll("nav a").forEach((a) => a.classList.toggle("active", a.dataset.page === (["review", "verify"].includes(page) ? "queue" : page)));
  main.innerHTML = `<div class="loading">Loading…</div>`;
  window.scrollTo(0, 0);
  try {
    await ({ queue: pageQueue, history: pageHistory, profiles: () => pageProfiles(arg && decodeURIComponent(arg)),
      originals: pageOriginals, models: pageModels, settings: pageSettings, review: () => pageReview(arg, extra),
      verify: () => pageCheck(arg) }[page] || pageQueue)();
  } catch (e) { main.innerHTML = `<div class="callout bad">Couldn't load this page: ${esc(e.message)}</div>`; }
}

window.addEventListener("hashchange", route);
refreshStatus().then(route);
refreshEvents();
setInterval(refreshStatus, 15000);
setInterval(refreshEvents, 15000);
