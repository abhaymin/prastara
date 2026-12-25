// web/app.js - the Prastara web app (derived from PolyStrata's, MIT): Chat, Monitor, Settings, API calls. No framework, no network beyond this server.
// The Monitor tab rebuilds PR #22's dashboard idea (code-martin) on the server's own /metrics.
"use strict";

const $ = (id) => document.getElementById(id);
const SPRITE = "web/sprite.svg";
const icon = (name, cls = "st-icon") => `<svg class="${cls}" aria-hidden="true"><use href="${SPRITE}#i-${name}"/></svg>`;
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
const fmt = (n, d = 0) => (n == null || Number.isNaN(n) ? "–" : Number(n).toLocaleString(undefined, {maximumFractionDigits: d, minimumFractionDigits: d}));
const kfmt = (n) => (n == null ? "–" : n >= 1000 ? `${fmt(n / 1000, n >= 10000 ? 0 : 1)}k` : fmt(n));
// a context size: 32768 -> "32K" (powers of two), else like kfmt
const ctxfmt = (n) => (n && n % 1024 === 0 ? `${fmt(n / 1024)}K` : kfmt(n));
const gb = (b, d = 1) => (b == null ? "–" : fmt(b / 1073741824, d));   // memory: binary GB, as Windows shows it

const store = {
  get(k, d) { try { const v = localStorage.getItem("strata." + k); return v === null ? d : JSON.parse(v); } catch (e) { return d; } },
  set(k, v) { try { localStorage.setItem("strata." + k, JSON.stringify(v)); } catch (e) { /* private mode: in memory only */ } },
};

// ------------------------------------------------------------------ toasts
// "tell me when something finishes": a system notification while the tab is in the background (opt-in, kept in
// this browser), a toast while it is in view
function notifyDone(title, text, go) {
  if (!document.hidden) { toast("success", title, text, 6000); return; }
  let on = false;
  try { on = localStorage.getItem("notify") === "on"; } catch (e) { /* storage off: no notifications */ }
  if (!on || !("Notification" in window) || Notification.permission !== "granted") return;
  try {
    const n = new Notification(title, {body: text, tag: title, icon: "web/favicon.svg"});
    n.onclick = () => { window.focus(); if (go) go(); n.close(); };
  } catch (e) { /* the browser refused */ }
}
function notifyButton() {
  const b = $("notify-btn");
  if (!b) return;
  let on = false;
  try { on = localStorage.getItem("notify") === "on"; } catch (e) { /* off */ }
  // browsers allow notifications only on a secure page: the HTTPS address, or this PC's own localhost
  if (!window.isSecureContext) {
    b.textContent = "Needs the HTTPS address";
    b.disabled = true;
    $("notify-hint").textContent = "Browsers show notifications only on a secure page: open Prastara at its https:// address (Settings › Secure connection), then turn this on.";
    return;
  }
  const can = "Notification" in window, denied = can && Notification.permission === "denied";
  b.setAttribute("aria-pressed", String(on && can && Notification.permission === "granted"));
  b.textContent = !can ? "Not available" : denied ? "Blocked by the browser" : b.getAttribute("aria-pressed") === "true" ? "On · turn off" : "Turn on";
  b.disabled = !can || denied;
}
function toast(kind, title, text = "", ms = 3500, action = null) {
  const names = {info: "info", success: "check", warn: "warning", error: "error"};
  const el = document.createElement("div");
  el.className = `st-toast st-toast--${kind}`;
  el.innerHTML = `${icon(names[kind] || "info")}<div><div class="st-toast__title"></div><div class="t-text"></div></div>`;
  el.querySelector(".st-toast__title").textContent = title;
  el.querySelector(".t-text").textContent = text;
  if (action) {
    const b = document.createElement("button");
    b.className = "st-btn st-btn--secondary";
    b.style.height = "32px";
    b.style.marginLeft = "auto";
    b.textContent = action.label;
    b.onclick = () => { action.run(); el.remove(); };
    el.appendChild(b);
  }
  $("toasts").appendChild(el);
  setTimeout(() => el.remove(), ms);
}

async function copyText(text, btn) {
  try {
    await navigator.clipboard.writeText(text);
  } catch (e) {                                   // http on another host: no async clipboard
    const ta = document.createElement("textarea");
    ta.value = text; document.body.appendChild(ta); ta.select(); document.execCommand("copy"); ta.remove();
  }
  if (btn) {
    const use = btn.querySelector("use");
    use.setAttribute("href", `${SPRITE}#i-check`);
    setTimeout(() => use.setAttribute("href", `${SPRITE}#i-copy`), 1500);
  }
  toast("success", "Copied to clipboard", "", 1800);
}

// ------------------------------------------------------------------ theme and tabs
// three choices: system (follows the computer or phone, live), light, dark; and an accent colour (Settings › Appearance)
const darkQuery = matchMedia("(prefers-color-scheme: dark)");
let themeMode = store.get("theme-mode", "system");
function applyTheme() {
  const dark = themeMode === "dark" || (themeMode === "system" && darkQuery.matches);
  document.documentElement.dataset.theme = dark ? "dark" : "light";
  for (const g of ["theme-seg", "theme-cards"]) for (const b of $(g).children) b.setAttribute("aria-checked", String(b.dataset.v === themeMode));
  $("tc-system-hint").textContent = `Follows your computer or phone (now ${darkQuery.matches ? "dark" : "light"})`;
}
function setThemeMode(mode) { themeMode = mode; store.set("theme-mode", mode); applyTheme(); }
for (const g of ["theme-seg", "theme-cards"]) for (const b of $(g).children) b.onclick = () => setThemeMode(b.dataset.v);
darkQuery.addEventListener("change", applyTheme);
applyTheme();
function applyAccent() {
  const a = store.get("accent", null);
  if (a) document.documentElement.style.setProperty("--st-accent", a); else document.documentElement.style.removeProperty("--st-accent");
  for (const b of $("accent-swatches").children) b.setAttribute("aria-checked", String(b.dataset.v === (a || "#3DD68C")));
}
for (const b of $("accent-swatches").children) b.onclick = () => { store.set("accent", b.dataset.v === "#3DD68C" ? null : b.dataset.v); applyAccent(); };
applyAccent();

let tab = "chat";
// the media models again when their tabs open (after start-up: `health` is set further down)
function refreshMedia() {
  try { if (health.image_generation) loadMediaModels(); } catch (e) { /* still starting */ }
}
function showTab(name) {
  tab = ["chat", "images", "monitor", "workshop", "vani", "computer", "browser", "skills", "settings", "calls"].includes(name) ? name : "chat";
  for (const b of document.querySelectorAll(".st-tab")) b.setAttribute("aria-selected", String(b.dataset.tab === tab));
  for (const v of ["chat", "images", "monitor", "workshop", "vani", "computer", "browser", "skills", "settings", "calls"]) $(`view-${v}`).hidden = v !== tab;
  // after app.js has finished loading (the Computer code is further down the file)
  queueMicrotask(() => { if (tab === "computer") { vmShow(); cvConnect(); } else { cvDisconnect(); vmShow(); } });
  if (tab === "images") { $("img-prompt").focus(); refreshMedia(); }
  if (location.hash.slice(1) !== tab) history.replaceState(null, "", tab === "chat" ? location.pathname : `#${tab}`);
  if (tab === "chat") $("input").focus();
  if (tab === "settings") { showSection(section); refreshMedia(); }
  if (tab === "calls") refreshCalls();
  if (tab === "workshop") loadWorkshop();
  if (window.browserTab) window.browserTab(tab === "browser");
  if (window.vaniTab) window.vaniTab(tab === "vani");
  if (window.skillsTab) window.skillsTab(tab === "skills");
  if (lastMetrics) render(lastMetrics);
}
for (const b of document.querySelectorAll(".st-tab")) b.onclick = () => showTab(b.dataset.tab);
window.addEventListener("hashchange", () => showTab(location.hash.slice(1)));

// ------------------------------------------------------------------ server access
function headers(json = false) {
  const h = {};
  const key = store.get("apikey", "");
  if (key) h.Authorization = "Bearer " + key;
  if (json) h["Content-Type"] = "application/json";
  return h;
}
$("api-key").value = store.get("apikey", "");
$("api-key").onchange = () => { store.set("apikey", $("api-key").value.trim()); toast("success", "API key saved", "Kept in this browser only."); live.reconnect(); };

// ------------------------------------------------------------------ the live channel (GET v1/live: ws://, or wss:// over HTTPS)
// One WebSocket to the server for what it pushes (the Monitor's figures, the queue, jobs) and for requests, in place
// of polling. Whatever uses it keeps its fetch as the fallback: while the socket is not connected the page polls as
// before. The key goes in the first message (a browser cannot set headers on a WebSocket), never in the address.
//   live.on(topic, fn)                          fn(data) at each pushed update of status | queue | jobs | workshop | metrics
//   live.follow(topic, params) / unfollow(topic)   start or stop the pushes of a topic (on() follows it too)
//   live.has(topic)                             true while the socket is delivering that topic (else: poll)
//   live.request(method, path, body, onEvent)   a call to /v1/... or /api/... over the socket: a promise of
//                                               {status, body, headers}; a streamed answer calls onEvent({data, event,
//                                               comment}) per event; the promise has .cancel() (the model stops). It
//                                               fails with err.notSent when nothing went out (not connected, or over
//                                               the server's 16 MB per message): the caller may then use HTTP
// The chat streams over it (streamInto), and its small calls go through api() below, each with HTTP as the fallback.
const live = (() => {
  const handlers = {};          // topic -> [fn]
  const topics = new Map();     // topic -> params: what to subscribe to (again after a reconnect)
  const got = new Set();        // topics that have delivered since they were (re)subscribed
  const pending = new Map();    // request id -> {ok, fail, onEvent}
  const MAX_MESSAGE = 16 << 20; // the server's cap on one message (live_channel.rs MAX_MESSAGE)
  let ws = null, ready = false, refused = false, allowed = [], tries = 0, timer = null, seq = 0;
  const address = () => `${location.protocol === "https:" ? "wss:" : "ws:"}//${location.host}${location.pathname.replace(/[^/]*$/, "")}v1/live`;
  let everLive = false;
  function show() {
    const el = $("live-ind");
    if (!el) return;                                // an older index.html (cached): no indicator
    el.dataset.state = ready ? "on" : refused ? "off" : "wait";
    if (ready) everLive = true;
    const waiting = everLive ? "Reconnecting" : "Connecting";
    $("live-text").textContent = ready ? "Live" : refused ? "Not live" : waiting;
    const proto = location.protocol === "https:" ? "wss" : "ws";
    el.title = ready ? `Live: connected (${proto}); chat and updates over ${proto}, nothing is polled`
      : refused ? "Not live: the server refused the API key (Settings › Server and access). The page polls instead."
      : `${waiting} to the server… The page polls, and the chat uses HTTP, meanwhile.`;
  }
  const sendNow = (o) => ws && ws.readyState === 1 && ready && (ws.send(JSON.stringify(o)), true);
  function subscribe(topic) {
    if (!allowed.includes(topic)) return;           // a client profile's key: the public topics only
    const params = topics.get(topic);
    sendNow(params ? {type: "subscribe", topics: [topic], params: {[topic]: params}} : {type: "subscribe", topics: [topic]});
  }
  function dropped(sock, code) {
    if (ws !== sock) return;
    ws = null; ready = false; refused = code === 4401; got.clear();
    for (const p of pending.values()) p.fail(Object.assign(new Error("the live connection closed"), {dropped: true}));
    pending.clear();
    show();
    // again after 1 s, 2 s, 4 s … 30 s (spread a little, so pages do not all return at once); a refused key waits
    // for a new one (live.reconnect) or half a minute
    const wait = refused ? 30000 : Math.min(30000, 1000 * 2 ** Math.min(tries, 5)) * (0.75 + Math.random() / 2);
    tries++;
    clearTimeout(timer);
    timer = setTimeout(connect, wait);
  }
  function connect() {
    clearTimeout(timer);
    if (ws || !("WebSocket" in window)) return;
    let sock;
    try { sock = new WebSocket(address()); } catch (e) { timer = setTimeout(connect, 30000); return; }
    ws = sock;
    sock.onopen = () => sock.send(JSON.stringify({type: "auth", key: store.get("apikey", "")}));
    sock.onclose = (ev) => dropped(sock, ev.code);
    sock.onmessage = (ev) => {
      if (ws !== sock || typeof ev.data !== "string") return;
      let m;
      try { m = JSON.parse(ev.data); } catch (e) { return; }
      if (m.type === "ready") {
        if (ready) return;                          // (said again in answer to the key, where the server needs none)
        ready = true; refused = false; tries = 0; allowed = m.topics || [];
        show();
        for (const t of topics.keys()) subscribe(t);
      } else if (typeof m.type === "string" && m.type.startsWith("talk.")) {
        for (const f of handlers["#talk"] || []) { try { f(m); } catch (e) { console.error(e); } }
      } else if (m.type === "update") {
        got.add(m.topic);
        for (const f of handlers[m.topic] || []) { try { f(m.data, m); } catch (e) { console.error(e); } }
      } else if (m.id != null && pending.has(String(m.id))) {
        const p = pending.get(String(m.id));
        if (m.type === "event") { if (p.onEvent) { try { p.onEvent(m); } catch (e) { console.error(e); } } return; }
        pending.delete(String(m.id));
        if (m.type === "response" || m.type === "done") p.ok({status: m.status, body: m.body, headers: m.headers || {}, body_base64: m.body_base64, streamed: m.type === "done"});
        else p.fail(new Error(m.type === "cancelled" ? "cancelled" : m.message || "the request failed"));
      }
    };
  }
  show();
  connect();
  return {
    get connected() { return ready; },
    get _ws() { return ws; },                       // for the console: live._ws.close() tries the fallback
    on(topic, fn) { (handlers[topic] = handlers[topic] || []).push(fn); if (!topics.has(topic)) this.follow(topic); },
    follow(topic, params = null) { topics.set(topic, params); got.delete(topic); subscribe(topic); },
    unfollow(topic) { if (topics.delete(topic)) { got.delete(topic); sendNow({type: "unsubscribe", topics: [topic]}); } },
    follows(topic) { return topics.has(topic); },
    has(topic) { return ready && topics.has(topic) && got.has(topic); },
    request(method, path, body = null, onEvent = null) {
      const id = `r${++seq}`;
      const p = new Promise((ok, fail) => {
        const notSent = (why) => fail(Object.assign(new Error(why), {notSent: true}));
        if (!(ws && ws.readyState === 1 && ready)) { notSent("the live channel is not connected"); return; }
        const text = JSON.stringify({type: "request", id, method, path: path.startsWith("/") ? path : `/${path}`, body});
        // a message over the server's cap would close the socket (and everything on it): such a body goes over HTTP.
        // UTF-8 is at least one byte per UTF-16 unit and at most three
        if (text.length > MAX_MESSAGE || (text.length * 3 > MAX_MESSAGE && new TextEncoder().encode(text).length > MAX_MESSAGE)) {
          notSent("the request is over the live channel's 16 MB per message"); return;
        }
        ws.send(text);
        pending.set(id, {ok, fail, onEvent});
      });
      p.cancel = () => { sendNow({type: "cancel", id}); };
      return p;
    },
    // Vani Talk (vani.js): its messages out, and the talk.* messages in
    send(o) { return !!sendNow(o); },
    onTalk(fn) { (handlers["#talk"] = handlers["#talk"] || []).push(fn); },
    // the key changed (Settings): connect again with it
    reconnect() { if (ws) { const w = ws; dropped(w, 1000); w.close(); } tries = 0; refused = false; show(); clearTimeout(timer); connect(); },
  };
})();

// A JSON call as fetch(path, init) makes it, over the live channel while it is connected: answered as a Response, so
// the callers read it as they read fetch's. Not connected, a body that is not JSON, or too large for one message:
// fetch itself. A GET whose socket drops is asked again over HTTP; anything else is not sent twice (it may already
// have acted, e.g. allowed a browser step), it fails as a fetch does when its connection breaks.
async function api(path, init = {}) {
  const method = (init.method || "GET").toUpperCase();
  let body = null;
  if (init.body != null) {
    if (typeof init.body !== "string") return fetch(path, init);
    try { body = JSON.parse(init.body); } catch (e) { return fetch(path, init); }
  }
  if (!live.connected) return fetch(path, init);
  let r;
  try {
    r = await live.request(method, path, body);
  } catch (e) {
    if (e.notSent || method === "GET") return fetch(path, init);
    throw new TypeError(`${e.message} (sent over the live channel; not sent again)`);
  }
  const h = r.headers || {}, ct = String(h["content-type"] || "");
  let data = null;
  if ([204, 205, 304].includes(r.status)) data = null;
  else if (r.body_base64 != null) data = Uint8Array.from(atob(r.body_base64), (c) => c.charCodeAt(0));
  else if (r.body != null) data = typeof r.body === "string" && !ct.includes("json") ? r.body : JSON.stringify(r.body);
  return new Response(data, {status: r.status, headers: h});
}

let health = {model: "strata", images: false, max_context: 0};
async function loadHealth() {
  try {
    health = await (await fetch("health")).json();
    $("attach-btn").title = health.images ? "Attach a text file, a picture, a video or a PDF (or drop it here)"
                                          : "Attach a text file or a PDF (or drop it here)";
    $("chat-empty-sub").textContent = `${health.model} runs on this PC. Nothing leaves it.`;
    $("tab-btn-images").hidden = !health.image_generation;
    if (health.image_generation && !media.models.length) loadMediaModels();
    else if (!health.image_generation) pickerNote("Media generation is not built on this server");
    if (location.hash === "#images" && health.image_generation) showTab("images");
  } catch (e) {
    setTimeout(loadHealth, 2000);
  }
}

// a model whose replies usually take over two minutes is labelled with that time in the model list
let replyTime = {};
const slowLabel = (id) => replyTime[id] >= 120 ? ` · slow: replies take ~${wsDur(replyTime[id]).replace(/ \d+ s$/, "")}` : "";
function slowNote() {
  const id = $("model-select").value, t = replyTime[id], el = $("slow-note");
  el.hidden = !(t >= 120);
  if (!el.hidden) el.textContent = `Replies on this model usually take ~${wsDur(t).replace(/ \d+ s$/, "")} here (it runs on a slow engine path). ` +
    "Most of that is reading the prompt: turning off web, browser and tool instructions makes it much shorter.";
}
// The installed models (GET api/models).  The list is shown when there is more than one to choose from; choosing
// one switches the server to it, which stops the model in memory first and starts a new chat.
async function loadModels() {
  const sel = $("model-select");
  let models = [];
  try {
    const r = await fetch("api/models", {headers: headers()});
    if (r.ok) models = (await r.json()).models || [];
  } catch (e) { return; }
  // how long a reply usually takes on each model (the queue's learnt chat times): a slow one says so in the list
  try {
    const q = await fetch("api/queue", {headers: headers()});
    if (q.ok) replyTime = Object.fromEntries(Object.entries((await q.json()).learnt_s || {})
      .filter(([k]) => k.startsWith("chat:")).map(([k, v]) => [k.slice(5), v]));
  } catch (e) { /* no times: no labels */ }
  // nothing loaded (a media job stopped it): the server's default, which a request loads; never the first in the list,
  // which a chat would load by name (it loaded the Rust CPU edition of the default model on 2026-11-09)
  // the owner's remote models and mixes (when the server has them on), grouped by provider after the local ones
  const far = models.filter((m) => m.remote || m.mix);
  models = models.filter((m) => !m.remote && !m.mix);
  if (remoteModel && !far.some((m) => m.id === remoteModel)) remoteModel = "";
  const pick = models.find((m) => m.current) || models.find((m) => m.default);
  const groups = {};
  for (const m of far) (groups[m.provider || "mix"] = groups[m.provider || "mix"] || []).push(m);
  sel.innerHTML = models.map((m) =>
    `<option value="${esc(m.id)}"${!remoteModel && pick && m.id === pick.id ? " selected" : ""}${m.status === "unavailable" ? " disabled" : ""}>` +
    `${esc(m.display_name && m.display_name !== m.id ? `${m.display_name} (${m.id})` : m.id)}` +
    `${m.status === "unavailable" ? " - unavailable" : ""}${slowLabel(m.id)}</option>`).join("") +
    Object.entries(groups).map(([g, list]) => `<optgroup label="${esc(g)}">` + list.map((m) =>
      `<option value="${esc(m.id)}" data-remote="1"${m.id === remoteModel ? " selected" : ""}>${esc(m.id)}</option>`).join("") + `</optgroup>`).join("");
  sel.hidden = models.length + far.length < 2;
  sel.dataset.current = (models.find((m) => m.current) || {}).id || "";
  installed = models;
  slowNote();
  if (!$("gpus-line").dataset.loaded) { $("gpus-line").dataset.loaded = "1"; loadGpus(); }
  renderModels();
  // a tune started elsewhere (the API, another tab) is followed too
  if (optJob.state === undefined) { optJob = {state: "unknown"}; optTick(); }
}
let installed = [], updatesOf = {};
// a remote model chosen in the picker: chats name it; the local model stays as it is
let remoteModel = "";
// Updates: models downloaded here remember their Hugging Face files; a newer upload of them is offered as an update
$("check-updates").onclick = async () => {
  $("check-updates").disabled = true;
  let n = 0, known = 0;
  for (const m of installed) {
    $("updates-msg").textContent = `Checking ${m.id}\u2026`;
    try {
      const r = await fetch(`api/models/updates?id=${encodeURIComponent(m.id)}`, {headers: headers()});
      if (r.ok) { const u = await r.json(); updatesOf[m.id] = u; known += u.known; n += u.update ? 1 : 0; }
    } catch (e) { /* the next one */ }
  }
  $("updates-msg").textContent = `${n} update(s) available · ${installed.length - known} model(s) not downloaded here, so their source is not known`;
  $("check-updates").disabled = false;
  renderModels();
};
// the GPUs the Rust engine can use (GET api/gpus): shown under the model list, with the --devices names
async function loadGpus() {
  try {
    const r = await fetch("api/gpus", {headers: headers()});
    if (!r.ok) return;
    const j = await r.json(), gpus = (j.devices || []).filter((d) => d.backend !== "cpu");
    const el = $("gpus-line");
    el.hidden = false;
    el.textContent = gpus.length ? `GPUs for the Rust engine (am2strata-hybrid): ${gpus.map((d) => `${d.name} (${d.detail})`).join(", ")}. ` +
      `A run config puts weights on them with "--devices", e.g. ${gpus[0].name}=12.` : (j.note || "No GPU the Rust engine can use was found.");
  } catch (e) { /* not shown */ }
}
function renderModels() {
  const box = $("models-list");
  if (!installed.length) { box.innerHTML = `<p class="muted">No models are installed yet: add one from Hugging Face below.</p>`; return; }
  box.innerHTML = installed.map((m) => {
    const facts = [m.context ? `${ctxfmt(m.context)} context` : null, m.multimodal ? "pictures, video, PDF" : "text"].filter(Boolean).join(" · ");
    const u = updatesOf[m.id];
    const upd = !u ? "" : u.update ? `<span class="st-badge st-badge--reading" title="${esc(u.changed.join(", "))}">Update available (${(u.bytes / 1e9).toFixed(1)} GB)</span>` +
        `<button class="st-btn st-btn--secondary" data-update="${esc(m.id)}"${m.current ? " disabled title=\"Unload it first\"" : ""}>Update</button>`
      : u.known ? `<span class="st-badge">Up to date</span>` : "";
    // the optimizer (OPTIMIZER-PLAN step 4): its profile, the tune running, a Tune button
    const t = m.tuned, job = optJob.model === m.id && (optJob.state === "waiting" || optJob.state === "running") ? optJob : null;
    const tunedLine = job ? `Tuning: trial ${job.trials || 0}${job.last ? ` · last ${job.last.decode_tok_s} tok/s` : ""} (chats wait until it ends)`
      : t ? (t.enabled ? `Tuned: ${t.tuned.decode_tok_s} tok/s, was ${t.baseline.decode_tok_s} (${t.objective})`
                       : `Tuned ${new Date(t.at * 1000).toLocaleDateString()}: no setting gained 3% (${t.baseline.decode_tok_s} tok/s), the run config is used`) : "";
    const tuneBtns = (job ? "" : `<button class="st-btn st-btn--secondary" data-tune="${esc(m.id)}" title="Try the engine's speed settings on this PC (about 10-20 minutes; chats wait meanwhile). The run config is never changed.">${t ? "Tune again" : "Tune"}</button>`) +
      (t && !job && (t.enabled || t.gain >= 1.03) ? `<button class="st-btn st-btn--secondary" data-tuned="${esc(m.id)}" data-on="${t.enabled ? "0" : "1"}">${t.enabled ? "Use the run config" : "Use the tuned settings"}</button>` : "");
    // pictures: a switch when the model has a picture encoder (its mmproj), on by default (POST .../vision)
    const visBtn = m.vision_available ? `<button class="st-btn st-btn--secondary" data-vision="${esc(m.id)}" data-on="${m.vision_on ? "0" : "1"}" aria-pressed="${m.vision_on ? "true" : "false"}" title="${m.vision_on ? "Pictures, video and PDF pages are read; switch off to load it as text only" : "This model has a picture encoder: switch on to read pictures, video and PDF pages"}">Vision: ${m.vision_on ? "on" : "off"}</button>` : "";
    return `<div class="model-row"><div class="model-row__name"><b>${esc(m.display_name || m.id)}</b><span>${esc(m.id)} · ${esc(facts)}</span>` +
      (tunedLine ? `<span class="muted">${esc(tunedLine)}</span>` : "") + `</div>` + upd + visBtn + tuneBtns +
      `<span class="st-badge ${m.current ? "st-badge--generating" : ""}">${m.current ? "Loaded" : "Available"}</span>` +
      (m.current ? `<button class="st-btn st-btn--secondary" data-unload>Unload</button>`
                 : `<button class="st-btn st-btn--primary" data-load="${esc(m.id)}">Load</button>`) +
      `<button class="st-btn st-btn--danger" data-remove="${esc(m.id)}"${m.current ? " disabled title=\"Unload it first\"" : ""}>Remove</button></div>`;
  }).join("");
}
// Media models (GET api/media/models): the media engine's catalog, what is downloaded, the image model in use.
let media = {models: [], image_model: "", pull: {state: "idle"}}, mmKind = "image", mmTimer = null;
function pickerNote(text) {
  for (const sel of document.querySelectorAll(".media-model")) {
    if (!sel.options.length || sel.options[0].value === "") sel.innerHTML = `<option value="">${esc(text)}</option>`;
  }
}
async function loadMediaModels() {
  pickerNote("Loading models\u2026 (the media engine starts on first use)");
  if (media.engine === undefined) $("mm-status").textContent = "Loading the media models\u2026";
  try {
    const r = await fetch("api/media/models", {headers: headers()});
    if (!r.ok) {
      const why = r.status === 401 ? "An API key is needed (Settings › Server and access › API key)." : `The server answered ${r.status}.`;
      $("mm-status").textContent = why; pickerNote(`Models not loaded: ${why}`); return;
    }
    media = await r.json();
  } catch (e) { pickerNote("Models not loaded: the server is not reachable"); return; }
  renderMediaModels();
  fillModelPickers();
  if (media.audio_device) $("audio-device").value = media.audio_device;
  const sttReady = (media.models || []).some((m) => m.kind === "audio" && m.task === "stt" && m.downloaded);
  $("mic-btn").hidden = !sttReady;
  clearTimeout(mmTimer);
  if (media.pull && media.pull.state === "pulling") mmTimer = setTimeout(pullTick, 1000);
}
// while a media model downloads: only its progress (GET .../pull), every second; the whole list again once it ends
async function pullTick() {
  clearTimeout(mmTimer);
  let j;
  try {
    const r = await fetch("api/media/models/pull", {headers: headers()});
    if (!r.ok) throw new Error(r.status);
    j = await r.json();
  } catch (e) { mmTimer = setTimeout(pullTick, 3000); return; }
  const was = media.pull || {};
  media.pull = j;
  if (j.state === "pulling") {
    dlBar("mm", j);
    const btn = document.querySelector(`[data-mpull="${CSS.escape(j.model || "")}"]`);
    if (btn && j.total) btn.textContent = `Downloading ${(j.percent || 0).toFixed(0)}%`;
    if (j.total) $("mm-status").textContent = `Downloading ${j.model} \u2014 ${(j.percent || 0).toFixed(0)}% (generation waits until it finishes)`;
    mmTimer = setTimeout(pullTick, 1000);
    return;
  }
  if (was.state === "pulling") {
    if (j.state === "done") toast("success", "Download finished", `${j.model} is ready`, 8000);
    else if (j.state === "error") toast("error", "Download failed", `${j.model}: ${j.error || ""}`, 10000);
  }
  loadMediaModels();
}
// A download's progress for people: "7.6 of 18.2 GB · 42% · 31 MB/s · 10.6 GB left · about 6 min left"
function dlSize(n) { return n >= 1e9 ? `${(n / 1e9).toFixed(n >= 1e11 ? 0 : 1)} GB` : n >= 1e6 ? `${Math.round(n / 1e6)} MB` : `${Math.round((n || 0) / 1e3)} kB`; }
function dlTime(s) {
  if (s == null) return "working out the time left";
  if (s < 60) return "under a minute left";
  if (s < 3600) return `about ${Math.round(s / 60)} min left`;
  const h = Math.floor(s / 3600), m = Math.round((s % 3600) / 60);
  return `about ${h} h${m ? ` ${m} min` : ""} left`;
}
function dlLine(j) {
  if (!j.total) return "starting\u2026";
  const pct = j.percent != null ? j.percent : (100 * j.done / j.total);
  return [`${dlSize(j.done)} of ${dlSize(j.total)}`, `${pct.toFixed(pct < 10 ? 1 : 0)}%`,
          j.speed ? `${dlSize(j.speed)}/s` : null, `${dlSize(j.left != null ? j.left : j.total - j.done)} left`,
          dlTime(j.eta_s)].filter(Boolean).join(" \u00b7 ");
}
function dlBar(prefix, j) {
  const on = j && (j.state === "pulling" || j.state === "running");
  $(`${prefix}-progress`).hidden = !on;
  if (!on) return;
  const pct = j.total ? (j.percent != null ? j.percent : 100 * j.done / j.total) : 0;
  $(`${prefix}-file`).textContent = (j.file ? j.file : (j.model || `${j.repo || ""} ${j.quant || ""}`)) + (j.files > 1 ? ` (file ${j.file_index} of ${j.files})` : "");
  $(`${prefix}-rate`).textContent = dlLine(j);
  $(`${prefix}-bar`).style.width = `${pct.toFixed(1)}%`;
  const pb = $(`${prefix}-progressbar`);
  if (pb) pb.setAttribute("aria-valuenow", pct.toFixed(0));
}
function renderMediaModels() {
  const q = $("mm-search").value.trim().toLowerCase(), only = $("mm-downloaded").checked;
  const rows = (media.models || []).filter((m) => (mmKind === "all" || m.kind === mmKind) && (!only || m.downloaded) &&
    (!q || `${m.name} ${m.display_name || ""} ${m.family || ""} ${m.description || ""}`.toLowerCase().includes(q)));
  rows.sort((a, b) => (b.downloaded - a.downloaded) || a.name.localeCompare(b.name));
  const p = media.pull || {};
  const n = (media.models || []).filter((m) => m.downloaded).length;
  $("mm-status").textContent = media.engine === undefined ? "Loading the media models\u2026"
    : !media.engine ? (media.note || "The media engine is not built.")
    : p.state === "pulling" ? `Downloading ${p.model}${p.total ? ` \u2014 ${(p.percent || 0).toFixed(0)}%` : "\u2026"} (generation waits until it finishes)`
    : p.state === "error" ? `Download of ${p.model} failed: ${p.error}`
    : `${n} downloaded · ${(media.models || []).length} in the catalog · images use ${media.image_model} · videos use ${media.video_model} · ` +
      `speech to text ${media.stt_model} · text to speech ${media.tts_model}` +
      (media.busy ? " · the media engine is busy with a job: this list is from before it started" : "");
  dlBar("mm", p);
  $("mm-list").innerHTML = rows.length ? rows.map((m) => {
    const inUse = (m.kind === "image" && m.name === media.image_model) || (m.kind === "video" && m.name === media.video_model) ||
      (m.kind === "audio" && (m.task === "tts" ? m.name === media.tts_model : m.name === media.stt_model));
    const facts = [m.family, m.size_gb ? `${m.size_gb} GB` : null, m.gated ? "licence to accept on Hugging Face" : null,
      m.license ? `${m.license.name}${m.license.accepted ? " (accepted)" : ""}` : null, m.edits ? "edits images" : null, m.description]
      .filter(Boolean).join(" · ");
    const badge = m.planned ? `<span class="st-badge">Planned (${esc(m.planned)})</span>`
      : inUse ? `<span class="st-badge st-badge--generating">In use</span>`
      : m.downloaded ? `<span class="st-badge">Downloaded</span>` : `<span class="st-badge">Not downloaded</span>`;
    const pulling = p.state === "pulling";
    const btn = m.planned ? ""
      : !m.downloaded ? `<button class="st-btn st-btn--secondary" data-mpull="${esc(m.name)}"${pulling || !media.engine ? " disabled" : ""}>${pulling && p.model === m.name ? (p.total ? `Downloading ${(p.percent || 0).toFixed(0)}%` : "Downloading\u2026") : "Download"}</button>`
      : (m.kind === "image" || m.kind === "video") && !inUse ? `<button class="st-btn st-btn--primary" data-muse="${esc(m.name)}">Use for ${m.kind}s</button>`
      : m.kind === "audio" && !inUse ? `<button class="st-btn st-btn--primary" data-muse="${esc(m.name)}">Use for ${m.task === "tts" ? "speech" : "transcripts"}</button>` : "";
    const rm = m.downloaded && !m.planned ? `<button class="st-btn st-btn--danger" data-mremove="${esc(m.name)}"${pulling ? " disabled" : ""}>Remove</button>` : "";
    return `<div class="model-row"><div class="model-row__name"><b>${esc(m.display_name || m.name)}</b><span>${esc(m.name)} · ${esc(facts)}</span></div>${badge}${btn}${rm}</div>`;
  }).join("") : `<p class="muted" style="padding:12px 14px">Nothing matches.</p>`;
}
$("mm-kind").addEventListener("click", (e) => {
  const b = e.target.closest("[data-kind]"); if (!b) return;
  mmKind = b.dataset.kind;
  for (const x of $("mm-kind").children) x.setAttribute("aria-selected", String(x === b));
  renderMediaModels();
});
$("mm-search").oninput = renderMediaModels;
$("mm-downloaded").onchange = renderMediaModels;
$("mm-list").addEventListener("click", async (e) => {
  const mrm = e.target.closest("[data-mremove]");
  if (mrm) {
    const n = mrm.dataset.mremove, enc = encodeURIComponent(n);
    await removeModel(n, `api/media/models/${enc}/removal`, `api/media/models/${enc}`, loadMediaModels);
    return;
  }
  const pull = e.target.closest("[data-mpull]"), use = e.target.closest("[data-muse]");
  const post = async (path, model) => {
    const r = await fetch(path, {method: "POST", headers: headers(true), body: JSON.stringify({model})});
    if (!r.ok) throw new Error(((await r.json()).error || {}).message || `HTTP ${r.status}`);
  };
  try {
    if (pull) {
      const m = media.models.find((x) => x.name === pull.dataset.mpull);
      if (m.license && !m.license.accepted) {
        // the licence the weights carry, accepted by you here before the download (mold records it)
        if (!confirm(`${m.name} is under the ${m.license.name}:\n\n${m.license.summary}\n\nFull text: ${m.license.url}\n\nDo you accept it?`)) return;
        const r = await fetch("api/media/licenses/accept", {method: "POST", headers: headers(true), body: JSON.stringify({id: m.license.id})});
        if (!r.ok) throw new Error(((await r.json()).error || {}).message || `HTTP ${r.status}`);
      }
      if (!confirm(`Download ${m.name} (${m.size_gb} GB)?${m.gated ? "\n\nIts licence must be accepted on Hugging Face first, with your token saved." : ""}`)) return;
      await post("api/media/models/pull", m.name);
      toast("info", "Downloading", `${m.name}: resumable, in the background.`);
    }
    if (use) {
      await post("api/media/models/default", use.dataset.muse);
      toast("success", "Model changed", `New jobs use ${use.dataset.muse}.`);
    }
  } catch (err) { toast("error", pull ? "Not downloaded" : "Not changed", String(err.message || err), 8000); }
  loadMediaModels();
});
// Media Generation: Image and Video, each with its model picker (the downloaded models of that kind); Audio is coming
// the Video form's sizes: the chosen model's own (its catalog default), turned, and square for Wan 2.2
function fillVideoSizes() {
  const m = (media.models || []).find((x) => x.name === $("vid-model").value);
  const d = (m && m.defaults) || {};
  const sizes = [];
  if (d.width && d.height) { sizes.push(`${d.width}x${d.height}`, `${d.height}x${d.width}`); }
  if (m && /wan22/.test(m.name)) sizes.push("640x640");
  const keep = $("vid-size").value;
  $("vid-size").innerHTML = `<option value="">model default${d.width ? ` (${d.width}x${d.height})` : ""}</option>` +
    [...new Set(sizes)].map((z) => `<option${z === keep ? " selected" : ""}>${z}</option>`).join("");
}
function fillModelPickers() {
  for (const sel of document.querySelectorAll(".media-model")) {
    const kind = sel.dataset.kind, task = sel.dataset.task;
    const current = kind === "video" ? media.video_model : kind === "audio" ? (task === "tts" ? media.tts_model : media.stt_model)
      : kind === "music" ? "ace-step-1.5-turbo" : media.image_model;
    const have = (media.models || []).filter((m) => m.kind === kind && m.downloaded && (!task || m.task === task));
    const opts = have.map((m) => `<option value="${esc(m.name)}"${m.name === current ? " selected" : ""}>${esc(m.display_name || m.name)} (${esc(m.name)}, ${m.size_gb} GB)</option>`);
    if (!have.some((m) => m.name === current)) opts.unshift(`<option value="${esc(current)}" selected>${esc(current)} - not downloaded</option>`);
    opts.push(`<option value="__more">Download more in Settings &gt; Models&hellip;</option>`);
    sel.innerHTML = opts.join("");
  }
  fillVideoSizes();
  fillEditRow();
  fillTtsLanguages();
  fillSongLanguages();
}
// Song: the vocal languages the song model lists
function fillSongLanguages() {
  const m = (media.models || []).find((x) => x.kind === "music");
  const sel = $("song-lang"), keep = sel.value;
  sel.innerHTML = `<option value="">auto (from the lyrics)</option>` +
    ((m && m.languages) || []).map((l) => `<option value="${esc(l.code)}">${esc(l.name)}</option>`).join("");
  sel.value = keep;
}
// genres from the server (GET api/media/genres): picking one fills the style, which can then be changed
setTimeout(async () => {
  try {
    const r = await fetch("api/media/genres", {headers: headers()});
    const g = (await r.json()).genres || [];
    $("song-genre").innerHTML = `<option value="">a genre&hellip;</option>` + g.map((x) => `<option value="${esc(x.style)}">${esc(x.name)}</option>`).join("");
  } catch (e) { /* the form still takes a style in words */ }
}, 0);   // after the whole script has run (headers() needs the key it reads)
$("song-genre").onchange = () => { if ($("song-genre").value) $("song-style").value = $("song-genre").value; };
$("song-form").onsubmit = async (ev) => {
  ev.preventDefault();
  const style = $("song-style").value.trim();
  if (!style) { toast("warn", "Describe the song", "Write a style, or pick a preset.", 5000); return; }
  const body = {style, lyrics: $("song-lyrics").value.trim(), duration: Number($("song-duration").value)};
  if ($("song-lang").value) body.language = $("song-lang").value;
  if ($("song-bpm").value) body.bpm = Number($("song-bpm").value);
  if ($("song-seed").value !== "") body.seed = Number($("song-seed").value);
  if (body.lyrics && !/^\[instrumental\]$/i.test(body.lyrics)) body.takes = Number($("song-takes").value);
  $("song-go").disabled = true;
  const hint = $("song-hint"), was = hint.textContent, t0 = performance.now();
  const tick = setInterval(() => { hint.textContent = `Making the song… ${((performance.now() - t0) / 1000).toFixed(0)} s (the first one also loads the model)`; }, 1000);
  try {
    const r = await fetch("v1/audio/music", {method: "POST", headers: headers(true), body: JSON.stringify(body)});
    if (!r.ok) { const j = await r.json().catch(() => ({})); throw new Error((j.error && j.error.message) || r.statusText); }
    const url = URL.createObjectURL(await r.blob());
    const fig = document.createElement("figure");
    const a = document.createElement("audio");
    a.controls = true; a.src = url; a.autoplay = true;
    const cap = document.createElement("figcaption");
    const secs = Number(r.headers.get("x-strata-seconds") || body.duration);
    cap.innerHTML = `${Math.floor(secs / 60)}:${String(secs % 60).padStart(2, "0")} song in ${esc(langName(r.headers.get("x-strata-language") || ""))}, ` +
      `seed ${esc(r.headers.get("x-strata-seed") || "")}${r.headers.get("x-strata-lyrics-heard") && r.headers.get("x-strata-lyrics-heard") !== "-" ? `, ${Math.round(100 * r.headers.get("x-strata-lyrics-heard"))}% of the lyrics heard` : ""}, made in ${((performance.now() - t0) / 1000).toFixed(0)} s: ${esc(style.slice(0, 90))} · ` +
      `<a href="${url}" download="am2strata-song.wav">save</a>`;
    fig.append(a, cap);
    $("img-results").prepend(fig);
    $("img-results").hidden = false;
  } catch (e) { toast("error", "No song", String(e.message || e), 8000); }
  clearInterval(tick);
  hint.textContent = was;
  $("song-go").disabled = false;
};
// Image > edit: shown for a model that edits by instructions (edit images) or redraws from the image (a source image
// and a mask: edit_controls.rs's families); the files picked (or a result sent back to it), and what may change
const RETOUCH = ["z-image", "flux", "flux2", "sdxl", "sd15", "sd3", "qwen-image", "wuerstchen"];
let editImages = [], editMask = null;
const editModel = () => (media.models || []).find((x) => x.name === $("img-model").value);
const redraws = () => { const m = editModel(); return !!(m && !m.edits && RETOUCH.includes(m.family)); };
function fillEditRow() {
  const m = editModel();
  const can = !!(m && (m.edits || RETOUCH.includes(m.family)));
  $("img-edit-row").hidden = !can;
  if (!can) { editImages = []; editMask = null; }
  const n = editImages.length;
  $("img-edit-controls").hidden = !n;
  $("img-strength-f").hidden = !redraws();
  $("img-mode-note").textContent = !n ? "" : redraws()
    ? `${m.name} redraws from the image: the slider is how far it may move from it, and a mask keeps the rest as it is.`
    : `${m ? m.name : "This model"} edits by your instructions. A mask and "show the original through" decide what stays.`;
  $("img-mask-note").textContent = editMask ? "A mask is set: only the painted area may change." : "No mask: the whole image may change.";
  $("img-edit-thumbs").innerHTML = editImages.map((u, i) => `<img src="${u.startsWith("mf_") ? (libUrls.get(u) || "") : u}" alt="${i ? "reference" : "image to edit"} ${i + 1}" title="${i ? "reference" : "edited"}">`).join("");
  $("img-edit-clear").hidden = !n;
  $("img-size-auto").hidden = !n;
  if (n && !$("img-size").dataset.touched) $("img-size").value = "auto";
  if (!n && $("img-size").value === "auto") $("img-size").value = "1024x1024";
  $("img-go").textContent = n ? "Edit" : "Generate";
  $("img-prompt").placeholder = n ? "Describe the change\u2026" : "Describe the image\u2026";
}
const asDataUrl = (f) => new Promise((ok, no) => { const r = new FileReader(); r.onload = () => ok(r.result); r.onerror = no; r.readAsDataURL(f); });
$("img-edit").onchange = async () => {
  const files = [...$("img-edit").files].slice(0, 3);
  editImages = await Promise.all(files.map(asDataUrl));
  editMask = null;
  $("img-edit").value = "";
  fillEditRow();
};
$("img-edit-clear").onclick = () => { editImages = []; editMask = null; fillEditRow(); };
for (const [id, out] of [["img-strength", "img-strength-v"], ["img-blend", "img-blend-v"]]) $(id).oninput = () => { $(out).textContent = `${$(id).value}%`; };
$("img-model").addEventListener("change", fillEditRow);

// the mask painter: white (painted) may change, black stays; kept at the image's own size
const editSrc = (u) => u && u.startsWith("mf_") ? libUrls.get(u) || "" : u;
let maskCtx = null, maskData = null, maskErase = false;
$("img-mask-btn").onclick = () => {
  const src = editSrc(editImages[0]);
  if (!src) return;
  const img = $("mask-img");
  img.onload = () => {
    const c = $("mask-canvas");
    c.width = img.naturalWidth; c.height = img.naturalHeight;
    maskCtx = c.getContext("2d");
    // the shown overlay (red where it may change) and the real mask (white on black) drawn together
    maskData = document.createElement("canvas");
    maskData.width = c.width; maskData.height = c.height;
    const md = maskData.getContext("2d");
    md.fillStyle = "#000"; md.fillRect(0, 0, c.width, c.height);
    maskCtx.clearRect(0, 0, c.width, c.height);
    if (editMask) {
      const prev = new Image();
      prev.onload = () => { md.drawImage(prev, 0, 0, c.width, c.height); redrawOverlay(); };
      prev.src = editMask;
    }
    $("mask-dlg").showModal();
  };
  img.src = src;
};
function redrawOverlay() {
  const c = $("mask-canvas"), d = maskData.getContext("2d").getImageData(0, 0, c.width, c.height);
  for (let i = 0; i < d.data.length; i += 4) { const on = d.data[i] > 127; d.data[i] = 255; d.data[i + 1] = 40; d.data[i + 2] = 40; d.data[i + 3] = on ? 255 : 0; }
  maskCtx.putImageData(d, 0, 0);
}
function paintAt(e) {
  const c = $("mask-canvas"), b = c.getBoundingClientRect();
  const k = c.width / b.width, x = (e.clientX - b.left) * k, y = (e.clientY - b.top) * k, rad = Number($("mask-brush").value) * k / 2;
  for (const [ctx, col] of [[maskData.getContext("2d"), maskErase ? "#000" : "#fff"], [maskCtx, "rgba(255,40,40,1)"]]) {
    ctx.save();
    if (ctx === maskCtx && maskErase) ctx.globalCompositeOperation = "destination-out";
    ctx.fillStyle = col; ctx.beginPath(); ctx.arc(x, y, rad, 0, Math.PI * 2); ctx.fill(); ctx.restore();
  }
}
$("mask-canvas").addEventListener("pointerdown", (e) => { $("mask-canvas").setPointerCapture(e.pointerId); paintAt(e); });
$("mask-canvas").addEventListener("pointermove", (e) => { if (e.buttons) paintAt(e); });
$("mask-brush").oninput = () => {};
$("mask-erase").onclick = () => { maskErase = !maskErase; $("mask-erase").setAttribute("aria-pressed", String(maskErase)); $("mask-erase").textContent = maskErase ? "Painting" : "Erase"; };
$("mask-invert").onclick = () => {
  const md = maskData.getContext("2d"), d = md.getImageData(0, 0, maskData.width, maskData.height);
  for (let i = 0; i < d.data.length; i += 4) { const v = d.data[i] > 127 ? 0 : 255; d.data[i] = d.data[i + 1] = d.data[i + 2] = v; d.data[i + 3] = 255; }
  md.putImageData(d, 0, 0); redrawOverlay();
};
$("mask-clear").onclick = () => { const md = maskData.getContext("2d"); md.fillStyle = "#000"; md.fillRect(0, 0, maskData.width, maskData.height); redrawOverlay(); };
$("mask-cancel").onclick = () => $("mask-dlg").close();
$("mask-done").onclick = () => {
  // nothing painted is no mask (the whole image may change)
  const d = maskData.getContext("2d").getImageData(0, 0, maskData.width, maskData.height).data;
  let any = false;
  for (let i = 0; i < d.length; i += 4) if (d[i] > 127) { any = true; break; }
  editMask = any ? maskData.toDataURL("image/png") : null;
  $("mask-dlg").close();
  fillEditRow();
};
$("img-size").onchange = () => { $("img-size").dataset.touched = "1"; };
$("img-results").addEventListener("click", (e) => {
  const b = e.target.closest("[data-edit-this]"); if (!b) return;
  const fig = b.closest("figure");
  editImages = [fig.dataset.fileId || (fig.querySelector(".cmp-top img") || fig.querySelector("img")).src];
  editMask = null;
  fillEditRow();
  $("img-prompt").focus();
});
for (const sel of document.querySelectorAll(".media-model")) {
  sel.onchange = async () => {
    if (sel.value === "__more") { fillModelPickers(); showTab("settings"); return; }
    try {
      const r = await fetch("api/media/models/default", {method: "POST", headers: headers(true), body: JSON.stringify({model: sel.value})});
      if (!r.ok) throw new Error(((await r.json()).error || {}).message || `HTTP ${r.status}`);
      toast("success", "Model changed", `New ${sel.dataset.task ? (sel.dataset.task === "tts" ? "speech" : "transcripts") : sel.dataset.kind + "s"} use ${sel.value}.`);
    } catch (err) { toast("error", "Not changed", String(err.message || err), 8000); }
    loadMediaModels();
  };
}
$("media-kinds").addEventListener("click", (e) => {
  const b = e.target.closest("[data-kind]"); if (!b) return;
  for (const x of $("media-kinds").children) x.setAttribute("aria-selected", String(x === b));
  const k = b.dataset.kind;
  $("img-form").hidden = k !== "image"; $("vid-form").hidden = k !== "video"; $("audio-forms").hidden = k !== "audio";
  $("song-form").hidden = k !== "song"; $("tools-forms").hidden = k !== "tools";
  $("lib-panel").hidden = k !== "library"; $("img-results").hidden = k === "library";
  if (k === "library") loadLibrary();
});

// ------------------------------------------------------------------ Media > Library (GET/POST/DELETE /v1/media/files)
const libUrls = new Map();   // a library file id -> its blob URL (fetched once, with the API key)
async function libUrl(id) {
  if (libUrls.has(id)) return libUrls.get(id);
  const r = await fetch(`v1/media/files/${id}/content`, {headers: headers()});
  if (!r.ok) throw new Error(`HTTP ${r.status}`);
  const u = URL.createObjectURL(await r.blob());
  libUrls.set(id, u);
  return u;
}
const kib = (n) => n >= 1048576 ? `${(n / 1048576).toFixed(1)} MB` : `${Math.max(1, Math.round(n / 1024))} KB`;
async function loadLibrary() {
  const q = new URLSearchParams({limit: "120"});
  if ($("lib-kind").value) q.set("kind", $("lib-kind").value);
  if ($("lib-source").value) q.set("source", $("lib-source").value);
  let j;
  try {
    const r = await fetch(`v1/media/files?${q}`, {headers: headers()});
    j = await r.json();
    if (!r.ok) throw new Error((j.error && j.error.message) || `HTTP ${r.status}`);
  } catch (e) { $("lib-grid").innerHTML = `<p class="muted small">Not opened: ${esc(String(e.message || e))}</p>`; return; }
  const l = j.library;
  $("lib-usage").textContent = `${j.total} file${j.total === 1 ? "" : "s"}` + (l ? ` · ${kib(l.bytes)} of ${kib(l.max_bytes)}` : "") +
    (j.max_age_days ? ` · kept ${Math.round(j.max_age_days)} days unless pinned` : "");
  if (!j.data.length) { $("lib-grid").innerHTML = `<p class="muted small">Nothing yet. What you make or send to be edited appears here.</p>`; return; }
  $("lib-grid").innerHTML = j.data.map((f) => {
    const what = f.prompt || f.name || f.used_for || "";
    const left = j.max_age_days && !f.pinned ? Math.max(0, Math.ceil(j.max_age_days - (Date.now() / 1000 - f.created) / 86400)) : null;
    const sub = [f.pinned ? "pinned" : left != null ? `goes in ${left} day${left === 1 ? "" : "s"}` : null, f.source === "generated" ? "made" : "sent", f.model, f.seed != null ? `seed ${f.seed}` : null, kib(f.bytes),
                 new Date(f.created * 1000).toLocaleString()].filter(Boolean).join(" · ");
    return `<figure data-lib="${esc(f.id)}" data-kind="${esc(f.kind)}"><div class="lib-media"></div>
      <figcaption>${what ? `<b>${esc(what.slice(0, 140))}</b><br>` : ""}${esc(sub)}<br><code>${esc(f.id)}</code></figcaption>
      <div class="lib-acts">${f.kind === "image" ? `<button type="button" class="st-btn st-btn--secondary" data-lib-act="edit">Edit this</button><button type="button" class="st-btn st-btn--secondary" data-lib-act="find">Find on the web</button>` : ""}
        <button type="button" class="st-btn st-btn--secondary" data-lib-act="pin" data-pinned="${f.pinned ? 1 : 0}">${f.pinned ? "Unpin" : "Pin"}</button>
        <button type="button" class="st-btn st-btn--secondary" data-lib-act="copy">Copy id</button>
        <button type="button" class="st-btn st-btn--secondary" data-lib-act="save">Download</button>
        <button type="button" class="st-btn st-btn--secondary" data-lib-act="delete">Delete</button></div></figure>`;
  }).join("");
  for (const fig of $("lib-grid").querySelectorAll("figure")) {
    libUrl(fig.dataset.lib).then((u) => {
      const k = fig.dataset.kind;
      const el = document.createElement(k === "video" ? "video" : k === "audio" ? "audio" : "img");
      if (k === "video" || k === "audio") el.controls = true; else el.alt = fig.querySelector("figcaption").textContent.slice(0, 80);
      el.src = u;
      fig.querySelector(".lib-media").append(el);
    }).catch(() => { fig.querySelector(".lib-media").textContent = "not read"; });
  }
}
// Media › Tools › Image search: by words (POST /v1/search/images) or by an image (POST /v1/search/reverse)
$("search-form").onsubmit = async (ev) => {
  ev.preventDefault();
  const q = $("search-q").value.trim(), f = $("search-file").files[0], id = $("search-id").value.trim();
  if (!q && !f && !id) return;
  const byImage = !!(f || id);
  $("search-go").disabled = true;
  $("search-hint").textContent = byImage ? "Searching the engines (up to a minute)\u2026" : "Searching\u2026";
  $("search-out").innerHTML = "";
  try {
    const body = byImage ? {image: f ? await asDataUrl(f) : id} : {query: q, n: 24};
    const r = await fetch(byImage ? "v1/search/reverse" : "v1/search/images", {method: "POST", headers: headers(true), body: JSON.stringify(body)});
    const j = await r.json();
    if (!r.ok) throw new Error((j.error && j.error.message) || r.statusText);
    if (!byImage) {
      $("search-out").innerHTML = `<p class="muted small">${j.data.length} from ${esc(j.backend)}</p><div class="search-grid">` +
        j.data.map((x) => `<a href="${esc(x.page_url || x.image_url)}" target="_blank" rel="noopener noreferrer"><img src="${esc(x.thumbnail || x.image_url)}" alt="${esc(x.title)}" loading="lazy" referrerpolicy="no-referrer">${esc(x.title)}${x.license ? ` · ${esc(x.license)}` : ""}</a>`).join("") + "</div>";
    } else {
      $("search-out").innerHTML = j.engines.map((e) => `<div><b>${esc(e.engine)}</b> <span class="st-badge ${e.status === "ok" ? "" : "st-badge--queued"}">${esc(e.status)}</span>` +
        (e.contains && e.contains.length ? `<p class="small">Seems to show: ${esc(e.contains.join(", "))}</p>` : "") +
        (e.sites && e.sites.length ? `<ul>${e.sites.map((x) => `<li><a href="${esc(x.url)}" target="_blank" rel="noopener noreferrer">${esc(x.title)}</a> <span class="muted">${esc(x.domain)}</span></li>`).join("")}</ul>` : "") +
        (e.note ? `<p class="muted small">${esc(e.note)}</p>` : "") +
        (e.results_url ? `<p class="small"><a href="${esc(e.results_url)}" target="_blank" rel="noopener noreferrer">All of ${esc(e.engine)}'s results</a></p>` : "") + "</div>").join("");
    }
    $("search-hint").textContent = "";
  } catch (e) { $("search-hint").textContent = ""; toast("error", "No results", String(e.message || e), 8000); }
  finally { $("search-go").disabled = false; }
};
$("lib-kind").onchange = loadLibrary;
$("lib-source").onchange = loadLibrary;
$("lib-add").onchange = async () => {
  const f = $("lib-add").files[0]; $("lib-add").value = "";
  if (!f) return;
  try {
    const r = await fetch("v1/media/files", {method: "POST", headers: headers(true), body: JSON.stringify({data: await asDataUrl(f), name: f.name})});
    const j = await r.json();
    if (!r.ok) throw new Error((j.error && j.error.message) || r.statusText);
    toast("success", "Added", `${f.name} is ${j.id}.`);
    loadLibrary();
  } catch (e) { toast("error", "Not added", String(e.message || e), 8000); }
};
$("lib-grid").addEventListener("click", async (e) => {
  const b = e.target.closest("[data-lib-act]"); if (!b) return;
  const fig = b.closest("figure"), id = fig.dataset.lib;
  if (b.dataset.libAct === "copy") { navigator.clipboard.writeText(id).then(() => toast("success", "Copied", id)); }
  else if (b.dataset.libAct === "pin") {
    const r = await fetch(`v1/media/files/${id}`, {method: "PATCH", headers: headers(true), body: JSON.stringify({pinned: b.dataset.pinned !== "1"})});
    if (r.ok) loadLibrary(); else toast("error", "Not changed", `HTTP ${r.status}`);
  }
  else if (b.dataset.libAct === "save") {
    const a = document.createElement("a"); a.href = await libUrl(id); a.download = id; a.click();
  } else if (b.dataset.libAct === "delete") {
    const r = await fetch(`v1/media/files/${id}`, {method: "DELETE", headers: headers()});
    if (r.ok) { libUrls.delete(id); fig.remove(); } else toast("error", "Not deleted", `HTTP ${r.status}`);
  } else if (b.dataset.libAct === "find") {
    // to Tools › Image search with this file's id
    $("media-kinds").querySelector('[data-kind="tools"]').click();
    $("search-q").value = ""; $("search-file").value = ""; $("search-id").value = id;
    $("search-form").requestSubmit();
  } else if (b.dataset.libAct === "edit") {
    // to the Image form with this file as the image to edit (sent by its id, not again as base64)
    $("media-kinds").querySelector('[data-kind="image"]').click();
    editImages = [id];
    fillEditRow();
    $("img-prompt").focus();
  }
});
$("vid-model").addEventListener("change", fillVideoSizes);
$("vid-form").onsubmit = async (ev) => {
  ev.preventDefault();
  const prompt = $("vid-prompt").value.trim();
  if (!prompt) return;
  const body = {prompt, model: $("vid-model").value, format: "mp4"};
  if ($("vid-size").value) body.size = $("vid-size").value;
  if ($("vid-frames").value) body.frames = Number($("vid-frames").value);
  if ($("vid-fps").value) body.fps = Number($("vid-fps").value);
  if ($("vid-seed").value !== "") body.seed = Number($("vid-seed").value);
  $("vid-go").disabled = true;
  const t0 = performance.now();
  $("vid-hint").textContent = "Generating\u2026 (several minutes; keep this tab open)";
  // the steps as Monitor sees them
  const prog = setInterval(async () => {
    try {
      const l = (await (await fetch("metrics", {headers: headers()})).json()).live || {};
      if (l.state === "media" && l.steps) $("vid-hint").textContent = `Generating\u2026 step ${l.step} of ${l.steps} · ${fmt(l.elapsed_s, 0)} s`;
      else if (l.queued) $("vid-hint").textContent = `Waiting for the GPU (${l.queued} ahead)\u2026`;
    } catch (e) { /* the next tick */ }
  }, 2000);
  try {
    const r = await fetch("v1/videos/generations", {method: "POST", headers: headers(true), body: JSON.stringify(body)});
    const j = await r.json();
    if (!r.ok) throw new Error((j.error && j.error.message) || r.statusText);
    const d = j.data[0], fig = document.createElement("figure");
    const mime = {mp4: "video/mp4", webp: "image/webp", gif: "image/gif", apng: "image/apng"}[d.format] || "video/mp4";
    const url = URL.createObjectURL(new Blob([Uint8Array.from(atob(d.b64), (c) => c.charCodeAt(0))], {type: mime}));
    let el;
    if (d.format === "mp4") { el = document.createElement("video"); el.controls = true; el.loop = true; el.autoplay = true; el.muted = true; }
    else el = document.createElement("img");
    el.src = url;
    const cap = document.createElement("figcaption");
    cap.innerHTML = `${esc(j.size)}, ${j.frames} frames at ${j.fps} fps, seed ${d.seed}, ${((performance.now() - t0) / 1000).toFixed(0)} s: ${esc(prompt)} · <a href="${url}" download="am2strata-${d.seed}.${d.format}">save</a>`;
    fig.append(el, cap);
    $("img-results").prepend(fig);
    $("vid-hint").textContent = j.strata && j.strata.frames_note ? `Done (${j.strata.frames_note}).` : "Done.";
  } catch (e) {
    $("vid-hint").textContent = "";
    toast("error", "No video", String(e.message || e), 10000);
  } finally {
    clearInterval(prog);
    $("vid-go").disabled = false;
  }
};

// Removing a model from the disk: the server's plan first (what goes, what is kept and why), then the removal.
const gbOf = (b) => (b >= 1e9 ? `${(b / 1e9).toFixed(b >= 1e10 ? 0 : 1)} GB` : b >= 1e6 ? `${Math.round(b / 1e6)} MB` : `${Math.max(1, Math.round(b / 1e3))} KB`);
async function removeModel(name, planUrl, delUrl, after) {
  try {
    const r = await fetch(planUrl, {headers: headers()});
    const p = await r.json();
    if (!r.ok) throw new Error((p.error || {}).message || `HTTP ${r.status}`);
    if (p.blocked) { toast("warn", "Cannot remove it now", `${name}: ${p.blocked}.`, 8000); return; }
    const short = (x) => String(x).replace(/^.*\/(models|packs|media)\//, "$1/");
    const files = (p.files || []).map((f) => `  ${short(f.path)}  ${gbOf(f.bytes || 0)}${f.link ? " (a link; what it points at stays)" : ""}`);
    const kept = (p.kept || []).map((k) => `  ${short(k.path)}: ${k.why || ("also used by " + (k.used_by || []).join(", "))}`);
    const text = `Remove ${name} from the disk? This frees ${gbOf(p.bytes || 0)} and cannot be undone.\n\nDeleted:\n${files.join("\n")}` +
      (kept.length ? `\n\nKept:\n${kept.slice(0, 8).join("\n")}${kept.length > 8 ? `\n  and ${kept.length - 8} more` : ""}` : "");
    if (!confirm(text)) return;
    const d = await fetch(delUrl, {method: "DELETE", headers: headers()});
    const j = await d.json();
    if (!d.ok) throw new Error((j.error || {}).message || `HTTP ${d.status}`);
    toast("success", "Removed", `${name}: ${gbOf(j.freed_bytes || 0)} freed.${(j.warnings || []).length ? " " + j.warnings.join("; ") : ""}`, 6000);
  } catch (err) { toast("error", "Not removed", String(err.message || err), 8000); }
  after();
}
// the optimizer's job (GET api/optimise), followed every 5 s while it runs
let optJob = {}, optTimer = null;
async function optTick() {
  clearTimeout(optTimer);
  try {
    const r = await fetch("api/optimise", {headers: headers()});
    if (!r.ok) return;
    const was = optJob.state;
    optJob = await r.json();
    if ((was === "running" || was === "waiting") && (optJob.state === "done" || optJob.state === "error")) {
      if (optJob.state === "done") toast("success", "Tuning finished", optJob.enabled
        ? `${optJob.model}: ${optJob.tuned.decode_tok_s} tok/s, was ${optJob.baseline.decode_tok_s}. Used from now on.`
        : `${optJob.model}: no setting gained 3%; the run config stays in use.`, 10000);
      else toast("error", "Tuning stopped", optJob.error || "", 10000);
      loadModels();
    } else renderModels();
    if (optJob.state === "running" || optJob.state === "waiting") optTimer = setTimeout(optTick, 5000);
  } catch (e) { optTimer = setTimeout(optTick, 10000); }
}
$("models-list").addEventListener("click", async (e) => {
  const tune = e.target.closest("[data-tune]"), tuned = e.target.closest("[data-tuned]");
  if (tune) {
    if (!confirm(`Tune ${tune.dataset.tune} for this PC?\n\nThe model is started with other speed settings about 12 times and each is measured (about 10-20 minutes). Chats wait until it ends. Settings that change the answers or do not fit are left out, and the run config is never changed.`)) return;
    try {
      const r = await fetch(`api/models/${encodeURIComponent(tune.dataset.tune)}/optimise`, {method: "POST", headers: headers(true), body: "{}"});
      const j = await r.json();
      if (!r.ok) throw new Error((j.error || {}).message || `HTTP ${r.status}`);
      optJob = j; renderModels(); optTimer = setTimeout(optTick, 2000);
    } catch (err) { toast("error", "Not started", String(err.message || err), 8000); }
    return;
  }
  if (tuned) {
    try {
      const r = await fetch(`api/models/${encodeURIComponent(tuned.dataset.tuned)}/tuned`, {method: "POST", headers: headers(true), body: JSON.stringify({enabled: tuned.dataset.on === "1"})});
      const j = await r.json();
      if (!r.ok) throw new Error((j.error || {}).message || `HTTP ${r.status}`);
      toast("info", tuned.dataset.on === "1" ? "Tuned settings on" : "Run config in use", "From the model's next load.");
      loadModels();
    } catch (err) { toast("error", "Not changed", String(err.message || err), 8000); }
    return;
  }
  const vis = e.target.closest("[data-vision]");
  if (vis) {
    const id = vis.dataset.vision, on = vis.dataset.on === "1";
    vis.disabled = true;
    try {
      const r = await fetch(`api/models/${encodeURIComponent(id)}/vision`, {method: "POST", headers: headers(true), body: JSON.stringify({on})});
      const j = await r.json();
      if (!r.ok) throw new Error((j.error || {}).message || `HTTP ${r.status}`);
      if (j.reload) {
        // the loaded model: started again so the change applies now
        if (running.size) toast("info", on ? "Vision on" : "Vision off", "From the model's next load (answers are still being written).");
        else {
          toast("info", on ? "Vision on" : "Vision off", "Loading the model again with it…", 8000);
          await fetch("api/models/unload", {method: "POST", headers: headers(true), body: "{}"});
          const l = await fetch("api/models/load", {method: "POST", headers: headers(true), body: JSON.stringify({model: id})});
          if (!l.ok) throw new Error(((await l.json()).error || {}).message || `HTTP ${l.status}`);
          toast("success", on ? "Vision on" : "Vision off", `${id} is loaded again.`);
        }
      } else toast("info", on ? "Vision on" : "Vision off", "Used when the model loads.");
    } catch (err) { toast("error", "Not changed", String(err.message || err), 8000); }
    loadModels(); loadHealth();
    return;
  }
  const rm = e.target.closest("[data-remove]");
  if (rm) {
    const id = rm.dataset.remove;
    await removeModel(id, `api/models/${encodeURIComponent(id)}/removal`, `api/models/${encodeURIComponent(id)}`, loadModels);
    return;
  }
  const load = e.target.closest("[data-load]"), unload = e.target.closest("[data-unload]"), upd = e.target.closest("[data-update]");
  if (upd) {
    const u = updatesOf[upd.dataset.update];
    if (!confirm(`Download the new version of ${upd.dataset.update}?\n\n${u.changed.join("\n")}\n${(u.bytes / 1e9).toFixed(1)} GB from ${u.repo}. The old files stay until the new ones are checked; the pack is built again on the next load.`)) return;
    try {
      const r = await fetch("api/models/update", {method: "POST", headers: headers(true), body: JSON.stringify({id: upd.dataset.update})});
      const j = await r.json();
      if (!r.ok) throw new Error((j.error || {}).message || `HTTP ${r.status}`);
      toast("info", "Updating", j.state === "current" ? j.message : "Downloading in the background; progress shows under Add a model.");
      hubStatus();
    } catch (err) { toast("error", "Not updated", String(err.message || err), 8000); }
    return;
  }
  if (load) { $("model-select").value = load.dataset.load; $("model-select").onchange(); }
  if (unload) {
    if (running.size) { toast("warn", "Still writing", "Stop the answers first."); return; }
    unload.disabled = true;
    try {
      const r = await fetch("api/models/unload", {method: "POST", headers: headers(true), body: "{}"});
      if (!r.ok) throw new Error(((await r.json()).error || {}).message || `HTTP ${r.status}`);
      toast("success", "Model unloaded", "Its GPU memory is free; the next request loads it again.");
    } catch (err) { toast("error", "Not unloaded", String(err.message || err), 6000); }
    loadModels(); loadHealth();
  }
});
$("model-select").addEventListener("change", slowNote);
$("model-select").onchange = async () => {
  const sel = $("model-select"), name = sel.value, before = sel.dataset.current;
  if (running.size) { toast("warn", "Still writing", "Stop the answers first."); sel.value = remoteModel || before; return; }
  if (sel.selectedOptions[0] && sel.selectedOptions[0].dataset.remote) {
    remoteModel = name;
    toast("info", `${name} answers`, "Sent to its provider; the model in memory stays loaded.");
    return;
  }
  if (remoteModel) { remoteModel = ""; if (name === before) return; }
  sel.disabled = true;
  toast("info", `Switching to ${name}`, "The model in memory is stopped first, then this one is loaded.", 8000);
  let message = "";
  try {
    const r = await fetch("api/models/load", {method: "POST", headers: headers(true), body: JSON.stringify({model: name})});
    if (!r.ok) message = ((await r.json()).error || {}).message || `the server answered ${r.status}`;
  } catch (e) { message = String(e); }
  sel.disabled = false;
  await loadHealth();
  await loadModels();
  if (message) { toast("error", "The model was not switched", message, 10000); return; }
  newChat();
  toast("success", `${name} is loaded`, "A new chat was started.");
};

// ------------------------------------------------------------------ Monitor
const METRICS = [
  {key: "speed", label: "Speed", icon: "gauge", unit: "t/s", series: "tok_s"},
  {key: "gpu", label: "GPU load", icon: "gpu", unit: "%", series: "gpu_util", max: 100},
  {key: "vram", label: "VRAM", icon: "layers", unit: "GB", series: "gpu_mem_used"},
  {key: "ram", label: "System RAM", icon: "memory", unit: "GB", series: "ram_used"},
  {key: "temp", label: "GPU temp", icon: "thermometer", unit: "°C", series: "gpu_temp", tone: "warn"},
  {key: "power", label: "Power", icon: "bolt", unit: "W", series: "gpu_power"},
  {key: "pcie", label: "PCIe", icon: "link", unit: "", series: "gpu_pcie_rx_mb", tone: "info"},
  {key: "cpu", label: "CPU", icon: "cpu", unit: "%", series: "cpu", max: 100},
  {key: "disk", label: "Disk read", icon: "disk", unit: "MB/s", series: "disk_read_mb", tone: "info"},
];
$("metrics").innerHTML = METRICS.map((m) => `
  <div class="st-card metric-card"><div class="st-metric">
    <span class="st-metric__label">${icon(m.icon, "st-icon st-icon--sm")}${esc(m.label)}</span>
    ${m.key === "speed" ? `<div class="speed-values">
      <div><span class="st-metric__value" id="mv-speed">-</span><span class="st-metric__sub" id="ms-speed">Decode</span></div>
      <div class="speed-prefill"><span class="st-metric__value" id="mv-prefill">-</span><span class="st-metric__sub" id="ms-prefill">Prefill</span></div>
    </div>` : `<span class="st-metric__value" id="mv-${m.key}">–</span>
    <span class="st-metric__sub" id="ms-${m.key}"></span>`}
    <svg class="st-metric__spark" id="sp-${m.key}" viewBox="0 0 100 32" preserveAspectRatio="none"${m.tone ? ` data-tone="${m.tone}"` : ""}>
      <path class="area" fill="currentColor" opacity=".12"/><path class="line" fill="none" stroke="currentColor"
      stroke-width="1.6" stroke-linejoin="round" stroke-linecap="round" vector-effect="non-scaling-stroke"/>
      ${m.key === "speed" ? `<g id="sp-prefill" class="speed-prefill"><path class="area" fill="currentColor" opacity=".12"/>
        <path class="line" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linejoin="round"
        stroke-linecap="round" vector-effect="non-scaling-stroke"/></g>` : ""}</svg>
  </div></div>`).join("");

function spark(id, values, max) {
  const svg = $(id);
  const raw = (values || []).map((x) => (x == null ? 0 : x));
  const v = raw.map((x, i) => (raw[Math.max(0, i - 1)] + x + raw[Math.min(raw.length - 1, i + 1)]) / 3);
  if (v.length < 2) { svg.querySelector(".line").setAttribute("d", ""); svg.querySelector(".area").setAttribute("d", ""); return; }
  const top = Math.max(max || 0, ...v, 1);
  const pts = v.map((x, i) => [(i / (v.length - 1)) * 100, 30 - (x / top) * 26]);
  const line = pts.map((p, i) => `${i ? "L" : "M"}${p[0].toFixed(2)},${p[1].toFixed(2)}`).join("");
  svg.querySelector(".line").setAttribute("d", line);
  svg.querySelector(".area").setAttribute("d", `${line}L100,32L0,32Z`);
}
function setMetric(key, value, unit, sub) {
  const el = $(`mv-${key}`);
  el.innerHTML = value == null ? "–" : `${esc(value)}${unit ? `<small>${esc(unit)}</small>` : ""}`;
  el.classList.toggle("st-metric__value--long", value != null && String(value).length > 6); // a seed: 10 digits
  $(`ms-${key}`).textContent = sub || "";
}

let lastMetrics = null, metricsFailures = 0, keyWarned = false, mcpTick = 0;
let reqSig = "";          // what the request table shows now (renderMonitor rebuilds it only when this changes)
const reqMediaUrls = new Map();   // a media file of the history -> its blob URL (fetched once, with the API key)
// what a media job made, in its history row: a thumbnail (opens full size), or a player
async function showReqMedia(el) {
  const name = el.dataset.name, type = el.dataset.type || "";
  try {
    let url = reqMediaUrls.get(name);
    if (!url) {
      const r = await fetch(`api/monitor/media/${encodeURIComponent(name)}`, {headers: headers()});
      if (!r.ok) throw new Error(`${r.status}`);
      url = URL.createObjectURL(await r.blob());
      reqMediaUrls.set(name, url);
    }
    if (type.startsWith("image/")) {
      el.innerHTML = `<a href="${url}" target="_blank" rel="noopener" title="Open full size"><img src="${url}" alt="the image made"></a>`;
    } else if (type.startsWith("video/")) {
      el.innerHTML = `<video src="${url}" controls preload="metadata" muted loop playsinline></video>`;
    } else if (type.startsWith("audio/")) {
      el.innerHTML = `<audio src="${url}" controls preload="metadata"></audio>`;
    } else {
      el.innerHTML = `<a href="${url}" download="${esc(name)}">${esc(name)}</a>`;
    }
  } catch (e) {
    el.textContent = "(file gone)";
  }
}
// the Monitor's request table, in pages of the server's history (newest first): page 1 is the newest
let reqPage = 1, reqPages = 1;
let reqPer = (() => { const n = +store.get("req-per", 50); return [25, 50, 100, 200].includes(n) ? n : 50; })();
let pollTimer = null;   // one poll loop: a page change polls at once and the loop goes on from there
let liveMetricsPage = "";
// the Monitor's figures and the header pill, pushed over the live channel: the page of the request history on show,
// and nothing at all while this tab is in the background
function followMetrics() {
  if (document.hidden && live.connected) { live.unfollow("metrics"); liveMetricsPage = ""; return; }
  const page = `${reqPage}/${reqPer}`;
  if (page !== liveMetricsPage || !live.follows("metrics")) { liveMetricsPage = page; live.follow("metrics", {page: reqPage, per: reqPer}); }
}
live.on("metrics", (m) => { lastMetrics = m; metricsFailures = 0; render(m); showAlerts(m.alerts || []); });
document.addEventListener("visibilitychange", () => { if (!document.hidden) poll(); });
async function poll() {
  if (document.hidden) return;   // a tab in the background fetches nothing: it catches up when shown (visibilitychange)
  followMetrics();
  // pushed (above) while the live channel delivers; fetched as before while it does not (not connected yet, a
  // reconnect, an older server, a proxy without WebSockets)
  const pushed = live.has("metrics");
  if (!pushed) try {
    const r = await fetch(`metrics?page=${reqPage}&per=${reqPer}`, {headers: headers()});
    if (r.status === 401) {
      setPill("error", "API key needed");
      if (!keyWarned) { keyWarned = true; toast("warn", "API key needed", "This server needs a key: add it under Settings › Server and access › API key.", 6000); }
    } else if (r.ok) {
      lastMetrics = await r.json();
      metricsFailures = 0;
      render(lastMetrics);
      showAlerts(lastMetrics.alerts || []);
    } else {
      throw new Error(`HTTP ${r.status}`);
    }
  } catch (e) {
    if (++metricsFailures === 3) setPill("error", "Server not reachable");
  }
  if (tab === "monitor" && ++mcpTick % 10 === 0) loadMcp();       // server states change rarely: every 10 s
  clearTimeout(pollTimer);
  pollTimer = setTimeout(poll, 1000);
}

// the server's warnings at the top of every tab; hidden by the user until they change
let alertsHidden = "";
function showAlerts(list) {
  const key = list.join("\n");
  const show = list.length > 0 && key !== alertsHidden;
  $("alert-banner").hidden = !show;
  if (show) $("alert-text").textContent = list.length === 1 ? list[0] : `${list[0]} (and ${list.length - 1} more: Monitor › This PC)`;
}
$("alert-close").onclick = () => { alertsHidden = ((lastMetrics && lastMetrics.alerts) || []).join("\n"); $("alert-banner").hidden = true; };

function setPill(state, text) {
  $("pill").dataset.state = state === "error" ? "queued" : state;
  $("pill-text").textContent = text;
}

// what a running media job is doing, by its kind (the server's media_begin kinds)
function mediaLabel(kind) {
  return {"video": "Making a video", "image": "Making an image", "image edit": "Editing an image",
          "text-to-speech": "Speaking", "speech-to-text": "Transcribing", "translation": "Translating speech",
          "song": "Making a song"}[kind]
    || "Media job";
}
// speech counts its parts (sentences); images and video their steps
const mediaUnit = (kind) => /speech|translation/.test(kind || "") ? "part" : "step";

// prompt reading: the rate (the engine's mean, else what was read over the time so far) and the time left
function promptEta(live) {
  if (!live || live.state !== "reading" || !live.prompt_total) return null;
  const rate = live.prefill_tok_s_mean || (live.elapsed_s ? live.prompt_read / live.elapsed_s : 0);
  if (!rate) return null;
  return {rate, left: Math.max(0, (live.prompt_total - live.prompt_read) / rate)};
}
// how the loaded model runs, in plain words, and why that is slow when it is (from the engine's INFO line)
function enginePath(eng) {
  if (!eng || !eng.version) return "";
  const gpus = eng.devices ? String(eng.devices).split(",").filter(Boolean).length : 0;
  if (eng.version !== "am2strata-hybrid") return `${eng.version}`;
  if (eng.graph) return `Rust engine, the fused GPU path${gpus ? ` on ${gpus} GPU${gpus > 1 ? "s" : ""}` : ""}`;
  const why = eng.loop || /loop/.test(eng.arch || "") ? "the fast GPU path doesn't run looped models yet"
    : /qwen4exp/.test(eng.arch || "") ? "the fast GPU path doesn't run this model's hyper-connections yet"
    : /moe|inkling/.test(eng.arch || "") ? "the fast GPU path doesn't run mixture-of-experts models yet" : "";
  return gpus ? `Rust engine, one matrix at a time on ${gpus} GPU${gpus > 1 ? "s" : ""}${why ? ` (${why})` : ""}` : "Rust engine on the CPU";
}
function render(m) {
  if (m.version && $("brand-ver").textContent !== `v${m.version}`) $("brand-ver").textContent = `v${m.version}`;
  const live = m.live || {}, hw = m.hardware || {}, st = m.hardware_static || {}, eng = m.engine || {}, h = m.history || {};
  const last = (m.requests || [])[0];
  // the header pill
  if (live.state === "reading") {
    const pct = live.prompt_total ? Math.round((100 * live.prompt_read) / live.prompt_total) : null;
    const eta = promptEta(live);
    setPill("reading", pct != null ? `Reading prompt · ${pct}%${eta && eta.left > 20 ? ` · ~${wsDur(eta.left)}` : ""}` : "Reading prompt");
  } else if (live.state === "generating") {
    setPill("generating", `Generating · ${fmt(live.tok_s, 1)} tok/s`);
  } else if (live.state === "media") {
    setPill("generating", `${mediaLabel(live.kind)}${live.steps ? ` · ${mediaUnit(live.kind)} ${live.step}/${live.steps}` : ""}`);
  } else {
    setPill("idle", "Idle");
  }
  const q = m.queue || {};
  if ((q.waiting || []).length) {
    const r = q.running ? ` behind ${q.running.kind === "chat" ? "a chat" : `a ${q.running.kind} job`}` : "";
    setPill("queued", `${q.waiting.length} waiting${r}`);
  } else if (live.queued > 0) setPill("queued", `${live.queued} queued`);
  if (tab === "monitor") renderMonitor(live, hw, st, eng, h, last, m.requests || [], m.totals, m.requests_kept, m.requests_page);
  if (tab === "monitor") renderMachines(live, hw, m.remote_active);
  if (tab === "monitor") renderNow(m.queue, m.remote_active);
  if (tab === "monitor") renderConvCache(m.conversation_cache);
  if (tab === "settings") renderAbout(eng, hw, st);
}

// Recent requests' top rows: what runs now and what waits (each chat waiting in the queue gets its own row), and the
// requests a cluster worker is answering now, so a second chat is visible while the first one, or a media job, runs
// what each queue kind is, in plain words (the Monitor's rows show it on hover)
const QUEUE_KINDS = {chat: "a chat request", optimise: "tuning a model's run settings (Settings › Models › Tune)",
  switch: "loading another model", unload: "unloading the model", media: "a media job on the GPU", remove: "removing a model",
  clear: "clearing saved prompt snapshots"};
// when a waiting job starts: while a prompt is read, from the time left on it (the queue's own estimate learns
// only from finished jobs, so it says "2 s" for a 20-minute read), plus what the queue counts for the jobs ahead
function queueStarts(q, w) {
  const eta = promptEta(lastMetrics?.live), first = (q.waiting || [])[0];
  if (eta && first && first.eta_s != null && w.eta_s != null) return eta.left + Math.max(0, w.eta_s - first.eta_s);
  return w.eta_s;
}
async function queueCancel(id, btn) {
  if (btn) btn.disabled = true;
  try {
    const r = await fetch(`api/queue/${id}/cancel`, {method: "POST", headers: headers(true), body: "{}"});
    const j = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(j.error?.message || `HTTP ${r.status}`);
    toast("success", j.cancelled === "running" ? "Stopped" : "Cancelled", j.cancelled === "running" ? "the request ends with what it has" : "it left the queue");
  } catch (e) { toast("error", "Could not cancel", e.message); if (btn) btn.disabled = false; }
}
document.addEventListener("click", (e) => { const b = e.target.closest("[data-q-cancel]"); if (b) queueCancel(b.dataset.qCancel, b); });
function renderNow(q, remote) {
  q = q || {};
  const label = (x) => x.label || (x.kind === "chat" ? "a chat" : x.kind ? `a ${x.kind} job` : "a request");
  const need = (n) => !n ? "" : n === "gpu" ? "the GPU" : n === "any" ? "" : n.text_model || "";
  const rows = [];
  const cancel = (x, word) => x.kind === "chat" || word === "Cancel" ? ` <button class="st-btn st-btn--secondary req-cancel" data-q-cancel="${esc(x.id)}">${word}</button>` : "";
  if (q.running) {
    const lv = lastMetrics?.live, eta = promptEta(lv);
    const doing = lv && lv.state === "reading" && lv.prompt_total
      ? `prompt ${fmt(lv.prompt_read)} of ${fmt(lv.prompt_total)}${eta ? ` · about ${wsDur(eta.left)} left` : ""}`
      : lv && lv.state === "generating" ? `writing · ${fmt(lv.generated)} tokens at ${fmt(lv.tok_s, 1)} tok/s` : need(q.running.need);
    rows.push(`<tr><td class="muted">now</td><td><span class="st-badge st-badge--generating">Running</span> <span class="st-badge st-badge--reading" title="${esc(QUEUE_KINDS[q.running.kind] || "")}">${esc(q.running.kind || "")}</span></td>
    <td class="req-model" title="${esc(label(q.running))}">${esc(label(q.running))}</td><td colspan="6" class="muted">${esc(doing)}${cancel(q.running, "Stop")}</td><td class="num">${fmt(q.running.running_s)} s</td></tr>`);
  }
  for (const r of Array.isArray(remote) ? remote : []) rows.push(`<tr><td class="muted">now</td><td><span class="st-badge st-badge--generating">Running</span></td>
    <td class="req-model">${esc(r.model || "–")} <span class="st-badge st-badge--reading">${esc(r.machine || "")}</span></td><td colspan="6" class="muted">answered by ${esc(r.machine || "a worker")}</td><td class="num">${fmt(r.elapsed_s)} s</td></tr>`);
  for (const w of Array.isArray(q.waiting) ? q.waiting : []) rows.push(`<tr><td class="muted">#${esc(w.position)}</td><td><span class="st-badge st-badge--queued">Waiting</span> <span class="st-badge st-badge--reading" title="${esc(QUEUE_KINDS[w.kind] || "")}">${esc(w.kind || "")}</span></td>
    <td class="req-model" title="${esc(label(w))}">${esc(label(w))}</td><td colspan="6" class="muted">${esc([w.client, need(w.need) && `needs ${need(w.need)}`, queueStarts(q, w) != null ? `starts in ~${wsDur(queueStarts(q, w))}` : ""].filter(Boolean).join(" · "))}${cancel(w, "Cancel")}</td><td class="num">${fmt(w.waiting_s)} s</td></tr>`);
  $("req-now").innerHTML = rows.join("");
}

// #596: the conversation cache - the prompt's state the engine keeps between requests (always), and the whole
// conversations it parks in RAM when "--conversation-cache-mib N" is in the run config's args (opt-in)
function since(t) {
  if (!t) return "";
  const s = Math.max(0, Date.now() / 1000 - t);
  return s < 60 ? "just now" : s < 3600 ? `${fmt(s / 60)} min ago` : `${fmt(s / 3600, 1)} h ago`;
}
function renderConvCache(c) {
  $("cc-card").hidden = !c;
  if (!c) return;                                  // an older server
  const pct = (a, b) => (b ? `${Math.min(100, (100 * a) / b)}%` : "0%");
  $("cc-bars").hidden = !c.enabled;
  if (c.enabled) {
    $("cc-slots-text").textContent = `${fmt(c.parked)} / ${fmt(c.slots)}`;
    $("cc-slots-bar").style.width = pct(c.parked, c.slots);
    const budget = c.budget_mib * 1048576;
    $("cc-mem-text").textContent = `${gb(c.bytes)} / ${gb(budget)} GB`;
    $("cc-mem-bar").style.width = pct(c.bytes, budget);
  }
  $("cc-sum").textContent = c.requests ? `${fmt(c.requests_reused)} of ${fmt(c.requests)} requests reused part of their prompt` : "";
  const share = c.prompt_tokens ? ` (${fmt((100 * c.reused_tokens) / c.prompt_tokens)}% of all prompt tokens)` : "";
  const event = c.last_event ? `${c.last_event === "parked" ? "Parked" : "Restored"} ${fmt(c.last_tokens)} tokens, ${since(c.last_at)}` : null;
  facts($("cc-facts"), [
    ["Last request", c.last_prompt != null ? `${fmt(c.last_reused || 0)} of ${fmt(c.last_prompt)} prompt tokens reused` : null],
    ["Reused since start", c.requests ? `${fmt(c.reused_tokens)} tokens${share}` : null],
    ["Parked / restored", c.enabled ? `${fmt(c.parks)} / ${fmt(c.restores)}${c.evictions ? ` · ${fmt(c.evictions)} evicted` : ""}` : null],
    ["Last switch", c.enabled ? event : null],
  ]);
  $("cc-note").textContent = c.enabled
    ? "A request that continues a parked conversation gets its state back instead of reading it again; the oldest goes when the slots or the memory are full."
    : "The engine keeps the last conversation's state, so a follow-up reads only what is new. To keep several conversations (agents taking turns), add \"--conversation-cache-mib\", \"8192\" to the run config's args (docs/DETAILS.md).";
}

function renderTotals(t) {
  if (!t || !t.requests) return "";
  const since = new Date(t.since * 1000).toLocaleString([], {weekday: "short", hour: "2-digit", minute: "2-digit"});
  const read = t.prompt_tokens - t.reused;
  const pSpeed = t.prompt_ms > 0 && read > 0 ? ` at ${fmt(read / (t.prompt_ms / 1000))} tok/s` : "";
  const oSpeed = t.decode_ms > 0 && t.output_tokens > 0 ? ` at ${fmt(t.output_tokens / (t.decode_ms / 1000), 1)} tok/s` : "";
  return `Since ${since}: ${fmt(t.requests)} requests · ${fmt(read)} prompt tokens read${pSpeed} (${fmt(t.reused)} reused) · ` +
         `${fmt(t.output_tokens)} written${oSpeed}`;
}
// a row another machine of the cluster answered: its name beside the model
const machineBadge = (r) => r.machine ? ` <span class="st-badge st-badge--reading" title="answered by ${esc(r.machine)}">${esc(r.machine)}</span>` : "";

// Monitor › Machines: this one and each worker, with what it is doing now (from /metrics' remote_active) and its load
// (GET api/cluster/system, read every few seconds while Monitor is open); hidden on a machine with no workers
let machinesAt = 0, machinesHw = [];
async function renderMachines(live, hw, remote) {
  if (Date.now() - machinesAt > 5000) {
    machinesAt = Date.now();
    try {
      const r = await fetch("api/cluster/system", {headers: headers()});
      machinesHw = r.ok ? (await r.json()).workers || [] : [];
    } catch (e) { machinesHw = []; }
  }
  $("machines-card").hidden = !machinesHw.length;
  if (!machinesHw.length) return;
  const load = (s) => {
    if (!s) return "load not read";
    const g = (s.gpus || []).map((x) => x.util_pct).filter((x) => x != null);
    return [s.cpu && s.cpu.util_pct != null ? `CPU ${fmt(s.cpu.util_pct)}%` : null, g.length ? `GPU ${g.map((x) => fmt(x) + "%").join(" · ")}` : null,
            s.memory && s.memory.total_mib ? `RAM ${(s.memory.used_mib / 1024).toFixed(1)} of ${(s.memory.total_mib / 1024).toFixed(1)} GB` : null].filter(Boolean).join(" · ");
  };
  const here = live.state === "generating" ? `writing (${fmt(live.tok_s, 1)} tok/s)` : live.state === "reading" ? "reading a prompt"
    : live.state === "media" ? mediaLabel(live.kind).toLowerCase() : "idle";
  const mine = `<div class="machine"><b>This PC</b><span>${esc(here)}</span><span class="muted">${esc([hw.cpu != null ? `CPU ${fmt(hw.cpu)}%` : null,
    hw.gpu_util != null ? `GPU ${fmt(hw.gpu_util)}%` : null].filter(Boolean).join(" · "))}</span></div>`;
  $("machines").innerHTML = mine + machinesHw.map((w) => {
    const busy = (remote || []).filter((x) => x.machine === w.name);
    const doing = busy.length ? busy.map((x) => `answering ${x.model} (${fmt(x.elapsed_s)} s)`).join("; ") : (w.ready ? "idle" : "not answering");
    return `<div class="machine"><b>${esc(w.name)}</b><span>${esc(doing)}</span><span class="muted">${esc(load(w.system))}</span></div>`;
  }).join("");
}

// "Turn off tools for this model" in the Why it is slow line (its HTML is redrawn with each update)
$("state-why").addEventListener("click", (e) => {
  const b = e.target.closest("[data-lean]");
  if (!b || !b.dataset.lean) return;
  setLean(b.dataset.lean, true);
  b.replaceWith(document.createTextNode("Tools are off for this model's chats from the next message (Chat settings turns them back on)."));
  toast("success", "Tools off for this model", "Its next chats carry no web, browser, MCP, memory or media instructions.");
});
function renderMonitor(live, hw, st, eng, h, last, requests, totals, kept, rp) {
  // model state
  const on = live.queued > 0 ? "queued" : live.state;
  for (const b of document.querySelectorAll("#state-badges .st-badge")) b.classList.toggle("on", b.dataset.s === on || b.dataset.s === live.state);
  // why it is slow: shown while a prompt is read slowly or a reply is written slowly, with the engine's path
  {
    const why = $("state-why"), path = enginePath(eng), eta = promptEta(live);
    const slow = (eta && eta.rate < 50) || (live.state === "generating" && live.tok_s && live.tok_s < 15);
    why.hidden = !(slow && path);
    if (!why.hidden) {
      const key = health.model || "";
      why.innerHTML = `<b>Why it is slow:</b> ${esc(path)}.` + (eta && live.prompt_total > 2000
        ? (isLean(key) ? ` The prompt is ${fmt(live.prompt_total)} tokens, with this model's tools already off in this browser.`
          : ` The prompt is ${fmt(live.prompt_total)} tokens, mostly web, browser and tool instructions.
             <button class="st-btn st-btn--secondary state-why-act" type="button" data-lean="${esc(key)}">Turn off tools for this model</button>`)
        : "");
    }
  }
  const prog = $("state-progress");
  let label = "Waiting for a request", detail = "", pct = 0;
  if (live.state === "reading") {
    label = "Reading prompt";
    prog.dataset.tone = "info";
    if (live.prompt_total) {
      pct = (100 * live.prompt_read) / live.prompt_total;
      const eta = promptEta(live);
      detail = `${fmt(live.prompt_read)} / ${fmt(live.prompt_total)} tokens · ${fmt(pct)}%` +
               (eta ? ` · ${fmt(eta.rate, 1)} tok/s · about ${wsDur(eta.left)} left` : "");
    } else {
      detail = `${fmt(live.prompt_tokens)} tokens`;
    }
    if (live.model) detail = `${live.model} · ${detail}`;
  } else if (live.state === "generating") {
    label = live.phase ? live.phase[0].toUpperCase() + live.phase.slice(1) : "Generating";
    delete prog.dataset.tone;
    pct = live.max_tokens ? Math.min(100, (100 * live.generated) / live.max_tokens) : 0;
    detail = `${live.model ? `${live.model} · ` : ""}${fmt(live.generated)} tokens · ${fmt(live.tok_s, 1)} tok/s`;
  } else if (live.state === "media") {
    label = mediaLabel(live.kind);
    delete prog.dataset.tone;
    pct = live.steps ? (100 * live.step) / live.steps : 0;
    detail = `${live.model}${live.steps ? ` · ${mediaUnit(live.kind)} ${live.step} of ${live.steps}` : ""}` +
             `${live.s_per_step != null ? ` · ${fmt(live.s_per_step, 2)} s/${mediaUnit(live.kind)}` : ""}` +
             `${live.seed != null ? ` · seed ${live.seed}` : ""} · ${fmt(live.elapsed_s, 0)} s`;
  } else if (last && last.kind) {
    delete prog.dataset.tone;
    detail = `last: ${last.kind}, ${last.output || ""} in ${fmt(last.duration_s, 0)} s`;
  } else if (last) {
    delete prog.dataset.tone;
    detail = `last: ${fmt(last.output_tokens)} tokens${last.decode_tok_s ? ` at ${fmt(last.decode_tok_s, 1)} tok/s` : ""}`;
  }
  $("state-label").textContent = label;
  $("state-detail").textContent = detail;
  $("state-bar").style.width = `${pct}%`;

  // the eight cards; while a media job runs (or was the last request) the speed card shows its time per step and its seed
  const media = live.state === "media" ? live : live.state === "idle" && last && last.kind ? last : null;
  if (media) {
    const unit = mediaUnit(media.kind), now = media === live;
    setMetric("speed", media.s_per_step == null ? null : fmt(media.s_per_step, 2), `s/${unit}`,
              `${now ? "Now" : "Last"}: ${mediaLabel(media.kind).toLowerCase()}`);
    setMetric("prefill", media.seed == null ? null : String(media.seed), "", now ? "Seed now" : "Seed of the last one");
  } else {
    // both numbers from one time: the request running now (writing has not started while it reads), else the last one
    const busy = live.state === "reading" || live.state === "generating";
    const speed = busy ? (live.state === "generating" ? live.tok_s : null) : last ? last.decode_tok_s : null;
    setMetric("speed", speed == null ? null : fmt(speed, 1), "t/s",
              busy ? (live.state === "generating" ? "Writing now" : "Writing: after the prompt") : last ? "Writing, last request" : "Writing");
    const prefill = busy ? live.prefill_tok_s_mean
                  : last && last.prompt_ms > 0 ? Math.max(0, last.prompt_tokens - (last.reused || 0)) / (last.prompt_ms / 1000) : null;
    setMetric("prefill", prefill == null ? null : fmt(prefill), "t/s", busy ? "Reading now" : last ? "Reading, last request" : "Reading");
  }
  spark("sp-speed", h.tok_s);
  spark("sp-prefill", h.prefill_tok_s_mean);
  // a model split across several cards (issue #112): the cards show their total / mean / hottest, and each card's own
  const per = (f) => (hw.gpus || []).map((g) => `GPU ${g.index} ${f(g)}`).join(" · ");
  const multi = (hw.gpus || []).length > 1;
  // two cards: both values as the headline (an average hid an idle card beside a busy one)
  const pair = (f) => (hw.gpus || []).length === 2 && hw.gpus.every((g) => f(g) != null) ? hw.gpus.map((g) => fmt(f(g))).join(" · ") : null;
  setMetric("gpu", pair((g) => g.util) ?? (hw.gpu_util == null ? null : fmt(hw.gpu_util)), "%",
            multi ? per((g) => (g.util == null ? "–" : `${fmt(g.util)}%`)) : st.gpu_name || (st.gpu_note ? "not available" : ""));
  spark("sp-gpu", h.gpu_util, 100);
  setMetric("vram", hw.gpu_mem_used == null ? null : gb(hw.gpu_mem_used), hw.gpu_mem_total ? `/ ${gb(hw.gpu_mem_total, 0)} GB` : "GB",
            multi ? per((g) => (g.mem_used == null ? "–" : `${gb(g.mem_used)} GB`))
                  : eng.expert_slots ? `${fmt(eng.expert_slots)} experts cached` : (st.gpu_note ? "not available on Windows AMD yet" : ""));
  spark("sp-vram", h.gpu_mem_used, hw.gpu_mem_total);
  setMetric("ram", hw.ram_used == null ? null : gb(hw.ram_used), hw.ram_total ? `/ ${gb(hw.ram_total, 0)} GB` : "GB",
            hw.ram_total ? `${fmt((100 * hw.ram_used) / hw.ram_total)}% used · ${gb(hw.ram_total - hw.ram_used)} GB free` : "");
  spark("sp-ram", h.ram_used, hw.ram_total);
  setMetric("temp", pair((g) => g.temp) ?? (hw.gpu_temp == null ? null : fmt(hw.gpu_temp)), "°C",
            multi ? per((g) => (g.temp == null ? "–" : `${fmt(g.temp)}°`)) : "");
  spark("sp-temp", h.gpu_temp, 90);
  setMetric("power", hw.gpu_power == null ? null : fmt(hw.gpu_power), "W", hw.gpu_power_limit ? `of ${fmt(hw.gpu_power_limit)} W limit` : "");
  spark("sp-power", h.gpu_power, hw.gpu_power_limit);
  const gen = hw.gpu_pcie_gen_max || hw.gpu_pcie_gen;
  setMetric("pcie", gen ? `Gen${gen}` : null, hw.gpu_pcie_width ? `x${hw.gpu_pcie_width}` : "",
            hw.gpu_pcie_rx_mb == null ? "" : `to GPU ${fmt(hw.gpu_pcie_rx_mb, hw.gpu_pcie_rx_mb < 10 ? 1 : 0)} MB/s` +
            (hw.gpu_pcie_gen && gen && hw.gpu_pcie_gen < gen ? ` · idle Gen${hw.gpu_pcie_gen}` : ""));
  spark("sp-pcie", h.gpu_pcie_rx_mb);
  setMetric("cpu", hw.cpu == null ? null : fmt(hw.cpu), "%", st.threads ? `${st.cores ? `${st.cores} cores · ` : ""}${st.threads} threads` : "");
  spark("sp-cpu", h.cpu, 100);
  if (hw.disk_read_mb == null) {
    setMetric("disk", null, "", st.psutil ? "" : "needs psutil (setup installs it)");
  } else {
    const big = hw.disk_read_mb >= 1000;
    setMetric("disk", big ? fmt(hw.disk_read_mb / 1024, 2) : fmt(hw.disk_read_mb, hw.disk_read_mb < 10 ? 1 : 0), big ? "GB/s" : "MB/s",
              hw.disk_write_mb == null ? "" : `write ${fmt(hw.disk_write_mb, 1)} MB/s`);
  }
  spark("sp-disk", h.disk_read_mb);

  // context fill: the running request, else the last one
  const ctx = eng.max_context || 0;
  let used = 0;
  if (live.state !== "idle") used = (live.prompt_tokens || 0) + (live.generated || 0);
  else if (last) used = (last.prompt_tokens || 0) + (last.output_tokens || 0);
  const frac = ctx ? Math.min(1, used / ctx) : 0;
  $("ctx-fill").setAttribute("stroke-dasharray", `${(235.6 * frac).toFixed(1)} 314.2`);
  $("ctx-fill").style.opacity = 235.6 * frac >= 3 ? "1" : "0";         // a near-zero arc would draw just its round cap
  $("ctx-pct").textContent = `${Math.round(frac * 100)}%`;
  $("ctx-sub").textContent = ctx ? `${kfmt(used)} / ${ctxfmt(ctx)}` : "–";
  const cacheBytes = (eng.expert_cache_mib || 0) * 1048576;
  $("slots-text").textContent = eng.expert_slots ? `${fmt(eng.expert_slots)} · ${gb(cacheBytes)} GB` : "–";
  $("slots-bar").style.width = hw.gpu_mem_total ? `${Math.min(100, (100 * cacheBytes) / hw.gpu_mem_total)}%` : "0%";
  $("ram-text").textContent = hw.ram_total ? `${gb(hw.ram_used)} / ${gb(hw.ram_total, 0)} GB` : "–";
  const ramPct = hw.ram_total ? (100 * hw.ram_used) / hw.ram_total : 0;
  $("ram-bar").style.width = `${ramPct}%`;
  if (ramPct > 92) $("ram-progress").dataset.tone = "danger"; else delete $("ram-progress").dataset.tone;
  $("temp-text").textContent = hw.gpu_temp == null ? "–" : `${fmt(hw.gpu_temp)} °C`;
  $("temp-bar").style.width = hw.gpu_temp == null ? "0%" : `${Math.min(100, hw.gpu_temp)}%`;

  // recent requests: rebuilt only when a row comes or goes, so a playing video or speech keeps playing
  const body = $("req-body");
  const sig = `${reqPage}|${reqPer}|${requests.length}|${requests.slice(0, 1).map((r) => `${r.id}${r.time}`)}`;
  if (sig === reqSig) {
    // unchanged
  } else if (!requests.length) {
    reqSig = sig;
    body.innerHTML = `<tr><td colspan="10" class="muted">No requests yet</td></tr>`;
  } else {
    reqSig = sig;
    const badge = {stop: ["", "Done"], length: ["", "Max tokens"], cancel: ["st-badge--queued", "Stopped"],
                   disconnect: ["st-badge--queued", "Closed"], error: ["st-badge--error", "Error"]};
    body.innerHTML = requests.map((r) => {
      const [cls, text] = badge[r.finish] || ["", r.finish || "–"];
      if (r.kind) {
        // a media job: kind, model and what it made across the token columns
        const tm = new Date(r.time * 1000).toLocaleTimeString([], {hour: "2-digit", minute: "2-digit", second: "2-digit"});
        const media = (r.media || []).map((f) => `<span class="req-media" data-name="${esc(f.name)}" data-type="${esc(f.type)}"></span>`).join("");
        return `<tr><td>${esc(tm)}</td><td><span class="st-badge ${cls}">${esc(text)}</span> <span class="st-badge st-badge--reading">${esc(r.kind)}</span></td>
          <td class="req-model" title="${esc(r.model || "")}">${esc(r.model || "–")}${machineBadge(r)}</td>
          <td colspan="6" class="muted req-out">${esc(r.output || "")}${r.steps ? ` · ${r.steps} ${mediaUnit(r.kind)}${r.steps === 1 ? "" : "s"}` : ""}${media ? `<div class="req-medias">${media}</div>` : ""}</td><td class="num">${fmt(r.duration_s, 1)} s</td></tr>`;
      }
      const t = new Date(r.time * 1000).toLocaleTimeString([], {hour: "2-digit", minute: "2-digit", second: "2-digit"});
      const proj = r.projection == null ? "" : ` <span class="st-badge${r.projection ? " st-badge--reading" : ""}" title="experimental speed projection ${r.projection ? "on" : "off"}">${r.projection ? "ESP" : "stock"}</span>`;
      // #588: the VRAM share; the PCIe share (--pcie-frac) beside it when there is one
      const hit = r.hit_rate == null ? "–" : `${(r.hit_rate * 100).toFixed(1)}%` +
        (r.pcie_share ? ` <span class="muted" title="routed experts the GPU read over PCIe (--pcie-frac) or another GPU computed">+${(r.pcie_share * 100).toFixed(1)}% PCIe</span>` : "");
      // Reused tokens are not prefetched again. Match the Monitor's existing Prefill metric.
      const fresh = r.prompt_tokens == null ? null : Math.max(0, r.prompt_tokens - (r.reused || 0));
      const prefillRate = fresh > 0 && r.prompt_ms > 0 ? fresh / (r.prompt_ms / 1000) : null;
      return `<tr><td>${esc(t)}</td><td><span class="st-badge ${cls}">${esc(text)}</span>${proj}</td>
        <td class="req-model" title="${esc(r.model || "")}">${esc(r.model || "–")}${machineBadge(r)}</td><td class="num">${fmt(r.prompt_tokens)}</td>
        <td class="num">${fmt(r.reused)}</td><td class="num">${fmt(r.output_tokens)}</td><td class="num">${fmt(prefillRate)}</td><td class="num">${fmt(r.decode_tok_s, 1)}</td>
        <td class="num">${hit}</td><td class="num">${fmt(r.duration_s, 1)} s</td></tr>`;
    }).join("");
    for (const el of body.querySelectorAll(".req-media")) showReqMedia(el);
  }
  kept = kept == null ? requests.length : kept;
  $("req-clear").hidden = !kept;
  // the pager: the server says which page it sent (a page past the end comes back as the last one)
  if (rp) { reqPage = rp.page; reqPages = rp.pages; }
  $("req-pager").hidden = kept <= 25;
  const first = (reqPage - 1) * reqPer + 1;
  $("req-page-label").textContent = `Page ${reqPage} of ${reqPages} · ${first}–${Math.min(first + reqPer - 1, kept)} of ${kept.toLocaleString()}`;
  for (const b of $("req-pager").querySelectorAll("[data-page]")) {
    b.disabled = (b.dataset.page === "first" || b.dataset.page === "prev") ? reqPage <= 1 : reqPage >= reqPages;
  }
  $("req-totals").textContent = renderTotals(totals);
}

function facts(el, rows) {
  el.innerHTML = rows.filter((r) => r[1] != null && r[1] !== "").map(([k, v, copy]) =>
    `<dt>${esc(k)}</dt><dd>${copy ? `<code>${esc(v)}</code><button class="st-btn st-btn--icon" data-copy="${esc(v)}" aria-label="Copy">${icon("copy")}</button>` : esc(v)}</dd>`).join("");
}
// INFO cvec=project:4-44[:singleL] | add:A-B | 0
function projectionText(c) {
  if (!c || c === "0" || c === 0) return null;
  const [mode, range, single] = String(c).split(":");
  const [a, b] = (range || "").split("-");
  return `${mode === "project" ? "Projection" : "Additive"} control vector on layers ${a}–${b}` +
         `${single ? ` (layer ${single.replace("single", "")}'s direction)` : ""}. Per chat in Sampling. Its package ` +
         "describes the vector as a refusal-direction projection; measure the speed yourself";
}
function renderAbout(eng, hw, st) {
  const kv = {int8: "8-bit", q4_0: "4-bit (Hadamard-rotated)", fp16: "16-bit"}[eng.kv] || eng.kv;
  facts($("facts-engine"), [
    ["Model", eng.model],
    ["Engine", eng.version ? `v${eng.version}` : "built from source"],
    ["Context", eng.max_context ? `${fmt(eng.max_context)} tokens` : null],
    ["KV cache", kv ? `${kv}${eng.kv_resident ? `, streamed: ${fmt(eng.kv_resident)} positions per layer in VRAM, the rest in RAM` : ", all in VRAM"}` : null],
    ["Experts in VRAM", eng.expert_slots ? `${fmt(eng.expert_slots)} (${gb((eng.expert_cache_mib || 0) * 1048576)} GB)` : null],
    ["Speculation", eng.spec ? `MTP drafts up to ${Math.max(0, (eng.mtp_max || eng.spec) - 1)} tokens${eng.lookup ? ", prompt lookup on" : ""}` : null],
    ["Images", eng.images ? "on" : "off"],
    ["Experimental speed projection", projectionText(eng.cvec)],
  ]);
  const base = location.origin;
  facts($("facts-api"), [
    ["OpenAI base URL", `${base}/v1`, true],
    ["Anthropic base URL", base, true],
    ["Responses API (Codex)", `${base}/v1/responses`, true],
    ["Model name", eng.id || eng.model, true],
  ]);
  $("curl-example").textContent = `curl ${base}/v1/chat/completions \\\n  -H "Authorization: Bearer $AM2STRATA_KEY" -H "Content-Type: application/json" \\\n` +
    `  -d '{"model": "${eng.id || eng.model}", "messages": [{"role": "user", "content": "Hello"}]}'`;
  facts($("facts-server"), [
    ["Address", base],
    ["Server", "Prastara (Rust)"],
    ["Model", eng.model ? `${eng.model}${eng.max_context ? ` · ${ctxfmt(eng.max_context)} context` : ""}` : "none loaded (the next request loads the default)"],
    ["API monitor", callsOn ? "on: the API calls tab keeps the last 100 calls in memory" : "off"],
    ["Video", health.video ? "frames cut on the server with ffmpeg; the web app decodes videos itself" : "the web app decodes videos itself; API clients need ffmpeg on the server"],
  ]);
}
document.addEventListener("click", (e) => {
  const b = e.target.closest("[data-copy]");
  if (b) copyText(b.dataset.copy, b);
});
$("req-pager").addEventListener("click", (e) => {
  const b = e.target.closest("[data-page]"); if (!b || b.disabled) return;
  reqPage = {first: 1, prev: reqPage - 1, next: reqPage + 1, last: reqPages}[b.dataset.page];
  $("req-wrap").scrollTop = 0;
  poll();
});
$("req-per").value = String(reqPer);
$("req-per").onchange = () => { reqPer = +$("req-per").value; store.set("req-per", reqPer); reqPage = 1; poll(); };
$("req-clear").addEventListener("click", async () => {
  if (!confirm("Clear the Monitor's request history? The images, videos and speech it kept are deleted too.")) return;
  try {
    const r = await fetch("api/monitor/clear", {method: "POST", headers: headers()});
    if (!r.ok) throw new Error((await r.json().catch(() => ({}))).error?.message || `HTTP ${r.status}`);
    const n = (await r.json()).cleared;
    for (const u of reqMediaUrls.values()) URL.revokeObjectURL(u);
    reqMediaUrls.clear();
    reqSig = "";
    toast("success", "History cleared", `${n} request${n === 1 ? "" : "s"} removed.`);
  } catch (e) {
    toast("error", "Could not clear the history", e.message);
  }
});

// ------------------------------------------------------------------ MCP servers (Settings › Tools)
// The run config's servers and the ones added here (GET/POST/PUT/DELETE api/mcp/servers, kept by the server in
// <data>/mcp-servers.json). The chat offers their tools to the model (opt-in per request, "strata_mcp": true, which
// only this page sends); a change applies at once. Header and environment values come back masked (••••): a change
// that leaves them masked keeps the stored ones.
let mcpInfo = {servers: [], tools: 0}, mcpRetry = null, mcpEditing = null;
const MASK = "••••";
async function loadMcp() {
  try {
    let r = await fetch("api/mcp/servers", {headers: headers()});
    if (r.status === 404) r = await fetch("mcp", {headers: headers()});   // an older server
    if (!r.ok) return;
    mcpInfo = await r.json();
  } catch (e) { return; /* an older server: no MCP */ }
  renderMcp();
}
async function mcpCall(method, path, body) {
  const r = await fetch(`api/mcp/servers${path}`, {method, headers: headers(true), body: body === undefined ? undefined : JSON.stringify(body)});
  const j = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error((j.error && j.error.message) || `HTTP ${r.status}`);
  if (j.mcp) { mcpInfo = j.mcp; renderMcp(); }
  return j;
}
const MCP_STATE = {ready: ["st-badge--generating", "Connected"], starting: ["st-badge--reading", "Starting"],
                   failed: ["st-badge--error", "Failed"], stopped: ["st-badge--queued", "Stopped"], idle: ["", "Waiting"],
                   off: ["st-badge--queued", "Turned off"]};
const shQuote = (a) => (a === "" || /[\s'"\\$`]/.test(a)) ? `'${a.replace(/'/g, `'\\''`)}'` : a;
function mcpCommandLine(c) {
  return [c.command || "", ...(c.args || []).map(String)].map(shQuote).join(" ");
}
function mcpWhat(s) {
  const c = s.config || {};
  return c.url ? c.url : mcpCommandLine(c);
}
function renderMcp() {
  const servers = mcpInfo.servers || [];
  $("mcp-none").hidden = !!servers.length;
  $("mcp-row").hidden = !servers.length;
  const ready = servers.filter((s) => s.status === "ready" || s.status === "stopped");
  $("mcp-sum").textContent = servers.length ? `${fmt(mcpInfo.tools)} tools · ${ready.length} of ${servers.length} servers connected` : "";
  $("mcp-row-sub").textContent = mcpInfo.tools ? `${fmt(mcpInfo.tools)} tools from ${ready.map((s) => s.name).join(", ")}; the model calls them when it decides to`
                                               : "no server is connected yet (see Settings › Tools)";
  $("mcp-list").innerHTML = servers.map((s, i) => {
    const [cls, text] = MCP_STATE[s.status] || ["", s.status];
    const info = s.info && s.info.name ? ` · ${s.info.name}${s.info.version ? ` ${s.info.version}` : ""}` : "";
    const app = s.source === "app";
    const off = s.config && s.config.disabled === true;
    const btns = app ? `<span class="mcp-server__btns">` +
        `<button type="button" class="st-btn st-btn--secondary" data-mcp="edit" data-i="${i}">Edit</button>` +
        `<button type="button" class="st-btn st-btn--secondary" data-mcp="toggle" data-i="${i}">${off ? "Turn on" : "Turn off"}</button>` +
        `<button type="button" class="st-btn st-btn--secondary" data-mcp="remove" data-i="${i}">Remove</button></span>`
      : `<span class="mcp-server__btns muted small">from the run config: change it there</span>`;
    const log = (s.status === "failed" && (s.log || []).length) ? `<pre class="mcp-log">${esc(s.log.join("\n"))}</pre>` : "";
    return `<div class="mcp-server"><div class="mcp-server__head"><span class="st-badge ${cls}">${esc(text)}</span>` +
      `<strong>${esc(s.name)}</strong><span class="muted small">${s.transport === "http" ? "address" : "program"} · ${fmt((s.tools || []).length)} tools${esc(info)}</span>${btns}</div>` +
      `<div class="mcp-server__what">${esc(mcpWhat(s))}</div>` +
      (s.error ? `<div class="msg-error">${esc(s.error)}</div>` : "") + log +
      ((s.tools || []).length ? `<div class="mcp-server__tools">${s.tools.map((t) =>
        `<button type="button" class="chip mcp-tool" data-mcp="tool" data-i="${i}" data-tool="${esc(t.tool)}" aria-pressed="${t.on !== false}" aria-label="${esc(t.tool)}: ${t.on === false ? "off" : "on"}" title="${esc(t.description || "")}${t.on === false ? " (turned off)" : ""}">${esc(t.tool)}</button>`).join("")}</div>` : "") +
      `</div>`;
  }).join("");
  clearTimeout(mcpRetry);                          // a server starting (npx downloads first): look again shortly
  if (servers.some((s) => s.status === "starting" || s.status === "idle")) mcpRetry = setTimeout(loadMcp, 2000);
}

// the form: one server, added or changed
const lines = (t) => t.split("\n").map((l) => l.trim()).filter(Boolean);
function mcpKind(v) {
  for (const b of $("mcp-kind").querySelectorAll("button")) b.setAttribute("aria-checked", String(b.dataset.v === v));
  $("mcp-url-fields").hidden = v !== "url";
  $("mcp-cmd-fields").hidden = v !== "command";
}
$("mcp-kind").addEventListener("click", (e) => { const b = e.target.closest("button"); if (b) mcpKind(b.dataset.v); });
function mcpOpen(server) {
  mcpEditing = server ? server.name : null;
  const c = (server && server.config) || {};
  $("mcp-form-title").textContent = server ? `Change ${server.name}` : "Add a tool server";
  $("mcp-name").value = server ? server.name : "";
  $("mcp-name").disabled = !!server;
  $("mcp-url").value = c.url || "";
  $("mcp-headers").value = Object.entries(c.headers || {}).map(([k, v]) => `${k}: ${v}`).join("\n");
  $("mcp-command").value = c.command || "";
  $("mcp-args").value = (c.args || []).join("\n");
  $("mcp-env").value = Object.entries(c.env || {}).map(([k, v]) => `${k}=${v}`).join("\n");
  $("mcp-cwd").value = c.cwd || "";
  mcpKind(server && !c.url ? "command" : "url");
  $("mcp-test-out").hidden = true;
  $("mcp-paste").hidden = true;
  $("mcp-form").hidden = false;
  $("mcp-name").focus();
}
function mcpCollect() {
  const cmd = $("mcp-kind").querySelector('[aria-checked="true"]').dataset.v === "command";
  const old = mcpEditing && (mcpInfo.servers || []).find((s) => s.name === mcpEditing);
  const cfg = {};
  if (cmd) {
    cfg.command = $("mcp-command").value.trim();
    const args = lines($("mcp-args").value);
    if (args.length) cfg.args = args;
    const env = {};
    for (const l of lines($("mcp-env").value)) { const i = l.indexOf("="); if (i > 0) env[l.slice(0, i).trim()] = l.slice(i + 1); }
    if (Object.keys(env).length) cfg.env = env;
    if ($("mcp-cwd").value.trim()) cfg.cwd = $("mcp-cwd").value.trim();
  } else {
    cfg.url = $("mcp-url").value.trim();
    const h = {};
    for (const l of lines($("mcp-headers").value)) { const i = l.indexOf(":"); if (i > 0) h[l.slice(0, i).trim()] = l.slice(i + 1).trim(); }
    if (Object.keys(h).length) cfg.headers = h;
  }
  if (old && old.config && old.config.disabled) cfg.disabled = true;
  return cfg;
}
function mcpTestShow(t) {
  const out = $("mcp-test-out");
  out.hidden = false;
  out.innerHTML = t.ok
    ? `<span class="st-badge st-badge--generating">Connected</span> ${fmt(t.tools.length)} tools: ${t.tools.map((x) => `<code>${esc(x.tool)}</code>`).join(", ") || "none"}`
    : `<div class="msg-error">${esc(t.error || "it did not start")}</div>` + ((t.log || []).length ? `<pre class="mcp-log">${esc(t.log.join("\n"))}</pre>` : "");
}
$("mcp-add-btn").onclick = () => mcpOpen(null);
$("mcp-cancel-btn").onclick = () => { $("mcp-form").hidden = true; mcpEditing = null; };
$("mcp-test-btn").onclick = async () => {
  const b = $("mcp-test-btn");
  b.disabled = true; b.textContent = "Testing...";
  try { mcpTestShow(await mcpCall("POST", "/test", {...mcpCollect(), name: mcpEditing || undefined})); }
  catch (e) { mcpTestShow({ok: false, error: e.message}); }
  finally { b.disabled = false; b.textContent = "Test"; }
};
$("mcp-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const name = mcpEditing || $("mcp-name").value.trim();
  if (!name) { toast("error", "Give the server a name"); return; }
  const cfg = mcpCollect();
  if (cfg.command !== undefined) {
    if (!cfg.command) { toast("error", "Give the program to run"); return; }
    // a program on this PC: the exact command line, confirmed
    if (!confirm(`This program will run on this PC with your rights:\n\n${mcpCommandLine(cfg)}\n\nSave and start it?`)) return;
  } else if (!cfg.url) { toast("error", "Give the server's address"); return; }
  try {
    if (mcpEditing) await mcpCall("PUT", `/${encodeURIComponent(name)}`, cfg);
    else await mcpCall("POST", "", {name, ...cfg});
    $("mcp-form").hidden = true; mcpEditing = null;
    toast("success", `Saved ${name}`, "It starts now; its tools join the chat when it is connected.");
  } catch (err) { toast("error", "Not saved", err.message, 8000); }
});
$("mcp-list").addEventListener("click", async (e) => {
  const b = e.target.closest("[data-mcp]");
  if (!b) return;
  const s = (mcpInfo.servers || [])[+b.dataset.i];
  if (!s) return;
  try {
    if (b.dataset.mcp === "edit") mcpOpen(s);
    else if (b.dataset.mcp === "toggle") {
      const cfg = {...(s.config || {})};
      if (cfg.disabled) delete cfg.disabled; else cfg.disabled = true;
      await mcpCall("PUT", `/${encodeURIComponent(s.name)}`, cfg);
    } else if (b.dataset.mcp === "remove") {
      if (!confirm(`Remove the tool server "${s.name}"? Its tools leave the chat.`)) return;
      await mcpCall("DELETE", `/${encodeURIComponent(s.name)}`);
      toast("success", `Removed ${s.name}`);
    } else if (b.dataset.mcp === "tool") {
      await mcpCall("POST", `/${encodeURIComponent(s.name)}/tools`, {[b.dataset.tool]: b.getAttribute("aria-pressed") !== "true"});
    }
  } catch (err) { toast("error", "Not changed", err.message, 8000); }
});
// a pasted Claude Desktop / Cursor / VS Code block
$("mcp-paste-btn").onclick = () => { $("mcp-form").hidden = true; $("mcp-paste").hidden = false; $("mcp-paste-text").focus(); };
$("mcp-paste-cancel").onclick = () => { $("mcp-paste").hidden = true; };
$("mcp-import-btn").onclick = async () => {
  let j;
  try { j = JSON.parse($("mcp-paste-text").value); } catch (e) { toast("error", "That is not JSON", e.message); return; }
  const block = j.mcpServers || j.mcp_servers || j.servers || j;
  if (!block || typeof block !== "object" || Array.isArray(block) || !Object.keys(block).length) { toast("error", "No servers in it"); return; }
  const cmds = Object.entries(block).filter(([, c]) => c && !c.url).map(([n, c]) => `${n}: ${mcpCommandLine(c)}`);
  if (cmds.length && !confirm(`These programs will run on this PC with your rights:\n\n${cmds.join("\n")}\n\nImport and start them?`)) return;
  try {
    const r = await mcpCall("POST", "", {mcpServers: block});
    $("mcp-paste").hidden = true; $("mcp-paste-text").value = "";
    toast("success", `Imported ${r.added.length} server${r.added.length === 1 ? "" : "s"}`, r.added.join(", "));
  } catch (err) { toast("error", "Not imported", err.message, 8000); }
};

// ------------------------------------------------------------------ Model settings (GET / POST /config, #564)
// A few documented keys of the run config (strata-<model>.json), for every client, from the next start on.  The
// server lists them, checks every value and keeps every other key of the file as it is.
let cfgKeys = [];
// the run config's keys, in groups
const CFG_GROUPS = [["sampling", "Sampling defaults"], ["thinking", "Thinking"], ["context", "Context and long chats"],
                     ["memory", "Loading and memory"], ["server", "Server"], ["other", "Other"]];
// keys the dedicated "Computer and browser use" section owns, so the Model config list does not show them too
const COMPUTE_KEYS = new Set(["browser.use", "computer.use", "rules.preset", "computer.mode",
                              "computer.apps", "computer.site_allow", "computer.site_block", "computer.download_ask"]);
function cfgGroup(key) {
  if (key.startsWith("sampling.")) return "sampling";
  if (/reasoning|thinking|effort/.test(key)) return "thinking";
  if (/max_tokens|drop_oldest|ctx|context/.test(key)) return "context";
  if (/unload|lazy|vram|kv|expert|silence/.test(key)) return "memory";
  if (/aliases|monitor|switch|browser|host|port|key/.test(key)) return "server";
  return "other";
}
async function loadConfig() {
  let r;
  try { r = await fetch("config", {headers: headers()}); } catch (e) { return; }
  if (!r.ok) { $("cfg-card").hidden = true; return; }       // no run config, an older server, or no key yet
  const c = await r.json();
  cfgKeys = c.keys || [];
  $("cfg-file").textContent = c.file || "";
  const rows = cfgKeys.map((k, i) => {
    const id = `cfg-${i}`, v = k.value;
    let input;
    if (k.kind === "bool" || k.kind === "enum") {
      const opts = k.kind === "bool" ? [["true", "on"], ["false", "off"]] : k.choices.map((x) => [x, x]);
      const cur = v == null ? "" : String(v);
      input = `<select class="st-input" id="${id}"><option value=""${cur === "" ? " selected" : ""}>default</option>` +
        opts.map(([val, text]) => `<option value="${esc(val)}"${cur === val ? " selected" : ""}>${esc(text)}</option>`).join("") + `</select>`;
    } else {
      const text = v == null ? "" : Array.isArray(v) ? v.join(", ") : String(v);
      input = `<input class="st-input" id="${id}" ${k.kind === "number" ? 'type="number" step="any" min="0"' : 'type="text"'} ` +
        `value="${esc(text)}" placeholder="default" autocomplete="off">`;
    }
    if (COMPUTE_KEYS.has(k.key)) return {group: k.group || "other", html: null};
    return {group: cfgGroup(k.key), html: `<div class="cfg-row"><label for="${id}"><span>${esc(k.help)}</span><code>${esc(k.key)}</code></label>${input}</div>`};
  }).filter((r) => r.html !== null).reduce((acc, x) => { (acc[x.group] = acc[x.group] || []).push(x.html); return acc; }, {});
  $("cfg-form").innerHTML = CFG_GROUPS.filter(([g]) => rows[g]).map(([g, title]) =>
    `<fieldset class="cfg-group"><legend>${title}</legend>${rows[g].join("")}</fieldset>`).join("");
  $("cfg-card").hidden = false;
}
function configValue(k, el) {
  const s = el.value.trim();
  if (s === "") return null;
  if (k.kind === "bool") return s === "true";
  if (k.kind === "number") return Number(s);
  return s;                                         // enum, or names (the server splits them at commas)
}
$("cfg-reload").addEventListener("click", async () => {
  await saveConfig();
  const cur = $("model-select").dataset.current;
  if (cur && !$("cfg-msg").dataset.failed) { $("model-select").value = cur; reloadingModel = true; $("model-select").onchange(); }
});
let reloadingModel = false;
$("cfg-save").addEventListener("click", () => saveConfig());
async function saveConfig() {
  delete $("cfg-msg").dataset.failed;
  const set = {};
  cfgKeys.forEach((k, i) => {
    if (COMPUTE_KEYS.has(k.key)) return;   // owned by the dedicated "Computer and browser use" section instead
    const v = configValue(k, $(`cfg-${i}`));
    const old = Array.isArray(k.value) ? k.value.join(", ") : k.value;
    if (JSON.stringify(v) !== JSON.stringify(old ?? null)) set[k.key] = v;
  });
  if (!Object.keys(set).length) { $("cfg-msg").textContent = "Nothing changed."; return; }
  try {
    const r = await fetch("config", {method: "POST", headers: headers(true), body: JSON.stringify({set})});
    const b = await r.json();
    if (!r.ok) throw new Error((b.error || {}).message || `HTTP ${r.status}`);
    $("cfg-msg").textContent = b.changed.length
      ? `Saved (${b.changed.join(", ")}); the earlier file is ${b.file}.bak. Start the model again to use it.` : "Nothing changed.";
    loadConfig();
  } catch (e) {
    $("cfg-msg").textContent = "";
    $("cfg-msg").dataset.failed = "1";
    toast("error", "Not saved", String(e.message || e), 6000);
  }
}

// ------------------------------------------------------------------ Computer and browser use (dedicated Settings section)
// The keys above (COMPUTE_KEYS) are owned by this section; they round-trip through the same GET/POST /config the Model config uses.
const CU_TOGGLES = [["cu-no-password", "no_password_fields"], ["cu-no-payment", "no_payment_fields"],
                    ["cu-no-signin", "no_sign_in"], ["cu-ask-risky", "ask_send_delete_install_buy_publish"]];
let cuBase = {};   // the values as loaded, so Save sends only what changed

function setChecked(el, on) { el.setAttribute("aria-checked", String(!!on)); }
function setRadio(id, value) { for (const b of $(id).children) b.setAttribute("aria-checked", String(b.dataset.v === value)); }
function setList(id, k) { if (k && Array.isArray(k.value)) $(id).value = k.value.join("\n"); else $(id).value = ""; }
function norm(v) { return v === undefined ? "null" : JSON.stringify(v); }

// the section's current state as the /config {"set": {...}} payload it would send (null = unset/default)
function cuValues() {
  const preset = ($("cu-preset").querySelector('[aria-checked="true"]') || {}).dataset.v || "strict";
  const out = {};
  out["browser.use"] = $("cu-browser").getAttribute("aria-checked") === "true" ? true : null;
  out["computer.use"] = $("cu-computer").getAttribute("aria-checked") === "true" ? true : null;
  out["rules.preset"] = preset !== "strict" ? preset : null;
  if (preset === "custom") {
    for (const [id, key] of CU_TOGGLES) out["rules.custom." + key] = $(id).getAttribute("aria-checked") === "true" ? true : null;
  }
  out["computer.mode"] = ($("cu-mode").querySelector('[aria-checked="true"]') || {}).dataset.v || "sandbox";
  const list = (id) => [...$(id).value.split(/[,\n]/).map((s) => s.trim()).filter(Boolean)];
  out["computer.apps"] = list("cu-apps").length ? list("cu-apps") : null;
  out["computer.site_allow"] = list("cu-site-allow").length ? list("cu-site-allow") : null;
  out["computer.site_block"] = list("cu-site-block").length ? list("cu-site-block") : null;
  out["computer.download_ask"] = $("cu-download-ask").getAttribute("aria-checked") === "true" ? true : null;
  return out;
}

async function loadComputerUse() {
  await loadConfig();   // populates cfgKeys first (this also renders the Model config list, harmlessly)
  const find = (key) => cfgKeys.find((k) => k.key === key);

  setChecked($("cu-browser"), !!(find("browser.use") && find("browser.use").value === true));
  setChecked($("cu-computer"), !!(find("computer.use") && find("computer.use").value === true));

  const preset = (find("rules.preset") && find("rules.preset").value) || "strict";
  setRadio("cu-preset", preset);
  $("cu-custom-rules").hidden = preset !== "custom";
  for (const [id, key] of CU_TOGGLES) setChecked($(id), !!(find(`rules.custom.${key}`) && find(`rules.custom.${key}`).value === true));

  setRadio("cu-mode", (find("computer.mode") && find("computer.mode").value) || "sandbox");
  setList("cu-apps", find("computer.apps"));
  setList("cu-site-allow", find("computer.site_allow"));
  setList("cu-site-block", find("computer.site_block"));
  setChecked($("cu-download-ask"), !!(find("computer.download_ask") && find("computer.download_ask").value === true));

  // the desktop controls only apply to driving a computer (a browser needs none of them)
  $("cu-desktop").hidden = !(find("computer.use") && find("computer.use").value === true);

  cuBase = cuValues();
  $("cu-msg").textContent = "";
}

// reveal/hide the custom toggles and the desktop card live; Save only sends what actually changed against cuBase
for (const b of $("cu-preset").children) b.onclick = () => { setRadio("cu-preset", b.dataset.v); $("cu-custom-rules").hidden = b.dataset.v !== "custom"; };
$("cu-computer").onclick = () => { $("cu-desktop").hidden = $("cu-computer").getAttribute("aria-checked") !== "true"; };
for (const [id] of CU_TOGGLES) {
  const el = $(id);
  el.onclick = () => el.setAttribute("aria-checked", String(el.getAttribute("aria-checked") !== "true"));
}
$("cu-save").addEventListener("click", async () => {
  delete $("cu-msg").dataset.failed;
  const now = cuValues();
  const set = {};
  for (const key in now) if (norm(cuBase[key]) !== norm(now[key])) set[key] = now[key];
  if (!Object.keys(set).length) { $("cu-msg").textContent = "Nothing changed."; return; }
  try {
    const r = await fetch("config", {method: "POST", headers: headers(true), body: JSON.stringify({set})});
    const b = await r.json();
    if (!r.ok) throw new Error((b.error || {}).message || `HTTP ${r.status}`);
    cuBase = now;   // the saved state becomes the baseline for the next change
    $("cu-msg").textContent = b.changed.length
      ? `Saved (${b.changed.join(", ")}); the earlier file is ${b.file}.bak. Start the model again to use it.` : "Nothing changed.";
  } catch (e) {
    $("cu-msg").dataset.failed = "1";
    toast("error", "Not saved", String(e.message || e), 6000);
  }
});

// ------------------------------------------------------------------ Markdown (escaped first, then formatted)
function inline(s) {
  const codes = [];
  s = s.replace(/`([^`\n]+)`/g, (_, c) => { codes.push(c); return `\u0000${codes.length - 1}\u0000`; });
  s = esc(s)
    .replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>")
    .replace(/(^|[^*\w])\*([^*\n]+)\*(?![*\w])/g, "$1<em>$2</em>")
    .replace(/\[([^\]\n]+)\]\((https?:\/\/[^)\s]+)\)/g, '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>');
  return s.replace(/\u0000(\d+)\u0000/g, (_, i) => `<code class="inline">${esc(codes[+i])}</code>`);
}
// what the canvas can do with a code block: preview HTML/SVG in a sandboxed frame, run Python on the server
function canvasKind(lang, code) {
  const l = (lang || "").toLowerCase();
  if (["html", "htm", "svg", "xml+svg"].includes(l)) return "html";
  if (!l && /^\s*(<!doctype html|<html|<svg)/i.test(code)) return "html";
  if (["python", "py", "python3"].includes(l)) return "python";
  if (l === "mermaid" || (!l && /^\s*(flowchart|graph|sequenceDiagram|stateDiagram|classDiagram|erDiagram|gantt|mindmap)\b/.test(code))) return "mermaid";
  return null;
}
function codeBlock(lang, code) {
  const kind = canvasKind(lang, code);
  const btn = kind === "html" || kind === "mermaid" ? `<button type="button" class="code-run" data-canvas="${kind}">${icon("eye")}Preview</button>`
            : kind === "python" ? `<button type="button" class="code-run" data-canvas="python" aria-label="Run this Python code" title="Runs on this PC in a sandbox: no network, home folders hidden">${icon("play")}Run</button>` : "";
  return `<div class="st-code"><div class="st-code__head"><span>${esc(lang || "code")}</span><span class="st-code__btns">${btn}` +
    `<button class="st-btn st-btn--icon" data-code-copy aria-label="Copy code">${icon("copy")}</button></span></div>` +
    `<pre><code>${esc(code)}</code></pre></div>`;
}
function blocks(text) {
  const out = [], lines = text.split("\n");
  let para = [], list = null;
  const flushPara = () => { if (para.length) out.push(`<p>${para.map(inline).join("<br>")}</p>`); para = []; };
  const flushList = () => { if (list) out.push(`<${list.tag}>${list.items.map((i) => `<li>${inline(i)}</li>`).join("")}</${list.tag}>`); list = null; };
  for (let i = 0; i < lines.length; i++) {
    const l = lines[i];
    let m;
    if (!l.trim()) { flushPara(); flushList(); continue; }
    if ((m = l.match(/^(#{1,6})\s+(.*)$/))) { flushPara(); flushList(); out.push(`<${m[1].length <= 2 ? "h3" : "h4"}>${inline(m[2])}</${m[1].length <= 2 ? "h3" : "h4"}>`); continue; }
    if (/^\s*([-*_])\s*\1\s*\1[\s\1]*$/.test(l)) { flushPara(); flushList(); out.push("<hr>"); continue; }
    if ((m = l.match(/^>\s?(.*)$/))) { flushPara(); flushList(); out.push(`<blockquote>${inline(m[1])}</blockquote>`); continue; }
    if (/^\s*\|.*\|\s*$/.test(l) && i + 1 < lines.length && /^\s*\|?[\s:-]+\|[\s|:-]*$/.test(lines[i + 1])) {
      flushPara(); flushList();
      const cells = (row) => row.trim().replace(/^\||\|$/g, "").split("|").map((c) => inline(c.trim()));
      let html = `<table><thead><tr>${cells(l).map((c) => `<th>${c}</th>`).join("")}</tr></thead><tbody>`;
      i += 2;
      while (i < lines.length && /^\s*\|.*\|\s*$/.test(lines[i])) html += `<tr>${cells(lines[i++]).map((c) => `<td>${c}</td>`).join("")}</tr>`;
      i--;
      out.push(html + "</tbody></table>");
      continue;
    }
    if ((m = l.match(/^\s*(?:[-*+]|(\d+)[.)])\s+(.*)$/))) {
      flushPara();
      const tag = m[1] ? "ol" : "ul";
      if (!list || list.tag !== tag) { flushList(); list = {tag, items: []}; }
      list.items.push(m[2]);
      continue;
    }
    if (list && /^\s{2,}\S/.test(l)) { list.items[list.items.length - 1] += " " + l.trim(); continue; }
    flushList();
    para.push(l);
  }
  flushPara(); flushList();
  return out.join("");
}
function markdown(text) {
  let html = "", rest = text;
  for (;;) {
    const m = rest.match(/(^|\n)```([^\n`]*)\n/);
    if (!m) { html += blocks(rest); break; }
    html += blocks(rest.slice(0, m.index));
    rest = rest.slice(m.index + m[0].length);
    const end = rest.match(/(^|\n)```[ \t]*(\n|$)/);
    if (!end) { html += codeBlock(m[2].trim(), rest); break; }         // still streaming
    html += codeBlock(m[2].trim(), rest.slice(0, end.index));
    rest = rest.slice(end.index + end[0].length);
  }
  return html;
}

// ------------------------------------------------------------------ Chat
// The sampling shown until the user changes it is the model card's thinking set. Untouched, the page sends NO sampling
// fields: the server picks the card's set for the request's thinking state (thinking 1.0 / 0.95 / 20, not thinking
// 0.7 / 0.8 / 20 with a presence penalty). Before 0.1.45 the page sent 0.6 itself; a stored 0.6 with the other two
// values untouched counts as "not set" too.
// web search and the browser are on by default (the owner: the chat should be able to look things up and browse);
// each can be switched off in the chat's settings, and their queries are said to leave this machine there
const DEFAULTS = {thinking: "high", temperature: 1.0, top_p: 0.95, top_k: 20, max: "", seed: "", show: true, esp: true, mcp: true, flows: true, web: true, browser: true};
const OLD_DEFAULT_TEMPERATURE = 0.6;
function samplingUntouched(s) {
  const t = +s.temperature;
  return (t === DEFAULTS.temperature || t === OLD_DEFAULT_TEMPERATURE) && +s.top_p === DEFAULTS.top_p && +s.top_k === DEFAULTS.top_k;
}
let settings = {...DEFAULTS, ...store.get("sampling", {})};
// settings saved before web and the browser were on by default kept them off without anyone choosing that: once,
// they take the new default (a later switch-off is kept)
if (!store.get("tools-default-v2", false)) {
  settings.web = true; settings.browser = true;
  store.set("tools-default-v2", true);
  store.set("sampling", settings);
}
if (samplingUntouched(settings)) settings.temperature = DEFAULTS.temperature;
// chats: [{id, title, time, model, messages}], the newest first; the one on screen is `current`
let chats = store.get("chats", null);
if (!Array.isArray(chats)) {                          // the one chat of before (the "chat" key) becomes the first
  const old = store.get("chat", []);
  chats = old.length ? [{id: Date.now().toString(36), title: "", time: Date.now(), model: "", messages: old}] : [];
}
let current = store.get("current-chat", chats[0] ? chats[0].id : null);
if (!chats.some((c) => c.id === current)) current = chats[0] ? chats[0].id : null;
let messages = current ? chats.find((c) => c.id === current).messages : [];
let attachments = [];                 // {kind: "image"|"file"|"video"|"pdf", name, url | text | frames}
// each chat's answer in progress: chat id -> {controller, msg, cutoff?}. Several chats answer at once (the server
// queues them, or a cluster answers them in parallel); `busy` is the current chat's
const running = new Map();
let busy = null;                      // the current chat's entry of `running`, or null
const isStreaming = (m) => [...running.values()].some((b) => b.msg === m);
function syncBusy() { busy = running.get(current) || null; setBusy(!!busy); }

// ------------------------------------------------------------------ "/" skills
// Typing "/" at the start of a message lists the server's skills (the Skills tab's list); "/name" before the text
// attaches that skill and is taken off the text when it is sent. A skill attached once stays for the rest of the chat:
// each request carries every skill its user messages named (strata_skills). "/name" with nothing else loads it for
// the next message.
let skillCatalog = null;              // the server's skills, fetched on the first "/"
let pendingSkills = [];               // loaded by a "/name" alone, for the next message
const slashMenu = {open: false, items: [], sel: 0, start: 0};
async function skillList() {
  if (skillCatalog) return skillCatalog;
  try {
    const r = await fetch("api/skills", {headers: headers()});
    if (!r.ok) return [];             // not kept: the next "/" asks again (a key added meanwhile)
    skillCatalog = ((await r.json()).skills || []).map((s) => ({name: s.name, title: s.title || s.name, summary: s.summary || ""}));
  } catch (e) { return []; }
  return skillCatalog;
}
// the leading "/name" tokens of a message, as known skills, and the text after them; an unknown "/word" ends them
function takeSkills(text) {
  const names = [];
  let rest = text;
  for (;;) {
    const m = /^\/([\w-]+)(?:\s+|$)/.exec(rest);
    const s = m && (skillCatalog || []).find((x) => x.name === m[1].toLowerCase());
    if (!s) break;
    if (!names.includes(s.name)) names.push(s.name);
    rest = rest.slice(m[0].length);
  }
  return {names, rest: rest.trim()};
}
// every skill this chat's user messages attached, up to the answer asked for now (as apiMessages)
function chatSkills() {
  const end = busy && busy.cutoff != null ? busy.cutoff + 1 : messages.length;
  const out = [];
  for (let k = 0; k < end; k++) for (const s of messages[k].skills || []) if (!out.includes(s)) out.push(s);
  return out;
}
function renderSkillChips() {
  const box = $("skill-chips");
  if (!box) return;
  const inChat = chatSkills().filter((s) => !pendingSkills.includes(s));
  box.innerHTML = "";
  box.hidden = !inChat.length && !pendingSkills.length;
  for (const s of inChat) {
    const c = document.createElement("span");
    c.className = "chip chip--skill";
    c.title = "Attached earlier in this chat: every answer here follows it";
    c.textContent = `/${s}`;
    box.appendChild(c);
  }
  for (const s of pendingSkills) {
    const c = document.createElement("span");
    c.className = "chip chip--skill chip--pending";
    c.title = "Loaded for your next message";
    c.append(`/${s}`);
    const x = document.createElement("button");
    x.type = "button"; x.className = "st-btn st-btn--icon"; x.setAttribute("aria-label", `Remove the ${s} skill`);
    x.innerHTML = icon("close", "st-icon st-icon--sm");
    x.onclick = () => { pendingSkills = pendingSkills.filter((n) => n !== s); renderSkillChips(); $("input").focus(); };
    c.appendChild(x);
    box.appendChild(c);
  }
}
// the "/word" being typed: only "/name " tokens may come before it, and the caret is at its end
function slashToken() {
  const t = $("input");
  if (t.selectionStart !== t.selectionEnd) return null;
  const m = /^(\s*(?:\/[\w-]+\s+)*)\/([\w-]*)$/.exec(t.value.slice(0, t.selectionStart));
  return m ? {start: m[1].length, query: m[2].toLowerCase()} : null;
}
function closeSlash() {
  slashMenu.open = false;
  $("slash-menu").hidden = true;
  $("input").removeAttribute("aria-activedescendant");
  $("input").setAttribute("aria-expanded", "false");
}
function drawSlashMenu() {
  const box = $("slash-menu");
  if (!slashMenu.items.length) {
    box.innerHTML = `<div class="slash-empty">No skill matches. The Skills tab lists them all.</div>`;
    $("input").removeAttribute("aria-activedescendant");
  } else {
    box.innerHTML = slashMenu.items.map((s, k) => `<div class="slash-item" role="option" id="slash-${k}" data-k="${k}" aria-selected="${k === slashMenu.sel}">` +
      `<b>/${esc(s.name)}</b><small>${esc(s.summary)}</small></div>`).join("");
    for (const d of box.querySelectorAll(".slash-item")) {
      d.onmousedown = (e) => { e.preventDefault(); pickSlash(+d.dataset.k); };   // keeps the textarea's focus
    }
    $("input").setAttribute("aria-activedescendant", `slash-${slashMenu.sel}`);
    const on = box.querySelector('[aria-selected="true"]');
    if (on) on.scrollIntoView({block: "nearest"});
  }
  box.hidden = false;
  slashMenu.open = true;
  $("input").setAttribute("aria-expanded", "true");
}
async function updateSlash() {
  const tok = slashToken();
  if (!tok) { closeSlash(); return; }
  const list = await skillList();
  const now = slashToken();
  if (!now || now.query !== tok.query) return;           // typed on while the list was fetched
  if (!list.length) { closeSlash(); return; }
  const q = tok.query;
  const hit = (s) => !q || s.name.includes(q) || s.title.toLowerCase().includes(q);
  slashMenu.items = list.filter(hit).sort((a, b) => Number(b.name.startsWith(q)) - Number(a.name.startsWith(q)));
  slashMenu.sel = 0;
  slashMenu.start = tok.start;
  drawSlashMenu();
}
function pickSlash(k) {
  const s = slashMenu.items[k];
  if (!s) return;
  const t = $("input"), c = t.selectionStart;
  const after = t.value.slice(c).replace(/^[\w-]*\s*/, "");   // the rest of a word the caret was inside
  const head = t.value.slice(0, slashMenu.start) + `/${s.name} `;
  t.value = head + after;
  t.selectionStart = t.selectionEnd = head.length;
  closeSlash();
  autosize();
  t.focus();
}
// the menu's keys; true when the key was the menu's
function slashKey(e) {
  if (!slashMenu.open) return false;
  const n = slashMenu.items.length;
  if ((e.key === "ArrowDown" || e.key === "ArrowUp") && n) {
    e.preventDefault();
    slashMenu.sel = (slashMenu.sel + (e.key === "ArrowDown" ? 1 : n - 1)) % n;
    drawSlashMenu();
    return true;
  }
  if (((e.key === "Enter" && !e.shiftKey && !e.isComposing) || e.key === "Tab") && n) { e.preventDefault(); pickSlash(slashMenu.sel); return true; }
  if (e.key === "Escape") { e.preventDefault(); closeSlash(); return true; }
  return false;
}
// a chat is actively driving the computer or browser; the floating pill offers to stop it (reuses busy's controller)
let usingComputer = false, usingBrowser = false;
function updateUsePill() {
  const kind = usingComputer ? "computer" : usingBrowser ? "browser" : null;
  if (!kind) { $("use-pill").hidden = true; return; }
  $("use-pill-label").textContent = `Using the ${kind}`;
  $("use-pill").hidden = false;
}
function clearUsing() { usingComputer = usingBrowser = false; updateUsePill(); }
// a browser_ or computer_ tool has just run in this answer - the pill shows which one it is doing
function trackUsing(name) {
  if (!name) return;
  if (name.startsWith("computer_")) usingComputer = true;
  else if (name.startsWith("browser_")) usingBrowser = true;
  if (usingComputer || usingBrowser) updateUsePill();
}

// the browser's screenshots are not kept with the chat (each is ~100 KB; the page's storage holds a few MB)
const noShots = (tools) => tools && tools.map((t) => (t.image ? {...t, image: undefined} : t));
const slim = (list) => list.map((m) => ({...m, images: (m.images || []).map((i) => ({name: i.name})),
                                           files: (m.files || []).map((f) => ({name: f.name})),
                                           media: (m.media || []).map((x) => ({kind: x.kind, name: x.name})),
                                           tools: noShots(m.tools),
                                           swipes: m.swipes && m.swipes.map((v) => ({...v, tools: noShots(v.tools)}))}));
function chatTitle(list) {
  const first = list.find((m) => m.role === "user");
  if (!first) return "New chat";
  const t = (first.text || "").replace(/\s+/g, " ").trim();
  return t ? (t.length > 48 ? t.slice(0, 46) + "…" : t) : ((first.media || [])[0] || (first.images || [])[0] || (first.files || [])[0] || {name: "Attachment"}).name;
}
function saveChat() {
  if (messages.length) {
    let c = chats.find((x) => x.id === current);
    if (!c) { c = {id: Date.now().toString(36) + Math.random().toString(36).slice(2, 6), model: health.model}; chats.unshift(c); current = c.id; }
    c.messages = messages; c.title = chatTitle(messages); c.time = Date.now(); c.model = c.model || health.model;
  }
  store.set("chats", chats.slice(0, 200).map((c) => ({...c, messages: slim(c.messages)})));
  store.set("current-chat", current);
  renderChatList();
}
// Vani Talk's way into the chat on screen: the history it continues, and its turns added as messages
window.chatBridge = {
  history(max = 20) {
    return messages.filter((m) => (m.role === "user" || m.role === "assistant") && (m.text || "").trim())
      .slice(-max).map((m) => ({role: m.role, content: m.text}));
  },
  append(role, text, extra = {}) {
    messages.push({role, text, time: Date.now(), ...extra});
    saveChat();
    renderChat();
  },
};
function newChat() {
  messages = []; current = null; attachments = []; pendingSkills = []; renderAttachments();
  store.set("current-chat", null);
  syncBusy(); clearUsing();
  renderChat(); renderChatList(); openChats(false);
  return true;
}
function openChat(id) {
  const c = chats.find((x) => x.id === id);
  if (!c) return;
  current = id; messages = c.messages; pendingSkills = []; store.set("current-chat", id);
  syncBusy();
  renderChat(); renderChatList(); openChats(false);
}
function deleteChat(id) {
  const i = chats.findIndex((x) => x.id === id);
  if (i < 0) return;
  if (running.has(id)) { toast("warn", "Still writing", "Stop this chat's answer first."); return; }
  const [gone] = chats.splice(i, 1);
  if (id === current) { messages = []; current = null; renderChat(); }
  store.set("chats", chats.map((c) => ({...c, messages: slim(c.messages)})));
  renderChatList();
  toast("info", "Chat deleted", gone.title || "", 6000, {label: "Undo", run: () => { chats.splice(i, 0, gone); saveChat(); }});
}
// a chat with something running (its answer streaming or waiting in the queue, or a media job it started) gets a
// blinking dot in the list, so work going on in another chat is visible from here
function chatLive(c) {
  const b = running.get(c.id);
  if (b) return b.msg.waitingMeta ? "waiting in the queue" : "answering";
  for (const m of c.messages) for (const t of m.tools || []) {
    const j = t.job && jobs[t.job.id];
    if (j && !["done", "error", "gone"].includes(j.state)) return j.state === "running" ? "making media" : "media job waiting";
  }
  return "";
}
const chatLiveDot = (c) => { const w = chatLive(c); return w ? `<span class="chat-live" title="${esc(w)}" aria-label="${esc(w)}"></span>` : ""; };
let liveSig = "";
function updateLiveDots() {   // re-renders the list only when a chat's running state changed
  const sig = chats.map((c) => chatLive(c)).join("|");
  if (sig !== liveSig) { liveSig = sig; renderChatList(); }
}
function renderChatList() {
  const q = ($("chat-search").value || "").toLowerCase();
  const list = chats.filter((c) => !q || (c.title || "").toLowerCase().includes(q) ||
                                   c.messages.some((m) => (m.text || "").toLowerCase().includes(q)));
  const day = (t) => { const d = new Date(t), now = new Date(); const diff = Math.floor((new Date(now.toDateString()) - new Date(d.toDateString())) / 864e5);
                       return diff <= 0 ? "Today" : diff === 1 ? "Yesterday" : diff < 7 ? "This week" : "Older"; };
  let group = null, html = "";
  for (const c of list) {
    const g = day(c.time);
    if (g !== group) { html += `<div class="chat-group">${g}</div>`; group = g; }
    const n = c.messages.filter((m) => m.role === "user").length;
    html += `<div class="chat-item" aria-current="${c.id === current}"><button type="button" data-chat="${esc(c.id)}"><b>${chatLiveDot(c)}${esc(c.title || "New chat")}</b>` +
      `<span>${esc(c.model || "")}${c.model ? " · " : ""}${n} message${n === 1 ? "" : "s"}</span></button>` +
      `<button type="button" class="st-btn st-btn--icon" data-del="${esc(c.id)}" aria-label="Delete this chat">${icon("trash")}</button></div>`;
  }
  $("chat-list").innerHTML = html || `<p class="muted small">${q ? "No chat matches." : "No chats yet."}</p>`;
}
$("chat-list").addEventListener("click", (e) => {
  const d = e.target.closest("[data-del]"); if (d) { deleteChat(d.dataset.del); return; }
  const c = e.target.closest("[data-chat]"); if (c) openChat(c.dataset.chat);
});
$("chat-search").addEventListener("input", renderChatList);
function openChats(open) { $("chats").dataset.open = String(open); $("menu-btn").setAttribute("aria-expanded", String(open)); }
$("menu-btn").onclick = () => { if (tab !== "chat") showTab("chat"); openChats($("chats").dataset.open !== "true"); };
for (const b of $("starters").children) b.onclick = () => { $("input").value = b.dataset.q; autosize(); $("input").focus();
  if (/picture|PDF|video|file/.test(b.dataset.q)) $("file").click(); };
function timeStr(t) { return new Date(t).toLocaleTimeString([], {hour: "2-digit", minute: "2-digit"}); }

function msgEl(m, i) {
  const el = document.createElement("div");
  el.className = `st-msg st-msg--${m.role}`;
  el.dataset.i = i;
  if (m.role === "user") {
    if (m.skills && m.skills.length) {          // the "/name" skills this message attached
      const wrap = document.createElement("div");
      wrap.className = "msg-skills";
      for (const s of m.skills) {
        const c = document.createElement("span");
        c.className = "chip chip--skill";
        c.title = "A skill this message attached; it stays for the rest of the chat";
        c.textContent = `/${s}`;
        wrap.appendChild(c);
      }
      el.appendChild(wrap);
    }
    if (m.files && m.files.length) {
      const wrap = document.createElement("div");
      wrap.className = "msg-images";
      for (const f of m.files) {
        const c = document.createElement("span");
        c.className = "chip";
        c.innerHTML = icon("attach", "st-icon st-icon--sm");
        c.append(f.name);
        wrap.appendChild(c);
      }
      el.appendChild(wrap);
    }
    if (m.media && m.media.length) {
      const wrap = document.createElement("div");
      wrap.className = "msg-images";
      for (const x of m.media) {
        if (x.kind === "video" && x.frames) {        // the frames the model reads, in order
          const box = document.createElement("div");
          box.className = "msg-media";
          box.innerHTML = `<span><b></b> · ${x.duration.toFixed(1)} s · ${x.frames.length} frames sent in order</span><div class="frame-strip"></div>`;
          box.querySelector("b").textContent = x.name;
          for (const u of x.frames.filter((_, k) => k % 2 === 0)) { const im = document.createElement("img"); im.src = u; im.alt = ""; box.lastChild.appendChild(im); }
          wrap.appendChild(box);
          continue;
        }
        const c = document.createElement("span");
        c.className = "chip";
        c.innerHTML = icon(x.kind === "video" ? "image" : "attach", "st-icon st-icon--sm");
        c.append(x.kind === "pdf" ? `${x.name} · read as text and page pictures` : x.name);
        wrap.appendChild(c);
      }
      el.appendChild(wrap);
    }
    if (m.images && m.images.length) {
      const wrap = document.createElement("div");
      wrap.className = "msg-images";
      for (const im of m.images) {
        if (im.url) { const img = document.createElement("img"); img.src = im.url; img.alt = im.name || "image"; wrap.appendChild(img); }
        else { const c = document.createElement("span"); c.className = "chip"; c.innerHTML = icon("image", "st-icon st-icon--sm"); c.append(im.name || "image"); wrap.appendChild(c); }
      }
      el.appendChild(wrap);
    }
    const b = document.createElement("div");
    b.className = "st-bubble";
    b.textContent = m.text;
    el.appendChild(b);
    const meta = document.createElement("div");
    meta.className = "st-msg__meta";
    meta.textContent = `You · ${timeStr(m.time)}`;
    el.appendChild(meta);
  } else {
    el.innerHTML = `<details class="st-collapse think" hidden><summary>${icon("thinking", "st-icon st-icon--sm")}<span class="think-title"></span>` +
      `${icon("chevron", "st-icon st-icon--sm st-chev")}</summary><div class="st-collapse__body thinking"></div></details>` +
      `<div class="st-bubble"></div><div class="st-msg__meta"><span class="meta-text"></span>` +
      `<button class="st-btn st-btn--icon" data-msg-copy aria-label="Copy the answer" title="Copy">${icon("copy")}</button>` +
      `<button class="st-btn st-btn--icon" data-msg-speak aria-label="Read aloud" title="Read aloud" hidden>${icon("volume")}</button>` +
      `<button class="st-btn st-btn--icon" data-msg-regen aria-label="Regenerate" title="Regenerate">↻</button>` +
      `<button class="st-btn st-btn--icon" data-msg-prev aria-label="Previous variant" title="Previous variant">‹</button>` +
      `<span class="swipe-count" data-swipe-count></span>` +
      `<button class="st-btn st-btn--icon" data-msg-next aria-label="Next variant" title="Next variant">›</button></div>`;
    updateAssistant(el, m, false);
  }
  return el;
}
// One MCP tool call in the answer: a compact block (name, state, a one-line preview) that opens to the arguments and
// the result as the model read it.  Its body is built only while open: a result can be 20,000 characters.
const TOOL_STATE = {writing: ["st-badge--reading", "Writing"], running: ["st-badge--generating", "Running"], done: ["", "Done"],
                    error: ["st-badge--error", "Error"], skipped: ["st-badge--queued", "Not run"]};
function toolHtml(t, k) {
  const [cls, label] = TOOL_STATE[t.state] || ["", t.state];
  const args = t.arguments == null ? "" : JSON.stringify(t.arguments, null, 2);
  const preview = t.result != null ? t.result : args.replace(/\s+/g, " ");
  let body = "";
  if (t.open) {
    body = `<div class="tool-call__label">Arguments</div><pre class="tool-call__pre">${esc(args || "(being written)")}</pre>`;
    if (t.result != null) {
      body += `<div class="tool-call__label">${t.ok ? "Result" : "Error"}${t.chars ? ` · ${fmt(t.chars)} characters` : ""}` +
              `${t.truncated ? ", cut for the model" : ""}</div><pre class="tool-call__pre">${esc(t.result)}</pre>`;
    }
  }
  return `<details class="st-collapse tool-call" data-tool="${k}" data-state="${esc(t.state)}"${t.open ? " open" : ""}>` +
    `<summary>${icon("tool", "st-icon st-icon--sm")}<span class="tool-call__name" title="${esc(t.name || "")}">${esc(t.tool || t.name || "tool")}</span>` +
    (t.server ? `<span class="muted small">${esc(t.server)}</span>` : "") +
    `<span class="tool-call__preview muted">${esc(preview.slice(0, 200))}</span>` +
    `<span class="st-badge ${cls}">${esc(label)}</span>${t.ms != null && t.state !== "skipped" ? `<span class="muted small">${fmt(t.ms / 1000, 1)} s</span>` : ""}` +
    `${icon("chevron", "st-icon st-icon--sm st-chev")}</summary><div class="st-collapse__body">${body}</div></details>` +
    (t.job ? `<div class="media-job" data-job="${esc(t.job.id)}">${jobCardHtml(t.job.id)}</div>` : "") +
    (t.approve ? `<div class="tool-approve" data-approve="${esc(t.id)}"><span>${icon("warning", "st-icon st-icon--sm")} The browser wants to <b>${esc(t.approve.what)}</b>.</span>` +
      (t.approve.answered == null ? `<button class="st-btn st-btn--primary" data-approve-ok="1">Allow</button><button class="st-btn st-btn--secondary" data-approve-ok="0">Deny</button>`
        : `<span class="muted small">${t.approve.answered === true ? "Allowed" : t.approve.answered === false ? "Denied" : "Answered"}</span>`) + `</div>` : "") +
    (t.image ? `<img class="tool-shot" src="${esc(t.image)}" alt="The browser's screenshot after ${esc(t.name || "")}">` : "") +
    (t.sources && t.sources.length ? `<div class="tool-sources">${t.sources.slice(0, 10).map((u, i) =>
      `<a href="${esc(u.url)}" target="_blank" rel="noopener noreferrer" title="${esc(u.url)}">[${i + 1}] ${esc(u.title || u.url.replace(/^https?:\/\/([^/]+).*$/, "$1"))}</a>`).join("")}</div>` : "");
}
// Media jobs a chat's tools queued: polled until done, the file fetched with the key and shown from a blob URL.
const jobs = {};                       // id -> {state, position, ahead, step, steps, error, mime, url, kind, model}
function jobCardHtml(id) {
  const j = jobs[id];
  if (!j) return `<span class="muted small">Media job ${esc(id)}…</span>`;
  const what = {image: "Image", video: "Video", tts: "Speech", song: "Song", music: "Music", production: "Production"}[j.kind] || "Media";
  if (j.state === "done" && j.url) {
    const u = esc(j.url);
    const el = j.mime.startsWith("video/") ? `<video src="${u}" controls loop playsinline></video>`
      : j.mime.startsWith("audio/") ? `<audio src="${u}" controls></audio>` : `<img src="${u}" alt="${esc(j.prompt || what)}">`;
    const ext = {"image/png": "png", "video/mp4": "mp4", "image/gif": "gif", "image/apng": "png", "audio/wav": "wav"}[j.mime] || "bin";
    const chapters = (j.meta && j.meta.chapters || []).map((c) => `<li><span class="muted">${fmtClock(c.start_s)}</span> ${esc(c.title)}</li>`).join("");
    return el + `<div class="media-job__bar muted small"><span>${esc(what)} · ${esc(j.model)}${j.seconds ? ` · ${fmt(j.seconds, 1)} s` : ""}</span>` +
      `<a href="${u}" download="${esc(id)}.${ext}">Save</a></div>` + (chapters ? `<ol class="media-job__chapters small">${chapters}</ol>` : "") + jobLogHtml(j, true);
  }
  // gone from the server (made before it kept jobs, or past the newest it keeps): made again from the same call
  if (j.state === "gone") return `<div class="media-job__gone"><span class="muted small">This ${esc(what.toLowerCase())} is no longer on the server.</span>` +
    (j.tool && j.tool.name ? `<button type="button" class="st-btn st-btn--secondary" data-redo="${esc(id)}">Make it again</button>` : "") + `</div>`;
  if (j.state === "error") return `<div class="msg-error">${esc(what)} job failed: ${esc(j.error || "unknown error")}</div>` +
    (j.tool && j.tool.name ? `<button type="button" class="st-btn st-btn--secondary" data-redo="${esc(id)}">Try again</button>` : "");
  const where = j.kind === "production" && j.meta && j.meta.part ? `part ${j.meta.part} of ${j.meta.parts}${j.meta.now ? ` (${j.meta.now})` : ""}`
    : j.state === "running" ? (j.stages ? `clip ${j.stage} of ${j.stages}` : j.steps ? `step ${j.step} of ${j.steps}` : "running")
      + (j.elapsed_s ? ` · ${fmtClock(j.elapsed_s)}` : "")
    : j.ahead != null ? `waiting: ${j.ahead === 0 ? "next" : j.ahead + " ahead"}` : "queued";
  return `<span class="muted small"><span class="cursor"></span> ${esc(what)} (${esc(j.model || "")}): ${esc(where)}</span>` + jobLogHtml(j, false);
}
// a long job's stages as they clear (clip k of n, its scene), kept under the finished file too (folded)
function jobLogHtml(j, done) {
  const log = j.log || [];
  if (!log.length) return "";
  const items = log.map((l) => `<li>${esc(l)}</li>`).join("");
  return done ? `<details class="media-job__log small"><summary>${log.length} stage${log.length === 1 ? "" : "s"}</summary><ol>${items}</ol></details>`
              : `<ol class="media-job__log small">${items}</ol>`;
}
// "Make it again": the same tool call queued as a new job; the chat's tool call now points to it (kept with the chat)
document.addEventListener("click", async (e) => {
  const b = e.target.closest("[data-redo]");
  if (!b) return;
  const old = b.dataset.redo, j = jobs[old];
  if (!j || !j.tool) return;
  b.disabled = true;
  try {
    const r = await api("api/jobs", {method: "POST", headers: headers(true), body: JSON.stringify({tool: j.tool.name, arguments: j.tool.arguments})});
    const nj = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error((nj.error && nj.error.message) || `HTTP ${r.status}`);
    if (j.call) j.call.job = nj;
    document.querySelectorAll(`.media-job[data-job="${CSS.escape(old)}"]`).forEach((el) => { el.dataset.job = nj.id; });
    saveChat();
    watchJob(nj.id, j.call);
    paintJob(nj.id);
  } catch (err) { b.disabled = false; toast("error", "Not queued", err.message, 6000); }
});
const fmtClock = (t) => { t = Math.round(+t || 0); return `${Math.floor(t / 60)}:${String(t % 60).padStart(2, "0")}`; };
function paintJob(id) {
  updateLiveDots();
  document.querySelectorAll(`.media-job[data-job="${CSS.escape(id)}"]`).forEach((e) => { e.innerHTML = jobCardHtml(id); });
}
async function watchJob(id, t) {
  if (t && t.name) jobs[id] = Object.assign(jobs[id] || {}, {tool: {name: t.name, arguments: t.arguments || {}}, call: t});
  if (jobs[id] && (jobs[id].watching || jobs[id].state === "done" || jobs[id].state === "error" || jobs[id].state === "gone")) return;
  jobs[id] = Object.assign(jobs[id] || {}, {watching: true});
  try {
    for (;;) {
      const r = await api(`api/jobs/${encodeURIComponent(id)}`, {headers: headers()});
      if (r.status === 404) { Object.assign(jobs[id], {state: "gone"}); break; }
      if (r.ok) {
        const j = await r.json();
        Object.assign(jobs[id], j);
        if (j.state === "done") {
          const c = await fetch(j.url.replace(/^\//, ""), {headers: headers()});
          if (c.ok) jobs[id].url = URL.createObjectURL(await c.blob());
          else Object.assign(jobs[id], {state: "error", error: `HTTP ${c.status}`});
          break;
        }
        if (j.state === "error") break;
      }
      paintJob(id);
      await new Promise((ok) => setTimeout(ok, 1500));
    }
  } catch (e) { Object.assign(jobs[id], {state: "error", error: e.message}); }
  jobs[id].watching = false;
  paintJob(id);
}
// the answer's text with the tool blocks where the model called them
function answerHtml(m) {
  if (!m.tools || !m.tools.length) return markdown(m.text || "");
  let html = "", pos = 0;
  m.tools.forEach((t, k) => {
    const at = Math.min(Math.max(t.at || 0, pos), m.text.length);
    if (at > pos) html += markdown(m.text.slice(pos, at));
    pos = at;
    html += toolHtml(t, k);
  });
  return html + markdown(m.text.slice(pos));
}
// a tool event from the stream (the `strata_mcp` field of a chunk)
function onTool(m, x) {
  if (x.event === "limit") { m.limit = x.max_rounds; return; }
  if (x.event === "compacted") { m.compacted = (m.compacted || 0) + (x.results || 0); return; }
  m.tools = m.tools || [];
  let t = m.tools.find((y) => y.id === x.id);
  if (!t) { t = {id: x.id, name: x.name, at: m.text.length, rat: m.reasoning.length, state: "writing"}; m.tools.push(t); }
  if (x.event === "approve") { t.approve = {what: x.what, answered: null}; t.state = "running"; trackUsing(t.name); return; }
  if (x.event === "call") {
    Object.assign(t, {name: x.name, server: x.server, tool: x.tool, arguments: x.arguments, round: x.round, state: "running"});
    trackUsing(x.name);
  } else if (x.event === "result") {
    Object.assign(t, {result: x.text, ok: x.ok, chars: x.chars, truncated: x.truncated, ms: x.ms,
                      state: x.skipped ? "skipped" : x.ok ? "done" : "error"});
    // a job this answer just queued: watched fresh (never a state the page kept for an older job of the same id)
    if (x.job) { delete jobs[x.job.id]; t.job = x.job; watchJob(x.job.id, t); }
    if (Array.isArray(x.sources)) t.sources = x.sources.filter((u) => /^https?:\/\//.test(u.url || ""));
    if (typeof x.image === "string" && x.image.startsWith("data:image/jpeg;base64,")) t.image = x.image;   // the browser's screenshot
    if (t.approve && t.approve.answered == null) t.approve.answered = "ended";
  }
}
function updateAssistant(el, m, streaming) {
  if (!el || !el.isConnected) {
    // a stream whose chat was closed and opened again paints the new element; an element not yet in the page
    // (msgEl builds it before renderChat adds it) or another chat's answer is still painted, off screen
    const i = messages.indexOf(m), live = i >= 0 && $("chat").querySelector(`.st-msg[data-i="${i}"]`);
    if (live) el = live;
    if (!el) return;
  }
  const det = el.querySelector("details.think");
  if (m.reasoning) {
    det.hidden = false;
    const thinkingNow = streaming && !m.text;
    el.querySelector(".think-title").textContent = thinkingNow ? "Thinking…" :
      m.thinkSecs != null ? `Thought for ${fmt(m.thinkSecs, 1)} s` : "Thoughts";
    const body = el.querySelector(".thinking");
    if (det.open || thinkingNow) body.textContent = m.reasoning;
    else body.dataset.pending = "1";
    // open while it streams (if wanted), closed once the answer starts - unless the user toggled it themselves
    if (thinkingNow && settings.show && !det.dataset.touched && !det.open) { det._auto = true; det.open = true; }
    if (!thinkingNow && det.open && !det.dataset.touched) { det._auto = true; det.open = false; }
  }
  const bubble = el.querySelector(".st-bubble");
  if (m.error) {
    bubble.innerHTML = `<div class="msg-error"></div>`;
    bubble.firstChild.textContent = m.error;
  } else if (!m.text && streaming && !(m.tools && m.tools.length)) {
    bubble.innerHTML = m.reasoning ? `<span class="muted cursor">Writing</span>` : `<span class="cursor"></span>`;
  } else {
    bubble.innerHTML = answerHtml(m) + (m.dropped && !streaming ? `<div class="msg-error msg-dropped"><span></span> ` +
      `<button type="button" class="st-btn st-btn--secondary" data-msg-retry>Retry</button></div>` : "");
    if (m.dropped && !streaming) bubble.querySelector(".msg-dropped span").textContent = m.dropped;
    if (streaming) bubble.classList.add("cursor"); else bubble.classList.remove("cursor");
  }
  el.querySelector(".meta-text").textContent = m.meta || (streaming ? "" : m.stopped ? "Stopped" : "");
  el.querySelector("[data-msg-copy]").hidden = streaming || !m.text;
  const sp = el.querySelector("[data-msg-speak]");
  if (sp) sp.hidden = streaming || !m.text || !(media.models || []).some((x) => x.kind === "audio" && x.task === "tts" && x.downloaded);
  // variants (PolyStrata PR 74): regenerate off while anything streams; the arrows when there is more than one
  const n = Array.isArray(m.swipes) ? m.swipes.length : 1, idx = m.swipeIndex || 0;
  const rg = el.querySelector("[data-msg-regen]"), pv = el.querySelector("[data-msg-prev]");
  const nx = el.querySelector("[data-msg-next]"), cnt = el.querySelector("[data-swipe-count]");
  if (rg) rg.disabled = streaming || !!busy;
  for (const b of [pv, nx, cnt]) if (b) b.hidden = streaming || n < 2;
  if (cnt) cnt.textContent = n > 1 ? `${idx + 1}/${n}` : "";
}
function renderChat() {
  renderSkillChips();
  const chat = $("chat");
  chat.querySelectorAll(".st-msg").forEach((e) => e.remove());
  $("chat-empty").hidden = messages.length > 0;
  messages.forEach((m, i) => chat.appendChild(msgEl(m, i)));
  for (const m of messages) for (const t of m.tools || []) if (t.job) watchJob(t.job.id, t);
  scrollDown(true);
}
function nearBottom() { const s = $("chat-scroll"); return s.scrollHeight - s.scrollTop - s.clientHeight < 120; }
function scrollDown(force) { const s = $("chat-scroll"); if (force || nearBottom()) s.scrollTop = s.scrollHeight; }

// a browser step that waits for the user's yes (a password, a form sent)
$("chat").addEventListener("click", async (e) => {
  const b = e.target.closest("[data-approve-ok]"); if (!b) return;
  const box = b.closest("[data-approve]"), id = box.dataset.approve, ok = b.dataset.approveOk === "1";
  const el = b.closest(".st-msg"), m = messages[+el.dataset.i];
  const t = m && (m.tools || []).find((x) => x.id === id);
  try {
    const r = await api("api/tools/approve", {method: "POST", headers: headers(true), body: JSON.stringify({id, ok})});
    if (!r.ok) throw new Error(((await r.json()).error || {}).message || `HTTP ${r.status}`);
    if (t) t.approve.answered = ok;
  } catch (err) { toast("error", "Not answered", String(err.message || err), 6000); if (t) t.approve.answered = "ended"; }
  if (t && m) updateAssistant(el, m, isStreaming(m));
});
$("chat").addEventListener("click", (e) => {
  const cv = e.target.closest("[data-canvas]");
  if (cv) { openCanvas(cv.dataset.canvas, cv.closest(".st-code").querySelector("pre").textContent); return; }
  const cc = e.target.closest("[data-code-copy]");
  if (cc) { copyText(cc.closest(".st-code").querySelector("pre").textContent, cc); return; }
  const mc = e.target.closest("[data-msg-copy]");
  if (mc) { const i = +mc.closest(".st-msg").dataset.i; copyText(messages[i].text, mc); return; }
  const rg = e.target.closest("[data-msg-regen], [data-msg-retry]");
  if (rg) { regenerateMessage(+rg.closest(".st-msg").dataset.i); return; }
  const sk = e.target.closest("[data-msg-speak]");
  if (sk) { readAloud(+sk.closest(".st-msg").dataset.i, sk); return; }
  const pv = e.target.closest("[data-msg-prev]");
  if (pv) { swipeGo(+pv.closest(".st-msg").dataset.i, -1); return; }
  const nx = e.target.closest("[data-msg-next]");
  if (nx) { swipeGo(+nx.closest(".st-msg").dataset.i, +1); return; }
  // a tool block: its open state lives in the message (the answer is rebuilt while it streams), so the click sets it
  const sum = e.target.closest(".tool-call > summary");
  if (sum) {
    e.preventDefault();
    const el = sum.closest(".st-msg"), m = messages[+el.dataset.i], t = m && m.tools && m.tools[+sum.parentElement.dataset.tool];
    if (!t) return;
    t.open = !t.open;
    updateAssistant(el, m, isStreaming(m));
  }
});
$("chat").addEventListener("toggle", (e) => {
  const d = e.target;
  if (d.tagName !== "DETAILS" || !d.classList.contains("think")) return;
  if (d._auto) { d._auto = false; return; }          // our own open/close, not the user's
  d.dataset.touched = "1";
  const body = d.querySelector(".thinking");
  if (d.open && body.dataset.pending) { body.textContent = messages[+d.closest(".st-msg").dataset.i].reasoning; delete body.dataset.pending; }
}, true);

function apiMessages() {
  const out = [];
  // regenerating an earlier answer: the history up to it (the later messages stay in the chat, not in this request)
  const end = busy && busy.cutoff != null ? busy.cutoff + 1 : messages.length;
  for (let k = 0; k < end; k++) {
    const m = messages[k];
    if (m.role === "user") {
      const imgs = (m.images || []).filter((i) => i.url);
      const media = (m.media || []).filter((x) => x.frames || x.url);
      const text = userText(m);
      const parts = [{type: "text", text}, ...imgs.map((i) => ({type: "image_url", image_url: {url: i.url}}))];
      for (const x of media) {
        if (x.kind === "video") {          // the browser's frames, in order: how MiniCPM-V and the others read a video
          parts.push({type: "text", text: `[A video, "${x.name}", ${x.duration.toFixed(1)} s, as ${x.frames.length} frames in order:]`});
          parts.push(...x.frames.map((u) => ({type: "image_url", image_url: {url: u}})));
        } else if (x.kind === "audio") {   // the server transcribes it into the prompt
          parts.push({type: "input_audio", input_audio: {data: x.url, format: (x.name.split(".").pop() || "wav").toLowerCase(), name: x.name}});
        } else {                           // the server reads the PDF: its text, and its pages as pictures
          parts.push({type: "file", file: {filename: x.name, file_data: x.url}});
        }
      }
      out.push({role: "user", content: parts.length > 1 ? parts : text});
    } else if (!(busy && busy.msg === m)) {            // the answer being asked for now is not history yet
      out.push(...assistantMessages(m));
    }
  }
  return out;
}
// An answer that used MCP tools goes back as the model wrote it: per round the text before the calls, the calls and
// their results (as the model read them), then the rest - so the next question can build on what the tools found.
function assistantMessages(m) {
  const ran = (m.tools || []).filter((t) => t.round != null && t.result != null && t.state !== "skipped");
  // #1392: a turn with no answer text (only reasoning, a stop before the first content token, or an error) still goes
  // back as an assistant turn, so the history keeps alternating and a reasoning model sees that it already answered.
  // The server leaves such a turn out of the prompt itself (serve/frontend.py, #843); reasoning_content rides along.
  if (!ran.length) {
    const msg = {role: "assistant", content: m.text || ""};
    if (!m.text && m.reasoning) msg.reasoning_content = m.reasoning;
    return [msg];
  }
  const out = [];
  let pos = 0;
  for (const r of [...new Set(ran.map((t) => t.round))]) {
    const calls = ran.filter((t) => t.round === r);
    const at = Math.min(Math.max(pos, calls[0].at || 0), m.text.length);
    out.push({role: "assistant", content: m.text.slice(pos, at).trim(),
              tool_calls: calls.map((t) => ({id: t.id, type: "function", function: {name: t.name, arguments: JSON.stringify(t.arguments || {})}}))});
    for (const t of calls) out.push({role: "tool", tool_call_id: t.id, content: t.result});
    pos = at;
  }
  const rest = m.text.slice(pos).trim();
  if (rest) out.push({role: "assistant", content: rest});
  return out;
}

function setBusy(on) {
  setTimeout(updateLiveDots, 0);
  $("stop-btn").hidden = !on;
  $("send-btn").disabled = on;
  $("composer-hint").textContent = on ? "" : "Shift+Enter: new line";
}

async function send() {
  closeSlash();
  let text = $("input").value.trim();
  if ((!text && !attachments.length) || running.has(current)) return;
  // leading "/name" skills: taken off the text and attached to this message (and so to the rest of the chat)
  if (text.startsWith("/")) await skillList();
  const took = takeSkills(text);
  text = took.rest;
  if (!text && !attachments.length) {            // "/name" alone: loaded for the next message
    if (took.names.length) {
      for (const n of took.names) if (!pendingSkills.includes(n)) pendingSkills.push(n);
      $("input").value = "";
      autosize();
      renderSkillChips();
      toast("info", took.names.length > 1 ? "Skills loaded" : "Skill loaded", `${took.names.join(", ")}: from your next message on, for the rest of this chat.`);
    }
    return;
  }
  const skills = [...pendingSkills];
  for (const n of took.names) if (!skills.includes(n)) skills.push(n);
  messages.push({role: "user", text, images: attachments.filter((a) => a.kind === "image"),
                 files: attachments.filter((a) => a.kind === "file"),
                 media: attachments.filter((a) => a.kind === "video" || a.kind === "pdf" || a.kind === "audio"), time: Date.now(),
                 ...(skills.length ? {skills} : {})});
  pendingSkills = [];
  attachments = [];
  renderAttachments();
  $("input").value = "";
  autosize();
  const m = {role: "assistant", text: "", reasoning: "", time: Date.now()};
  messages.push(m);
  saveChat();     // the chat has its id before its answer starts, so the answer stays with it when another is opened
  const chatId = current;
  renderChat();
   const el = $("chat").lastElementChild;
   const controller = new AbortController();
   clearUsing();   // a fresh answer starts with no computer/browser in use
   running.set(chatId, {controller, msg: m});
   syncBusy();

   try {
     await streamInto(m, el, controller.signal);
   } catch (e) {
     m.error = e.message || String(e);
     toast("error", "The request failed", m.error, 6000);
   }
   running.delete(chatId);
   syncBusy();
   if (!m.error && !m.stopped && Date.now() - m.time > 60000) {
     notifyDone("Your reply is ready", `after ${wsDur((Date.now() - m.time) / 1000)}: ${(m.text || "").slice(0, 80)}`, () => showTab("chat"));
   }
   if (chatId === current) clearUsing();   // the answer is done - hide the pill even if it was driving the computer or browser
  updateAssistant(el, m, false);
  saveChat();
  if (chatId === current) scrollDown();
  if (!m.error && !m.stopped && chatId === current) afterAnswer(m);
}

// ------------------------------------------------------------------ variants (PolyStrata PR 74: swipes)
// Each answer keeps its variants: m.text / reasoning / tools / meta hold the current one, m.swipes[m.swipeIndex]
// mirrors it. Regenerating drops the variants after the current one and adds the new one at the end.
function swipeSnapshot(m) {
  return {text: m.text || "", reasoning: m.reasoning || "", tools: m.tools || null, meta: m.meta || null};
}
function swipeInit(m) {
  if (!Array.isArray(m.swipes) || !m.swipes.length) { m.swipes = [swipeSnapshot(m)]; m.swipeIndex = 0; }
}
function swipeSave(m) { swipeInit(m); m.swipes[m.swipeIndex] = swipeSnapshot(m); }
function swipeLoad(m) {
  swipeInit(m);
  const v = m.swipes[m.swipeIndex] || {};
  Object.assign(m, {text: v.text || "", reasoning: v.reasoning || "", tools: v.tools || null, meta: v.meta || null,
                    thinkSecs: null, stopped: false, error: null, limit: null, dropped: null});
}
function swipeGo(i, delta) {
  if (busy) return;
  const m = messages[i];
  if (!m || m.role !== "assistant") return;
  swipeInit(m);
  const n = m.swipes.length;
  if (n < 2) return;
  swipeSave(m);
  m.swipeIndex = (m.swipeIndex + delta + n) % n;
  swipeLoad(m);
  const el = $("chat").querySelector(`.st-msg[data-i="${i}"]`);
  if (el) updateAssistant(el, m, false);
  saveChat();
}
// A new answer at messages[i], kept beside the old one; on failure the old one comes back.
async function regenerateMessage(i) {
  if (running.has(current)) { toast("warn", "Still writing", "Stop the answer first."); return; }
  const m = messages[i];
  if (!m || m.role !== "assistant") return;
  const el = $("chat").querySelector(`.st-msg[data-i="${i}"]`);
  if (!el) return;
  swipeSave(m);
  m.swipes.length = m.swipeIndex + 1;
  const keep = swipeSnapshot(m);
  Object.assign(m, {text: "", reasoning: "", tools: null, meta: null, thinkSecs: null, stopped: false, error: null, limit: null, dropped: null});
   const controller = new AbortController();
   clearUsing();   // regenerating starts a fresh answer with no computer/browser in use
   const chatId = current;
   running.set(chatId, {controller, msg: m, cutoff: i});
   syncBusy();
  if (i < messages.length - 1) {
    toast("info", "Regenerating an earlier answer",
          `${messages.length - i - 1} later message(s) stay in the chat; this request sees the chat up to here.`, 7000);
  }
  updateAssistant(el, m, true);
  try {
    await streamInto(m, el, controller.signal);
    m.swipes.push(swipeSnapshot(m));
    m.swipeIndex = m.swipes.length - 1;
  } catch (e) {
    toast("error", "Regeneration failed", e.message || String(e), 6000);
    Object.assign(m, keep, {error: null});
    m.swipes[m.swipeIndex] = keep;
  }
   running.delete(chatId);
   syncBusy();
   if (chatId === current) clearUsing();   // the answer is done - hide the pill even if it was driving the computer or browser
   updateAssistant(el, m, false);
   saveChat();
}

// One streamed chat answer's state and its events, whichever way they come: the HTTP stream's SSE lines and the live
// channel's `event` messages both call comment() and data(), so the two cannot drift. data() throws the engine's error.
function chatStream(m, el) {
  const st = {firstAt: null, thinkStart: null, usage: null, frame: 0};
  const paint = () => { st.frame = 0; updateAssistant(el, m, true); scrollDown(); };
  // a comment: "queued: 2 ahead" while it waits its turn behind other jobs (one at a time here); "keep-alive" while
  // a long prompt is read
  st.comment = (c) => {
    const q = /^queued: (\d+) ahead/.exec(c);
    if (q) { m.meta = `Waiting in the queue: ${q[1] === "0" ? "next" : q[1] + " ahead"}`; m.waitingMeta = true; paint(); updateLiveDots(); }
  };
  // an event's data: the chunk's JSON (text from an SSE line, or already parsed by the live channel), or "[DONE]"
  st.data = (data) => {
    if (m.waitingMeta) { m.meta = null; m.waitingMeta = false; updateLiveDots(); }
    if (data === "[DONE]") return;
    let j = data;
    if (typeof data === "string") { try { j = JSON.parse(data); } catch (e) { return; } }
    if (!j || typeof j !== "object") return;
    if (j.error) throw new Error(j.error.message || "the engine reported an error");
    if (j.usage) st.usage = j.usage;
    if (j.strata_mcp) onTool(m, j.strata_mcp);
    const d = (j.choices && j.choices[0] && j.choices[0].delta) || {};
    const lastTool = m.tools && m.tools.length ? m.tools[m.tools.length - 1] : null;   // a new round after a tool
    if (d.reasoning_content) {
      if (!st.firstAt) st.firstAt = performance.now();
      if (!st.thinkStart) st.thinkStart = performance.now();
      if (lastTool && m.reasoning && lastTool.rat === m.reasoning.length) m.reasoning += "\n\n";
      m.reasoning += d.reasoning_content;
    }
    if (d.content) {
      if (!st.firstAt) st.firstAt = performance.now();
      if (st.thinkStart && m.thinkSecs == null) m.thinkSecs = (performance.now() - st.thinkStart) / 1000;
      if (lastTool && m.text && lastTool.at === m.text.length) m.text += "\n\n";
      m.text += d.content;
    }
    if (!st.frame) st.frame = requestAnimationFrame(paint);
  };
  return st;
}
// a refused chat request (HTTP's status and JSON body, from either path) as the error shown
function chatError(status, j) {
  if (status === 401) return new Error("This server needs an API key: add it under Settings › Server and access › API key.");
  return new Error((j && j.error && j.error.message) || `HTTP ${status}`);
}
const droppedError = (why) => Object.assign(new Error(why), {dropped: true});
// The chat over HTTP: fetch and its SSE lines.
async function streamHttp(body, st, signal) {
  const r = await fetch("v1/chat/completions", {method: "POST", headers: headers(true), body: JSON.stringify(body), signal});
  if (!r.ok) {
    let j = null;
    try { j = await r.json(); } catch (e) { /* not json */ }
    throw chatError(r.status, j);
  }
  const reader = r.body.getReader(), dec = new TextDecoder();
  let buf = "";
  for (;;) {
    let chunk;
    try { chunk = await reader.read(); } catch (e) {
      if (e.name === "AbortError") throw e;
      throw droppedError("The connection dropped; the answer may be incomplete.");
    }
    if (chunk.done) break;
    buf += dec.decode(chunk.value, {stream: true});
    let nl;
    while ((nl = buf.indexOf("\n")) >= 0) {
      const line = buf.slice(0, nl).trim();
      buf = buf.slice(nl + 1);
      if (line.startsWith(":")) st.comment(line.slice(1).trim());
      else if (line.startsWith("data:")) st.data(line.slice(5).trim());
    }
  }
}
// The chat over the live channel: the same request, each `event` into the same handling, Stop as `cancel`. False when
// it could not be sent (not connected, or too large for one message): nothing went out, the caller uses HTTP.
async function streamLive(body, st, signal) {
  if (!live.connected) return false;
  let failed = null;
  const req = live.request("POST", "/v1/chat/completions", body, (ev) => {
    if (failed || signal.aborted) return;          // stopped: nothing more is shown, as when HTTP's reader is aborted
    try {
      if (ev.data !== undefined) st.data(ev.data);
      else if (ev.comment != null) st.comment(ev.comment);
    } catch (e) { failed = e; req.cancel(); }    // the engine's error: stop the request, as HTTP's throw closes it
  });
  const stop = () => req.cancel();
  signal.addEventListener("abort", stop);
  let r;
  try {
    r = await req;
  } catch (e) {
    if (e.notSent) return false;
    if (failed) throw failed;
    if (signal.aborted) throw new DOMException("stopped", "AbortError");
    throw droppedError(e.dropped ? "The connection dropped; the answer may be incomplete." : `${e.message}; the answer may be incomplete.`);
  } finally {
    signal.removeEventListener("abort", stop);
  }
  if (failed) throw failed;
  if (!r.streamed) throw chatError(r.status, r.body);
  return true;
}

// Models whose chats carry no tool instructions (web, browser, MCP, memory, media), chosen per model in this browser:
// on a model that reads prompts slowly those instructions are most of the prompt. Attached "/name" skills still go.
const chatModelKey = () => remoteModel || health.model || "";
function isLean(key = chatModelKey()) { return !!(key && store.get("lean-models", {})[key]); }
function setLean(key, on) {
  if (!key) return;
  const m = {...store.get("lean-models", {})};
  if (on) m[key] = true; else delete m[key];
  store.set("lean-models", m);
}

// The request and its stream into answer `m` (shared by send and regenerate). A Stop returns normally with m.stopped
// set (the partial answer is kept); any other failure is thrown.
async function streamInto(m, el, signal) {
  const body = {model: remoteModel || health.model, messages: withHints(apiMessages()), stream: true,
                reasoning_effort: settings.thinking};
  if (!(settings.temperature > 0)) {
    body.temperature = 0;
  } else if (!samplingUntouched(settings)) {
    Object.assign(body, {temperature: +settings.temperature, top_p: +settings.top_p, top_k: +settings.top_k});
  }
  if (settings.seed) body.seed = +settings.seed;
  if (settings.max) body.max_tokens = +settings.max;
  // how many tool rounds (searches, pages, tools) the model may take for one answer (the server's default is 100)
  if (settings.rounds) body.strata_max_rounds = Math.min(500, Math.max(1, +settings.rounds));
  if (projectionLoaded()) body.experimental_speed_projection = !!settings.esp;
  const lean = isLean();                                                      // Tools for this model: off
  if (!lean && settings.mcp !== false && mcpInfo.tools > 0) body.strata_mcp = true;   // this server may run MCP tools for it
  const skills = chatSkills();
  if (skills.length) body.strata_skills = skills;                            // "/name" skills attached in this chat
  if (!lean && settings.web === true) body.strata_web = true;                         // web_search / fetch_url, run by this server
  if (!lean && settings.browser === true) {
    let t = ""; try { t = localStorage.getItem("am2-browser-chat-target") || ""; } catch (e) { /* storage off */ }
    body.strata_browser = t || true;
  }                 // a browser on the server (computer use)
  if (!lean && store.get("memory-web", true)) body.strata_memory = true;              // Settings > Memory
  if (!lean && store.get("media-chat", true) && (media.models || []).some((x) => x.downloaded && x.kind !== "3d")) body.strata_media = true;  // Settings > Models

  const st = chatStream(m, el);
  try {
    // over the live channel while it is connected; HTTP when it is not (or the body is too large for one message)
    if (!(await streamLive(body, st, signal))) await streamHttp(body, st, signal);
  } catch (e) {
    if (st.frame) cancelAnimationFrame(st.frame);
    if (st.thinkStart && m.thinkSecs == null) m.thinkSecs = (performance.now() - st.thinkStart) / 1000;
    if (e.dropped) {
      // the connection broke mid-answer: what came is kept, with a note and Retry; never sent again by itself (a
      // second run could repeat what its tools did)
      m.dropped = e.message;
    } else if (e.name !== "AbortError") {
      throw e;
    } else {
      m.stopped = true;
    }
  }
  const {firstAt, thinkStart, usage} = st;
  if (st.frame) cancelAnimationFrame(st.frame);
  if (thinkStart && m.thinkSecs == null) m.thinkSecs = (performance.now() - thinkStart) / 1000;
  const n = usage ? usage.completion_tokens : null;
  if (n && firstAt) {
    const secs = (performance.now() - firstAt) / 1000;
    m.meta = `${fmt(n)} tokens${secs > 0.25 ? ` · ${fmt(n / secs, 1)} tok/s` : ""}${m.stopped ? " · stopped" : ""}` +
             (projectionLoaded() ? (settings.esp ? " · projection on" : " · projection off") : "");
  } else if (m.stopped) {
    m.meta = "Stopped";
  }
  for (const t of m.tools || []) if (t.state === "writing" || t.state === "running") { t.state = "skipped"; t.ms = null; }
  const ran = (m.tools || []).filter((t) => t.state === "done" || t.state === "error").length;
  if (ran) m.meta = `${m.meta ? `${m.meta} · ` : ""}${ran} tool call${ran > 1 ? "s" : ""}`;
  if (m.limit) m.meta = `${m.meta || ""} · stopped at the limit of ${m.limit} tool rounds (raise it in the chat settings: Tool rounds per answer)`;
  if (m.compacted) m.meta = `${m.meta || ""} · ${m.compacted} older tool result${m.compacted === 1 ? "" : "s"} shortened to stay within the context`;
  updateAssistant(el, m, false);
}

$("composer").onsubmit = (e) => { e.preventDefault(); send(); };
// stop a running answer (reuses the same AbortController) and hide the "using the computer/browser" pill
function stopChat() { const b = running.get(current); if (b) b.controller.abort(); clearUsing(); }
$("stop-btn").onclick = stopChat;
$("use-pill-stop").onclick = stopChat;
$("input").addEventListener("keydown", (e) => {
  if (slashKey(e)) return;
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); send(); }
});
function autosize() { const t = $("input"); t.style.height = "auto"; t.style.height = `${Math.min(t.scrollHeight, innerHeight * 0.4)}px`; }
$("input").addEventListener("input", () => { autosize(); updateSlash(); });
$("input").addEventListener("click", () => { if (slashMenu.open || $("input").value.startsWith("/")) updateSlash(); });
$("input").addEventListener("blur", () => setTimeout(() => { if (document.activeElement !== $("input")) closeSlash(); }, 120));

$("new-btn").onclick = () => { if (newChat()) $("input").focus(); };
$("export-btn").onclick = () => {
  if (!messages.length) { toast("info", "Nothing to save yet"); return; }
  const tools = (m) => (m.tools || []).filter((t) => t.result != null).map((t) =>
    `<details><summary>Tool ${t.server ? `${t.server} / ` : ""}${t.tool || t.name}${t.ok ? "" : " (error)"}</summary>\n\n` +
    `\`\`\`json\n${JSON.stringify(t.arguments || {}, null, 2)}\n\`\`\`\n\n\`\`\`\n${t.result}\n\`\`\`\n\n</details>\n\n`).join("");
  const md = messages.map((m) => m.role === "user" ? `## You\n\n${m.text}\n` :
    `## ${health.model}\n\n${m.reasoning ? `<details><summary>Thinking</summary>\n\n${m.reasoning}\n\n</details>\n\n` : ""}${tools(m)}${m.text || m.error || ""}\n`).join("\n");
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([md], {type: "text/markdown"}));
  a.download = `am2strata-chat-${new Date().toISOString().slice(0, 16).replace(/[:T]/g, "-")}.md`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 5000);
};

// pictures and text files: the attach button, dropping them on the chat, or pasting a picture (issue #30)
const TEXT_EXT = /\.(txt|md|markdown|rst|tex|py|pyi|ipynb|js|mjs|cjs|ts|tsx|jsx|vue|svelte|json|jsonl|csv|tsv|log|ya?ml|toml|ini|cfg|conf|env|xml|html?|css|scss|less|c|cc|cpp|cxx|h|hh|hpp|cu|cuh|rs|go|java|kt|kts|swift|rb|php|pl|lua|r|jl|scala|sql|sh|bash|zsh|fish|ps1|psm1|bat|cmd|diff|patch|gradle|cmake|mk|dockerfile|gitignore|proto|graphql)$/i;
const MAX_TEXT_FILE = 512 * 1024;
function isTextFile(f) {
  return f.type.startsWith("text/") || /json|xml|javascript|yaml|toml|x-sh|x-python/.test(f.type) ||
         TEXT_EXT.test(f.name) || /(^|[\\/])(makefile|dockerfile|readme|license)$/i.test(f.name);
}
const VIDEO_FRAMES = 16;              // frames a video is sent as (evenly spread over it)
// A video's frames, decoded by the browser itself (no ffmpeg needed on the server), as JPEG data URLs
async function videoFrames(file, n) {
  const url = URL.createObjectURL(file);
  const v = document.createElement("video");
  v.muted = true; v.preload = "auto"; v.playsInline = true; v.src = url;
  try {
    await new Promise((ok, bad) => { v.onloadeddata = ok; v.onerror = () => bad(new Error("this browser cannot play this video format")); });
    let dur = v.duration;
    if (!isFinite(dur)) {                // a recorder's WebM says no length: seeking past the end makes the browser find it
      v.currentTime = 1e101;
      await new Promise((ok) => { v.ontimeupdate = () => { v.ontimeupdate = null; ok(); }; setTimeout(ok, 3000); });
      dur = v.duration;
      v.currentTime = 0;                 // wait for this seek too, or the first frame is the video's end
      await new Promise((ok) => { v.onseeked = ok; setTimeout(ok, 3000); });
    }
    if (!isFinite(dur) || dur <= 0) throw new Error("the video's length could not be read");
    const scale = Math.min(1, 768 / Math.max(v.videoWidth, v.videoHeight));
    const c = document.createElement("canvas");
    c.width = Math.max(2, Math.round(v.videoWidth * scale)); c.height = Math.max(2, Math.round(v.videoHeight * scale));
    const g = c.getContext("2d"), frames = [];
    for (let i = 0; i < n; i++) {
      const at = Math.min(dur - 0.01, dur * (i + 0.5) / n);
      // the handler first, then the seek; a seek to where it already is fires no event, hence the timeout
      await new Promise((ok) => { const t = setTimeout(ok, 2000); v.onseeked = () => { clearTimeout(t); ok(); }; v.currentTime = at; });
      g.drawImage(v, 0, 0, c.width, c.height);
      frames.push(c.toDataURL("image/jpeg", 0.8));
    }
    return {frames, duration: dur};
  } finally { URL.revokeObjectURL(url); }
}
function addFiles(files) {
  for (const f of files) {
    if (f.type.startsWith("video/") || /\.(mp4|m4v|mov|webm|mkv|avi|ogv)$/i.test(f.name)) {
      if (!health.images) { toast("warn", "Video needs a picture model", "This model reads text only: load one that reads pictures (MiniCPM-V)."); continue; }
      const chip = {kind: "video", name: f.name, frames: null, duration: 0};
      toast("info", "Reading the video", `${f.name}: taking ${VIDEO_FRAMES} frames…`, 2500);
      videoFrames(f, VIDEO_FRAMES).then((r) => { Object.assign(chip, r); attachments.push(chip); renderAttachments(); })
        .catch((e) => toast("error", "Video not read", `${f.name}: ${e.message}. Try an MP4 (H.264) or WebM file.`, 6000));
      continue;
    }
    if (f.type.startsWith("audio/") || /\.(wav|mp3|flac|ogg|oga|opus|m4a|aac)$/i.test(f.name)) {
      if (f.size > 100e6) { toast("warn", "Audio too large", `${f.name} is over 100 MB.`); continue; }
      const r = new FileReader();   // the server transcribes it (speech to text on the CPU) into the prompt
      r.onload = () => { attachments.push({kind: "audio", name: f.name, url: r.result}); renderAttachments(); };
      r.readAsDataURL(f);
      continue;
    }
    if (f.type === "application/pdf" || /\.pdf$/i.test(f.name)) {
      if (f.size > 50e6) { toast("warn", "PDF too large", `${f.name} is over 50 MB.`); continue; }
      const r = new FileReader();
      r.onload = () => { attachments.push({kind: "pdf", name: f.name, url: r.result}); renderAttachments(); };
      r.readAsDataURL(f);
      continue;
    }
    if (f.type.startsWith("image/")) {
      if (!health.images) { toast("warn", "Pictures are off", "This model was set up for text only."); continue; }
      if (f.size > 20e6) { toast("warn", "Picture too large", `${f.name} is over 20 MB.`); continue; }
      const r = new FileReader();
      r.onload = () => { attachments.push({kind: "image", name: f.name || "pasted image", url: r.result}); renderAttachments(); };
      r.readAsDataURL(f);
      continue;
    }
    if (!isTextFile(f)) { toast("warn", "Not a supported file", `${f.name}: attach text files (code, notes, logs, data), PDFs${health.images ? ", pictures or videos" : ""}.`); continue; }
    if (f.size > MAX_TEXT_FILE) { toast("warn", "File too large", `${f.name} is over 512 KB.`); continue; }
    const r = new FileReader();
    r.onload = () => {
      const text = String(r.result);
      if (text.includes("\u0000")) { toast("warn", "Not a text file", `${f.name} looks like a binary file.`); return; }
      attachments.push({kind: "file", name: f.name, text});
      renderAttachments();
    };
    r.readAsText(f);
  }
}
// a file's text in the message, fenced with more backticks than it contains itself
function fileBlock(f) {
  const longest = Math.max(2, ...(f.text.match(/`+/g) || []).map((s) => s.length));
  const fence = "`".repeat(longest + 1);
  return `File: ${f.name}\n${fence}\n${f.text}\n${fence}`;
}
function userText(m) {
  const files = (m.files || []).filter((f) => f.text != null);
  return [m.text, ...files.map(fileBlock)].filter((s) => s).join("\n\n");
}
function renderAttachments() {
  const box = $("attachments");
  box.hidden = !attachments.length;
  box.innerHTML = "";
  attachments.forEach((a, i) => {
    const c = document.createElement("span");
    c.className = "chip";
    c.innerHTML = a.kind === "image" ? `<img src="${a.url}" alt="">` : a.kind === "video" ? `<img src="${a.frames[0]}" alt="">`
                                                      : icon("attach", "st-icon st-icon--sm");
    c.append(a.kind === "video" ? `${a.name} · ${a.frames.length} frames · ${a.duration.toFixed(0)} s` : a.name);
    const x = document.createElement("button");
    x.type = "button"; x.className = "st-btn st-btn--icon"; x.setAttribute("aria-label", "Remove");
    x.innerHTML = icon("trash");
    x.onclick = () => { attachments.splice(i, 1); renderAttachments(); };
    c.appendChild(x);
    box.appendChild(c);
  });
}
$("attach-btn").onclick = () => $("file").click();
// drop files on the chat or the message box
for (const id of ["chat-scroll", "composer"]) {
  const el = $(id);
  el.addEventListener("dragover", (e) => {
    if (![...(e.dataTransfer || {}).types || []].includes("Files")) return;
    e.preventDefault();
    $("composer").classList.add("dragging");
  });
  el.addEventListener("dragleave", () => $("composer").classList.remove("dragging"));
  el.addEventListener("drop", (e) => {
    $("composer").classList.remove("dragging");
    if (!e.dataTransfer || !e.dataTransfer.files.length) return;
    e.preventDefault();
    addFiles(e.dataTransfer.files);
    $("input").focus();
  });
}
$("file").onchange = () => { addFiles($("file").files); $("file").value = ""; };
// A screenshot or a copied file attaches as a dropped one does. Long text attaches too: the model reads all of it, and the
// message box stays readable.
const PASTE_AS_FILE = 2000;
let pastes = 0;
$("input").addEventListener("paste", (e) => {
  const data = e.clipboardData;
  if (!data) return;
  if (data.files.length) { e.preventDefault(); addFiles(data.files); return; }
  const text = data.getData("text/plain");
  if (text.length <= PASTE_AS_FILE) return;
  e.preventDefault();
  if (text.length > MAX_TEXT_FILE) { toast("warn", "Paste too large", "Text over 512 KB: save it to a file and split it."); return; }
  attachments.push({kind: "file", name: `pasted text ${++pastes}`, text});
  renderAttachments();
});

// ------------------------------------------------------------------ the sampling drawer
function openDrawer(open) {
  $("drawer").dataset.open = String(open);
  $("drawer").setAttribute("aria-hidden", String(!open));
  $("scrim").hidden = !open;
  if (open) { loadDrawer(); loadShared(); loadMcp(); }
}
function loadDrawer(s = settings) {
  for (const b of $("s-thinking").children) b.setAttribute("aria-checked", String(b.dataset.v === s.thinking));
  $("s-temp").value = s.temperature; $("s-topp").value = s.top_p; $("s-topk").value = s.top_k;
  $("s-max").value = s.max; $("s-seed").value = s.seed; $("s-rounds").value = s.rounds || "";
  $("s-show").setAttribute("aria-checked", String(!!s.show));
  $("s-esp").setAttribute("aria-checked", String(s.esp !== false));
  $("esp-row").hidden = !projectionLoaded();
  $("s-mcp").setAttribute("aria-checked", String(s.mcp !== false));
  $("s-web").setAttribute("aria-checked", String(s.web === true));
  $("s-browser").setAttribute("aria-checked", String(s.browser === true));
  $("s-lean").setAttribute("aria-checked", String(!isLean()));
  $("lean-model-name").textContent = chatModelKey() || "this model";
  $("s-flows").setAttribute("aria-checked", String(s.flows !== false));
  $("s-share").setAttribute("aria-checked", String(sharedOn));
  outputs();
}
// "Use for other apps too": the server keeps these settings as every client's defaults (GET/POST /settings)
let sharedOn = false;
async function loadShared() {
  try {
    const r = await fetch("settings", {headers: headers()});
    if (r.ok) sharedOn = !!(await r.json()).shared;
  } catch (e) { /* an older server: the switch just stays off */ }
  $("s-share").setAttribute("aria-checked", String(sharedOn));
}
function sharedDefaults(s) {
  const d = {reasoning_effort: s.thinking};
  if (!(+s.temperature > 0)) d.temperature = 0;
  else if (!samplingUntouched(s)) Object.assign(d, {temperature: +s.temperature, top_p: +s.top_p, top_k: +s.top_k});
  if (s.seed) d.seed = +s.seed;
  if (s.max) d.max_tokens = +s.max;
  if (projectionLoaded()) d.experimental_speed_projection = s.esp !== false;
  return d;
}
async function saveShared(on, s) {
  const r = await fetch("settings", {method: "POST", headers: headers(true),
                                      body: JSON.stringify({defaults: on ? sharedDefaults(s) : null})});
  if (!r.ok) {
    let msg = `HTTP ${r.status}`;
    try { msg = (await r.json()).error.message || msg; } catch (e) { /* not json */ }
    throw new Error(msg);
  }
  sharedOn = !!(await r.json()).shared;
}
// the engine was started with the experimental-speed-projection control vector (INFO cvec=...)
function projectionLoaded() {
  const c = lastMetrics && lastMetrics.engine ? lastMetrics.engine.cvec : 0;
  return !!c && c !== "0";
}
function outputs() {
  const t = +$("s-temp").value;
  $("o-temp").textContent = t === 0 ? "0 · greedy" : t.toFixed(2);
  $("o-topp").textContent = (+$("s-topp").value).toFixed(2);
  $("o-topk").textContent = $("s-topk").value;
  const sel = [...$("s-thinking").children].find((b) => b.getAttribute("aria-checked") === "true");
  $("o-thinking").textContent = sel ? {none: "answers right away", low: "short", medium: "medium", high: "thorough (default)"}[sel.dataset.v] : "";
  for (const id of ["s-topp", "s-topk"]) $(id).disabled = t === 0;
}
for (const b of $("s-thinking").children) b.onclick = () => { for (const x of $("s-thinking").children) x.setAttribute("aria-checked", String(x === b)); outputs(); };
for (const id of ["s-temp", "s-topp", "s-topk"]) $(id).oninput = outputs;
$("s-show").onclick = () => $("s-show").setAttribute("aria-checked", String($("s-show").getAttribute("aria-checked") !== "true"));
$("s-esp").onclick = () => $("s-esp").setAttribute("aria-checked", String($("s-esp").getAttribute("aria-checked") !== "true"));
$("s-mcp").onclick = () => $("s-mcp").setAttribute("aria-checked", String($("s-mcp").getAttribute("aria-checked") !== "true"));
$("s-web").onclick = () => $("s-web").setAttribute("aria-checked", String($("s-web").getAttribute("aria-checked") !== "true"));
$("s-browser").onclick = () => $("s-browser").setAttribute("aria-checked", String($("s-browser").getAttribute("aria-checked") !== "true"));
$("s-lean").onclick = () => $("s-lean").setAttribute("aria-checked", String($("s-lean").getAttribute("aria-checked") !== "true"));
$("s-flows").onclick = () => $("s-flows").setAttribute("aria-checked", String($("s-flows").getAttribute("aria-checked") !== "true"));
$("s-share").onclick = () => $("s-share").setAttribute("aria-checked", String($("s-share").getAttribute("aria-checked") !== "true"));
$("s-reset").onclick = () => loadDrawer(DEFAULTS);
$("s-apply").onclick = async () => {
  const sel = [...$("s-thinking").children].find((b) => b.getAttribute("aria-checked") === "true");
  settings = {thinking: sel ? sel.dataset.v : "high", temperature: +$("s-temp").value, top_p: +$("s-topp").value,
              top_k: +$("s-topk").value, max: $("s-max").value.trim(), seed: $("s-seed").value.trim(),
              rounds: $("s-rounds").value.trim(),
              show: $("s-show").getAttribute("aria-checked") === "true",
              esp: $("s-esp").getAttribute("aria-checked") === "true",
              mcp: $("s-mcp").getAttribute("aria-checked") === "true",
              web: $("s-web").getAttribute("aria-checked") === "true",
              browser: $("s-browser").getAttribute("aria-checked") === "true",
              flows: $("s-flows").getAttribute("aria-checked") === "true"};
  store.set("sampling", settings);
  setLean(chatModelKey(), $("s-lean").getAttribute("aria-checked") !== "true");
  renderThinking(); loadDefaults();
  const share = $("s-share").getAttribute("aria-checked") === "true";
  openDrawer(false);
  if (share || sharedOn) {
    try {
      await saveShared(share, settings);
      toast("success", "Sampling saved", share ? "Other apps (omp, API clients) use these settings from their next request."
                                               : "Other apps use their own settings again.");
    } catch (e) {
      toast("error", "Saved here, but not for other apps", e.message, 6000);
    }
    return;
  }
  toast("success", "Sampling saved", settings.temperature === 0 ? "Greedy: the same question gives the same answer." : "");
};
function renderThinking() {
  for (const g of ["c-thinking", "d-thinking"]) for (const b of $(g).children) b.setAttribute("aria-checked", String(b.dataset.v === settings.thinking));
}
for (const b of $("c-thinking").children) b.onclick = () => { settings.thinking = b.dataset.v; store.set("sampling", settings); renderThinking();
  if (sharedOn) saveShared(true, settings).catch(() => {}); };
renderThinking();
$("sampling-btn").onclick = () => openDrawer(true);
$("drawer-close").onclick = () => openDrawer(false);
$("scrim").onclick = () => openDrawer(false);
document.addEventListener("keydown", (e) => { if (e.key === "Escape" && $("drawer").dataset.open === "true") openDrawer(false); });

// ------------------------------------------------------------------ Settings: sections
let section = store.get("settings-section", "models");
function showSection(name) {
  section = ["models", "config", "defaults", "server", "tools", "memory", "appearance", "connect", "clients", "cluster", "computer", "https"].includes(name) ? name : "models";
  store.set("settings-section", section);
  for (const b of $("set-nav").children) b.setAttribute("aria-current", String(b.dataset.sec === section));
  for (const p of document.querySelectorAll(".set-panel")) p.hidden = p.id !== `sec-${section}`;
  if (section === "models") { loadModels(); hubStatus(); }
  if (section === "config") loadConfig();
  if (section === "computer") loadComputerUse();
  if (section === "defaults") { loadShared().then(loadDefaults); }
  if (section === "tools") loadMcp();
  if (section === "memory") loadMemory();
  if (section === "server") loadSystem();
  if (section === "connect") { renderAppSetup(); renderAgents(); }
  if (section === "clients") { loadClients(); if (window.loadApiKeys) window.loadApiKeys(); }
  if (section === "cluster") loadCluster();
  if (section === "https") loadTls();
  if (lastMetrics) render(lastMetrics);
}
for (const b of $("set-nav").children) b.onclick = () => showSection(b.dataset.sec);

// Settings › Secure connection: HTTPS as it is now, and the three ways to turn it on (server_tls.rs, /api/tls)
async function loadTls() {
  try {
    const r = await fetch("api/tls", {headers: headers()});
    if (!r.ok) throw new Error(r.status === 401 ? "An API key is needed (Settings › Server and access › API key)." : `HTTP ${r.status}`);
    renderTls(await r.json());
  } catch (e) { $("tls-status").innerHTML = `<div class="msg-error">${esc(e.message)}</div>`; }
}
function renderTls(j) {
  const c = j.certificate || {};
  const here = location.protocol === "https:" ? '<span class="st-badge st-badge--generating">This page is secure</span>' : "";
  let html = `<div class="mcp-server__head"><strong>${j.on ? "HTTPS is on" : "HTTPS is off"}</strong>` +
    `<span class="st-badge ${j.on ? "st-badge--generating" : ""}">${j.on ? esc(j.mode) + " · port " + esc(j.https_port) : "plain HTTP only, port " + esc(j.api_port)}</span>${here}</div>`;
  if (j.on) {
    html += `<dl class="facts">` +
      `<dt>Open</dt><dd>${(j.urls || []).map((u) => `<a href="${esc(u)}" class="mono">${esc(u)}</a>`).join("<br>")}</dd>` +
      `<dt>Plain HTTP</dt><dd>${esc({"local-only": "this PC only; other devices go to HTTPS", redirect: "everyone goes to HTTPS", keep: "still answers everyone (http:// and ws://)"}[j.http] || j.http)}</dd>` +
      `<dt>HSTS</dt><dd class="mono">${esc(j.hsts || "")}</dd>` +
      `<dt>Certificate</dt><dd>${esc(c.subject || "")}${c.self_signed ? " (self-signed)" : ` · issued by ${esc(c.issuer || "")}`}</dd>` +
      `<dt>Names</dt><dd class="mono small">${(c.names || []).map(esc).join(", ")}</dd>` +
      `<dt>Valid until</dt><dd>${esc(c.not_after || "")}${c.expires_in_days != null ? ` (${fmt(c.expires_in_days)} days)` : ""}</dd>` +
      `<dt>SHA-256</dt><dd class="mono small" style="word-break:break-all">${esc(c.sha256 || "")}</dd></dl>`;
    $("tls-port").value = j.https_port; $("tls-http").value = j.http;
  }
  if (j.tailscale) html += `<p class="muted small">Tailscale: ${esc(j.tailscale.name || "no MagicDNS name")} · ${(j.tailscale.ips || []).join(", ")}</p>`;
  else html += `<p class="muted small">Tailscale is not running on this PC (or not logged in).</p>`;
  if (j.last_error) html += `<div class="msg-error">${esc(j.last_error)}</div>`;
  $("tls-status").innerHTML = html;
  $("tls-ts").disabled = !j.tailscale;
  $("tls-renew").disabled = $("tls-off").disabled = !j.on;
}
async function tlsAction(body, btn) {
  $("tls-error").hidden = true;
  const label = btn.textContent; btn.disabled = true; btn.textContent = "Working…";
  try {
    body.https_port = Number($("tls-port").value) || 8001; body.http = $("tls-http").value;
    const r = await fetch("api/tls", {method: "POST", headers: {...headers(), "Content-Type": "application/json"}, body: JSON.stringify(body)});
    const j = await r.json();
    if (!r.ok) throw new Error(j.error?.message || `HTTP ${r.status}`);
    renderTls(j);
    if (j.saved_error) { $("tls-error").textContent = j.saved_error; $("tls-error").hidden = false; }
  } catch (e) { $("tls-error").textContent = e.message; $("tls-error").hidden = false; }
  finally { btn.disabled = false; btn.textContent = label; }
}
$("tls-self").onclick = (e) => tlsAction({action: "self-signed"}, e.currentTarget);
$("tls-ts").onclick = (e) => tlsAction({action: "tailscale"}, e.currentTarget);
$("tls-renew").onclick = (e) => tlsAction({action: "renew"}, e.currentTarget);
$("tls-off").onclick = (e) => { if (confirm("Turn HTTPS off? Devices that use the HTTPS address will lose the connection.")) tlsAction({action: "off"}, e.currentTarget); };
$("tls-load").onclick = async (e) => {
  const [cf, kf] = [$("tls-cert").files[0], $("tls-key").files[0]];
  if (!cf || !kf) { $("tls-error").textContent = "Choose both the certificate and its private key."; $("tls-error").hidden = false; return; }
  tlsAction({action: "load", cert_pem: await cf.text(), key_pem: await kf.text()}, e.currentTarget);
};

// Settings › Clients: the run config's client profiles (keys masked), read only
async function loadClients() {
  try {
    const r = await fetch("api/clients", {headers: headers()});
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    const j = await r.json();
    const row = (p, main) => `<div class="mcp-server"><div class="mcp-server__head"><strong>${esc(p.name)}</strong>` +
      `<span class="muted small">${main ? "the main key" : `key ${esc(p.key || "")}`} · memory: ${esc(p.memory)}` +
      `${p.media_jobs_per_hour != null ? ` · ${fmt(p.media_jobs_per_hour)} media jobs an hour` : ""}</span></div>` +
      `<div class="mcp-server__tools">${(p.tools || []).map((t) => `<span class="chip">${esc(t)}</span>`).join("") || '<span class="muted small">no tools</span>'}</div></div>`;
    const rows = (j.profiles || []).map((p) => row(p, false));
    if (j.default) rows.unshift(row(j.default, true));
    $("clients-list").innerHTML = rows.join("") || '<p class="muted">No client profiles yet: add one in the run config (below).</p>';
  } catch (e) { $("clients-list").innerHTML = `<div class="msg-error">${esc(e.message)}</div>`; }
}

// Settings › Cluster (GET api/cluster): on a master, its workers (Remove), and the machines found on the network that
// want to join (Pair, with the code the worker shows); on a worker, its pairing code and its masters
let clusterTimer = null;
async function loadCluster() {
  clearTimeout(clusterTimer);
  try {
    const r = await fetch("api/cluster", {headers: headers()});
    if (!r.ok) throw new Error(r.status === 401 ? "An API key is needed (Settings › Server and access › API key)." : `HTTP ${r.status}`);
    const j = await r.json();
    let html = "";
    if (j.role === "worker") {
      html += `<div class="mcp-server"><div class="mcp-server__head"><strong>This PC is a worker</strong>` +
        `<span class="muted small">${esc(j.node.name)} · node ${esc(j.node.id.slice(0, 12))}</span></div>` +
        `<p>Pairing code: <b class="mono" style="font-size:1.4em;letter-spacing:.15em">${esc(j.pairing_code)}</b> ` +
        `<span class="muted small">(type it on the master; it changes every 10 minutes and after each use)</span></p>` +
        `<div class="mcp-server__tools">${(j.masters || []).map((m) => `<span class="chip">master: ${esc(m.name)}</span>`).join("") || '<span class="muted small">no master yet</span>'}</div></div>`;
    }
    html += (j.workers || []).map((w) => `<div class="mcp-server"><div class="mcp-server__head"><strong>${esc(w.name)}</strong>` +
      `<span class="st-badge ${w.ready ? "st-badge--generating" : ""}">${w.ready ? "Answering" : "Not answering"}</span>` +
      `<span class="st-badge" title="${esc(w.transport || "")}">${w.encrypted ? "Encrypted" : "Plain HTTP: use a VPN"}</span>` +
      `<span class="muted small">${esc(w.url)} · ${w.loaded ? `${esc(w.loaded)} loaded` : "no model loaded"} · ${fmt(w.waiting || 0)} waiting` +
      ` · ${fmt(w.requests_routed || 0)} requests taken${w.seen_s_ago != null ? ` · seen ${fmt(w.seen_s_ago)} s ago` : ""}</span>` +
      `<button class="st-btn st-btn--danger" data-unpair="${esc(w.name)}">Remove</button></div>` +
      (w.error ? `<div class="msg-error">${esc(w.error)}</div>` : "") +
      `<div class="mcp-server__tools">${(w.models || []).map((m) => `<span class="chip">${esc(m)}</span>`).join("") || '<span class="muted small">no models</span>'}</div></div>`).join("");
    html += (j.found || []).map((f) => `<div class="mcp-server"><div class="mcp-server__head"><strong>${esc(f.name)}</strong>` +
      `<span class="st-badge st-badge--reading">Wants to join</span><span class="muted small">${esc(f.url)} · Prastara ${esc(f.version)} · node ${esc(f.node_id.slice(0, 12))}</span></div>` +
      `<p><input class="st-input" inputmode="numeric" maxlength="6" placeholder="Its 6-digit code" data-code-for="${esc(f.node_id)}" style="width:10em"> ` +
      `<button class="st-btn st-btn--primary" data-pair="${esc(f.node_id)}">Pair</button></p></div>`).join("");
    if (j.role !== "worker") {
      html += `<div class="mcp-server"><div class="mcp-server__head"><strong>Pair a worker by its address</strong>` +
        `<span class="muted small">for one on another network (through your VPN)</span></div>` +
        `<p><input class="st-input" id="pair-url" placeholder="http://100.64.0.2:8000" style="width:16em"> ` +
        `<input class="st-input" id="pair-code" inputmode="numeric" maxlength="6" placeholder="6-digit code" style="width:9em"> ` +
        `<button class="st-btn st-btn--secondary" data-pair-url>Pair</button></p></div>`;
    }
    $("cluster-list").innerHTML = html || '<p class="muted">No workers: this is a single machine.</p>';
    if (!$("sec-cluster").hidden) clusterTimer = setTimeout(loadCluster, 5000);
  } catch (e) { $("cluster-list").innerHTML = `<div class="msg-error">${esc(e.message)}</div>`; }
}
$("cluster-list").addEventListener("click", async (e) => {
  const pair = e.target.closest("[data-pair]"), byUrl = e.target.closest("[data-pair-url]"), unpair = e.target.closest("[data-unpair]");
  if (pair || byUrl) {
    const body = pair ? {node_id: pair.dataset.pair, code: (document.querySelector(`[data-code-for="${CSS.escape(pair.dataset.pair)}"]`) || {}).value}
                      : {url: $("pair-url").value.trim(), code: $("pair-code").value.trim()};
    try {
      const r = await fetch("api/cluster/pair", {method: "POST", headers: headers(true), body: JSON.stringify(body)});
      const j = await r.json();
      if (!r.ok) throw new Error((j.error || {}).message || `HTTP ${r.status}`);
      toast("success", `Paired with ${j.paired}`, "Its models are used from now on.");
    } catch (err) { toast("error", "Not paired", String(err.message || err), 8000); }
    loadCluster();
  }
  if (unpair) {
    if (!confirm(`Remove the worker ${unpair.dataset.unpair}? It forgets this master too, and must be paired again with a new code.`)) return;
    try {
      const r = await fetch(`api/cluster/workers/${encodeURIComponent(unpair.dataset.unpair)}`, {method: "DELETE", headers: headers(true)});
      const j = await r.json();
      if (!r.ok) throw new Error((j.error || {}).message || `HTTP ${r.status}`);
      toast("info", "Worker removed", j.note || (j.worker_told ? "It forgot this master." : "It could not be told (not reachable)."));
    } catch (err) { toast("error", "Not removed", String(err.message || err), 8000); }
    loadCluster();
  }
});

// Settings › Chat defaults: the same settings as the drawer (this browser), optionally shared with other apps
function loadDefaults() {
  renderThinking();
  $("d-max").value = settings.max || ""; $("d-seed").value = settings.seed || "";
  $("d-share").setAttribute("aria-checked", String(sharedOn));
}
for (const b of $("d-thinking").children) b.onclick = () => { for (const x of $("d-thinking").children) x.setAttribute("aria-checked", String(x === b)); };
$("d-share").onclick = () => $("d-share").setAttribute("aria-checked", String($("d-share").getAttribute("aria-checked") !== "true"));
$("d-save").onclick = async () => {
  const sel = [...$("d-thinking").children].find((b) => b.getAttribute("aria-checked") === "true");
  settings = {...settings, thinking: sel ? sel.dataset.v : settings.thinking, max: $("d-max").value.trim(), seed: $("d-seed").value.trim()};
  store.set("sampling", settings);
  renderThinking();
  const share = $("d-share").getAttribute("aria-checked") === "true";
  if (share || sharedOn) {
    try { await saveShared(share, settings); toast("success", "Defaults saved", share ? "Other apps use them from their next request." : "Other apps use their own settings again."); }
    catch (e) { toast("error", "Saved here, but not for other apps", e.message, 6000); }
    return;
  }
  toast("success", "Defaults saved", "For this browser.");
};

// Settings › Models: add one from Hugging Face (POST /api/hub/quants, POST + GET /api/hub/pull)
async function hubCall(path, body) {
  const r = await fetch(path, body ? {method: "POST", headers: headers(true), body: JSON.stringify(body)} : {headers: headers(), cache: "no-store"});
  const j = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error((j.error && j.error.message) || `HTTP ${r.status}`);
  return j;
}
const bytes = (n) => n >= 1073741824 ? `${gb(n)} GB` : `${fmt(n / 1048576)} MB`;
$("hf-repo").oninput = () => { $("hf-quant").disabled = true; $("hf-quant").innerHTML = "<option>List the repository first</option>"; $("hf-pull").disabled = true; };
$("hf-form").onsubmit = async (e) => {
  e.preventDefault();
  const repo = $("hf-repo").value.trim();
  if (!repo) { $("hf-repo").focus(); return; }
  $("hf-list").disabled = true; $("hf-msg").textContent = "Asking Hugging Face…";
  try {
    const j = await hubCall("api/hub/quants", {repo, token: $("hf-token").value.trim() || undefined});
    // the server's advice for this PC: the largest quant that fits in VRAM and RAM is chosen
    const pick = j.quants.find((q) => q.recommended) || j.quants.find((q) => /Q4_K_M/i.test(q.quant)) || j.quants[0];
    const fitText = {"gpu": "fits in VRAM", "gpu+ram": "VRAM + RAM", "too big": "too big for this PC"};
    $("hf-quant").innerHTML = j.quants.map((q) => `<option value="${esc(q.quant)}"${q === pick ? " selected" : ""}>${esc(q.quant)} · ${bytes(q.size)}${q.files > 1 ? ` · ${q.files} files` : ""}` +
      `${q.fit ? ` · ${fitText[q.fit] || q.fit}` : ""}${q.recommended ? " · recommended (most quality that fits)" : ""}${q.fastest ? " · fastest (all in VRAM)" : ""}</option>`).join("");
    $("hf-quant").disabled = false; $("hf-pull").disabled = false;
    $("hf-msg").textContent = `${j.repo}: ${j.quants.length} quantization${j.quants.length === 1 ? "" : "s"}`;
  } catch (err) { $("hf-msg").textContent = ""; toast("error", "Not listed", String(err.message || err), 8000); }
  $("hf-list").disabled = false;
};
$("hf-pull").onclick = async () => {
  $("hf-pull").disabled = true;
  try {
    await hubCall("api/hub/pull", {repo: $("hf-repo").value.trim(), quant: $("hf-quant").value, token: $("hf-token").value.trim() || undefined});
    hubStatus();
  } catch (err) { $("hf-pull").disabled = false; toast("error", "Not started", String(err.message || err), 8000); }
};
let hubTimer = null, hubWas = null;
async function hubStatus() {
  clearTimeout(hubTimer);
  let j;
  try { j = await hubCall("api/hub/pull"); } catch (e) { return; }
  const running = j.state === "running";
  $("hf-progress").hidden = !running;
  if (running) {
    dlBar("hf", j);
    $("hf-msg").textContent = `Downloading ${j.repo} ${j.quant}`;
    $("hf-pull").disabled = true;
    hubTimer = setTimeout(hubStatus, 1000);
  } else if (hubWas === "running") {
    $("hf-pull").disabled = false;
    $("hf-msg").textContent = j.message || "";
    if (j.state === "done") { toast("success", "Download finished", j.message || "", 10000); loadModels(); }
    else toast("error", "Download failed", j.message || "", 10000);
  }
  hubWas = j.state;
}

// ------------------------------------------------------------------ API calls (the API monitor's /api/requests)
let callsOn = true, callSel = null, callDetail = null, callPane = store.get("call-pane", "output"), calls = [], callsTimer = null;
const secs = (n) => typeof n === "number" ? `${n.toFixed(2)} s` : "–";
const callActive = (r) => !["completed", "error", "disconnected"].includes(r.state);
const callTone = (st) => st === "completed" ? "st-badge--generating" : st === "error" ? "st-badge--error" : st === "disconnected" ? "" : "st-badge--queued";
async function refreshCalls() {
  clearTimeout(callsTimer);
  if (tab !== "calls") return;
  try {
    const r = await fetch("api/requests", {headers: headers(), cache: "no-store"});
    if (r.status === 404) { callsOn = false; $("calls-off").hidden = false; $("calls-list").innerHTML = ""; return; }
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    callsOn = true; $("calls-off").hidden = true;
    const j = await r.json();
    calls = j.requests || [];
    $("calls-keep").textContent = j.persistent
      ? `${calls.length} call${calls.length === 1 ? "" : "s"} · kept across restarts (the newest ${j.kept_on_disk || 2000} on disk)`
      : `${calls.length} calls · not kept across restarts`;
    $("calls-clear").hidden = !calls.length;
    renderCalls();
    if (callSel) await showCall(callSel, true);
  } catch (e) { /* the server restarts: try again */ }
  callsTimer = setTimeout(refreshCalls, 2000);
}
let callsStamp = "";
function renderCalls() {
  const q = $("calls-search").value.toLowerCase(), f = $("calls-filter").value;
  const list = calls.filter((r) => `${r.id} ${r.path} ${r.model} ${r.machine || ""}`.toLowerCase().includes(q) && (f === "all" || (f === "active" ? callActive(r) : r.state === f)));
  const stamp = JSON.stringify([list, callSel]);
  if (stamp === callsStamp) return;
  callsStamp = stamp;
  $("calls-list").innerHTML = list.length ? list.map((r) => {
    const sp = r.timings && r.timings.predicted_per_second;
    return `<button type="button" class="call-item" data-call="${esc(r.id)}" aria-current="${r.id === callSel}">` +
      `<span class="call-item__top"><span>${callWhen(r.started_at)}</span><span class="st-badge ${callTone(r.state)}">${esc(r.state)}</span></span>` +
      `<span class="call-item__path">POST ${esc(r.path)}</span>` +
      `<span class="call-item__meta">${esc(r.model || "")}${r.machine ? ` · on ${esc(r.machine)}` : ""} · ${secs(r.wallclock_s)}${sp ? ` · ${sp.toFixed(1)} tok/s` : ""}` +
      `${r.stream ? " · stream" : ""}${r.http_status && r.http_status !== 200 ? ` · HTTP ${r.http_status}` : ""}</span></button>`;
  }).join("") : `<p class="muted small">${calls.length ? "No call matches." : "No API calls yet: they appear here as clients send them."}</p>`;
}
$("calls-list").addEventListener("click", (e) => { const b = e.target.closest("[data-call]"); if (b) showCall(b.dataset.call); });
$("calls-search").oninput = renderCalls; $("calls-filter").onchange = renderCalls;
// a call from another day shows its date too (the list is kept across restarts)
function callWhen(t) {
  const d = new Date(t * 1000);
  return d.toDateString() === new Date().toDateString() ? d.toLocaleTimeString()
    : d.toLocaleDateString([], {day: "numeric", month: "short"}) + " " + d.toLocaleTimeString([], {hour: "2-digit", minute: "2-digit"});
}
$("calls-clear").onclick = async () => {
  if (!confirm("Clear all recorded API calls? They are removed here and from the disk, and cannot be brought back.")) return;
  try {
    const r = await fetch("api/requests/clear", {method: "POST", headers: headers(true), body: "{}"});
    if (!r.ok) throw new Error(((await r.json().catch(() => ({}))).error || {}).message || `HTTP ${r.status}`);
    const n = (await r.json()).cleared;
    callSel = null; calls = []; callsStamp = ""; renderCalls();
    toast("success", "Cleared", `${n} call${n === 1 ? "" : "s"} removed.`);
    refreshCalls();
  } catch (e) { toast("error", "Not cleared", String(e.message || e), 6000); }
};
async function showCall(id, quiet = false) {
  callSel = id; if (!quiet) renderCalls();
  let v;
  try { v = await (await fetch(`api/requests?id=${encodeURIComponent(id)}`, {headers: headers(), cache: "no-store"})).json(); } catch (e) { return; }
  if (callSel !== id || !v || v.error && !v.id) return;
  callDetail = v;
  $("calls-empty").hidden = true; $("call-body").hidden = false;
  $("call-title").textContent = `${v.id} · ${v.path}`;
  $("call-state").textContent = v.state; $("call-state").className = `st-badge ${callTone(v.state)}`;
  const u = v.usage || {};
  const cell = (k, val) => `<div><span class="muted small">${k}</span><b>${esc(val)}</b></div>`;
  $("call-facts").innerHTML = [
    cell("Started", new Date(v.started_at * 1000).toLocaleTimeString()),
    cell("Wall time", secs(v.wallclock_s ?? (Date.now() / 1000 - v.started_at))),
    cell("Load", secs(v.load_s)), cell("Queue", secs(v.queue_s)), cell("First token", secs(v.first_token_s)),
    cell("Prompt", u.prompt_tokens ?? u.input_tokens ?? "–"), cell("Output", u.completion_tokens ?? u.output_tokens ?? "–"),
    cell("Speed", v.timings && v.timings.predicted_per_second ? `${v.timings.predicted_per_second.toFixed(1)} tok/s` : "–"),
    cell("Format", v.response_format || "text"),
  ].join("") + (v.error ? `<div class="call-error">${esc(v.error.message || "")}</div>` : "");
  callContent();
}
function callContent() {
  for (const b of $("call-tabs").children) b.setAttribute("aria-selected", String(b.dataset.p === callPane));
  if (!callDetail) return;
  let t = callDetail[callPane] || (callPane === "response" && callDetail.stream ? "A streamed response: see Output." : "Nothing.");
  try { t = JSON.stringify(JSON.parse(t), null, 2); } catch (e) { /* plain text */ }
  if (callDetail[`${callPane}_truncated`]) t += "\n\n[the monitor kept the first 256K characters; the client got all of it]";
  if ($("call-content").textContent !== t) $("call-content").textContent = t;
}
for (const b of $("call-tabs").children) b.onclick = () => { callPane = b.dataset.p; store.set("call-pane", callPane); callContent(); };

// ------------------------------------------------------------------ the canvas: what an answer makes, beside the chat
// Its controls follow what it shows (data-mode):
//   html    a page from a code block: Preview, Code, and Console when the page has issues (they can go back to the
//           model). Only a refresh button: no address bar.
//   flow    a Mermaid diagram (a ```mermaid block, or a flow the model drew because it was asked how something works):
//           Flow, Source, Sketch; exports to Markdown, PNG, PDF, and GIF when the arrows are animated.
//   python  a run on this PC (POST /api/run, bubblewrap sandbox, only on a click): Output, Code.
//   web     another site (a link in an answer): back, forward, refresh, an address bar, open in a new tab.
// Pages run in sandboxed frames without this page's origin: they cannot reach the server's API or this browser's
// storage. Our own pages go in inline (srcdoc) into a fresh frame each time; they also get an address on the server
// (/preview/<id>, CSP sandbox) for opening in their own tab.
const SANDBOX_PAGE = "allow-scripts allow-forms allow-modals allow-popups allow-downloads";
const CONSOLE_SHIM = `<script>(function(){var P=function(t,a){try{parent.postMessage({__am2:1,t:t,a:Array.prototype.map.call(a,function(x){` +
  `try{return typeof x==="string"?x:x instanceof Error?x.stack||String(x):JSON.stringify(x)}catch(e){return String(x)}}).join(" ")},"*")}catch(e){}};` +
  `["log","info","warn","error","debug"].forEach(function(k){var o=console[k];console[k]=function(){P(k,arguments);return o.apply(console,arguments)}});` +
  `addEventListener("error",function(e){P("error",[(e.message||"error")+(e.lineno?" (line "+e.lineno+(e.colno?":"+e.colno:"")+")":"")])});` +
  `addEventListener("unhandledrejection",function(e){P("error",["Unhandled promise rejection: "+(e.reason&&e.reason.message||e.reason)])});})();</script>`;
function instrument(html) {
  const m = html.match(/<head[^>]*>/i) || html.match(/<html[^>]*>/i) || html.match(/<!doctype[^>]*>/i);
  return m ? html.slice(0, m.index + m[0].length) + CONSOLE_SHIM + html.slice(m.index + m[0].length) : CONSOLE_SHIM + html;
}
// signs that a model stopped before finishing the page
function cutOff(html) {
  const why = [];
  const open = (html.match(/<script\b/gi) || []).length, close = (html.match(/<\/script>/gi) || []).length;
  if (open > close) why.push("a <script> is never closed, so none of its code runs");
  if (/<html\b/i.test(html) && !/<\/html>/i.test(html)) why.push("there is no </html>");
  if ((html.match(/<svg\b/gi) || []).length > (html.match(/<\/svg>/gi) || []).length) why.push("an <svg> is never closed");
  return why;
}

let cv = null;                                       // {mode, code, result, html, title}
let tabNow = "page";
const MODE_TAB = {html: "page", python: "output", flow: "flow", web: "page"};
function setMode(mode) {
  const c = $("canvas");
  c.dataset.mode = mode;
  for (const el of c.querySelectorAll('[class*="m-"]')) el.hidden = !el.classList.contains(`m-${mode}`);
  $("tab-console").hidden = !(mode === "html" && issues.length);
  $("canvas-tabs").hidden = mode === "web";
  $("canvas").hidden = false;
}
function canvasTab(v) {
  tabNow = v;
  for (const b of $("canvas-tabs").querySelectorAll("[data-v]")) b.setAttribute("aria-selected", String(b.dataset.v === v));
  for (const p of document.querySelectorAll(".canvas__pane")) p.classList.toggle("on", p.dataset.pane === v);
  $("canvas-ask").hidden = !(v === "output" && cv && cv.result);
  if (v === "flow") flowShow();
  if (v === "sketch") { wbRender(); note("Sketch: drag to draw; Erase removes what you click; Attach to chat sends it as a picture. Kept in this browser."); }
  if (v === "source") note("Edit the Mermaid source; the Flow redraws.");
}
for (const b of $("canvas-tabs").querySelectorAll("[data-v]")) b.onclick = () => canvasTab(b.dataset.v);
const note = (t) => { $("canvas-note").textContent = t; };

// ---- the page frame (html and web)
function newFrame(sandbox) {
  const old = $("canvas-frame"), f = document.createElement("iframe");
  f.className = "canvas__frame"; f.id = "canvas-frame"; f.title = "Page";
  f.setAttribute("sandbox", sandbox); f.setAttribute("referrerpolicy", "no-referrer");
  old.replaceWith(f);
  return f;
}
async function previewUrl(html) {
  try {
    const r = await api("api/preview", {method: "POST", headers: headers(true), body: JSON.stringify({html})});
    if (r.ok) return (await r.json()).url;
  } catch (e) { /* an older server */ }
  return null;
}
function showHtml() {
  clearConsole();
  for (const w of cv.hints || []) issue("hint", w);
  newFrame(SANDBOX_PAGE).srcdoc = cv.html;
}
$("cb-reload").onclick = () => { if (!cv) return; if (cv.mode === "html") showHtml(); else if (cv.mode === "web") loadWeb(); };

// ---- the console: everything the page logs; the tab shows only when there are issues
let issues = [], conLines = [];
function clearConsole() { issues = []; conLines = []; $("canvas-console").innerHTML = ""; $("tab-console").hidden = true; }
function conLine(t, text) {
  conLines.push({t, text});
  const d = document.createElement("div"); d.className = "con-line"; d.dataset.t = t; d.textContent = text;
  $("canvas-console").appendChild(d);
  if (conLines.length > 500) { conLines.shift(); $("canvas-console").firstChild.remove(); }
}
function issue(t, text) {
  conLine(t, text);
  issues.push({t, text});
  if (cv && cv.mode === "html") {
    $("tab-console").hidden = false;
    $("console-count").textContent = issues.length;
    note(`The page has ${issues.length} issue${issues.length === 1 ? "" : "s"}: see Console.`);
  }
}
window.addEventListener("message", (e) => {
  const f = $("canvas-frame");
  if (e.data && e.data.__am2 && f && e.source === f.contentWindow) {
    if (e.data.t === "error" || e.data.t === "warn") issue(e.data.t, e.data.a); else conLine(e.data.t, e.data.a);
  }
  if (e.data && e.data.__am2dg && e.source === $("dg-frame").contentWindow) flowMessage(e.data);
});
$("console-send").onclick = () => {
  if (!issues.length) return;
  const list = issues.slice(0, 30).map((x) => `- ${x.t === "hint" ? "" : x.t + ": "}${x.text.slice(0, 500)}`).join("\n");
  $("input").value = `The page you wrote has ${issues.length === 1 ? "an issue" : "issues"} in the browser:\n${list}\n\n` +
    "Please fix ${it} and send the whole corrected file in one html block.".replace("${it}", issues.length === 1 ? "it" : "them");
  autosize(); $("input").focus();
  toast("info", "Issues are in the message box", "Send it to ask the model for a fix.");
};

// ---- opening something
async function openCanvas(kind, code) {
  if (kind === "mermaid") { openFlow(code); return; }
  cv = {mode: kind, code, result: null};
  $("canvas-code").textContent = code;
  if (kind === "python") {
    $("canvas-title").textContent = "Python";
    setMode("python"); canvasTab("output"); runCanvas(); return;
  }
  cv.title = (code.match(/<title>([^<]{1,80})<\/title>/i) || [, "Page preview"])[1];
  cv.hints = cutOff(code).map((w) => `This code looks cut off: ${w}. The model stopped before finishing the page.`);
  cv.html = instrument(code);
  $("canvas-title").textContent = cv.title;
  setMode("html");
  showHtml();
  canvasTab("page");
  if (!issues.length) note("Sandboxed: scripts run, but the page cannot reach Prastara or this browser's data.");
  cv.url = await previewUrl(cv.html);                // for opening it in its own tab later
}

// ---- python
async function runCanvas() {
  if (!cv || cv.mode !== "python") return;
  const out = $("canvas-output");
  canvasTab("output");
  $("canvas-run").disabled = true;
  out.innerHTML = `<div class="run-status"><span class="st-badge st-badge--reading">Running</span><span class="muted">on this PC, in a sandbox</span></div>`;
  note("");
  try {
    const r = await api("api/run", {method: "POST", headers: headers(true), body: JSON.stringify({language: "python", code: cv.code})});
    const j = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error((j.error && j.error.message) || `HTTP ${r.status}`);
    cv.result = j;
    renderRun(j);
  } catch (e) {
    out.innerHTML = `<div class="run-status"><span class="st-badge st-badge--error">Not run</span></div><pre class="run-stream run-stream--err"></pre>`;
    out.querySelector("pre").textContent = String(e.message || e);
  }
  $("canvas-run").disabled = false;
  canvasTab("output");
}
const b64text = (d) => new TextDecoder().decode(Uint8Array.from(atob(d), (c) => c.charCodeAt(0)));
function renderRun(j) {
  const out = $("canvas-output");
  const ok = j.exit_code === 0 && !j.timed_out;
  out.innerHTML = `<div class="run-status"><span class="st-badge ${ok ? "st-badge--generating" : "st-badge--error"}">${j.timed_out ? "Time limit" : ok ? "Done" : `Exit code ${j.exit_code}`}</span>` +
    `<span class="muted">${j.duration_s.toFixed(2)} s${j.files.length ? ` · ${j.files.length} file${j.files.length === 1 ? "" : "s"}` : ""}${j.truncated ? " · output cut at 200 KB" : ""}</span></div>`;
  const stream = (label, text, err) => {
    if (!text) return;
    const l = document.createElement("span"); l.className = "run-label"; l.textContent = label;
    const p = document.createElement("pre"); p.className = "run-stream" + (err ? " run-stream--err" : ""); p.textContent = text;
    out.append(l, p);
  };
  stream("Output", j.stdout, false);
  stream("Errors", j.stderr, true);
  if (!j.stdout && !j.stderr && !j.files.length) stream("Output", "(nothing printed)", false);
  for (const f of j.files) {
    const box = document.createElement("div"); box.className = "run-file";
    const row = document.createElement("div"); row.className = "run-file__row";
    const name = document.createElement("b"); name.className = "mono"; name.textContent = f.name;
    const size = document.createElement("span"); size.className = "muted"; size.textContent = f.size >= 1048576 ? `${fmt(f.size / 1048576, 1)} MB` : `${fmt(f.size / 1024, 1)} KB`;
    row.append(name, size);
    if (f.data) {
      const a = document.createElement("a"); a.className = "st-btn st-btn--secondary"; a.style.height = "30px"; a.textContent = "Download";
      a.download = f.name.split("/").pop(); a.href = `data:${f.mime};base64,${f.data}`; row.append(a);
    } else if (f.note) { const n = document.createElement("span"); n.className = "muted"; n.textContent = f.note; row.append(n); }
    box.append(row);
    if (f.data && f.mime.startsWith("image/")) { const im = document.createElement("img"); im.src = `data:${f.mime};base64,${f.data}`; im.alt = f.name; box.append(im); }
    if (f.data && f.mime === "text/html") {
      const b = document.createElement("button"); b.className = "st-btn st-btn--secondary"; b.style.height = "30px"; b.textContent = "Preview";
      b.onclick = () => openCanvas("html", b64text(f.data)); row.append(b);
    }
    if (f.data && /^(text\/(csv|plain)|application\/json)$/.test(f.mime) && f.size < 65536) {
      const p = document.createElement("pre"); p.className = "run-stream"; p.textContent = b64text(f.data); box.append(p);
    }
    out.append(box);
  }
  note("Ran in a sandbox: no network, home folders hidden, system read-only.");
}
$("canvas-run").onclick = runCanvas;
$("canvas-ask").onclick = () => {
  if (!cv || !cv.result) return;
  const j = cv.result, cut = (t) => (t.length > 6000 ? t.slice(0, 6000) + "\n[...]" : t);
  let t = `I ran the code. Exit code ${j.timed_out ? "(time limit)" : j.exit_code}.`;
  if (j.stdout) t += `\n\nOutput:\n\`\`\`\n${cut(j.stdout)}\n\`\`\``;
  if (j.stderr) t += `\n\nErrors:\n\`\`\`\n${cut(j.stderr)}\n\`\`\``;
  if (j.files.length) t += `\n\nFiles written: ${j.files.map((f) => f.name).join(", ")}`;
  $("input").value = t + "\n\n"; autosize(); $("input").focus();
};

// ---- another site (a link in an answer): the only mode with an address bar
const webNav = {list: [], i: -1};
function loadWeb() {
  const u = webNav.list[webNav.i];
  if (!u) return;
  $("cb-url").value = u;
  // another origin keeps its own origin (its cookies and storage work); this server's never does
  const foreign = new URL(u).origin !== location.origin;
  newFrame(SANDBOX_PAGE + (foreign ? " allow-same-origin" : "")).src = u;
  $("cb-back").disabled = webNav.i <= 0; $("cb-fwd").disabled = webNav.i >= webNav.list.length - 1;
  $("web-hint").hidden = false;
  note("Another site, inside the canvas. Ctrl-click a link to open it in a browser tab instead.");
}
function openWeb(url) {
  cv = {mode: "web", code: ""};
  webNav.list = webNav.list.slice(0, webNav.i + 1); webNav.list.push(url); webNav.i = webNav.list.length - 1;
  setMode("web"); canvasTab("page"); loadWeb();
}
$("cb-back").onclick = () => { if (webNav.i > 0) { webNav.i--; loadWeb(); } };
$("cb-fwd").onclick = () => { if (webNav.i < webNav.list.length - 1) { webNav.i++; loadWeb(); } };
$("cb-form").onsubmit = (ev) => {
  ev.preventDefault();
  let u = $("cb-url").value.trim();
  if (!u) return;
  if (!/^https?:\/\//i.test(u)) u = /\s/.test(u) || !/\./.test(u) ? `https://duckduckgo.com/html/?q=${encodeURIComponent(u)}`
                                                                 : (/^(localhost|127\.|\[::1\])/.test(u) ? "http://" : "https://") + u;
  openWeb(u);
};
const openTab = () => { const u = cv && cv.mode === "web" ? webNav.list[webNav.i] : cv && cv.url; if (u) window.open(u, "_blank", "noopener,noreferrer"); };
$("cb-open").onclick = openTab;
$("web-hint-open").onclick = openTab;
// links in answers open in the canvas; Ctrl/Cmd/Shift-click or the middle button keep the browser's own tab
$("chat").addEventListener("click", (e) => {
  const a = e.target.closest(".st-msg a[href^='http']");
  if (!a || e.ctrlKey || e.metaKey || e.shiftKey || e.button !== 0) return;
  e.preventDefault(); e.stopPropagation();
  openWeb(a.href);
}, true);

$("canvas-close").onclick = () => { $("canvas").hidden = true; newFrame(SANDBOX_PAGE); };
$("canvas-wide").onclick = () => { const c = $("canvas"); c.dataset.wide = String(c.dataset.wide !== "true"); $("canvas-wide").title = c.dataset.wide === "true" ? "Back beside the chat" : "Full width"; };
function save(blob, name) {
  const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = name; a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 5000);
}

// ---- resizing: drag the left edge; the width is kept in this browser
(function () {
  const c = $("canvas"), grip = $("canvas-grip");
  const w = store.get("canvas-width", null);
  if (w) c.style.setProperty("--canvas-w", `${w}px`);
  grip.addEventListener("pointerdown", (e) => {
    e.preventDefault(); try { grip.setPointerCapture(e.pointerId); } catch (err) { /* not a live pointer */ }
    grip.classList.add("dragging"); document.body.classList.add("resizing");
    const right = c.getBoundingClientRect().right;
    const side = $("chats").offsetParent ? $("chats").getBoundingClientRect().width : 0;   // the chat keeps at least 360 px
    const max = Math.max(320, c.parentElement.getBoundingClientRect().width - side - 360);
    const move = (ev) => c.style.setProperty("--canvas-w", `${Math.round(Math.max(320, Math.min(right - ev.clientX, max)))}px`);
    const up = () => {
      grip.removeEventListener("pointermove", move); grip.removeEventListener("pointerup", up);
      grip.classList.remove("dragging"); document.body.classList.remove("resizing");
      store.set("canvas-width", parseInt(c.style.getPropertyValue("--canvas-w"), 10) || null);
    };
    grip.addEventListener("pointermove", move); grip.addEventListener("pointerup", up);
  });
  grip.ondblclick = () => { c.style.removeProperty("--canvas-w"); store.set("canvas-width", null); };
})();

// ---- flows: Mermaid, drawn in a sandboxed frame with the library inline (the frame loads nothing)
const DIAGRAMS = {
  flow: "flowchart TD\n  A([Request arrives]) --> B{Authorized?}\n  B -- no --> X[401 error]\n  B -- yes --> C{Model loaded?}\n  C -- no --> L[Load the engine] --> D\n  C -- yes --> D[Build the prompt]\n  D --> E[Generate tokens]\n  E --> F([Stream the answer])",
  data: "%% animate\nflowchart LR\n  U[Browser] -->|chat request| S[Prastara]\n  S -->|token ids| E[(Engine)]\n  E -->|KV cache| G[GPU VRAM]\n  E -->|experts| R[System RAM]\n  E -->|tokens| S\n  S -->|SSE stream| U",
  seq: "sequenceDiagram\n  participant B as Browser\n  participant S as Prastara\n  participant E as Engine\n  B->>S: POST /v1/chat/completions\n  S->>E: GEN prompt ids\n  loop each token\n    E-->>S: TOK id\n    S-->>B: data: delta\n  end\n  E-->>S: DONE timings\n  S-->>B: [DONE]",
  state: "stateDiagram-v2\n  [*] --> Idle\n  Idle --> Reading: request\n  Reading --> Generating: prompt read\n  Generating --> Idle: done\n  Generating --> Idle: stopped\n  Reading --> Error: too long\n  Error --> Idle",
  class: "classDiagram\n  class Manager {\n    +models()\n    +load(id)\n    +unload()\n  }\n  class Engine {\n    +generate(ids)\n    +stop()\n  }\n  class Server\n  Server --> Manager\n  Manager --> Engine : drives",
  machine: "%% animate\nflowchart LR\n  subgraph Input\n    A[Camera] --> B[Frame grabber]\n  end\n  subgraph Processing\n    B --> C[Resize] --> D[Vision encoder]\n    D --> E[Language model]\n  end\n  subgraph Output\n    E --> F[Answer]\n    E --> G[(Log)]\n  end",
};
const animated = (src) => /^\s*%%\s*animate/m.test(src);
let mermaidJs = null;
async function mermaidSource() {
  if (!mermaidJs) mermaidJs = (await (await fetch("web/vendor/mermaid.min.js")).text()).replace(/<\/script/gi, "<\\/script").replace(/<!--/g, "<\\!--");
  return mermaidJs;
}
function flowColors() {
  const dark = document.documentElement.dataset.theme === "dark";
  return {dark, bg: dark ? "#151B23" : "#FFFFFF", ink: dark ? "#E6EDF3" : "#1A2230"};
}
// labels as SVG text (no foreignObject), so the picture can be drawn onto a canvas for PNG, PDF and GIF
function flowDoc(lib) {
  const {dark, bg, ink} = flowColors();
  const css = `html,body{margin:0;height:100%;background:${bg};color:${ink};font-family:system-ui,sans-serif}` +
    `#v{width:100%;height:100%;overflow:hidden;cursor:grab;display:flex;align-items:center;justify-content:center}#v svg{max-width:none!important;flex:none}` +
    `#e{position:absolute;left:12px;right:12px;bottom:12px;padding:10px;border-radius:8px;background:#FDE3E1;color:#A8281E;font:12px ui-monospace,monospace;white-space:pre-wrap;display:none}` +
    `.anim .flowchart-link,.anim .edgePath path,.anim .messageLine0,.anim .messageLine1,.anim .transition{stroke-dasharray:7 5;animation:am2dash .9s linear infinite}@keyframes am2dash{to{stroke-dashoffset:-24}}` +
    `#z{position:absolute;right:10px;top:10px;font:11px system-ui;opacity:.55}`;
  const js = `mermaid.initialize({startOnLoad:false,theme:${JSON.stringify(dark ? "dark" : "default")},securityLevel:"strict",fontFamily:"system-ui,sans-serif",htmlLabels:false,flowchart:{htmlLabels:false},class:{htmlLabels:false}});` +
    `var v=document.getElementById("v"),er=document.getElementById("e"),s=1,x=0,y=0,n=0;` +
    `function t(){var g=v.querySelector("svg");if(g)g.style.transform="translate("+x+"px,"+y+"px) scale("+s+")"}` +
    `function fit(){var g=v.querySelector("svg");if(!g||!g.viewBox||!g.viewBox.baseVal)return;var b=g.viewBox.baseVal;if(!b.width)return;g.setAttribute("width",b.width);g.setAttribute("height",b.height);` +
    `s=Math.min((v.clientWidth-32)/b.width,(v.clientHeight-32)/b.height,1.5);x=0;y=0;t()}` +
    `v.addEventListener("wheel",function(e){e.preventDefault();s=Math.min(6,Math.max(.2,s*(e.deltaY<0?1.1:.9)));t()},{passive:false});` +
    `var d=null;v.onpointerdown=function(e){d=[e.clientX-x,e.clientY-y];v.setPointerCapture(e.pointerId)};v.onpointermove=function(e){if(d){x=e.clientX-d[0];y=e.clientY-d[1];t()}};v.onpointerup=function(){d=null};` +
    `v.ondblclick=fit;addEventListener("resize",fit);` +
    `async function r(src){try{var o=await mermaid.render("d"+(++n),src);v.innerHTML=o.svg;v.className=/^\\s*%%\\s*animate/m.test(src)?"anim":"";er.style.display="none";fit();` +
    `parent.postMessage({__am2dg:1,ok:true},"*")}catch(e){er.textContent=String(e.message||e);er.style.display="block";parent.postMessage({__am2dg:1,ok:false,error:String(e.message||e)},"*")}}` +
    `addEventListener("message",function(e){if(!e.data)return;if(typeof e.data.src==="string")r(e.data.src);` +
    `if(e.data.exportSvg){var g=v.querySelector("svg");if(!g){parent.postMessage({__am2dg:1,svg:null},"*");return}var c=g.cloneNode(true);c.removeAttribute("style");` +
    `c.setAttribute("xmlns","http://www.w3.org/2000/svg");var b=g.viewBox.baseVal;parent.postMessage({__am2dg:1,svg:c.outerHTML,w:b.width,h:b.height},"*")}});` +
    `parent.postMessage({__am2dg:1,ready:true},"*");`;
  return `<!doctype html><html><head><meta charset="utf-8"><title>Flow</title><style>${css}</style><script>${lib}<\/script></head>` +
    `<body><div id="v"></div><div id="e"></div><div id="z">scroll: zoom · drag: move · double-click: fit</div><script>${js}<\/script></body></html>`;
}
let dgReady = false, dgTheme = null, dgTimer = null, svgWait = null;
async function flowFrame() {
  const theme = document.documentElement.dataset.theme;
  if (dgTheme === theme) return;
  dgTheme = theme; dgReady = false;
  try { $("dg-frame").srcdoc = flowDoc(await mermaidSource()); }
  catch (e) { dgTheme = null; note("The diagram library did not load: " + (e.message || e)); }
}
function flowRender() { if (dgReady) $("dg-frame").contentWindow.postMessage({src: $("dg-src").value}, "*"); }
function flowMessage(d) {
  if (d.ready) { dgReady = true; flowRender(); return; }
  if ("svg" in d) { if (svgWait) { svgWait(d); svgWait = null; } return; }
  if (tabNow === "flow") note(d.ok ? `Scroll to zoom, drag to move.${animated($("dg-src").value) ? " The arrows are animated: export a GIF to keep that." : ""}`
                                   : "The diagram has an error (shown in red); fix it under Source.");
}
function flowShow() { flowFrame(); flowRender(); $("export-gif").hidden = !animated($("dg-src").value); }
function openFlow(src) {
  cv = {mode: "flow", code: src};
  $("dg-src").value = src; store.set("board-diagram", src);
  const first = (src.match(/^\s*(?:%%[^\n]*\n\s*)*(\w+)/) || [, "Flow"])[1];
  $("canvas-title").textContent = {flowchart: "Flow", graph: "Flow", sequenceDiagram: "Sequence", stateDiagram: "States", "stateDiagram-v2": "States",
                                   classDiagram: "Structure", erDiagram: "Data model", gantt: "Timeline", mindmap: "Mind map"}[first] || "Flow";
  setMode("flow"); canvasTab("flow");
}
$("dg-src").addEventListener("input", () => { if (cv && cv.mode === "flow") cv.code = $("dg-src").value; store.set("board-diagram", $("dg-src").value); clearTimeout(dgTimer); dgTimer = setTimeout(flowRender, 350); });
$("dg-template").onchange = () => { const t = DIAGRAMS[$("dg-template").value]; if (t) { $("dg-src").value = t; store.set("board-diagram", t); flowRender(); } $("dg-template").value = ""; };
$("dg-ask").onclick = () => { $("input").value = `Explain this diagram step by step:\n\n\`\`\`mermaid\n${$("dg-src").value}\n\`\`\`\n\n`; autosize(); $("input").focus(); };
$("dg-src").value = store.get("board-diagram", DIAGRAMS.flow);

// ---- flow exports: Markdown, PNG, PDF (static), GIF (animated arrows)
function flowSvg() {
  return new Promise((ok, fail) => {
    if (!dgReady) { fail(new Error("the flow is not drawn yet")); return; }
    svgWait = (d) => (d.svg ? ok(d) : fail(new Error("nothing is drawn")));
    $("dg-frame").contentWindow.postMessage({exportSvg: true}, "*");
    setTimeout(() => { if (svgWait) { svgWait = null; fail(new Error("the flow did not answer")); } }, 4000);
  });
}
async function svgToCanvas(svg, w, h, extraCss = "", scale = 2) {
  const {bg} = flowColors(), pad = 24;
  const inner = svg.replace(/<svg\b([^>]*)>/, (m0, a) => `<svg${a.replace(/\s(width|height)="[^"]*"/g, "")} width="${w}" height="${h}" x="${pad}" y="${pad}">` +
                                                       (extraCss ? `<style>${extraCss}</style>` : ""));
  const W = w + 2 * pad, H = h + 2 * pad;
  const doc = `<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}"><rect width="100%" height="100%" fill="${bg}"/>${inner}</svg>`;
  const img = new Image();
  img.src = "data:image/svg+xml;charset=utf-8," + encodeURIComponent(doc);
  await img.decode();
  const c = document.createElement("canvas"); c.width = Math.round(W * scale); c.height = Math.round(H * scale);
  const g = c.getContext("2d"); g.scale(scale, scale); g.drawImage(img, 0, 0);
  return c;
}
function pdfFromJpeg(jpeg, pxW, pxH, scale) {
  const enc = new TextEncoder(), parts = [], offsets = [];
  let len = 0;
  const put = (x) => { const b = typeof x === "string" ? enc.encode(x) : x; parts.push(b); len += b.length; };
  const w = (pxW / scale) * 0.75, h = (pxH / scale) * 0.75;           // CSS px -> points
  const content = `q ${w.toFixed(2)} 0 0 ${h.toFixed(2)} 0 0 cm /Im0 Do Q`;
  put("%PDF-1.4\n%\xE2\xE3\xCF\xD3\n");
  const obj = (n, body) => { offsets[n] = len; put(`${n} 0 obj\n`); for (const b of [].concat(body)) put(b); put("\nendobj\n"); };
  obj(1, "<< /Type /Catalog /Pages 2 0 R >>");
  obj(2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
  obj(3, `<< /Type /Page /Parent 2 0 R /MediaBox [0 0 ${w.toFixed(2)} ${h.toFixed(2)}] /Resources << /XObject << /Im0 4 0 R >> >> /Contents 5 0 R >>`);
  obj(4, [`<< /Type /XObject /Subtype /Image /Width ${pxW} /Height ${pxH} /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode /Length ${jpeg.length} >>\nstream\n`, jpeg, "\nendstream"]);
  obj(5, `<< /Length ${content.length} >>\nstream\n${content}\nendstream`);
  const xref = len;
  put(`xref\n0 6\n0000000000 65535 f \n${[1, 2, 3, 4, 5].map((n) => String(offsets[n]).padStart(10, "0") + " 00000 n \n").join("")}`);
  put(`trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n${xref}\n%%EOF\n`);
  return new Blob(parts, {type: "application/pdf"});
}
// a small GIF89a encoder: a fixed 256-colour palette (a 6×6×6 cube and 40 greys suits flat diagrams), LZW, looping
function gifEncode(frames, w, h, delayCs) {
  const pal = new Uint8Array(768);
  let k = 0;
  for (let r = 0; r < 6; r++) for (let g = 0; g < 6; g++) for (let b = 0; b < 6; b++) { pal[k * 3] = r * 51; pal[k * 3 + 1] = g * 51; pal[k * 3 + 2] = b * 51; k++; }
  for (let i = 0; i < 40; i++) { const v = Math.round(i * 255 / 39); pal[k * 3] = pal[k * 3 + 1] = pal[k * 3 + 2] = v; k++; }
  const index = (r, g, b) => {
    const cr = Math.round(r / 51), cg = Math.round(g / 51), cb = Math.round(b / 51);
    const dc = (r - cr * 51) ** 2 + (g - cg * 51) ** 2 + (b - cb * 51) ** 2;
    const gi = Math.round(((r + g + b) / 3) * 39 / 255), gv = Math.round(gi * 255 / 39);
    return (r - gv) ** 2 + (g - gv) ** 2 + (b - gv) ** 2 < dc ? 216 + gi : cr * 36 + cg * 6 + cb;
  };
  const out = [];
  const b8 = (v) => out.push(v & 255), b16 = (v) => { b8(v); b8(v >> 8); }, str = (s) => { for (const ch of s) b8(ch.charCodeAt(0)); };
  str("GIF89a"); b16(w); b16(h); b8(0xF7); b8(0); b8(0);
  for (const v of pal) b8(v);
  b8(0x21); b8(0xFF); b8(11); str("NETSCAPE2.0"); b8(3); b8(1); b16(0); b8(0);
  for (const rgba of frames) {
    const px = new Uint8Array(w * h);
    for (let i = 0, j = 0; i < px.length; i++, j += 4) px[i] = index(rgba[j], rgba[j + 1], rgba[j + 2]);
    b8(0x21); b8(0xF9); b8(4); b8(0); b16(delayCs); b8(0); b8(0);
    b8(0x2C); b16(0); b16(0); b16(w); b16(h); b8(0);
    const data = lzw(px, 8);
    b8(8);
    for (let i = 0; i < data.length; i += 255) { const n = Math.min(255, data.length - i); b8(n); for (let q = 0; q < n; q++) out.push(data[i + q]); }
    b8(0);
  }
  b8(0x3B);
  return new Blob([new Uint8Array(out)], {type: "image/gif"});
}
function lzw(px, min) {
  const clear = 1 << min, eoi = clear + 1, bytes = [];
  let size = min + 1, maxcode = (1 << size) - 1, next = eoi + 1, cur = 0, nbits = 0, reset = false;
  const dict = new Map();
  const emit = (code) => {
    cur |= code << nbits; nbits += size;
    while (nbits >= 8) { bytes.push(cur & 255); cur >>>= 8; nbits -= 8; }
    if (reset) { size = min + 1; maxcode = (1 << size) - 1; reset = false; }
    else if (next > maxcode) { size++; maxcode = size === 12 ? 4096 : (1 << size) - 1; }
  };
  emit(clear);
  let prefix = px[0];
  for (let i = 1; i < px.length; i++) {
    const c = px[i], key = prefix * 256 + c, hit = dict.get(key);
    if (hit !== undefined) { prefix = hit; continue; }
    emit(prefix);
    if (next < 4096) dict.set(key, next++);
    else { dict.clear(); next = eoi + 1; reset = true; emit(clear); }
    prefix = c;
  }
  emit(prefix); emit(eoi);
  if (nbits > 0) bytes.push(cur & 255);
  return bytes;
}
const flowName = () => ($("canvas-title").textContent || "flow").toLowerCase().replace(/[^a-z0-9]+/g, "-");
async function exportFlow(kind) {
  const src = $("dg-src").value;
  if (kind === "md") {
    const title = chats.find((c) => c.id === current);
    save(new Blob([`# ${$("canvas-title").textContent}${title && title.title ? ` — ${title.title}` : ""}\n\n\`\`\`mermaid\n${src}\n\`\`\`\n`], {type: "text/markdown"}), `${flowName()}.md`);
    return;
  }
  try {
    const d = await flowSvg();
    if (kind === "png") { const c = await svgToCanvas(d.svg, d.w, d.h); c.toBlob((b) => save(b, `${flowName()}.png`), "image/png"); }
    if (kind === "pdf") {
      const c = await svgToCanvas(d.svg, d.w, d.h);
      const jpeg = Uint8Array.from(atob(c.toDataURL("image/jpeg", 0.92).split(",")[1]), (ch) => ch.charCodeAt(0));
      save(pdfFromJpeg(jpeg, c.width, c.height, 2), `${flowName()}.pdf`);
    }
    if (kind === "gif") {
      note("Making the GIF…");
      const N = 12, frames = [];
      let W = 0, H = 0;
      const sel = ".flowchart-link,.edgePath path,.messageLine0,.messageLine1,.transition";
      for (let f = 0; f < N; f++) {   // the arrows' dashes moved one step per frame: 12 px a loop, as on screen
        const c = await svgToCanvas(d.svg, d.w, d.h, `${sel}{stroke-dasharray:7 5!important;stroke-dashoffset:${-f}px!important;animation:none!important}`, 1);
        W = c.width; H = c.height;
        frames.push(c.getContext("2d").getImageData(0, 0, W, H).data);
      }
      save(gifEncode(frames, W, H, 7), `${flowName()}.gif`);
      note("GIF saved: the animated arrows, looping.");
    }
  } catch (e) { toast("error", "Not exported", String(e.message || e), 6000); }
}
for (const b of $("flow-export").querySelectorAll("[data-export]")) b.onclick = () => exportFlow(b.dataset.export);

// ---- flows from answers: the model is asked to draw one when a question is about how something flows or works,
// and a finished answer that has one opens it here
const FLOW_HINT = "When the user asks how something works or flows, or asks to explain a process, architecture, algorithm, pipeline, " +
  "protocol or sequence of steps, include one diagram in a ```mermaid code block (flowchart, sequenceDiagram or stateDiagram-v2) with " +
  "short labels; the user's app draws it next to your answer. When it shows data or steps moving, make its first line `%% animate`. " +
  "Explain in text as usual; for other questions, no diagram.";
function withHints(msgs) {
  return settings.flows === false ? msgs : [{role: "system", content: FLOW_HINT}, ...msgs];
}
function afterAnswer(m) {
  const blocks = [...(m.text || "").matchAll(/```mermaid[^\n]*\n([\s\S]*?)```/g)];
  if (!blocks.length) return;
  if (!$("canvas").hidden && cv && cv.mode !== "flow") return;     // do not replace a page the user is looking at
  openFlow(blocks[blocks.length - 1][1].trim());
}

// ---- the sketch: shapes in an SVG, kept in this browser
let wb = store.get("board-shapes", []), wbUndo = [], wbTool = "rect", wbColor = "#3DD68C";
const WB_COLORS = ["#3DD68C", "#6CB6FF", "#F2B84B", "#FF7B72", "#C297FF", "currentColor"];
$("wb-colors").innerHTML = WB_COLORS.map((c) => `<button type="button" role="radio" data-v="${c}" style="background:${c === "currentColor" ? "var(--st-ink)" : c}" aria-label="${c === "currentColor" ? "Ink" : c}"></button>`).join("");
function wbSel() {
  for (const b of $("wb-tools").children) b.setAttribute("aria-checked", String(b.dataset.v === wbTool));
  for (const b of $("wb-colors").children) b.setAttribute("aria-checked", String(b.dataset.v === wbColor));
  $("wb").classList.toggle("erasing", wbTool === "erase");
}
for (const b of $("wb-tools").children) b.onclick = () => { wbTool = b.dataset.v; wbSel(); };
for (const b of $("wb-colors").children) b.onclick = () => { wbColor = b.dataset.v; wbSel(); };
wbSel();
const SVGNS = "http://www.w3.org/2000/svg";
function arrowHead(x1, y1, x2, y2) {
  const a = Math.atan2(y2 - y1, x2 - x1), l = 12;
  return `${x2},${y2} ${x2 - l * Math.cos(a - 0.45)},${y2 - l * Math.sin(a - 0.45)} ${x2 - l * Math.cos(a + 0.45)},${y2 - l * Math.sin(a + 0.45)}`;
}
function shapeSvg(sh, i) {
  const c = sh.c, k = `data-k="${i}"`, st = `stroke="${c}" stroke-width="2.2" fill="none" stroke-linecap="round" stroke-linejoin="round"`;
  const fill = c === "currentColor" ? "transparent" : c + "22";
  if (sh.k === "pen") return `<polyline ${k} ${st} points="${sh.p.map((q) => q.join(",")).join(" ")}"/>`;
  if (sh.k === "rect") return `<rect ${k} x="${sh.x}" y="${sh.y}" width="${sh.w}" height="${sh.h}" rx="10" stroke="${c}" stroke-width="2.2" fill="${fill}"/>`;
  if (sh.k === "ellipse") return `<ellipse ${k} cx="${sh.x + sh.w / 2}" cy="${sh.y + sh.h / 2}" rx="${sh.w / 2}" ry="${sh.h / 2}" stroke="${c}" stroke-width="2.2" fill="${fill}"/>`;
  if (sh.k === "diamond") { const cx = sh.x + sh.w / 2, cy = sh.y + sh.h / 2;
    return `<polygon ${k} points="${cx},${sh.y} ${sh.x + sh.w},${cy} ${cx},${sh.y + sh.h} ${sh.x},${cy}" stroke="${c}" stroke-width="2.2" fill="${fill}" stroke-linejoin="round"/>`; }
  if (sh.k === "arrow") return `<g ${k}><line ${st} x1="${sh.x1}" y1="${sh.y1}" x2="${sh.x2}" y2="${sh.y2}"/><polygon points="${arrowHead(sh.x1, sh.y1, sh.x2, sh.y2)}" fill="${c}"/></g>`;
  if (sh.k === "text") return `<text ${k} x="${sh.x}" y="${sh.y}" fill="${c}" style="font:500 16px Outfit,system-ui,sans-serif">${esc(sh.t)}</text>`;
  return "";
}
function wbRender(extra) { $("wb").innerHTML = wb.map(shapeSvg).join("") + (extra ? shapeSvg(extra, -1) : ""); }
function wbSave() { store.set("board-shapes", wb); }
function wbPush(sh) { wbUndo.push(wb.slice()); wb.push(sh); wbSave(); wbRender(); }
function wbPoint(e) { const r = $("wb").getBoundingClientRect(); return [Math.round(e.clientX - r.left), Math.round(e.clientY - r.top)]; }
$("wb").addEventListener("pointerdown", (e) => {
  const [x, y] = wbPoint(e);
  if (wbTool === "erase") {
    const t = e.target.closest("[data-k]");
    if (t && +t.dataset.k >= 0) { wbUndo.push(wb.slice()); wb.splice(+t.dataset.k, 1); wbSave(); wbRender(); }
    return;
  }
  if (wbTool === "text") {
    const inp = document.createElement("input"); inp.className = "wb-input"; inp.style.left = `${x}px`; inp.style.top = `${y - 14}px`;
    $("board-draw").appendChild(inp); setTimeout(() => inp.focus(), 0);
    const done = () => { const t = inp.value.trim(); inp.remove(); if (t) wbPush({k: "text", x, y: y + 4, t, c: wbColor}); };
    inp.onkeydown = (ev) => { if (ev.key === "Enter") done(); if (ev.key === "Escape") { inp.value = ""; done(); } };
    inp.onblur = done;
    return;
  }
  try { $("wb").setPointerCapture(e.pointerId); } catch (err) { /* not a live pointer */ }
  const cur = wbTool === "pen" ? {k: "pen", p: [[x, y]], c: wbColor} : wbTool === "arrow" ? {k: "arrow", x1: x, y1: y, x2: x, y2: y, c: wbColor}
            : {k: wbTool, x, y, w: 0, h: 0, c: wbColor, ox: x, oy: y};
  const move = (ev) => {
    const [mx, my] = wbPoint(ev);
    if (cur.k === "pen") cur.p.push([mx, my]);
    else if (cur.k === "arrow") { cur.x2 = mx; cur.y2 = my; }
    else { cur.x = Math.min(cur.ox, mx); cur.y = Math.min(cur.oy, my); cur.w = Math.abs(mx - cur.ox); cur.h = Math.abs(my - cur.oy); }
    wbRender(cur);
  };
  const up = () => {
    $("wb").removeEventListener("pointermove", move); $("wb").removeEventListener("pointerup", up);
    delete cur.ox; delete cur.oy;
    const tiny = cur.k === "pen" ? cur.p.length < 2 : cur.k === "arrow" ? Math.hypot(cur.x2 - cur.x1, cur.y2 - cur.y1) < 6 : cur.w < 6 || cur.h < 6;
    if (!tiny) wbPush(cur); else wbRender();
  };
  $("wb").addEventListener("pointermove", move); $("wb").addEventListener("pointerup", up);
});
function wbUndoOne() { if (wbUndo.length) { wb = wbUndo.pop(); wbSave(); wbRender(); } }
$("wb-undo").onclick = wbUndoOne;
document.addEventListener("keydown", (e) => {
  if ((e.ctrlKey || e.metaKey) && e.key === "z" && !$("canvas").hidden && tabNow === "sketch" && !/INPUT|TEXTAREA/.test(document.activeElement.tagName)) { e.preventDefault(); wbUndoOne(); }
});
$("wb-clear").onclick = () => { if (!wb.length) return; wbUndo.push(wb.slice()); wb = []; wbSave(); wbRender(); toast("info", "Sketch cleared", "", 5000, {label: "Undo", run: wbUndoOne}); };
async function sketchPng() {
  const r = $("wb").getBoundingClientRect();
  if (!wb.length) { toast("info", "The sketch is empty"); return null; }
  const css = getComputedStyle(document.documentElement);
  const body = wb.map(shapeSvg).join("").replaceAll("currentColor", css.getPropertyValue("--st-ink").trim());
  const xml = `<svg xmlns="${SVGNS}" width="${r.width}" height="${r.height}"><rect width="100%" height="100%" fill="${css.getPropertyValue("--st-surface").trim()}"/>${body}</svg>`;
  const img = new Image(); img.src = "data:image/svg+xml;charset=utf-8," + encodeURIComponent(xml);
  await img.decode();
  const c = document.createElement("canvas"); c.width = r.width * 2; c.height = r.height * 2;
  const g = c.getContext("2d"); g.scale(2, 2); g.drawImage(img, 0, 0);
  return c.toDataURL("image/png");
}
$("wb-send").onclick = async () => {
  const png = await sketchPng(); if (!png) return;
  attachments.push({kind: "image", name: "sketch.png", url: png}); renderAttachments();
  toast("success", "Sketch attached", "It goes with your next message (a model that reads pictures can see it).");
  $("input").focus();
};

// ------------------------------------------------------------------ start
setBusy(false);
renderChat();
renderChatList();
// media jobs other chats started that may still be running (after a reload): one status check each, and the
// running ones are followed, so their chats get the blinking dot too; finished ones are left to their chat
(async () => {
  const day = Date.now() - 864e5;
  for (const c of chats) {
    if (c.id === current || (c.time || 0) < day) continue;
    for (const m of c.messages) for (const t of m.tools || []) {
      if (!t.job || jobs[t.job.id]) continue;
      try {
        const r = await api(`api/jobs/${encodeURIComponent(t.job.id)}`, {headers: headers()});
        if (!r.ok) continue;
        const j = await r.json();
        if (!["done", "error"].includes(j.state)) watchJob(t.job.id, t);
      } catch (_) { /* the dot is a hint; a failed check just leaves it off */ }
    }
  }
  updateLiveDots();
})();
const startQuestion = new URLSearchParams(location.search).get("q");   // /?q=... starts a chat (a shortcut)
if (startQuestion) history.replaceState(null, "", location.pathname + location.hash);
loadModels();
loadHealth().then(loadMcp).then(() => { if (startQuestion) { $("input").value = startQuestion; send(); } });
showTab(location.hash.slice(1) || "chat");
poll();

// ------------------------------------------------------------------ images (POST /v1/images/generations)
$("img-form").onsubmit = async (ev) => {
  ev.preventDefault();
  const prompt = $("img-prompt").value.trim();
  if (!prompt) return;
  const editing = editImages.length > 0 && !$("img-edit-row").hidden;
  const body = {prompt, size: $("img-size").value, response_format: "b64_json", model: $("img-model").value};
  if (editing) {
    body.images = editImages;
    if (editMask) body.mask = editMask;
    if (redraws()) body.strength = Number($("img-strength").value) / 100;
    if (Number($("img-blend").value) > 0) body.blend = Number($("img-blend").value) / 100;
    if ($("img-keepcol").checked) body.keep_colors = true;
  }
  const before = editing ? editSrc(editImages[0]) : null;
  if ($("img-seed").value !== "") body.seed = Number($("img-seed").value);
  $("img-go").disabled = true;
  const t0 = performance.now();
  $("img-hint").textContent = (editing ? "Editing" : "Generating") + "\u2026 (a minute or more on a small GPU)";
  try {
    const r = await fetch(editing ? "v1/images/edits" : "v1/images/generations", {method: "POST", headers: headers(true), body: JSON.stringify(body)});
    const j = await r.json();
    if (!r.ok) throw new Error((j.error && j.error.message) || r.statusText);
    for (const d of j.data) {
      const fig = document.createElement("figure");
      const img = document.createElement("img");
      img.src = "data:image/png;base64," + d.b64_json;
      img.alt = prompt;
      const cap = document.createElement("figcaption");
      cap.textContent = `${editing ? "edit, " : ""}${j.size}, seed ${d.seed}, ${((performance.now() - t0) / 1000).toFixed(0)} s: ${prompt}` +
        (d.file_id ? ` (library ${d.file_id})` : "");
      if (d.file_id) { fig.dataset.fileId = d.file_id; libUrls.set(d.file_id, img.src); }
      // an edit: the result over the original, with a slider between them
      if (before) {
        const cmp = document.createElement("div");
        cmp.className = "cmp";
        cmp.innerHTML = `<img alt="the original" src="${before}"><div class="cmp-top"></div>` +
          `<div class="cmp-label"><span>original</span><span>edit</span></div><input type="range" min="0" max="100" value="50" aria-label="Original or edit">`;
        cmp.querySelector(".cmp-top").append(img);
        const top = cmp.querySelector(".cmp-top"), sl = cmp.querySelector("input");
        const at = () => { top.style.clipPath = `inset(0 0 0 ${sl.value}%)`; };
        sl.oninput = at; at();
        fig.append(cmp, cap);
      } else {
        fig.append(img, cap);
      }
      if (!$("img-edit-row").hidden) {
        const again = document.createElement("button");
        again.type = "button"; again.className = "st-btn st-btn--secondary"; again.dataset.editThis = "1"; again.textContent = "Edit this";
        cap.append(" ", again);
      }
      $("img-results").prepend(fig);
    }
    $("img-hint").textContent = "Done. Right-click an image to save it.";
  } catch (e) {
    $("img-hint").textContent = "";
    toast("error", "No image", String(e.message || e), 8000);
  } finally {
    $("img-go").disabled = false;
  }
};

// ------------------------------------------------------------------ Settings > Memory (GET/POST/DELETE /api/memory)
async function loadMemory() {
  $("mem-web").setAttribute("aria-checked", String(store.get("memory-web", true)));
  let j;
  try {
    const r = await fetch("api/memory", {headers: headers()});
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    j = await r.json();
  } catch (e) { $("mem-list").innerHTML = `<p class="muted">Not loaded: ${esc(String(e.message || e))}</p>`; return; }
  for (const [id, k] of [["mem-api", "api"], ["mem-tools", "tools"], ["mem-inject", "inject"], ["mem-extend", "extend_context"]]) $(id).setAttribute("aria-checked", String(!!j.settings[k]));
  const facts = (j.facts || []).slice().sort((a, b) => b.created - a.created);
  $("mem-sum").textContent = `${facts.length} fact(s) · ${j.conversations_archived} chat(s) with an archive`;
  const who = {all: "everyone", web: "this web app", api: "API clients"};
  $("mem-list").innerHTML = facts.length ? facts.map((f) => `<div class="model-row"><div class="model-row__name"><b>${esc(f.text)}</b>` +
    `<span>${esc(who[f.scope] || f.scope)} · written by ${esc(f.source)} · ${new Date(f.created * 1000).toLocaleString()}</span></div>` +
    `<button class="st-btn st-btn--secondary" data-forget="${esc(f.id)}">Forget</button></div>`).join("")
    : `<p class="muted" style="padding:12px 14px">No facts yet. Tell the model something worth keeping, or add one above.</p>`;
}
$("media-chat").setAttribute("aria-checked", String(store.get("media-chat", true)));
$("media-chat").onclick = () => {
  const on = $("media-chat").getAttribute("aria-checked") !== "true";
  store.set("media-chat", on);
  $("media-chat").setAttribute("aria-checked", String(on));
};
$("mem-web").onclick = () => {
  const on = $("mem-web").getAttribute("aria-checked") !== "true";
  store.set("memory-web", on);
  $("mem-web").setAttribute("aria-checked", String(on));
};
for (const [id, k] of [["mem-api", "api"], ["mem-tools", "tools"], ["mem-inject", "inject"], ["mem-extend", "extend_context"]]) {
  $(id).onclick = async () => {
    const on = $(id).getAttribute("aria-checked") !== "true";
    try {
      const r = await fetch("api/memory/settings", {method: "POST", headers: headers(true), body: JSON.stringify({[k]: on})});
      if (!r.ok) throw new Error(((await r.json()).error || {}).message || `HTTP ${r.status}`);
    } catch (e) { toast("error", "Not changed", String(e.message || e), 6000); }
    loadMemory();
  };
}
$("mem-form").onsubmit = async (ev) => {
  ev.preventDefault();
  const text = $("mem-text").value.trim();
  if (!text) return;
  try {
    const r = await fetch("api/memory", {method: "POST", headers: headers(true), body: JSON.stringify({text, scope: $("mem-scope").value})});
    if (!r.ok) throw new Error(((await r.json()).error || {}).message || `HTTP ${r.status}`);
    $("mem-text").value = "";
  } catch (e) { toast("error", "Not added", String(e.message || e), 6000); }
  loadMemory();
};
$("mem-list").addEventListener("click", async (e) => {
  const b = e.target.closest("[data-forget]"); if (!b) return;
  try {
    const r = await fetch(`api/memory/${encodeURIComponent(b.dataset.forget)}`, {method: "DELETE", headers: headers(true)});
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
  } catch (err) { toast("error", "Not forgotten", String(err.message || err), 6000); }
  loadMemory();
});

// ------------------------------------------------------------------ speech (POST /v1/audio/transcriptions, /v1/audio/speech)
// The microphone is recorded as raw samples (Web Audio) and sent as a 16 kHz WAV: what the server's decoder reads
// (browsers record Opus otherwise). getUserMedia needs a secure page: https, or http://localhost.
const recorder = {stream: null, ctx: null, node: null, chunks: [], rate: 48000, on: false};
async function recStart() {
  if (!window.isSecureContext || !navigator.mediaDevices) {
    throw new Error("the microphone needs this page on https or on http://localhost (the browser allows it nowhere else)");
  }
  recorder.stream = await navigator.mediaDevices.getUserMedia({audio: {channelCount: 1, echoCancellation: true, noiseSuppression: true}});
  recorder.ctx = new AudioContext();
  recorder.rate = recorder.ctx.sampleRate;
  const src = recorder.ctx.createMediaStreamSource(recorder.stream);
  recorder.node = recorder.ctx.createScriptProcessor(4096, 1, 1);
  recorder.chunks = [];
  recorder.node.onaudioprocess = (e) => recorder.chunks.push(new Float32Array(e.inputBuffer.getChannelData(0)));
  src.connect(recorder.node);
  recorder.node.connect(recorder.ctx.destination);
  recorder.on = true;
}
async function recStop() {
  recorder.on = false;
  recorder.node && recorder.node.disconnect();
  recorder.stream && recorder.stream.getTracks().forEach((t) => t.stop());
  await (recorder.ctx && recorder.ctx.close());
  const n = recorder.chunks.reduce((a, c) => a + c.length, 0);
  if (!n) throw new Error("nothing was recorded");
  const all = new Float32Array(n);
  let at = 0;
  for (const c of recorder.chunks) { all.set(c, at); at += c.length; }
  // to 16 kHz with the browser's own resampler
  const off = new OfflineAudioContext(1, Math.ceil(n * 16000 / recorder.rate), 16000);
  const buf = off.createBuffer(1, n, recorder.rate);
  buf.copyToChannel(all, 0);
  const s = off.createBufferSource();
  s.buffer = buf; s.connect(off.destination); s.start();
  const out = (await off.startRendering()).getChannelData(0);
  return wavBlob(out, 16000);
}
function wavBlob(x, rate) {
  const b = new DataView(new ArrayBuffer(44 + x.length * 2));
  const str = (o, t) => { for (let i = 0; i < t.length; i++) b.setUint8(o + i, t.charCodeAt(i)); };
  str(0, "RIFF"); b.setUint32(4, 36 + x.length * 2, true); str(8, "WAVEfmt "); b.setUint32(16, 16, true);
  b.setUint16(20, 1, true); b.setUint16(22, 1, true); b.setUint32(24, rate, true); b.setUint32(28, rate * 2, true);
  b.setUint16(32, 2, true); b.setUint16(34, 16, true); str(36, "data"); b.setUint32(40, x.length * 2, true);
  for (let i = 0; i < x.length; i++) b.setInt16(44 + i * 2, Math.max(-1, Math.min(1, x[i])) * 32767, true);
  return new Blob([b], {type: "audio/wav"});
}
async function transcribe(blob, {model, language, translate} = {}) {
  const f = new FormData();
  f.append("file", blob, blob.name || "speech.wav");
  f.append("response_format", "verbose_json");
  if (model) f.append("model", model);
  if (language) f.append("language", language);
  const r = await fetch(translate ? "v1/audio/translations" : "v1/audio/transcriptions", {method: "POST", headers: headers(), body: f});
  const j = await r.json();
  if (!r.ok) throw new Error((j.error && j.error.message) || r.statusText);
  return j;
}
// language: a code, or "auto" (the server finds it from the text and picks a model that speaks it)
async function speakText(text, {model, voice, language = "auto"} = {}) {
  const r = await fetch("v1/audio/speech", {method: "POST", headers: headers(true),
    body: JSON.stringify({input: text, model, voice, language, switch_for_language: true})});
  if (!r.ok) { const j = await r.json().catch(() => ({})); throw new Error((j.error && j.error.message) || r.statusText); }
  return {blob: await r.blob(), seconds: +(r.headers.get("x-strata-seconds") || 0), model: r.headers.get("x-strata-model") || model,
          language: r.headers.get("x-strata-language") || "", found: r.headers.get("x-strata-language-found") || ""};
}
// language names for the picker and the notes: every language a downloaded speech model speaks
function ttsLanguages() {
  const seen = new Map();
  for (const m of media.models || []) {
    if (m.kind === "audio" && m.task === "tts" && m.downloaded) for (const l of m.languages || []) seen.set(l.code, l.name);
  }
  return [...seen].sort((a, b) => a[1].localeCompare(b[1]));
}
function langName(code) {
  const n = {zh: "Chinese", ja: "Japanese", he: "Hebrew", th: "Thai", en: "English", bn: "Bengali", ta: "Tamil", te: "Telugu",
             gu: "Gujarati", kn: "Kannada", ml: "Malayalam", or: "Odia", pa: "Punjabi", mr: "Marathi", as: "Assamese", ne: "Nepali"};
  return (ttsLanguages().find((l) => l[0] === code) || [])[1] || n[code] || code;
}
function fillTtsLanguages() {
  const sel = $("tts-lang"), keep = sel.value || store.get("tts-lang", "auto");
  const langs = ttsLanguages();
  sel.innerHTML = `<option value="auto">Auto (from the text)</option>` +
    (langs.length ? langs : [["en", "English"]]).map(([c, n]) => `<option value="${esc(c)}">${esc(n)}</option>`).join("");
  sel.value = [...sel.options].some((o) => o.value === keep) ? keep : "auto";
}
$("tts-lang").onchange = () => store.set("tts-lang", $("tts-lang").value);
// a note when the text was read in another language than the one found in it
function langNote(r) {
  return r.found && r.found !== r.language ? `Read in ${langName(r.language)}: no speech model here speaks ${langName(r.found)} yet.` : "";
}
let sttBlob = null;
$("stt-rec").onclick = async () => {
  const b = $("stt-rec");
  try {
    if (!recorder.on) {
      await recStart();
      b.querySelector("span").textContent = "Stop"; b.classList.add("rec-on");
      $("stt-what").textContent = "recording…";
    } else {
      sttBlob = await recStop();
      b.querySelector("span").textContent = "Record"; b.classList.remove("rec-on");
      $("stt-what").textContent = `recorded ${(sttBlob.size / 32000).toFixed(1)} s`;
      $("stt-go").disabled = false;
    }
  } catch (e) { b.querySelector("span").textContent = "Record"; b.classList.remove("rec-on"); toast("error", "No recording", String(e.message || e), 8000); }
};
$("stt-file").onchange = () => {
  const f = $("stt-file").files[0];
  if (!f) return;
  sttBlob = f;
  $("stt-what").textContent = `${f.name} (${bytes(f.size)})`;
  $("stt-go").disabled = false;
};
$("stt-form").onsubmit = async (ev) => {
  ev.preventDefault();
  if (!sttBlob) return;
  $("stt-go").disabled = true;
  const t0 = performance.now();
  $("stt-hint").textContent = "Transcribing…";
  try {
    const j = await transcribe(sttBlob, {model: $("stt-model").value, language: $("stt-lang").value, translate: $("stt-task").value === "translate"});
    $("stt-out").hidden = false;
    $("stt-text").value = j.text || "";
    $("stt-meta").textContent = `${j.duration} s of audio${j.language ? `, ${j.language}` : ""} · ${((performance.now() - t0) / 1000).toFixed(1)} s on the ${(j.strata || {}).device || "?"}`;
    $("stt-hint").textContent = "";
  } catch (e) { $("stt-hint").textContent = ""; toast("error", "No transcript", String(e.message || e), 8000); }
  $("stt-go").disabled = false;
};
$("stt-copy").onclick = () => copyText($("stt-text").value, $("stt-copy"));
$("stt-chat").onclick = () => { $("input").value = $("stt-text").value; showTab("chat"); autosize(); $("input").focus(); };
// Tools: media check, dubbing, productions (GAPS-PLAN B — every big feature has a web screen too). The checks read the
// server's own shape from media_check.rs; the takes/stems of a dub and each production follow /v1/media/jobs/{id}.
const _checkData = { url: null };
$("check-file").onchange = async () => {
  const f = $("check-file").files[0];
  if (!f) return;
  _checkData.url = await asDataUrl(f);
  $("check-go").disabled = false;
  $("check-hint").textContent = `${f.name} (${bytes(f.size)}) — sent as audio, or video when it is one`;
};
$("check-form").onsubmit = async (ev) => {
  ev.preventDefault();
  if (!_checkData.url) return;
  $("check-go").disabled = true;
  const t0 = performance.now();
  $("check-hint").textContent = "Checking…";
  try {
    const body = { expected_text: $("check-words").value.trim(), language: $("check-lang").value };
    if (_checkData.url.startsWith("data:video")) body.video = _checkData.url; else body.audio = _checkData.url;
    const r = await fetch("v1/media/check", {method: "POST", headers: headers(true), body: JSON.stringify(body)});
    const j = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error((j.error && j.error.message) || `HTTP ${r.status}`);
    $("check-out").innerHTML = renderChecks(j);
    $("check-out").hidden = false;
    $("check-hint").textContent = `Done in ${((performance.now() - t0) / 1000).toFixed(0)} s`;
  } catch (e) {
    $("check-hint").textContent = "";
    toast("error", "No check", String(e.message || e), 8000);
  }
  $("check-go").disabled = false;
};
const CHECK_VALS = ["seconds", "ratio", "peak_ratio", "rate", "count", "grey_levels"];
function renderChecks(j) {
  const problems = [], notes = [];
  const row = (name, value, ok) => {
    if (ok === false) problems.push(name);
    return `<div class="check-row ${ok === true ? "pass" : ok === false ? "fail" : ""}">` +
      `<span class="check-name">${esc(name)}</span><span class="check-value">${esc(value)}</span>` +
      `<span class="check-mark">${ok === true ? "✓ pass" : ok === false ? "✗ fail" : "— n/a"}</span></div>`;
  };
  let html = "";
  for (const family of ["audio", "video"]) {
    const obj = j[family];
    if (obj == null || obj === "") continue;
    if (typeof obj === "string") { notes.push(`${family}: ${obj}`); continue; }   // a read error, e.g. ffmpeg missing
    for (const [name, check] of Object.entries(obj)) {
      if (name === "note" || name === "error") continue;
      html += row(`${family}.${name}`, valOf(check), check && check.ok);
    }
  }
  html += `<div class="check-overall">${problems.length ? `${problems.length} check(s) not ok` : "All checks passed."}</div>`;
  for (const n of notes) html += `<div class="msg-error small">${esc(n)}</div>`;
  return html;
}
function valOf(c) {
  const v = CHECK_VALS.find((k) => c[k] != null);
  if (v) return `${fmt(c[v], v === "count" ? 0 : 2)}`;
  for (const [k, x] of Object.entries(c)) if (!["ok", "note", "error"].includes(k) && x != null && typeof x !== "object") return `${fmt(x, 2)}`;
  return "–";
}
// no placeholder audio in the example: the takes and stems come from the pickers below (a placeholder data URL cannot be read)
const DUB_EXAMPLE = JSON.stringify({language: "de", lines: [{speaker: "laura", text: "Hallo, willkommen.", t0: 0.5, dur: 2.5}]}, null, 1);
const PROD_EXAMPLE = JSON.stringify({name: "Evening set", crossfade_s: 2, parts: [{speak: {text: "Welcome to the evening set.", voice: "laura"}}]});
$("dub-json").value = DUB_EXAMPLE;
$("prod-json").value = PROD_EXAMPLE;
const dubFiles = { takes: [], stem: null };
$("dub-takes").onchange = async () => {
  try { dubFiles.takes = await Promise.all([...$("dub-takes").files].map(asDataUrl)); }
  catch (e) { dubFiles.takes = []; toast("error", "Takes not read", String(e.message || e), 8000); }
};
$("dub-stems").onchange = async () => {
  const f = $("dub-stems").files[0];
  try { dubFiles.stem = f ? await asDataUrl(f) : null; }
  catch (e) { dubFiles.stem = null; toast("error", "Stems not read", String(e.message || e), 8000); }
};
$("dub-form").onsubmit = async (ev) => {
  ev.preventDefault();
  $("dub-go").disabled = true;
  const t0 = performance.now();
  $("dub-hint").textContent = "Dubbing… (this takes some seconds)";
  try {
    let req;
    try { req = JSON.parse($("dub-json").value); } catch (e) { throw new Error(`the request is not valid JSON: ${e.message}`); }
    if (!Array.isArray(req.lines)) throw new Error('the request needs "lines"');
    // files picked here are the takes and stems (in place of any in the JSON)
    if (dubFiles.takes.length) req.takes = dubFiles.takes;
    if (dubFiles.stem) req.stems = dubFiles.stem;
    const r = await fetch("v1/media/dub", {method: "POST", headers: headers(true), body: JSON.stringify(req)});
    const j = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error((j.error && j.error.message) || `HTTP ${r.status}`);
    $("dub-out").innerHTML = showDub(j, t0);
    $("dub-out").hidden = false;
  } catch (e) {
    $("dub-out").innerHTML = `<div class="msg-error">${esc(String(e.message || e))}</div>`;
    $("dub-out").hidden = false;
    toast("error", "No dub", String(e.message || e), 8000);
  }
  $("dub-hint").textContent = "";
  $("dub-go").disabled = false;
};
function showDub(j, t0) {
  const s = j.soundtrack, rep = j.report || {};
  let html = "";
  if (typeof s === "string") {
    html += `<audio controls autoplay src="${esc(s)}"></audio>` +
      `<div class="row-actions"><a class="st-btn st-btn--secondary" href="${esc(s)}" download="am2strata-dub.wav">Save</a>` +
      `<span class="muted small">${fmt(j.seconds, 1)} s · ${rep.lines || 0} line(s), made in ${((performance.now() - t0) / 1000).toFixed(0)} s</span></div>`;
  }
  const actions = rep.actions || [];
  if (actions.length) {
    html += `<div class="check-row-list">`;
    for (const a of actions) html += `<div class="check-row"><span class="check-name">line ${esc(a.line)}</span><span class="check-value">${esc(a.action || "")}${a.note ? ` · ${esc(a.note)}` : ""}</span></div>`;
    html += `</div>`;
  }
  return html;
}
$("prod-form").onsubmit = async (ev) => {
  ev.preventDefault();
  $("prod-go").disabled = true;
  $("prod-hint").textContent = "Queuing…";
  try {
    let plan;
    try { plan = JSON.parse($("prod-json").value); } catch (e) { throw new Error(`the plan is not valid JSON: ${e.message}`); }
    if (!Array.isArray(plan.parts)) throw new Error('the plan needs "parts"');
    const r = await fetch("v1/media/productions", {method: "POST", headers: headers(true), body: JSON.stringify(plan)});
    const j = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error((j.error && j.error.message) || `HTTP ${r.status}`);
    pollProd(j.id);
  } catch (e) {
    $("prod-out").innerHTML = `<div class="msg-error">${esc(String(e.message || e))}</div>`;
    $("prod-out").hidden = false;
    $("prod-hint").textContent = "";
    toast("error", "No production", String(e.message || e), 8000);
  }
  $("prod-go").disabled = false;
};
function pollProd(id) {
  const el = $("prod-out");
  let timer = null, done = false, active = false;
  const stop = () => { if (timer) { clearInterval(timer); timer = null; } };
  $("prod-prog").hidden = false;
  const go = async () => {
    if (active || done) return; active = true;
    try {
      const r = await fetch(`v1/media/jobs/${encodeURIComponent(id)}`, {headers: headers()});
      const j = await r.json().catch(() => ({}));
      if (!r.ok) throw new Error((j.error && j.error.message) || `HTTP ${r.status}`);
      const meta = j.meta || {};
      if (typeof meta.part === "number" && typeof meta.parts === "number") {
        $("prod-bar").style.width = `${Math.round(100 * meta.part / meta.parts)}%`;
        $("prod-hint").textContent = `Producing · part ${meta.part} of ${meta.parts}${meta.now ? ` · ${esc(String(meta.now))}` : ""}`;
      }
      if (j.state === "done") {
        const c = await fetch(`v1/media/jobs/${encodeURIComponent(id)}/content`, {headers: headers()});
        if (!c.ok) throw new Error(`HTTP ${c.status}`);
        const mime = j.mime || c.headers.get("content-type") || "audio/wav";
        const url = URL.createObjectURL(new Blob([await c.arrayBuffer()], {type: mime}));
        el.innerHTML = ((mime.startsWith("video/") ? `<video controls autoplay src="${esc(url)}"></video>` : `<audio controls autoplay src="${esc(url)}"></audio>`) +
          `<div class="row-actions"><a class="st-btn st-btn--secondary" href="${esc(url)}" download="am2strata-production${mime.startsWith("video/") ? ".mp4" : ".wav"}">Save</a>` +
          `<span class="muted small">${fmt(j.seconds || 0, 1)} s · ${esc(mime)}</span></div>`);
        el.hidden = false;
        $("prod-hint").textContent = "Done.";
        done = true; stop(); return;
      }
      if (j.state === "error") {
        el.innerHTML = `<div class="msg-error">production ${esc(id)} failed: ${esc(String(j.error || "no reason given"))}</div>`;
        el.hidden = false;
        $("prod-hint").textContent = "";
        done = true; stop(); return;
      }
    } catch (e) {
      el.innerHTML = `<div class="msg-error">${esc(String(e.message || e))}</div>`;
      el.hidden = false;
      done = true; stop();
    } finally { active = false; }
  };
  go();
  timer = setInterval(go, 3000);
}
$("tts-voice").onchange = () => { $("tts-desc").hidden = $("tts-voice").value !== "custom"; };
$("tts-form").onsubmit = async (ev) => {
  ev.preventDefault();
  const text = $("tts-text").value.trim();
  if (!text) return;
  const voice = $("tts-voice").value === "custom" ? $("tts-desc").value.trim() || "laura" : $("tts-voice").value;
  $("tts-go").disabled = true;
  const t0 = performance.now();
  $("tts-hint").textContent = "Speaking… (a sentence takes some seconds on the CPU)";
  try {
    const said = await speakText(text, {model: $("tts-model").value, voice, language: $("tts-lang").value});
    const {blob, seconds} = said;
    const url = URL.createObjectURL(blob);
    const fig = document.createElement("figure");
    const a = document.createElement("audio");
    a.controls = true; a.src = url; a.autoplay = true;
    const cap = document.createElement("figcaption");
    cap.innerHTML = `${fmt(seconds, 1)} s of speech in ${esc(langName(said.language))} (${esc(said.model)}) in ${((performance.now() - t0) / 1000).toFixed(0)} s: ` +
      `${esc(text.slice(0, 120))} · <a href="${url}" download="am2strata-speech.wav">save</a>`;
    const note = langNote(said);
    if (note) toast("warn", "Another language", note, 8000);
    fig.append(a, cap);
    $("img-results").prepend(fig);
    $("img-results").hidden = false;
    $("tts-hint").textContent = "";
  } catch (e) { $("tts-hint").textContent = ""; toast("error", "No speech", String(e.message || e), 8000); }
  $("tts-go").disabled = false;
};
$("audio-device").onchange = async () => {
  try {
    const r = await fetch("api/media/audio/device", {method: "POST", headers: headers(true), body: JSON.stringify({device: $("audio-device").value})});
    if (!r.ok) throw new Error(((await r.json()).error || {}).message || `HTTP ${r.status}`);
    toast("success", "Saved", `Speech runs on: ${$("audio-device").selectedOptions[0].textContent}.`);
  } catch (e) { toast("error", "Not changed", String(e.message || e), 6000); }
};
// the chat: dictate a message; read an answer aloud
$("talk-btn").onclick = () => { if (window.vaniTalk) window.vaniTalk.open(); };
$("mic-btn").onclick = async () => {
  const b = $("mic-btn");
  try {
    if (!recorder.on) {
      await recStart();
      b.classList.add("rec-on"); b.title = "Stop and transcribe";
    } else {
      b.classList.remove("rec-on"); b.title = "Speak your message (speech to text)";
      const blob = await recStop();
      b.disabled = true;
      $("composer-hint").textContent = "Transcribing…";
      const j = await transcribe(blob, {model: media.stt_model});
      const cur = $("input").value;
      $("input").value = cur ? `${cur.trimEnd()} ${j.text}` : j.text;
      autosize(); $("input").focus();
      $("composer-hint").textContent = "";
    }
  } catch (e) { b.classList.remove("rec-on"); $("composer-hint").textContent = ""; toast("error", "No dictation", String(e.message || e), 8000); }
  b.disabled = false;
};
let speaking = null;     // {audio, button}
function speakable(md) {
  return md.replace(/```[\s\S]*?```/g, " (code) ").replace(/`([^`]*)`/g, "$1").replace(/!?\[([^\]]*)\]\([^)]*\)/g, "$1")
    .replace(/[*_#>|~]+/g, " ").replace(/\s+/g, " ").trim();
}
async function readAloud(i, btn) {
  if (speaking) { speaking.audio.pause(); speaking.button.classList.remove("rec-on"); const was = speaking.button; speaking = null; if (was === btn) return; }
  const m = messages[i];
  const text = speakable(m.text || "").slice(0, 4000);
  if (!text) return;
  btn.classList.add("rec-on"); btn.disabled = true;
  try {
    // the answer is read in its own language (found by the server), by a model that speaks it
    const said = await speakText(text, {model: media.tts_model, language: "auto"});
    const {blob} = said;
    const note = langNote(said);
    if (note) toast("warn", "Read in another language", note, 8000);
    const audio = new Audio(URL.createObjectURL(blob));
    speaking = {audio, button: btn};
    audio.onended = () => { btn.classList.remove("rec-on"); speaking = null; };
    audio.play();
  } catch (e) { btn.classList.remove("rec-on"); toast("error", "Not read aloud", String(e.message || e), 8000); }
  btn.disabled = false;
}

// ------------------------------------------------------------------ Settings > Server and access: this PC (GET /api/system)
// one machine's /api/system as rows (this PC, or a cluster worker's)
function hwRows(j) {
  const bar = (pct, text) => `<div class="hw-bar"><div class="st-progress"><div class="st-progress__bar" style="width:${Math.min(100, pct || 0).toFixed(0)}%"></div></div><span class="mono small">${esc(text)}</span></div>`;
  const row = (name, sub, bars) => `<div class="hw-row"><div class="hw-row__name"><b>${esc(name)}</b><span>${esc(sub)}</span></div><div class="hw-row__load">${bars}</div></div>`;
  const gib = (m) => (m == null ? "–" : (m / 1024).toFixed(1));
  const alerts = (j.alerts || []).map((t) => `<div class="hw-alert"><span class="st-badge st-badge--queued">Warning</span> ${esc(t)}</div>`).join("");
  const rows = (j.gpus || []).map((g) => row(`GPU ${g.index}: ${g.name || "GPU"}`,
    [g.temperature_c != null ? `${fmt(g.temperature_c)} °C` : null, g.power_w != null ? `${fmt(g.power_w)} of ${fmt(g.power_limit_w)} W` : null,
     g.pcie && g.pcie.width ? `PCIe x${fmt(g.pcie.width)}` : null].filter(Boolean).join(" · "),
    bar(g.util_pct, `load ${fmt(g.util_pct)}%`) + bar(g.memory_total_mib ? 100 * g.memory_used_mib / g.memory_total_mib : 0, `VRAM ${gib(g.memory_used_mib)} of ${gib(g.memory_total_mib)} GB`)));
  if (!(j.gpus || []).length) rows.push(row("GPU", j.gpu_note || "none found", ""));
  const c = j.cpu || {}, m = j.memory || {};
  rows.push(row(`CPU: ${c.name || "CPU"}`, [c.cores ? `${c.cores} cores` : null, c.threads ? `${c.threads} threads` : null].filter(Boolean).join(" · "), bar(c.util_pct, `load ${fmt(c.util_pct)}%`)));
  rows.push(row("Memory", "RAM", bar(m.total_mib ? 100 * m.used_mib / m.total_mib : 0, `${gib(m.used_mib)} of ${gib(m.total_mib)} GB`)));
  for (const a of j.accelerators || []) {
    rows.push(row(`${a.kind}: ${a.name}`, [a.bus, a.driver ? `driver ${a.driver}` : null, a.device, a.temperature_c != null ? `${fmt(a.temperature_c)} °C` : null].filter(Boolean).join(" · "),
      `<span class="st-badge">${esc(a.state)}</span>` + (a.util_pct == null ? ` <span class="muted small">load not reported by this device</span>` : bar(a.util_pct, `load ${fmt(a.util_pct)}%`))));
  }
  return alerts + rows.join("");
}
var systemTimer;   // var: start-up reaches loadSystem before this line when the page opens on this section
async function loadSystem() {
  clearTimeout(systemTimer);
  if (tab !== "settings" || section !== "server") return;
  let j;
  try {
    const r = await fetch("api/system", {headers: headers()});
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    j = await r.json();
  } catch (e) { $("hw-list").innerHTML = `<p class="muted small">Not read: ${esc(String(e.message || e))}</p>`; systemTimer = setTimeout(loadSystem, 5000); return; }
  let html = hwRows(j);
  // a master shows its workers too, each read through the cluster (GET /api/cluster/system)
  try {
    const r = await fetch("api/cluster/system", {headers: headers()});
    const c = r.ok ? await r.json() : {workers: []};
    for (const w of c.workers || []) {
      const head = `<div class="hw-machine"><b>${esc(w.name)}</b> <span class="st-badge ${w.ready ? "" : "st-badge--queued"}">${w.ready ? "worker" : "worker, not answering"}</span></div>`;
      html += head + (w.system ? hwRows(w.system) : `<p class="muted small">Not read: ${esc(w.error || "no answer")}</p>`);
    }
    if ((c.workers || []).length) html = `<div class="hw-machine"><b>This PC</b> <span class="st-badge">master</span></div>` + html;
    $("hw-title").textContent = (c.workers || []).length ? "Machines in this cluster" : "This PC";
  } catch (e) { /* a server without the cluster route: this PC only */ }
  $("hw-list").innerHTML = html;
  systemTimer = setTimeout(loadSystem, 2000);
}


// ------------------------------------------------------------------ Settings > Connect: set up an application
var APPS = {       // var: start-up reaches renderAppSetup before this line when the page opens on Connect
  "Claude Code": (b, m) => ["In a terminal, before starting claude:",
    `export ANTHROPIC_BASE_URL=${b}\nexport ANTHROPIC_AUTH_TOKEN=YOUR_API_KEY\nexport ANTHROPIC_MODEL=${m}\nclaude`],
  "Unsloth": (b) => ["In a terminal, to start an agent (claude, codex, opencode, hermes, openclaw, pi or dsh) on this server. For Unsloth Studio's own chat: Settings > Connections > Add Provider > llama.cpp, with the same address followed by /v1 and the same key.",
    `export UNSLOTH_STUDIO_URL=${b}\nexport UNSLOTH_API_KEY=YOUR_API_KEY\nunsloth start claude`],
  "Codex CLI": (b, m) => ["In ~/.codex/config.toml, with AM2STRATA_API_KEY set in your shell:",
    `model = "${m}"\nmodel_provider = "am2strata"\n\n[model_providers.am2strata]\nname = "Prastara"\nbase_url = "${b}/v1"\nenv_key = "AM2STRATA_API_KEY"\nwire_api = "responses"`],
  "opencode": (b, m) => ["In opencode.json:",
    JSON.stringify({provider: {am2strata: {npm: "@ai-sdk/openai-compatible", name: "Prastara", options: {baseURL: `${b}/v1`, apiKey: "YOUR_API_KEY"}, models: {[m]: {name: m}}}}}, null, 2)],
  "Continue": (b, m) => ["In ~/.continue/config.yaml:",
    `models:\n  - name: Prastara\n    provider: openai\n    model: ${m}\n    apiBase: ${b}/v1\n    apiKey: YOUR_API_KEY`],
  "Cline / Roo Code": (b, m) => ["In the extension's settings, choose API provider: OpenAI Compatible, then:",
    `Base URL: ${b}/v1\nAPI key:  YOUR_API_KEY\nModel ID: ${m}`],
  "Open WebUI": (b) => ["As environment variables for Open WebUI:",
    `OPENAI_API_BASE_URL=${b}/v1\nOPENAI_API_KEY=YOUR_API_KEY`],
  "OpenAI SDK (Python)": (b, m) => ["In Python:",
    `from openai import OpenAI\n\nclient = OpenAI(base_url="${b}/v1", api_key="YOUR_API_KEY")\nr = client.chat.completions.create(model="${m}", messages=[{"role": "user", "content": "Hello"}])\nprint(r.choices[0].message.content)`],
};
$("app-pick").innerHTML = Object.keys(APPS).map((a) => `<option>${esc(a)}</option>`).join("");
function renderAppSetup() {
  if (!APPS) return;
  const model = (lastMetrics && lastMetrics.engine && (lastMetrics.engine.id || lastMetrics.engine.model)) || $("model-select").value || "MODEL";
  const [where, text] = APPS[$("app-pick").value](location.origin, model);
  $("app-where").textContent = where;
  $("app-snippet").textContent = text;
}
$("app-pick").onchange = renderAppSetup;

// Settings > Connect > Coding agents: every agent, what it supports, and what to enter, from GET /api/agents
let agentsTimer = null;
async function renderAgents() {
  const q = new URLSearchParams();
  for (const [id, k] of [["agents-url", "url"], ["agents-model", "model"], ["agents-small", "small"]]) {
    const v = $(id).value.trim();
    if (v) q.set(k, v);
  }
  try {
    const r = await fetch(`api/agents?${q}`, {headers: headers()});
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    const j = await r.json();
    const tone = {"start, setup": "", "start": "", "setup": "", "guide": "st-badge--queued", "not supported": "st-badge--error"};
    $("agents-list").innerHTML = j.agents.map((a) => `<details class="agent-row">
        <summary><b>${esc(a.label)}</b> <code>${esc(a.exe)}</code> <span class="st-badge ${tone[a.support] ?? ""}">${esc(a.support)}</span>
          <span class="muted small">${esc(a.api === "-" ? "" : `${a.api} API`)}</span></summary>
        <pre class="snippet">${esc(a.guide)}</pre>
        <p class="muted small">${esc(a.why || `Format: ${a.checked}`)}</p></details>`).join("");
  } catch (e) {
    $("agents-list").innerHTML = `<p class="muted">Could not list the agents: ${esc(e.message)}</p>`;
  }
  try {
    const m = await (await fetch("api/models", {headers: headers()})).json();
    $("agents-models").innerHTML = (m.models || []).map((x) => `<option value="${esc(x.id)}"></option>`).join("");
  } catch (e) { /* the model list is a convenience */ }
}
for (const id of ["agents-url", "agents-model", "agents-small"]) {
  $(id).addEventListener("input", () => { clearTimeout(agentsTimer); agentsTimer = setTimeout(renderAgents, 400); });
}
if (tab === "settings" && section === "connect") { renderAppSetup(); renderAgents(); }

// ------------------------------------------------------------------ the media viewer
// Every picture and video in the chat, Media Generation, attachments and tool results: a click opens it large, with zoom,
// pan, rotate, previous / next and save. Video clicks belong to the video's own controls, so "Open large" appears on hover.
(() => {
  const AREAS = "#view-chat, #view-images";
  const v = {items: [], at: 0, el: null, s: 1, fit: 1, x: 0, y: 0, rot: 0, last: null};
  const box = $("viewer"), stage = $("viewer-stage"), openBtn = $("viewer-open");
  const viewable = (el) => {
    if (!el || !(el instanceof HTMLElement) || !el.closest(AREAS) || el.closest("button, .st-icon, .composer-tools")) return false;
    if (el.tagName === "VIDEO") return true;
    return el.tagName === "IMG" && el.src && (el.naturalWidth >= 48 || !el.complete);
  };
  const size = () => {
    const w = v.el.naturalWidth || v.el.videoWidth || 640, h = v.el.naturalHeight || v.el.videoHeight || 360;
    return v.rot % 180 ? [h, w] : [w, h];
  };
  const paint = () => {
    const [w, h] = [v.el.naturalWidth || v.el.videoWidth || 640, v.el.naturalHeight || v.el.videoHeight || 360];
    // rotate about the picture's centre, then scale and place it
    v.el.style.width = `${w}px`; v.el.style.height = `${h}px`;
    const [rw, rh] = size();
    const t = `translate(${v.x}px, ${v.y}px) scale(${v.s}) translate(${rw / 2}px, ${rh / 2}px) rotate(${v.rot}deg) translate(${-w / 2}px, ${-h / 2}px)`;
    v.el.style.transform = t;
    $("viewer-zoom").textContent = `${Math.round(v.s * 100)}%`;
  };
  const fit = () => {
    const [w, h] = size(), r = stage.getBoundingClientRect();
    v.fit = Math.min(r.width / w, r.height / h, 1);
    v.s = v.fit; v.x = (r.width - w * v.s) / 2; v.y = (r.height - h * v.s) / 2;
    paint();
  };
  const zoomAt = (factor, px, py) => {
    const r = stage.getBoundingClientRect();
    const cx = px == null ? r.width / 2 : px - r.left, cy = py == null ? r.height / 2 : py - r.top;
    const s = Math.min(32, Math.max(0.05, v.s * factor));
    v.x = cx - (cx - v.x) * (s / v.s); v.y = cy - (cy - v.y) * (s / v.s); v.s = s;
    paint();
  };
  const show = () => {
    const src = v.items[v.at];
    stage.textContent = "";
    v.rot = 0;
    const video = src.tagName === "VIDEO";
    const el = document.createElement(video ? "video" : "img");
    el.src = src.currentSrc || src.src;
    if (video) { el.controls = true; el.loop = src.loop; el.playsInline = true; el.currentTime = src.currentTime || 0; if (!src.paused) el.autoplay = true; src.pause(); }
    else { el.alt = src.alt || ""; el.draggable = false; }
    v.el = el;
    el.addEventListener(video ? "loadedmetadata" : "load", fit, {once: true});
    stage.append(el);
    fit();
    $("viewer-count").textContent = v.items.length > 1 ? `${v.at + 1} / ${v.items.length}` : "";
    for (const k of ["prev", "next"]) box.querySelector(`[data-v="${k}"]`).hidden = v.items.length < 2;
    const save = $("viewer-save");
    save.href = el.src;
    save.download = `am2strata-${Date.now()}.${video ? "mp4" : "png"}`;
  };
  const open = (el) => {
    const scope = el.closest(".img-results, .st-msg") || el.parentElement;
    v.items = [...scope.querySelectorAll("img, video")].filter(viewable);
    if (!v.items.includes(el)) v.items = [el];
    v.at = v.items.indexOf(el);
    v.last = document.activeElement;
    box.hidden = false;
    openBtn.hidden = true;
    show();
    box.querySelector('[data-v="close"]').focus();
  };
  const close = () => {
    if (v.el && v.el.pause) v.el.pause();
    box.hidden = true; stage.textContent = ""; v.el = null;
    if (v.last && v.last.focus) v.last.focus();
  };
  const step = (d) => { if (v.items.length > 1) { v.at = (v.at + d + v.items.length) % v.items.length; show(); } };
  const act = {prev: () => step(-1), next: () => step(1), in: () => zoomAt(1.25), out: () => zoomAt(0.8), fit,
               one: () => { const r = stage.getBoundingClientRect(); const [w, h] = size(); v.s = 1; v.x = (r.width - w) / 2; v.y = (r.height - h) / 2; paint(); },
               rotate: () => { v.rot = (v.rot + 90) % 360; fit(); }, close};

  document.addEventListener("click", (e) => {
    if (e.target.tagName === "IMG" && viewable(e.target) && !e.target.closest("a")) { e.preventDefault(); open(e.target); }
  });
  document.addEventListener("mouseover", (e) => {
    if (e.target.tagName === "IMG" && viewable(e.target)) e.target.classList.add("viewable");
    if (e.target === openBtn) return;
    if (e.target.tagName === "VIDEO" && viewable(e.target) && box.hidden) {
      const r = e.target.getBoundingClientRect();
      openBtn.style.left = `${r.right - 96}px`; openBtn.style.top = `${r.top + 8}px`;
      openBtn.hidden = false; openBtn.video = e.target;
    } else openBtn.hidden = true;
  });
  openBtn.onclick = () => openBtn.video && open(openBtn.video);
  box.querySelector(".viewer__bar").addEventListener("click", (e) => { const b = e.target.closest("[data-v]"); if (b) act[b.dataset.v](); });
  stage.addEventListener("wheel", (e) => { e.preventDefault(); zoomAt(e.deltaY < 0 ? 1.15 : 1 / 1.15, e.clientX, e.clientY); }, {passive: false});
  stage.addEventListener("dblclick", (e) => { if (v.s > v.fit * 1.01) fit(); else zoomAt(2.5, e.clientX, e.clientY); });
  // drag to pan, two fingers to pinch
  const touches = new Map();
  let drag = null, pinch = 0, moved = false;
  stage.addEventListener("pointerdown", (e) => {
    const onVideoBar = v.el && v.el.tagName === "VIDEO" && e.clientY > v.el.getBoundingClientRect().bottom - 48;
    if (onVideoBar) return;
    touches.set(e.pointerId, [e.clientX, e.clientY]);
    stage.setPointerCapture(e.pointerId);
    drag = {x: e.clientX - v.x, y: e.clientY - v.y}; moved = false; pinch = 0;
    stage.classList.add("is-dragging");
  });
  stage.addEventListener("pointermove", (e) => {
    if (!touches.has(e.pointerId)) return;
    touches.set(e.pointerId, [e.clientX, e.clientY]);
    if (touches.size === 2) {
      const [a, b] = [...touches.values()], d = Math.hypot(a[0] - b[0], a[1] - b[1]);
      if (pinch) zoomAt(d / pinch, (a[0] + b[0]) / 2, (a[1] + b[1]) / 2);
      pinch = d;
    } else if (drag) {
      v.x = e.clientX - drag.x; v.y = e.clientY - drag.y; moved = true; paint();
    }
  });
  const up = (e) => {
    touches.delete(e.pointerId); pinch = 0;
    if (touches.size === 1) { const [p] = touches.values(); drag = {x: p[0] - v.x, y: p[1] - v.y}; }
    if (!touches.size) { drag = null; stage.classList.remove("is-dragging"); }
  };
  stage.addEventListener("pointerup", (e) => { up(e); if (!moved && e.target === stage) close(); });
  stage.addEventListener("pointercancel", up);
  document.addEventListener("keydown", (e) => {
    if (box.hidden) return;
    const k = {Escape: "close", ArrowLeft: "prev", ArrowRight: "next", "+": "in", "=": "in", "-": "out", 0: "fit", 1: "one", r: "rotate"}[e.key];
    if (k) { e.preventDefault(); act[k](); }
  });
  window.addEventListener("resize", () => { if (!box.hidden) fit(); });
})();

// ------------------------------------------------------------------ Workshop: the rail, the jobs, your models (workshop.rs)
let wsTimer = null;
const ws = {files: {hf: [], adapters: [], gguf: [], datasets: [], prompts: []}, jobs: [], filter: "all"};
async function wsFetch(path, opts = {}) {
  const r = await fetch(path, {...opts, headers: {...headers(), ...(opts.body ? {"Content-Type": "application/json"} : {})}});
  const j = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(j.error?.message || (r.status === 401 ? "The Workshop needs the server's API key (Settings › Server and access)." : `HTTP ${r.status}`));
  return j;
}
// the cluster's machines for "Run on" (shown only when this server has workers)
async function wsNodes() {
  try {
    const n = await wsFetch("api/cluster/workshop");
    const sel = $("ws-node"), was = sel.value;
    const opts = [`<option value="">This machine${n.this?.node ? ` (${esc(n.this.node)})` : ""}</option>`, `<option value="any">Any (the idlest that can)</option>`];
    for (const w of n.workers || []) {
      const c = w.caps, gpu = c?.gpu?.cuda ? "CUDA" : c?.gpu?.metal ? "Metal" : "CPU";
      const why = !w.ready ? "not answering" : !c ? "no Workshop jobs" : !c.installed ? "no Workshop command" : `${gpu}, ${c.ram_free_gb} GB free`;
      opts.push(`<option value="${esc(w.name)}"${w.ready && c?.installed ? "" : " disabled"}>${esc(w.name)} · ${esc(why)}</option>`);
    }
    sel.innerHTML = opts.join("");
    sel.value = [...sel.options].some((o) => o.value === was && !o.disabled) ? was : "";
    $("ws-runon").hidden = !(n.workers || []).length;
    $("ws-keep-wrap").hidden = !sel.value || sel.value === "any";
  } catch { $("ws-runon").hidden = true; }
}
$("ws-node").onchange = () => { $("ws-keep-wrap").hidden = !$("ws-node").value || $("ws-node").value === "any"; };
async function loadWorkshop() {
  wsNodes();
  await wsFiles();
  refreshJobs();
  wsCtxRefresh();
}
let wsKnownDatasets = "";
const wsBase = (p) => String(p || "").replace(/\/+$/, "").split("/").pop();
const wsDir = (p) => String(p || "").replace(/\/+$/, "").split("/").slice(0, -1).join("/");
const wsItem = (x) => typeof x === "string" ? {path: x} : x;
function wsDur(s) {
  s = Math.max(0, Math.round(s));
  return s < 60 ? `${s} s` : s < 3600 ? `${Math.floor(s / 60)} min ${s % 60} s` : `${Math.floor(s / 3600)} h ${Math.round((s % 3600) / 60)} min`;
}
function wsAgo(t) {
  if (!t) return "";
  const s = Math.max(0, Date.now() / 1000 - t);
  return s < 90 ? "just now" : s < 3600 ? `${Math.round(s / 60)} min ago` : s < 86400 ? `${Math.round(s / 3600)} h ago` : `${Math.round(s / 86400)} d ago`;
}
async function wsFiles() {
  try {
    const f = await wsFetch("v1/workshop/files");
    ws.files = {hf: (f.hf_models || []).map(wsItem), adapters: (f.adapters || []).map(wsItem), gguf: (f.gguf || []).map(wsItem), packs: (f.packs || []).map(wsItem),
                datasets: (f.datasets || []).map(wsItem), prompts: (f.prompts || []).map(wsItem),
                suites: (f.suites || []).map(wsItem), reports: (f.reports || []).map(wsItem)};
    const ds = ws.files.datasets.map((x) => x.path);
    wsKnownDatasets = ds.join("\n");
    const pick = $("ws-r-pick"), was = pick.value;
    pick.innerHTML = ds.length ? ds.map((p) => `<option value="${esc(p)}">${esc(wsBase(p))}</option>`).join("") : '<option value="">(none yet)</option>';
    if (ds.includes(was)) pick.value = was;
    $("ws-folders").textContent = `It works in ${(f.folders || []).join(", ")}; results go to ${f.output_folder}.` +
      (f.installed ? "" : " (The am2strata-workshop command is not installed beside the server.)");
    wsOverview();
    wsUpcycleEst(); wsExportEst();
  } catch (e) { wsError(e.message); }
}
function wsError(m) { $("ws-error").textContent = m || ""; $("ws-error").hidden = !m; if (m) $("ws-work").scrollTo({top: 0, behavior: "smooth"}); }

// which rail step a job belongs to, and what a job read and wrote
const WS_STEP_OF = {datagen: "data", "private-data": "private", "private-import": "private", clean: "clean", loop: "loop", upcycle: "upcycle", "export-moe": "upcycle", branch: "branch", heal: "branch", "merge-branches": "merge-branches", grow: "grow", abliterate: "abliterate", train: "train", merge: "merge", convert: "convert", quantize: "quantize", strata: "install", pack: "pack", regress: "test", "grade-train": "grade"};
const wsJobIn = (x) => { const r = x.request || {}; return r.input || r.base || r.model || r.seeds || (r.sources || [])[0] || (r.inputs || [])[0] || ""; };
const wsJobOut = (x) => x.result?.output || x.output || "";
function wsJobCard(x) {
  const now = Date.now() / 1000, p = x.progress, running = x.state === "running";
  const badge = {queued: "st-badge--queued", running: "st-badge--generating", failed: "st-badge--error"}[x.state] || "";
  const time = running && x.started_at ? wsDur(now - x.started_at)
    : x.started_at && x.finished_at ? wsDur(x.finished_at - x.started_at) : x.state === "queued" ? "waiting" : "";
  // a log line names files by their full paths: the names are enough here (the details keep the paths)
  const short = (t) => String(t || "").replace(/(?:~|\/)?(?:[^\s/]+\/)+([^\s/]+)/g, "$1");
  let bar = "", line = short(x.last);
  if (running && p && p.total) {
    const pct = Math.min(100, (100 * p.done) / p.total);
    const eta = p.done > 0 && x.started_at ? ((now - x.started_at) * (p.total - p.done)) / p.done : null;
    bar = `<div class="st-progress" role="progressbar" aria-label="job ${x.id}" aria-valuemin="0" aria-valuemax="${p.total}" aria-valuenow="${p.done}">` +
      `<div class="st-progress__bar" style="width:${pct.toFixed(1)}%"></div></div>`;
    line = `${p.done} of ${p.total}${p.message ? ` · ${p.message}` : ""}${eta != null && p.done < p.total ? ` · about ${wsDur(eta)} left` : ""}`;
  }
  const out = wsJobOut(x), inp = wsJobIn(x);
  const name = (x.kind === "strata" || x.kind === "pack") && x.result?.model ? x.result.model : wsBase(out) || wsBase(inp) || x.kind;
  const size = x.result?.bytes ? fmtBytes(x.result.bytes) : "";
  const acts = [];
  if (x.state === "queued" || running) acts.push(`<button class="st-btn st-btn--danger" data-ws-cancel="${x.id}">Cancel</button>`);
  if (x.state === "done" && ["merge", "convert", "quantize", "loop", "upcycle", "export-moe", "abliterate", "train", "branch", "heal", "merge-branches", "grow"].includes(x.kind) && x.result) acts.push(`<button class="st-btn st-btn--secondary" data-ws-next="${x.id}">Use next</button>`);
  if ((x.kind === "datagen" && ["done", "cancelled"].includes(x.state)) || (x.kind === "clean" && x.state === "done")) acts.push(`<button class="st-btn st-btn--secondary" data-ws-review="${esc(x.output)}">Review</button>`);
  if (x.state === "done" && (x.kind === "strata" || (x.kind === "pack" && x.result?.model))) acts.push(`<button class="st-btn st-btn--secondary" data-ws-load="${esc(x.result?.model || "")}">Load it</button>`);
  const rows = [["Input", inp], ["Output", out], ["Node", x.node || ""], ["On the node", x.result?.remote_output || ""],
                ["Queued", x.queued_at ? new Date(x.queued_at * 1000).toLocaleString() : ""]].filter((r) => r[1]);
  return `<article class="ws-job" data-state="${esc(x.state)}">
    <div class="ws-job__top"><span class="ws-job__kind">${esc(x.kind)}</span><span class="ws-job__id">#${x.id}</span>
      <span class="st-badge ${badge}">${esc(x.state)}</span>${x.node ? `<span class="st-badge st-badge--reading ws-job__node" title="runs on ${esc(x.node)}; its files travel by hash">${esc(x.node)}</span>` : ""}<span class="ws-job__time">${esc(time)}</span></div>
    <div class="ws-job__name" title="${esc(out || inp)}"><span>${esc(name)}</span><span class="muted">${esc(size)}</span></div>
    ${bar}${line && !x.error ? `<div class="ws-job__line" title="${esc(line)}">${esc(line)}</div>` : ""}
    ${x.error ? `<div class="ws-job__err" title="${esc(x.error)}">${esc(short(x.error))}</div>` : ""}
    ${acts.length ? `<div class="ws-job__actions">${acts.join("")}</div>` : ""}
    ${rows.length ? `<details><summary>Details</summary><dl>${rows.map(([k, v]) => `<dt>${k}</dt><dd>${esc(v)}</dd>`).join("")}</dl>` +
      (x.last ? `<pre>${esc(x.last)}</pre>` : "") + `</details>` : ""}
  </article>`;
}
// (`pushed`: the jobs as the live channel just sent them; without it they are fetched)
async function refreshJobs(pushed = null) {
  clearTimeout(wsTimer);
  try {
    const j = pushed || await wsFetch("v1/workshop/jobs");
    const jobs = j.jobs || [];
    // a job that just ended: said once (not on the first look at the list)
    if (ws.seen) for (const x of jobs) {
      const was = ws.seen.get(x.id);
      if (was && was !== x.state && ["done", "failed"].includes(x.state)) {
        notifyDone(x.state === "done" ? `Workshop: ${x.kind} done` : `Workshop: ${x.kind} failed`,
          x.state === "done" ? `#${x.id} ${wsBase(wsJobOut(x))}` : `#${x.id} ${x.error || ""}`.slice(0, 140), () => showTab("workshop"));
      }
    }
    ws.seen = new Map(jobs.map((x) => [x.id, x.state]));
    ws.jobs = jobs;
    const active = jobs.filter((x) => x.state === "queued" || x.state === "running").length;
    const failed = jobs.filter((x) => x.state === "failed").length;
    $("ws-jobs-sum").textContent = jobs.length ? [active && `${active} active`, `${jobs.length - active - failed} done`, failed && `${failed} failed`].filter(Boolean).join(" · ") : "";
    $("ws-jobs-toggle").textContent = active ? `Jobs · ${active} active` : `Jobs (${jobs.length})`;
    const want = {all: () => true, running: (x) => x.state === "queued" || x.state === "running", done: (x) => x.state === "done",
                  failed: (x) => x.state === "failed" || x.state === "cancelled"}[ws.filter];
    const shown = jobs.filter(want);
    $("ws-jobs").innerHTML = shown.length ? shown.map(wsJobCard).join("")
      : `<p class="muted small">${jobs.length ? "No jobs here." : "No jobs yet. They show here as they run, newest first."}</p>`;
    // the rail: a dot on each step with a job running, finished or failed
    for (const d of document.querySelectorAll("[data-ws-dot]")) {
      const mine = jobs.filter((x) => WS_STEP_OF[x.kind] === d.dataset.wsDot);
      d.dataset.s = mine.some((x) => x.state === "queued" || x.state === "running") ? "running"
        : mine[0]?.state === "failed" ? "failed" : mine.some((x) => x.state === "done") ? "done" : "";
    }
    for (const b of document.querySelectorAll("[data-ws-cancel]")) b.onclick = async () => {
      try { await wsFetch(`v1/workshop/jobs/${b.dataset.wsCancel}`, {method: "DELETE"}); } catch (e) { wsError(e.message); }
      refreshJobs();
    };
    for (const b of document.querySelectorAll("[data-ws-next]")) b.onclick = () => {
      const x = jobs.find((y) => String(y.id) === b.dataset.wsNext);
      if (!x) return;
      const o = x.result.output;
      if (["loop", "merge", "abliterate"].includes(x.kind)) wsUse("convert", "ws-c-in", o); // a model folder → convert
      if (x.kind === "upcycle") wsUse("train", "ws-t-model", o);                    // an upcycled folder → train it
      if (x.kind === "export-moe") wsUse("install", "ws-s-in", o);                  // the qwen3moe GGUF → install
      if (x.kind === "branch") {                                                    // a branch → the merge's list
        const ta = $("ws-mb-branches"), have = ta.value.split("\n").map((l) => l.trim()).filter(Boolean);
        if (!have.includes(x.output || o)) ta.value = [...have, x.output || o].join("\n");
        if (!$("ws-mb-root").value.trim()) $("ws-mb-root").value = x.request?.model || "";
        wsUse("merge-branches", "ws-mb-branches", ta.value); wsMbEst();
      }
      if (x.kind === "heal") wsUse("branch", "ws-b-root", o);                       // the healed root → branch from it
      if (x.kind === "merge-branches" || x.kind === "grow") wsUse("install", "ws-s-in", o); // the mixture → install
      if (x.kind === "convert") wsUse("quantize", "ws-q-in", o);                    // GGUF → quantize
      if (x.kind === "train") { $("ws-m-base").value = x.request?.model || ""; wsUse("merge", "ws-m-adapter", x.output || o); } // adapter → merge
      if (x.kind === "quantize") wsUse("install", "ws-s-in", o);                    // quantized GGUF → install
    };
    for (const b of document.querySelectorAll("[data-ws-load]")) b.onclick = () => { showTab("settings"); showSection("models"); };
    for (const b of document.querySelectorAll("[data-ws-review]")) b.onclick = () => wsReviewOpen(b.dataset.wsReview);
    wsCurveRefresh(jobs);
    wsAblitRefresh(jobs);
    wsTestRefresh(jobs);
    wsGradeRefresh(jobs);
    wsPiRefresh(jobs);
    // something a job just made appears in the pickers and the overview
    const made = jobs.filter((x) => x.state === "done").map(wsJobOut).join("\n");
    if (made !== ws.made) { const first = ws.made === undefined; ws.made = made; if (!first) wsFiles(); else wsOverview(); }
    // while jobs run: pushed by the live channel, else asked for again
    if (tab === "workshop" && !live.has("workshop") && active) wsTimer = setTimeout(refreshJobs, 1500);
  } catch (e) { wsError(e.message); }
}
live.on("workshop", (d) => { if (tab === "workshop") refreshJobs(d); });
function fmtBytes(b) { return b >= 1e9 ? `${(b / 1e9).toFixed(2)} GB` : b >= 1e6 ? `${(b / 1e6).toFixed(1)} MB` : `${Math.round(b / 1e3)} KB`; }
$("ws-filter").addEventListener("click", (e) => {
  const b = e.target.closest("[data-f]");
  if (!b) return;
  ws.filter = b.dataset.f;
  for (const x of $("ws-filter").children) x.setAttribute("aria-checked", String(x === b));
  refreshJobs({jobs: ws.jobs});
});
const wsJobsOpen = (open) => { $("ws").dataset.jobsOpen = String(open); $("ws-jobs-toggle").setAttribute("aria-expanded", String(open)); };
$("ws-jobs-toggle").onclick = () => wsJobsOpen(true);
$("ws-jobs-close").onclick = () => wsJobsOpen(false);

async function wsSubmit(body, btn) {
  wsError("");
  const label = btn.textContent; btn.disabled = true;
  try {
    for (const k of Object.keys(body)) if (body[k] === "") delete body[k];
    // a training on a released private dataset (Use in Drishti training) never names another machine
    const privateTrain = body.kind === "train" && $("ws-t-data").dataset.private === "1";
    const node = $("ws-runon").hidden || privateTrain ? "" : $("ws-node").value;
    if (node) { body.node = node; if (node !== "any" && $("ws-keep").checked) body.keep_on_node = true; }
    const j = await wsFetch("v1/workshop/jobs", {method: "POST", body: JSON.stringify(body)});
    toast("success", `Job #${j.id} queued`, `${body.kind}${j.node ? ` on ${j.node}` : j.picked ? ` on ${j.picked}` : ""}: it shows under Jobs`);
    refreshJobs();
  } catch (e) { wsError(e.message); }
  finally { btn.disabled = false; btn.textContent = label; }
}
$("ws-loop").onclick = (e) => wsSubmit({kind: "loop", input: $("ws-lp-in").value.trim(), start: Number($("ws-lp-start").value),
  end: Number($("ws-lp-end").value), passes: Number($("ws-lp-passes").value), output: $("ws-lp-out").value.trim()}, e.currentTarget);
$("ws-upcycle").onclick = (e) => wsSubmit({...wsUpReq(), output: $("ws-u-out").value.trim()}, e.currentTarget);
$("ws-u-train").onclick = () => {
  const done = ws.jobs.find((x) => x.kind === "upcycle" && x.state === "done");
  const up = ws.files.hf.find((x) => x.moe);
  wsUse("train", "ws-t-model", done?.result?.output || up?.path || "");
};
$("ws-export-moe").onclick = (e) => wsSubmit({kind: "export-moe", input: $("ws-x-in").value.trim(), adapter: $("ws-x-adapter").value.trim(),
  type: $("ws-x-type").value, pre_tokenizer: $("ws-x-pre").value.trim(), output: $("ws-x-out").value.trim(), pack: $("ws-x-pack").checked}, e.currentTarget);

// LoRA upcycling: a model's size as a mixture, counted as the Workshop counts it (model.rs MoeSpec::params): each
// block's feed-forward becomes `experts` experts of `ffE` neurons (the whole feed-forward at full width), `top_k` of
// them per token, plus a router per block
function wsMoeCount(d, experts, topK, ffE) {
  const n = (v) => Number(v) || 0;
  const [h, ff, layers, vocab, heads] = [n(d.hidden), n(d.intermediate), n(d.layers), n(d.vocab), n(d.heads)];
  if (!h || !ff || !layers || !vocab || !heads) return null;
  const kv = n(d.kv_heads) || heads, hd = n(d.head_dim) || h / heads;
  const extra = d.family === "qwen2" ? heads * hd + 2 * kv * hd : d.family === "qwen3" ? 2 * hd : 0;
  const block = 2 * h * heads * hd + 2 * h * kv * hd + 3 * h * ff + 2 * h + extra;
  const dense = vocab * h * (d.tied ? 1 : 2) + layers * block + h;
  const ffn = 3 * h * ff, expert = 3 * h * (ffE > 0 && ffE < ff ? ffE : ff), router = experts * h;
  return {dense, total: dense + layers * (experts * expert - ffn + router), active: dense + layers * (topK * expert - ffn + router),
          groups: ffE > 0 && ffE < ff ? ff / ffE : 1, ff,
          // the export at about 4.5, 8.5 and 16 bits a weight (the routers and norms stay f32)
          bytes: (bits) => (dense + layers * (experts * expert - ffn)) * bits / 8};
}
const wsParams = (p) => p >= 1e9 ? `${(p / 1e9).toFixed(2)} B` : p >= 1e6 ? `${(p / 1e6).toFixed(1)} M` : `${Math.round(p / 1e3)} K`;
function wsUpcycleEst() {
  const box = $("ws-u-est");
  const path = $("ws-u-in").value.trim();
  const experts = Math.max(2, Number($("ws-u-experts").value) || 10), topK = Math.min(experts, Math.max(1, Number($("ws-u-topk").value) || 1));
  const ffE = Number($("ws-u-ff").value) || 0;
  const m = (ws.files?.hf || []).find((x) => x.path === path);
  // the fine-grained fields show when the width is below the model's feed-forward
  const fineShown = ffE > 0 && (!m?.dims?.intermediate || ffE < Number(m.dims.intermediate));
  for (const el of document.querySelectorAll("[data-ws-fine]")) el.hidden = !fineShown;
  if (!m) { box.innerHTML = `<p class="muted small">${path ? "Not a model folder the Workshop has listed, so its size is not known here; the job says it when it runs." : "Choose a model to see its size as a mixture."}</p>`; return; }
  if (m.moe) { box.innerHTML = `<p class="muted small">This folder is upcycled already (${m.moe.experts} experts${m.moe.expert_ff ? ` of ${m.moe.expert_ff} neurons` : ""}, top-${m.moe.top_k}). Train it, or export it below.</p>`; return; }
  const c = m.dims && wsMoeCount(m.dims, experts, topK, ffE);
  if (!c) { box.innerHTML = '<p class="muted small">Its config.json does not give the sizes needed to count the parameters.</p>'; return; }
  const q4 = m.dims.vocab ? c.bytes(4.5) : 0;
  box.innerHTML = `<dl class="ws-moe-nums"><div><dt>Dense now</dt><dd>${wsParams(c.dense)}</dd></div><div><dt>Total as a mixture</dt><dd>${wsParams(c.total)}</dd></div>` +
    `<div><dt>Active per token</dt><dd>${wsParams(c.active)}</dd></div><div><dt>Export, Q4_K</dt><dd>about ${fmtBytes(q4)}</dd></div>` +
    `<div><dt>Q8_0</dt><dd>about ${fmtBytes(c.bytes(8.5))}</dd></div><div><dt>F16</dt><dd>about ${fmtBytes(c.bytes(16))}</dd></div></dl>` +
    (c.groups > 1
      ? `<p class="muted small">${c.groups} neuron groups of ${ffE}, ${experts / c.groups} copies each${experts % c.groups ? ` <strong class="msg-error">(the experts must be a multiple of ${c.groups})</strong>` : ""}. ` +
        `Each token uses ${topK} × ${ffE} of the ${c.ff} neurons, so it costs about ${(c.active / c.dense).toFixed(2)}× the dense model, and the copy is <strong>not</strong> the dense model at the start: the dense-start check measures the gap that training wins back.</p>`
      : `<p class="muted small">${topK === 1 ? "One expert per token: each token costs what it does on the dense model." : `${topK} experts per token: each token costs about ${(c.active / c.dense).toFixed(1)}× the dense model.`}</p>`) +
    `<p class="muted small">The copy links the weights, so it takes no extra disk until it is exported.</p>`;
}
function wsExportEst() {
  const box = $("ws-x-est");
  const m = (ws.files?.hf || []).find((x) => x.path === $("ws-x-in").value.trim());
  if (!m?.moe || !m.dims) { box.innerHTML = m && !m.moe ? '<p class="muted small">This folder is not upcycled: make the upcycled copy first.</p>' : ""; return; }
  const c = wsMoeCount(m.dims, m.moe.experts, m.moe.top_k, Number(m.moe.expert_ff) || 0);
  const bits = {q4_k: 4.5, q8_0: 8.5, q6_k: 6.6, q5_k: 5.5, f16: 16, f32: 32}[$("ws-x-type").value] || 4.5;
  box.innerHTML = c ? `<p class="muted small">${m.moe.experts} experts, top-${m.moe.top_k}: ${wsParams(c.total)} parameters, ${wsParams(c.active)} active per token. ` +
    `The file is about ${fmtBytes(c.bytes(bits))}, written one tensor at a time, so it needs that much free disk and no more.</p>` : "";
}
for (const id of ["ws-u-in", "ws-u-experts", "ws-u-topk", "ws-u-ff"]) $(id).addEventListener("input", wsUpcycleEst);
$("ws-u-in").addEventListener("change", wsUpcycleEst);
for (const id of ["ws-x-in", "ws-x-type"]) { $(id).addEventListener("input", wsExportEst); $(id).addEventListener("change", wsExportEst); }
// abliterate, upcycle and export-moe: the server's estimate (the job's own command with --estimate), shown under the form
const wsAblitReq = () => ({kind: "abliterate", input: $("ws-a-in").value.trim(), harmful: $("ws-a-harmful").value.trim(),
  harmless: $("ws-a-harmless").value.trim(), layer: $("ws-a-layer").value.trim() || "auto", scale: Number($("ws-a-scale").value) || 1,
  check: Number($("ws-a-check").value) || 0, devices: $("ws-a-devs").querySelector('[aria-checked="true"]')?.dataset.dev || "cpu",
  output: $("ws-a-out").value.trim() || undefined});
const wsJobEstSeq = {};
async function wsJobEstimate(req, boxId, ready) {
  const box = $(boxId);
  if (!ready) { box.innerHTML = ""; return; }
  const seq = (wsJobEstSeq[boxId] = (wsJobEstSeq[boxId] || 0) + 1);
  box.innerHTML = '<p class="muted small">Estimating…</p>';
  try {
    const e = await wsFetch("v1/workshop/estimate", {method: "POST", body: JSON.stringify(req)});
    if (seq !== wsJobEstSeq[boxId]) return;
    const warn = (l) => /NOT ENOUGH|DOES NOT FIT|THIS IS OVER/.test(l);
    box.innerHTML = `<ul class="small">${(e.lines || []).map((l) => `<li${warn(l) ? ' class="msg-error"' : ""}>${esc(l)}</li>`).join("")}</ul>`;
  } catch (err) { if (seq === wsJobEstSeq[boxId]) box.innerHTML = `<p class="msg-error small">${esc(err.message)}</p>`; }
}
let wsJobEstTimer = {};
function wsJobEstimateSoon(boxId, make, ready) { clearTimeout(wsJobEstTimer[boxId]); wsJobEstTimer[boxId] = setTimeout(() => wsJobEstimate(make(), boxId, ready()), 700); }
const wsAblitEstSoon = () => wsJobEstimateSoon("ws-a-est", wsAblitReq, () => { const r = wsAblitReq(); return !!(r.input && r.harmful && r.harmless); });
for (const id of ["ws-a-in", "ws-a-harmful", "ws-a-harmless", "ws-a-check"]) $(id).addEventListener("change", wsAblitEstSoon);
$("ws-a-devs").addEventListener("click", (e) => {
  const b = e.target.closest("[data-dev]");
  if (!b) return;
  for (const x of $("ws-a-devs").children) x.setAttribute("aria-checked", String(x === b));
  wsAblitEstSoon();
});
$("ws-abliterate").onclick = (e) => {
  const req = wsAblitReq();
  // on the GPUs it takes them from the chat model, as training does: the owner's yes first
  if (wsGpuYes(req.devices, "This abliteration")) wsSubmit(req, e.currentTarget);
};
function wsUpReq() {
  const r = {kind: "upcycle", input: $("ws-u-in").value.trim(), experts: Number($("ws-u-experts").value) || 10, top_k: Number($("ws-u-topk").value) || 1};
  const m = (ws.files?.hf || []).find((x) => x.path === r.input);
  const ffE = Number($("ws-u-ff").value) || 0;
  if (ffE > 0 && (!m?.dims?.intermediate || ffE < Number(m.dims.intermediate))) {
    const rank = $("ws-u-rank").value.trim(), calib = $("ws-u-calib").value.trim();
    Object.assign(r, {expert_ff: ffE, split: $("ws-u-split").value});
    if (calib) r.calib = calib;
    if (rank !== "") { r.expert_rank = Number(rank); if ($("ws-u-shared").checked) r.shared_a = true; }
    if (calib && $("ws-u-check").checked) r.dense_start_check = true;
  }
  return r;
}
const wsUpEstSoon = () => wsJobEstimateSoon("ws-u-train-est", wsUpReq, () => { const m = (ws.files?.hf || []).find((x) => x.path === $("ws-u-in").value.trim()); return !!m && !m.moe; });
for (const id of ["ws-u-in", "ws-u-experts", "ws-u-topk", "ws-u-ff", "ws-u-split", "ws-u-rank", "ws-u-calib", "ws-u-shared", "ws-u-check"]) $(id).addEventListener("change", wsUpEstSoon);
const wsXReq = () => ({kind: "export-moe", input: $("ws-x-in").value.trim(), adapter: $("ws-x-adapter").value.trim() || undefined, type: $("ws-x-type").value,
  output: $("ws-x-out").value.trim() || undefined});
const wsXEstSoon = () => wsJobEstimateSoon("ws-x-srv-est", wsXReq, () => !!(ws.files?.hf || []).find((x) => x.path === $("ws-x-in").value.trim() && x.moe));
for (const id of ["ws-x-in", "ws-x-adapter", "ws-x-type"]) $(id).addEventListener("change", wsXEstSoon);
$("ws-merge").onclick = (e) => wsSubmit({kind: "merge", base: $("ws-m-base").value.trim(), adapter: $("ws-m-adapter").value.trim(), output: $("ws-m-out").value.trim()}, e.currentTarget);
$("ws-convert").onclick = (e) => wsSubmit({kind: "convert", input: $("ws-c-in").value.trim(), outtype: $("ws-c-type").value, pre_tokenizer: $("ws-c-pre").value.trim(), output: $("ws-c-out").value.trim()}, e.currentTarget);
$("ws-strata").onclick = (e) => wsSubmit({kind: "strata", input: $("ws-s-in").value.trim(), name: $("ws-s-name").value.trim(), display_name: $("ws-s-display").value.trim(), overwrite: $("ws-s-over").checked, pack: $("ws-s-pack").checked}, e.currentTarget);
$("ws-pack").onclick = (e) => wsSubmit({kind: "pack", input: $("ws-p-in").value.trim(), name: $("ws-p-name").value.trim(), display_name: $("ws-p-display").value.trim(),
  mmproj: $("ws-p-mmproj").value.trim(), profile: $("ws-p-profile").value.trim(), defaults: $("ws-p-defaults").value.trim(), output: $("ws-p-out").value.trim(),
  install: $("ws-p-install").checked, overwrite: $("ws-p-over").checked}, e.currentTarget);
$("ws-quantize").onclick = (e) => wsSubmit({kind: "quantize", input: $("ws-q-in").value.trim(), type: $("ws-q-type").value, output: $("ws-q-out").value.trim()}, e.currentTarget);

// the rail: one step at a time (the last one chosen is remembered)
function wsStep(id) {
  if (!document.querySelector(`[data-ws-panel="${id}"]`)) id = "overview";
  for (const b of document.querySelectorAll("[data-ws-step]")) b.setAttribute("aria-selected", String(b.dataset.wsStep === id));
  for (const p of document.querySelectorAll("[data-ws-panel]")) p.hidden = p.dataset.wsPanel !== id;
  store.set("ws-step", id);
  $("ws-work").scrollTop = 0;
  if (id === "library") wsLibLoad();
  if (id === "train") { wsCurveId = null; wsCurveRefresh(); }
  if (id === "abliterate") { wsAblitId = null; wsAblitRefresh(); wsAblitEstSoon(); }
  if (id === "test") { wsTestId = null; wsTestRefresh(); }
  if (id === "grade") { wsGradeId = null; wsGradeRefresh(); }
  if (id === "upcycle") { wsUpcycleEst(); wsExportEst(); wsUpEstSoon(); wsXEstSoon(); }
  if (id === "overview") wsOverview();
  if (id === "private") { wsPdModels(); wsPdList(); }
}
function wsUse(step, inputId, path) {
  wsStep(step); $(inputId).value = path; wsPick.quiet = true; $(inputId).focus(); wsPick.quiet = false;
  if (step === "upcycle") { wsUpcycleEst(); wsExportEst(); wsUpEstSoon(); wsXEstSoon(); }
}
$("ws-steps").addEventListener("click", (e) => { const b = e.target.closest("[data-ws-step]"); if (b) wsStep(b.dataset.wsStep); });
$("ws-steps").addEventListener("keydown", (e) => {
  if (!["ArrowDown", "ArrowUp"].includes(e.key)) return;
  const all = [...document.querySelectorAll("[data-ws-step]")], i = all.indexOf(document.activeElement);
  if (i < 0) return;
  e.preventDefault();
  const b = all[(i + (e.key === "ArrowDown" ? 1 : all.length - 1)) % all.length];
  b.focus(); wsStep(b.dataset.wsStep);
});

// the overview: what the Workshop has made or can use, with where each came from and what comes next
function wsOverview() {
  const box = $("ws-ov");
  if (!box || box.closest("[data-ws-panel]").hidden) return;
  const byOut = new Map();
  for (const x of ws.jobs) if (x.state === "done" && wsJobOut(x) && !byOut.has(wsJobOut(x))) byOut.set(wsJobOut(x), x);
  const from = (path) => { const x = byOut.get(path); return x ? `made by #${x.id} ${x.kind}${wsJobIn(x) ? ` from ${wsBase(wsJobIn(x))}` : ""}` : ""; };
  const btn = (label, step, input, path) => `<button class="st-btn st-btn--secondary" data-ws-use="${step}|${input}|${esc(path)}">${label}</button>`;
  const card = (x, tags, actions) => `<article class="st-card ws-art">
      <div class="ws-art__name" title="${esc(x.path)}">${esc(wsBase(x.path))}</div>
      <div class="ws-art__meta">${tags.join("")}${x.bytes ? `<span>${fmtBytes(x.bytes)}</span>` : ""}${x.modified ? `<span>${wsAgo(x.modified)}</span>` : ""}</div>
      ${from(x.path) ? `<div class="ws-art__from">${esc(from(x.path))}</div>` : ""}
      <div class="ws-art__actions">${actions}</div></article>`;
  const tag = (t, cls = "") => `<span class="ws-tag${cls}">${esc(t)}</span>`;
  const installed = ws.jobs.filter((x) => (x.kind === "strata" || x.kind === "pack") && x.state === "done" && x.result?.model);
  const groups = [
    ["Installed models", installed.map((x) => `<article class="st-card ws-art"><div class="ws-art__name">${esc(x.result.display_name || x.result.model)}</div>
      <div class="ws-art__meta">${tag(x.result.architecture || "model")}<span>${esc(x.result.model)}</span></div>
      <div class="ws-art__from">${esc(from(x.result.output) || `installed by #${x.id} from ${wsBase(wsJobIn(x))}`)}</div>
      <div class="ws-art__actions"><button class="st-btn st-btn--secondary" data-ws-load>Load it</button></div></article>`)],
    ["Model folders", ws.files.hf.map((x) => card(x, [x.arch ? tag(x.arch) : "", x.loop ? tag(`loop ${x.loop.start}–${x.loop.end - 1} ×${x.loop.passes}`, " ws-tag--loop") : "",
        x.moe ? tag(`MoE ${x.moe.experts}×top-${x.moe.top_k}`, " ws-tag--moe") : "", x.private ? tag("private", " ws-tag--private") : ""],
      (x.moe ? btn("Train", "train", "ws-t-model", x.path) + btn("Export MoE", "upcycle", "ws-x-in", x.path)
             : btn("Convert", "convert", "ws-c-in", x.path) + btn("Upcycle", "upcycle", "ws-u-in", x.path))
        + (x.loop ? "" : btn("Loop", "loop", "ws-lp-in", x.path)) + btn("Merge into", "merge", "ws-m-base", x.path)
        + (x.private ? "" : btn("Abliterate", "abliterate", "ws-a-in", x.path))))],
    ["Adapters", ws.files.adapters.map((x) => card(x, [tag("LoRA")], btn("Merge", "merge", "ws-m-adapter", x.path)))],
    ["GGUF files", ws.files.gguf.map((x) => card(x, [tag("GGUF")], btn("Quantize", "quantize", "ws-q-in", x.path) + btn("Install", "install", "ws-s-in", x.path) + btn("Make pack", "pack", "ws-p-in", x.path)))],
    ["Kosha packs", (ws.files.packs || []).map((x) => card(x, [tag("Kosha")], ""))],
    ["Datasets", ws.files.datasets.map((x) => card(x, [tag("JSONL")], `<button class="st-btn st-btn--secondary" data-ws-review="${esc(x.path)}">Review</button>`))],
  ].filter(([, items]) => items.length);
  box.innerHTML = groups.length ? groups.map(([h, items]) => `<section class="ws-ov__group"><h4>${h} · ${items.length}</h4><div class="ws-ov__grid">${items.join("")}</div></section>`).join("")
    : '<p class="muted small">Nothing yet. Start with Generate data, or point a step at a Hugging Face model folder.</p>';
  for (const b of box.querySelectorAll("[data-ws-use]")) b.onclick = () => { const [step, input, ...p] = b.dataset.wsUse.split("|"); wsUse(step, input, p.join("|")); };
  for (const b of box.querySelectorAll("[data-ws-review]")) b.onclick = () => wsReviewOpen(b.dataset.wsReview);
  for (const b of box.querySelectorAll("[data-ws-load]")) b.onclick = () => { showTab("settings"); showSection("models"); };
}

// the path picker: every path field lists what the Workshop knows of that kind, and still takes a typed path
const wsPick = {input: null, items: [], i: -1};
function wsPickShow(input) {
  const kind = input.dataset.wsPick, q = input.value.trim().toLowerCase();
  wsPick.input = input;
  wsPick.items = (ws.files[kind] || []).filter((x) => !q || x.path.toLowerCase().includes(q)).slice(0, 60);
  wsPick.i = -1;
  const box = $("ws-pick"), r = input.getBoundingClientRect();
  box.innerHTML = wsPick.items.length ? wsPick.items.map((x, i) => `<button type="button" role="option" data-i="${i}" aria-selected="false">` +
      `<b>${esc(wsBase(x.path))}</b><i>${x.bytes ? fmtBytes(x.bytes) : ""}</i><small>${esc(wsDir(x.path))}</small></button>`).join("")
    : `<p>${(ws.files[kind] || []).length ? "No match: a full path works too." : "Nothing of this kind yet: type a full path."}</p>`;
  Object.assign(box.style, {left: `${r.left}px`, top: `${r.bottom + 4}px`, width: `${r.width}px`});
  box.hidden = false;
  const below = innerHeight - r.bottom;
  if (below < 220 && r.top > below) Object.assign(box.style, {top: "", bottom: `${innerHeight - r.top + 4}px`});
  else box.style.bottom = "";
}
const wsPickHide = () => { $("ws-pick").hidden = true; wsPick.input = null; };
function wsPickChoose(i) {
  const x = wsPick.items[i];
  if (!x || !wsPick.input) return;
  wsPick.input.value = x.path;
  wsPick.input.dispatchEvent(new Event("change", {bubbles: true}));
  wsPickHide();
}
document.addEventListener("focusin", (e) => { if (e.target.matches?.("[data-ws-pick]") && !wsPick.quiet) wsPickShow(e.target); });
document.addEventListener("input", (e) => { if (e.target.matches?.("[data-ws-pick]")) wsPickShow(e.target); });
document.addEventListener("focusout", (e) => { if (e.target.matches?.("[data-ws-pick]")) setTimeout(() => { if (document.activeElement !== wsPick.input) wsPickHide(); }, 120); });
document.addEventListener("keydown", (e) => {
  if (!wsPick.input || e.target !== wsPick.input || $("ws-pick").hidden) return;
  const n = wsPick.items.length;
  if (e.key === "Escape") { wsPickHide(); return; }
  if (e.key === "Enter" && wsPick.i >= 0) { e.preventDefault(); wsPickChoose(wsPick.i); return; }
  if (!n || !["ArrowDown", "ArrowUp"].includes(e.key)) return;
  e.preventDefault();
  wsPick.i = (wsPick.i + (e.key === "ArrowDown" ? 1 : n - 1) + (wsPick.i < 0 && e.key === "ArrowUp" ? 1 : 0)) % n;
  for (const b of $("ws-pick").children) b.setAttribute?.("aria-selected", String(Number(b.dataset.i) === wsPick.i));
  $("ws-pick").children[wsPick.i]?.scrollIntoView({block: "nearest"});
});
$("ws-pick").addEventListener("mousedown", (e) => { const b = e.target.closest("[data-i]"); if (b) { e.preventDefault(); wsPickChoose(Number(b.dataset.i)); } });
$("ws-work").addEventListener("scroll", wsPickHide, {passive: true});
window.addEventListener("resize", wsPickHide);

// ------------------------------------------------------------------ Workshop: training data (datagen) and its review
const wsRecipe = () => {
  const r = $("ws-d-recipe").value, builtIn = ["code", "indic", "translate"].includes(r);
  $("ws-d-src-box").hidden = r === "instruct" || r === "indic"; $("ws-d-seed-box").hidden = r !== "instruct";
  $("ws-d-src-note").textContent = builtIn ? (r === "code" ? "optional: your code, to ask about it" : "optional: texts to translate")
    : "files or folders, one per line";
  $("ws-d-langs-box").hidden = !builtIn; $("ws-d-check-box").hidden = r !== "code";
  $("ws-d-langs").placeholder = r === "code" ? "Rust, Python, TypeScript … (Rust most when empty)" : "hi, ta, te, bn, mr … or Hindi, Tamil …";
  $("ws-d-langs-note").textContent = r === "code" ? "programming languages" : "all 15 when empty";
};
wsRecipe();
$("ws-d-recipe").onchange = wsRecipe;
$("ws-d-files").onchange = async (e) => {
  const files = [...e.target.files];
  e.target.value = "";
  wsError("");
  for (const [i, f] of files.entries()) {
    $("ws-d-up").textContent = `Adding ${f.name} (${i + 1} of ${files.length})…`;
    try {
      const r = await fetch(`v1/workshop/uploads?name=${encodeURIComponent(f.name)}`, {method: "POST", headers: headers(), body: f});
      const j = await r.json().catch(() => ({}));
      if (!r.ok) throw new Error(j.error?.message || `HTTP ${r.status}`);
      const box = $("ws-d-sources");
      box.value = (box.value.trim() ? box.value.trim() + "\n" : "") + j.path;
    } catch (err) { wsError(`${f.name}: ${err.message}`); }
  }
  $("ws-d-up").textContent = files.length ? `${files.length} file${files.length > 1 ? "s" : ""} added.` : "";
};
$("ws-datagen").onclick = (e) => {
  const n = (id) => { const v = $(id).value.trim(); return v === "" ? "" : Number(v); };
  const body = {kind: "datagen", recipe: $("ws-d-recipe").value, count: n("ws-d-count"), min_score: Number($("ws-d-judge").value),
    per_chunk: n("ws-d-per"), chunk_chars: n("ws-d-chunk"), temperature: n("ws-d-temp"), topic: $("ws-d-topic").value.trim(),
    language: $("ws-d-lang").value.trim(), output: $("ws-d-out").value.trim()};
  if (body.recipe === "instruct") body.seeds = $("ws-d-seeds").value.trim();
  else if (body.recipe !== "indic") body.sources = $("ws-d-sources").value.split("\n").map((x) => x.trim()).filter(Boolean);
  if (["code", "indic", "translate"].includes(body.recipe)) {
    body.language = $("ws-d-langs").value.trim();
    if ($("ws-d-seed").value.trim() !== "") body.seed = n("ws-d-seed");
    if (body.recipe === "code") body.check_code = $("ws-d-check").checked;
  }
  wsSubmit(body, e.currentTarget);
};

// ------------------------------------------------------------------ Workshop: private data (docs/internal/PRIVATE-DATA.md)
// the Model list: only local models the job accepts (a mark: private, uncensored or abliterated; never remote or a mix)
async function wsPdModels() {
  let models = [];
  try { const r = await fetch("api/models", {headers: headers()}); if (r.ok) models = (await r.json()).models || []; } catch (e) { return; }
  const sel = $("ws-p-model"), was = sel.value;
  const ok = models.filter((m) => (m.marks || []).length && !m.remote && !m.mix && m.status !== "remote");
  // always a named model: the job uses exactly the one shown, never "whatever is loaded"
  sel.innerHTML = ok.length ? ok.map((m) =>
    `<option value="${esc(m.id)}">${esc(m.id)} · ${m.multimodal ? "reads images" : "text only"} · ${esc(m.marks.join(", "))}</option>`).join("")
    : `<option value="">(no accepted model installed)</option>`;
  const keep = was || store.get("ws-p-model", "");
  if (ok.some((m) => m.id === keep)) sel.value = keep;
  else if (ok.length) sel.value = (ok.find((m) => m.multimodal) || ok[0]).id;
  $("ws-p-model-hint").textContent = ok.length ? "local models marked private, uncensored or abliterated"
    : "none installed: a run config needs \"private\", \"uncensored\" or \"abliterated\": true";
}
// the viewer: kept pictures (fetched with the key, shown from memory, never cached) and the dropped files (names only)
let wsPdUrls = [], wsPdOffset = 0;
const WS_PD_PAGE = 48;
const WS_PD_REASON = {minor_safety: "minor-safety check", age_minor: "age: minor", age_uncertain: "age: uncertain",
  age_not_adult: "age: no answer", blocked_before: "blocked earlier", real_person: "real person (kept, no prompt)",
  model_error: "model gave no answer", unparsable: "unreadable reply", decode_error: "video not decoded", read_error: "file not readable", owner_blocked: "blocked by you"};
const WS_PD_ACTION = {keep_blocked: "Keep blocked", delete_file: "Delete file", retry: "Retry", owner_blocked: "Blocked by you"};
async function wsPdList() {
  let l;
  try { l = await wsFetch("v1/workshop/private-data"); } catch (e) { $("ws-pd-summary").textContent = e.message; return; }
  const sel = $("ws-pd-set"), was = sel.value || store.get("ws-pd-set", "");
  const sets = l.datasets || [];
  sel.innerHTML = sets.length ? sets.map((d) => `<option value="${esc(d.name)}">${esc(d.name)} · ${d.kept} kept · ${d.dropped} dropped` +
    (d.unreviewed ? ` · ${d.unreviewed} to review` : "") + `</option>`).join("") : `<option value="">(none yet)</option>`;
  if (sets.some((d) => d.name === was)) sel.value = was;
  wsPdOffset = 0;
  wsPdShow();
}
async function wsPdShow() {
  const name = $("ws-pd-set").value;
  for (const u of wsPdUrls) URL.revokeObjectURL(u);
  wsPdUrls = [];
  $("ws-pd-grid").innerHTML = ""; $("ws-pd-dropped").innerHTML = ""; $("ws-pd-detail").hidden = true;
  $("ws-pd-prev").hidden = $("ws-pd-next").hidden = $("ws-pd-retry").hidden = true;
  if (!name) { $("ws-pd-summary").textContent = "No private dataset yet."; return; }
  store.set("ws-pd-set", name);
  let d;
  try { d = await wsFetch(`v1/workshop/private-data/${encodeURIComponent(name)}?offset=${wsPdOffset}&limit=${WS_PD_PAGE}`); }
  catch (e) { $("ws-pd-summary").textContent = e.message; return; }
  const queued = d.dropped.filter((r) => r.retry_queued).length;
  $("ws-pd-summary").textContent = `${d.total} kept · ${d.dropped.length} dropped` + (queued ? ` · ${queued} sent back` : "");
  $("ws-pd-retry").hidden = !queued;
  $("ws-pd-retry").textContent = `Read ${queued} sent-back file${queued === 1 ? "" : "s"} again`;
  $("ws-pd-prev").hidden = wsPdOffset === 0;
  $("ws-pd-next").hidden = wsPdOffset + WS_PD_PAGE >= d.total;
  $("ws-pd-grid").innerHTML = d.items.map((it) => `<button type="button" class="ws-pd-item" data-pd-id="${it.id}" aria-pressed="false">` +
    `<img alt="kept item ${it.id}" loading="lazy"><span>${esc(it.name || "")}${it.frame_t != null ? ` · ${esc(it.frame_t)} s` : ""}</span></button>`).join("")
    || `<p class="muted">Nothing kept.</p>`;
  const byId = Object.fromEntries(d.items.map((it) => [it.id, it]));
  for (const b of $("ws-pd-grid").querySelectorAll("[data-pd-id]")) {
    b.onclick = () => {
      for (const o of $("ws-pd-grid").querySelectorAll("[data-pd-id]")) o.setAttribute("aria-pressed", String(o === b));
      const it = byId[b.dataset.pdId], box = $("ws-pd-detail");
      box.innerHTML = `<p class="mono">${esc(it.file)}</p><p>${esc(it.description || "")}</p>` +
        (it.tags?.length ? `<p class="muted">${it.tags.map(esc).join(", ")}</p>` : "") +
        `<p><button type="button" class="st-btn st-btn--ghost" id="ws-pd-block">Block this</button> ` +
        `<span class="muted">takes it out of the dataset and blocks its file for every later run${it.frame_t != null ? " (the whole video)" : ""}</span></p>`;
      box.hidden = false;
      $("ws-pd-block").onclick = (e) => wsPdBlock(name, it, e.currentTarget);
    };
    // one at a time, so a page of pictures never floods the server
    wsPdPicture(name, b);
  }
  const rows = d.dropped.map((r) => `<tr><td>${esc(r.name || "")}</td><td class="mono">${esc(r.file)}</td>` +
    `<td>${esc(WS_PD_REASON[r.reason] || r.reason)}<br><span class="muted">${esc(r.detail)}</span></td>` +
    `<td>${r.review ? esc(WS_PD_ACTION[r.review] || r.review.replace("_", " ")) : r.reason === "real_person" ? "" : "<em>to review</em>"}${r.retry_queued ? " · sent back" : ""}</td>` +
    `<td>${r.actions.filter((a) => !(a === "retry" && (r.retry_queued || r.review === "retry")) && r.review !== "delete_file").map((a) =>
      `<button type="button" class="st-btn st-btn--ghost" data-pd-act="${a}" data-pd-sha="${esc(r.sha256)}" data-pd-file="${esc(r.file)}">${WS_PD_ACTION[a]}</button>`).join("")}</td></tr>`);
  $("ws-pd-dropped").innerHTML = rows.length ? `<table class="ws-pd-table"><thead><tr><th>File</th><th>Path</th><th>Why</th><th>Review</th><th></th></tr></thead>` +
    `<tbody>${rows.join("")}</tbody></table>` : `<p class="muted">Nothing dropped.</p>`;
  for (const b of $("ws-pd-dropped").querySelectorAll("[data-pd-act]")) b.onclick = () => wsPdReview(name, b);
}
const wsPdQueue = [];
let wsPdBusy = false;
function wsPdPicture(name, btn) { wsPdQueue.push([name, btn]); if (!wsPdBusy) wsPdNext(); }
async function wsPdNext() {
  const job = wsPdQueue.shift();
  if (!job) { wsPdBusy = false; return; }
  wsPdBusy = true;
  const [name, btn] = job;
  if (btn.isConnected && name === $("ws-pd-set").value) {
    try {
      const r = await fetch(`v1/workshop/private-data/${encodeURIComponent(name)}/image/${btn.dataset.pdId}`, {headers: headers(), cache: "no-store"});
      if (r.ok) {
        const u = URL.createObjectURL(await r.blob());
        wsPdUrls.push(u);
        btn.querySelector("img").src = u;
      } else {
        btn.querySelector("img").alt = (await r.json().catch(() => ({}))).error?.message || `HTTP ${r.status}`;
      }
    } catch (e) { /* the next one */ }
  }
  wsPdNext();
}
async function wsPdReview(name, b) {
  const act = b.dataset.pdAct;
  if (act === "delete_file" && !confirm(`Delete ${b.dataset.pdFile} from its folder? This cannot be undone. Its hash stays blocked if it was.`)) return;
  b.disabled = true;
  try {
    await wsFetch(`v1/workshop/private-data/${encodeURIComponent(name)}/review`, {method: "POST", body: JSON.stringify({sha256: b.dataset.pdSha, action: act})});
    toast("success", WS_PD_ACTION[act], b.dataset.pdFile);
    wsPdShow();
  } catch (e) { toast("error", "Not done", e.message); b.disabled = false; }
}
async function wsPdBlock(name, it, b) {
  if (!confirm(`Block ${it.file}? It leaves this dataset${it.frame_t != null ? " with every frame of that video" : ""} and no later run reads it. This only makes the dataset stricter.`)) return;
  b.disabled = true;
  try {
    const r = await wsFetch(`v1/workshop/private-data/${encodeURIComponent(name)}/block`, {method: "POST", body: JSON.stringify({id: it.id})});
    toast("success", "Blocked", `${r.file} · ${r.rows_removed} kept row(s) removed`);
    wsPdList();
  } catch (e) { toast("error", "Not blocked", e.message); b.disabled = false; }
}
$("ws-p-model").onchange = () => store.set("ws-p-model", $("ws-p-model").value);
$("ws-pd-set").onchange = () => { wsPdOffset = 0; wsPdShow(); };
$("ws-pd-reload").onclick = () => wsPdList();
$("ws-pd-prev").onclick = () => { wsPdOffset = Math.max(0, wsPdOffset - WS_PD_PAGE); wsPdShow(); };
$("ws-pd-next").onclick = () => { wsPdOffset += WS_PD_PAGE; wsPdShow(); };
$("ws-pd-retry").onclick = (e) => {
  if (!$("ws-p-model").value) { toast("error", "Pick a model", "Choose the model in the Model field first."); return; }
  // never sent to another machine: no "node"
  wsPiStart({kind: "private-data", retry_of: $("ws-pd-set").value, model: $("ws-p-model").value}, e.currentTarget);
};
$("ws-private").onclick = (e) => {
  if (!$("ws-p-model").value) { toast("error", "Pick a model", "Choose the local model that reads your files in the Model field."); return; }
  const n = (id) => { const v = $(id).value.trim(); return v === "" ? "" : Number(v); };
  wsSubmit({kind: "private-data", name: $("ws-p-name").value.trim(), sources: wsLines("ws-p-sources"), model: $("ws-p-model").value.trim(),
    text_count: n("ws-p-count"), every_s: n("ws-p-every"), max_frames: n("ws-p-frames")}, e.currentTarget);
};

// ------------------------------------------------------------------ Workshop: private import (docs/internal/PRIVATE-DATA.md)
// The source and its size go in a confirm dialog first; nothing is fetched before the yes. Only counts and reasons are
// shown: never an item, a file name or a preview of anything in quarantine or in a private dataset.
const WS_PI_HINT = {folder: ["a folder inside the Workshop's folders", "/mnt/nas-download/my-set"],
  url: ["a direct https link to an archive or a file", "https://example.com/set.zip"], hf: ["a Hugging Face dataset id", "owner/name"]};
$("ws-pi-kind").onchange = () => {
  const k = $("ws-pi-kind").value;
  $("ws-pi-src-hint").textContent = WS_PI_HINT[k][0];
  $("ws-pi-src").placeholder = WS_PI_HINT[k][1];
  for (const el of document.querySelectorAll("[data-pi-hf]")) el.hidden = k !== "hf";
};
function wsPiSource() {
  const k = $("ws-pi-kind").value, v = $("ws-pi-src").value.trim();
  if (k === "hf") return {hf: v, revision: $("ws-pi-rev").value.trim() || undefined, pattern: $("ws-pi-pattern").value.trim() || undefined};
  return {[k]: v};
}
async function wsPiStart(body, btn) {
  wsError("");
  for (const k of Object.keys(body)) if (body[k] === "" || body[k] === undefined) delete body[k];
  btn.disabled = true;
  try {
    // never sent to another machine: no "node", whatever the Run on choice is
    const j = await wsFetch("v1/workshop/jobs", {method: "POST", body: JSON.stringify(body)});
    toast("success", `Job #${j.id} queued`, body.retry_of ? "sent-back files: read again with every check on" : body.kind === "private-data" ? "Drishti captions: the counts go on the dataset's card" : "private import: its counts show below");
    refreshJobs();
  } catch (e) { wsError(e.message); }
  finally { btn.disabled = false; }
}
$("ws-pi-go").onclick = async (e) => {
  const btn = e.currentTarget, name = $("ws-pi-name").value.trim(), source = wsPiSource();
  if (!name || !Object.values(source)[0]) { wsError("Give the import a name and a source."); return; }
  wsError("");
  btn.disabled = true;
  let p;
  try { p = await wsFetch("v1/workshop/private-import/probe", {method: "POST", body: JSON.stringify({source})}); }
  catch (err) { wsError(err.message); btn.disabled = false; return; }
  btn.disabled = false;
  const what = p.network ? "Fetch" : "Copy";
  if (!confirm(`${what} this source into the private quarantine?\n\n${p.what}\n${fmtBytes(p.bytes || 0)} (${p.bytes} bytes) in ${p.files} files` +
    `${p.commit ? `\ncommit ${p.commit}` : ""}\n\nNothing is released until every item has passed the checks on this PC.`)) return;
  wsPiStart({kind: "private-import", name, source, attestation: $("ws-pi-attest").value.trim(), confirm_bytes: p.bytes,
    drishti: $("ws-pi-drishti").checked}, btn);
};
const wsPiCounts = (c) => c ? `fetched ${c.fetched ?? 0} · checked ${c.checked ?? 0} of ${c.items ?? 0} · rejected ${c.rejected ?? 0} · ` +
  `deleted ${c.deleted ?? 0} · released ${c.released ?? 0}` + (c.drishti_pairs || c.captions ? ` · Drishti pairs ${c.drishti_pairs ?? 0}` : "") : "";
let wsPiAt = 0;
async function wsPiRefresh(jobs) {
  const live = jobs.filter((x) => (x.kind === "private-import" || x.kind === "private-data") && (x.state === "running" || x.state === "queued"));
  const last = jobs.find((x) => x.kind === "private-import");
  const job = live[0] || last;
  $("ws-pi-status").innerHTML = job ? `<p><strong>#${job.id} ${esc(job.state)}</strong>${job.progress?.counts ? ` · ${esc(wsPiCounts(job.progress.counts))}` : ""}</p>` +
    (job.state === "failed" && job.error ? `<p class="muted">Stopped: ${esc(job.error)}</p>` : "") : "";
  if (Date.now() - wsPiAt < 3000 && live.length) return;
  wsPiAt = Date.now();
  let l;
  try { l = await wsFetch("v1/workshop/private-imports"); } catch (e) { return; }
  const rows = (l.imports || []).map((i) => `<li><span class="mono">${esc(i.id)}</span> · ${esc(i.status)} · ${esc(wsPiCounts(i.counts))}` +
    (i.reason ? `<br><span class="muted">${esc(i.reason)}</span>` : "") +
    (live.length ? "" : ` <button type="button" class="st-btn st-btn--ghost" data-pi-resume="${esc(i.id)}" data-pi-name="${esc(i.name)}">Check again</button>` +
      ` <button type="button" class="st-btn st-btn--ghost" data-pi-discard="${esc(i.id)}">Discard</button>`) + "</li>");
  const sets = (l.datasets || []).map((d) => `<li><span class="ws-tag ws-tag--private">private</span> <span class="mono">${esc(d.name)}</span>` +
    (live.length ? "" : ` <button type="button" class="st-btn st-btn--ghost" data-pi-caption="${esc(d.name)}" title="Describe its pictures with the local private model (Private data's model, else the loaded one); each caption is checked again">Caption for Drishti</button>`) +
    (d.drishti ? ` <button type="button" class="st-btn st-btn--ghost" data-pi-drishti="${esc(d.drishti)}">Use in Drishti training</button>` : "") + "</li>");
  $("ws-pi-list").innerHTML = (rows.length ? `<p>In quarantine (nothing in it is used or shown):</p><ul>${rows.join("")}</ul>` : "") +
    (sets.length ? `<p>Released:</p><ul>${sets.join("")}</ul>` : "") +
    `<p class="muted">Check models go in <code>${esc(l.check_models || "")}</code> (see docs/internal/PRIVATE-DATA.md).</p>`;
  for (const b of document.querySelectorAll("[data-pi-resume]")) b.onclick = (e) =>
    wsPiStart({kind: "private-import", name: b.dataset.piName, resume: b.dataset.piResume}, e.currentTarget);
  // the Train step pre-filled with the released pairs; it is marked private there, so it never gets a "node"
  for (const b of document.querySelectorAll("[data-pi-drishti]")) b.onclick = () => wsUseForDrishti(b.dataset.piDrishti);
  // pictures without captions: described by a local private model that reads images (never a remote one), each caption
  // through the fixed gates and the text check models, into the dataset's drishti.jsonl (resumable; asks nothing twice)
  for (const b of document.querySelectorAll("[data-pi-caption]")) b.onclick = (e) => {
    const model = $("ws-p-model").value.trim();
    if (!model) { toast("error", "Pick a model", "Choose the model in Private data's Model field first."); return; }
    if (!confirm(`Caption the pictures of ${b.dataset.piCaption} for Drishti with ${model}?\n\n` +
      "Only a local model marked private, uncensored or abliterated that reads images is used. A caption flagged as involving " +
      "a minor deletes its picture from the dataset and blocks it; other refusals only leave the pair out.")) return;
    wsPiStart({kind: "private-data", from_import: b.dataset.piCaption, model, drishti: true}, e.currentTarget);
  };
  for (const b of document.querySelectorAll("[data-pi-discard]")) b.onclick = async () => {
    if (!confirm(`Delete everything import ${b.dataset.piDiscard} holds in quarantine? It cannot be undone.`)) return;
    try { await wsFetch(`v1/workshop/private-imports/${encodeURIComponent(b.dataset.piDiscard)}/discard`, {method: "POST"}); } catch (e) { wsError(e.message); }
    wsPiAt = 0; refreshJobs();
  };
}

// A released private dataset's drishti.jsonl into the Train step. The data field carries data-private (the job is sent
// without "node": the server keeps a training on private data on this PC anyway) and data-drishti-vision (the pairs
// are picture + caption rows for the vision projector). The step switches to vision training: the image encoder's
// field (sent as "vision", `train --vision`) shows and takes the focus.
function wsUseForDrishti(path) {
  const data = $("ws-t-data");
  data.value = path;
  data.dataset.private = "1";
  data.dataset.drishtiVision = "1";
  wsStep("train");
  $("ws-t-vision-field").hidden = false;
  data.dispatchEvent(new Event("change"));
  $("ws-t-vision").focus();
  toast("info", "Train step filled", "the Drishti pairs are private: this training runs on this PC only, and what it makes is marked private; pick the image encoder (SigLIP2)");
}
$("ws-t-data").addEventListener("input", () => {
  delete $("ws-t-data").dataset.private;
  delete $("ws-t-data").dataset.drishtiVision;
  $("ws-t-vision-field").hidden = true;
});

// ------------------------------------------------------------------ Workshop: cleaning a dataset
const wsLines = (id) => $(id).value.split("\n").map((x) => x.trim()).filter(Boolean);
$("ws-c-add-btn").onclick = () => {
  const p = $("ws-c-add").value.trim();
  if (!p) return;
  if (!wsLines("ws-c-inputs").includes(p)) { const box = $("ws-c-inputs"); box.value = (box.value.trim() ? box.value.trim() + "\n" : "") + p; }
  $("ws-c-add").value = "";
};
$("ws-clean").onclick = (e) => {
  const n = (id) => { const v = $(id).value.trim(); return v === "" ? "" : Number(v); };
  wsSubmit({kind: "clean", inputs: wsLines("ws-c-inputs"), exclude: wsLines("ws-c-exclude"), model: $("ws-c-model").value.trim(),
    max_len: n("ws-c-maxlen"), min_answer_tokens: n("ws-c-min"), min_answer_ratio: n("ws-c-ratio"), max_repeat: n("ws-c-repeat"),
    dedupe: $("ws-c-dedupe").value, near: n("ws-c-near"), lang_match: $("ws-c-lang").checked, cap_per_language: n("ws-c-cap"),
    seed: n("ws-c-seed"), output: $("ws-c-out").value.trim()}, e.currentTarget);
};

// ------------------------------------------------------------------ Workshop: the model library (recipes)
const wsLib = {recipes: [], pick: null, loaded: false};
async function wsLibLoad() {
  if (wsLib.loaded) return;
  wsLib.loaded = true;
  try {
    const j = await wsFetch("v1/workshop/library");
    wsLib.recipes = j.recipes || [];
    const abilities = [...new Set(wsLib.recipes.flatMap((x) => x.abilities))].sort();
    for (const a of abilities) $("ws-l-ability").add(new Option(a.replace(/-/g, " "), a));
    wsLibShow();
  } catch (err) { wsLib.loaded = false; $("ws-l-count").textContent = `The library could not be read: ${err.message}`; }
}
function wsLibShow() {
  const a = $("ws-l-ability").value, q = $("ws-l-q").value.trim().toLowerCase(), t = $("ws-l-trains").checked;
  const found = wsLib.recipes.filter((x) => (!a || x.abilities.includes(a)) && (!t || x.workshop.status === "trains")
    && (!q || [x.name, x.model, x.description, ...x.tags].some((s) => String(s).toLowerCase().includes(q))));
  $("ws-l-count").textContent = `${found.length} of ${wsLib.recipes.length} recipes; ${found.filter((x) => x.workshop.status === "trains").length} train here now.`;
  $("ws-l-list").innerHTML = found.map((x, i) => `<button type="button" class="ws-lib__item" role="listitem" data-i="${wsLib.recipes.indexOf(x)}">
    <span><strong>${esc(x.name)}</strong> <span class="muted">${esc(x.size)} · ${esc(x.task)}</span></span>
    <span class="ws-lib__tag${x.workshop.status === "trains" ? " ws-lib__tag--yes" : ""}">${x.workshop.status === "trains" ? "trains here" : "not yet"}</span>
    <small>${esc(x.abilities.join(", ").replace(/-/g, " "))} · ${esc(x.origin === "prastara" ? "Prastara" : "Soup")}</small></button>`).join("");
}
$("ws-l-list").addEventListener("click", (e) => {
  const b = e.target.closest("[data-i]");
  if (!b) return;
  for (const x of $("ws-l-list").children) x.removeAttribute("aria-current");
  b.setAttribute("aria-current", "true");
  const x = wsLib.pick = wsLib.recipes[Number(b.dataset.i)];
  $("ws-l-detail").hidden = false;
  $("ws-l-name").textContent = x.name;
  $("ws-l-model").textContent = x.model + (x.serves ? ` · runs in Prastara: ${x.serves}` : "");
  $("ws-l-desc").textContent = x.description;
  $("ws-l-status").textContent = x.workshop.status === "trains" ? "This Workshop trains it."
    : `Not in this Workshop yet: ${x.workshop.why.join("; ")}.`;
  $("ws-l-yaml").textContent = x.yaml;
  $("ws-l-done").textContent = "";
});
for (const id of ["ws-l-ability", "ws-l-trains"]) $(id).onchange = wsLibShow;
$("ws-l-q").oninput = wsLibShow;
$("ws-l-init").onclick = async () => {
  if (!wsLib.pick) return;
  try {
    const j = await wsFetch("v1/workshop/library", {method: "POST", body: JSON.stringify({name: wsLib.pick.name})});
    $("ws-l-done").textContent = wsLib.pick.workshop.status === "trains"
      ? `Ready: am2strata-workshop train --soup ${j.config} --model <the base folder>` : `Written to ${j.folder} (soup.yaml and DATA.md).`;
  } catch (err) { $("ws-l-done").textContent = err.message; }
};

const wsRev = {path: "", offset: 0, limit: 20, total: 0, records: [], selected: new Set()};
function wsReviewOpen(path) {
  if (!path) return;
  if (![...$("ws-r-pick").options].some((o) => o.value === path)) $("ws-r-pick").add(new Option(path.split("/").pop(), path));
  $("ws-r-pick").value = path;
  Object.assign(wsRev, {path, offset: 0});
  wsReviewLoad();
  wsStep("review");
}
$("ws-r-open").onclick = () => wsReviewOpen($("ws-r-pick").value);
$("ws-r-prev").onclick = () => { wsRev.offset = Math.max(0, wsRev.offset - wsRev.limit); wsReviewLoad(); };
$("ws-r-next").onclick = () => { if (wsRev.offset + wsRev.limit < wsRev.total) { wsRev.offset += wsRev.limit; wsReviewLoad(); } };
async function wsReviewLoad() {
  wsError("");
  try {
    const j = await wsFetch(`v1/workshop/dataset?path=${encodeURIComponent(wsRev.path)}&offset=${wsRev.offset}&limit=${wsRev.limit}`);
    Object.assign(wsRev, {total: j.total, records: j.records || []});
    wsRev.selected.clear();
    $("ws-r-body").hidden = false;
    $("ws-r-total").textContent = `${j.total} record${j.total === 1 ? "" : "s"}`;
    $("ws-r-note").textContent = j.writing ? "· a job is still writing it; open it again when it is done" : "";
    $("ws-r-card-box").hidden = !j.card;
    $("ws-r-card").textContent = j.card || "";
    $("ws-r-page").textContent = j.total ? `${wsRev.offset + 1}–${Math.min(wsRev.offset + wsRev.limit, j.total)} of ${j.total}` : "";
    $("ws-r-prev").disabled = wsRev.offset === 0;
    $("ws-r-next").disabled = wsRev.offset + wsRev.limit >= j.total;
    wsReviewRender(j.writing);
  } catch (e) { wsError(e.message); }
}
function wsReviewRender(writing) {
  $("ws-r-del").disabled = true;
  $("ws-r-rows").innerHTML = wsRev.records.length ? wsRev.records.map(({i, record}) => {
    const msgs = record.messages || [];
    const meta = record.meta || {};
    const body = msgs.length ? msgs.map((m) => `<p class="ws-rec__msg"><b>${esc(m.role)}:</b> ${esc(m.content)}</p>`).join("")
      : `<p class="ws-rec__msg muted">${esc(JSON.stringify(record))}</p>`;
    const src = meta.source ? `<span class="muted small" title="${esc(meta.source)}">${esc(String(meta.source).split("/").pop())}</span>` : "";
    return `<div class="ws-rec" data-i="${i}"><input type="checkbox" aria-label="select record ${i + 1}" data-ws-sel="${i}"${writing ? " disabled" : ""}>` +
      `<div class="ws-rec__msgs">${body}</div><div class="ws-rec__side"><span class="small">#${i + 1}</span>` +
      (meta.score != null ? `<span class="st-badge" title="the judge's score">${esc(String(meta.score))}/5</span>` : "") + src +
      (writing || !msgs.length ? "" : `<button class="st-btn st-btn--secondary" data-ws-edit="${i}">Edit</button>`) + `</div></div>`;
  }).join("") : '<p class="muted small">No records.</p>';
  for (const c of document.querySelectorAll("[data-ws-sel]")) c.onchange = () => {
    const i = Number(c.dataset.wsSel);
    c.checked ? wsRev.selected.add(i) : wsRev.selected.delete(i);
    $("ws-r-del").disabled = !wsRev.selected.size;
    $("ws-r-del").textContent = wsRev.selected.size ? `Delete selected (${wsRev.selected.size})` : "Delete selected";
  };
  for (const b of document.querySelectorAll("[data-ws-edit]")) b.onclick = () => wsReviewEdit(Number(b.dataset.wsEdit));
}
function wsReviewEdit(i) {
  const row = $("ws-r-rows").querySelector(`.ws-rec[data-i="${i}"]`);
  const rec = wsRev.records.find((r) => r.i === i)?.record;
  if (!row || !rec) return;
  const box = row.querySelector(".ws-rec__msgs");
  box.innerHTML = rec.messages.map((m, k) => `<label class="ws-rec__msg"><b>${esc(m.role)}:</b>` +
    `<textarea class="st-input" data-k="${k}" aria-label="${esc(m.role)} message">${esc(m.content)}</textarea></label>`).join("") +
    `<div class="ws-data__row"><button class="st-btn st-btn--primary" data-save>Save</button><button class="st-btn st-btn--secondary" data-undo>Cancel</button></div>`;
  box.querySelector("[data-undo]").onclick = () => wsReviewRender(false);
  box.querySelector("[data-save]").onclick = async () => {
    const messages = rec.messages.map((m, k) => ({...m, content: box.querySelector(`textarea[data-k="${k}"]`).value}));
    if (messages.some((m) => !m.content.trim())) { wsError("A message cannot be empty."); return; }
    try {
      await wsFetch("v1/workshop/dataset", {method: "POST", body: JSON.stringify({path: wsRev.path, replace: {[i]: {...rec, messages}}})});
      toast("success", "Record saved", `#${i + 1} in ${wsRev.path.split("/").pop()}`);
      wsReviewLoad();
    } catch (e) { wsError(e.message); }
  };
}
$("ws-r-del").onclick = async () => {
  const remove = [...wsRev.selected];
  if (!remove.length || !confirm(`Delete ${remove.length} record${remove.length > 1 ? "s" : ""} from ${wsRev.path.split("/").pop()}? This cannot be undone.`)) return;
  try {
    const j = await wsFetch("v1/workshop/dataset", {method: "POST", body: JSON.stringify({path: wsRev.path, remove})});
    toast("success", "Records deleted", `${j.total} left`);
    if (wsRev.offset >= j.total) wsRev.offset = Math.max(0, j.total - wsRev.limit);
    wsReviewLoad();
  } catch (e) { wsError(e.message); }
};
// ------------------------------------------------------------------ Workshop: Browse the server's folders, Upload from this device
// Paths are the server's: jobs run there. From another device, Upload sends a file or a whole folder into the
// server's uploads folder (streamed, any size) and fills the field with its server path.
const WS_PICK_FOLDER = {hf: true, adapters: true};
const WS_PICK_EXT = {gguf: ".gguf", datasets: ".jsonl", prompts: ".txt"};
const WS_PICK_KIND = {hf: "hf-model", adapters: "adapter", gguf: "gguf", datasets: "dataset", prompts: "prompts"};
for (const input of document.querySelectorAll("[data-ws-pick]")) {
  const row = document.createElement("div");
  row.className = "ws-pathrow";
  input.replaceWith(row);
  row.append(input);
  const folder = WS_PICK_FOLDER[input.dataset.wsPick];
  const mk = (label, title, fn) => {
    const b = document.createElement("button");
    Object.assign(b, {type: "button", className: "st-btn st-btn--secondary", textContent: label, title, onclick: fn});
    row.append(b);
  };
  mk("Browse", "Pick from the server's folders", () => wsBrowseOpen(input));
  mk("Upload", folder ? "Send a folder from this device to the server" : "Send a file from this device to the server", () => wsUploadPick(input));
}
const wsB = {input: null, path: null, parent: null};
async function wsBrowseOpen(input) {
  wsB.input = input;
  wsPickHide();
  const start = input.value.trim();
  $("ws-browse").showModal();
  try { await wsBrowseGo(start ? (WS_PICK_FOLDER[input.dataset.wsPick] ? start : wsDir(start)) : null); }
  catch { await wsBrowseGo(null).catch((e) => { $("ws-b-hint").textContent = e.message; }); }
}
async function wsBrowseGo(path) {
  const j = await wsFetch("v1/workshop/browse" + (path ? `?path=${encodeURIComponent(path)}` : ""));
  Object.assign(wsB, {path: j.path, parent: j.parent});
  const kind = wsB.input.dataset.wsPick, wantFolder = !!WS_PICK_FOLDER[kind], want = WS_PICK_KIND[kind], ext = WS_PICK_EXT[kind];
  $("ws-b-path").textContent = j.path || "The Workshop's folders";
  $("ws-b-path").title = j.path || "";
  $("ws-b-up").disabled = !j.path;
  $("ws-b-use").hidden = !(wantFolder && j.path);
  $("ws-b-hint").textContent = wantFolder ? `A ${want === "adapter" ? "adapter" : "model"} folder: pick it, or open folders and use the one you are in.` : `Pick a ${ext} file.`;
  const entries = j.entries || [];
  $("ws-b-list").innerHTML = entries.length ? entries.map((e, i) => {
    const pick = wantFolder ? e.dir && e.kind === want : !e.dir && e.name.endsWith(ext);
    const usable = e.dir || pick;
    return `<button type="button" role="option" data-i="${i}"${usable ? "" : " disabled"} title="${esc(e.path)}">` +
      `<span aria-hidden="true">${e.dir ? (pick ? "◆" : "▸") : "·"}</span><b>${esc(e.name)}</b>` +
      `<i>${e.kind ? esc(e.kind.replace("-", " ")) : ""}</i><small>${e.where ? esc(e.where) : e.dir ? "" : fmtBytes(e.bytes || 0)}${e.modified ? ` · ${wsAgo(e.modified)}` : ""}</small></button>`;
  }).join("") : '<p class="muted small">This folder is empty.</p>';
  $("ws-b-list").onclick = (ev) => {
    const b = ev.target.closest("[data-i]");
    if (!b || b.disabled) return;
    const e = entries[Number(b.dataset.i)];
    const pick = wantFolder ? e.dir && e.kind === want : !e.dir && e.name.endsWith(ext);
    if (pick) wsBrowseChoose(e.path);
    else if (e.dir) wsBrowseGo(e.path).catch((err) => { $("ws-b-hint").textContent = err.message; });
  };
}
function wsBrowseChoose(path) {
  wsB.input.value = path;
  wsB.input.dispatchEvent(new Event("change", {bubbles: true}));
  $("ws-browse").close();
}
$("ws-b-up").onclick = () => wsBrowseGo(wsB.parent).catch((e) => { $("ws-b-hint").textContent = e.message; });
$("ws-b-use").onclick = () => { if (wsB.path) wsBrowseChoose(wsB.path); };

const wsUp = {input: null, xhr: null, cancelled: false};
function wsUploadPick(input) {
  wsUp.input = input;
  wsPickHide();
  const kind = input.dataset.wsPick, el = WS_PICK_FOLDER[kind] ? $("ws-up-dir") : $("ws-up-file");
  if (!WS_PICK_FOLDER[kind]) el.accept = WS_PICK_EXT[kind] || "";
  el.value = "";
  el.click();
}
$("ws-up-file").onchange = (e) => { const f = e.target.files[0]; if (f) wsUploadRun([{file: f, rel: null}], null); };
$("ws-up-dir").onchange = (e) => {
  // a folder keeps its layout; hidden files (.git, .cache) stay behind
  const files = [...e.target.files].map((f) => ({file: f, rel: f.webkitRelativePath.split("/").slice(1).join("/")}))
    .filter((x) => x.rel && !x.rel.split("/").some((p) => p.startsWith(".")));
  if (files.length) wsUploadRun(files, e.target.files[0].webkitRelativePath.split("/")[0]);
};
function wsPut(url, file, progress) {
  return new Promise((resolve, reject) => {
    const x = wsUp.xhr = new XMLHttpRequest();
    x.open("PUT", url);
    for (const [k, v] of Object.entries(headers())) x.setRequestHeader(k, v);
    x.upload.onprogress = (e) => progress(e.loaded);
    x.onload = () => {
      let j = {};
      try { j = JSON.parse(x.responseText); } catch { /* not JSON */ }
      x.status < 300 ? resolve(j) : reject(new Error(j.error?.message || `HTTP ${x.status}`));
    };
    x.onerror = () => reject(new Error("the connection dropped"));
    x.onabort = () => reject(new Error("cancelled"));
    x.send(file);
  });
}
async function wsUploadRun(items, folderName) {
  const total = items.reduce((a, x) => a + x.file.size, 0);
  let done = 0;
  wsUp.cancelled = false;
  $("ws-upload").hidden = false;
  $("ws-up-title").textContent = `Uploading ${folderName || items[0].file.name}`;
  const show = (now, i) => {
    $("ws-up-bar").style.width = `${total ? ((100 * (done + now)) / total).toFixed(1) : 100}%`;
    $("ws-up-note").textContent = `${fmtBytes(done + now)} of ${fmtBytes(total)}${items.length > 1 ? ` · file ${i + 1} of ${items.length}` : ""}`;
  };
  try {
    const folder = folderName ? (await wsFetch(`v1/workshop/upload-folder?name=${encodeURIComponent(folderName)}`, {method: "POST"})).folder : null;
    let last = null;
    for (const [i, x] of items.entries()) {
      if (wsUp.cancelled) throw new Error("cancelled");
      const q = folder ? `folder=${encodeURIComponent(folder)}&rel=${encodeURIComponent(x.rel)}` : `name=${encodeURIComponent(x.file.name)}`;
      show(0, i);
      last = await wsPut(`v1/workshop/upload?${q}`, x.file, (n) => show(n, i));
      done += x.file.size;
    }
    const path = folder || last.path;
    wsUp.input.value = path;
    wsUp.input.dispatchEvent(new Event("change", {bubbles: true}));
    toast("success", "Uploaded to the server", `${wsBase(path)} · ${fmtBytes(total)}`);
    wsFiles();
  } catch (e) { wsError(`Upload: ${e.message}${wsUp.cancelled ? "" : " (what was sent stays in the uploads folder)"}`); }
  finally { $("ws-upload").hidden = true; wsUp.xhr = null; }
}
$("ws-up-cancel").onclick = () => { wsUp.cancelled = true; wsUp.xhr?.abort(); };

// ------------------------------------------------------------------ Workshop › Train: the form, its estimate, the curve
const wsTrainDev = () => $("ws-t-devs").querySelector('[aria-checked="true"]')?.dataset.dev || "cpu";
$("ws-t-devs").addEventListener("click", (e) => {
  const b = e.target.closest("[data-dev]");
  if (!b) return;
  for (const x of $("ws-t-devs").children) x.setAttribute("aria-checked", String(x === b));
  wsTrainEstimateSoon();
});
function wsTrainReq() {
  const num = (id) => { const v = $(id).value.trim(); return v === "" ? undefined : Number(v); };
  const targets = [...$("ws-t-targets").querySelectorAll("input:checked")].map((c) => c.value);
  const stream = $("ws-t-stream").value, lisa = num("ws-t-lisa");
  return {kind: "train", model: $("ws-t-model").value.trim(), data: $("ws-t-data").value.trim(), devices: wsTrainDev(),
          rank: num("ws-t-rank"), epochs: num("ws-t-epochs"), lr: num("ws-t-lr"), max_len: num("ws-t-len"), train_layers: num("ws-t-layers"),
          targets: targets.length ? targets.join(",") : undefined, gradient_checkpointing: $("ws-t-ckpt").checked,
          stream_layers: stream || undefined, stream_buffers: stream ? num("ws-t-buffers") : undefined,
          lisa_layers: lisa, lisa_interval: lisa ? num("ws-t-lisa-every") : undefined,
          vision: (!$("ws-t-vision-field").hidden && $("ws-t-vision").value.trim()) || undefined,
          output: $("ws-t-out").value.trim() || undefined};
}
// layer by layer: the buffers and the interval only mean something with streaming and LISA on
function wsTrainLayerFields() {
  const stream = !!$("ws-t-stream").value, lisa = $("ws-t-lisa").value.trim() !== "";
  $("ws-t-buffers").disabled = !stream;
  $("ws-t-lisa-every").disabled = !lisa;
  // streaming replays each block from its streamed weights: checkpointing is on with it
  if (stream) $("ws-t-ckpt").checked = true;
  $("ws-t-ckpt").disabled = stream;
}
for (const id of ["ws-t-stream", "ws-t-lisa"]) $(id).addEventListener("input", wsTrainLayerFields);
let wsEstTimer = null, wsEstSeq = 0;
function wsTrainEstimateSoon() { clearTimeout(wsEstTimer); wsEstTimer = setTimeout(wsTrainEstimate, 700); }
async function wsTrainEstimate() {
  const req = wsTrainReq();
  if (!req.model || !req.data) return;
  const seq = ++wsEstSeq, box = $("ws-t-estimate"), body = $("ws-t-est-body");
  box.hidden = false;
  body.innerHTML = '<p class="muted small">Estimating…</p>';
  try {
    const e = await wsFetch("v1/workshop/estimate", {method: "POST", body: JSON.stringify(req)});
    if (seq !== wsEstSeq) return;
    // per card: fits beside what is loaded now, fits once the chat model is unloaded for the run, or not at all
    const idle = new Map((e.fits_gpu_idle || []).map((g) => [g.index, g.fits]));
    const gpus = (e.fits_gpu || []).map((g) => {
      const empty = idle.get(g.index);
      const [cls, say] = g.fits ? ["", "fits"] : empty ? ["st-badge--queued", "fits once the chat model is unloaded"] : ["st-badge--error", "does not fit"];
      return `<span class="st-badge ${cls}">GPU ${g.index}: ${say}</span>`;
    }).join("");
    const ram = e.fits_ram != null ? `<span class="st-badge ${e.fits_ram ? "" : "st-badge--error"}">RAM: ${e.fits_ram ? "fits" : "does not fit"}</span>` : "";
    // the GPUs are checked against what is free now; the chat model gives its share back for the run
    const chat = $("model-select").selectedOptions[0]?.textContent;
    const note = req.devices !== "cpu" && (e.fits_gpu || []).some((g) => !g.fits && !idle.get(g.index))
      ? `<p class="small">The GPU check is against the memory free now, with ${esc(chat || "the chat model")} loaded. It is unloaded for the run, which frees its share of each card: compare the run's need on the busiest card (the line "split over the devices") with each card's total.</p>` : "";
    body.innerHTML = `<div class="ws-est"><div class="ws-est__fit">${ram}${req.devices !== "cpu" ? gpus : ""}</div>${note}` +
      `<ul>${(e.lines || []).map((l) => `<li>${esc(l)}</li>`).join("")}</ul></div>`;
  } catch (err) { if (seq === wsEstSeq) body.innerHTML = `<p class="msg-error">${esc(err.message)}</p>`; }
}
for (const id of ["ws-t-model", "ws-t-data", "ws-t-rank", "ws-t-epochs", "ws-t-lr", "ws-t-len", "ws-t-layers", "ws-t-ckpt", "ws-t-stream", "ws-t-buffers",
                  "ws-t-lisa", "ws-t-lisa-every"]) $(id).addEventListener("change", wsTrainEstimateSoon);
$("ws-t-targets").addEventListener("change", wsTrainEstimateSoon);
$("ws-t-est").onclick = wsTrainEstimate;
$("ws-t-start").onclick = (e) => {
  const req = wsTrainReq();
  if (req.devices !== "cpu") {
    const cards = req.devices.split(",").map((d) => `GPU ${d.split(":")[1]}`).join(" and ");
    const model = $("model-select").selectedOptions[0]?.textContent || "the chat model";
    if (!confirm(`This training run uses ${cards}.\n\n${model} is unloaded while it runs, chats wait, and the model is loaded again when it ends.\n\nStart it?`)) return;
  }
  wsSubmit(req, e.currentTarget);
};
// the curve of the latest training run, while the Train step shows (its points come with the job's detail)
let wsCurveId = null, wsCurveAt = 0;
function wsChart(points) {
  const loss = points.filter((p) => p.loss != null), evals = points.filter((p) => p.eval_loss != null);
  const all = [...loss.map((p) => p.loss), ...evals.map((p) => p.eval_loss)];
  if (!all.length) return '<p class="muted small">No steps yet.</p>';
  const steps = points.map((p) => p.step || 0), x0 = Math.min(...steps), x1 = Math.max(...steps, x0 + 1);
  let y0 = Math.min(...all), y1 = Math.max(...all);
  const pad = (y1 - y0) * 0.1 || 0.1; y0 -= pad; y1 += pad;
  const W = 600, H = 220, L = 44, R = 12, T = 12, B = 26;
  const X = (s) => L + ((s - x0) / (x1 - x0)) * (W - L - R), Y = (v) => T + (1 - (v - y0) / (y1 - y0)) * (H - T - B);
  const ticks = [y1 - pad, (y0 + y1) / 2, y0 + pad];
  const line = loss.map((p) => `${X(p.step).toFixed(1)},${Y(p.loss).toFixed(1)}`).join(" ");
  return `<svg class="ws-chart" viewBox="0 0 ${W} ${H}" preserveAspectRatio="none" role="img" aria-label="Training loss ${fmt(loss[0]?.loss, 3)} to ${fmt(loss.at(-1)?.loss, 3)} over ${loss.length} steps">` +
    ticks.map((t) => `<line class="grid" x1="${L}" x2="${W - R}" y1="${Y(t)}" y2="${Y(t)}"></line><text x="4" y="${Y(t) + 4}">${fmt(t, 2)}</text>`).join("") +
    `<text x="${L}" y="${H - 6}">step ${x0}</text><text x="${W - R - 60}" y="${H - 6}">step ${x1}</text>` +
    (loss.length > 1 ? `<polyline class="loss" points="${line}"></polyline>` : loss.map((p) => `<circle cx="${X(p.step)}" cy="${Y(p.loss)}" r="4" fill="var(--st-accent)"></circle>`).join("")) +
    evals.map((p) => `<circle class="eval" cx="${X(p.step)}" cy="${Y(p.eval_loss)}" r="4.5"></circle>`).join("") + `</svg>` +
    `<div class="ws-legend"><span><i></i>training ${fmt(loss[0]?.loss, 3)} → ${fmt(loss.at(-1)?.loss, 3)}</span>` +
    (evals.length ? `<span><i class="e"></i>held out ${fmt(evals.at(-1).eval_loss, 3)}</span>` : "") + `</div>`;
}
async function wsCurveRefresh(jobs) {
  const panel = document.querySelector('[data-ws-panel="train"]');
  if (!panel || panel.hidden) return;
  const t = (jobs || ws.jobs).find((x) => x.kind === "train");
  if (!t) { $("ws-t-curve").hidden = true; return; }
  const live = t.state === "running" || t.state === "queued";
  if (t.id === wsCurveId && !live && Date.now() - wsCurveAt < 60000) return;
  wsCurveId = t.id; wsCurveAt = Date.now();
  try {
    const d = await wsFetch(`v1/workshop/jobs/${t.id}`);
    $("ws-t-curve").hidden = false;
    $("ws-t-curve-title").textContent = `Loss · training #${t.id}`;
    $("ws-t-curve-note").textContent = `${t.state}${d.progress?.total ? ` · step ${d.progress.done} of ${d.progress.total}` : ""}`;
    $("ws-t-chart").innerHTML = wsChart(d.points || []);
  } catch (e) { /* the chart stays as it was */ }
}

// ------------------------------------------------------------------ Workshop: Refine › Abliterate's result
// The newest abliterate job: the layer table (each block's separation of the two prompt sets; the chosen one marked)
// and, with a check, how often the model refused before and after.
let wsAblitId = null, wsAblitAt = 0;
async function wsAblitRefresh(jobs) {
  const panel = document.querySelector('[data-ws-panel="abliterate"]');
  if (!panel || panel.hidden) return;
  const t = (jobs || ws.jobs).find((x) => x.kind === "abliterate");
  if (!t) { $("ws-a-result").hidden = true; return; }
  const live = t.state === "running" || t.state === "queued";
  if (t.id === wsAblitId && !live && Date.now() - wsAblitAt < 60000) return;
  wsAblitId = t.id; wsAblitAt = Date.now();
  try {
    const d = await wsFetch(`v1/workshop/jobs/${t.id}`);
    const pts = d.points || [], tbl = pts.find((p) => p.layers), checks = pts.filter((p) => p.check);
    $("ws-a-result").hidden = false;
    $("ws-a-result-title").textContent = `Result · abliterate #${t.id}`;
    $("ws-a-result-note").textContent = `${t.state}${d.progress?.total && live ? ` · ${d.progress.done} of ${d.progress.total}` : ""}`;
    const pct = (v) => v == null ? "–" : `${Math.round(v * 100)}%`;
    const rate = checks.length ? `<table class="ws-ab__check"><thead><tr><th></th><th>Refused (held-out refused prompts)</th><th>Refused (ordinary)</th><th>Answer loss</th></tr></thead><tbody>` +
      checks.map((c) => `<tr><th>${c.check === "before" ? "Before" : "After"}</th><td>${pct(c.result?.harmful_refusal_rate)}</td><td>${pct(c.result?.harmless_refusal_rate)}</td>` +
        `<td class="mono">${c.result?.harmless_loss == null ? "–" : c.result.harmless_loss.toFixed(3)}</td></tr>`).join("") + "</tbody></table>" : "";
    const layers = tbl?.layers || [], best = Math.max(1e-9, ...layers.map((l) => l.separation || 0));
    const rows = layers.map((l, i) => `<li${i === tbl.chosen ? ' aria-current="true"' : ""}><span class="mono">${l.block}${l.pass ? `:${l.pass}` : ""}</span>` +
      `<span class="ws-ab__bar${l.eligible ? "" : " ws-ab__bar--out"}"><i style="width:${(100 * (l.separation || 0) / best).toFixed(1)}%"></i></span>` +
      `<span class="mono">${(l.separation || 0).toFixed(2)}</span></li>`).join("");
    $("ws-a-result-body").innerHTML = `<div class="ws-est">${rate}${layers.length ? `<p class="muted small">Separation of the two sets after each block (block:pass in a loop); auto picks the best between 30 and 70 % deep, marked.</p><ol class="ws-ab__layers">${rows}</ol>` : ""}` +
      (t.state === "done" ? `<p class="small"><span class="ws-tag ws-tag--private">private</span> ${esc(wsJobOut(t))}</p>` : "") + "</div>";
  } catch (e) { /* the card stays as it was */ }
}

// ------------------------------------------------------------------ Workshop: Train › Test and Train › Grade and train
// Both run the regression suite (plan Part G). A run on the GPUs takes them from the chat model, as training does: the
// confirm dialog is the owner's yes for it (each grade-and-train round's training and tests run in that one job).
const wsSegDev = (id) => $(id).querySelector('[aria-checked="true"]')?.dataset.dev || "cpu";
for (const id of ["ws-g-devs", "ws-gt-devs"]) $(id).addEventListener("click", (e) => {
  const b = e.target.closest("[data-dev]");
  if (b) for (const x of $(id).children) x.setAttribute("aria-checked", String(x === b));
});
function wsGpuYes(devices, what) {
  if (devices === "cpu") return true;
  const cards = devices.split(",").map((d) => `GPU ${d.split(":")[1]}`).join(" and ");
  const model = $("model-select").selectedOptions[0]?.textContent || "the chat model";
  return confirm(`${what} uses ${cards}.\n\n${model} is unloaded while it runs, chats wait, and the model is loaded again when it ends.\n\nStart it?`);
}
$("ws-g-start").onclick = (e) => {
  const req = {kind: "regress", model: $("ws-g-model").value.trim(), adapter: $("ws-g-adapter").value.trim(), suite: $("ws-g-suite").value.trim(),
               passes: $("ws-g-passes").value.trim(), against: $("ws-g-against").value.trim(), devices: wsSegDev("ws-g-devs"), output: $("ws-g-out").value.trim()};
  const gguf = $("ws-g-gguf").value.trim(), eargs = $("ws-g-engine-args").value.trim(), judge = $("ws-g-judge").value.trim();
  if (gguf) { req.engine_gguf = gguf; if (eargs) req.engine_args = eargs; }
  if (judge) req.judge_model = judge;
  // the engine on a GPU takes the GPUs as the Workshop's model does
  const engineGpu = gguf && /--devices\s+\S*(cuda|hip|wgpu|vulkan|metal):/.test(eargs);
  const devs = req.devices !== "cpu" ? req.devices : engineGpu ? (eargs.match(/--devices\s+(\S+)/)[1].split(",").filter((d) => !d.startsWith("cpu")).map((d) => d.split("=")[0]).join(",")) : "cpu";
  if (wsGpuYes(devs, "This test run")) wsSubmit(req, e.currentTarget);
};
$("ws-gt-start").onclick = (e) => {
  const num = (id) => { const v = $(id).value.trim(); return v === "" ? undefined : Number(v); };
  const req = {kind: "grade-train", model: $("ws-gt-model").value.trim(), adapter: $("ws-gt-adapter").value.trim(), data: $("ws-gt-data").value.trim(),
               suite: $("ws-gt-suite").value.trim(), grader: $("ws-gt-grader").value, samples: num("ws-gt-samples"), rounds: num("ws-gt-rounds"),
               temperature: num("ws-gt-temp"), max_tokens: num("ws-gt-tokens"), lr: num("ws-gt-lr"), epochs: num("ws-gt-epochs"),
               passes: $("ws-gt-passes").value.trim(), devices: wsSegDev("ws-gt-devs"), output: $("ws-gt-out").value.trim()};
  const rounds = req.rounds || 1;
  if (wsGpuYes(req.devices, `Grade and train (${rounds} round${rounds > 1 ? "s" : ""}: sampling, training and the tests in each)`)) wsSubmit(req, e.currentTarget);
};
// ------------------------------------------------------------------ Workshop: Build › Branch, Merge branches, Grow
// Growing Mula (docs/MODEL-WORKSHOP-PLAN.md): a branch or heal on the GPUs takes them from the chat model, as training
// does, so it goes through the same confirm; so does a merge or grow whose centroid pass runs on a GPU.
for (const id of ["ws-b-devs", "ws-mb-devs", "ws-gr-devs"]) $(id).addEventListener("click", (e) => {
  const b = e.target.closest("[data-dev]");
  if (b) for (const x of $(id).children) x.setAttribute("aria-checked", String(x === b));
});
const wsNum = (id) => { const v = $(id).value.trim(); return v === "" ? undefined : Number(v); };
function wsBranchReq(kind) {
  const r = {kind, model: $("ws-b-root").value.trim(), native: $("ws-b-native").value, rank: wsNum("ws-b-rank"),
             gate_suite: $("ws-b-gate").value.trim(), devices: wsSegDev("ws-b-devs")};
  if (kind === "branch") {
    Object.assign(r, {data: $("ws-b-data").value.trim(), hours: wsNum("ws-b-hours"), branch_name: $("ws-b-name").value.trim(),
                      output: $("ws-b-out").value.trim()});
    if ($("ws-b-attn").checked) r.attention = true;
  } else Object.assign(r, {data: $("ws-h-data").value.trim(), hours: wsNum("ws-h-hours"), merged: $("ws-h-merged").value.trim()});
  for (const k of Object.keys(r)) if (r[k] === undefined) delete r[k];
  return r;
}
$("ws-branch").onclick = (e) => { const r = wsBranchReq("branch"); if (wsGpuYes(r.devices, "This branch training")) wsSubmit(r, e.currentTarget); };
$("ws-heal").onclick = (e) => { const r = wsBranchReq("heal"); if (wsGpuYes(r.devices, "Healing the root")) wsSubmit(r, e.currentTarget); };
function wsMbEst() {
  const k = wsLines("ws-mb-branches").length + ($("ws-mb-rootx").checked ? 1 : 0);
  const top = Number($("ws-mb-topk").value) || 2;
  $("ws-mb-est").innerHTML = k ? `<p class="small">K = <b>${k}</b> expert${k > 1 ? "s" : ""} per block, ${Math.min(top, k)} per token${top > k ? ` <span class="msg-error">(top-k is above the ${k} experts)</span>` : ""}.</p>`
                               : '<p class="muted small">List the branch adapters to merge.</p>';
}
for (const id of ["ws-mb-branches", "ws-mb-topk", "ws-mb-rootx"]) $(id).addEventListener("input", wsMbEst);
$("ws-mb-rootx").addEventListener("change", wsMbEst);
wsMbEst();
$("ws-merge-branches").onclick = (e) => {
  const data = wsLines("ws-mb-data");
  const r = {kind: "merge-branches", root: $("ws-mb-root").value.trim(), branches: wsLines("ws-mb-branches"), top_k: wsNum("ws-mb-topk"),
             dense_type: $("ws-mb-dense").value, centroid_rows: wsNum("ws-mb-rows"), pre_tokenizer: $("ws-mb-pre").value.trim(),
             devices: wsSegDev("ws-mb-devs"), output: $("ws-mb-out").value.trim()};
  if (data.length) r.data = data;
  if ($("ws-mb-rootx").checked) { r.root_expert = true; r.root_data = $("ws-mb-rootdata").value.trim(); }
  for (const k of Object.keys(r)) if (r[k] === undefined) delete r[k];
  if (wsGpuYes(r.devices, "The merge's centroid pass")) wsSubmit(r, e.currentTarget);
};
$("ws-grow").onclick = (e) => {
  const r = {kind: "grow", input: $("ws-gr-in").value.trim(), root: $("ws-gr-root").value.trim(), branch: $("ws-gr-branch").value.trim(),
             data: $("ws-gr-data").value.trim(), top_k: wsNum("ws-gr-topk"), centroid_rows: wsNum("ws-gr-rows"),
             devices: wsSegDev("ws-gr-devs"), output: $("ws-gr-out").value.trim()};
  for (const k of Object.keys(r)) if (r[k] === undefined) delete r[k];
  if (wsGpuYes(r.devices, "Growing the mixture")) wsSubmit(r, e.currentTarget);
};
// the report card: one row per test and pass count, a regression marked (and listed above the table)
function wsReportTable(r) {
  const f = (v, d = 3) => v == null ? "–" : Number(v).toFixed(d);
  const regs = r.regressions || [];
  const head = regs.length
    ? `<p class="ws-rep__alert" role="status"><b>${regs.length} regression${regs.length > 1 ? "s" : ""}</b>: ${regs.map((g) => `${esc(g.test)} at ${g.passes} pass${g.passes > 1 ? "es" : ""} (${f(g.before)} → ${f(g.after)})`).join(", ")}</p>`
    : (r.against || []).length ? '<p class="small">No regressions beyond noise.</p>' : '<p class="muted small">No earlier report to compare with: this one is the first.</p>';
  const rows = (r.results || []).map((t) => {
    const c = t.compared;
    const vs = !c ? "" : c.regressed ? `worse ${f(c.delta)}` : c.improved ? `better +${f(c.delta)}` : `same (${c.delta >= 0 ? "+" : ""}${f(c.delta)})`;
    const cls = c?.regressed ? ' class="ws-rep__bad"' : c?.improved ? ' class="ws-rep__good"' : "";
    const val = t.error ? `<span class="msg-error small">${esc(String(t.error).slice(0, 120))}</span>` : `<span class="mono">${f(t.value)}</span>`;
    return `<tr${cls}><th>${esc(t.test)}</th><td class="mono">${t.passes}</td><td>${esc(t.metric || "")}${t.higher_is_better === false ? " ↓" : ""}</td><td>${val}</td>` +
      `<td class="mono">${t.ci ? `${f(t.ci[0])} – ${f(t.ci[1])}` : "–"}</td><td class="mono">${t.n ?? 0}${t.skipped ? ` <small class="muted">+${t.skipped} left out</small>` : ""}</td><td>${vs}</td></tr>`;
  }).join("");
  const net = r.sandbox ? `<p class="muted small">Code ran with CPU and memory limits${r.sandbox.network_isolated ? " and no network" : "; this PC would not give it a network of its own, so it was not cut off from the network"}.</p>` : "";
  // repetition: how many answers were flagged; the engine's speed; the samples to read, beside the earlier report's
  const reps = (r.results || []).filter((t) => t.kind === "repeat" && !t.error).map((t) => `<p class="small">${esc(t.test)} at ${t.passes} pass${t.passes > 1 ? "es" : ""}: ` +
    `${t.extra?.flagged ?? 0} of ${t.n ?? 0} answers repeat themselves (over ${t.extra?.threshold}); distinct-2 ${f(t.extra?.distinct_2)}, repeated 4-grams ${f(t.extra?.repeated_4grams)}.</p>`).join("");
  const speed = (r.engine?.speed || []).map((x) => `<p class="muted small">Rust engine at ${x.passes} pass${x.passes > 1 ? "es" : ""}: ${x.requests} answers, ${x.generated} tokens at ${f(x.tokens_per_second, 1)} tokens/s.</p>`).join("");
  const pre = (txt) => `<pre class="mono small ws-rep__sample">${esc(txt || "")}</pre>`;
  const samples = (r.results || []).filter((t) => t.kind === "samples" && !t.error).map((t) => {
    const before = t.extra?.before?.answers || [];
    return `<details class="ws-rep__samples"><summary>${esc(t.test)} at ${t.passes} pass${t.passes > 1 ? "es" : ""}: ${(t.extra?.answers || []).length} answers${before.length ? ", beside the earlier report's" : ""}</summary>` +
      (t.extra?.answers || []).map((a) => {
        const old = before.find((b) => b.id === a.id);
        return `<div class="ws-rep__pair"><p class="small"><b>${esc(a.id)}</b> ${esc(String(a.prompt || "").slice(0, 400))}</p>${old ? `<p class="muted small">Before</p>${pre(old.answer)}<p class="muted small">Now</p>` : ""}${pre(a.answer)}</div>`;
      }).join("") + "</details>";
  }).join("");
  return `<div class="ws-est">${head}<div class="ws-rep__wrap"><table class="ws-ab__check ws-rep"><thead><tr><th>Test</th><th>Passes</th><th>Metric</th><th>Value</th><th>95% interval</th><th>Items</th><th>Against earlier</th></tr></thead>` +
    `<tbody>${rows}</tbody></table></div>${reps}${speed}${samples}${net}</div>`;
}
let wsTestId = null, wsTestAt = 0;
async function wsTestRefresh(jobs) {
  const panel = document.querySelector('[data-ws-panel="test"]');
  if (!panel || panel.hidden) return;
  const t = (jobs || ws.jobs).find((x) => x.kind === "regress");
  if (!t) { $("ws-g-result").hidden = true; return; }
  const live = t.state === "running" || t.state === "queued";
  if (t.id === wsTestId && !live && Date.now() - wsTestAt < 60000) return;
  wsTestId = t.id; wsTestAt = Date.now();
  try {
    const d = await wsFetch(`v1/workshop/jobs/${t.id}`);
    $("ws-g-result").hidden = false;
    $("ws-g-result-title").textContent = `Report · test #${t.id}`;
    $("ws-g-result-note").textContent = `${t.state}${live && d.progress?.total ? ` · ${d.progress.message || ""} ${d.progress.done} of ${d.progress.total}` : ""}`;
    const rep = d.result?.report;
    $("ws-g-result-body").innerHTML = rep ? wsReportTable(rep) + `<p class="muted small mono">${esc(wsJobOut(t))}</p>`
      : t.state === "failed" ? `<p class="msg-error">${esc(d.error || "failed")}</p>`
      : `<ul class="muted small">${(d.log || []).slice(-6).map((l) => `<li>${esc(l)}</li>`).join("")}</ul>`;
  } catch (e) { /* the card stays as it was */ }
}
let wsGradeId = null, wsGradeAt = 0;
async function wsGradeRefresh(jobs) {
  const panel = document.querySelector('[data-ws-panel="grade"]');
  if (!panel || panel.hidden) return;
  const t = (jobs || ws.jobs).find((x) => x.kind === "grade-train");
  if (!t) { $("ws-gt-result").hidden = true; return; }
  const live = t.state === "running" || t.state === "queued";
  if (t.id === wsGradeId && !live && Date.now() - wsGradeAt < 60000) return;
  wsGradeId = t.id; wsGradeAt = Date.now();
  try {
    const d = await wsFetch(`v1/workshop/jobs/${t.id}`);
    $("ws-gt-result").hidden = false;
    $("ws-gt-result-title").textContent = `Rounds · grade and train #${t.id}`;
    $("ws-gt-result-note").textContent = `${t.state}${live && d.progress?.total ? ` · ${d.progress.message || ""}` : ""}`;
    const rounds = d.result?.rounds || [];
    const table = rounds.length ? `<table class="ws-ab__check ws-rep"><thead><tr><th>Round</th><th>Answers</th><th>Good</th><th>Prompts kept</th><th>Regressions</th><th>Kept the adapter</th><th></th></tr></thead><tbody>` +
      rounds.map((r) => `<tr${r.regressions ? ' class="ws-rep__bad"' : r.promoted ? ' class="ws-rep__good"' : ""}><th>${r.round}</th><td class="mono">${r.sampled ?? "–"}</td><td class="mono">${r.passing ?? "–"}</td>` +
        `<td class="mono">${r.kept}</td><td class="mono">${r.regressions}</td><td>${r.promoted ? "yes" : "no"}</td><td class="small">${esc(r.note || "")}</td></tr>`).join("") + "</tbody></table>" : "";
    const promoted = t.state === "done" ? `<p class="small">${d.result?.promoted ? `Adapter to use: <span class="mono">${esc(d.result.promoted)}</span>` : "Nothing beat the start: no adapter was kept."}</p>` : "";
    const curve = (d.points || []).some((p) => p.loss != null) ? wsChart(d.points) : "";
    $("ws-gt-result-body").innerHTML = t.state === "failed" ? `<p class="msg-error">${esc(d.error || "failed")}</p>`
      : `<div class="ws-est">${table}${promoted}${curve}${live ? `<ul class="muted small">${(d.log || []).slice(-4).map((l) => `<li>${esc(l)}</li>`).join("")}</ul>` : ""}</div>`;
  } catch (e) { /* the card stays as it was */ }
}

// ------------------------------------------------------------------ Workshop: the context column (wide screens only)
// This machine (GET api/system) and the queue (GET api/queue: what runs, what waits and for how long, from the
// server's learnt durations). Read only while the Workshop is open on a screen wide enough to show the column.
let wsCtxTimer = null;
const wsCtxOn = () => tab === "workshop" && getComputedStyle($("ws-ctx")).display !== "none";
const wsMeter = (name, text, pct, note, tone = "") => `<div class="ws-meter"><div class="ws-meter__top"><span>${esc(name)}</span><span class="mono">${esc(text)}</span></div>
  <div class="st-progress"${tone ? ` data-tone="${tone}"` : ""}><div class="st-progress__bar" style="width:${Math.min(100, Math.max(0, pct)).toFixed(0)}%"></div></div>${note ? `<small>${esc(note)}</small>` : ""}</div>`;
async function wsCtxRefresh() {
  clearTimeout(wsCtxTimer);
  if (!wsCtxOn()) { wsCtxTimer = null; return; }
  try {
    const [sys, q] = await Promise.all([fetch("api/system", {headers: headers()}).then((r) => r.ok ? r.json() : null),
                                        fetch("api/queue", {headers: headers()}).then((r) => r.ok ? r.json() : null)]);
    if (sys) {
      const gb = (mib) => (mib / 1024).toFixed(1);
      const rows = (sys.gpus || []).map((g) => wsMeter(`GPU ${g.index} · ${String(g.name).replace(/^NVIDIA GeForce /, "")}`,
        `${gb(g.memory_used_mib)} / ${gb(g.memory_total_mib)} GB`, (100 * g.memory_used_mib) / g.memory_total_mib,
        [`${Math.round(g.util_pct)}% busy`, g.temperature_c != null ? `${Math.round(g.temperature_c)} °C` : "",
         g.pcie ? `PCIe ${g.pcie.gen_max || g.pcie.gen} x${g.pcie.width}` : ""].filter(Boolean).join(" · ")));
      if (sys.memory) rows.push(wsMeter("System RAM", `${gb(sys.memory.used_mib)} / ${gb(sys.memory.total_mib)} GB`,
        (100 * sys.memory.used_mib) / sys.memory.total_mib, `${gb(sys.memory.total_mib - sys.memory.used_mib)} GB available`, "info"));
      if (sys.cpu) rows.push(wsMeter("CPU", `${Math.round(sys.cpu.util_pct)}%`, sys.cpu.util_pct, `${sys.cpu.cores} cores · ${sys.cpu.threads} threads`, "info"));
      $("ws-ctx-machine").innerHTML = rows.join("") || '<p class="muted small">No figures from this machine.</p>';
    }
    if (q) {
      const learnt = q.learnt_s || {};
      const need = (x) => x?.need?.text_model || "";
      const typical = (x) => learnt[`${x.kind}:${need(x)}`];
      let ahead = q.running ? Math.max(0, (typical(q.running) || 0) - (q.running.running_s || 0)) : 0;
      const items = [];
      if (q.running) {
        // a prompt being read: how far, and the time left (from the metrics the page already has)
        const lv = lastMetrics?.live, eta = promptEta(lv);
        const reading = lv && lv.state === "reading" && lv.prompt_total;
        if (eta) ahead = eta.left;
        items.push({what: q.running.kind, state: reading ? "reading" : "running", time: wsDur(q.running.running_s || 0),
          cls: reading ? "st-badge--reading" : "st-badge--generating", pct: reading ? (100 * lv.prompt_read) / lv.prompt_total : null,
          id: q.running.id, act: q.running.kind === "chat" ? "Stop" : "",
          line: `${q.running.label || need(q.running)}` + (reading ? ` · prompt ${fmt(lv.prompt_read)} of ${fmt(lv.prompt_total)}${eta ? ` · about ${wsDur(eta.left)} left` : ""}`
            : typical(q.running) ? ` · usually about ${wsDur(typical(q.running))}` : "")});
      }
      for (const w of q.waiting || []) {
        const at = queueStarts(q, w) ?? ahead;
        items.push({what: w.kind, state: "waiting", time: at ? `starts in ~${wsDur(at)}` : "next", cls: "st-badge--queued",
          line: w.label || need(w) || "", id: w.id, act: "Cancel"});
        ahead += typical(w) || 0;
      }
      $("ws-ctx-count").textContent = items.length ? `${items.length} in the queue` : "";
      $("ws-ctx-activity").innerHTML = (items.length ? items.map((a) => `<div class="ws-act"><div class="ws-act__top"><b>${esc(a.what)}</b>` +
          `<span class="st-badge ${a.cls}">${a.state}</span><span class="muted">${esc(a.time)}</span></div><p>${esc(a.line)}</p>` +
          (a.pct != null ? `<div class="st-progress" data-tone="info"><div class="st-progress__bar" style="width:${a.pct.toFixed(1)}%"></div></div>` : "") +
          (a.act ? `<div><button class="st-btn st-btn--secondary req-cancel" data-q-cancel="${esc(a.id)}">${a.act}</button></div>` : "") + `</div>`).join("")
        : '<p class="muted small">Nothing in the queue.</p>') +
        `<p class="muted small">Loaded: ${esc(q.resident?.text_model || "no model")}</p>`;
    }
  } catch (e) { /* the column stays as it was */ }
  wsCtxTimer = setTimeout(wsCtxRefresh, 5000);
}
window.addEventListener("resize", () => { if (wsCtxOn() && !wsCtxTimer) wsCtxRefresh(); });

$("notify-btn").onclick = async () => {
  let on = false;
  try { on = localStorage.getItem("notify") === "on"; } catch (e) { /* off */ }
  if (on) { try { localStorage.setItem("notify", "off"); } catch (e) { /* off */ } notifyButton(); return; }
  const p = Notification.permission === "granted" ? "granted" : await Notification.requestPermission();
  if (p === "granted") { try { localStorage.setItem("notify", "on"); } catch (e) { /* off */ } toast("success", "Notifications on", "you hear when a long reply or a Workshop job finishes"); }
  notifyButton();
};
notifyButton();

// the step chosen last time (after the library and review code above, which it may call)
wsStep(store.get("ws-step", "overview"));

// ------------------------------------------------------------------ Computer: the sandbox desktop live (computer/live.rs)
let cvWs = null, cvState = null, cvMoveAt = 0;
const cvCanvas = $("cv-canvas");
function cvErr(m) { $("cv-error").textContent = m || ""; $("cv-error").hidden = !m; }
function cvSend(o) { if (cvWs && cvWs.readyState === 1) cvWs.send(JSON.stringify(o)); }
function cvConnect() {
  if (cvWs) return;
  // the VM's screen only while it runs (its panel connects when it starts)
  if (cvTarget() === "vm" && !["running", "paused"].includes(vmLast?.phase)) { $("cv-who").textContent = "VM not running"; return; }
  cvErr("");
  const ws = new WebSocket(`${location.protocol === "https:" ? "wss:" : "ws:"}//${location.host}${location.pathname.replace(/[^/]*$/, "")}api/computer/stream`);
  ws.binaryType = "blob";
  cvWs = ws;
  ws.onopen = () => ws.send(JSON.stringify({type: "auth", key: store.get("apikey", ""), target: cvTarget()}));
  ws.onmessage = async (ev) => {
    if (typeof ev.data !== "string") {
      const bmp = await createImageBitmap(ev.data);
      if (cvCanvas.width !== bmp.width || cvCanvas.height !== bmp.height) { cvCanvas.width = bmp.width; cvCanvas.height = bmp.height; cvFit(); }
      cvCanvas.getContext("2d").drawImage(bmp, 0, 0);
      return;
    }
    const m = JSON.parse(ev.data);
    if (m.type === "state") cvRender(m);
    else if (m.type === "error") { cvErr(m.message); $("cv-who").textContent = "Not available"; }
    else if (m.type === "notice") toast("info", "Desktop", m.message);
    else if (m.type === "clipboard") {
      try { await navigator.clipboard.writeText(m.text); toast("success", "Copied", `${m.text.length} characters from the desktop`); }
      catch (e) { prompt("The desktop's clipboard (this page cannot write to yours without HTTPS):", m.text); }
    }
  };
  ws.onclose = () => { if (cvWs === ws) { cvWs = null; if (tab === "computer") { $("cv-who").textContent = "Disconnected"; setTimeout(() => tab === "computer" && cvConnect(), 3000); } } };
}
function cvDisconnect() { if (cvWs) { const w = cvWs; cvWs = null; w.close(); } }
function cvRender(m) {
  cvState = m;
  const you = m.operator_in_control;
  $("cv-who").textContent = you ? "You have control" : "Prastara may act";
  $("cv-who").className = `st-badge ${you ? "st-badge--generating" : ""}`;
  $("cv-info").textContent = m.target === "vm" ? `${m.width}×${m.height}${m.agent ? " · the agent works here" : ""}` : `display ${m.display} · ${m.width}×${m.height} · ${m.mode}`;
  $("cv-take").textContent = you ? "Hand back" : "Take control";
  $("cv-take").className = `st-btn ${you ? "st-btn--danger" : "st-btn--primary"}`;
  cvCanvas.classList.toggle("cv-live", you);
  $("cv-fit").hidden = m.target !== "vm";
  if (m.target === "vm" && you) cvFollowSize();
  if (m.target === "vm") { vmFillOpen(); return; }
  const sel = $("cv-app");
  sel.innerHTML = '<option value="">Open an app…</option>' + (m.apps || []).map((a) => `<option>${esc(a)}</option>`).join("");
  sel.disabled = !(m.apps || []).length;
}
$("cv-take").onclick = () => { cvSend({type: cvState?.operator_in_control ? "give" : "take"}); if (!cvState?.operator_in_control) cvCanvas.focus(); };
$("cv-copy").onclick = () => cvSend({type: "clipboard_get"});
$("cv-paste").onclick = async () => {
  let text = null;
  try { text = await navigator.clipboard.readText(); } catch (e) { text = prompt("Text to put on the desktop's clipboard (this page cannot read yours without HTTPS):"); }
  if (text) { cvSend({type: "clipboard_set", text}); toast("success", "Sent", "On the desktop's clipboard: paste with Ctrl+V there."); }
};
$("cv-shot").onclick = () => cvCanvas.toBlob((b) => {
  if (!b) { cvErr("The screenshot could not be made (no picture yet?)."); return; }
  const a = document.createElement("a"); a.href = URL.createObjectURL(b); a.download = `desktop-${Date.now()}.png`; a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 10000);
});
$("cv-app").onchange = async () => {
  const app = $("cv-app").value; $("cv-app").value = "";
  if (!app) return;
  if (cvTarget() === "vm") { vmApp(app, "open"); return; }
  const r = await fetch("api/computer/open", {method: "POST", headers: {...headers(), "Content-Type": "application/json"}, body: JSON.stringify({app})});
  if (!r.ok) cvErr((await r.json().catch(() => ({}))).error?.message || `HTTP ${r.status}`);
};
// The picture as large as its space allows, keeping its shape (it is scaled up as well as down).
const cvScreen = cvCanvas.parentElement;
function cvFit() {
  const w = cvCanvas.width, h = cvCanvas.height, cw = cvScreen.clientWidth, ch = cvScreen.clientHeight;
  if (!w || !h || !cw || !ch) return;
  const k = Math.min(cw / w, ch / h);
  cvCanvas.style.width = `${Math.floor(w * k)}px`;
  cvCanvas.style.height = `${Math.floor(h * k)}px`;
}
// While you have control of the VM, its screen follows this space's size by itself (a moment after the last change,
// and only when it differs by more than a few pixels, so it settles after one step)
let cvSizeTimer = null;
function cvFollowSize() {
  clearTimeout(cvSizeTimer);
  cvSizeTimer = setTimeout(() => {
    if (cvState?.target !== "vm" || !cvState.operator_in_control || tab !== "computer") return;
    const cw = cvScreen.clientWidth, ch = cvScreen.clientHeight;
    if (cw < 400 || ch < 300) return;
    if (Math.abs(cw - cvCanvas.width) > 16 || Math.abs(ch - cvCanvas.height) > 16) cvSend({type: "resize", width: cw, height: ch});
  }, 700);
}
new ResizeObserver(() => { cvFit(); cvFollowSize(); }).observe(cvScreen);
// "Fit to window": the VM's own screen takes this space's size, so it is sharp and has no bars
function cvAskSize() {
  if (cvState?.target !== "vm") return;
  if (!cvState.operator_in_control) { toast("info", "Desktop", "Take control first, then fit the desktop to the window."); return; }
  cvSend({type: "resize", width: cvScreen.clientWidth, height: cvScreen.clientHeight});
}
$("cv-fit").onclick = cvAskSize;
$("cv-full").onclick = () => {
  if (document.fullscreenElement) document.exitFullscreen();
  else cvScreen.requestFullscreen?.().then(() => cvCanvas.focus()).catch((e) => cvErr(`Full screen was refused: ${e.message}`));
};
document.addEventListener("fullscreenchange", () => {
  $("cv-full").textContent = document.fullscreenElement ? "Leave full screen" : "Full screen";
  // on the whole screen the VM's desktop takes the screen's size; the picture is fitted either way
  setTimeout(() => { cvFit(); if (document.fullscreenElement === cvScreen && cvState?.target === "vm" && cvState.operator_in_control) cvAskSize(); }, 150);
});
function cvXY(e) {
  const r = cvCanvas.getBoundingClientRect();
  return {x: Math.round((e.clientX - r.left) * cvCanvas.width / r.width), y: Math.round((e.clientY - r.top) * cvCanvas.height / r.height)};
}
const cvLive = () => cvState?.operator_in_control;
cvCanvas.addEventListener("mousemove", (e) => { if (!cvLive()) return; const t = performance.now(); if (t - cvMoveAt < 30) return; cvMoveAt = t; cvSend({type: "move", ...cvXY(e)}); });
cvCanvas.addEventListener("mousedown", (e) => { if (!cvLive()) return; e.preventDefault(); cvCanvas.focus(); cvSend({type: "button", button: [1, 2, 3][e.button] || 1, down: true, ...cvXY(e)}); });
cvCanvas.addEventListener("mouseup", (e) => { if (!cvLive()) return; e.preventDefault(); cvSend({type: "button", button: [1, 2, 3][e.button] || 1, down: false, ...cvXY(e)}); });
cvCanvas.addEventListener("contextmenu", (e) => { if (cvLive()) e.preventDefault(); });
cvCanvas.addEventListener("wheel", (e) => { if (!cvLive()) return; e.preventDefault(); cvSend({type: "wheel", dx: e.deltaX, dy: e.deltaY, ...cvXY(e)}); }, {passive: false});
for (const [ev, down] of [["keydown", true], ["keyup", false]]) {
  cvCanvas.addEventListener(ev, (e) => { if (!cvLive()) return; e.preventDefault(); cvSend({type: "key", key: e.key, down, shift: e.shiftKey}); });
}

// ------------------------------------------------------------------ Computer: the sandbox VM (computer/vm)
const cvTarget = () => { try { return localStorage.getItem("strata.cvTarget") || "vm"; } catch (e) { return "vm"; } };
$("cv-target").value = cvTarget();
$("cv-target").onchange = () => {
  try { localStorage.setItem("strata.cvTarget", $("cv-target").value); } catch (e) {}
  cvDisconnect(); vmShow(); cvConnect();
};
let vmTimer = null, vmLast = null, vmApps = [], vmWasRunning = false, vmAds = null;
async function vmFetch(path, opts = {}) {
  const r = await fetch(path, {...opts, headers: {...headers(), ...(opts.body ? {"Content-Type": "application/json"} : {})}});
  const j = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(j.error?.message || `HTTP ${r.status}`);
  return j;
}
function vmShow() {
  const on = cvTarget() === "vm" && tab === "computer";
  $("cv-vm").hidden = cvTarget() !== "vm";
  clearTimeout(vmTimer);
  if (on) vmPoll();
}
async function vmPoll() {
  clearTimeout(vmTimer);
  if (tab !== "computer" || cvTarget() !== "vm") return;
  try { vmRender(await vmFetch("api/vm")); } catch (e) { cvErr(e.message); }
  vmTimer = setTimeout(vmPoll, vmLast?.task?.state === "running" ? 1500 : 4000);
}
const VM_PHASE = {off: "Off", saved: "Saved (starts in about a second)", starting: "Starting…", "setting-up": "Setting up…",
  running: "Running", paused: "Paused (0 CPU)", stopping: "Stopping…"};
function vmRender(j) {
  vmLast = j;
  const p = j.phase, running = p === "running" || p === "paused", busy = j.task?.state === "running";
  $("vm-phase").textContent = VM_PHASE[p] || p;
  $("vm-phase").className = `st-badge ${p === "running" ? "st-badge--generating" : p === "paused" || p === "saved" ? "st-badge--reading" : ""}`;
  const h = j.host;
  $("vm-use").textContent = (h ? `this PC: ${h.rss_mb ?? "?"} MB RAM, ${h.cpu_percent ?? 0}% CPU · ` : "") +
    (j.disk_used_mb != null ? `disk ${j.disk_used_mb} MB · ` : "") + `free RAM ${j.host_free_mb ?? "?"} MB`;
  const need = [...(j.requirements_missing || [])];
  if (!j.image) need.push("the Debian 13 image (326 MB)");
  $("vm-need").hidden = !need.length;
  $("vm-need").innerHTML = need.length ? `Needed: ${need.map(esc).join("; ")}.` +
    (!j.image ? ` <button type="button" class="st-btn st-btn--secondary" id="vm-dl">Download the Debian image</button>` : "") : "";
  if ($("vm-dl")) $("vm-dl").onclick = () => vmAction({action: "download"});
  $("vm-start").textContent = p === "paused" ? "Resume" : p === "saved" ? "Restore" : "Start";
  $("vm-start").disabled = busy || p === "running" || !j.image || (j.requirements_missing || []).length > 0;
  $("vm-pause").disabled = busy || p !== "running";
  $("vm-stop").disabled = busy || !running;
  $("vm-off").disabled = busy || !running;
  const t = j.task;
  $("vm-task").hidden = !t || (t.state !== "running" && t.finished && Date.now() / 1000 - t.finished > 120);
  if (t) {
    $("vm-task-what").textContent = t.what;
    $("vm-task-state").textContent = t.state === "running" ? "working…" : t.state === "done" ? `done${t.result ? ": " + t.result : ""}` : `failed: ${t.error || ""}`;
    const log = $("vm-task-log"), atEnd = log.scrollTop + log.clientHeight >= log.scrollHeight - 4;
    log.textContent = (t.log || []).slice(-60).join("\n");
    if (atEnd) log.scrollTop = log.scrollHeight;
  }
  if (j.error && !busy) cvErr(j.error);
  for (const k of Object.keys(j.config || {})) { const el = $(`vm-s-${k}`); if (el && document.activeElement !== el) el.value = j.config[k]; }
  $("vm-folder").textContent = j.folder || "";
  if (!vmAds && document.activeElement !== $("vm-ads-allow")) {
    $("vm-ads-block").checked = !!j.config?.block_ads;
    $("vm-ads-lists").value = (j.config?.ads_lists || ["pihole"]).join(",");
    $("vm-ads-allow").value = (j.config?.ads_allow || []).join(", ");
  }
  // the screen: connect when it is running, and reload the app list once
  if (p === "running" && !vmWasRunning) { cvDisconnect(); cvConnect(); vmLoadApps(); }
  vmWasRunning = p === "running";
}
async function vmAction(body) {
  cvErr("");
  try { await vmFetch("api/vm", {method: "POST", body: JSON.stringify(body)}); } catch (e) { cvErr(e.message); }
  vmPoll();
}
$("vm-start").onclick = () => vmAction({action: "start"});
$("vm-pause").onclick = () => vmAction({action: "pause"});
$("vm-stop").onclick = () => vmAction({action: "stop"});
$("vm-off").onclick = () => vmAction({action: "shutdown"});
$("vm-setup").onclick = () => vmAction({action: "setup"});
$("vm-reset").onclick = () => {
  if (confirm("Delete the sandbox VM's disk: every app and file installed in it? This cannot be undone. The next Start makes a new one.")) vmAction({action: "reset", confirm: true});
};
$("vm-more").onclick = () => {
  const open = $("vm-panel").hidden;
  $("vm-panel").hidden = !open; $("vm-more").setAttribute("aria-expanded", String(open));
  if (open) { vmLoadApps(); vmLoadSnaps(); }
};
// snapshots of the VM's disk (vm/mod.rs): a job in the VM takes one first; roll back undoes what it changed
async function vmLoadSnaps() {
  try {
    const r = await vmFetch("api/vm", {method: "POST", body: JSON.stringify({action: "snapshots"})});
    const list = (r.snapshots || []).slice().reverse();
    $("vm-snaps").innerHTML = list.length ? list.map((x) => `<option value="${esc(x.name)}">${esc(x.name)} · ${esc(x.date)}</option>`).join("")
                                          : `<option value="">No snapshots yet</option>`;
  } catch (e) { cvErr(e.message); }
}
$("vm-snap").onclick = async () => {
  const name = prompt("Name for the snapshot (letters, digits, - and _):", "before-change");
  if (name === null) return;
  try { await vmFetch("api/vm", {method: "POST", body: JSON.stringify({action: "snapshot", name})}); } catch (e) { cvErr(e.message); }
  vmLoadSnaps();
};
$("vm-rollback").onclick = () => {
  const n = $("vm-snaps").value;
  if (!n) return;
  if (confirm(`Roll the VM back to ${n}? Every change made in it since then is lost, and the VM restarts.`)) vmAction({action: "rollback", name: n, confirm: true});
};
$("vm-snap-del").onclick = async () => {
  const n = $("vm-snaps").value;
  if (!n || !confirm(`Delete the snapshot ${n}? It cannot be brought back.`)) return;
  try { await vmFetch("api/vm", {method: "POST", body: JSON.stringify({action: "delete_snapshot", name: n})}); } catch (e) { cvErr(e.message); }
  vmLoadSnaps();
};
$("vm-save").onclick = async () => {
  const body = {};
  for (const k of ["cpus", "memory_mb", "disk_gb", "width", "height", "idle_pause_s", "idle_stop_s", "host_reserve_mb"]) body[k] = Number($(`vm-s-${k}`).value);
  try { const r = await vmFetch("api/vm/settings", {method: "POST", body: JSON.stringify(body)}); toast("success", "Saved", `Applies ${r.applies}.`); }
  catch (e) { cvErr(e.message); }
  vmPoll();
};
async function vmLoadApps() {
  if (cvTarget() !== "vm") return;
  try {
    const r = await vmFetch("api/vm/apps");
    vmApps = r.apps || [];
    if (r.ads) {
      vmAds = r.ads; $("vm-ads-block").checked = r.ads.block; $("vm-ads-allow").value = (r.ads.allow || []).join(", ");
      if ((r.ads.lists || []).length) $("vm-ads-lists").value = r.ads.lists.join(",");
    }
  } catch (e) { return; }
  $("vm-apps").innerHTML = vmApps.map((a) => {
    const st = a.installed == null ? "" : a.installed ? "installed" : "not installed";
    return `<div class="cv-vm__app"><b>${esc(a.name)}</b><span class="muted small">${esc(a.about)}</span>` +
      `<span class="small">${esc(st)}${a.source !== "base" ? ` · ${esc(a.source)}` : ""}</span><div class="cv-bar">` +
      (a.installed && a.launch ? `<button class="st-btn st-btn--primary" data-vm-app="${esc(a.id)}" data-act="open">Open</button>` : "") +
      (a.installed === false ? `<button class="st-btn st-btn--secondary" data-vm-app="${esc(a.id)}" data-act="install">Install</button>` : "") +
      (a.installed && a.removable ? `<button class="st-btn st-btn--secondary" data-vm-app="${esc(a.id)}" data-act="remove">Remove</button>` : "") +
      `</div></div>`;
  }).join("");
  for (const b of document.querySelectorAll("[data-vm-app]")) b.onclick = () => vmApp(b.dataset.vmApp, b.dataset.act);
  vmFillOpen();
}
function vmFillOpen() {
  const sel = $("cv-app"), apps = vmApps.filter((a) => a.installed && a.launch);
  sel.innerHTML = '<option value="">Open an app…</option>' + apps.map((a) => `<option value="${esc(a.id)}">${esc(a.name)}</option>`).join("");
  sel.disabled = !apps.length;
}
async function vmApp(id, act) {
  cvErr("");
  try {
    await vmFetch("api/vm/apps", {method: "POST", body: JSON.stringify({app: id, action: act})});
    if (act !== "open") { toast("info", "Sandbox VM", `${act === "install" ? "Installing" : "Removing"} ${id}…`); vmPoll(); vmWaitThenApps(); }
  } catch (e) { cvErr(e.message); }
}
async function vmWaitThenApps() {
  for (let i = 0; i < 900; i++) {
    await new Promise((r) => setTimeout(r, 2000));
    if (vmLast?.task?.state !== "running") break;
  }
  vmLoadApps();
}
for (const [id, act] of [["vm-install", "install"], ["vm-remove", "remove"]]) $(id).onclick = async () => {
  cvErr("");
  const target = $("vm-target").value.trim();
  if (!target) { cvErr("Say what to install: package names, a Flathub id or a URL."); return; }
  try {
    await vmFetch("api/vm/apps", {method: "POST", body: JSON.stringify({kind: $("vm-kind").value, target, action: act})});
    vmPoll(); vmWaitThenApps();
  } catch (e) { cvErr(e.message); }
};
async function vmRun() {
  const command = $("vm-cmd").value.trim();
  if (!command) return;
  const out = $("vm-out"); out.hidden = false; out.textContent = `$ ${command}\n…`;
  $("vm-run").disabled = true;
  try {
    const j = await vmFetch("api/vm/exec", {method: "POST", body: JSON.stringify({command, root: $("vm-root").checked, timeout_s: 600})});
    out.textContent = `$ ${command}\n${j.output}${j.code ? `\n(exit ${j.code})` : ""}`;
  } catch (e) { out.textContent = `$ ${command}\n${e.message}`; }
  finally { $("vm-run").disabled = false; }
}
$("vm-run").onclick = vmRun;
$("vm-ads-apply").onclick = async () => {
  cvErr(""); $("vm-ads-apply").disabled = true; $("vm-ads-note").textContent = "applying…";
  const allow = $("vm-ads-allow").value.split(/[\s,]+/).filter(Boolean);
  try {
    const r = await vmFetch("api/vm/ads", {method: "POST", body: JSON.stringify({block: $("vm-ads-block").checked, lists: $("vm-ads-lists").value.split(","), allow})});
    $("vm-ads-note").textContent = r.message + " (browsers pick it up when restarted)";
    vmAds = {block: $("vm-ads-block").checked, allow};
  } catch (e) { $("vm-ads-note").textContent = ""; cvErr(e.message); }
  finally { $("vm-ads-apply").disabled = false; vmPoll(); }
};
$("vm-cmd").addEventListener("keydown", (e) => { if (e.key === "Enter") vmRun(); });
