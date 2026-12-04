// The Vani tab, Prastara's voice studio: speak, clone, design, dub, transcribe, audiobooks, the voice library and the
// engines' licences, over the server's /api/vani (vani.rs). Every job goes to the media job queue and shows in the jobs
// column, with its audio or text when done. Its own scope: only vaniTab is shared (app.js calls it when the tab shows).
(() => {
  const el = (id) => document.getElementById(id);
  const esc = (s) => String(s == null ? "" : s).replace(/[&<>"]/g, (c) => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}[c]));
  const store = {get: (k, d) => { try { return localStorage.getItem(k) ?? d; } catch (e) { return d; } },
                 set: (k, v) => { try { localStorage.setItem(k, v); } catch (e) { /* storage off */ } }};
  let on = false, timer = null, state = {engines: [], voices: [], presets: []}, wired = false;
  let lastSig = "";
  const blobs = new Map();   // job id -> object URL of its file

  async function api(path, opts = {}) {
    const r = await fetch(path, {...opts, headers: headers(Boolean(opts.body))});
    const ct = r.headers.get("content-type") || "";
    const j = ct.includes("json") ? await r.json().catch(() => ({})) : {text: await r.text()};
    if (!r.ok) throw new Error((j.error && j.error.message) || `HTTP ${r.status}`);
    return j;
  }
  const lic = (l) => l && l.commercial ? "commercial" : "non-commercial";
  const badge = (l) => `<span class="vn-lic vn-lic--${l && l.commercial ? "yes" : "no"}" title="${esc(l && l.name)}">${lic(l)}</span>`;
  const fail = (e) => { const b = el("vn-error"); b.textContent = e ? String(e.message || e) : ""; b.hidden = !e; };

  // ------------------------------------------------------------------ the shared fields: engine, voice, language, monetised
  function engineList(kind) {
    return state.engines.filter((e) => e.task === "tts" && (kind !== "clone" || e.clones) && (kind !== "design" || e.designs));
  }
  function common(kind) {
    const box = document.querySelector(`[data-vn-common="${kind}"]`);
    if (!box) return;
    const saved = store.get(`strata.vani.${kind}`, "{}");
    let prev = {};
    try { prev = JSON.parse(saved); } catch (e) { /* none */ }
    const engines = engineList(kind);
    const opts = [`<option value="">${kind === "speak" || kind === "audiobook" || kind === "dub" ? "The voice's own, or the default" : "Pick for me"}</option>`]
      .concat(engines.map((e) => `<option value="${esc(e.name)}"${e.downloaded ? "" : " disabled"}>${esc(e.display_name || e.name)} · ${lic(e.licence)}${e.downloaded ? "" : " (not downloaded)"}</option>`));
    const voice = kind === "clone" || kind === "design" ? "" :
      `<div class="ws-field"><label class="st-label" for="vn-${kind}-voice">Voice</label><select class="st-input" id="vn-${kind}-voice">
        <option value="">Default</option>
        <optgroup label="Your voices">${state.voices.map((v) => `<option value="${esc(v.id)}">${esc(v.name)} (${esc(v.kind)}, ${lic(v.licence)})</option>`).join("")}</optgroup>
        <optgroup label="Presets">${state.presets.map((v) => `<option value="${esc(v.id)}">${esc(v.name)}</option>`).join("")}</optgroup></select></div>`;
    box.innerHTML = `<div class="ws-field"><label class="st-label" for="vn-${kind}-engine">Engine</label><select class="st-input" id="vn-${kind}-engine">${opts.join("")}</select></div>
      ${voice}
      <div class="ws-field"><label class="st-label" for="vn-${kind}-lang">${kind === "dub" ? "Dub into" : "Language"}</label>
        <input class="st-input" id="vn-${kind}-lang" placeholder="${kind === "dub" ? "hi, ml, ta, en …" : "auto (or hi, ml, ta …)"}" list="vn-langs"></div>
      <div class="ws-field vn-mon"><label class="ws-check small"><input type="checkbox" id="vn-${kind}-mon"> For monetised use</label>
        <span class="small" id="vn-${kind}-lic"></span></div>`;
    for (const [k, v] of Object.entries(prev)) { const f = el(`vn-${kind}-${k}`); if (f) { if (f.type === "checkbox") f.checked = v; else f.value = v; } }
    for (const k of ["engine", "voice", "lang", "mon"]) { const f = el(`vn-${kind}-${k}`); if (f) f.onchange = () => licLine(kind); }
    licLine(kind);
  }
  function licLine(kind) {
    const e = state.engines.find((x) => x.name === (el(`vn-${kind}-engine`) || {}).value);
    const vid = (el(`vn-${kind}-voice`) || {}).value;
    const v = state.voices.concat(state.presets).find((x) => x.id === vid);
    const mon = (el(`vn-${kind}-mon`) || {}).checked;
    const parts = [];
    if (e) parts.push(`${esc(e.display_name || e.name)}: ${badge(e.licence)}`);
    if (v) parts.push(`${esc(v.name)}: ${badge(v.licence)}`);
    const bad = mon && ((e && !e.licence.commercial) || (v && !v.licence.commercial));
    el(`vn-${kind}-lic`).innerHTML = parts.join(" · ") + (bad ? ` <b class="vn-warn">not for monetised use</b>` : "");
    const vals = {};
    for (const k of ["engine", "voice", "lang", "mon"]) { const f = el(`vn-${kind}-${k}`); if (f) vals[k] = f.type === "checkbox" ? f.checked : f.value; }
    store.set(`strata.vani.${kind}`, JSON.stringify(vals));
  }
  function commonValues(kind) {
    const r = {};
    const v = (k) => ((el(`vn-${kind}-${k}`) || {}).value || "").trim();
    if (v("engine")) r.engine = v("engine");
    if (v("voice")) r.voice = v("voice");
    if (v("lang")) r.language = v("lang");
    if ((el(`vn-${kind}-mon`) || {}).checked) r.monetised = true;
    return r;
  }

  const fileUrl = (f) => new Promise((ok, no) => { const r = new FileReader(); r.onload = () => ok(r.result); r.onerror = () => no(r.error); r.readAsDataURL(f); });
  const fileText = (f) => new Promise((ok, no) => { const r = new FileReader(); r.onload = () => ok(r.result); r.onerror = () => no(r.error); r.readAsText(f); });
  let recorded = null;   // the clone clip recorded here (a data URL)

  async function body(kind) {
    const b = {kind, ...commonValues(kind)};
    const val = (id) => el(id).value.trim();
    const file = async (id, what) => { const f = el(id).files[0]; if (!f) throw new Error(`Pick ${what}`); return fileUrl(f); };
    if (kind === "speak") { b.text = val("vn-s-text"); if (!b.text) throw new Error("Type the text to speak"); }
    if (kind === "clone") {
      if (!el("vn-c-consent").checked) throw new Error("Only clone voices you have permission to use: tick the box to confirm you have it");
      b.consent = true;
      b.name = val("vn-c-name");
      if (!b.name) throw new Error("Give the voice a name");
      b.audio = recorded || await file("vn-c-file", "the clip");
      if (val("vn-c-transcript")) b.transcript = val("vn-c-transcript");
      if (val("vn-c-preview")) b.preview_text = val("vn-c-preview");
      if (el("vn-c-commercial").checked) b.rights = "commercial";
    }
    if (kind === "design") {
      b.description = val("vn-d-desc");
      if (!b.description) throw new Error("Describe the voice");
      if (val("vn-d-name")) b.name = val("vn-d-name");
      if (val("vn-d-text")) b.text = val("vn-d-text");
    }
    if (kind === "dub") {
      b.audio = await file("vn-u-file", "the speech to dub");
      if (el("vn-u-bg").files[0]) b.background = await fileUrl(el("vn-u-bg").files[0]);
      const lines = el("vn-u-lines").value.split("\n").map((l) => l.trim()).filter(Boolean);
      if (lines.length) b.lines = lines;
      if (!b.language) throw new Error("Say which language to dub into");
      if (el("vn-u-diarize").checked) {
        b.diarize = true;
        const voices = {};
        for (const pair of val("vn-u-voices").split(",")) {
          const [k, v] = pair.split("=").map((x) => (x || "").trim());
          if (k && v) voices[k.toUpperCase()] = v;
        }
        if (Object.keys(voices).length) b.voices = voices;
      }
    }
    if (kind === "transcribe") {
      b.audio = await file("vn-t-file", "the audio");
      b.format = el("vn-t-format").value;
      if (val("vn-t-lang")) b.language = val("vn-t-lang");
      if (el("vn-t-diarize").checked) { b.diarize = true; if (+val("vn-t-speakers") > 0) b.speakers = +val("vn-t-speakers"); }
    }
    if (kind === "audiobook") {
      b.title = val("vn-a-title") || "Audiobook";
      b.text = el("vn-a-text").value;
      if (!b.text.trim() && el("vn-a-file").files[0]) b.text = await fileText(el("vn-a-file").files[0]);
      if (!b.text.trim()) throw new Error("Paste the book's text or pick its file");
    }
    return b;
  }

  async function go(kind, btn) {
    fail(null);
    btn.disabled = true;
    try {
      const j = await api("/api/vani/jobs", {method: "POST", body: JSON.stringify(await body(kind))});
      toast("success", `${kind} queued`, `${j.id} · ${j.model} · ${lic(j.licence)}`);
      if (kind === "clone") recorded = null;
      refreshJobs();
    } catch (e) { fail(e); }
    finally { btn.disabled = false; }
  }

  // ------------------------------------------------------------------ recording a clip (the browser's microphone)
  // A recording (any format the browser decodes) as a mono 16-bit WAV at its own rate.
  async function toWav(blob) {
    const ctx = new (window.AudioContext || window.webkitAudioContext)();
    try {
      const buf = await ctx.decodeAudioData(await blob.arrayBuffer());
      const n = buf.length, ch = buf.numberOfChannels, rate = buf.sampleRate;
      const mono = new Float32Array(n);
      for (let c = 0; c < ch; c++) { const d = buf.getChannelData(c); for (let i = 0; i < n; i++) mono[i] += d[i] / ch; }
      return wavBlob(mono, rate);
    } finally { ctx.close(); }
  }
  function wavBlob(samples, rate) {
    const v = new DataView(new ArrayBuffer(44 + samples.length * 2));
    const str = (o, s) => { for (let i = 0; i < s.length; i++) v.setUint8(o + i, s.charCodeAt(i)); };
    str(0, "RIFF"); v.setUint32(4, 36 + samples.length * 2, true); str(8, "WAVEfmt "); v.setUint32(16, 16, true);
    v.setUint16(20, 1, true); v.setUint16(22, 1, true); v.setUint32(24, rate, true); v.setUint32(28, rate * 2, true);
    v.setUint16(32, 2, true); v.setUint16(34, 16, true); str(36, "data"); v.setUint32(40, samples.length * 2, true);
    for (let i = 0; i < samples.length; i++) v.setInt16(44 + i * 2, Math.max(-1, Math.min(1, samples[i])) * 32767, true);
    return new Blob([v.buffer], {type: "audio/wav"});
  }
  window.vaniWav = {toWav, wavBlob};   // the dictation widget reuses them
  let rec = null;
  async function record(btn) {
    if (rec) { rec.stop(); return; }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({audio: true});
      const chunks = [];
      rec = new MediaRecorder(stream);
      rec.ondataavailable = (e) => chunks.push(e.data);
      rec.onstop = async () => {
        stream.getTracks().forEach((t) => t.stop());
        const blob = new Blob(chunks, {type: rec.mimeType || "audio/webm"});
        rec = null;
        btn.textContent = "Record"; btn.setAttribute("aria-pressed", "false");
        // the browser records WebM/Opus, which the speech engines do not read: decoded here and sent as a WAV
        const wav = await toWav(blob).catch(() => blob);
        recorded = await fileUrl(wav);
        const p = el("vn-c-play"); p.src = URL.createObjectURL(wav); p.hidden = false;
      };
      rec.start();
      btn.textContent = "Stop"; btn.setAttribute("aria-pressed", "true");
    } catch (e) { fail(new Error("The microphone could not be opened (it needs https:// or this PC's own address): " + e.message)); }
  }

  // ------------------------------------------------------------------ the library and the engines
  async function play(url, btn) {
    try {
      const r = await fetch(url, {headers: headers()});
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      const a = new Audio(URL.createObjectURL(await r.blob()));
      a.play();
    } catch (e) { fail(e); }
  }
  function renderVoices() {
    const all = state.voices.concat(state.presets);
    el("vn-voices").innerHTML = all.length ? all.map((v) => `<div class="st-card vn-voice">
        <div class="vn-voice__top"><b>${esc(v.name)}</b><span class="ws-tag">${esc(v.kind)}</span>${badge(v.licence)}</div>
        <div class="muted small">${esc(v.engine || "any engine")}${v.language ? " · " + esc(v.language) : ""}${v.rights ? " · " + esc(v.rights) + " use" : ""}</div>
        ${v.description ? `<div class="small">${esc(v.description)}</div>` : ""}${v.transcript ? `<div class="small muted">“${esc(v.transcript)}”</div>` : ""}
        ${v.kind === "preset" ? "" : `<div class="ws-art__actions"><button type="button" class="st-btn st-btn--secondary" data-vn-play="${esc(v.id)}">Play</button>
          <button type="button" class="st-btn st-btn--secondary" data-vn-del="${esc(v.id)}">Delete</button>
          <code class="small">${esc(v.id)}</code></div>`}</div>`).join("") : `<p class="muted small">No voices yet.</p>`;
    for (const b of el("vn-voices").querySelectorAll("[data-vn-play]")) b.onclick = () => play(`/api/vani/voices/${b.dataset.vnPlay}/audio`, b);
    for (const b of el("vn-voices").querySelectorAll("[data-vn-del]")) b.onclick = async () => {
      if (!confirm("Delete this voice from the library? Its clip is removed too.")) return;
      try { await api(`/api/vani/voices/${b.dataset.vnDel}`, {method: "DELETE"}); await load(); } catch (e) { fail(e); }
    };
  }
  function renderEngines() {
    el("vn-engines").innerHTML = `<div class="table-wrap"><table class="st-table"><thead><tr><th>Engine</th><th>Does</th><th>Licence</th><th>Languages</th><th></th></tr></thead><tbody>
      ${state.engines.map((e) => `<tr><td><b>${esc(e.display_name || e.name)}</b><br><code class="small">${esc(e.name)}</code></td>
        <td class="small">${e.task === "stt" ? "speech to text" : ["speech", e.clones ? "clones" : "", e.designs ? "designs" : ""].filter(Boolean).join(", ")}</td>
        <td>${badge(e.licence)}<div class="small muted">${esc(e.licence.name)}</div>${e.private ? `<span class="ws-tag ws-tag--private">private</span>` : ""}</td>
        <td class="small">${Array.isArray(e.languages) ? esc(e.languages.map((l) => l.code).join(" ")) : "en"}</td>
        <td class="small">${e.downloaded ? "downloaded" : "not downloaded"}</td></tr>`).join("")}</tbody></table></div>`;
  }

  async function load() {
    try {
      const v = await api("/api/vani");
      state = v;
      el("vn-consent-text").textContent = v.consent || "Only clone voices you have permission to use.";
      for (const k of ["speak", "clone", "design", "dub", "audiobook", "batch", "watch"]) common(k);
      const stt = state.engines.filter((e) => e.task === "stt" && e.downloaded);
      el("vn-x-model").innerHTML = stt.map((e) => `<option value="${esc(e.name)}"${e.name === "whisper-base" ? " selected" : ""}>${esc(e.display_name || e.name)}</option>`).join("");
      loadWatch();
      renderVoices();
      renderEngines();
      fail(v.available === false ? new Error("The media engine is not built on this server: Vani needs it") : null);
    } catch (e) { fail(e); }
  }

  // ------------------------------------------------------------------ the jobs column
  const fmt = (t) => t ? new Date(t * 1000).toLocaleTimeString([], {hour: "2-digit", minute: "2-digit"}) : "";
  async function fileOf(j) {
    if (blobs.has(j.id)) return blobs.get(j.id);
    const r = await fetch(j.url, {headers: headers()});
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    const b = await r.blob();
    const u = {url: URL.createObjectURL(b), text: (j.mime || "").startsWith("audio/") ? null : await b.text()};
    blobs.set(j.id, u);
    return u;
  }
  async function refreshJobs() {
    if (!on) return;
    let list = [];
    try { list = (await api("/api/vani/jobs")).jobs || []; } catch (e) { return; }
    const running = list.filter((j) => j.state === "queued" || j.state === "running").length;
    el("vn-jobs-sum").textContent = list.length ? `${running} running or waiting, ${list.length} in all` : "";
    const box = el("vn-jobs");
    // drawn again only when something changed (a player that is playing is not replaced under the listener)
    const sig = JSON.stringify(list.map((j) => [j.id, j.state, j.position, j.meta && j.meta.now, j.meta && j.meta.part]));
    if (sig === lastSig) return;
    lastSig = sig;
    if (!list.length) { box.innerHTML = `<p class="muted small">No Vani jobs yet.</p>`; return; }
    box.innerHTML = list.map((j) => {
      const st = j.state === "error" ? "failed" : j.state;
      const m = j.meta || {};
      const now = m.now && st !== "done" ? `${esc(m.now)}${m.part ? ` ${m.part} of ${m.parts}` : ""}` : "";
      const voice = m.voice && m.voice.id ? `<div class="small">voice saved: <b>${esc(m.voice.name)}</b> <code>${esc(m.voice.id)}</code></div>` : "";
      const ch = Array.isArray(m.chapters) ? `<details><summary>${m.chapters.length} chapters</summary><dl>${m.chapters.map((c) => `<dt>${c.start_s}s</dt><dd>${esc(c.title)}</dd>`).join("")}</dl></details>` : "";
      return `<div class="ws-job" data-state="${esc(st)}" data-id="${esc(j.id)}">
        <div class="ws-job__top"><span class="ws-job__kind">${esc((j.prompt || "").split(":")[0])}</span><span class="ws-job__id">${esc(j.id)}</span>
          <span class="ws-job__time">${fmt(j.created)}</span></div>
        <div class="ws-job__name"><span>${esc((j.prompt || "").split(": ").slice(1).join(": "))}</span><span class="muted">${esc(j.model)}</span></div>
        ${now ? `<div class="ws-job__line">${now}${j.position ? ` · place ${j.position}` : ""}</div>` : ""}
        ${j.error ? `<div class="ws-job__err">${esc(j.error)}</div>` : ""}
        ${m.licence ? `<div>${badge(m.licence)}</div>` : ""}${voice}${ch}
        ${st === "done" ? `<div class="vn-job__file" data-file="${esc(j.id)}"></div>` : ""}</div>`;
    }).join("");
    for (const j of list.filter((x) => x.state === "done")) {
      const slot = box.querySelector(`[data-file="${CSS.escape(j.id)}"]`);
      fileOf(j).then((f) => {
        const ext = (j.mime || "").startsWith("audio/") ? "wav" : j.mime === "application/x-subrip" ? "srt" : j.mime === "text/vtt" ? "vtt" : j.mime === "application/json" ? "json" : "txt";
        slot.innerHTML = (f.text == null ? `<audio controls preload="none" src="${f.url}"></audio>` : `<pre class="vn-text">${esc(f.text.slice(0, 4000))}</pre>`)
          + `<div class="ws-job__actions"><a class="st-btn st-btn--secondary" href="${f.url}" download="${esc(j.id)}.${ext}">Save</a>
             ${f.text != null ? `<button type="button" class="st-btn st-btn--secondary" data-copy>Copy</button>` : ""}</div>`;
        const c = slot.querySelector("[data-copy]");
        if (c) c.onclick = () => copyText(f.text);
        if (j.meta && j.meta.voice && !state.voices.some((v) => v.id === j.meta.voice.id)) load();
      }).catch(() => {});
    }
  }

  // ------------------------------------------------------------------ dictation: push to talk, live Whisper over the live channel
  const ptt = {rec: null, chunks: [], timer: null, busy: false, stream: null};
  async function hear(final) {
    if (ptt.busy && !final) return;
    if (!ptt.chunks.length) return;
    ptt.busy = true;
    try {
      const wav = await window.vaniWav.toWav(new Blob(ptt.chunks, {type: ptt.chunks[0].type || "audio/webm"}));
      const body = {file: await fileUrl(wav), response_format: "json", model: el("vn-x-model").value || undefined};
      const lang = el("vn-x-lang").value.trim();
      if (lang && lang !== "auto") body.language = lang;
      // over the live connection (wss:// on HTTPS) when it is up, else HTTP (app.js's api())
      const r = await window.api("/v1/audio/transcriptions", {method: "POST", headers: headers(true), body: JSON.stringify(body)});
      const j = await r.json();
      if (!r.ok) throw new Error((j.error && j.error.message) || `HTTP ${r.status}`);
      el("vn-x-text").value = (j.text || "").trim();
      el("vn-x-state").textContent = final ? "Done." : "Listening…";
    } catch (e) { el("vn-x-state").textContent = String(e.message || e); }
    finally { ptt.busy = false; }
  }
  async function pttStart() {
    if (ptt.rec) return;
    try {
      ptt.stream = await navigator.mediaDevices.getUserMedia({audio: true});
      ptt.chunks = [];
      ptt.rec = new MediaRecorder(ptt.stream);
      ptt.rec.ondataavailable = (e) => { if (e.data.size) ptt.chunks.push(e.data); };
      ptt.rec.start(500);
      el("vn-x-btn").setAttribute("aria-pressed", "true");
      el("vn-x-btn").classList.add("rec-on");
      el("vn-x-state").textContent = "Listening…";
      ptt.timer = setInterval(() => hear(false), 2500);
      showPttBadge(true);
    } catch (e) { el("vn-x-state").textContent = "The microphone could not be opened (it needs https:// or this PC's own address): " + e.message; }
  }
  async function pttStop() {
    if (!ptt.rec) return;
    clearInterval(ptt.timer);
    const rec = ptt.rec;
    ptt.rec = null;
    await new Promise((ok) => { rec.onstop = ok; rec.stop(); });
    ptt.stream.getTracks().forEach((t) => t.stop());
    el("vn-x-btn").setAttribute("aria-pressed", "false");
    el("vn-x-btn").classList.remove("rec-on");
    showPttBadge(false);
    el("vn-x-state").textContent = "Writing it down…";
    while (ptt.busy) await new Promise((r) => setTimeout(r, 100));
    await hear(true);
    deliver(el("vn-x-to").value);
  }
  function deliver(to) {
    const t = el("vn-x-text").value.trim();
    if (!t) return;
    if (to === "copy") { copyText(t); return; }
    if (to === "chat") {
      const box = document.getElementById("input");
      if (box) { box.value = box.value ? `${box.value.trimEnd()} ${t}` : t; box.dispatchEvent(new Event("input")); }
      toast("success", "In the chat box", t.slice(0, 80));
    }
  }
  function showPttBadge(on) {
    let b = el("vn-ptt-badge");
    if (!b) {
      b = document.createElement("div");
      b.id = "vn-ptt-badge"; b.className = "vn-ptt-badge"; b.setAttribute("role", "status");
      b.textContent = "Listening… let go to finish";
      document.body.appendChild(b);
    }
    b.hidden = !on;
  }

  // ------------------------------------------------------------------ batch and watch folders
  async function goBatch(btn) {
    fail(null);
    btn.disabled = true;
    try {
      const texts = [];
      for (const f of el("vn-b-files").files) texts.push(await fileText(f));
      for (const t of el("vn-b-text").value.split(/\n-{3,}\n/)) if (t.trim()) texts.push(t.trim());
      if (!texts.length) throw new Error("Pick files or type the texts");
      const j = await api("/api/vani/batch", {method: "POST", body: JSON.stringify({texts, ...commonValues("batch")})});
      el("vn-b-out").innerHTML = j.items.map((x, i) => x.ok ? `${i + 1}. queued <code>${esc(x.job.id)}</code>` : `${i + 1}. <span class="vn-warn">${esc(x.error)}</span>`).join("<br>");
      toast("success", `${j.queued} of ${j.items.length} queued`, "They run one after another.");
      refreshJobs();
    } catch (e) { fail(e); }
    finally { btn.disabled = false; }
  }
  async function loadWatch() {
    try {
      const w = await api("/api/vani/watch");
      el("vn-w-allowed").textContent = w.allowed && w.allowed.length ? `Allowed folders: ${w.allowed.join(", ")}` : "This server has no Workshop folders: watch folders need one.";
      const files = w.files || {};
      el("vn-w-list").innerHTML = (w.watches || []).map((x) => {
        const mine = Object.entries(files).filter(([p]) => p.startsWith(x.folder + "/"));
        return `<div class="st-card vn-voice"><div class="vn-voice__top"><b>${esc(x.folder)}</b><span class="ws-tag">${esc(x.voice || "default voice")}</span>
          ${x.engine ? `<span class="ws-tag">${esc(x.engine)}</span>` : ""}</div>
          <div class="muted small">audio to ${esc(x.out)}</div>
          ${mine.length ? `<details><summary class="small">${mine.length} file(s)</summary><div class="small">${mine.map(([p, f]) =>
            `${esc(p.split("/").pop())}: ${esc(f.state)}${f.error ? ` (${esc(f.error)})` : ""}`).join("<br>")}</div></details>` : `<div class="muted small">No files yet.</div>`}
          <div class="ws-art__actions"><button type="button" class="st-btn st-btn--secondary" data-vn-unwatch="${esc(x.id)}">Stop watching</button></div></div>`;
      }).join("");
      for (const b of el("vn-w-list").querySelectorAll("[data-vn-unwatch]")) b.onclick = async () => {
        try { await api(`/api/vani/watch/${b.dataset.vnUnwatch}`, {method: "DELETE"}); loadWatch(); } catch (e) { fail(e); }
      };
    } catch (e) { el("vn-w-allowed").textContent = String(e.message || e); }
  }
  async function addWatch(btn) {
    fail(null);
    btn.disabled = true;
    try {
      const body = {folder: el("vn-w-folder").value.trim(), ...commonValues("watch")};
      if (el("vn-w-out").value.trim()) body.out = el("vn-w-out").value.trim();
      await api("/api/vani/watch", {method: "POST", body: JSON.stringify(body)});
      toast("success", "Watching", body.folder);
      loadWatch();
    } catch (e) { fail(e); }
    finally { btn.disabled = false; }
  }

  function step(name) {
    for (const b of el("vn-steps").querySelectorAll("[data-vn-step]")) b.setAttribute("aria-selected", String(b.dataset.vnStep === name));
    for (const p of document.querySelectorAll("[data-vn-panel]")) p.hidden = p.dataset.vnPanel !== name;
    store.set("strata.vani.step", name);
  }

  function wire() {
    if (wired) return;
    wired = true;
    for (const b of el("vn-steps").querySelectorAll("[data-vn-step]")) b.onclick = () => step(b.dataset.vnStep);
    for (const b of document.querySelectorAll("[data-vn-go]")) b.onclick = () => go(b.dataset.vnGo, b);
    el("vn-c-rec").onclick = () => record(el("vn-c-rec"));
    const x = el("vn-x-btn");
    x.addEventListener("pointerdown", (e) => { e.preventDefault(); pttStart(); });
    for (const ev of ["pointerup", "pointerleave", "pointercancel"]) x.addEventListener(ev, () => pttStop());
    x.addEventListener("keydown", (e) => { if ((e.key === " " || e.key === "Enter") && !e.repeat) { e.preventDefault(); pttStart(); } });
    x.addEventListener("keyup", (e) => { if (e.key === " " || e.key === "Enter") pttStop(); });
    el("vn-x-copy").onclick = () => deliver("copy");
    el("vn-x-chat").onclick = () => deliver("chat");
    el("vn-b-go").onclick = () => goBatch(el("vn-b-go"));
    el("vn-w-add").onclick = () => addWatch(el("vn-w-add"));
    el("vn-c-file").onchange = () => { recorded = null; const f = el("vn-c-file").files[0]; if (f) { const p = el("vn-c-play"); p.src = URL.createObjectURL(f); p.hidden = false; } };
    if (!el("vn-langs")) {
      const dl = document.createElement("datalist");
      dl.id = "vn-langs";
      dl.innerHTML = ["en", "hi", "ml", "ta", "te", "bn", "mr", "gu", "kn", "pa", "or", "as", "es", "fr", "de"].map((c) => `<option value="${c}">`).join("");
      document.body.appendChild(dl);
    }
    step(store.get("strata.vani.step", "speak"));
  }

  // push to talk anywhere in the app: hold Alt+Space (the Vani tab's settings: model, language, where the text goes)
  document.addEventListener("keydown", (e) => {
    if (e.altKey && e.code === "Space" && !e.repeat) { e.preventDefault(); wire(); if (!state.engines.length) load(); pttStart(); }
  });
  document.addEventListener("keyup", (e) => { if (e.code === "Space" || e.key === "Alt") pttStop(); });

  window.vaniTab = (visible) => {
    on = visible;
    clearInterval(timer);
    if (!visible) return;
    wire();
    load();
    refreshJobs();
    timer = setInterval(refreshJobs, 2500);
  };
  const start = () => { if (!el("view-vani").hidden) window.vaniTab(true); };   // opened straight on #vani
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start); else start();
})();
