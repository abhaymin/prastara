// The Skills tab: the skills the server attaches to chats and agents (read each one), the writing lint, the design
// audit, the diagram renderer, the polite fetch, last-30-days research, the content workflow and how to connect an MCP
// client (the server's skills_api.rs). Its own scope: only skillsTab is shared.
(() => {
  const el = (id) => document.getElementById(id);
  const esc = (s) => String(s == null ? "" : s).replace(/[&<>"]/g, (c) => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}[c]));
  const store = {get: (k, d) => { try { return localStorage.getItem(k) ?? d; } catch (e) { return d; } },
                 set: (k, v) => { try { localStorage.setItem(k, v); } catch (e) { /* storage off */ } }};
  let info = null, pane = store.get("am2-skills-pane", "skills"), wired = false;

  async function api(path, opts = {}) {
    const r = await fetch(path, {...opts, headers: headers(Boolean(opts.body))});
    const ct = r.headers.get("content-type") || "";
    const j = ct.includes("json") ? await r.json().catch(() => ({})) : {text: await r.text()};
    if (!r.ok) throw new Error((j.error && j.error.message) || `HTTP ${r.status}`);
    return j;
  }
  const call = (name, args) => api("/api/skills/call", {method: "POST", body: JSON.stringify({name, args})});
  window.skillsCall = call; // the workflow panel (skills-workflow code below) and the console use it

  function showPane(p) {
    pane = p;
    store.set("am2-skills-pane", p);
    for (const b of document.querySelectorAll(".sk-tabs .st-tab")) b.setAttribute("aria-selected", String(b.dataset.sk === p));
    for (const d of document.querySelectorAll("#view-skills .sk-pane")) d.hidden = d.dataset.pane !== p;
    if (p === "workflow" && window.skillsWorkflow) window.skillsWorkflow();
  }

  async function load() {
    try { info = await api("/api/skills"); } catch (e) { el("sk-list").innerHTML = `<p class="msg-warn small">${esc(e.message)}</p>`; return; }
    el("sk-list").innerHTML = info.skills.map((s) => `<button type="button" class="sk-item" role="listitem" data-name="${esc(s.name)}">
      <b>${esc(s.name)}</b><small>${esc(s.summary)}</small><small>${esc(s.licence)} &middot; ${esc(s.source)}</small></button>`).join("");
    for (const b of el("sk-list").querySelectorAll(".sk-item")) b.onclick = () => openSkill(b.dataset.name);
    const types = info.diagram_types || [];
    el("sk-dg-type").innerHTML = types.map((t) => `<option value="${esc(t.type)}">${esc(t.type)}</option>`).join("");
    const keep = store.get("am2-skills-dg", "process");
    el("sk-dg-type").value = types.some((t) => t.type === keep) ? keep : (types[0] || {}).type;
    pickType(false);
    const yt = (info.keys || {}).youtube_key || {};
    el("sk-r-keys").textContent = yt.configured ? (yt.readable ? "YouTube's API key is set." : "The YouTube key is configured but cannot be read (see the server log).")
      : "No YouTube API key: YouTube is searched through the web. Set skills.youtube_key in the run config (\"env:NAME\" or \"file:PATH\").";
    const base = location.origin;
    el("sk-mcp").textContent = `MCP address (Streamable HTTP):\n  ${base}/v1/mcp/skills\n\nClaude Code:\n  claude mcp add --transport http am2strata-skills ${base}/v1/mcp/skills \\\n    --header "Authorization: Bearer <your Prastara key>"\n\nThe skills come as MCP prompts (prompts/list, prompts/get) and the tools as\ntools: ${info.tools.map((t) => t.name).join(", ")}.\n\nIn a chat request: "strata_skills": "humanizer" (a name or a list), or true to pick by topic.\n\nCLI:\n  am2strata-run skills list\n  am2strata-run skills lint draft.md\n  am2strata-run skills audit page.html\n  am2strata-run skills diagram spec.json --out flow.html\n  am2strata-run fetch https://example.com --format markdown --selector "main h2"\n  am2strata-run research "local LLM servers" --days 30`;
    if (window.skillsWorkflowInfo) window.skillsWorkflowInfo(info);
  }

  async function openSkill(name, part) {
    for (const b of el("sk-list").querySelectorAll(".sk-item")) b.setAttribute("aria-current", String(b.dataset.name === name));
    try {
      const s = await api(`/api/skills/${encodeURIComponent(name)}${part ? `?part=${encodeURIComponent(part)}` : ""}`);
      el("sk-name").textContent = s.title;
      el("sk-meta").textContent = `${s.licence}, from ${s.source}`;
      el("sk-text").textContent = s.text;
      const sel = el("sk-part");
      sel.hidden = !s.parts.length;
      sel.innerHTML = `<option value="">main</option>` + s.parts.map((p) => `<option ${p === part ? "selected" : ""}>${esc(p)}</option>`).join("");
      sel.onchange = () => openSkill(name, sel.value);
    } catch (e) { el("sk-text").textContent = "✗ " + e.message; }
  }

  function findings(list, kind) {
    if (!list.length) return `<p class="small">Nothing found.</p>`;
    return list.map((f) => kind === "lint"
      ? `<div class="sk-finding ${f.weak ? "" : "sk-finding--warning"}"><b>§${f.pattern} ${esc(f.name)}</b> <span class="sk-sev">×${f.count}${f.weak ? ", weak alone" : ""}</span>
         <ul>${f.examples.map((x) => `<li class="small">${esc(x.text)}</li>`).join("")}</ul></div>`
      : `<div class="sk-finding sk-finding--${esc(f.severity)}"><b>${esc(f.name)}</b> <span class="sk-sev">${esc(f.severity)} · ${esc(f.id)}</span>
         <div class="small">${esc(f.detail)}</div><div class="small muted">${esc(f.description)}</div></div>`).join("");
  }

  async function lint() {
    const text = el("sk-lint-in").value;
    if (!text.trim()) return;
    try {
      const r = await call("humanize_lint", {text});
      const d = r.data || {};
      el("sk-lint-score").textContent = `${d.score}/100 over ${d.words} words: ${d.verdict}`;
      el("sk-lint-out").innerHTML = findings(d.tells || [], "lint");
    } catch (e) { el("sk-lint-score").textContent = "✗ " + e.message; }
  }

  async function audit() {
    const source = el("sk-audit-in").value;
    if (!source.trim()) return;
    try {
      const r = await call("design_audit", {source});
      const d = r.data || {};
      el("sk-audit-score").textContent = `${d.score}/100: ${d.count} findings (${d.errors} floor errors, ${d.warnings} warnings)`;
      el("sk-audit-out").innerHTML = findings(d.findings || [], "audit") + `<p class="muted small">${esc(d.note)}</p>`;
    } catch (e) { el("sk-audit-score").textContent = "✗ " + e.message; }
  }

  function pickType(fromUser) {
    const t = (info.diagram_types || []).find((x) => x.type === el("sk-dg-type").value);
    if (!t) return;
    store.set("am2-skills-dg", t.type);
    el("sk-dg-about").textContent = t.description;
    if (fromUser || !el("sk-dg-spec").value.trim()) el("sk-dg-spec").value = JSON.stringify(t.example, null, 2);
  }

  async function diagram() {
    let spec;
    try { spec = JSON.parse(el("sk-dg-spec").value); } catch (e) { el("sk-dg-msg").textContent = "✗ the spec is not JSON: " + e.message; return; }
    try {
      const r = await call("render_diagram", {spec});
      if (!r.ok) { el("sk-dg-msg").textContent = r.text; return; }
      const url = r.data.url;
      const h = await fetch(url, {headers: headers(false)});
      el("sk-dg-frame").srcdoc = await h.text();
      el("sk-dg-msg").textContent = `${r.data.file} (${r.data.bytes} bytes)`;
      const a = el("sk-dg-open");
      a.hidden = false;
      a.onclick = async (ev) => { ev.preventDefault(); const b = new Blob([el("sk-dg-frame").srcdoc], {type: "text/html"}); window.open(URL.createObjectURL(b), "_blank", "noopener"); };
    } catch (e) { el("sk-dg-msg").textContent = "✗ " + e.message; }
  }

  async function doFetch() {
    const url = el("sk-f-url").value.trim();
    if (!url) return;
    el("sk-f-msg").textContent = "fetching …";
    const args = {url, format: el("sk-f-format").value, adaptive: el("sk-f-adaptive").checked};
    if (el("sk-f-sel").value.trim()) args.selector = el("sk-f-sel").value.trim();
    try {
      const r = await api("/api/web/fetch", {method: "POST", body: JSON.stringify(args)});
      el("sk-f-msg").textContent = r.ok ? `${r.chars} characters in ${r.ms} ms${r.truncated ? " (cut)" : ""}` : "";
      el("sk-f-out").textContent = r.text;
    } catch (e) { el("sk-f-msg").textContent = "✗ " + e.message; }
  }

  async function research() {
    const topic = el("sk-r-topic").value.trim();
    if (!topic) return;
    el("sk-r-out").innerHTML = `<p class="muted small">Searching politely; this takes a little while …</p>`;
    try {
      const r = await call("research_last30days", {topic, days: Number(el("sk-r-days").value) || 30});
      if (!r.ok) { el("sk-r-out").innerHTML = `<p class="msg-warn small">${esc(r.text)}</p>`; return; }
      const d = r.data;
      const item = (i) => `<li><span class="mono small">${esc(i.date || "undated")}</span> · <span class="small">${esc(i.source)}</span>
        <div><a href="${esc(i.url)}" target="_blank" rel="noopener noreferrer">${esc(i.title || i.url)}</a></div>
        <div class="small muted">${esc((i.snippet || "").slice(0, 240))}</div></li>`;
      el("sk-r-out").innerHTML = `<p class="small">${esc(d.from)} to ${esc(d.to)}: ${d.items.length} dated items, ${d.undated.length} to check.</p>
        <ul class="sk-items">${d.items.map(item).join("")}</ul>
        ${d.undated.length ? `<h4>Undated (check the date on the page)</h4><ul class="sk-items">${d.undated.map(item).join("")}</ul>` : ""}
        ${d.skipped.length ? `<h4>Not used</h4><ul class="small">${d.skipped.map((s) => `<li>${esc(s.source)}: ${esc(s.why)}</li>`).join("")}</ul>` : ""}`;
    } catch (e) { el("sk-r-out").innerHTML = `<p class="msg-warn small">${esc(e.message)}</p>`; }
  }

  function wire() {
    if (wired) return;
    wired = true;
    for (const b of document.querySelectorAll(".sk-tabs .st-tab")) b.onclick = () => showPane(b.dataset.sk);
    el("sk-lint-run").onclick = lint;
    el("sk-audit-run").onclick = audit;
    el("sk-dg-type").onchange = () => pickType(true);
    el("sk-dg-run").onclick = diagram;
    el("sk-f-run").onclick = doFetch;
    el("sk-f-url").onkeydown = (e) => { if (e.key === "Enter") doFetch(); };
    el("sk-r-run").onclick = research;
    el("sk-r-topic").onkeydown = (e) => { if (e.key === "Enter") research(); };
  }

  window.skillsTab = (visible) => {
    if (!visible) return;
    wire();
    showPane(pane);
    if (!info) load();
  };
  const start = () => { wire(); if (!el("view-skills").hidden) window.skillsTab(true); };
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start); else start();
})();
