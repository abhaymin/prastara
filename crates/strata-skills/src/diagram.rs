//! The diagram renderer: a small JSON spec in, one self-contained HTML file with inline SVG out, in the editorial
//! style of the diagram-design skill (github.com/cathrynlavery/diagram-design, MIT: its token roles and default skin,
//! skills/diagram-design/style-guide.md). The layouts and the code are Prastara's own. Colours are CSS variables, so
//! the file follows the viewer's light or dark theme (or a fixed one with "theme").

use serde_json::{json, Value};
use std::collections::HashMap;
use std::fmt::Write as _;

pub const TYPES: &[(&str, &str, &str)] = &[
    ("flowchart", "Boxes and arrows, ranked left to right; decisions as diamonds",
     r#"{"type":"flowchart","title":"Sign-in","nodes":[{"id":"a","label":"Open app","kind":"start"},{"id":"b","label":"Has session?","kind":"decision"},{"id":"c","label":"Home","focal":true},{"id":"d","label":"Sign in"}],"edges":[{"from":"a","to":"b"},{"from":"b","to":"c","label":"yes"},{"from":"b","to":"d","label":"no"},{"from":"d","to":"c"}]}"#),
    ("process", "A numbered sequence of stages in one row", r#"{"type":"process","title":"Release","steps":[{"label":"Branch"},{"label":"Test","detail":"CPU suite"},{"label":"Tag","focal":true},{"label":"Ship"}]}"#),
    ("steps", "Numbered steps stacked down the page, each with a line of detail", r#"{"type":"steps","title":"Set up","steps":[{"label":"Install","detail":"cargo build"},{"label":"Configure","detail":"edit the run config"},{"label":"Run"}]}"#),
    ("timeline", "Dated events along a line", r#"{"type":"timeline","title":"2026","events":[{"date":"Jan","label":"v0.1"},{"date":"Jun","label":"v0.2","focal":true},{"date":"Nov","label":"v0.3"}]}"#),
    ("layers", "A layer stack, top to bottom", r#"{"type":"layers","title":"Stack","layers":[{"label":"Web app"},{"label":"Server","detail":"axum","focal":true},{"label":"Engine"},{"label":"GPU"}]}"#),
    ("tree", "A hierarchy from one root", r#"{"type":"tree","title":"Repo","root":{"label":"crates","children":[{"label":"am2strata"},{"label":"strata-skills","focal":true},{"label":"strata-engine"}]}}"#),
    ("org-chart", "A tree drawn as an organisation chart (same spec as tree)", r#"{"type":"org-chart","root":{"label":"Owner","children":[{"label":"Producer"},{"label":"Reviewer"}]}}"#),
    ("quadrant", "Two axes, four named quadrants and placed points (x and y from 0 to 1)",
     r#"{"type":"quadrant","title":"Effort vs value","x_axis":["low effort","high effort"],"y_axis":["low value","high value"],"quadrants":["Quick wins","Big bets","Fill-ins","Money pits"],"points":[{"label":"Lint","x":0.2,"y":0.8,"focal":true},{"label":"Port","x":0.8,"y":0.7}]}"#),
    ("pyramid", "Levels from a narrow top to a wide base", r#"{"type":"pyramid","title":"Tests","levels":[{"label":"End to end"},{"label":"Integration"},{"label":"Unit","focal":true}]}"#),
    ("funnel", "Levels narrowing downwards, with values", r#"{"type":"funnel","title":"Viewers","levels":[{"label":"Impressions","value":"10,000"},{"label":"Views","value":"1,200"},{"label":"Subscribers","value":"40","focal":true}]}"#),
    ("venn", "Two or three overlapping sets", r#"{"type":"venn","title":"Fit","sets":[{"label":"Fast"},{"label":"Local"},{"label":"Open"}],"overlap":"Prastara"}"#),
    ("swimlane", "Lanes of steps, with arrows across them", r#"{"type":"swimlane","title":"Publish","lanes":[{"label":"Producer","steps":[{"id":"a","label":"Render"},{"id":"c","label":"Upload private"}]},{"label":"Owner","steps":[{"id":"b","label":"Approve","focal":true}]}],"edges":[{"from":"a","to":"b"},{"from":"b","to":"c"}]}"#),
    ("sequence", "Actors and the messages between them, in order", r#"{"type":"sequence","title":"Fetch","actors":["Model","Server","Site"],"messages":[{"from":"Model","to":"Server","label":"fetch_url"},{"from":"Server","to":"Site","label":"robots.txt"},{"from":"Site","to":"Server","label":"200"}]}"#),
    ("bar", "Horizontal bars with values", r#"{"type":"bar","title":"Build time (min)","unit":"min","bars":[{"label":"Before","value":9},{"label":"After","value":4,"focal":true}]}"#),
    ("kanban", "Columns of cards", r#"{"type":"kanban","title":"Board","columns":[{"label":"To do","cards":["Lint"]},{"label":"Doing","cards":["Fetch","Audit"]},{"label":"Done","cards":["Skills"]}]}"#),
];

const CSS: &str = r#"
:root{--paper:#f5f5f5;--paper-2:#ececec;--ink:#2d3142;--ink-strong:#111111;--muted:#4f5d75;--soft:#5a6580;--rule:rgba(45,49,66,.12);--rule-solid:#bfc0c0;--accent:#bf4520;--accent-tint:rgba(191,69,32,.08);--link:#2e5aa8;
--serif:"Iowan Old Style","Palatino Linotype",Palatino,Georgia,serif;--sans:system-ui,-apple-system,"Segoe UI",sans-serif;--mono:ui-monospace,"SFMono-Regular",Menlo,Consolas,monospace}
@media (prefers-color-scheme:dark){:root:not([data-theme=light]){--paper:#2d3142;--paper-2:#393e53;--ink:#f5f5f5;--muted:#bfc0c0;--soft:#949eb2;--rule:rgba(245,245,245,.12);--rule-solid:rgba(191,192,192,.25);--accent:#f08a59;--accent-tint:rgba(240,138,89,.10);--link:#739fdf}}
:root[data-theme=dark]{--paper:#2d3142;--paper-2:#393e53;--ink:#f5f5f5;--muted:#bfc0c0;--soft:#949eb2;--rule:rgba(245,245,245,.12);--rule-solid:rgba(191,192,192,.25);--accent:#f08a59;--accent-tint:rgba(240,138,89,.10);--link:#739fdf}
html,body{margin:0;background:var(--paper);color:var(--ink);overflow-x:clip}
main{max-width:1100px;margin:0 auto;padding:40px 24px}
h1{font-family:var(--serif);font-weight:500;font-size:28px;margin:0 0 6px}
.sub{font-family:var(--sans);color:var(--soft);font-size:15px;margin:0 0 24px}
figure{margin:0;background:var(--paper);border-top:1px solid var(--rule-solid);padding-top:20px}
svg{display:block;width:100%;height:auto}
.box{fill:var(--paper);stroke:var(--ink);stroke-width:1.2}
.box.focal{fill:var(--accent-tint);stroke:var(--accent);stroke-width:1.6}
.box.muted{fill:var(--paper-2);stroke:var(--rule-solid)}
.lane{fill:var(--paper-2);stroke:none}
.edge{stroke:var(--muted);stroke-width:1.2;fill:none}
.edge.focal{stroke:var(--accent)}
.axis{stroke:var(--rule-solid);stroke-width:1}
.hair{stroke:var(--rule);stroke-width:1}
.dot{fill:var(--ink)} .dot.focal{fill:var(--accent)}
.bar{fill:var(--muted)} .bar.focal{fill:var(--accent)}
.set{fill:var(--accent-tint);stroke:var(--ink);stroke-width:1.2;fill-opacity:.9}
.arrowhead{fill:var(--muted)}
text{font-family:var(--sans);fill:var(--ink);font-size:13px}
text.label{font-weight:500} text.small{font-size:11.5px;fill:var(--soft)} text.mono{font-family:var(--mono);font-size:11px;fill:var(--soft)}
text.title{font-family:var(--serif);font-size:15px} text.focal{fill:var(--accent)} text.edge-label{font-size:11.5px;fill:var(--muted)}
figcaption{font-family:var(--sans);font-size:12px;color:var(--soft);margin-top:14px}
"#;

fn esc(s: &str) -> String {
    s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;").replace('"', "&quot;")
}

fn s<'a>(v: &'a Value, k: &str) -> &'a str { v[k].as_str().unwrap_or("") }
fn focal(v: &Value) -> bool { v["focal"] == true }
fn fc(v: &Value) -> &'static str { if focal(v) { " focal" } else { "" } }

/// Label lines that fit `width` px at about 7 px a character.
fn wrap(text: &str, width: f64) -> Vec<String> {
    let max = ((width / 7.0).floor() as usize).max(4);
    let mut lines: Vec<String> = Vec::new();
    let mut cur = String::new();
    for w in text.split_whitespace() {
        if !cur.is_empty() && cur.chars().count() + 1 + w.chars().count() > max {
            lines.push(std::mem::take(&mut cur));
        }
        if !cur.is_empty() { cur.push(' '); }
        cur.push_str(w);
    }
    if !cur.is_empty() { lines.push(cur); }
    if lines.is_empty() { lines.push(String::new()); }
    lines
}

/// Centred multi-line text at (x, y) (y is the middle of the block).
fn text_block(out: &mut String, x: f64, y: f64, lines: &[String], class: &str) {
    let lh = 16.0;
    let top = y - (lines.len() as f64 - 1.0) * lh / 2.0;
    for (i, l) in lines.iter().enumerate() {
        let _ = write!(out, r#"<text x="{x:.1}" y="{:.1}" text-anchor="middle" dominant-baseline="middle" class="{class}">{}</text>"#, top + i as f64 * lh, esc(l));
    }
}

fn arrow_defs() -> &'static str {
    r#"<defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0 L10 5 L0 10 z" class="arrowhead"/></marker></defs>"#
}

fn items<'a>(spec: &'a Value, keys: &[&str]) -> Vec<&'a Value> {
    keys.iter().find_map(|k| spec[*k].as_array()).map(|a| a.iter().collect()).unwrap_or_default()
}

fn label_of(v: &Value) -> String {
    v.as_str().map(str::to_string).unwrap_or_else(|| s(v, "label").to_string())
}

// ----------------------------------------------------------------------------------------------------- layouts

fn flowchart(spec: &Value) -> Result<(String, f64, f64), String> {
    let nodes = items(spec, &["nodes"]);
    if nodes.is_empty() { return Err("flowchart: give nodes [{id, label}]".into()); }
    let ids: Vec<String> = nodes.iter().enumerate().map(|(i, n)| n["id"].as_str().map(str::to_string).unwrap_or_else(|| format!("n{i}"))).collect();
    let idx: HashMap<&str, usize> = ids.iter().enumerate().map(|(i, id)| (id.as_str(), i)).collect();
    let edges: Vec<(usize, usize, String, bool)> = items(spec, &["edges", "links"]).iter().filter_map(|e| {
        Some((*idx.get(s(e, "from"))?, *idx.get(s(e, "to"))?, s(e, "label").to_string(), focal(e)))
    }).collect();
    // ranks: longest path from a source, ignoring edges that close a cycle (DFS back edges)
    let n = nodes.len();
    let mut state = vec![0u8; n];
    let mut back = vec![false; edges.len()];
    fn dfs(u: usize, edges: &[(usize, usize, String, bool)], state: &mut [u8], back: &mut [bool]) {
        state[u] = 1;
        for (k, e) in edges.iter().enumerate() {
            if e.0 == u {
                if state[e.1] == 1 { back[k] = true; } else if state[e.1] == 0 { dfs(e.1, edges, state, back); }
            }
        }
        state[u] = 2;
    }
    for u in 0..n { if state[u] == 0 { dfs(u, &edges, &mut state, &mut back); } }
    let mut rank = vec![0usize; n];
    for _ in 0..n {
        for (k, e) in edges.iter().enumerate() {
            if !back[k] && rank[e.1] < rank[e.0] + 1 { rank[e.1] = rank[e.0] + 1; }
        }
    }
    let ranks = rank.iter().max().copied().unwrap_or(0) + 1;
    let mut cols: Vec<Vec<usize>> = vec![vec![]; ranks];
    for (i, r) in rank.iter().enumerate() { cols[*r].push(i); }
    let (bw, bh, gx, gy) = (150.0, 56.0, 70.0, 30.0);
    let tallest = cols.iter().map(Vec::len).max().unwrap_or(1) as f64;
    let h = tallest * bh + (tallest - 1.0) * gy + 40.0;
    let w = ranks as f64 * bw + (ranks as f64 - 1.0) * gx + 40.0;
    let mut pos = vec![(0.0, 0.0); n];
    for (c, col) in cols.iter().enumerate() {
        let colh = col.len() as f64 * bh + (col.len() as f64 - 1.0) * gy;
        for (j, i) in col.iter().enumerate() {
            pos[*i] = (20.0 + c as f64 * (bw + gx) + bw / 2.0, (h - colh) / 2.0 + j as f64 * (bh + gy) + bh / 2.0);
        }
    }
    let mut out = String::from(arrow_defs());
    for (k, (a, b, label, f)) in edges.iter().enumerate() {
        let (ax, ay) = pos[*a];
        let (bx, by) = pos[*b];
        let cls = if *f { "edge focal" } else { "edge" };
        if back[k] || bx <= ax {
            // a loop back: around the bottom
            let yb = ay.max(by) + bh / 2.0 + 18.0;
            let _ = write!(out, r#"<path class="{cls}" d="M{ax:.1} {:.1} V{yb:.1} H{bx:.1} V{:.1}" marker-end="url(#ah)"/>"#, ay + bh / 2.0, by + bh / 2.0);
        } else {
            let (sx, ex) = (ax + bw / 2.0, bx - bw / 2.0);
            let mx = (sx + ex) / 2.0;
            let _ = write!(out, r#"<path class="{cls}" d="M{sx:.1} {ay:.1} H{mx:.1} V{by:.1} H{ex:.1}" marker-end="url(#ah)"/>"#);
            if !label.is_empty() {
                let _ = write!(out, r#"<text x="{:.1}" y="{:.1}" class="edge-label">{}</text>"#, mx + 4.0, (ay + by) / 2.0 - 4.0, esc(label));
            }
        }
    }
    for (i, node) in nodes.iter().enumerate() {
        let (x, y) = pos[i];
        let kind = s(node, "kind");
        let cls = format!("box{}", fc(node));
        match kind {
            "decision" => { let _ = write!(out, r#"<polygon class="{cls}" points="{x:.1},{:.1} {:.1},{y:.1} {x:.1},{:.1} {:.1},{y:.1}"/>"#, y - bh / 2.0 - 6.0, x + bw / 2.0, y + bh / 2.0 + 6.0, x - bw / 2.0); }
            "start" | "end" => { let _ = write!(out, r#"<rect class="{cls}" x="{:.1}" y="{:.1}" width="{bw}" height="{bh}" rx="{}"/>"#, x - bw / 2.0, y - bh / 2.0, bh / 2.0); }
            _ => { let _ = write!(out, r#"<rect class="{cls}" x="{:.1}" y="{:.1}" width="{bw}" height="{bh}" rx="3"/>"#, x - bw / 2.0, y - bh / 2.0); }
        }
        text_block(&mut out, x, y, &wrap(&label_of(node), if kind == "decision" { bw - 40.0 } else { bw - 16.0 }), &format!("label{}", fc(node)));
    }
    Ok((out, w, h + if edges.iter().enumerate().any(|(k, e)| back[k] || pos[e.1].0 <= pos[e.0].0) { 30.0 } else { 0.0 }))
}

fn process(spec: &Value) -> Result<(String, f64, f64), String> {
    let steps = items(spec, &["steps", "stages", "items"]);
    if steps.is_empty() { return Err("process: give steps [{label, detail?}]".into()); }
    let (bw, bh, gap) = (150.0, 70.0, 40.0);
    let w = steps.len() as f64 * (bw + gap) - gap + 40.0;
    let h = bh + 80.0;
    let mut out = String::from(arrow_defs());
    for (i, st) in steps.iter().enumerate() {
        let x = 20.0 + i as f64 * (bw + gap);
        let _ = write!(out, r#"<text x="{:.1}" y="22" class="mono">{:02}</text>"#, x, i + 1);
        let _ = write!(out, r#"<rect class="box{}" x="{x:.1}" y="34" width="{bw}" height="{bh}" rx="3"/>"#, fc(st));
        text_block(&mut out, x + bw / 2.0, 34.0 + bh / 2.0, &wrap(&label_of(st), bw - 16.0), &format!("label{}", fc(st)));
        if !s(st, "detail").is_empty() {
            text_block(&mut out, x + bw / 2.0, 34.0 + bh + 22.0, &wrap(s(st, "detail"), bw), "small");
        }
        if i + 1 < steps.len() {
            let _ = write!(out, r#"<path class="edge" d="M{:.1} {:.1} H{:.1}" marker-end="url(#ah)"/>"#, x + bw + 4.0, 34.0 + bh / 2.0, x + bw + gap - 4.0);
        }
    }
    Ok((out, w, h))
}

fn steps(spec: &Value) -> Result<(String, f64, f64), String> {
    let st = items(spec, &["steps", "items"]);
    if st.is_empty() { return Err("steps: give steps [{label, detail?}]".into()); }
    let row = 64.0;
    let w = 720.0;
    let h = st.len() as f64 * row + 20.0;
    let mut out = String::new();
    for (i, x) in st.iter().enumerate() {
        let y = 20.0 + i as f64 * row;
        let _ = write!(out, r#"<circle cx="36" cy="{:.1}" r="16" class="box{}"/>"#, y + 16.0, fc(x));
        let _ = write!(out, r#"<text x="36" y="{:.1}" text-anchor="middle" dominant-baseline="middle" class="label{}">{}</text>"#, y + 16.0, fc(x), i + 1);
        if i + 1 < st.len() { let _ = write!(out, r#"<line class="hair" x1="36" y1="{:.1}" x2="36" y2="{:.1}"/>"#, y + 34.0, y + row - 2.0); }
        let _ = write!(out, r#"<text x="70" y="{:.1}" class="title{}">{}</text>"#, y + 14.0, fc(x), esc(&label_of(x)));
        if !s(x, "detail").is_empty() { let _ = write!(out, r#"<text x="70" y="{:.1}" class="small">{}</text>"#, y + 34.0, esc(s(x, "detail"))); }
    }
    Ok((out, w, h))
}

fn timeline(spec: &Value) -> Result<(String, f64, f64), String> {
    let ev = items(spec, &["events", "items"]);
    if ev.is_empty() { return Err("timeline: give events [{date, label, detail?}]".into()); }
    let step = 170.0;
    let w = ev.len() as f64 * step + 40.0;
    let h = 170.0;
    let y = 70.0;
    let mut out = format!(r#"<line class="axis" x1="20" y1="{y}" x2="{:.1}" y2="{y}"/>"#, w - 20.0);
    for (i, e) in ev.iter().enumerate() {
        let x = 20.0 + step / 2.0 + i as f64 * step;
        let _ = write!(out, r#"<circle cx="{x:.1}" cy="{y}" r="5" class="dot{}"/>"#, fc(e));
        let _ = write!(out, r#"<text x="{x:.1}" y="{:.1}" text-anchor="middle" class="mono">{}</text>"#, y - 18.0, esc(s(e, "date")));
        text_block(&mut out, x, y + 30.0, &wrap(&label_of(e), step - 16.0), &format!("label{}", fc(e)));
        if !s(e, "detail").is_empty() { text_block(&mut out, x, y + 70.0, &wrap(s(e, "detail"), step - 16.0), "small"); }
    }
    Ok((out, w, h))
}

fn layers(spec: &Value) -> Result<(String, f64, f64), String> {
    let ls = items(spec, &["layers", "items"]);
    if ls.is_empty() { return Err("layers: give layers [{label, detail?}], top first".into()); }
    let (w, lh, gap) = (720.0, 52.0, 8.0);
    let h = ls.len() as f64 * (lh + gap) + 20.0;
    let mut out = String::new();
    for (i, l) in ls.iter().enumerate() {
        let y = 10.0 + i as f64 * (lh + gap);
        let _ = write!(out, r#"<rect class="box{}" x="20" y="{y:.1}" width="{:.1}" height="{lh}" rx="3"/>"#, fc(l), w - 40.0);
        let _ = write!(out, r#"<text x="40" y="{:.1}" dominant-baseline="middle" class="label{}">{}</text>"#, y + lh / 2.0, fc(l), esc(&label_of(l)));
        if !s(l, "detail").is_empty() {
            let _ = write!(out, r#"<text x="{:.1}" y="{:.1}" text-anchor="end" dominant-baseline="middle" class="small">{}</text>"#, w - 40.0, y + lh / 2.0, esc(s(l, "detail")));
        }
    }
    Ok((out, w, h))
}

fn tree(spec: &Value) -> Result<(String, f64, f64), String> {
    let root = spec.get("root").filter(|r| r.is_object()).ok_or("tree: give root {label, children: [...]}")?;
    // leaves get consecutive slots; a parent sits over the middle of its children
    let (bw, bh, gx, gy) = (140.0, 48.0, 20.0, 60.0);
    let mut placed: Vec<(f64, usize, &Value)> = Vec::new(); // (x slot, depth, node)
    let mut edges: Vec<(usize, usize)> = Vec::new();
    fn place<'a>(n: &'a Value, depth: usize, next: &mut f64, placed: &mut Vec<(f64, usize, &'a Value)>, edges: &mut Vec<(usize, usize)>) -> usize {
        let kids: Vec<&Value> = n["children"].as_array().map(|a| a.iter().collect()).unwrap_or_default();
        let me = placed.len();
        placed.push((0.0, depth, n));
        if kids.is_empty() {
            placed[me].0 = *next;
            *next += 1.0;
        } else {
            let ids: Vec<usize> = kids.iter().map(|k| place(k, depth + 1, next, placed, edges)).collect();
            placed[me].0 = (placed[ids[0]].0 + placed[*ids.last().unwrap()].0) / 2.0;
            for c in ids { edges.push((me, c)); }
        }
        me
    }
    let mut next = 0.0;
    place(root, 0, &mut next, &mut placed, &mut edges);
    let depth = placed.iter().map(|p| p.1).max().unwrap_or(0) as f64 + 1.0;
    let w = next * (bw + gx) - gx + 40.0;
    let h = depth * (bh + gy) - gy + 40.0;
    let at = |i: usize| (20.0 + placed[i].0 * (bw + gx) + bw / 2.0, 20.0 + placed[i].1 as f64 * (bh + gy));
    let mut out = String::new();
    for (p, c) in &edges {
        let (px, py) = at(*p);
        let (cx, cy) = at(*c);
        let my = py + bh + gy / 2.0;
        let _ = write!(out, r#"<path class="edge" d="M{px:.1} {:.1} V{my:.1} H{cx:.1} V{cy:.1}"/>"#, py + bh);
    }
    for (i, (_, _, n)) in placed.iter().enumerate() {
        let (x, y) = at(i);
        let _ = write!(out, r#"<rect class="box{}" x="{:.1}" y="{y:.1}" width="{bw}" height="{bh}" rx="3"/>"#, fc(n), x - bw / 2.0);
        let mut lines = wrap(&label_of(n), bw - 14.0);
        if !s(n, "detail").is_empty() { lines.truncate(1); }
        text_block(&mut out, x, y + if s(n, "detail").is_empty() { bh / 2.0 } else { bh / 2.0 - 7.0 }, &lines, &format!("label{}", fc(n)));
        if !s(n, "detail").is_empty() { text_block(&mut out, x, y + bh / 2.0 + 11.0, &[s(n, "detail").to_string()], "small"); }
    }
    Ok((out, w, h))
}

fn quadrant(spec: &Value) -> Result<(String, f64, f64), String> {
    let (w, h, m) = (640.0, 520.0, 60.0);
    let (pw, ph) = (w - 2.0 * m, h - 2.0 * m);
    let mut out = String::new();
    let _ = write!(out, r#"<rect class="box muted" x="{m}" y="{m}" width="{pw}" height="{ph}"/>"#);
    let _ = write!(out, r#"<line class="axis" x1="{:.1}" y1="{m}" x2="{:.1}" y2="{:.1}"/><line class="axis" x1="{m}" y1="{:.1}" x2="{:.1}" y2="{:.1}"/>"#,
                   m + pw / 2.0, m + pw / 2.0, m + ph, m + ph / 2.0, m + pw, m + ph / 2.0);
    let q: Vec<String> = spec["quadrants"].as_array().map(|a| a.iter().map(label_of).collect()).unwrap_or_default();
    // order: top-left, top-right, bottom-left, bottom-right
    let corners = [(m + 12.0, m + 22.0, "start"), (m + pw - 12.0, m + 22.0, "end"), (m + 12.0, m + ph - 12.0, "start"), (m + pw - 12.0, m + ph - 12.0, "end")];
    for (i, l) in q.iter().take(4).enumerate() {
        let (x, y, a) = corners[i];
        let _ = write!(out, r#"<text x="{x:.1}" y="{y:.1}" text-anchor="{a}" class="title">{}</text>"#, esc(l));
    }
    let xa: Vec<String> = spec["x_axis"].as_array().map(|a| a.iter().map(label_of).collect()).unwrap_or_default();
    let ya: Vec<String> = spec["y_axis"].as_array().map(|a| a.iter().map(label_of).collect()).unwrap_or_default();
    if xa.len() == 2 {
        let _ = write!(out, r#"<text x="{m}" y="{:.1}" class="small">{}</text><text x="{:.1}" y="{:.1}" text-anchor="end" class="small">{} &#8594;</text>"#, h - m + 22.0, esc(&xa[0]), m + pw, h - m + 22.0, esc(&xa[1]));
    }
    if ya.len() == 2 {
        let _ = write!(out, r#"<text x="{:.1}" y="{:.1}" class="small" transform="rotate(-90 {:.1} {:.1})">{}</text><text x="{:.1}" y="{:.1}" text-anchor="end" class="small" transform="rotate(-90 {:.1} {:.1})">{} &#8594;</text>"#,
                       m - 14.0, m + ph, m - 14.0, m + ph, esc(&ya[0]), m - 14.0, m, m - 14.0, m, esc(&ya[1]));
    }
    for p in items(spec, &["points", "items"]) {
        let x = m + p["x"].as_f64().unwrap_or(0.5).clamp(0.0, 1.0) * pw;
        let y = m + (1.0 - p["y"].as_f64().unwrap_or(0.5).clamp(0.0, 1.0)) * ph;
        let _ = write!(out, r#"<circle cx="{x:.1}" cy="{y:.1}" r="6" class="dot{}"/><text x="{:.1}" y="{:.1}" class="label{}">{}</text>"#, fc(p), x + 10.0, y + 4.0, fc(p), esc(&label_of(p)));
    }
    Ok((out, w, h))
}

fn pyramid(spec: &Value, funnel: bool) -> Result<(String, f64, f64), String> {
    let lv = items(spec, &["levels", "items"]);
    if lv.is_empty() { return Err("pyramid/funnel: give levels [{label, value?}], top first".into()); }
    let (w, lh, gap) = (720.0, 58.0, 6.0);
    let n = lv.len() as f64;
    let h = n * (lh + gap) + 20.0;
    let cx = w / 2.0 - 80.0;
    let (min_w, max_w) = (120.0, 460.0);
    let width_at = |i: f64| if funnel { max_w - (max_w - min_w) * i / n } else { min_w + (max_w - min_w) * i / n };
    let mut out = String::new();
    for (i, l) in lv.iter().enumerate() {
        let y = 10.0 + i as f64 * (lh + gap);
        let (wt, wb) = (width_at(i as f64), width_at(i as f64 + 1.0));
        let _ = write!(out, r#"<polygon class="box{}" points="{:.1},{y:.1} {:.1},{y:.1} {:.1},{:.1} {:.1},{:.1}"/>"#, fc(l),
                       cx - wt / 2.0, cx + wt / 2.0, cx + wb / 2.0, y + lh, cx - wb / 2.0, y + lh);
        let _ = write!(out, r#"<text x="{cx:.1}" y="{:.1}" text-anchor="middle" dominant-baseline="middle" class="label{}">{}</text>"#, y + lh / 2.0, fc(l), esc(&label_of(l)));
        let val = l["value"].as_str().map(str::to_string).or_else(|| l["value"].as_f64().map(|v| v.to_string())).unwrap_or_default();
        if !val.is_empty() || !s(l, "detail").is_empty() {
            let _ = write!(out, r#"<line class="hair" x1="{:.1}" y1="{:.1}" x2="{:.1}" y2="{:.1}"/><text x="{:.1}" y="{:.1}" dominant-baseline="middle" class="small">{}</text>"#,
                           cx + max_w / 2.0 - 10.0, y + lh / 2.0, cx + max_w / 2.0 + 14.0, y + lh / 2.0, cx + max_w / 2.0 + 20.0, y + lh / 2.0,
                           esc(&[val, s(l, "detail").to_string()].iter().filter(|x| !x.is_empty()).cloned().collect::<Vec<_>>().join(" \u{2013} ")));
        }
    }
    Ok((out, w, h))
}

fn venn(spec: &Value) -> Result<(String, f64, f64), String> {
    let sets = items(spec, &["sets", "items"]);
    if !(2..=3).contains(&sets.len()) { return Err("venn: give 2 or 3 sets [{label}]".into()); }
    let (w, h, r) = (560.0, 440.0, 130.0);
    let centres: Vec<(f64, f64)> = if sets.len() == 2 { vec![(w / 2.0 - 75.0, h / 2.0), (w / 2.0 + 75.0, h / 2.0)] }
                                  else { vec![(w / 2.0 - 75.0, h / 2.0 - 50.0), (w / 2.0 + 75.0, h / 2.0 - 50.0), (w / 2.0, h / 2.0 + 75.0)] };
    let mut out = String::new();
    for (i, s0) in sets.iter().enumerate() {
        let (x, y) = centres[i];
        let _ = write!(out, r#"<circle cx="{x:.1}" cy="{y:.1}" r="{r}" class="set{}" style="fill-opacity:.55"/>"#, fc(s0));
    }
    for (i, s0) in sets.iter().enumerate() {
        let (x, y) = centres[i];
        let (dx, dy) = (x - w / 2.0, y - if sets.len() == 2 { h / 2.0 } else { h / 2.0 - 8.0 });
        let len = (dx * dx + dy * dy).sqrt().max(1.0);
        let _ = write!(out, r#"<text x="{:.1}" y="{:.1}" text-anchor="middle" class="title">{}</text>"#, x + dx / len * 60.0, y + dy / len * 60.0, esc(&label_of(s0)));
    }
    if let Some(o) = spec["overlap"].as_str() {
        let y = if sets.len() == 2 { h / 2.0 } else { h / 2.0 - 8.0 };
        let _ = write!(out, r#"<text x="{:.1}" y="{y:.1}" text-anchor="middle" dominant-baseline="middle" class="label focal">{}</text>"#, w / 2.0, esc(o));
    }
    Ok((out, w, h))
}

fn swimlane(spec: &Value) -> Result<(String, f64, f64), String> {
    let lanes = items(spec, &["lanes"]);
    if lanes.is_empty() { return Err("swimlane: give lanes [{label, steps: [{id, label}]}] and edges [{from, to}]".into()); }
    let (lane_h, head, bw, bh, gx) = (90.0, 120.0, 130.0, 46.0, 40.0);
    // a step's column: its "col", else its order across all lanes as listed
    let mut pos: HashMap<String, (f64, f64, bool)> = HashMap::new();
    let mut order = 0usize;
    let mut cols_max = 0usize;
    let mut boxes = String::new();
    for (li, lane) in lanes.iter().enumerate() {
        let y = 10.0 + li as f64 * lane_h;
        for st in lane["steps"].as_array().into_iter().flatten() {
            let col = st["col"].as_u64().map(|c| c as usize).unwrap_or(order);
            order += 1;
            cols_max = cols_max.max(col + 1);
            let x = head + 20.0 + col as f64 * (bw + gx);
            let id = st["id"].as_str().map(str::to_string).unwrap_or_else(|| label_of(st));
            pos.insert(id, (x + bw / 2.0, y + lane_h / 2.0, focal(st)));
            let _ = write!(boxes, r#"<rect class="box{}" x="{x:.1}" y="{:.1}" width="{bw}" height="{bh}" rx="3"/>"#, fc(st), y + (lane_h - bh) / 2.0);
            text_block(&mut boxes, x + bw / 2.0, y + lane_h / 2.0, &wrap(&label_of(st), bw - 14.0), &format!("label{}", fc(st)));
        }
    }
    let w = head + 40.0 + cols_max as f64 * (bw + gx);
    let h = lanes.len() as f64 * lane_h + 20.0;
    let mut out = String::from(arrow_defs());
    for (li, lane) in lanes.iter().enumerate() {
        let y = 10.0 + li as f64 * lane_h;
        if li % 2 == 0 { let _ = write!(out, r#"<rect class="lane" x="0" y="{y:.1}" width="{w:.1}" height="{lane_h}"/>"#); }
        let _ = write!(out, r#"<line class="hair" x1="0" y1="{y:.1}" x2="{w:.1}" y2="{y:.1}"/><text x="14" y="{:.1}" dominant-baseline="middle" class="title">{}</text>"#, y + lane_h / 2.0, esc(&label_of(lane)));
    }
    for e in items(spec, &["edges", "links"]) {
        if let (Some(a), Some(b)) = (pos.get(s(e, "from")), pos.get(s(e, "to"))) {
            let cls = if focal(e) { "edge focal" } else { "edge" };
            if (a.1 - b.1).abs() < 1.0 {
                let _ = write!(out, r#"<path class="{cls}" d="M{:.1} {:.1} H{:.1}" marker-end="url(#ah)"/>"#, a.0 + bw / 2.0, a.1, b.0 - bw / 2.0);
            } else {
                let ya = if b.1 > a.1 { a.1 + bh / 2.0 } else { a.1 - bh / 2.0 };
                let yb = if b.1 > a.1 { b.1 - bh / 2.0 } else { b.1 + bh / 2.0 };
                let _ = write!(out, r#"<path class="{cls}" d="M{:.1} {ya:.1} V{:.1} H{:.1} V{yb:.1}" marker-end="url(#ah)"/>"#, a.0, (ya + yb) / 2.0, b.0);
            }
        }
    }
    out.push_str(&boxes);
    Ok((out, w, h))
}

fn sequence(spec: &Value) -> Result<(String, f64, f64), String> {
    let actors: Vec<String> = spec["actors"].as_array().map(|a| a.iter().map(label_of).collect()).unwrap_or_default();
    if actors.len() < 2 { return Err("sequence: give actors [names] and messages [{from, to, label}]".into()); }
    let msgs = items(spec, &["messages"]);
    let (colw, top, row) = (180.0, 60.0, 46.0);
    let w = actors.len() as f64 * colw + 20.0;
    let h = top + msgs.len() as f64 * row + 50.0;
    let x_of = |n: &str| actors.iter().position(|a| a == n).map(|i| 10.0 + colw / 2.0 + i as f64 * colw);
    let mut out = String::from(arrow_defs());
    for (i, a) in actors.iter().enumerate() {
        let x = 10.0 + colw / 2.0 + i as f64 * colw;
        let _ = write!(out, r#"<rect class="box" x="{:.1}" y="10" width="{:.1}" height="34" rx="3"/><text x="{x:.1}" y="27" text-anchor="middle" dominant-baseline="middle" class="label">{}</text>"#, x - 65.0, 130.0, esc(a));
        let _ = write!(out, r#"<line class="hair" x1="{x:.1}" y1="44" x2="{x:.1}" y2="{:.1}" stroke-dasharray="3 4"/>"#, h - 10.0);
    }
    for (i, m) in msgs.iter().enumerate() {
        let (Some(a), Some(b)) = (x_of(s(m, "from")), x_of(s(m, "to"))) else { continue };
        let y = top + 20.0 + i as f64 * row;
        let cls = if focal(m) { "edge focal" } else { "edge" };
        if (a - b).abs() < 1.0 {
            let _ = write!(out, r#"<path class="{cls}" d="M{a:.1} {y:.1} h40 v18 h-36" marker-end="url(#ah)"/>"#);
        } else {
            let _ = write!(out, r#"<line class="{cls}" x1="{a:.1}" y1="{y:.1}" x2="{:.1}" y2="{y:.1}" marker-end="url(#ah)"/>"#, if b > a { b - 4.0 } else { b + 4.0 });
        }
        let _ = write!(out, r#"<text x="{:.1}" y="{:.1}" text-anchor="middle" class="edge-label">{}</text>"#, (a + b) / 2.0 + if (a - b).abs() < 1.0 { 30.0 } else { 0.0 }, y - 7.0, esc(s(m, "label")));
    }
    Ok((out, w, h))
}

fn bar(spec: &Value) -> Result<(String, f64, f64), String> {
    let bars = items(spec, &["bars", "items"]);
    if bars.is_empty() { return Err("bar: give bars [{label, value}]".into()); }
    let max = bars.iter().filter_map(|b| b["value"].as_f64()).fold(0.0f64, f64::max).max(1e-9);
    let unit = s(spec, "unit");
    let (w, row, lw) = (720.0, 36.0, 170.0);
    let h = bars.len() as f64 * row + 20.0;
    let plot = w - lw - 90.0;
    let mut out = String::new();
    let _ = write!(out, r#"<line class="axis" x1="{lw}" y1="6" x2="{lw}" y2="{:.1}"/>"#, h - 6.0);
    for (i, b) in bars.iter().enumerate() {
        let y = 10.0 + i as f64 * row;
        let v = b["value"].as_f64().unwrap_or(0.0);
        let bw = (v / max * plot).max(1.0);
        let _ = write!(out, r#"<text x="{:.1}" y="{:.1}" text-anchor="end" dominant-baseline="middle" class="label{}">{}</text>"#, lw - 10.0, y + 12.0, fc(b), esc(&label_of(b)));
        let _ = write!(out, r#"<rect class="bar{}" x="{lw}" y="{y:.1}" width="{bw:.1}" height="24"/>"#, fc(b));
        let num = if v.fract() == 0.0 { format!("{}", v as i64) } else { format!("{v:.2}") };
        let _ = write!(out, r#"<text x="{:.1}" y="{:.1}" dominant-baseline="middle" class="mono">{}{}{}</text>"#, lw + bw + 8.0, y + 12.0, esc(&num), if unit.is_empty() { "" } else { " " }, esc(unit));
    }
    Ok((out, w, h))
}

fn kanban(spec: &Value) -> Result<(String, f64, f64), String> {
    let cols = items(spec, &["columns"]);
    if cols.is_empty() { return Err("kanban: give columns [{label, cards: [..]}]".into()); }
    let (cw, gap, card) = (200.0, 16.0, 44.0);
    let most = cols.iter().map(|c| c["cards"].as_array().map(Vec::len).unwrap_or(0)).max().unwrap_or(0) as f64;
    let w = cols.len() as f64 * (cw + gap) + 4.0;
    let h = 50.0 + most * (card + 8.0) + 16.0;
    let mut out = String::new();
    for (i, c) in cols.iter().enumerate() {
        let x = 2.0 + i as f64 * (cw + gap);
        let _ = write!(out, r#"<rect class="lane" x="{x:.1}" y="2" width="{cw}" height="{:.1}" rx="4"/><text x="{:.1}" y="26" class="title">{}</text>"#, h - 4.0, x + 12.0, esc(&label_of(c)));
        for (j, k) in c["cards"].as_array().into_iter().flatten().enumerate() {
            let y = 42.0 + j as f64 * (card + 8.0);
            let _ = write!(out, r#"<rect class="box{}" x="{:.1}" y="{y:.1}" width="{:.1}" height="{card}" rx="3"/>"#, fc(k), x + 10.0, cw - 20.0);
            text_block(&mut out, x + cw / 2.0, y + card / 2.0, &wrap(&label_of(k), cw - 36.0).into_iter().take(2).collect::<Vec<_>>(), &format!("label{}", fc(k)));
        }
    }
    Ok((out, w, h))
}

/// Render a spec to a self-contained HTML file. Err: an unknown type or a spec missing what the type needs.
pub fn render(spec: &Value) -> Result<String, String> {
    let ty = spec["type"].as_str().unwrap_or("").trim().to_ascii_lowercase();
    let (body, w, h) = match ty.as_str() {
        "flowchart" | "flow" => flowchart(spec)?,
        "process" => process(spec)?,
        "steps" => steps(spec)?,
        "timeline" => timeline(spec)?,
        "layers" | "layer-stack" | "stack" => layers(spec)?,
        "tree" | "org-chart" | "orgchart" | "hierarchy" => tree(spec)?,
        "quadrant" | "2x2" => quadrant(spec)?,
        "pyramid" => pyramid(spec, false)?,
        "funnel" => pyramid(spec, true)?,
        "venn" => venn(spec)?,
        "swimlane" => swimlane(spec)?,
        "sequence" => sequence(spec)?,
        "bar" | "bars" => bar(spec)?,
        "kanban" => kanban(spec)?,
        "" => return Err(format!("give a type: {}", TYPES.iter().map(|t| t.0).collect::<Vec<_>>().join(", "))),
        other => return Err(format!("no diagram type {other:?} here; the types: {}. For others, write HTML+SVG by the diagram-design skill.",
                                    TYPES.iter().map(|t| t.0).collect::<Vec<_>>().join(", "))),
    };
    let title = spec["title"].as_str().unwrap_or("");
    let theme = match spec["theme"].as_str() { Some("dark") => r#" data-theme="dark""#, Some("light") => r#" data-theme="light""#, _ => "" };
    let mut html = format!("<!doctype html>\n<html lang=\"en\"{theme}><head><meta charset=\"utf-8\"><meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">\
        <title>{}</title><style>{CSS}</style></head><body><main>", esc(if title.is_empty() { "Diagram" } else { title }));
    if !title.is_empty() { let _ = write!(html, "<h1>{}</h1>", esc(title)); }
    if let Some(sub) = spec["subtitle"].as_str() { let _ = write!(html, "<p class=\"sub\">{}</p>", esc(sub)); }
    let _ = write!(html, "<figure><svg viewBox=\"0 0 {w:.0} {h:.0}\" role=\"img\" aria-label=\"{}\" xmlns=\"http://www.w3.org/2000/svg\">{body}</svg>",
                   esc(if title.is_empty() { &ty } else { title }));
    if let Some(c) = spec["caption"].as_str() { let _ = write!(html, "<figcaption>{}</figcaption>", esc(c)); }
    html.push_str("</figure></main></body></html>\n");
    Ok(html)
}

/// The types with a description and an example spec each.
pub fn types() -> Value {
    json!(TYPES.iter().map(|(n, d, ex)| json!({"type": n, "description": d, "example": serde_json::from_str::<Value>(ex).unwrap_or(Value::Null)})).collect::<Vec<_>>())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_example_renders_to_a_self_contained_page() {
        for (name, _, ex) in TYPES {
            let spec: Value = serde_json::from_str(ex).unwrap_or_else(|e| panic!("{name}: {e}"));
            let html = render(&spec).unwrap_or_else(|e| panic!("{name}: {e}"));
            assert!(html.starts_with("<!doctype html>") && html.contains("<svg") && html.ends_with("</html>\n"), "{name}");
            assert!(!html.contains("<script") && !html.contains("http-equiv") && !html.contains("src=\"http"), "{name}: self-contained");
            assert!(html.contains("prefers-color-scheme:dark") && html.contains("data-theme=dark"), "{name}: both themes");
            assert!(!html.contains("NaN") && !html.contains("\"inf") && !html.contains(" inf"), "{name}: finite geometry");
        }
    }

    #[test]
    fn labels_are_escaped_and_errors_name_the_types() {
        let html = render(&json!({"type": "process", "title": "<b>x</b>", "steps": [{"label": "a & b <c>"}]})).unwrap();
        assert!(html.contains("&lt;b&gt;x&lt;/b&gt;") && html.contains("a &amp; b &lt;c&gt;"));
        let e = render(&json!({"type": "mindmap"})).unwrap_err();
        assert!(e.contains("flowchart") && e.contains("kanban"), "{e}");
        assert!(render(&json!({"type": "venn", "sets": [{"label": "a"}]})).is_err());
    }

    #[test]
    fn a_flowchart_with_a_cycle_still_lays_out() {
        let spec = json!({"type": "flowchart", "nodes": [{"id": "a", "label": "A"}, {"id": "b", "label": "B"}],
                          "edges": [{"from": "a", "to": "b"}, {"from": "b", "to": "a"}]});
        let html = render(&spec).unwrap();
        assert_eq!(html.matches("marker-end").count(), 2);
    }

    #[test]
    fn a_fixed_theme_is_set_on_the_root() {
        let html = render(&json!({"type": "bar", "theme": "dark", "bars": [{"label": "a", "value": 1}]})).unwrap();
        assert!(html.contains(r#"<html lang="en" data-theme="dark">"#));
    }
}
