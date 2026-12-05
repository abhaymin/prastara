//! The design audit: checks HTML/CSS source for the generic-AI design patterns ("slop") and the Hallmark floor rules,
//! without rendering. Findings use impeccable's antipattern ids and texts (impeccable_registry.rs, Apache-2.0) and
//! Hallmark's floor numbers (skills/hallmark/SKILL.md, MIT); the detectors are Prastara's own, working on source text,
//! so a check that needs a rendered page (contrast, overflow, occlusion) is left to the model or the browser tool.

use crate::impeccable_registry::{Antipattern, ANTIPATTERNS};
use regex::Regex;
use scraper::{Html, Selector};
use serde_json::{json, Value};
use std::sync::OnceLock;

/// A Hallmark floor rule this audit checks (its number in the Floor list).
struct Floor {
    id: &'static str,
    rule: u32,
    name: &'static str,
    description: &'static str,
}

const FLOOR: &[Floor] = &[
    Floor { id: "hallmark-transition-all", rule: 2, name: "transition: all",
        description: "Never `transition: all`: name the properties that change (opacity, transform, colour)." },
    Floor { id: "hallmark-animated-layout", rule: 2, name: "Animated layout property",
        description: "Never animate width, height, top or left: animate transform and opacity instead." },
    Floor { id: "hallmark-overflow-hidden", rule: 4, name: "overflow-x hidden or 100vw",
        description: "`overflow-x: clip` on html and body; never `hidden`, never `100vw`." },
    Floor { id: "hallmark-no-focus-visible", rule: 6, name: "No :focus-visible",
        description: "Every interactive element needs a `:focus-visible` style that appears instantly." },
    Floor { id: "hallmark-no-reduced-motion", rule: 7, name: "Motion without a reduced-motion fallback",
        description: "Every animation needs a `prefers-reduced-motion: reduce` fallback." },
    Floor { id: "hallmark-literal-colour", rule: 1, name: "Literal colour or font outside the tokens",
        description: "Every colour and font goes through a token declared at :root (or a theme block); no literals past it." },
    Floor { id: "hallmark-middot-meta", rule: 10, name: "Middot-joined meta strings",
        description: "Never meta strings joined with middle dots (Date · 5 min read · Tag): write them as a sentence or separate them by layout." },
    Floor { id: "hallmark-emoji-icon", rule: 11, name: "Emoji used as an icon",
        description: "Never an emoji as an icon: use a drawn icon or none." },
    Floor { id: "hallmark-tracked-caps-label", rule: 9, name: "Label in tracked capitals",
        description: "Never an eyebrow or a label in tracked capitals: labels are the body face, a step smaller, sentence case, untracked." },
];

/// One CSS rule, flattened out of @media and friends.
#[derive(Debug, Clone)]
struct Rule {
    selector: String,
    /// the @-rule context it sits in ("" at the top)
    context: String,
    decls: Vec<(String, String)>,
}

fn strip_comments(css: &str) -> String {
    static R: OnceLock<Regex> = OnceLock::new();
    R.get_or_init(|| Regex::new(r"(?s)/\*.*?\*/").unwrap()).replace_all(css, "").into_owned()
}

fn parse_decls(body: &str) -> Vec<(String, String)> {
    body.split(';').filter_map(|d| {
        let (p, v) = d.split_once(':')?;
        let p = p.trim().to_ascii_lowercase();
        (!p.is_empty() && !p.contains('{')).then(|| (p, v.trim().trim_end_matches("!important").trim().to_string()))
    }).collect()
}

/// The rules of a style sheet, with @media/@supports/@layer flattened (context kept) and @keyframes names collected.
fn parse_css(css: &str, context: &str, rules: &mut Vec<Rule>, keyframes: &mut Vec<(String, String)>) {
    let css = strip_comments(css);
    let b = css.as_bytes();
    let mut i = 0;
    let mut start = 0;
    while i < b.len() {
        if b[i] == b'{' {
            let head = css[start..i].trim().to_string();
            // the matching close brace
            let mut depth = 1;
            let mut j = i + 1;
            while j < b.len() && depth > 0 {
                match b[j] { b'{' => depth += 1, b'}' => depth -= 1, _ => {} }
                j += 1;
            }
            let inner = &css[i + 1..j.saturating_sub(1).max(i + 1)];
            let lower = head.to_ascii_lowercase();
            if lower.starts_with("@keyframes") || lower.starts_with("@-webkit-keyframes") {
                keyframes.push((head.split_whitespace().nth(1).unwrap_or("").to_string(), inner.to_string()));
            } else if lower.starts_with('@') {
                let ctx = if context.is_empty() { head.clone() } else { format!("{context} {head}") };
                parse_css(inner, &ctx, rules, keyframes);
            } else if inner.contains('{') {
                // CSS nesting: the outer declarations, then the nested rules under the same context
                let own: String = inner.split('{').next().unwrap_or("").rsplit_once(';').map(|(a, _)| a.to_string()).unwrap_or_default();
                rules.push(Rule { selector: head.clone(), context: context.to_string(), decls: parse_decls(&own) });
                parse_css(inner, context, rules, keyframes);
            } else {
                rules.push(Rule { selector: head, context: context.to_string(), decls: parse_decls(inner) });
            }
            i = j;
            start = j;
            continue;
        }
        if b[i] == b';' && css[start..i].trim_start().starts_with('@') {
            start = i + 1; // @import / @charset
        }
        i += 1;
    }
}

/// The source split into style sheet text, inline styles (as rules on "[style]"), the visible text and the document.
struct Source {
    rules: Vec<Rule>,
    keyframes: Vec<(String, String)>,
    css: String,
    doc: Option<Html>,
    text: String,
    raw: String,
}

fn load(src: &str) -> Source {
    let looks_html = src.contains('<') && (src.contains("</") || src.contains("/>") || src.to_ascii_lowercase().contains("<!doctype"));
    let mut rules = Vec::new();
    let mut keyframes = Vec::new();
    let mut css = String::new();
    let (doc, text) = if looks_html {
        let doc = Html::parse_document(src);
        for s in doc.select(&Selector::parse("style").unwrap()) {
            css.push_str(&s.text().collect::<String>());
            css.push('\n');
        }
        parse_css(&css, "", &mut rules, &mut keyframes);
        for e in doc.select(&Selector::parse("[style]").unwrap()) {
            let st = e.value().attr("style").unwrap_or("");
            rules.push(Rule { selector: format!("{}[style]", e.value().name()), context: "inline".into(), decls: parse_decls(st) });
        }
        let text = crate::extract::visible_text(&doc);
        (Some(doc), text)
    } else {
        css = src.to_string();
        parse_css(src, "", &mut rules, &mut keyframes);
        (None, String::new())
    };
    Source { rules, keyframes, css, doc, text, raw: src.to_string() }
}

fn px(v: &str) -> Option<f64> {
    let v = v.trim();
    if let Some(n) = v.strip_suffix("px") { return n.trim().parse().ok(); }
    if let Some(n) = v.strip_suffix("rem") { return n.trim().parse::<f64>().ok().map(|x| x * 16.0); }
    if let Some(n) = v.strip_suffix("em") { return n.trim().parse::<f64>().ok().map(|x| x * 16.0); }
    if let Some(n) = v.strip_suffix("pt") { return n.trim().parse::<f64>().ok().map(|x| x * 4.0 / 3.0); }
    None
}

fn em(v: &str) -> Option<f64> {
    let v = v.trim();
    if let Some(n) = v.strip_suffix("em") { if !v.ends_with("rem") { return n.trim().parse().ok(); } }
    if let Some(n) = v.strip_suffix("rem") { return n.trim().parse().ok(); }
    px(v).map(|p| p / 16.0)
}

/// Hex/rgb/hsl colours in a value, as (r, g, b).
fn colours(v: &str) -> Vec<(f64, f64, f64)> {
    static HEX: OnceLock<Regex> = OnceLock::new();
    static RGB: OnceLock<Regex> = OnceLock::new();
    let hex = HEX.get_or_init(|| Regex::new(r"#([0-9a-fA-F]{6}|[0-9a-fA-F]{3})\b").unwrap());
    let rgb = RGB.get_or_init(|| Regex::new(r"rgba?\(\s*(\d+)[ ,]+(\d+)[ ,]+(\d+)").unwrap());
    let mut out = Vec::new();
    for c in hex.captures_iter(v) {
        let h = &c[1];
        let h = if h.len() == 3 { h.chars().flat_map(|c| [c, c]).collect::<String>() } else { h.to_string() };
        let p = |i: usize| u8::from_str_radix(&h[i..i + 2], 16).unwrap_or(0) as f64;
        out.push((p(0), p(2), p(4)));
    }
    for c in rgb.captures_iter(v) {
        out.push((c[1].parse().unwrap_or(0.0), c[2].parse().unwrap_or(0.0), c[3].parse().unwrap_or(0.0)));
    }
    out
}

/// Hue (degrees) and saturation (0..1) of an RGB colour.
fn hue_sat((r, g, b): (f64, f64, f64)) -> (f64, f64) {
    let (r, g, b) = (r / 255.0, g / 255.0, b / 255.0);
    let max = r.max(g).max(b);
    let min = r.min(g).min(b);
    let d = max - min;
    let l = (max + min) / 2.0;
    if d < 1e-6 { return (0.0, 0.0); }
    let s = d / (1.0 - (2.0 * l - 1.0).abs()).max(1e-6);
    let h = if max == r { 60.0 * (((g - b) / d) % 6.0) } else if max == g { 60.0 * ((b - r) / d + 2.0) } else { 60.0 * ((r - g) / d + 4.0) };
    ((h + 360.0) % 360.0, s)
}

const OVERUSED_FONTS: &[&str] = &["inter", "roboto", "open sans", "lato", "montserrat", "arial", "helvetica", "fraunces",
    "instrument sans", "instrument serif", "geist", "geist sans", "geist mono", "mona sans", "plus jakarta sans", "space grotesk", "recoleta"];

const BUZZWORDS: &[&str] = &["streamline your", "empower your", "supercharge your", "unleash your", "unleash the power",
    "leverage the power", "built for the modern", "trusted by leading", "trusted by the world", "best-in-class",
    "industry-leading", "world-class", "enterprise-grade", "next-generation", "cutting-edge", "transform your business",
    "revolutionize", "game-changer", "game changing", "mission-critical", "best of breed", "future-proof", "future proof",
    "seamless experience", "seamlessly integrate", "drive engagement", "drive growth", "drive results", "harness the power"];

fn squash(s: &str) -> String {
    s.chars().filter(|c| !matches!(c, ' ' | '-' | '_' | '"' | '\'')).collect::<String>().to_ascii_lowercase()
}

fn is_token_scope(r: &Rule) -> bool {
    let s = r.selector.to_ascii_lowercase();
    s.contains(":root") || s.contains("data-theme") || s.contains(".theme") || s.contains(".dark") || s.contains(".light")
        || (s.trim() == "html" && r.decls.iter().all(|(p, _)| p.starts_with("--") || p == "color-scheme"))
}

fn is_emoji(c: char) -> bool {
    matches!(c as u32, 0x1F300..=0x1FAFF | 0x2600..=0x27BF | 0x1F000..=0x1F2FF) && c != '\u{2713}' && c != '\u{2715}'
}

/// The audit: {findings: [{id, source, name, category, severity, description, detail}], count, score}.
pub fn audit(src: &str) -> Value {
    let s = load(src);
    let mut found: Vec<(String, String)> = Vec::new(); // (id, detail)
    let mut add = |id: &str, detail: String| {
        if !found.iter().any(|(i, d)| i == id && *d == detail) {
            found.push((id.to_string(), detail));
        }
    };
    let all_decls = || s.rules.iter().flat_map(|r| r.decls.iter().map(move |(p, v)| (r, p.as_str(), v.as_str())));

    // ---- impeccable's catalog
    for (r, p, v) in all_decls() {
        let vl = v.to_ascii_lowercase();
        if p == "font-family" || (p == "font" && vl.contains(',')) {
            let first = vl.split(',').next().unwrap_or("").trim();
            if let Some(f) = OVERUSED_FONTS.iter().find(|f| squash(first) == squash(f)) {
                add("overused-font", format!("{}: font-family {f}", r.selector));
            }
        }
        if (p == "background-clip" || p == "-webkit-background-clip") && vl == "text"
            && r.decls.iter().any(|(q, w)| q.starts_with("background") && w.contains("gradient")) {
            add("gradient-text", format!("{}: gradient clipped to text", r.selector));
        }
        if p.starts_with("background") && vl.contains("linear-gradient") && !vl.contains("repeating") {
            let cs = colours(&vl);
            let purple = cs.iter().any(|c| { let (h, s) = hue_sat(*c); (255.0..=300.0).contains(&h) && s > 0.35 });
            let blue = cs.iter().any(|c| { let (h, s) = hue_sat(*c); (190.0..255.0).contains(&h) && s > 0.35 });
            let pink = cs.iter().any(|c| { let (h, s) = hue_sat(*c); (300.0..345.0).contains(&h) && s > 0.35 });
            if purple && (blue || pink) {
                add("ai-color-palette", format!("{}: purple-to-{} gradient", r.selector, if blue { "blue" } else { "pink" }));
            }
        }
        if p.starts_with("background") && vl.contains("repeating-linear-gradient") {
            add("repeating-stripes-gradient", format!("{}: repeating-linear-gradient", r.selector));
        }
        if p.starts_with("background") && vl.matches("linear-gradient").count() >= 2 && vl.contains("1px") && vl.contains("transparent") {
            add("codex-grid-background", format!("{}: hairline grid background", r.selector));
        }
        if (p.contains("timing-function") || p == "transition" || p == "animation") && vl.contains("cubic-bezier(") {
            let nums: Vec<f64> = vl.split("cubic-bezier(").nth(1).unwrap_or("").split(')').next().unwrap_or("")
                .split(',').filter_map(|x| x.trim().parse().ok()).collect();
            if nums.len() == 4 && (nums[1] > 1.0 || nums[1] < 0.0 || nums[3] > 1.0 || nums[3] < 0.0) {
                add("bounce-easing", format!("{}: overshooting {}", r.selector, v));
            }
        }
        if (p == "animation" || p == "animation-name") && (vl.contains("bounce") || vl.contains("elastic") || vl.contains("wobble")) {
            add("bounce-easing", format!("{}: animation {v}", r.selector));
        }
        if p == "box-shadow" {
            let parts: Vec<&str> = vl.split_whitespace().collect();
            let lens: Vec<f64> = parts.iter().take(4).filter_map(|x| if *x == "0" { Some(0.0) } else { px(x) }).collect();
            if lens.len() >= 3 && (lens[0] != 0.0 || lens[1] != 0.0) && lens[2] == 0.0 && !vl.contains("inset") {
                add("hard-offset-shadow", format!("{}: box-shadow {v}", r.selector));
            }
            if lens.len() >= 3 && lens[0] == 0.0 && lens[1] == 0.0 && lens[2] >= 20.0
                && colours(&vl).iter().any(|c| hue_sat(*c).1 > 0.4) {
                add("dark-glow", format!("{}: coloured glow {v}", r.selector));
            }
        }
        if p == "font-size" {
            if let Some(x) = px(&vl).filter(|x| *x > 0.0 && *x < 12.0) {
                add("tiny-text", format!("{}: font-size {v} ({x:.0}px)", r.selector));
            }
        }
        if p == "text-align" && vl == "justify" {
            add("justified-text", format!("{}: text-align justify", r.selector));
        }
        if p == "text-transform" && vl == "uppercase" {
            let sel = r.selector.to_ascii_lowercase();
            if sel.split(|c: char| c == ',' || c.is_whitespace()).any(|t| matches!(t, "p" | "body" | "li" | "article" | ".prose")) {
                add("all-caps-body", format!("{}: uppercase body text", r.selector));
            }
        }
        if p == "letter-spacing" {
            if let Some(e) = em(&vl) {
                if e <= -0.05 { add("extreme-negative-tracking", format!("{}: letter-spacing {v}", r.selector)); }
                if e >= 0.08 { add("wide-tracking", format!("{}: letter-spacing {v}", r.selector)); }
            }
        }
        if p == "line-height" {
            if let Ok(x) = vl.parse::<f64>() {
                let sel = r.selector.to_ascii_lowercase();
                if x < 1.3 && sel.split(|c: char| c == ',' || c.is_whitespace()).any(|t| matches!(t, "p" | "body" | "li")) {
                    add("tight-leading", format!("{}: line-height {v} on body text", r.selector));
                }
            }
        }
        if p == "max-width" && vl.ends_with("ch") {
            if let Ok(x) = vl.trim_end_matches("ch").trim().parse::<f64>() {
                if x > 90.0 { add("line-length", format!("{}: max-width {v}", r.selector)); }
            }
        }
        if matches!(p, "border-left" | "border-right" | "border-inline-start" | "border-left-width") {
            let w = vl.split_whitespace().find_map(px).unwrap_or(0.0);
            let rounded = r.decls.iter().any(|(q, x)| q == "border-radius" && px(x.split_whitespace().next().unwrap_or("")).unwrap_or(0.0) >= 4.0);
            if w >= 3.0 && rounded {
                add("side-tab", format!("{}: {p} {v} on a rounded box", r.selector));
            }
        }
        if (p == "transition" || p == "transition-property") && (vl == "all" || vl.starts_with("all ")) {
            add("hallmark-transition-all", format!("{}: {p} {v}", r.selector));
        }
        if p == "transition" || p == "transition-property" {
            for prop in ["width", "height", "top", "left"] {
                if vl.split(',').any(|t| t.split_whitespace().next() == Some(prop)) {
                    add("hallmark-animated-layout", format!("{}: transitions {prop}", r.selector));
                }
            }
        }
        if p == "overflow-x" && vl == "hidden" {
            let sel = r.selector.to_ascii_lowercase();
            if sel.split(',').any(|t| matches!(t.trim(), "html" | "body")) {
                add("hallmark-overflow-hidden", format!("{}: overflow-x hidden", r.selector));
            }
        }
        if (p == "width" || p == "min-width" || p == "max-width") && vl.contains("100vw") {
            add("hallmark-overflow-hidden", format!("{}: {p} {v}", r.selector));
        }
        if !p.starts_with("--") && !is_token_scope(r) && r.context != "inline"
            && (p.contains("color") || p == "background" || p == "fill" || p == "stroke" || p.starts_with("border"))
            && !colours(&vl).is_empty() && !vl.contains("var(") {
            add("hallmark-literal-colour", format!("{}: {p} {v}", r.selector));
        }
        if p == "font-family" && !is_token_scope(r) && !vl.contains("var(") && !vl.trim().is_empty() && vl != "inherit" {
            add("hallmark-literal-colour", format!("{}: font-family {v}", r.selector));
        }
    }
    // keyframes that animate layout
    for (name, body) in &s.keyframes {
        let b = body.to_ascii_lowercase();
        for prop in ["width", "height", "top", "left"] {
            if parse_decls(&b.replace(['{', '}'], ";")).iter().any(|(p, _)| p == prop) {
                add("hallmark-animated-layout", format!("@keyframes {name} animates {prop}"));
            }
        }
        if name.to_ascii_lowercase().contains("marquee") || (b.contains("translatex(-100%)") || b.contains("translatex(-50%)")) && s.css.contains("infinite") {
            add("marquee", format!("@keyframes {name}: an endless horizontal scroll"));
        }
        if name.to_ascii_lowercase().contains("pulse") && s.css.contains("50%") && s.css.to_ascii_lowercase().contains("border-radius: 50%") {
            add("pulsing-dot", format!("@keyframes {name} on a round element"));
        }
    }
    // tracked capitals: uppercase + positive tracking in one rule (an eyebrow or a label)
    for r in &s.rules {
        let up = r.decls.iter().any(|(p, v)| p == "text-transform" && v.eq_ignore_ascii_case("uppercase"));
        let tracked = r.decls.iter().any(|(p, v)| p == "letter-spacing" && em(v).is_some_and(|e| e > 0.02));
        if up && tracked {
            add("hallmark-tracked-caps-label", format!("{}: uppercase with letter-spacing", r.selector));
        }
    }
    let lower_raw = s.raw.to_ascii_lowercase();
    // motion with no reduced-motion fallback; interactive elements with no focus-visible
    let has_motion = !s.keyframes.is_empty() || s.rules.iter().any(|r| r.decls.iter().any(|(p, _)| p == "animation" || p == "animation-name" || p == "transition"));
    if has_motion && !lower_raw.contains("prefers-reduced-motion") {
        add("hallmark-no-reduced-motion", "animations or transitions, and no prefers-reduced-motion block".into());
    }
    if let Some(doc) = &s.doc {
        let interactive = doc.select(&Selector::parse("a[href], button, input, select, textarea, [tabindex]").unwrap()).count();
        if interactive > 0 && !s.css.contains(":focus-visible") {
            add("hallmark-no-focus-visible", format!("{interactive} interactive elements, no :focus-visible style"));
        }
        // headings that skip a level
        let mut last = 0u32;
        for h in doc.select(&Selector::parse("h1, h2, h3, h4, h5, h6").unwrap()) {
            let n: u32 = h.value().name()[1..].parse().unwrap_or(1);
            if last > 0 && n > last + 1 {
                add("skipped-heading", format!("h{last} then h{n}: \"{}\"", h.text().collect::<String>().trim().chars().take(60).collect::<String>()));
            }
            last = n;
        }
        if lower_raw.contains("<marquee") { add("marquee", "a <marquee> element".into()); }
        for img in doc.select(&Selector::parse("img").unwrap()) {
            if img.value().attr("src").is_none_or(|v| v.trim().is_empty() || v.trim() == "#") {
                add("broken-image", "an <img> with no source".into());
            }
        }
        for e in doc.select(&Selector::parse("button, a, li, h1, h2, h3, h4, .icon, [class*=icon]").unwrap()) {
            let t: String = e.text().collect();
            if let Some(c) = t.trim().chars().find(|c| is_emoji(*c)) {
                add("hallmark-emoji-icon", format!("<{}> starts with or holds {c}", e.value().name()));
            }
        }
        // Google Fonts links to an overused face
        for l in doc.select(&Selector::parse("link[href*='fonts.googleapis.com']").unwrap()) {
            let href = l.value().attr("href").unwrap_or("").to_ascii_lowercase().replace('+', " ");
            if let Some(f) = OVERUSED_FONTS.iter().find(|f| href.contains(&format!("family={f}")) && !href.contains(&format!("family={f} ")) ) {
                add("overused-font", format!("Google Fonts: {f}"));
            }
        }
    }
    // ---- the visible text
    let text = &s.text;
    if !text.is_empty() {
        let lower = text.to_lowercase();
        let n_dash = text.matches('\u{2014}').count();
        if n_dash >= 8 && text.chars().count() <= n_dash * 500 {
            add("em-dash-overuse", format!("{n_dash} em dashes in body text"));
        }
        let hits: Vec<&&str> = BUZZWORDS.iter().filter(|b| lower.contains(**b)).collect();
        if !hits.is_empty() {
            add("marketing-buzzword", format!("{} buzzword phrase{}: {}", hits.len(), if hits.len() == 1 { "" } else { "s" },
                hits.iter().take(4).map(|h| format!("\"{h}\"")).collect::<Vec<_>>().join(", ")));
        }
        static NOT_A: OnceLock<Regex> = OnceLock::new();
        static REBUT: OnceLock<Regex> = OnceLock::new();
        let not_a = NOT_A.get_or_init(|| Regex::new(r"\bNot an? [a-z][^.!?]{1,40}[.!]\s+[A-Z][^.!?]{1,60}[.!]").unwrap());
        let rebut = REBUT.get_or_init(|| Regex::new(r"\b[A-Z][^.!?]{4,80}[.!]\s+(?:No|Just)\s+[a-z][^.!?]{2,60}[.!]").unwrap());
        let n = not_a.find_iter(text).count() + rebut.find_iter(text).count();
        if n >= 3 {
            add("aphoristic-cadence", format!("{n} aphoristic constructions"));
        }
        for line in text.lines() {
            if line.matches(" \u{00b7} ").count() >= 2 {
                add("hallmark-middot-meta", format!("\"{}\"", line.trim().chars().take(70).collect::<String>()));
            }
        }
    }

    // ---- the report
    let mut findings = Vec::new();
    for (id, detail) in &found {
        if let Some(a) = ANTIPATTERNS.iter().find(|a: &&Antipattern| a.id == id) {
            findings.push(json!({"id": a.id, "source": "impeccable", "name": a.name, "category": a.category,
                "severity": a.severity.unwrap_or("warning"), "description": a.description, "detail": detail}));
        } else if let Some(f) = FLOOR.iter().find(|f| f.id == id) {
            findings.push(json!({"id": f.id, "source": "hallmark", "name": f.name, "category": "floor", "severity": "error",
                "floor_rule": f.rule, "description": f.description, "detail": detail}));
        }
    }
    let errors = findings.iter().filter(|f| f["severity"] == "error").count();
    let advisory = findings.iter().filter(|f| f["severity"] == "advisory").count();
    let warnings = findings.len() - errors - advisory;
    let mut distinct: Vec<&str> = findings.iter().filter_map(|f| f["id"].as_str()).collect();
    distinct.sort();
    distinct.dedup();
    let score = (100.0 - distinct.iter().map(|id| if id.starts_with("hallmark-") { 8.0 } else { 6.0 }).sum::<f64>()).max(0.0);
    json!({"findings": findings, "count": findings.len(), "errors": errors, "warnings": warnings, "advisory": advisory,
           "score": score, "rules_checked": s.rules.len(),
           "note": "Source-only checks (no rendering): contrast, overflow and layout need a look at the rendered page."})
}

/// The catalog this audit reports against: impeccable's ids (which ones it detects) and Hallmark's floor rules.
pub fn rules() -> Value {
    const DETECTED: &[&str] = &["overused-font", "gradient-text", "ai-color-palette", "repeating-stripes-gradient", "codex-grid-background",
        "bounce-easing", "hard-offset-shadow", "dark-glow", "tiny-text", "justified-text", "all-caps-body", "extreme-negative-tracking",
        "wide-tracking", "tight-leading", "line-length", "side-tab", "marquee", "pulsing-dot", "skipped-heading", "broken-image",
        "em-dash-overuse", "marketing-buzzword", "aphoristic-cadence"];
    json!({
        "impeccable": ANTIPATTERNS.iter().map(|a| json!({"id": a.id, "name": a.name, "category": a.category,
            "detected_here": DETECTED.contains(&a.id), "description": a.description})).collect::<Vec<_>>(),
        "hallmark_floor": FLOOR.iter().map(|f| json!({"id": f.id, "rule": f.rule, "name": f.name, "description": f.description})).collect::<Vec<_>>(),
    })
}

/// The audit as text.
pub fn report(v: &Value) -> String {
    let mut s = format!("Design audit: score {}/100, {} findings ({} floor errors, {} warnings, {} advisory).\n",
                        v["score"], v["count"], v["errors"], v["warnings"], v["advisory"]);
    for f in v["findings"].as_array().into_iter().flatten() {
        s.push_str(&format!("\n[{}] {} ({}): {}\n  {}\n", f["severity"].as_str().unwrap_or(""), f["name"].as_str().unwrap_or(""),
                            f["id"].as_str().unwrap_or(""), f["detail"].as_str().unwrap_or(""), f["description"].as_str().unwrap_or("")));
    }
    s.push_str(&format!("\n{}\n", v["note"].as_str().unwrap_or("")));
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ids(v: &Value) -> Vec<String> {
        v["findings"].as_array().unwrap().iter().map(|f| f["id"].as_str().unwrap().to_string()).collect()
    }

    const SLOP: &str = r#"<!doctype html><html><head><style>
      body { font-family: Inter, sans-serif; overflow-x: hidden; line-height: 1.1 }
      .hero h1 { background: linear-gradient(90deg, #7c3aed, #2563eb); -webkit-background-clip: text; color: transparent }
      .card { border-left: 4px solid #6366f1; border-radius: 12px; box-shadow: 6px 6px 0 #000; transition: all .3s }
      .eyebrow { text-transform: uppercase; letter-spacing: 0.2em; font-size: 11px }
      .btn { animation: bounce 1s cubic-bezier(.68,-0.55,.27,1.55) infinite }
      @keyframes bounce { 50% { top: -4px } }
    </style></head><body>
      <p class="eyebrow">New</p><h1>Supercharge your workflow</h1><h3>Best-in-class speed</h3>
      <button>🚀 Start</button><p>Jan 5 · 4 min read · Design</p></body></html>"#;

    #[test]
    fn a_generic_ai_page_trips_the_expected_rules() {
        let v = audit(SLOP);
        let got = ids(&v);
        for want in ["overused-font", "gradient-text", "ai-color-palette", "side-tab", "hard-offset-shadow", "tiny-text", "wide-tracking",
                     "bounce-easing", "skipped-heading", "marketing-buzzword", "tight-leading",
                     "hallmark-transition-all", "hallmark-overflow-hidden", "hallmark-no-focus-visible", "hallmark-no-reduced-motion",
                     "hallmark-emoji-icon", "hallmark-middot-meta", "hallmark-tracked-caps-label", "hallmark-animated-layout",
                     "hallmark-literal-colour"] {
            assert!(got.iter().any(|g| g == want), "missing {want} in {got:?}");
        }
        assert!(v["score"].as_f64().unwrap() < 20.0);
        assert!(report(&v).contains("Side-tab accent border"));
    }

    #[test]
    fn a_careful_page_is_clean() {
        let page = r#"<!doctype html><html><head><style>
          :root { --ink: #1d1d1b; --paper: #faf7f2; --face: "Söhne", system-ui, sans-serif }
          html, body { overflow-x: clip }
          body { color: var(--ink); background: var(--paper); font-family: var(--face); line-height: 1.55 }
          a:focus-visible { outline: 2px solid var(--ink) }
          .fade { transition: opacity .2s ease }
          @media (prefers-reduced-motion: reduce) { .fade { transition: none } }
        </style></head><body><h1>Field notes</h1><h2>March</h2><p>We rebuilt the kiln.</p><a href="/x">Read</a></body></html>"#;
        let v = audit(page);
        assert!(ids(&v).is_empty(), "{:?}", ids(&v));
        assert_eq!(v["score"], 100.0);
    }

    #[test]
    fn plain_css_is_audited_too_and_media_blocks_are_flattened() {
        let v = audit("@media (min-width: 600px) { p { text-align: justify; font-size: 0.6rem } }");
        let got = ids(&v);
        assert!(got.contains(&"justified-text".to_string()) && got.contains(&"tiny-text".to_string()), "{got:?}");
    }

    #[test]
    fn the_catalog_lists_both_sources() {
        let r = rules();
        assert!(r["impeccable"].as_array().unwrap().len() >= 60);
        assert!(r["hallmark_floor"].as_array().unwrap().iter().any(|f| f["id"] == "hallmark-transition-all"));
    }
}
