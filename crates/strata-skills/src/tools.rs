//! The skill tools as the server offers them (OpenAI function shape: name, description, parameters), and the pure ones
//! run here. The network ones (research_last30days and the content-workflow tools) are declared here and run by the
//! server, which drives its generic web_search / fetch_url / browser tools for them.

use serde_json::{json, Value};
use std::time::Instant;

/// The tools run here, with no network.
pub const PURE: &[&str] = &["use_skill", "humanize_lint", "design_audit", "render_diagram"];
/// The tools the server runs (they need the web or the server's data).
pub const SERVER: &[&str] = &["research_last30days"];

pub fn all_names() -> Vec<&'static str> {
    PURE.iter().chain(SERVER).chain(crate::workflow::TOOL_NAMES).copied().collect()
}

pub fn schemas() -> Vec<Value> {
    let names: Vec<&str> = crate::skills::all().map(|s| s.name).collect();
    let mut v = vec![
        json!({"name": "use_skill", "description": format!(
            "Load a skill's instructions (or one of its parts) to follow them now. The skills: {}. Without a name it lists them with what each is for.",
            names.join(", ")),
            "parameters": {"type": "object", "properties": {
                "name": {"type": "string", "description": "the skill's name"},
                "part": {"type": "string", "description": "optional: one of the skill's parts (reference files), e.g. polish for impeccable"}}}}),
        json!({"name": "humanize_lint", "description": "Score a text for the signs of AI-generated writing and list each tell found (with the humanizer \
             skill's pattern number and the passage), so they can be fixed. Deterministic; it cannot judge meaning.",
            "parameters": {"type": "object", "properties": {"text": {"type": "string", "description": "the text to check"}}, "required": ["text"]}}),
        json!({"name": "design_audit", "description": "Check HTML or CSS source for generic-AI design patterns (impeccable's antipattern catalog) and \
             the Hallmark floor rules: overused fonts, purple gradients, gradient text, side-tab borders, bounce easing, tiny or tracked text, \
             transition: all, missing focus-visible or reduced-motion, emoji icons, buzzwords and more. Source-only: no rendering.",
            "parameters": {"type": "object", "properties": {"source": {"type": "string", "description": "the HTML page or CSS to check"}}, "required": ["source"]}}),
        json!({"name": "render_diagram", "description": format!(
            "Render a diagram to one self-contained HTML file with inline SVG (editorial style, light and dark). Types: {}. \
             Give a spec like {{\"type\":\"process\",\"title\":\"Release\",\"steps\":[{{\"label\":\"Build\"}},{{\"label\":\"Ship\",\"focal\":true}}]}}; \
             mark at most two items \"focal\". Returns where the file was saved.",
            crate::diagram::TYPES.iter().map(|t| t.0).collect::<Vec<_>>().join(", ")),
            "parameters": {"type": "object", "properties": {
                "spec": {"type": "object", "description": "the diagram spec: type, title, subtitle, caption, theme (light/dark/auto) and the type's items"},
                "name": {"type": "string", "description": "optional file name (letters, digits, dashes)"}}, "required": ["spec"]}}),
        json!({"name": "research_last30days", "description": "Gather what was published and said about a topic in the last 30 days: web searches \
             scoped to the month and to Reddit, Hacker News, YouTube and GitHub, Hacker News's public search API, and YouTube's API when a key \
             is configured. Polite: robots.txt obeyed, requests spaced per site; sites that refuse automated access are skipped and named. \
             Returns dated, linked items to read and cite (follow the last30days skill).",
            "parameters": {"type": "object", "properties": {
                "topic": {"type": "string", "description": "what to research"},
                "days": {"type": "integer", "description": "the window, 1 to 90 days (default 30)"},
                "max_items": {"type": "integer", "description": "at most this many dated items (default 25)"}}, "required": ["topic"]}}),
    ];
    v.extend(crate::workflow::schemas());
    v
}

/// The result shape every server tool gives: {ok, text, chars, truncated, ms} (+ data).
pub fn result(ok: bool, text: String, data: Option<Value>, t0: Instant) -> Value {
    let mut v = json!({"ok": ok, "chars": text.chars().count(), "text": if ok { text } else { format!("error: {text}") },
                       "truncated": false, "ms": t0.elapsed().as_millis() as u64});
    if let Some(d) = data { v["data"] = d; }
    v
}

/// Run a pure tool. None: not a pure tool (the server runs it).
pub fn call_pure(name: &str, args: &Value) -> Option<Value> {
    let t0 = Instant::now();
    let arg = |k: &str| args[k].as_str().map(str::trim).filter(|s| !s.is_empty());
    Some(match name {
        "use_skill" => match arg("name") {
            None => {
                let mut t = String::from("The skills (load one with use_skill(name)):\n");
                for s in crate::skills::all() {
                    t.push_str(&format!("\n- {}: {}{}", s.name, s.summary,
                        if s.parts.is_empty() { String::new() } else { format!(" Parts: {}.", s.parts.iter().map(|p| p.0).collect::<Vec<_>>().join(", ")) }));
                }
                result(true, t, Some(crate::skills::catalog()), t0)
            }
            Some(n) => match crate::skills::get(n) {
                None => result(false, format!("there is no skill {n:?}; call use_skill without a name for the list"), None, t0),
                Some(s) => match crate::skills::text(s, arg("part")) {
                    Ok(t) => result(true, format!("<skill name=\"{}\"{}>\n{t}\n</skill>", s.name,
                                                   arg("part").map(|p| format!(" part=\"{p}\"")).unwrap_or_default()), None, t0),
                    Err(e) => result(false, e, None, t0),
                },
            },
        },
        "humanize_lint" => match args["text"].as_str().filter(|t| !t.trim().is_empty()) {
            None => result(false, "give the text".into(), None, t0),
            Some(t) => { let v = crate::humanize::lint(t); result(true, crate::humanize::report(&v), Some(v), t0) }
        },
        "design_audit" => match args["source"].as_str().or(args["html"].as_str()).or(args["css"].as_str()).filter(|t| !t.trim().is_empty()) {
            None => result(false, "give the HTML or CSS source".into(), None, t0),
            Some(t) => { let v = crate::design_audit::audit(t); result(true, crate::design_audit::report(&v), Some(v), t0) }
        },
        "render_diagram" => {
            let spec = if args["spec"].is_object() { args["spec"].clone() } else if args["type"].is_string() { args.clone() } else {
                return Some(result(false, "give spec {type, title, ...}".into(), None, t0));
            };
            match crate::diagram::render(&spec) {
                Ok(html) => result(true, format!("Rendered a {} diagram ({} bytes of HTML).", spec["type"].as_str().unwrap_or(""), html.len()),
                                   Some(json!({"html": html, "type": spec["type"]})), t0),
                Err(e) => result(false, e, None, t0),
            }
        }
        _ => return None,
    })
}

/// A file-safe name for a saved diagram.
pub fn safe_name(s: &str) -> String {
    let n: String = s.chars().map(|c| if c.is_ascii_alphanumeric() { c.to_ascii_lowercase() } else { '-' }).collect();
    let n = n.split('-').filter(|x| !x.is_empty()).collect::<Vec<_>>().join("-");
    if n.is_empty() { "diagram".into() } else { n.chars().take(60).collect() }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_schema_is_named_and_every_name_has_a_schema() {
        let sch = schemas();
        for n in all_names() {
            assert!(sch.iter().any(|s| s["name"] == n), "{n} has a schema");
        }
        for s in &sch {
            assert_eq!(s["parameters"]["type"], "object", "{}", s["name"]);
        }
    }

    #[test]
    fn pure_tools_answer_and_bad_input_is_an_error() {
        let r = call_pure("humanize_lint", &json!({"text": "I hope this helps! Let's dive in."})).unwrap();
        assert_eq!(r["ok"], true);
        assert!(r["text"].as_str().unwrap().contains("Chatbot residue"));
        assert_eq!(call_pure("humanize_lint", &json!({}))
            .unwrap()["ok"], false);
        let r = call_pure("use_skill", &json!({"name": "humanizer"})).unwrap();
        assert!(r["text"].as_str().unwrap().starts_with("<skill name=\"humanizer\">"));
        let r = call_pure("use_skill", &json!({})).unwrap();
        assert!(r["text"].as_str().unwrap().contains("diagram-design"));
        let r = call_pure("render_diagram", &json!({"spec": {"type": "steps", "steps": [{"label": "a"}]}})).unwrap();
        assert!(r["data"]["html"].as_str().unwrap().contains("<svg"));
        assert!(call_pure("research_last30days", &json!({})).is_none());
        assert_eq!(safe_name("My Diagram: v2!"), "my-diagram-v2");
    }
}
