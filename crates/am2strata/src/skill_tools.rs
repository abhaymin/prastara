//! The skills on this server (strata-skills): attached to a chat or an agent run by name or by topic, and their tools
//! offered with them (server_tools.rs) and run in the tool loop (run.rs), over MCP (`/v1/mcp/skills`, skills_api.rs),
//! the web app's Skills tab and `am2strata-run skills | fetch | research`.
//!
//! The pure tools (use_skill, humanize_lint, design_audit, render_diagram) run in strata-skills. The ones that need the
//! web drive this server's generic tools: research_last30days runs web_search and fetch_url (the polite path, which
//! obeys robots.txt and spaces requests per site) and reads the answers; nothing here is a scraper of its own.
//!
//! The run config's `"skills"` block (all optional):
//!   "skills": {"youtube_key": "env:YOUTUBE_API_KEY" | "file:~/.config/prastara/youtube.key",
//!              "auto": true,                       a request that asks for skills without naming one gets them by topic
//!              "workflow": {...}}                  the content workflow (workflow_tools.rs)
//! A key is read when it is used and never logged, printed or sent anywhere but its own API.

use crate::manager::Manager;
use serde_json::{json, Value};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;
use strata_skills::{research, tools};

pub struct SkillServer {
    pub data_dir: PathBuf,
    /// the YouTube Data API key's reference ("env:NAME", "file:PATH" or the key as written)
    youtube_key: Option<String>,
    /// skills picked by topic when a request asks for skills without naming one
    pub auto: bool,
    /// the content workflow's settings (the "workflow" block)
    pub workflow: Value,
    /// this server's own address and key (frame_review's default vision model is this server)
    pub self_base: Option<String>,
    pub self_key: Option<String>,
}

/// Is `name` one of the skill tools?
pub fn is_tool(name: &str) -> bool {
    tools::all_names().contains(&name)
}

impl SkillServer {
    pub fn from_config(rest: &std::collections::BTreeMap<String, Value>, data_dir: PathBuf) -> SkillServer {
        let c = rest.get("skills").cloned().unwrap_or(Value::Null);
        SkillServer {
            data_dir,
            youtube_key: c["youtube_key"].as_str().map(str::trim).filter(|k| !k.is_empty()).map(str::to_string),
            auto: c["auto"].as_bool().unwrap_or(true),
            workflow: c["workflow"].clone(),
            self_base: None,
            self_key: None,
        }
    }

    /// This server's own address and key, for the tools that call its APIs (frame_review's vision model).
    pub fn with_self(mut self, base: String, key: Option<String>) -> SkillServer {
        self.self_base = Some(base);
        self.self_key = key;
        self
    }

    /// The tools for a chat on this server: as `tools`, without frame_review when its vision model is this server
    /// (the chat holds the model; it runs from the CLI, the web app or MCP instead).
    pub fn chat_tools(&self, web: bool) -> Vec<Value> {
        let no_frames = crate::workflow_tools::vision_is_self(self);
        self.tools(web).into_iter().filter(|t| !(no_frames && t["name"] == "frame_review")).collect()
    }

    /// The YouTube key, read now from its reference. None: not configured or not readable (the reason is logged
    /// without the key).
    fn youtube_key(&self) -> Option<String> {
        resolve_secret(self.youtube_key.as_deref()?).map_err(|e| tracing::warn!("skills.youtube_key: {e}")).ok()
    }

    /// Whether each optional key is set (never the key).
    pub fn keys_status(&self) -> Value {
        json!({"youtube_key": {"configured": self.youtube_key.is_some(), "readable": self.youtube_key().is_some(),
               "where": "the run config's skills.youtube_key: \"env:NAME\" or \"file:PATH\" (a file only its owner can read)"}})
    }

    /// The tools to offer: the pure ones always; the web ones when web tools are allowed for the request.
    pub fn tools(&self, web: bool) -> Vec<Value> {
        tools::schemas().into_iter().filter(|t| {
            let n = t["name"].as_str().unwrap_or("");
            web || tools::PURE.contains(&n) || strata_skills::workflow::OFFLINE.contains(&n)
        }).collect()
    }

    /// Run one tool call. `mgr` gives the web and browser tools the network ones drive.
    pub async fn call(&self, mgr: &Arc<Manager>, name: &str, args: &Value) -> Value {
        let t0 = Instant::now();
        if name == "render_diagram" {
            return self.render_diagram(args, t0);
        }
        if let Some(r) = tools::call_pure(name, args) {
            return r;
        }
        match name {
            "research_last30days" => match mgr.web.get() {
                Some(w) => self.research(w, args, t0).await,
                None => tools::result(false, "web tools are not set up on this server".into(), None, t0),
            },
            n if strata_skills::workflow::TOOL_NAMES.contains(&n) => crate::workflow_tools::call(self, mgr, n, args, t0).await,
            _ => tools::result(false, format!("there is no skill tool named {name}"), None, t0),
        }
    }

    /// render_diagram: the HTML saved under <data>/diagrams, its path and address returned (not the whole file).
    fn render_diagram(&self, args: &Value, t0: Instant) -> Value {
        let r = tools::call_pure("render_diagram", args).unwrap_or(Value::Null);
        let Some(html) = r["data"]["html"].as_str() else { return r };
        let dir = self.data_dir.join("diagrams");
        let base = tools::safe_name(args["name"].as_str().or(args["spec"]["title"].as_str()).unwrap_or("diagram"));
        let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
        let file = format!("{base}-{stamp}.html");
        let path = dir.join(&file);
        if let Err(e) = std::fs::create_dir_all(&dir).and_then(|_| std::fs::write(&path, html)) {
            return tools::result(false, format!("the diagram could not be saved: {e}"), None, t0);
        }
        tools::result(true, format!("Saved the {} diagram to {} (open it at /api/skills/diagrams/{file}). It is one self-contained HTML file with inline SVG.",
                                    r["data"]["type"].as_str().unwrap_or(""), path.display(), ),
                      Some(json!({"file": file, "path": path, "url": format!("/api/skills/diagrams/{file}"), "bytes": html.len()})), t0)
    }

    /// research_last30days: the plan's web searches and API reads through the generic tools, then the dated report.
    async fn research(&self, w: &crate::web_tools::WebTools, args: &Value, t0: Instant) -> Value {
        let Some(topic) = args["topic"].as_str().map(str::trim).filter(|t| !t.is_empty()) else {
            return tools::result(false, "give the topic".into(), None, t0);
        };
        let days = args["days"].as_i64().unwrap_or(30).clamp(1, 90);
        let max = args["max_items"].as_u64().unwrap_or(25).clamp(5, 60) as usize;
        let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs() as i64).unwrap_or(0);
        let key = self.youtube_key();
        let mut items = Vec::new();
        let mut skipped: Vec<(String, String)> = Vec::new();
        if self.youtube_key.is_none() {
            skipped.push(("youtube api".into(), "no key configured (skills.youtube_key); YouTube is searched through the web instead".into()));
        }
        for step in research::plan(topic, now, days, key.is_some()) {
            match step.tool {
                "web_search" => {
                    let q = step.args["query"].as_str().unwrap_or("");
                    let n = step.args["max_results"].as_u64().unwrap_or(8) as usize;
                    match w.search(q, n).await {
                        Ok((hits, _)) => {
                            let hv: Vec<Value> = hits.iter().map(|h| json!({"title": h.title, "url": h.url, "snippet": h.snippet})).collect();
                            items.extend(research::from_hits(step.source, &hv, now));
                        }
                        Err(e) => skipped.push((format!("web search ({})", step.source), e)),
                    }
                }
                _ => {
                    let mut url = step.args["url"].as_str().unwrap_or("").to_string();
                    let secret = if step.args["key_param"] == "youtube" { key.clone() } else { None };
                    if let Some(k) = &secret {
                        url.push_str("&key=");
                        url.push_str(k);
                    }
                    let redact = |s: String| match &secret { Some(k) => s.replace(k.as_str(), "***"), None => s };
                    match w.polite_get(&url, step.official_api).await {
                        Ok(f) => match serde_json::from_str::<Value>(&f.body) {
                            Ok(v) => items.extend(match step.source {
                                "hackernews" => research::parse_hn(&v),
                                "reddit" => research::parse_reddit(&v),
                                "youtube" => research::parse_youtube(&v),
                                _ => vec![],
                            }),
                            Err(_) => skipped.push((format!("{} api", step.source), "the answer was not JSON".into())),
                        },
                        Err(e) => skipped.push((format!("{} api", step.source), redact(e))),
                    }
                }
            }
        }
        let rep = research::report(topic, items, &skipped, now, days, max);
        let text = rep["text"].as_str().unwrap_or("").to_string();
        tools::result(true, text, Some(rep), t0)
    }
}

/// A secret from its reference: "env:NAME", "file:PATH" (the file must be its owner's alone) or the value as written.
pub fn resolve_secret(r: &str) -> Result<String, String> {
    if let Some(n) = r.strip_prefix("env:") {
        return std::env::var(n).ok().map(|v| v.trim().to_string()).filter(|v| !v.is_empty())
            .ok_or_else(|| format!("the environment variable {n} is not set"));
    }
    if let Some(p) = r.strip_prefix("file:") {
        let path = crate::expand_path(p);
        crate::remote::config::private_enough(&path)?;
        return std::fs::read_to_string(&path).map(|t| t.trim().to_string()).ok().filter(|t| !t.is_empty())
            .ok_or_else(|| format!("{} is missing or empty", path.display()));
    }
    Ok(r.to_string())
}

/// The text of a message's content (a string, or text parts).
fn content_text(c: &Value) -> String {
    crate::memory::content_text(c)
}

/// The skills a request attaches: `"strata_skills"` = a name, a list of names, or true / "auto" (picked by topic from
/// the last user message). A client profile with the set "skills" gets them by topic.
pub fn requested(req: &Value, messages: &[Value], profile_auto: bool) -> Vec<&'static str> {
    let flag = req.get("strata_skills");
    let names: Vec<&'static str> = match flag {
        Some(Value::String(s)) if s != "auto" && !s.is_empty() => s.split(',').filter_map(|n| strata_skills::skills::get(n).map(|s| s.name)).collect(),
        Some(Value::Array(a)) => a.iter().filter_map(|n| n.as_str().and_then(strata_skills::skills::get).map(|s| s.name)).collect(),
        Some(Value::Bool(true)) | Some(Value::String(_)) => auto_pick(messages),
        _ if profile_auto => auto_pick(messages),
        _ => vec![],
    };
    let mut out = Vec::new();
    for n in names { if !out.contains(&n) { out.push(n); } }
    out
}

fn auto_pick(messages: &[Value]) -> Vec<&'static str> {
    let last = messages.iter().rev().find(|m| m["role"] == "user").map(|m| content_text(&m["content"])).unwrap_or_default();
    strata_skills::skills::pick(&last, 1, 1)
}

/// Is a request asking for skills at all?
pub fn asked(req: &Value) -> bool {
    req.get("strata_skills").is_some_and(|v| !v.is_null() && v != &Value::Bool(false) && v.as_str() != Some(""))
}

/// Add the skills' block to the system prompt (into the first system message, or a new one first).
pub fn attach(messages: &mut Vec<Value>, names: &[&str]) {
    if names.is_empty() {
        return;
    }
    let block = strata_skills::skills::system_block(names);
    match messages.first_mut().filter(|m| m["role"] == "system" || m["role"] == "developer") {
        Some(m) => match &mut m["content"] {
            Value::String(s) => { s.push_str("\n\n"); s.push_str(&block); }
            Value::Array(a) => a.push(json!({"type": "text", "text": block})),
            other => *other = Value::String(block),
        },
        None => messages.insert(0, json!({"role": "system", "content": block})),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn skills_are_attached_by_name_list_or_topic() {
        let msgs = vec![json!({"role": "user", "content": "please draw a flowchart of signup"})];
        assert_eq!(requested(&json!({"strata_skills": "humanizer"}), &msgs, false), vec!["humanizer"]);
        assert_eq!(requested(&json!({"strata_skills": ["impeccable", "nope", "impeccable"]}), &msgs, false), vec!["impeccable"]);
        assert_eq!(requested(&json!({"strata_skills": true}), &msgs, false), vec!["diagram-design"]);
        assert_eq!(requested(&json!({"strata_skills": "auto"}), &msgs, false), vec!["diagram-design"]);
        assert!(requested(&json!({}), &msgs, false).is_empty());
        assert_eq!(requested(&json!({}), &msgs, true), vec!["diagram-design"]);
        assert!(asked(&json!({"strata_skills": true})) && !asked(&json!({"strata_skills": false})) && !asked(&json!({})));
    }

    #[test]
    fn the_block_goes_into_the_system_message() {
        let mut m = vec![json!({"role": "system", "content": "Be brief."}), json!({"role": "user", "content": "hi"})];
        attach(&mut m, &["humanizer"]);
        assert!(m[0]["content"].as_str().unwrap().starts_with("Be brief.\n\n") && m[0]["content"].as_str().unwrap().contains("<skill name=\"humanizer\""));
        let mut m = vec![json!({"role": "user", "content": "hi"})];
        attach(&mut m, &["humanizer"]);
        assert_eq!(m[0]["role"], "system");
        assert_eq!(m.len(), 2);
    }

    #[test]
    fn secrets_resolve_from_env_and_never_echo() {
        // an environment variable every test process has (tests never change the environment)
        let home = std::env::var("HOME").unwrap_or_default();
        assert_eq!(resolve_secret("env:HOME").unwrap(), home.trim());
        let e = resolve_secret("env:AM2_SKILLS_NO_SUCH").unwrap_err();
        assert!(e.contains("AM2_SKILLS_NO_SUCH"));
        let s = SkillServer::from_config(&[("skills".to_string(), json!({"youtube_key": "env:HOME"}))].into_iter().collect(), std::env::temp_dir());
        let st = s.keys_status().to_string();
        assert!(st.contains("\"readable\":true") && !st.contains(&home), "{st}");
    }

    #[test]
    fn a_diagram_is_saved_not_returned_whole() {
        let dir = std::env::temp_dir().join(format!("am2-skills-{}", uuid::Uuid::new_v4().simple()));
        let s = SkillServer::from_config(&Default::default(), dir.clone());
        let r = s.render_diagram(&json!({"spec": {"type": "steps", "title": "Set Up", "steps": [{"label": "a"}]}}), Instant::now());
        assert_eq!(r["ok"], true, "{r}");
        let file = r["data"]["file"].as_str().unwrap();
        assert!(file.starts_with("set-up-") && file.ends_with(".html"));
        assert!(std::fs::read_to_string(dir.join("diagrams").join(file)).unwrap().contains("<svg"));
        assert!(!r["text"].as_str().unwrap().contains("<svg"));
        let _ = std::fs::remove_dir_all(dir);
    }
}
