//! `am2strata-run skills | fetch | research`: the skills from a terminal (the web app's Skills tab).
//!
//! The pure tools (list, show, lint, audit, diagram, types) run right here with the same code the server runs, so they
//! work with no server. fetch, research and the content-workflow tools go to the running server (its polite fetch
//! path, its web search, its browser and its keys): POST /api/web/fetch and /api/skills/call.

use clap::Args;
use serde_json::{json, Value};
use std::io::Read;
use std::process::ExitCode;
use std::time::Duration;

#[derive(Args)]
pub struct SkillsOpts {
    /// list | show <name> [--part p] | lint <file or -> | audit <file.html|.css> | diagram <spec.json> --out f.html | types
    /// | call <tool> '<json args>' (any skill tool, on the server)
    pub action: String,
    /// the action's values (a name, a file, a tool and its JSON)
    pub values: Vec<String>,
    /// show: one of the skill's parts
    #[arg(long)]
    pub part: Option<String>,
    /// diagram: where to write the HTML (default: <spec name>.html)
    #[arg(long)]
    pub out: Option<String>,
    /// print the raw JSON
    #[arg(long)]
    pub json: bool,
}

fn read_arg(v: Option<&String>) -> Result<String, String> {
    match v.map(String::as_str) {
        None | Some("-") => { let mut s = String::new(); std::io::stdin().read_to_string(&mut s).map_err(|e| e.to_string())?; Ok(s) }
        Some(p) => std::fs::read_to_string(p).map_err(|e| format!("{p}: {e}")),
    }
}

fn print(r: &Value, json: bool) -> Result<(), String> {
    if json {
        println!("{}", serde_json::to_string_pretty(r).unwrap_or_default());
    } else {
        println!("{}", r["text"].as_str().unwrap_or(""));
    }
    if r["ok"] == true { Ok(()) } else { Err(String::new()) }
}

fn server(action: &str, url: Option<String>, api_key: Option<String>, models_dir: &str) -> (reqwest::blocking::Client, String, Option<String>) {
    let (local_url, local_key) = crate::local_server(models_dir);
    let url = url.or_else(|| std::env::var("AM2STRATA_URL").ok()).unwrap_or(local_url).trim_end_matches('/').to_string();
    let key = api_key.or_else(|| std::env::var("AM2STRATA_API_KEY").ok()).or(local_key);
    eprintln!("[am2strata] {action}: {url}");
    (reqwest::blocking::Client::builder().timeout(Duration::from_secs(600)).build().unwrap(), url, key)
}

fn post(c: &reqwest::blocking::Client, base: &str, key: &Option<String>, path: &str, body: Value) -> Result<Value, String> {
    let mut rb = c.post(format!("{base}{path}")).json(&body);
    if let Some(k) = key { rb = rb.bearer_auth(k); }
    let r = rb.send().map_err(|e| format!("{base} does not answer ({e}); is the server running?"))?;
    let ok = r.status().is_success();
    let j: Value = r.json().unwrap_or_default();
    if ok { Ok(j) } else { Err(j["error"]["message"].as_str().unwrap_or("failed").to_string()) }
}

fn done(r: Result<(), String>) -> ExitCode {
    match r {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => { if !e.is_empty() { eprintln!("{e}"); } ExitCode::from(1) }
    }
}

pub fn skills_cmd(o: SkillsOpts, url: Option<String>, api_key: Option<String>, models_dir: &str) -> ExitCode {
    let pure = |name: &str, args: Value| strata_skills::tools::call_pure(name, &args).unwrap_or_default();
    done((|| -> Result<(), String> {
        match o.action.as_str() {
            "list" => {
                if o.json { println!("{}", serde_json::to_string_pretty(&strata_skills::skills::catalog()).unwrap_or_default()); return Ok(()); }
                for s in strata_skills::skills::all() {
                    println!("{:<16} {}  [{}; {}]", s.name, s.summary, s.licence, s.source);
                }
                Ok(())
            }
            "show" => {
                let n = o.values.first().ok_or("show needs a skill's name (skills list)")?;
                let s = strata_skills::skills::get(n).ok_or_else(|| format!("there is no skill {n:?}"))?;
                println!("{}", strata_skills::skills::text(s, o.part.as_deref())?);
                Ok(())
            }
            "lint" => print(&pure("humanize_lint", json!({"text": read_arg(o.values.first())?})), o.json),
            "audit" => print(&pure("design_audit", json!({"source": read_arg(o.values.first())?})), o.json),
            "types" => {
                for t in strata_skills::diagram::TYPES { println!("{:<11} {}\n            {}", t.0, t.1, t.2); }
                Ok(())
            }
            "diagram" => {
                let src = read_arg(o.values.first())?;
                let spec: Value = serde_json::from_str(&src).map_err(|e| format!("the spec is not JSON: {e}"))?;
                let html = strata_skills::diagram::render(&spec)?;
                let out = o.out.clone().unwrap_or_else(|| format!("{}.html", strata_skills::tools::safe_name(spec["title"].as_str().unwrap_or("diagram"))));
                std::fs::write(&out, html).map_err(|e| format!("{out}: {e}"))?;
                println!("{out}");
                Ok(())
            }
            "call" => {
                let tool = o.values.first().ok_or("call needs a tool name and its JSON arguments")?;
                let args: Value = match o.values.get(1) { Some(a) => serde_json::from_str(a).map_err(|e| format!("the arguments are not JSON: {e}"))?, None => json!({}) };
                let (c, base, key) = server(&format!("skills call {tool}"), url, api_key, models_dir);
                print(&post(&c, &base, &key, "/api/skills/call", json!({"name": tool, "args": args}))?, o.json)
            }
            other => Err(format!("unknown action {other:?}: list, show, lint, audit, diagram, types or call")),
        }
    })())
}

#[derive(Args)]
pub struct FetchOpts {
    /// the page's address
    pub address: String,
    /// text (default), markdown, html or links
    #[arg(long, default_value = "text")]
    pub format: String,
    /// a CSS selector: only the matching elements
    #[arg(long)]
    pub selector: Option<String>,
    /// with --selector: remember what it matched and find it again after the site changes
    #[arg(long)]
    pub adaptive: bool,
    /// 500 to 60000 (default 20000)
    #[arg(long)]
    pub max_chars: Option<u64>,
    #[arg(long)]
    pub json: bool,
}

pub fn fetch_cmd(o: FetchOpts, url: Option<String>, api_key: Option<String>, models_dir: &str) -> ExitCode {
    done((|| {
        let (c, base, key) = server("fetch", url, api_key, models_dir);
        let mut args = json!({"url": o.address, "format": o.format, "adaptive": o.adaptive});
        if let Some(s) = &o.selector { args["selector"] = json!(s); }
        if let Some(m) = o.max_chars { args["max_chars"] = json!(m); }
        print(&post(&c, &base, &key, "/api/web/fetch", args)?, o.json)
    })())
}

#[derive(Args)]
pub struct ResearchOpts {
    /// what to research (quote it)
    pub topic: Vec<String>,
    /// the window in days (1 to 90)
    #[arg(long, default_value_t = 30)]
    pub days: i64,
    /// at most this many dated items
    #[arg(long, default_value_t = 25)]
    pub max_items: u64,
    #[arg(long)]
    pub json: bool,
}

pub fn research_cmd(o: ResearchOpts, url: Option<String>, api_key: Option<String>, models_dir: &str) -> ExitCode {
    done((|| {
        let topic = o.topic.join(" ");
        if topic.trim().is_empty() { return Err("research needs a topic".to_string()); }
        let (c, base, key) = server("research", url, api_key, models_dir);
        print(&post(&c, &base, &key, "/api/skills/call", json!({"name": "research_last30days",
            "args": {"topic": topic, "days": o.days, "max_items": o.max_items}}))?, o.json)
    })())
}

#[derive(Args)]
pub struct WorkflowOpts {
    /// outliers [--lane L] | pick [--day Sat] | factcheck <script.json|text file> [--round 2] | frames <sheet.jpg>
    /// | comments | pieces (the content workflow's tools on the server; none uploads, publishes or posts)
    pub action: String,
    pub values: Vec<String>,
    #[arg(long)]
    pub lane: Option<String>,
    #[arg(long)]
    pub day: Option<String>,
    #[arg(long)]
    pub round: Option<u32>,
    #[arg(long)]
    pub json: bool,
}

pub fn workflow_cmd(o: WorkflowOpts, url: Option<String>, api_key: Option<String>, models_dir: &str) -> ExitCode {
    done((|| {
        let (tool, args) = match o.action.as_str() {
            "outliers" => ("outlier_research", json!({"lane": o.lane})),
            "pick" => ("topic_pick", json!({"day": o.day})),
            "factcheck" | "fact-check" => {
                let f = o.values.first().ok_or("factcheck needs the script's path")?;
                let p = std::fs::canonicalize(f).map_err(|e| format!("{f}: {e}"))?;
                ("fact_check", json!({"path": p, "round": o.round.unwrap_or(1)}))
            }
            "frames" => {
                let f = o.values.first().ok_or("frames needs the contact sheet's path")?;
                let p = std::fs::canonicalize(f).map_err(|e| format!("{f}: {e}"))?;
                ("frame_review", json!({"sheet": p}))
            }
            "comments" => ("comments_read", json!({})),
            "pieces" => ("piece_status", json!({})),
            other => return Err(format!("unknown action {other:?}: outliers, pick, factcheck, frames, comments or pieces")),
        };
        let (c, base, key) = server(&format!("workflow {}", o.action), url, api_key, models_dir);
        print(&post(&c, &base, &key, "/api/skills/call", json!({"name": tool, "args": args}))?, o.json)
    })())
}
