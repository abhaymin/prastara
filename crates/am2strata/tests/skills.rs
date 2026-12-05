//! The skills on a running test server: /api/skills, a tool call, the MCP endpoint (tools and prompts), and the CLI
//! (`am2strata-run skills ...`), offline. The network tools (research, fetch of a real site) are #[ignore]d.

mod common;

use common::*;
use serde_json::json;

fn run(server: &Server, cmd: &str, args: &[&str]) -> (bool, String, String) {
    let mut full: Vec<String> = vec![cmd.into(), "--models-dir".into(), server.dir.to_string_lossy().into_owned(), "--url".into(), server.base.clone(),
                                     "--api-key".into(), KEY.into()];
    for a in args { full.push(a.to_string()); }
    let o = std::process::Command::new(env!("CARGO_BIN_EXE_am2strata-run")).args(&full).output().expect("am2strata-run");
    (o.status.success(), String::from_utf8_lossy(&o.stdout).into_owned(), String::from_utf8_lossy(&o.stderr).into_owned())
}

#[test]
fn the_catalog_a_tool_call_and_mcp() {
    let s = Server::start(&[Model::default()], &[ids("x")], json!({}));
    let (code, cat) = s.get("/api/skills", true);
    assert_eq!(code, 200, "{cat}");
    for n in ["hallmark", "humanizer", "impeccable", "diagram-design", "last30days"] {
        assert!(cat["skills"].as_array().unwrap().iter().any(|k| k["name"] == n), "{n} listed");
    }
    assert_eq!(s.get("/api/skills", false).0, 401, "the key is needed");

    let (code, r) = s.post("/api/skills/call", &json!({"name": "humanize_lint", "args": {"text": "Great question! Let's dive in."}}));
    assert_eq!(code, 200);
    assert_eq!(r["ok"], true);
    assert!(r["data"]["tells"].as_array().unwrap().iter().any(|t| t["id"] == "chatbot-residue"), "{r}");

    let (code, r) = s.post("/api/skills/call", &json!({"name": "render_diagram", "args": {"spec": {"type": "process", "title": "T", "steps": [{"label": "a"}]}}}));
    assert_eq!((code, &r["ok"]), (200, &json!(true)), "{r}");
    let url = r["data"]["url"].as_str().unwrap();
    let page = reqwest::blocking::Client::new().get(format!("{}{url}", s.base)).bearer_auth(KEY).send().unwrap();
    assert!(page.headers().get("content-security-policy").unwrap().to_str().unwrap().contains("sandbox"));
    assert!(page.text().unwrap().contains("<svg"));

    let (_, r) = s.get("/api/skills/impeccable?part=polish", true);
    assert!(r["text"].as_str().unwrap().len() > 100);

    // MCP: tools and the skills as prompts
    let (_, r) = s.post("/v1/mcp/skills", &json!({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}));
    assert_eq!(r["result"]["serverInfo"]["name"], "am2strata-skills");
    let (_, r) = s.post("/v1/mcp/skills", &json!({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}));
    let tools: Vec<&str> = r["result"]["tools"].as_array().unwrap().iter().filter_map(|t| t["name"].as_str()).collect();
    assert!(tools.contains(&"design_audit") && tools.contains(&"use_skill"), "{tools:?}");
    let (_, r) = s.post("/v1/mcp/skills", &json!({"jsonrpc": "2.0", "id": 3, "method": "tools/call",
        "params": {"name": "design_audit", "arguments": {"source": "p { text-align: justify }"}}}));
    assert_eq!(r["result"]["isError"], false, "{r}");
    assert!(r["result"]["content"][0]["text"].as_str().unwrap().contains("justified-text"));
    let (_, r) = s.post("/v1/mcp/skills", &json!({"jsonrpc": "2.0", "id": 4, "method": "prompts/get", "params": {"name": "humanizer"}}));
    assert!(r["result"]["messages"][0]["content"]["text"].as_str().unwrap().contains("humanize_lint"));
}

#[test]
fn the_cli_lints_audits_and_draws_offline_and_calls_the_server() {
    let s = Server::start(&[Model::default()], &[ids("x")], json!({}));
    let dir = s.dir.clone();
    let text = dir.join("draft.txt");
    std::fs::write(&text, "I hope this helps! This is not just a tool, but a testament.").unwrap();
    let (ok, out, err) = run(&s, "skills", &["lint", text.to_str().unwrap()]);
    assert!(out.contains("Chatbot residue"), "{out} {err}");
    assert!(ok, "the lint succeeds (it found tells; that is not a failure)");
    let spec = dir.join("spec.json");
    std::fs::write(&spec, r#"{"type":"timeline","title":"Plan","events":[{"date":"Jan","label":"a"}]}"#).unwrap();
    let out_html = dir.join("plan.html");
    let (ok, _, err) = run(&s, "skills", &["diagram", spec.to_str().unwrap(), "--out", out_html.to_str().unwrap()]);
    assert!(ok, "{err}");
    assert!(std::fs::read_to_string(&out_html).unwrap().contains("<svg"));
    let (ok, out, _) = run(&s, "skills", &["list"]);
    assert!(ok && out.contains("diagram-design"));
    let (ok, out, err) = run(&s, "skills", &["call", "use_skill", r#"{"name":"last30days"}"#]);
    assert!(ok && out.contains("<skill name=\"last30days\">"), "{out} {err}");
}

/// Live: research a topic through the real web (search engines, Hacker News's API). Run by hand.
#[test]
#[ignore]
fn research_live() {
    let s = Server::start(&[Model::default()], &[ids("x")], json!({}));
    let (ok, out, err) = run(&s, "research", &["rust", "programming", "--days", "30"]);
    println!("{out}\n{err}");
    assert!(ok && out.contains("Dated items in the window"));
}
