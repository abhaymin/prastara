//! Growing Mula as commands: branch (native MXFP4, recorded for the merge), merge-branches, grow, heal.

mod common;

use std::path::Path;
use std::process::Command;

use serde_json::Value;

fn run(args: &[&str]) -> (Vec<Value>, bool) {
    let out = Command::new(env!("CARGO_BIN_EXE_am2strata-workshop")).arg("--json").args(args).output().unwrap();
    let events = String::from_utf8_lossy(&out.stdout).lines().map(|l| serde_json::from_str(l).unwrap_or_else(|_| panic!("not a JSON event: {l}"))).collect();
    (events, out.status.success())
}

fn p(path: &Path) -> &str {
    path.to_str().unwrap()
}

fn done(events: &[Value]) -> &Value {
    events.iter().find(|e| e["event"] == "done").unwrap_or_else(|| panic!("no done event: {events:#?}"))
}

const SMALL: [&str; 12] = ["--rank", "4", "--lr", "0.02", "--max-len", "64", "--accumulation", "2", "--epochs", "1", "--threads", "2"];

#[test]
fn branch_merge_branches_grow_and_heal_run_as_commands() {
    let (root, model, data) = common::model_and_data("mula-cli");
    let (a, b) = (root.join("colours"), root.join("shades"));
    for dir in [&a, &b] {
        let mut args = vec!["branch", "--model", p(&model), "--data", p(&data), "--out", p(dir), "--hours", "1"];
        args.extend(SMALL);
        let (ev, ok) = run(&args);
        assert!(ok, "{ev:#?}");
        assert_eq!(done(&ev)["kind"], "mula-branch");
        let logs: Vec<&str> = ev.iter().filter_map(|e| e["message"].as_str()).collect();
        assert!(logs.iter().any(|l| l.starts_with("step-0 check: ")), "{logs:#?}");
        assert!(logs.iter().any(|l| l.starts_with("native mxfp4: ")), "{logs:#?}");
        let cfg: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("adapter_config.json")).unwrap()).unwrap();
        assert_eq!(cfg["prastara_branch"]["name"], dir.file_name().unwrap().to_str().unwrap());
        assert_eq!(cfg["lora_dropout"], 0.0);
        let targets: Vec<&str> = cfg["target_modules"].as_array().unwrap().iter().filter_map(|t| t.as_str()).collect();
        assert!(targets.contains(&"gate_proj") && targets.contains(&"down_proj") && !targets.contains(&"q_proj"), "{targets:?}");
    }
    let one = root.join("mula-1.gguf");
    let (ev, ok) = run(&["merge-branches", p(&model), "--branch", p(&a), "--out", p(&one), "--top-k", "1", "--centroid-rows", "4", "--max-len", "64",
                         "--base-dtype", "f32", "--pre-tokenizer", "gpt-2"]);
    assert!(ok, "{ev:#?}");
    assert_eq!(done(&ev)["experts"], serde_json::json!(["colours"]));
    let two = root.join("mula-2.gguf");
    let (ev, ok) = run(&["grow", p(&one), "--root", p(&model), "--branch", p(&b), "--out", p(&two), "--top-k", "2", "--centroid-rows", "4", "--max-len", "64",
                         "--base-dtype", "f32"]);
    assert!(ok, "{ev:#?}");
    assert_eq!(done(&ev)["experts"], serde_json::json!(["colours", "shades"]));
    assert_eq!(strata_gguf::Gguf::open(&two).unwrap().arch_u64("expert_count"), Some(2));
    // a top-k above the experts is refused before anything is written
    let (ev, ok) = run(&["merge-branches", p(&model), "--branch", p(&a), "--out", p(&root.join("bad.gguf")), "--top-k", "3", "--pre-tokenizer", "gpt-2"]);
    assert!(!ok && ev.iter().any(|e| e["event"] == "error" && e["message"].as_str().unwrap().contains("--top-k 3")), "{ev:#?}");

    let healed = root.join("healed");
    let heal_ad = root.join("heal-adapter");
    let mut args = vec!["heal", "--model", p(&model), "--data", p(&data), "--out", p(&heal_ad), "--merged", p(&healed)];
    args.extend(SMALL);
    let (ev, ok) = run(&args);
    assert!(ok, "{ev:#?}");
    assert_eq!(done(&ev)["kind"], "hf-model");
    assert!(healed.join("config.json").exists());
}
