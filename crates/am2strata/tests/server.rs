//! The server end to end against the mock engine: both APIs, streaming, reasoning, tool calls, stop strings,
//! pictures, model switching, client disconnects, refusals and the web app. No GPU needed.

mod common;

use common::*;
use serde_json::{json, Value};
use std::time::{Duration, Instant};

fn user(text: &str) -> Value {
    json!({"role": "user", "content": text})
}

#[test]
fn health_models_and_auth() {
    let s = Server::start(&[Model::default(), Model { id: "mock-b", ..Model::default() }], &[ids("hi")], json!({}));
    let (c, h) = s.get("/health", false);
    assert_eq!(c, 200);
    assert_eq!(h["model"], "Mock mock-a");
    assert_eq!(h["loaded"], true);
    assert_eq!(h["images"], true);
    assert_eq!(s.get("/v1/models", false).0, 401, "the API needs the key");
    let (c, m) = s.get("/v1/models", true);
    assert_eq!(c, 200);
    let names: Vec<&str> = m["data"].as_array().unwrap().iter().map(|x| x["id"].as_str().unwrap()).collect();
    assert_eq!(names, ["mock-a"], "only what a request can reach");
    assert_eq!((&m["data"][0]["loaded"], &m["data"][0]["context_length"]), (&json!(true), &json!(8192)));
    let (_, l) = s.get("/api/models", true);
    assert_eq!(l["models"][0]["current"], true);
    assert_eq!(l["models"][1]["current"], false);
}

#[test]
fn openai_sends_the_verified_prompt_and_returns_reasoning_and_content() {
    let s = Server::start(&[Model::default()], &[ids("I add them.\n</think>\n\nThe answer is 4.")], json!({}));
    let req = json!({"messages": [user("What is 2+2?")], "max_tokens": 100});
    let (c, r) = s.post("/v1/chat/completions", &req);
    assert_eq!(c, 200, "{r}");
    let m = &r["choices"][0]["message"];
    assert_eq!(m["reasoning_content"], "I add them.\n");
    assert_eq!(m["content"], "The answer is 4.");
    assert_eq!(r["choices"][0]["finish_reason"], "stop");
    assert_eq!(r["usage"]["completion_tokens"], ids("I add them.\n</think>\n\nThe answer is 4.").len());
    let gen = s.gen_lines();
    assert_eq!(gen.len(), 1);
    assert!(gen[0].starts_with("GEN 100 "), "{}", gen[0]);
    assert_eq!(line_ids(&gen[0]), expected_prompt(&req), "the token ids sent to the engine");
}

#[test]
fn model_card_sampling_applies_only_when_the_request_sets_none() {
    let m = Model { arch: Some("qwen35moe"), ..Model::default() };
    let s = Server::start(&[m], &[ids("ok")], json!({}));
    s.post("/v1/chat/completions", &json!({"messages": [user("x")], "max_tokens": 5}));
    s.post("/v1/chat/completions", &json!({"messages": [user("x")], "max_tokens": 5, "chat_template_kwargs": {"enable_thinking": false}}));
    s.post("/v1/chat/completions", &json!({"messages": [user("x")], "max_tokens": 5, "temperature": 0}));
    let g = s.gen_lines();
    assert!(g[0].contains(" temperature=1.0 top_p=0.95 top_k=20 penalty_present=1.5 penalty_last_n=64 "), "thinking: {}", g[0]);
    assert!(g[1].contains(" temperature=0.7 top_p=0.8 top_k=20 penalty_present=1.5 "), "instruct: {}", g[1]);
    assert!(!g[2].contains("temperature="), "temperature 0 is greedy: {}", g[2]);
}

#[test]
fn openai_stream_chunks_and_usage() {
    let s = Server::start(&[Model::default()], &[ids("Thinking.\n</think>\n\nred, green, blue")], json!({}));
    let ev = s.stream("/v1/chat/completions", &json!({"messages": [user("Three colors?")], "stream": true}));
    assert_eq!(ev.last().unwrap().1, "[DONE]");
    let deltas: Vec<&Value> = ev.iter().filter_map(|(_, v)| v.get("choices").map(|c| &c[0]["delta"])).collect();
    let content: String = deltas.iter().filter_map(|d| d["content"].as_str()).collect();
    let reasoning: String = deltas.iter().filter_map(|d| d["reasoning_content"].as_str()).collect();
    assert_eq!(content, "red, green, blue");
    assert_eq!(reasoning, "Thinking.\n");
    let last = &ev[ev.len() - 2].1;
    assert_eq!(last["choices"][0]["finish_reason"], "stop");
    assert!(last["usage"]["completion_tokens"].as_u64().unwrap() > 0);
    assert!(last.get("timings").is_some());
}

const CALL: &str = "\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\nPune\n</parameter>\n</function>\n</tool_call>";

fn weather_openai() -> Value {
    json!({"type": "function", "function": {"name": "get_weather", "description": "Weather.",
           "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}})
}

#[test]
fn openai_tool_calls_whole_and_streamed() {
    let reply = ids(&format!("Need the tool.\n</think>{CALL}"));
    let s = Server::start(&[Model::default()], &[reply.clone(), reply], json!({}));
    let req = json!({"messages": [user("Weather in Pune?")], "tools": [weather_openai()]});
    let (c, r) = s.post("/v1/chat/completions", &req);
    assert_eq!(c, 200, "{r}");
    assert_eq!(r["choices"][0]["finish_reason"], "tool_calls");
    let call = &r["choices"][0]["message"]["tool_calls"][0];
    assert_eq!(call["function"]["name"], "get_weather");
    assert_eq!(serde_json::from_str::<Value>(call["function"]["arguments"].as_str().unwrap()).unwrap(), json!({"city": "Pune"}));

    let mut sreq = req.clone();
    sreq["stream"] = json!(true);
    let ev = s.stream("/v1/chat/completions", &sreq);
    let pieces = ev.iter().filter_map(|(_, v)| v.get("choices")).filter(|c| c[0]["delta"].get("tool_calls").is_some()).count();
    assert!(pieces > 2, "the call streamed in pieces ({pieces})");
    let args: String = ev
        .iter()
        .filter_map(|(_, v)| v.get("choices"))
        .flat_map(|c| c[0]["delta"]["tool_calls"].as_array().cloned().unwrap_or_default())
        .filter_map(|t| t["function"]["arguments"].as_str().map(str::to_owned))
        .collect();
    assert_eq!(serde_json::from_str::<Value>(&args).unwrap(), json!({"city": "Pune"}), "pieces join to the arguments");
    let fin: Vec<&Value> = ev.iter().filter_map(|(_, v)| v.get("choices")).map(|c| &c[0]["finish_reason"]).filter(|f| !f.is_null()).collect();
    assert_eq!(fin, [&json!("tool_calls")]);
}

#[test]
fn anthropic_text_tool_use_and_stream_events() {
    let s = Server::start(
        &[Model::default()],
        &[ids("Bonjour!"), ids(&format!("Checking.{CALL}")), ids("Salut!")],
        json!({}),
    );
    let (c, r) = s.post("/v1/messages", &json!({"model": "x", "max_tokens": 50, "thinking": {"type": "disabled"},
                                                 "messages": [user("Hello in French?")]}));
    assert_eq!(c, 200, "{r}");
    assert_eq!(r["type"], "message");
    assert_eq!(r["content"][0], json!({"type": "text", "text": "Bonjour!"}));
    assert_eq!(r["stop_reason"], "end_turn");

    let tools = json!([{"name": "get_weather", "description": "Weather.",
                        "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}}}]);
    let (_, r) = s.post("/v1/messages", &json!({"model": "x", "max_tokens": 200, "thinking": {"type": "disabled"},
                                                 "messages": [user("Weather?")], "tools": tools}));
    assert_eq!(r["stop_reason"], "tool_use", "{r}");
    let tu: Vec<&Value> = r["content"].as_array().unwrap().iter().filter(|b| b["type"] == "tool_use").collect();
    assert_eq!(tu[0]["name"], "get_weather");
    assert_eq!(tu[0]["input"], json!({"city": "Pune"}));

    let ev = s.stream("/v1/messages", &json!({"model": "x", "max_tokens": 50, "stream": true, "thinking": {"type": "disabled"},
                                               "messages": [user("Hi")]}));
    let names: Vec<&str> = ev.iter().map(|(n, _)| n.as_str()).filter(|n| *n != "ping").collect();
    assert_eq!(names.first(), Some(&"message_start"));
    assert_eq!(names.last(), Some(&"message_stop"));
    assert!(names.contains(&"content_block_start") && names.contains(&"content_block_delta") && names.contains(&"message_delta"));
    let text: String = ev.iter().filter_map(|(_, v)| v["delta"]["text"].as_str()).collect();
    assert_eq!(text, "Salut!");
}

#[test]
fn count_tokens_matches_the_prompt() {
    let s = Server::start(&[Model::default()], &[ids("x")], json!({}));
    let (c, r) = s.post("/v1/messages/count_tokens", &json!({"model": "x", "messages": [user("How many tokens is this?")]}));
    assert_eq!(c, 200);
    assert!(r["input_tokens"].as_u64().unwrap() > 5);
}

#[test]
fn stop_strings_cut_the_answer_and_stop_the_engine() {
    let s = Server::start(&[Model::default()], &[ids("1 2 3 4 5 6 7 8 9")], json!({"delay_ms": 20}));
    let (_, r) = s.post("/v1/chat/completions", &json!({"messages": [user("count")], "stop": [" 5"],
                                                         "chat_template_kwargs": {"enable_thinking": false}}));
    assert_eq!(r["choices"][0]["message"]["content"], "1 2 3 4");
    assert_eq!(r["choices"][0]["finish_reason"], "stop");
    std::thread::sleep(std::time::Duration::from_millis(300));
    assert!(s.commands().iter().any(|c| c == "STOP"), "the engine was told to stop: {:?}", s.commands());
}

#[test]
fn pictures_go_through_the_encoder_and_geni() {
    let s = Server::start(&[Model::default()], &[ids("A red and a blue square.")], json!({}));
    let req = json!({"messages": [{"role": "user", "content": [
        {"type": "text", "text": "What is this?"}, {"type": "image_url", "image_url": {"url": png()}}]}],
        "chat_template_kwargs": {"enable_thinking": false}});
    let (c, r) = s.post("/v1/chat/completions", &req);
    assert_eq!(c, 200, "{r}");
    assert_eq!(r["choices"][0]["message"]["content"], "A red and a blue square.");
    let cmds = s.commands();
    assert!(cmds.iter().any(|c| c.starts_with("VISION ENC ")), "the picture was encoded: {cmds:?}");
    let geni = s.gen_lines().into_iter().find(|l| l.starts_with("GENI")).expect("a GENI line");
    let pad = common::tokenizer().token_id("<|image_pad|>").unwrap();
    assert!(geni.contains(&format!(" image_pad={pad} ")), "{geni}");
    assert!(geni.contains(" img_keys="), "{geni}");
    let n_pads = line_ids(&geni).iter().filter(|t| **t == pad).count();
    assert_eq!(n_pads, 4, "one placeholder per image token (the mock encoder reports 4)");
}

#[test]
fn switching_models_stops_one_engine_and_starts_the_other() {
    let s = Server::start(&[Model::default(), Model { id: "mock-b", vision: false, ..Model::default() }], &[ids("a")], json!({}));
    let (c, r) = s.post("/api/models/load", &json!({"model": "mock-b"}));
    assert_eq!(c, 200, "{r}");
    assert_eq!(r["status"], "loaded");
    assert_eq!(s.get("/health", false).1["model"], "Mock mock-b");
    assert!(s.commands().iter().any(|c| c == "QUIT"), "the first engine was asked to quit");
    let (c, _) = s.post("/v1/chat/completions", &json!({"messages": [user("hi")]}));
    assert_eq!(c, 200);
    let (c, r) = s.post("/api/models/load", &json!({"model": "no-such-model"}));
    assert_eq!(c, 400);
    assert!(r["error"]["message"].as_str().unwrap().contains("no installed model"));
}

#[test]
fn a_client_that_leaves_stops_the_engine_and_the_next_request_runs() {
    let long: Vec<u32> = std::iter::repeat_n(ids("word ")[0], 400).collect();
    let s = Server::start(&[Model::default()], &[long, ids("next")], json!({"delay_ms": 10}));
    let resp = reqwest::blocking::Client::new()
        .post(format!("{}/v1/chat/completions", s.base))
        .bearer_auth(KEY)
        .json(&json!({"messages": [user("essay")], "stream": true, "chat_template_kwargs": {"enable_thinking": false}}))
        .send()
        .unwrap();
    let mut buf = [0u8; 512];
    use std::io::Read;
    let mut r = resp;
    let _ = r.read(&mut buf);
    drop(r); // hang up mid-answer
    std::thread::sleep(std::time::Duration::from_millis(500));
    assert!(s.commands().iter().any(|c| c == "STOP"), "STOP after the client left");
    let t0 = std::time::Instant::now();
    let (c, r) = s.post("/v1/chat/completions", &json!({"messages": [user("again")], "chat_template_kwargs": {"enable_thinking": false}}));
    assert_eq!(c, 200, "{r}");
    assert_eq!(r["choices"][0]["message"]["content"], "next");
    assert!(t0.elapsed().as_secs() < 3, "the next request did not wait for the abandoned one");
}

#[test]
fn refusals_are_400s() {
    let s = Server::start(&[Model { context: 64, ..Model::default() }], &[ids("x")], json!({}));
    let (c, r) = s.post("/v1/chat/completions", &json!({"messages": [user("hi")], "max_tokens": 5000}));
    assert_eq!(c, 400);
    assert!(r["error"]["message"].as_str().unwrap().contains("exceeds the context"), "{r}");
    let (c, _) = s.post("/v1/chat/completions", &json!({"messages": "not json"}));
    assert_eq!(c, 400);
    let (c, _) = s.post("/v1/chat/completions", &json!({"messages": [user("x")], "reasoning_effort": "turbo"}));
    assert_eq!(c, 400);
}

#[test]
fn video_without_ffmpeg_says_how_to_fix_it() {
    // no ffmpeg and no media engine to decode MP4 itself: the refusal says how to fix it
    let s = Server::start(&[Model::default()], &[ids("x")], json!({"no_media": true, "env": {"AM2_TEST_NO_FFMPEG": "1"}}));
    let (c, r) = s.post("/v1/chat/completions", &json!({"messages": [{"role": "user", "content": [
        {"type": "text", "text": "Describe"}, {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,AAAA"}}]}]}));
    assert_eq!(c, 400);
    assert!(r["error"]["message"].as_str().unwrap().contains("ffmpeg"));
}

#[test]
fn web_app_is_served() {
    let s = Server::start(&[Model::default()], &[ids("x")], json!({}));
    let page = reqwest::blocking::get(format!("{}/", s.base)).unwrap().text().unwrap();
    assert!(page.contains("PolyStrata test page"));
    let (c, m) = s.get("/mcp", true);
    assert_eq!((c, m["tools"].as_u64()), (200, Some(0)));
}

#[test]
fn a_thinking_budget_wraps_up_and_the_answer_follows() {
    let long: Vec<u32> = std::iter::repeat_n(ids(" hmm")[0], 60).collect();
    // the engine still writing when the budget is reached (no delay: it may have finished, with nothing to STOP)
    let s = Server::start(&[Model::default()], &[long, ids("Answer: 4.")], json!({"delay_ms": 5}));
    let (c, r) = s.post("/v1/chat/completions", &json!({"messages": [user("2+2?")], "max_tokens": 200,
                                                         "reasoning_budget_tokens": 10}));
    assert_eq!(c, 200, "{r}");
    let m = &r["choices"][0]["message"];
    assert!(m["reasoning_content"].as_str().unwrap().contains("I have thought about this long enough"), "{m}");
    assert_eq!(m["content"], "Answer: 4.");
    let gens = s.gen_lines();
    assert_eq!(gens.len(), 2, "a second pass after the wrap-up: {gens:?}");
    let first = line_ids(&gens[0]);
    let second = line_ids(&gens[1]);
    assert!(second.starts_with(&first), "the second pass continues the first one's prefix");
    let wrap = ids("\n\nI have thought about this long enough; time to give my answer.\n</think>\n\n");
    assert!(second.ends_with(&wrap), "the wrap-up ends the second pass's prompt");
    assert_eq!(second.len(), first.len() + 10 + wrap.len(), "ten thought tokens, then the wrap-up");
    assert!(s.commands().iter().any(|c| c == "STOP"), "the first pass was stopped at the budget");
}

#[test]
fn tool_choice_forces_the_call() {
    let rest = "<parameter=city>\nPune\n</parameter>\n</function>\n</tool_call>";
    let s = Server::start(&[Model::default()], &[ids(rest), ids("Let me check.\n</think>\n\n"), ids(rest)], json!({}));
    // without thinking: the call's opening ends the prompt
    let (c, r) = s.post("/v1/chat/completions", &json!({"messages": [user("Weather?")], "tools": [weather_openai()],
        "tool_choice": {"type": "function", "function": {"name": "get_weather"}}, "chat_template_kwargs": {"enable_thinking": false}}));
    assert_eq!(c, 200, "{r}");
    assert_eq!(r["choices"][0]["finish_reason"], "tool_calls");
    let call = &r["choices"][0]["message"]["tool_calls"][0];
    assert_eq!(call["function"]["name"], "get_weather");
    assert_eq!(serde_json::from_str::<Value>(call["function"]["arguments"].as_str().unwrap()).unwrap(), json!({"city": "Pune"}));
    let g = s.gen_lines();
    assert!(line_ids(&g[0]).ends_with(&ids("<tool_call>\n<function=get_weather>\n")), "the opening ends the prompt");
    // with thinking: the opening is written once the thinking ends (Anthropic's "any" with one tool names it)
    let (c, r) = s.post("/v1/messages", &json!({"model": "x", "max_tokens": 300, "messages": [user("Weather?")],
        "tool_choice": {"type": "any"},
        "tools": [{"name": "get_weather", "description": "Weather.", "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}}}]}));
    assert_eq!(c, 200, "{r}");
    assert_eq!(r["stop_reason"], "tool_use", "{r}");
    let tu: Vec<&Value> = r["content"].as_array().unwrap().iter().filter(|b| b["type"] == "tool_use").collect();
    assert_eq!(tu[0]["input"], json!({"city": "Pune"}));
    let g = s.gen_lines();
    assert_eq!(g.len(), 3, "two passes for the thinking request: {g:?}");
    assert!(line_ids(&g[2]).ends_with(&ids("<tool_call>\n<function=get_weather>\n")));
}

#[test]
fn responses_api_text_reasoning_and_the_same_prompt_as_chat() {
    let s = Server::start(&[Model::default()], &[ids("I add them.\n</think>\n\nThe answer is 4.")], json!({}));
    let (c, r) = s.post("/v1/responses", &json!({"instructions": "Be brief.", "input": "What is 2+2?",
                                                  "max_output_tokens": 100, "include": ["reasoning.encrypted_content"]}));
    assert_eq!(c, 200, "{r}");
    assert_eq!(r["object"], "response");
    assert_eq!(r["status"], "completed");
    let out = r["output"].as_array().unwrap();
    assert_eq!(out[0]["type"], "reasoning");
    assert_eq!(out[0]["content"][0]["text"], "I add them.\n");
    assert!(out[0]["encrypted_content"].as_str().unwrap().starts_with("strata.r1:"));
    assert_eq!(out[1]["type"], "message");
    assert_eq!(out[1]["content"][0]["text"], "The answer is 4.");
    assert!(r["usage"]["output_tokens"].as_u64().unwrap() > 0);
    let chat = json!({"messages": [{"role": "system", "content": "Be brief."}, user("What is 2+2?")]});
    let gen = s.gen_lines();
    assert!(gen[0].starts_with("GEN 100 "), "{}", gen[0]);
    assert_eq!(line_ids(&gen[0]), expected_prompt(&chat), "the same prompt as the chat request");
}

#[test]
fn responses_api_streams_typed_events_and_function_calls() {
    let reply = ids(&format!("Need the tool.\n</think>{CALL}"));
    let s = Server::start(&[Model::default()], &[reply], json!({}));
    let ev = s.stream("/v1/responses", &json!({"input": [{"role": "user", "content": "Weather in Pune?"}], "stream": true,
        "tools": [{"type": "function", "name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}]}));
    let kinds: Vec<&str> = ev.iter().map(|(k, _)| k.as_str()).collect();
    assert_eq!(&kinds[..2], ["response.created", "response.in_progress"]);
    assert_eq!(*kinds.last().unwrap(), "response.completed");
    for (k, v) in &ev {
        assert_eq!(v["type"], k.as_str(), "the event name is the data's type");
    }
    let seq: Vec<u64> = ev.iter().map(|(_, v)| v["sequence_number"].as_u64().unwrap()).collect();
    assert!(seq.windows(2).all(|w| w[1] == w[0] + 1), "sequence numbers count up: {seq:?}");
    let args: String = ev.iter().filter(|(k, _)| k == "response.function_call_arguments.delta")
        .map(|(_, v)| v["delta"].as_str().unwrap().to_string()).collect();
    assert_eq!(serde_json::from_str::<Value>(&args).unwrap(), json!({"city": "Pune"}));
    let done = &ev.last().unwrap().1["response"]["output"];
    let call = done.as_array().unwrap().iter().find(|i| i["type"] == "function_call").unwrap();
    assert_eq!(call["name"], "get_weather");
    assert_eq!(call["status"], "completed");
    assert!(call["call_id"].as_str().unwrap().starts_with("call_"));
}

#[test]
fn responses_api_is_stateless() {
    let s = Server::start(&[Model::default()], &[ids("x")], json!({}));
    let (c, r) = s.post("/v1/responses", &json!({"input": "hi", "previous_response_id": "resp_1"}));
    assert_eq!(c, 400);
    assert_eq!(r["error"]["code"], "unsupported_parameter");
    assert_eq!(s.get("/v1/responses/resp_1", true).0, 404);
}

#[test]
fn monitor_records_requests_totals_and_the_machine() {
    let s = Server::start(&[Model::default()], &[ids("Thinking.\n</think>\n\nDone.")], json!({}));
    assert_eq!(s.get("/metrics", false).0, 401, "the monitor needs the key");
    let (_, m) = s.get("/metrics", true);
    assert_eq!(m["live"]["state"], "idle");
    assert_eq!(m["requests"], json!([]));
    s.post("/v1/chat/completions", &json!({"messages": [user("x")], "max_tokens": 50}));
    let (_, m) = s.get("/metrics", true);
    let r = &m["requests"][0];
    assert_eq!(r["finish"], "stop");
    assert_eq!(r["output_tokens"], ids("Thinking.\n</think>\n\nDone.").len());
    assert!(r["prompt_tokens"].as_u64().unwrap() > 0);
    assert_eq!(m["totals"]["requests"], 1);
    assert_eq!(m["engine"]["max_context"], 8192);
    assert!(m["hardware_static"]["threads"].as_u64().unwrap() > 0);
    let text = reqwest::blocking::Client::new().get(format!("{}/metrics/prometheus", s.base)).bearer_auth(KEY).send().unwrap().text().unwrap();
    assert!(text.contains("strata:requests_total 1"), "{text}");
    let (c, st) = s.get("/v1/status", true);
    assert_eq!(c, 200);
    assert_eq!(st["activity"]["requests"], 1);
    assert_eq!(st["dialects"][2], "/v1/responses");
}

#[test]
fn shared_settings_fill_what_requests_leave_out_and_persist() {
    let s = Server::start(&[Model::default()], &[ids("ok")], json!({}));
    let (c, r) = s.post("/settings", &json!({"defaults": {"temperature": 0.3, "max_tokens": 7, "reasoning_effort": "none"}}));
    assert_eq!(c, 200, "{r}");
    assert_eq!(r["shared"], true);
    assert!(s.dir.join("strata-mock-a.shared-settings.json").exists(), "kept next to the run config");
    assert_eq!(s.post("/settings", &json!({"defaults": {"top_k": 99}})).0, 400);
    s.post("/v1/chat/completions", &json!({"messages": [user("x")]}));
    s.post("/v1/chat/completions", &json!({"messages": [user("x")], "max_tokens": 3, "temperature": 0.9}));
    let g = s.gen_lines();
    assert!(g[0].starts_with("GEN 7 ") && g[0].contains(" temperature=0.3"), "{}", g[0]);
    assert!(g[1].starts_with("GEN 3 ") && g[1].contains(" temperature=0.9"), "{}", g[1]);
    let chat = json!({"messages": [user("x")], "reasoning_effort": "none"});
    assert_eq!(line_ids(&g[0]), expected_prompt(&chat), "the shared thinking level is in the prompt");
    let (_, r) = s.post("/settings", &json!({"defaults": null}));
    assert_eq!(r["shared"], false);
    assert!(!s.dir.join("strata-mock-a.shared-settings.json").exists());
}

#[test]
fn sampling_merges_the_model_card_key_by_key() {
    let m = Model { arch: Some("qwen35moe"), ..Model::default() };
    let s = Server::start(&[m], &[ids("ok")], json!({}));
    s.post("/v1/chat/completions", &json!({"messages": [user("x")], "max_tokens": 5, "temperature": 0.5}));
    let g = s.gen_lines();
    assert!(g[0].contains(" temperature=0.5 top_p=0.95 top_k=20 penalty_present=1.5"), "the card fills the rest: {}", g[0]);
}

#[test]
fn config_view_changes_only_its_keys() {
    let s = Server::start(&[Model::default()], &[ids("ok")], json!({}));
    let (c, v) = s.get("/config", true);
    assert_eq!(c, 200);
    assert_eq!(v["file"], "strata-mock-a.json");
    assert!(v["keys"].as_array().unwrap().iter().any(|k| k["key"] == "sampling.temperature"));
    let (c, r) = s.post("/config", &json!({"set": {"sampling.temperature": 0.6, "fit_max_tokens": true}}));
    assert_eq!(c, 200, "{r}");
    assert_eq!(r["changed"], json!(["sampling.temperature", "fit_max_tokens"]));
    let cfg: Value = serde_json::from_str(&std::fs::read_to_string(s.dir.join("strata-mock-a.json")).unwrap()).unwrap();
    assert_eq!(cfg["sampling"]["temperature"], 0.6);
    assert_eq!(cfg["api_key"], KEY, "the other keys stay");
    assert!(s.dir.join("strata-mock-a.json.bak").exists());
    assert_eq!(s.post("/config", &json!({"set": {"api_key": "x"}})).0, 400);
}

#[test]
fn the_reply_ends_at_the_models_stop_token() {
    let s = Server::start(&[Model::default()], &[ids("Done.<|im_end|>never sent")], json!({"delay_ms": 5}));
    let (c, r) = s.post("/v1/chat/completions", &json!({"messages": [user("x")], "chat_template_kwargs": {"enable_thinking": false}}));
    assert_eq!(c, 200, "{r}");
    assert_eq!(r["choices"][0]["message"]["content"], "Done.");
    assert_eq!(r["choices"][0]["finish_reason"], "stop");
}

#[test]
fn preserve_thinking_puts_the_servers_own_thinking_back() {
    let m = Model { extra: json!({"preserve_thinking": true}), ..Model::default() };
    let s = Server::start(&[m], &[ids("Thought A.\n</think>\n\nAnswer A."), ids("ok")], json!({}));
    s.post("/v1/chat/completions", &json!({"messages": [user("Q1")], "max_tokens": 50}));
    let follow = json!({"messages": [user("Q1"), {"role": "assistant", "content": "Answer A."}, user("Q2")], "max_tokens": 50});
    s.post("/v1/chat/completions", &follow);
    let want = json!({"messages": [user("Q1"), {"role": "assistant", "content": "Answer A.", "reasoning_content": "Thought A."}, user("Q2")],
                      "chat_template_kwargs": {"preserve_thinking": true}});
    assert_eq!(line_ids(&s.gen_lines()[1]), expected_prompt(&want), "the answer's thinking is back in the prompt");
}

#[test]
fn reasoning_close_retry_closes_the_thinking_once() {
    let m = Model { extra: json!({"reasoning_close_retry": true}), ..Model::default() };
    let s = Server::start(&[m], &[ids("Only thinking.<|im_end|>"), ids("Final.")], json!({"delay_ms": 2}));
    let (c, r) = s.post("/v1/chat/completions", &json!({"messages": [user("x")], "max_tokens": 100}));
    assert_eq!(c, 200, "{r}");
    assert_eq!(r["choices"][0]["message"]["reasoning_content"], "Only thinking.\n");
    assert_eq!(r["choices"][0]["message"]["content"], "Final.");
    let g = s.gen_lines();
    assert_eq!(g.len(), 2);
    let close = ids("\n</think>\n\n");
    assert!(line_ids(&g[1]).ends_with(&close), "the second pass goes on after the closed thinking");
}

#[test]
fn reasoning_loop_recovery_stop_ends_a_looping_reply() {
    let m = Model { extra: json!({"reasoning_loop_recovery": "stop"}), context: 65536, ..Model::default() };
    let looping = "I will check the sum again to be sure that it is right. ".repeat(400);
    let s = Server::start(&[m], &[ids(&looping)], json!({}));
    let (c, r) = s.post("/v1/chat/completions", &json!({"messages": [user("x")], "max_tokens": 20000}));
    assert_eq!(c, 200, "{r}");
    assert_eq!(r["choices"][0]["finish_reason"], "length");
    assert!(r["usage"]["completion_tokens"].as_u64().unwrap() < ids(&looping).len() as u64, "ended early");
}

#[test]
fn mcp_tools_run_on_the_server_and_the_model_continues() {
    let m = Model { extra: json!({"mcp_servers": {"calc": {"command": env!("CARGO_BIN_EXE_strata-mock-mcp")}}}), ..Model::default() };
    let call = "\n\n<tool_call>\n<function=calc__add>\n<parameter=a>\n2\n</parameter>\n<parameter=b>\n3\n</parameter>\n</function>\n</tool_call>";
    let s = Server::start(&[m], &[ids(&format!("Use the tool.\n</think>{call}")), ids("Adding.\n</think>\n\nThe sum is 5.")], json!({}));
    let (_, st) = s.get("/mcp", true);
    let t0 = std::time::Instant::now();
    let mut st = st;
    while st["tools"] != 1 && t0.elapsed() < std::time::Duration::from_secs(10) {
        std::thread::sleep(std::time::Duration::from_millis(100));
        st = s.get("/mcp", true).1;
    }
    assert_eq!(st["servers"][0]["status"], "ready", "{st}");
    assert_eq!(st["servers"][0]["tools"][0]["name"], "calc__add");

    let ev = s.stream("/v1/chat/completions", &json!({"messages": [user("2+3?")], "stream": true, "strata_mcp": true}));
    let mcp: Vec<&Value> = ev.iter().filter_map(|(_, v)| v.get("strata_mcp")).collect();
    let kinds: Vec<&str> = mcp.iter().map(|e| e["event"].as_str().unwrap()).collect();
    assert_eq!(kinds, ["start", "call", "result"], "{mcp:?}");
    assert_eq!(mcp[2]["text"], "5");
    assert_eq!(mcp[2]["ok"], true);
    let content: String = ev.iter().filter_map(|(_, v)| v.get("choices")).filter_map(|c| c[0]["delta"]["content"].as_str()).collect();
    assert_eq!(content, "The sum is 5.");
    let calls = ev.iter().filter_map(|(_, v)| v.get("choices")).filter(|c| c[0]["delta"].get("tool_calls").is_some()).count();
    assert_eq!(calls, 0, "the MCP call is not the client's to answer");
    let g = s.gen_lines();
    assert_eq!(g.len(), 2, "a second round after the tool's result");

    // without the opt-in the MCP tools are not offered; from a foreign web page they are refused
    let r = reqwest::blocking::Client::new().post(format!("{}/v1/chat/completions", s.base)).bearer_auth(KEY)
        .header("Origin", "https://evil.example").json(&json!({"messages": [user("x")], "strata_mcp": true})).send().unwrap();
    assert_eq!(r.status().as_u16(), 403);
}

/// Settings › Tools: MCP servers added, tested, switched, changed and removed from the app, live, kept in
/// <data>/mcp-servers.json with their secrets masked in every answer.
#[test]
fn mcp_servers_are_managed_from_the_app() {
    let mock = env!("CARGO_BIN_EXE_strata-mock-mcp");
    let m = Model { extra: json!({"mcp_servers": {"fromconfig": {"command": mock}}}), ..Model::default() };
    let s = Server::start(&[m], &[ids("ok")], json!({}));
    let c = reqwest::blocking::Client::new();
    let send = |method: reqwest::Method, path: &str, body: Option<Value>| -> (u16, Value) {
        let mut r = c.request(method, format!("{}{path}", s.base)).bearer_auth(KEY);
        if let Some(b) = body {
            r = r.json(&b);
        }
        let r = r.send().unwrap();
        (r.status().as_u16(), r.json().unwrap_or(Value::Null))
    };
    let wait_tools = |n: u64| {
        let t0 = std::time::Instant::now();
        loop {
            let (_, st) = s.get("/api/mcp/servers", true);
            if st["tools"] == n || t0.elapsed() > std::time::Duration::from_secs(10) {
                return st;
            }
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
    };
    let st = wait_tools(1);
    assert_eq!(st["servers"][0]["source"], "config", "{st}");

    // a test connects and lists the tools, nothing kept
    let (code, t) = send(reqwest::Method::POST, "/api/mcp/servers/test", Some(json!({"command": mock})));
    assert_eq!(code, 200, "{t}");
    assert_eq!(t["ok"], true);
    assert_eq!(t["tools"][0]["tool"], "add");
    let (_, t) = send(reqwest::Method::POST, "/api/mcp/servers/test", Some(json!({"command": "/nonexistent/mcp-server"})));
    assert_eq!(t["ok"], false);
    assert!(t["error"].as_str().unwrap().contains("could not start"), "{t}");
    assert_eq!(s.get("/api/mcp/servers", true).1["servers"].as_array().unwrap().len(), 1, "the test kept nothing");

    // a command server added from this PC starts at once; its tools join the chat's
    let (code, r) = send(reqwest::Method::POST, "/api/mcp/servers", Some(json!({"name": "calc", "command": mock, "env": {"TOKEN": "s3cret"}})));
    assert_eq!(code, 200, "{r}");
    let st = wait_tools(2);
    let calc = st["servers"].as_array().unwrap().iter().find(|x| x["name"] == "calc").unwrap().clone();
    assert_eq!(calc["source"], "app");
    assert_eq!(calc["status"], "ready", "{calc}");
    assert_eq!(calc["config"]["env"]["TOKEN"], "••••");
    assert!(!st.to_string().contains("s3cret"), "a secret came back");
    let saved = std::fs::read_to_string(s.dir.join("mcp-servers.json")).unwrap();
    assert!(saved.contains("s3cret"), "the secret is kept on disk");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        assert_eq!(std::fs::metadata(s.dir.join("mcp-servers.json")).unwrap().permissions().mode() & 0o777, 0o600);
    }
    // the same name again is a conflict; the run config's names are not the app's to take
    assert_eq!(send(reqwest::Method::POST, "/api/mcp/servers", Some(json!({"name": "calc", "command": mock}))).0, 409);
    assert_eq!(send(reqwest::Method::POST, "/api/mcp/servers", Some(json!({"name": "fromconfig", "command": mock}))).0, 409);

    // a tool turned off is not offered to the model
    let (code, _) = send(reqwest::Method::POST, "/api/mcp/servers/calc/tools", Some(json!({"add": false})));
    assert_eq!(code, 200);
    let st = wait_tools(1);
    assert_eq!(st["tools"], 1, "{st}");
    let calc = st["servers"].as_array().unwrap().iter().find(|x| x["name"] == "calc").unwrap().clone();
    assert_eq!(calc["tools"][0]["on"], false);
    send(reqwest::Method::POST, "/api/mcp/servers/calc/tools", Some(json!({"add": true})));
    wait_tools(2);

    // a change with the masked value keeps the stored one; turning it off stops it
    let (code, r) = send(reqwest::Method::PUT, "/api/mcp/servers/calc", Some(json!({"command": mock, "env": {"TOKEN": "••••"}, "disabled": true})));
    assert_eq!(code, 200, "{r}");
    let saved: Value = serde_json::from_str(&std::fs::read_to_string(s.dir.join("mcp-servers.json")).unwrap()).unwrap();
    assert_eq!(saved["servers"]["calc"]["env"]["TOKEN"], "s3cret");
    let st = wait_tools(1);
    assert_eq!(st["servers"].as_array().unwrap().iter().find(|x| x["name"] == "calc").unwrap()["status"], "off");
    // the run config's servers cannot be changed or removed from the app
    assert_eq!(send(reqwest::Method::PUT, "/api/mcp/servers/fromconfig", Some(json!({"command": mock}))).0, 409);
    assert_eq!(send(reqwest::Method::DELETE, "/api/mcp/servers/fromconfig", None).0, 409);

    // a pasted Claude Desktop block becomes rows; an address server too
    let (code, r) = send(reqwest::Method::POST, "/api/mcp/servers", Some(json!({"mcpServers": {
        "one": {"command": mock}, "web": {"url": "http://127.0.0.1:9/mcp", "headers": {"Authorization": "Bearer k"}}}})));
    assert_eq!(code, 200, "{r}");
    assert_eq!(r["added"], json!(["one", "web"]));
    let st = s.get("/api/mcp/servers", true).1;
    let web = st["servers"].as_array().unwrap().iter().find(|x| x["name"] == "web").unwrap().clone();
    assert_eq!(web["config"]["headers"]["Authorization"], "••••");

    // removed: gone, and gone from the file
    assert_eq!(send(reqwest::Method::DELETE, "/api/mcp/servers/one", None).0, 200);
    assert_eq!(send(reqwest::Method::DELETE, "/api/mcp/servers/one", None).0, 404);
    let saved = std::fs::read_to_string(s.dir.join("mcp-servers.json")).unwrap();
    assert!(!saved.contains("\"one\""));

    // without the key, or from another web page: refused
    let r = c.get(format!("{}/api/mcp/servers", s.base)).send().unwrap();
    assert_eq!(r.status().as_u16(), 401);
    let r = c.post(format!("{}/api/mcp/servers", s.base)).bearer_auth(KEY).header("Origin", "https://evil.example")
        .json(&json!({"name": "x", "url": "http://h/mcp"})).send().unwrap();
    assert_eq!(r.status().as_u16(), 403);
}

/// Production (PRODUCTION-PLAN.md, step 1): the chat engine dies mid-answer (an out-of-memory kill, a crash). That
/// request gets an error that says what happened; the next one is answered by a new engine, with no manual reload,
/// and the alerts say so.
#[test]
fn a_dead_engine_is_replaced_for_the_next_request() {
    let s = Server::start(&[Model::default()], &[ids("Hello.\n</think>\n\nfirst"), ids("Hi.\n</think>\n\nsecond answer")],
                          json!({"die_once": true}));
    let (c, r) = s.post("/v1/chat/completions", &json!({"messages": [user("hi")]}));
    assert!(c >= 500, "the request the engine died in fails: {c} {r}");
    assert!(r.to_string().contains("send this one again"), "it says what happened and what to do: {r}");
    let (c, r) = s.post("/v1/chat/completions", &json!({"messages": [user("hi again")]}));
    assert_eq!(c, 200, "the next request is answered by a new engine: {r}");
    let (_, h) = s.get("/health", false);
    assert_eq!(h["alerts"], 1, "{h}");
    let (_, sys) = s.get("/api/system", true);
    assert!(sys["alerts"].to_string().contains("stopped unexpectedly"), "the alerts tell the user: {}", sys["alerts"]);
}

/// Production, step 3: a model that would not fit in free memory is refused with a plain message and Retry-After,
/// before the model in memory is stopped, which keeps answering; the alerts say so.
#[test]
fn a_model_that_would_not_fit_is_refused_plainly() {
    let on = json!({"switch_on_request": true});
    let s = Server::start(&[Model { extra: on, ..Model::default() }, Model { id: "mock-b", ..Model::default() }],
                          &[ids("a"), ids("b")], json!({"model_memory": {"mock-b": 100.0}, "mem_gb": 64}));
    let r = reqwest::blocking::Client::new().post(format!("{}/v1/chat/completions", s.base)).bearer_auth(KEY)
        .json(&json!({"model": "mock-b", "messages": [user("hi")], "max_tokens": 4})).send().unwrap();
    assert_eq!(r.status().as_u16(), 503);
    assert!(r.headers().contains_key("retry-after"), "a client is told when to try again");
    let body: Value = r.json().unwrap();
    assert!(body.to_string().contains("not enough free memory to load mock-b"), "{body}");
    assert_eq!(s.get("/health", false).1["model"], "Mock mock-a", "the model in memory was not stopped");
    let (c, _) = s.post("/v1/chat/completions", &json!({"messages": [user("hi")], "max_tokens": 4}));
    assert_eq!(c, 200, "and it keeps answering");
    assert!(s.get("/api/system", true).1["alerts"].to_string().contains("mock-b was not loaded"));
}

/// Production, step 5: a model that cannot load is answered by the first of the model preferences that can, and the
/// alerts say which.
#[test]
fn model_preferences_answer_when_the_asked_model_cannot_load() {
    let on = json!({"switch_on_request": true, "model_preferences": ["mock-c", "mock-a"]});
    let s = Server::start(&[Model { extra: on, ..Model::default() }, Model { id: "mock-b", ..Model::default() }],
                          &[ids("Fallback.\n</think>\n\nfrom the preferred model")], json!({"model_memory": {"mock-b": 100.0}}));
    // mock-a is loaded at the start; ask for mock-b (it does not fit): the preferences answer (mock-c is not installed)
    let (c, r) = s.post("/v1/chat/completions", &json!({"model": "mock-b", "messages": [user("hi")], "max_tokens": 8}));
    assert_eq!(c, 200, "a preferred model answered: {r}");
    assert_eq!(s.get("/health", false).1["model"], "Mock mock-a");
    assert!(s.get("/api/system", true).1["alerts"].to_string().contains("mock-a answered instead"));
}

/// Production, step 3: a media job on a PC short of free memory is refused plainly (with Retry-After), not started.
#[test]
fn a_media_job_short_of_memory_is_refused_plainly() {
    let s = Server::start(&[Model::default()], &[ids("ok")], json!({"mem_gb": 2}));
    let r = reqwest::blocking::Client::new().post(format!("{}/v1/images/generations", s.base)).bearer_auth(KEY)
        .json(&json!({"prompt": "a lighthouse", "size": "512x512", "steps": 2})).send().unwrap();
    assert_eq!(r.status().as_u16(), 503);
    assert!(r.headers().contains_key("retry-after"));
    let body: Value = r.json().unwrap();
    assert!(body.to_string().contains("not enough free memory for the media job"), "{body}");
    assert_eq!(s.post("/v1/chat/completions", &json!({"messages": [user("hi")], "max_tokens": 4})).0, 200, "chat still answers");
}

/// A video needs far more RAM than an image (Wan's text encoder widens to F32 on the CPU, about 22.7 GB): with 20 GB
/// free an image is made and a video is refused plainly, before it runs, instead of the system killing programs.
#[test]
fn a_video_is_refused_when_the_pc_lacks_its_memory() {
    let s = Server::start(&[Model::default()], &[ids("ok")], json!({"mem_gb": 20}));
    let (c, r) = s.post("/v1/images/generations", &json!({"prompt": "a lighthouse", "size": "512x512", "steps": 2}));
    assert_eq!(c, 200, "{r}");
    let (c, r) = s.post("/v1/videos/generations", &json!({"prompt": "a lighthouse", "frames": 33}));
    assert_eq!(c, 503, "{r}");
    assert!(r.to_string().contains("not enough free memory") && r.to_string().contains("26 GB is needed"), "{r}");
}

/// Production, step 4: answers made while the PC is short of memory carry x-strata-warning, and the alerts say so.
#[test]
fn low_memory_is_told_with_every_answer() {
    let s = Server::start(&[Model::default()], &[ids("ok")], json!({"mem_gb": 2}));
    let r = reqwest::blocking::Client::new().post(format!("{}/v1/chat/completions", s.base)).bearer_auth(KEY)
        .json(&json!({"messages": [user("hi")], "max_tokens": 4})).send().unwrap();
    assert_eq!(r.status().as_u16(), 200);
    let w = r.headers().get("x-strata-warning").map(|v| v.to_str().unwrap().to_string()).unwrap_or_default();
    assert!(w.contains("low memory"), "{w:?}");
    assert!(s.get("/api/system", true).1["alerts"].to_string().contains("low on free memory"));
}

/// Production, step 7: requests run by priority. While one answer runs, a low-priority API call and a person on the
/// web app's own page wait; the person goes first, and /api/queue shows the classes and wait estimates.
#[test]
fn a_person_at_the_web_app_goes_before_background_calls() {
    let long: String = "word ".repeat(60);
    let s = Server::start(&[Model::default()], &[ids(&format!("Long.\n</think>\n\n{long}")), ids("x"), ids("x")], json!({"delay_ms": 40}));
    let base = s.base.clone();
    let post = move |body: Value, hdrs: Vec<(&'static str, String)>| {
        let base = base.clone();
        std::thread::spawn(move || {
            let mut r = reqwest::blocking::Client::new().post(format!("{base}/v1/chat/completions")).bearer_auth(KEY).json(&body);
            for (k, v) in hdrs {
                r = r.header(k, v);
            }
            r.send().unwrap().status().as_u16()
        })
    };
    let first = post(json!({"messages": [user("first job")], "max_tokens": 200}), vec![]);
    std::thread::sleep(std::time::Duration::from_millis(500));
    let low = post(json!({"messages": [user("background job")], "max_tokens": 4}), vec![("x-strata-priority", "low".into())]);
    std::thread::sleep(std::time::Duration::from_millis(200));
    let host = s.base.trim_start_matches("http://").to_string();
    let high = post(json!({"messages": [user("person waiting")], "max_tokens": 4}), vec![("origin", format!("http://{host}"))]);
    std::thread::sleep(std::time::Duration::from_millis(300));
    let (_, q) = s.get("/api/queue", true);
    let waiting = q["waiting"].as_array().cloned().unwrap_or_default();
    assert_eq!(waiting.len(), 2, "{q}");
    assert_eq!(waiting[0]["priority"], "high", "the person is next: {q}");
    assert_eq!(waiting[1]["priority"], "low");
    assert!(waiting[1]["eta_s"].as_f64().unwrap() >= waiting[0]["eta_s"].as_f64().unwrap(), "estimates in order: {q}");
    assert_eq!((first.join().unwrap(), high.join().unwrap(), low.join().unwrap()), (200, 200, 200));
    let order: Vec<String> = s.gen_lines().iter().map(|l| prompt_text(l)).collect();
    let at = |w: &str| order.iter().position(|p| p.contains(w)).unwrap();
    assert!(at("first job") < at("person waiting") && at("person waiting") < at("background job"), "run order");
}

#[test]
fn the_engine_gets_its_eight_token_margin() {
    let s = Server::start(&[Model::default()], &[ids("ok")], json!({}));
    let req = json!({"messages": [user("hi")]});
    let (c, _) = s.post("/v1/chat/completions", &req);
    assert_eq!(c, 200);
    let max_new: usize = s.gen_lines()[0].split(' ').nth(1).unwrap().parse().unwrap();
    assert_eq!(max_new + expected_prompt(&req).len() + 8, 8192, "prompt + max_new + 8 = context");
}

#[test]
fn structured_output_is_checked_before_delivery() {
    let schema = json!({"type": "json_schema", "json_schema": {"name": "p", "schema": {"type": "object",
        "properties": {"name": {"type": "string"}, "age": {"type": "integer"}}, "required": ["name", "age"]}}});
    let s = Server::start(&[Model::default()],
        &[ids("```json\n{\"name\": \"Ada\", \"age\": 36}\n```"), ids("{\"name\": \"Ada\"}"), ids("{\"name\": \"Bo\", \"age\": 7}")],
        json!({}));
    let base = json!({"messages": [user("x")], "chat_template_kwargs": {"enable_thinking": false}, "response_format": schema});
    let (c, r) = s.post("/v1/chat/completions", &base);
    assert_eq!(c, 200, "{r}");
    assert_eq!(r["choices"][0]["message"]["content"], r#"{"name":"Ada","age":36}"#);
    let (c, r) = s.post("/v1/chat/completions", &base);
    assert_eq!(c, 502, "a missing field fails the schema: {r}");
    assert_eq!(r["error"]["code"], "structured_output_failed");
    let mut st = base.clone();
    st["stream"] = json!(true);
    let ev = s.stream("/v1/chat/completions", &st);
    let content: String = ev.iter().filter_map(|(_, v)| v.get("choices")).filter_map(|c| c[0]["delta"]["content"].as_str()).collect();
    assert_eq!(content, r#"{"name":"Bo","age":7}"#, "streamed only once checked");
    assert!(s.gen_lines()[0].len() > 0);
    let tools = json!([{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}]);
    let mut bad = base.clone();
    bad["tools"] = tools;
    assert_eq!(s.post("/v1/chat/completions", &bad).0, 400, "JSON format with tools is refused");
}

#[test]
fn responses_text_format_is_checked() {
    let s = Server::start(&[Model::default()], &[ids("{\"ok\": true}")], json!({}));
    let (c, r) = s.post("/v1/responses", &json!({"input": "x", "reasoning": {"effort": "none"},
        "text": {"format": {"type": "json_object"}}}));
    assert_eq!(c, 200, "{r}");
    let msg = r["output"].as_array().unwrap().iter().find(|o| o["type"] == "message").unwrap();
    assert_eq!(msg["content"][0]["text"], r#"{"ok":true}"#);
}

#[test]
fn api_monitor_keeps_the_calls() {
    let m = Model { extra: json!({"api_monitor": true}), ..Model::default() };
    let s = Server::start(&[m], &[ids("Thought.\n</think>\n\nHello there."), ids("Streamed answer.")], json!({}));
    s.post("/v1/chat/completions", &json!({"messages": [user("hi")], "max_tokens": 50}));
    s.stream("/v1/chat/completions", &json!({"messages": [user("again")], "stream": true, "chat_template_kwargs": {"enable_thinking": false}}));
    let (c, l) = s.get("/api/requests", true);
    assert_eq!(c, 200, "{l}");
    let reqs = l["requests"].as_array().unwrap();
    assert_eq!(reqs.len(), 2);
    assert!(reqs.iter().all(|r| r["state"] == "completed" && r["http_status"] == 200), "{l}");
    assert!(reqs[0].get("input").is_none(), "the list leaves the bodies out");
    let older = reqs[1]["id"].as_str().unwrap();
    let (_, d) = s.get(&format!("/api/requests?id={older}"), true);
    assert_eq!(d["output"], "Hello there.");
    assert_eq!(d["reasoning"], "Thought.\n");
    assert!(d["input"].as_str().unwrap().contains("\"hi\""));
    assert!(d["usage"]["completion_tokens"].as_u64().unwrap() > 0);
    let (_, d) = s.get(&format!("/api/requests?id={}", reqs[0]["id"].as_str().unwrap()), true);
    assert_eq!(d["output"], "Streamed answer.");
    assert_eq!(d["stream"], true);
    let page = reqwest::blocking::get(format!("{}/api-monitor", s.base)).unwrap();
    assert_eq!(page.status().as_u16(), 200);
}

#[test]
fn api_monitor_is_off_by_default() {
    let s = Server::start(&[Model::default()], &[ids("x")], json!({}));
    assert_eq!(s.get("/api/requests", true).0, 404);
}

#[test]
fn a_model_added_while_running_is_listed_and_loads() {
    let s = Server::start(&[Model::default()], &[ids("hello from b")], json!({}));
    let (_, l) = s.get("/api/models", true);
    assert_eq!(l["models"].as_array().unwrap().len(), 1);
    // a pulled model's config appears beside the others
    let a = std::fs::read_to_string(s.dir.join("strata-mock-a.json")).unwrap().replace("mock-a", "mock-new");
    std::fs::write(s.dir.join("strata-mock-new.json"), a).unwrap();
    let (_, l) = s.get("/api/models", true);
    let ids: Vec<&str> = l["models"].as_array().unwrap().iter().map(|m| m["id"].as_str().unwrap()).collect();
    assert_eq!(ids, ["mock-a", "mock-new"]);
    let (c, r) = s.post("/api/models/load", &json!({"model": "mock-new"}));
    assert_eq!(c, 200, "{r}");
    assert_eq!(s.get("/v1/models", true).1["data"][0]["id"], "mock-new");
}

fn listed(s: &Server) -> Vec<(String, bool)> {
    s.get("/v1/models", true).1["data"].as_array().unwrap().iter()
        .map(|m| (m["id"].as_str().unwrap().to_string(), m["loaded"].as_bool().unwrap())).collect()
}

#[test]
fn switch_on_request_loads_the_model_a_request_names() {
    let on = json!({"switch_on_request": true});
    let s = Server::start(&[Model { extra: on, ..Model::default() }, Model { id: "mock-b", ..Model::default() }], &[ids("a"), ids("b"), ids("c")], json!({}));
    assert_eq!(listed(&s), [("mock-a".to_string(), true), ("mock-b".to_string(), false)]);
    let chat = |model: &str| s.post("/v1/chat/completions", &json!({"model": model, "messages": [user("hi")], "max_tokens": 4}));
    assert_eq!(chat("mock").0, 200);
    assert_eq!(s.get("/health", false).1["model"], "Mock mock-a", "a part of a name loads nothing");
    assert_eq!(chat("gpt-4o").0, 200);
    assert_eq!(s.get("/health", false).1["model"], "Mock mock-a", "nor does a client's own name");
    let (c, r) = chat("mock-b");
    assert_eq!(c, 200, "{r}");
    assert_eq!(s.get("/health", false).1["model"], "Mock mock-b");
}

#[test]
fn a_request_loads_nothing_unless_the_config_says_so() {
    let s = Server::start(&[Model::default(), Model { id: "mock-b", ..Model::default() }], &[ids("a")], json!({}));
    assert_eq!(s.post("/v1/chat/completions", &json!({"model": "mock-b", "messages": [user("hi")], "max_tokens": 4})).0, 200);
    assert_eq!(s.get("/health", false).1["model"], "Mock mock-a");
}

/// What unsloth_cli's commands/start.py asks before it starts an agent, read from Unsloth 2026.9.11.
#[test]
fn unsloth_start_finds_this_server() {
    let s = Server::start(&[Model::default(), Model { id: "mock-b", ..Model::default() }], &[ids("a")], json!({}));
    let (c, h) = s.get("/api/health", false);
    assert_eq!((c, &h["status"], &h["service"]), (200, &json!("healthy"), &json!("Unsloth UI Backend")));
    assert_eq!(s.get("/api/inference/loaded-models", false).0, 401);
    assert_eq!(s.get("/api/inference/status", false).0, 401);

    let (c, m) = s.get("/api/inference/loaded-models", true);
    assert_eq!(c, 200);
    assert_eq!(m["data"].as_array().unwrap().len(), 1);
    assert_eq!((&m["data"][0]["id"], &m["data"][0]["loaded"], &m["data"][0]["context_length"]),
               (&json!("mock-a"), &json!(true), &json!(8192)));
    let (_, st) = s.get("/api/inference/status", true);
    assert_eq!((&st["active_model"], &st["is_gguf"]), (&json!("mock-a"), &json!(true)));

    let (c, r) = s.post("/api/inference/load", &json!({"model_path": "mock-a"}));
    assert_eq!((c, &r["status"], &r["model"]), (200, &json!("already_loaded"), &json!("mock-a")), "{r}");
    let (c, r) = s.post("/api/inference/load", &json!({"model_path": "mock-b", "max_seq_length": 4096}));
    assert_eq!(c, 400);
    assert!(r["error"]["message"].as_str().unwrap().contains("max_seq_length"), "{r}");
    assert_eq!(s.get("/health", false).1["model"], "Mock mock-a", "refused before anything stops");
    assert_eq!(s.post("/api/inference/load", &json!({"model_path": "unsloth/none"})).0, 400);
    let (c, r) = s.post("/api/inference/load", &json!({"model_path": "mock-b", "max_seq_length": 0, "load_in_4bit": true}));
    assert_eq!((c, &r["status"], &r["model"]), (200, &json!("loaded"), &json!("mock-b")), "{r}");

    assert_eq!(s.post("/api/models/unload", &json!({})).0, 200);
    let (_, m) = s.get("/api/inference/loaded-models", true);
    assert_eq!(m["data"][0]["id"], "mock-a", "the default model: the agent's first request loads it again");
}

/// A one-page PDF with `text` on it (Helvetica), xref offsets computed.
fn tiny_pdf(text: &str) -> Vec<u8> {
    let content = format!("BT /F1 18 Tf 72 720 Td ({text}) Tj ET");
    let objs = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>".to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
    ];
    let mut out = b"%PDF-1.4\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objs.iter().enumerate() {
        offsets.push(out.len());
        out.extend(format!("{} 0 obj\n{o}\nendobj\n", i + 1).bytes());
    }
    let xref = out.len();
    out.extend(format!("xref\n0 {}\n0000000000 65535 f \n", objs.len() + 1).bytes());
    for off in offsets {
        out.extend(format!("{off:010} 00000 n \n").bytes());
    }
    out.extend(format!("trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n", objs.len() + 1).bytes());
    out
}

fn pdftools() -> bool {
    // both: Git for Windows puts a pdftotext on PATH without pdftoppm
    let found = ["pdftotext", "pdftoppm"].iter().all(|t| std::process::Command::new(t).arg("-v").output().is_ok());
    assert!(found || std::env::var_os("AM2STRATA_TEST_TOOLS").is_none(), "AM2STRATA_TEST_TOOLS is set and poppler is not on PATH");
    found
}

#[test]
fn pdf_documents_become_text_and_page_pictures() {
    if !pdftools() {
        eprintln!("skipped: poppler's pdftotext and pdftoppm are not both on PATH");
        return;
    }
    use base64::Engine as _;
    let pdf = base64::engine::general_purpose::STANDARD.encode(tiny_pdf("Invoice total 4217 EUR"));
    let s = Server::start(&[Model::default()], &[ids("The total is 4217 EUR."), ids("4217.")], json!({"image_tokens": 4}));
    let (c, r) = s.post("/v1/chat/completions", &json!({"max_tokens": 50, "chat_template_kwargs": {"enable_thinking": false},
        "messages": [{"role": "user", "content": [{"type": "text", "text": "What is the total?"},
            {"type": "file", "file": {"filename": "invoice.pdf", "file_data": format!("data:application/pdf;base64,{pdf}")}}]}]}));
    assert_eq!(c, 200, "{r}");
    let g = s.gen_lines();
    assert!(g[0].starts_with("GENI"), "the page goes to the encoder as a picture: {}", &g[0][..40]);
    let tok = tokenizer();
    let prompt = tok.decode(&line_ids(&g[0])).unwrap();
    assert!(prompt.contains("[Document: invoice.pdf, 1 page") && prompt.contains("Invoice total 4217 EUR"), "{prompt}");
    // Anthropic's document block
    let (c, r) = s.post("/v1/messages", &json!({"model": "x", "max_tokens": 50, "thinking": {"type": "disabled"},
        "messages": [{"role": "user", "content": [{"type": "document", "title": "inv.pdf",
            "source": {"type": "base64", "media_type": "application/pdf", "data": pdf}}, {"type": "text", "text": "Total?"}]}]}));
    assert_eq!(c, 200, "{r}");
    assert!(tok.decode(&line_ids(&s.gen_lines()[1])).unwrap().contains("Invoice total 4217 EUR"));
}

#[test]
fn hugging_face_downloads_check_what_they_are_sent() {
    let s = Server::start(&[Model::default()], &[ids("x")], json!({}));
    // nothing running yet; the status needs the key
    assert_eq!(s.get("/api/hub/pull", true), (200, json!({"state": "idle"})));
    assert_eq!(s.get("/api/hub/pull", false).0, 401);
    // a repository and a quantization are required, before anything is fetched
    let (c, r) = s.post("/api/hub/quants", &json!({}));
    assert_eq!(c, 400, "{r}");
    let (c, r) = s.post("/api/hub/pull", &json!({"repo": "owner/name"}));
    assert_eq!(c, 400, "{r}");
    assert!(r["error"]["message"].as_str().unwrap().contains("quant"));
    assert_eq!(s.get("/api/hub/pull", true).1["state"], "idle", "a refused request starts nothing");
    // they write files on this PC: another web page may not start one
    for path in ["/api/hub/quants", "/api/hub/pull"] {
        let r = reqwest::blocking::Client::new().post(format!("{}{path}", s.base)).bearer_auth(KEY)
            .header("Origin", "https://evil.example").json(&json!({"repo": "owner/name", "quant": "Q4_K_M"})).send().unwrap();
        assert_eq!(r.status().as_u16(), 403, "{path}");
    }
    assert_eq!(s.get("/api/hub/pull", true).1["state"], "idle");
}

#[test]
fn python_runs_in_a_sandbox_only_when_asked_from_this_page() {
    let s = Server::start(&[Model::default()], &[ids("x")], json!({}));
    let (c, info) = s.get("/api/run", true);
    assert_eq!(c, 200);
    assert_eq!(s.get("/api/run", false).0, 401);
    let (c, r) = s.post("/api/run", &json!({"language": "ruby", "code": "puts 1"}));
    assert_eq!(c, if info["enabled"] == true { 400 } else { 501 }, "{r}");
    let r = reqwest::blocking::Client::new().post(format!("{}/api/run", s.base)).bearer_auth(KEY)
        .header("Origin", "https://evil.example").json(&json!({"code": "print(1)"})).send().unwrap();
    assert_eq!(r.status().as_u16(), 403, "another web page may not run code here");
    if info["enabled"] != true {
        return;                                       // no bubblewrap on this machine
    }
    let code = "import os, socket\nprint(sorted(os.listdir('/home')))\nopen('out.txt', 'w').write('hi')\n\
                try:\n    socket.create_connection(('1.1.1.1', 80), timeout=2); print('net')\nexcept OSError:\n    print('no net')\n";
    let (c, r) = s.post("/api/run", &json!({"language": "python", "code": code}));
    assert_eq!(c, 200, "{r}");
    assert_eq!(r["exit_code"], 0, "{r}");
    assert_eq!(r["stdout"], "[]\nno net\n", "home hidden, no network");
    assert_eq!(r["files"][0]["name"], "out.txt");
    assert_eq!(r["files"][0]["data"], "aGk=");
}

#[test]
fn canvas_previews_get_a_sandboxed_address() {
    let s = Server::start(&[Model::default()], &[ids("x")], json!({}));
    let (c, r) = s.post("/api/preview", &json!({"html": "<h1>hi</h1>"}));
    assert_eq!(c, 200, "{r}");
    let url = r["url"].as_str().unwrap().to_string();
    assert!(url.starts_with("/preview/") && url.len() > 30, "an unguessable address: {url}");
    // the page itself needs no key (a frame cannot send one): its address is the capability
    let page = reqwest::blocking::get(format!("{}{url}", s.base)).unwrap();
    assert_eq!(page.status().as_u16(), 200);
    let csp = page.headers().get("content-security-policy").unwrap().to_str().unwrap().to_string();
    assert!(csp.starts_with("sandbox ") && !csp.contains("allow-same-origin"), "{csp}");
    assert_eq!(page.text().unwrap(), "<h1>hi</h1>");
    assert_eq!(reqwest::blocking::get(format!("{}/preview/nope", s.base)).unwrap().status().as_u16(), 404);
    let r = reqwest::blocking::Client::new().post(format!("{}/api/preview", s.base)).bearer_auth(KEY)
        .header("Origin", "https://evil.example").json(&json!({"html": "x"})).send().unwrap();
    assert_eq!(r.status().as_u16(), 403);
}

#[test]
fn images_are_drawn_by_the_media_engine_and_the_text_model_comes_back() {
    let s = Server::start(&[Model::default()], &[ids("hi"), ids("again")], json!({}));
    assert_eq!(s.get("/health", false).1["image_generation"], true);
    let (c, r) = s.post("/v1/images/generations", &json!({"prompt": "a lighthouse", "size": "512x512", "n": 2, "seed": 7, "steps": 4}));
    assert_eq!(c, 200, "{r}");
    let data = r["data"].as_array().unwrap();
    assert_eq!(data.len(), 2);
    assert_eq!((data[0]["seed"].as_u64(), data[1]["seed"].as_u64()), (Some(7), Some(8)), "image i uses seed + i");
    assert!(data[0]["b64_json"].as_str().unwrap().starts_with("iVBORw0KGgo"), "a PNG");
    assert_eq!((r["size"].as_str(), r["strata"]["steps"].as_u64()), (Some("512x512"), Some(4)));
    // Monitor's row for the job carries the seed of its last image and its time per step (the Speed card shows both)
    let row = s.get("/metrics", true).1["requests"][0].clone();
    assert_eq!((row["kind"].as_str(), row["seed"].as_u64()), (Some("image"), Some(8)), "{row}");
    assert!(row["s_per_step"].as_f64().is_some_and(|v| v >= 0.0), "{row}");
    // two generations, then the media engine frees its VRAM; the text model was stopped for the job
    let rec = std::fs::read_to_string(s.dir.join("media-record.txt")).unwrap();
    let ops: Vec<String> = rec.lines().map(|l| serde_json::from_str::<Value>(l).unwrap()["op"].as_str().unwrap().to_string()).collect();
    assert_eq!(ops, ["generate", "generate", "unload"]);
    assert_eq!(s.get("/health", false).1["loaded"], false, "the text model gave the GPU to the image job");
    // the next chat request loads it again
    let (c, r) = s.post("/v1/chat/completions", &json!({"messages": [user("hello")]}));
    assert_eq!(c, 200, "{r}");
    assert_eq!(s.get("/health", false).1["loaded"], true);
}

#[test]
fn image_requests_are_checked_and_failures_reported() {
    let s = Server::start(&[Model::default()], &[ids("x")], json!({}));
    for (body, what) in [(json!({"size": "512x512"}), "prompt"), (json!({"prompt": "p", "size": "300x300"}), "multiple of 16"),
                         (json!({"prompt": "p", "n": 5}), "n must"), (json!({"prompt": "p", "response_format": "url"}), "b64_json")] {
        let (c, r) = s.post("/v1/images/generations", &body);
        assert_eq!(c, 400, "{body}: {r}");
        assert!(r["error"]["message"].as_str().unwrap().contains(what), "{r}");
    }
    let (c, r) = s.post("/v1/images/generations", &json!({"prompt": "FAIL please"}));
    assert_eq!(c, 502, "{r}");
    assert!(r["error"]["message"].as_str().unwrap().contains("mock failure"));
    let n = Server::start(&[Model::default()], &[ids("x")], json!({"no_media": true}));
    assert_eq!(n.get("/health", false).1["image_generation"], false);
    let (c, r) = n.post("/v1/images/generations", &json!({"prompt": "p"}));
    assert_eq!(c, 501, "{r}");
}

#[test]
fn images_are_edited_by_a_model_that_takes_edit_images() {
    use base64::Engine as _;
    let s = Server::start(&[Model::default()], &[ids("x")], json!({}));
    // a 64x32 PNG: with no size the edit keeps its shape at about a megapixel
    let mut png = Vec::new();
    image::RgbImage::new(64, 32).write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png).unwrap();
    let url = format!("data:image/png;base64,{}", base64::engine::general_purpose::STANDARD.encode(&png));
    let model = "chatr-omni-qwen-image-2.1:q8";
    let (c, r) = s.post("/v1/images/edits", &json!({"prompt": "make it night", "model": model, "images": [url, url], "seed": 1}));
    assert_eq!(c, 200, "{r}");
    assert_eq!((r["size"].as_str(), r["strata"]["edit_images"].as_u64()), (Some("1456x720"), Some(2)), "{r}");
    let rec = std::fs::read_to_string(s.dir.join("media-record.txt")).unwrap();
    let gen: Vec<Value> = rec.lines().map(|l| serde_json::from_str::<Value>(l).unwrap()).filter(|v| v["op"] == "generate").collect();
    let req = &gen[0]["request"];
    assert_eq!(req["edit_images"].as_array().map(Vec::len), Some(2), "both images go to the engine: {req}");
    assert!(req.get("steps").is_none() && req.get("guidance").is_none(), "the model's own defaults, filled in by the engine: {req}");
    // OpenAI's multipart form
    let form = reqwest::blocking::multipart::Form::new().text("prompt", "add a moon").text("model", model).text("size", "512x512")
        .part("image[]", reqwest::blocking::multipart::Part::bytes(png.clone()).file_name("a.png").mime_str("image/png").unwrap());
    let r = reqwest::blocking::Client::new().post(format!("{}/v1/images/edits", s.base)).bearer_auth(KEY).multipart(form).send().unwrap();
    assert_eq!(r.status().as_u16(), 200);
    assert_eq!(r.json::<Value>().unwrap()["size"], "512x512");
    // refused plainly: a model that cannot edit, a mask that is no image, no image, too many
    for (body, what) in [(json!({"prompt": "p", "model": "wan21-t2v-1.3b:turbo", "images": [url]}), "cannot edit images"),
                         (json!({"prompt": "p", "model": model, "images": [url], "mask": "bm90IGFuIGltYWdl"}), "mask: not an image"),
                         (json!({"prompt": "p", "model": model}), "send the image"),
                         (json!({"prompt": "p", "model": model, "images": [url, url, url, url]}), "at most 3")] {
        let (c, r) = s.post("/v1/images/edits", &body);
        assert_eq!(c, 400, "{body}: {r}");
        assert!(r["error"]["message"].as_str().unwrap().contains(what), "{r}");
    }
    // the licence is accepted through the server, never from another page
    let (c, r) = s.post("/api/media/licenses/accept", &json!({"id": "qwen-research"}));
    assert_eq!((c, r["id"].as_str()), (200, Some("qwen-research")), "{r}");
    let r = reqwest::blocking::Client::new().post(format!("{}/api/media/licenses/accept", s.base)).bearer_auth(KEY)
        .header("Origin", "https://evil.example").json(&json!({"id": "qwen-research"})).send().unwrap();
    assert_eq!(r.status().as_u16(), 403);
}

#[test]
fn media_models_are_listed_pulled_and_chosen() {
    let s = Server::start(&[Model::default()], &[ids("x")], json!({}));
    let (c, r) = s.get("/api/media/models", true);
    assert_eq!(c, 200, "{r}");
    let kinds: Vec<&str> = r["models"].as_array().unwrap().iter().map(|m| m["kind"].as_str().unwrap()).collect();
    assert!(kinds.contains(&"image") && kinds.contains(&"video") && kinds.contains(&"audio"), "{kinds:?}");
    assert_eq!(r["image_model"], "z-image-turbo:q8");
    assert_eq!(s.get("/api/media/models", false).0, 401);
    // a downloaded video model becomes the video model; one not downloaded cannot be chosen
    let (c, r) = s.post("/api/media/models/default", &json!({"model": "wan22-ti2v-5b:q8"}));
    assert_eq!((c, r["kind"].as_str(), r["video_model"].as_str()), (200, Some("video"), Some("wan22-ti2v-5b:q8")), "{r}");
    let (c, r) = s.post("/api/media/models/default", &json!({"model": "flux2-klein:q4"}));
    assert!(c == 400 && r["error"]["message"].as_str().unwrap().contains("not downloaded"), "{r}");
    let (c, r) = s.post("/api/media/models/default", &json!({"model": "z-image-turbo:q8"}));
    assert_eq!(c, 200, "{r}");
    // a download runs in the background; its state is polled
    let (c, r) = s.post("/api/media/models/pull", &json!({"model": "flux2-klein:q4"}));
    assert_eq!(c, 202, "{r}");
    let mut state = Value::Null;
    let mut midway = None;
    for _ in 0..100 {
        state = s.get("/api/media/models/pull", true).1;
        if state["state"] == "done" {
            break;
        }
        if state["done"] == 400_000_000u64 {
            midway = Some(state.clone());
        }
        std::thread::sleep(std::time::Duration::from_millis(30));
    }
    assert_eq!((state["state"].as_str(), state["model"].as_str()), (Some("done"), Some("flux2-klein:q4")), "{state}");
    // while it ran, the page could show the percent, the bytes left and the speed
    let m = midway.expect("a progress report midway");
    assert_eq!((m["percent"].as_f64(), m["left"].as_u64(), m["total"].as_u64()), (Some(40.0), Some(600_000_000), Some(1_000_000_000)), "{m}");
    assert!(m["speed"].as_u64().unwrap() > 0 && m["eta_s"].as_u64().is_some(), "{m}");
    assert_eq!((m["file"].as_str(), m["files"].as_u64()), (Some("model.safetensors"), Some(1)), "{m}");
    assert_eq!((state["percent"].as_f64(), state["left"].as_u64()), (Some(100.0), Some(0)), "{state}");
}

#[test]
fn videos_are_made_with_the_models_defaults_and_checked() {
    let s = Server::start(&[Model::default()], &[ids("x")], json!({}));
    let (c, r) = s.post("/v1/videos/generations", &json!({"prompt": "waves on a beach", "frames": 17, "seed": 3}));
    assert_eq!(c, 200, "{r}");
    assert_eq!((r["frames"].as_u64(), r["fps"].as_u64(), r["size"].as_str()), (Some(17), Some(24), Some("1280x704")),
               "frames from the request, fps and size from the model's defaults: {r}");
    assert_eq!((r["data"][0]["format"].as_str(), r["data"][0]["seed"].as_u64()), (Some("mp4"), Some(3)));
    let rec = std::fs::read_to_string(s.dir.join("media-record.txt")).unwrap();
    let gen: Vec<Value> = rec.lines().map(|l| serde_json::from_str::<Value>(l).unwrap()).filter(|v| v["op"] == "generate").collect();
    assert_eq!((gen[0]["request"]["steps"].as_u64(), gen[0]["request"]["guidance"].as_f64()), (Some(30), Some(5.0)));
    // Wan takes 4n+1 frames: 18 is rounded up to 21, and said so
    let (c, r) = s.post("/v1/videos/generations", &json!({"prompt": "p", "frames": 18}));
    assert_eq!((c, r["frames"].as_u64()), (200, Some(21)), "{r}");
    assert!(r["strata"]["frames_note"].as_str().unwrap().contains("4n+1"), "{r}");
    // a format this engine does not make is refused by name
    let (c, r) = s.post("/v1/videos/generations", &json!({"prompt": "p", "format": "webp"}));
    assert!(c == 400 && r["error"]["message"].as_str().unwrap().contains("mp4, apng, gif"), "{r}");
    for (body, what) in [(json!({"prompt": "p", "model": "z-image-turbo:q8"}), "not a video model"),
                         (json!({"prompt": "p", "size": "100x100"}), "multiple of 16"), (json!({"prompt": "p", "format": "avi"}), "makes")] {
        let (c, r) = s.post("/v1/videos/generations", &body);
        assert_eq!(c, 400, "{body}: {r}");
        assert!(r["error"]["message"].as_str().unwrap().contains(what), "{r}");
    }
}

#[test]
fn media_jobs_show_in_api_calls_and_the_monitor() {
    let m = Model { extra: json!({"api_monitor": true}), ..Model::default() };
    let s = Server::start(&[m], &[ids("x")], json!({}));
    let (c, r) = s.post("/v1/images/generations", &json!({"prompt": "a lighthouse", "size": "512x512", "steps": 4}));
    assert_eq!(c, 200, "{r}");
    let calls = s.get("/api/requests", true).1;
    let rec = calls["requests"].as_array().unwrap().iter().find(|r| r["path"] == "/v1/images/generations").cloned()
        .unwrap_or_else(|| panic!("{calls}"));
    assert_eq!(rec["model"], "z-image-turbo:q8", "{rec}");
    let d = s.get(&format!("/api/requests?id={}", rec["id"].as_str().unwrap()), true).1;
    let resp = d["response"].as_str().unwrap_or_else(|| panic!("{d}"));
    assert!(resp.contains("<PNG, ") && !resp.contains("iVBORw0KGgo"), "the record keeps a note, not the image: {resp}");
    let m = s.get("/metrics", true).1;
    let job = m["requests"].as_array().unwrap().iter().find(|r| r["kind"] == "image").cloned().unwrap();
    assert_eq!((job["finish"].as_str(), job["output"].as_str(), job["steps"].as_u64()), (Some("stop"), Some("1 image, 512x512"), Some(4)), "{job}");
}

fn prompt_text(line: &str) -> String {
    common::tokenizer().decode(&common::line_ids(line)).unwrap()
}

#[test]
fn memory_carries_a_conversation_past_the_context() {
    let m = Model { context: 1024, ..Model::default() };
    let s = Server::start(&[m], &[ids("It is Biscuit."), ids("x")], json!({}));
    let filler = "The weather report said rain and wind and more rain over the hills for the whole week. ".repeat(12);
    let mut messages = vec![user("My dog is called Biscuit."), json!({"role": "assistant", "content": "A fine name."})];
    for i in 0..4 {
        messages.push(user(&format!("Note {i}: {filler}")));
        messages.push(json!({"role": "assistant", "content": "Noted."}));
    }
    messages.push(user("What is my dog called?"));
    // without memory the request does not fit and is refused, as before
    let (c, r) = s.post("/v1/chat/completions", &json!({"messages": messages, "max_tokens": 64}));
    assert_eq!(c, 400, "{r}");
    // with it, the oldest turns go to the archive and the one that matches comes back in the <memory> block
    let (c, r) = s.post("/v1/chat/completions", &json!({"messages": messages, "max_tokens": 64, "strata_memory": true}));
    assert_eq!(c, 200, "{r}");
    let p = prompt_text(s.gen_lines().last().unwrap());
    assert!(p.contains("<memory>") && p.contains("Biscuit"), "{p}");
    assert!(p.contains("What is my dog called?"));
    assert!(p.matches("Note ").count() < 4, "the oldest notes were moved out: {p}");
    let st = s.get("/api/memory", true).1;
    assert_eq!(st["conversations_archived"], 1, "{st}");
}

#[test]
fn the_model_remembers_with_its_memory_tool() {
    let call = "\n\n<tool_call>\n<function=remember>\n<parameter=fact>\nThe user's favourite colour is teal\n</parameter>\n</function>\n</tool_call>";
    let s = Server::start(&[Model::default()], &[ids(&format!("Save it.\n</think>{call}")), ids("Saved.\n</think>\n\nI will remember that.")], json!({}));
    let (c, r) = s.post("/v1/chat/completions", &json!({"messages": [user("Remember: my favourite colour is teal.")], "strata_memory": true}));
    assert_eq!(c, 200, "{r}");
    assert_eq!(r["choices"][0]["message"]["content"], "I will remember that.");
    let st = s.get("/api/memory", true).1;
    let f = &st["facts"][0];
    assert_eq!((f["text"].as_str(), f["source"].as_str(), f["scope"].as_str()), (Some("The user's favourite colour is teal"), Some("model"), Some("api")), "{st}");
    // facts are added and forgotten through the API too; a foreign page cannot
    let (c, f2) = s.post("/api/memory", &json!({"text": "Deploys go to the 5060 Ti box", "scope": "all"}));
    assert_eq!(c, 200, "{f2}");
    let r = reqwest::blocking::Client::new().delete(format!("{}/api/memory/{}", s.base, f2["id"].as_str().unwrap())).bearer_auth(KEY).send().unwrap();
    assert_eq!(r.status().as_u16(), 200);
    let r = reqwest::blocking::Client::new().post(format!("{}/api/memory", s.base)).bearer_auth(KEY)
        .header("Origin", "https://evil.example").json(&json!({"text": "x"})).send().unwrap();
    assert_eq!(r.status().as_u16(), 403);
}

#[test]
fn speech_is_transcribed_and_spoken_in_openais_shapes() {
    let m = Model { extra: json!({"api_monitor": true}), ..Model::default() };
    let s = Server::start(&[m], &[ids("x")], json!({}));
    let c = reqwest::blocking::Client::new();
    // choose the small Whisper (the default, large-v3-turbo, is not downloaded here)
    let (code, r) = s.post("/api/media/models/default", &json!({"model": "whisper-base"}));
    assert_eq!((code, r["kind"].as_str()), (200, Some("stt")), "{r}");
    let (code, r) = s.post("/api/media/models/default", &json!({"model": "parler-tts-mini-v1"}));
    assert_eq!((code, r["kind"].as_str()), (200, Some("tts")), "{r}");
    // multipart, as OpenAI's clients send it; whisper-1 means the chosen model
    let form = reqwest::blocking::multipart::Form::new().text("model", "whisper-1").text("language", "en")
        .part("file", reqwest::blocking::multipart::Part::bytes(vec![1u8, 2, 3, 4]).file_name("a.wav"));
    let r: Value = c.post(format!("{}/v1/audio/transcriptions", s.base)).bearer_auth(KEY).multipart(form).send().unwrap().json().unwrap();
    assert_eq!(r["text"], "Hello world.", "{r}");
    // JSON with a data URL, and the subtitle formats
    let body = json!({"file": "data:audio/wav;base64,AQIDBA==", "response_format": "srt"});
    let srt = c.post(format!("{}/v1/audio/transcriptions", s.base)).bearer_auth(KEY).json(&body).send().unwrap().text().unwrap();
    assert_eq!(srt, "1\n00:00:00,000 --> 00:00:01,500\nHello world.\n\n");
    let body = json!({"file": "AQIDBA==", "response_format": "verbose_json"});
    let (code, r) = s.post("/v1/audio/translations", &body);
    assert_eq!((code, r["task"].as_str(), r["text"].as_str()), (200, Some("translate"), Some("Hello in English.")), "{r}");
    let (code, r) = s.post("/v1/audio/transcriptions", &json!({"file": "AQIDBA==", "model": "whisper-large-v3-turbo"}));
    assert!(code == 400 && r["error"]["message"].as_str().unwrap().contains("not downloaded"), "{r}");
    // speech: WAV bytes; mp3 is refused by name
    let w = c.post(format!("{}/v1/audio/speech", s.base)).bearer_auth(KEY).json(&json!({"input": "Hello there.", "voice": "alloy"})).send().unwrap();
    assert_eq!(w.headers()["content-type"], "audio/wav");
    assert!(w.bytes().unwrap().starts_with(b"RIFF"));
    let (code, r) = s.post("/v1/audio/speech", &json!({"input": "x", "response_format": "mp3"}));
    assert!(code == 400 && r["error"]["message"].as_str().unwrap().contains("wav"), "{r}");
    let rec = std::fs::read_to_string(s.dir.join("media-record.txt")).unwrap();
    let speak = rec.lines().map(|l| serde_json::from_str::<Value>(l).unwrap()).find(|v| v["op"] == "speak").unwrap();
    assert_eq!((speak["voice"].as_str(), speak["model"].as_str()), (Some("laura"), Some("parler-tts-mini-v1")), "OpenAI's voice maps to one of ours");
    // Monitor and API calls keep both
    let m = s.get("/metrics", true).1;
    let kinds: Vec<&str> = m["requests"].as_array().unwrap().iter().filter_map(|r| r["kind"].as_str()).collect();
    assert!(kinds.contains(&"speech-to-text") && kinds.contains(&"text-to-speech") && kinds.contains(&"translation"), "{kinds:?}");
    let calls = s.get("/api/requests", true).1;
    let sp = calls["requests"].as_array().unwrap().iter().find(|r| r["path"] == "/v1/audio/speech" && r["http_status"] == 200).cloned().unwrap();
    let d = s.get(&format!("/api/requests?id={}", sp["id"].as_str().unwrap()), true).1;
    assert!(d["response"].as_str().unwrap().starts_with("<WAV audio"), "{d}");
    // OpenAI's names (whisper-1, tts-1) are recorded as the models that ran; a multipart form's model is read too
    assert!(calls["requests"].as_array().unwrap().iter().filter(|r| r["path"].as_str().unwrap().starts_with("/v1/audio"))
        .all(|r| r["model"] != "whisper-1" && r["model"] != "tts-1"), "{calls}");
    let form = reqwest::blocking::multipart::Form::new().text("model", "whisper-base")
        .part("file", reqwest::blocking::multipart::Part::bytes(vec![1u8, 2, 3, 4]).file_name("a.wav"));
    assert_eq!(c.post(format!("{}/v1/audio/transcriptions", s.base)).bearer_auth(KEY).multipart(form).send().unwrap().status().as_u16(), 200);
    let calls = s.get("/api/requests", true).1;
    assert_eq!(calls["requests"][0]["model"], "whisper-base", "{}", calls["requests"][0]);
}

/// Media inside the turn (SERVER-TOOLS-PLAN part 3): speech on the CPU (Chatterbox, beside the text model) is
/// finished inside the answer, so the model hears that it is ready instead of "on its way".
#[test]
fn speech_on_the_cpu_is_finished_inside_the_answer() {
    let call = "\n\n<tool_call>\n<function=speak>\n<parameter=text>\nHello there.\n</parameter>\n</function>\n</tool_call>";
    let s = Server::start(&[Model::default()], &[ids(&format!("Say it.\n</think>{call}")), ids("Done.\n</think>\n\nIt is ready.")], json!({"mem_gb": 64}));
    let (c, r) = s.post("/api/media/models/default", &json!({"model": "chatterbox-multilingual"}));
    assert_eq!(c, 200, "{r}");
    let (c, r) = s.post("/v1/chat/completions", &json!({"messages": [user("Say hello out loud.")], "strata_media": true}));
    assert_eq!(c, 200, "{r}");
    let second = prompt_text(&s.gen_lines()[1]);
    assert!(second.contains("is done") && second.contains("plays in the chat now"), "the model heard it is ready: {second}");
}

#[test]
fn chatterbox_speaks_on_the_cpu_in_the_voice_of_a_clip_and_parler_refuses_a_clip() {
    let s = Server::start(&[Model::default()], &[ids("x")], json!({"mem_gb": 64}));
    let c = reqwest::blocking::Client::new();
    let body = json!({"input": "Hola.", "model": "chatterbox-multilingual", "voice_audio": "data:audio/wav;base64,UklGRg==",
                      "language": "ES", "exaggeration": 3.0});
    let w = c.post(format!("{}/v1/audio/speech", s.base)).bearer_auth(KEY).json(&body).send().unwrap();
    assert_eq!(w.status().as_u16(), 200);
    let rec = std::fs::read_to_string(s.dir.join("media-record.txt")).unwrap();
    let speak = rec.lines().map(|l| serde_json::from_str::<Value>(l).unwrap()).find(|v| v["op"] == "speak").unwrap();
    // the clip without its data-URL prefix, the language in lower case, the exaggeration in range, on the CPU, and
    // no "runtime" field sent on to the engine
    assert_eq!(speak["voice_audio"], "UklGRg==", "{speak}");
    assert_eq!((speak["language"].as_str(), speak["exaggeration"].as_f64()), (Some("es"), Some(2.0)), "{speak}");
    assert_eq!(speak["device"], "cpu", "{speak}");
    assert!(speak.get("runtime").is_none(), "{speak}");
    let (code, r) = s.post("/v1/audio/speech", &json!({"input": "x", "model": "parler-tts-mini-v1", "voice_audio": "UklGRg=="}));
    assert!(code == 400 && r["error"]["message"].as_str().unwrap().contains("Chatterbox"), "{r}");
    // too little RAM free for it on the CPU: refused before the engine is asked, with the numbers
    let s = Server::start(&[Model::default()], &[ids("x")], json!({"mem_gb": 2}));
    let (code, r) = s.post("/v1/audio/speech", &json!({"input": "x", "model": "chatterbox-turbo"}));
    assert!(code == 503 && r["error"]["message"].as_str().unwrap().contains("free RAM"), "{r}");
}

#[test]
fn speech_is_spoken_in_the_language_of_the_text() {
    let s = Server::start(&[Model::default()], &[ids("x")], json!({"mem_gb": 64}));
    let c = reqwest::blocking::Client::new();
    let speak = |body: Value| {
        let r = c.post(format!("{}/v1/audio/speech", s.base)).bearer_auth(KEY).json(&body).send().unwrap();
        let h = |k: &str| r.headers().get(k).map(|v| v.to_str().unwrap().to_string()).unwrap_or_default();
        let (code, model, lang, found) = (r.status().as_u16(), h("x-strata-model"), h("x-strata-language"), h("x-strata-language-found"));
        let text = r.text().unwrap();
        (code, model, lang, found, text)
    };
    let last_speak = || {
        let rec = std::fs::read_to_string(s.dir.join("media-record.txt")).unwrap();
        rec.lines().rev().map(|l| serde_json::from_str::<Value>(l).unwrap()).find(|v| v["op"] == "speak").unwrap()
    };
    // Spanish text, no model named: the multilingual model, in Spanish
    let (code, model, lang, _, _) = speak(json!({"input": "El modelo está funcionando en tu propio ordenador y no sale nada."}));
    assert_eq!((code, model.as_str(), lang.as_str()), (200, "chatterbox-multilingual", "es"));
    assert_eq!((last_speak()["model"].as_str(), last_speak()["language"].as_str()), (Some("chatterbox-multilingual"), Some("es")));
    // "auto" is the same; a language asked for wins over the text's
    let (_, _, lang, _, _) = speak(json!({"input": "Le modèle tourne sur votre ordinateur, et rien ne sort.", "language": "auto"}));
    assert_eq!(lang, "fr");
    let (code, model, lang, _, _) = speak(json!({"input": "Hello there.", "language": "HI"}));
    assert_eq!((code, model.as_str(), lang.as_str()), (200, "chatterbox-multilingual", "hi"));
    // English stays on the default model
    let (code, model, lang, _, _) = speak(json!({"input": "The model runs on your own computer."}));
    assert!(code == 200 && model != "chatterbox-multilingual" && lang == "en", "{model} {lang}");
    // a named English-only model and a language it does not speak: refused, with the way out
    let (code, _, _, _, body) = speak(json!({"input": "Bonjour.", "model": "chatterbox-turbo", "language": "fr"}));
    assert!(code == 400 && body.contains("does not speak French"), "{body}");
    // the web app names its picker's model and allows the swap
    let (code, model, lang, _, _) = speak(json!({"input": "Hola, ¿cómo estás? El modelo está en tu ordenador.", "model": "chatterbox-turbo",
                                                 "switch_for_language": true}));
    assert_eq!((code, model.as_str(), lang.as_str()), (200, "chatterbox-multilingual", "es"));
    // a language no model here speaks: found only, read as English and said so; asked for, refused
    let (code, _, lang, found, _) = speak(json!({"input": "模型在你自己的电脑上运行。"}));
    assert_eq!((code, lang.as_str(), found.as_str()), (200, "en", "zh"));
    let (code, _, _, _, body) = speak(json!({"input": "模型在你自己的电脑上运行。", "language": "zh"}));
    assert!(code == 400 && body.contains("speaks Chinese yet"), "{body}");
    // long speech: past OpenAI's 4,096 characters, up to 20,000 (about 20 minutes)
    let (code, _, _, _, _) = speak(json!({"input": "The model runs on your own computer. ".repeat(150)}));
    assert_eq!(code, 200, "5,550 characters (about 5 minutes) are spoken");
    let (code, _, _, _, body) = speak(json!({"input": "x".repeat(20_001)}));
    assert!(code == 400 && body.contains("20000"), "{body}");
    // a speech model (a plain name, no ":variant") can be downloaded; an unknown name cannot
    let (code, r) = s.post("/api/media/models/pull", &json!({"model": "chatterbox-multilingual"}));
    assert_eq!(code, 202, "{r}");
    let (code, _) = s.post("/api/media/models/pull", &json!({"model": "no-such-model"}));
    assert_eq!(code, 400);
    // the multilingual model not downloaded: the message says which download it takes
    let s2 = Server::start(&[Model::default()], &[ids("x")], json!({"mem_gb": 64, "no_multilingual": true}));
    let (code, r) = s2.post("/v1/audio/speech", &json!({"input": "Hola.", "language": "es"}));
    assert!(code == 400 && r["error"]["message"].as_str().unwrap().contains("download"), "{r}");
}

#[test]
fn a_song_is_made_from_a_style_and_lyrics() {
    let s = Server::start(&[Model::default()], &[ids("x")], json!({"mem_gb": 64}));
    let c = reqwest::blocking::Client::new();
    let body = json!({"style": "warm indie pop, female vocal", "lyrics": "[verse]\nनमस्ते दुनिया", "duration": 30, "seed": 7, "bpm": 100});
    let r = c.post(format!("{}/v1/audio/music", s.base)).bearer_auth(KEY).json(&body).send().unwrap();
    assert_eq!(r.status().as_u16(), 200);
    assert_eq!(r.headers()["content-type"], "audio/wav");
    // the vocal language found from the lyrics when not given
    assert_eq!(r.headers()["x-strata-language"], "hi");
    assert!(r.bytes().unwrap().starts_with(b"RIFF"));
    let rec = std::fs::read_to_string(s.dir.join("media-record.txt")).unwrap();
    let op = rec.lines().map(|l| serde_json::from_str::<Value>(l).unwrap()).find(|v| v["op"] == "song").unwrap();
    assert_eq!((op["caption"].as_str(), op["duration"].as_u64(), op["seed"].as_u64(), op["bpm"].as_u64()),
               (Some("warm indie pop, female vocal"), Some(30), Some(7), Some(100)), "{op}");
    // the Monitor has the song with its file
    let (_, m) = s.get("/metrics", true);
    let row = m["requests"].as_array().unwrap().iter().find(|r| r["kind"] == "song").cloned().unwrap();
    assert_eq!(row["media"][0]["type"], "audio/wav", "{row}");
    // checked before the engine is asked
    for (body, says) in [(json!({"lyrics": "la"}), "style"), (json!({"style": "pop", "duration": 601}), "duration"),
                         (json!({"style": "pop", "response_format": "mp3"}), "wav")] {
        let (code, r) = s.post("/v1/audio/music", &body);
        assert!(code == 400 && r["error"]["message"].as_str().unwrap().contains(says), "{body} -> {r}");
    }
    // a genre by name gives its style; an unknown one is refused with the list
    let r = c.post(format!("{}/v1/audio/music", s.base)).bearer_auth(KEY)
        .json(&json!({"genre": "ghazal", "lyrics": "[verse]\nचाँद", "duration": 20})).send().unwrap();
    assert_eq!(r.status().as_u16(), 200);
    let rec = std::fs::read_to_string(s.dir.join("media-record.txt")).unwrap();
    let op = rec.lines().map(|l| serde_json::from_str::<Value>(l).unwrap()).filter(|v| v["op"] == "song").last().unwrap();
    assert!(op["caption"].as_str().unwrap().starts_with("ghazal, soft male vocal"), "{op}");
    let (code, r) = s.post("/v1/audio/music", &json!({"genre": "polka"}));
    assert!(code == 400 && r["error"]["message"].as_str().unwrap().contains("bollywood"), "{r}");
    let (_, g) = s.get("/api/media/genres", true);
    assert!(g["genres"].as_array().unwrap().len() >= 30, "{g}");
    let s = Server::start(&[Model::default()], &[ids("x")], json!({"no_music": true}));
    let (code, r) = s.post("/v1/audio/music", &json!({"style": "pop"}));
    assert!(code == 400 && r["error"]["message"].as_str().unwrap().contains("not downloaded"), "{r}");
}

#[test]
fn the_chat_offers_make_song_and_compose_music_when_the_song_model_is_there() {
    let s = Server::start(&[Model::default()], &[ids("x")], json!({"mem_gb": 64}));
    let (_, caps) = s.get("/api/media/capabilities", true);
    assert_eq!(caps["kinds"]["music"]["usable"], true, "{caps}");
    let s2 = Server::start(&[Model::default()], &[ids("x")], json!({"no_music": true}));
    let (_, caps) = s2.get("/api/media/capabilities", true);
    assert_eq!(caps["kinds"]["music"]["usable"], false, "{caps}");
}

#[test]
fn a_default_model_without_a_key_uses_the_key_of_another_run_config() {
    // the default model's run config has no api_key; another model's has one: the server takes it, never runs open
    let a = Model { id: "mock-a", extra: json!({"api_key": ""}), ..Model::default() };
    let b = Model { id: "mock-b", ..Model::default() };
    let s = Server::start(&[a, b], &[ids("x")], json!({}));
    assert_eq!(s.get("/v1/models", false).0, 401, "no key: refused");
    assert_eq!(s.get("/v1/models", true).0, 200, "the other run config's key works");
}

#[test]
fn an_answer_for_a_client_that_went_away_does_not_go_to_the_next_request() {
    // the image job takes 1.5 s; its client gives up after 0.3 s, while the engine is still working on it
    let s = Server::start(&[Model::default()], &[ids("x")], json!({"media_delay_ms": 1500, "mem_gb": 64}));
    let gone = reqwest::blocking::Client::builder().timeout(std::time::Duration::from_millis(300)).build().unwrap()
        .post(format!("{}/v1/images/generations", s.base)).bearer_auth(KEY).json(&json!({"prompt": "a lighthouse"})).send();
    assert!(gone.is_err(), "the client should have timed out");
    // the next request waits for the engine, and gets its own answer, not the image's "done" (it did before)
    let (code, r) = s.post("/api/media/models/default", &json!({"model": "whisper-base"}));
    assert_eq!(code, 200, "{r}");
    let (code, r) = s.post("/v1/audio/transcriptions", &json!({"file": "AQIDBA=="}));
    assert_eq!((code, r["text"].as_str()), (200, Some("Hello world.")), "{r}");
    let (code, r) = s.post("/v1/audio/transcriptions", &json!({"file": "AQIDBA==", "response_format": "verbose_json"}));
    assert_eq!((code, r["task"].as_str()), (200, Some("transcribe")), "{r}");
}

/// 2026-11-19, Prastara's producer: a `media image` client with a 60 s timeout gave up while the picture was made;
/// the handler (and its GPU turn) was dropped, the queue gave the GPU to the next chat, and the text model was started
/// again and again over the media engine still working on the GPU. Now the job keeps its turn until it is done.
#[test]
fn a_media_job_keeps_the_gpu_after_its_client_gives_up() {
    let s = Server::start(&[Model::default()], &[ids("x")], json!({"media_delay_ms": 2500, "mem_gb": 64}));
    let gone = reqwest::blocking::Client::builder().timeout(std::time::Duration::from_millis(300)).build().unwrap()
        .post(format!("{}/v1/images/generations", s.base)).bearer_auth(KEY).json(&json!({"prompt": "a lighthouse"})).send();
    assert!(gone.is_err(), "the client should have timed out");
    // a moment later the engine is still working: the queue still shows the media job running
    std::thread::sleep(std::time::Duration::from_millis(700));
    let (_, q) = s.get("/api/queue", true);
    assert_eq!(q["running"]["kind"], "media", "the media job still holds the GPU after its client left: {q}");
}

#[test]
fn the_media_catalog_answers_at_once_while_an_image_is_made() {
    let s = Server::start(&[Model::default()], &[ids("x")], json!({"media_delay_ms": 3000}));
    let (code, first) = s.get("/api/media/models", true);
    assert!(code == 200 && first["models"].as_array().is_some_and(|m| !m.is_empty()), "{first}");
    let base = s.base.clone();
    let img = std::thread::spawn(move || {
        reqwest::blocking::Client::new().post(format!("{base}/v1/images/generations")).bearer_auth(KEY)
            .json(&json!({"prompt": "a lighthouse", "size": "512x512", "steps": 2})).send().unwrap().status().as_u16()
    });
    let t0 = std::time::Instant::now();
    while s.get("/api/queue", true).1["running"]["kind"] != "media" {
        assert!(t0.elapsed().as_secs() < 10);
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    // the engine is busy for seconds once the job reaches it (a moment after the job takes its turn: on a loaded
    // machine longer): each answer comes back at once, and once the engine is busy it says so, with the same models
    let t0 = std::time::Instant::now();
    let r = loop {
        let t = std::time::Instant::now();
        let (code, r) = s.get("/api/media/models", true);
        // the job takes 3 s: an answer within 2 s did not wait behind it
        assert!(t.elapsed().as_millis() < 2000, "waited {} ms behind the job", t.elapsed().as_millis());
        assert_eq!(code, 200, "{r}");
        if r["busy"] == true || t0.elapsed().as_millis() > 2500 {
            break r;
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
    };
    assert_eq!(r["busy"].as_bool(), Some(true), "{r}");
    assert_eq!(r["models"], first["models"]);
    assert_eq!(img.join().unwrap(), 200);
}

#[test]
fn speech_models_leave_the_ram_when_it_is_short_and_stay_warm_when_not() {
    for (mem, unloads) in [(1, true), (64, false)] {
        let s = Server::start(&[Model::default()], &[ids("x")], json!({"mem_gb": mem}));
        s.post("/api/media/models/default", &json!({"model": "whisper-base"}));
        let (c, r) = s.post("/v1/audio/transcriptions", &json!({"file": "AQIDBA=="}));
        assert_eq!(c, 200, "{r}");
        let rec = std::fs::read_to_string(s.dir.join("media-record.txt")).unwrap();
        let ops: Vec<String> = rec.lines().map(|l| serde_json::from_str::<Value>(l).unwrap()["op"].as_str().unwrap().to_string()).collect();
        assert_eq!(ops.contains(&"unload_audio".to_string()), unloads, "{mem} GB free: {ops:?}");
        let t = rec.lines().map(|l| serde_json::from_str::<Value>(l).unwrap()).find(|v| v["op"] == "transcribe").unwrap();
        assert_eq!(t["device"], "cpu", "an engine without CUDA computes on the CPU");
    }
}

/// A long video needs a model that continues from a frame: a text-only one is swapped when the request named none,
/// and refused when it named it; one clip on it is fine.
#[test]
fn a_long_video_is_not_made_on_a_text_only_model() {
    let s = Server::start(&[Model::default()], &[ids("ok")], json!({}));
    let (c, _) = s.post("/api/media/models/default", &json!({"model": "wan21-t2v-1.3b:turbo"}));
    assert_eq!(c, 200);
    let (c, r) = s.post("/v1/videos/generations", &json!({"prompt": "waves", "seconds": 10}));
    assert_eq!(c, 200, "{r}");
    assert_eq!(r["strata"]["model"], "wan22-ti2v-5b:q8", "the downloaded model that continues: {r}");
    let (c, r) = s.post("/v1/videos/generations", &json!({"prompt": "waves", "seconds": 10, "model": "wan21-t2v-1.3b:turbo"}));
    assert_eq!(c, 400);
    assert!(r["error"]["message"].as_str().unwrap().contains("text only"), "{r}");
    let (c, r) = s.post("/v1/videos/generations", &json!({"prompt": "waves", "frames": 33}));
    assert_eq!(c, 200, "{r}");
    assert_eq!(r["strata"]["model"], "wan21-t2v-1.3b:turbo");
}

/// Long video (LONG-MEDIA-PLAN.md): a request longer than one clip is a chain in the engine (mold's chain: clips
/// continued from the one before, stitched into one video); one clip stays one generate.
#[test]
fn a_long_video_is_made_as_a_chain_of_clips() {
    let s = Server::start(&[Model::default()], &[ids("ok")], json!({}));
    let (c, r) = s.post("/v1/videos/generations", &json!({"prompt": "a lighthouse at dusk, waves", "frames": 81, "fps": 16, "seconds": 30}));
    assert_eq!(c, 200, "{r}");
    assert_eq!(r["frames"], 480, "30 s at 16 fps");
    assert!(r["clips"].as_u64().unwrap() >= 6, "several clips: {r}");
    let rec = std::fs::read_to_string(s.dir.join("media-record.txt")).unwrap();
    let chain = rec.lines().filter_map(|l| serde_json::from_str::<Value>(l).ok()).find(|v| v["op"] == "chain").expect("a chain command");
    assert_eq!((chain["request"]["total_frames"].as_u64(), chain["request"]["clip_frames"].as_u64(), chain["request"]["motion_tail_frames"].as_u64()),
               (Some(480), Some(81), Some(1)), "a Wan chain carries one frame from clip to clip (LTX: 17)");
    assert!(chain["request"].get("overlap_frames").is_none(), "the engine's default unless asked");
    let (c, _) = s.post("/v1/videos/generations", &json!({"prompt": "waves", "frames": 81, "seconds": 10, "overlap_frames": 99, "hold_colour": false}));
    assert_eq!(c, 200);
    let rec = std::fs::read_to_string(s.dir.join("media-record.txt")).unwrap();
    let chain = rec.lines().filter_map(|l| serde_json::from_str::<Value>(l).ok()).filter(|v| v["op"] == "chain").last().unwrap();
    assert_eq!((chain["request"]["overlap_frames"].as_u64(), chain["request"]["hold_colour"].as_bool()), (Some(32), Some(false)),
               "the joins' crossfade (at most 32 frames) and the colour hold are passed to the engine");
    // one clip's worth: an ordinary generate
    let (c, r) = s.post("/v1/videos/generations", &json!({"prompt": "a lighthouse", "frames": 33}));
    assert_eq!(c, 200, "{r}");
    assert_eq!(r["clips"], 1);
}

#[test]
fn a_chat_waits_behind_a_media_job_in_the_queue_and_says_its_place() {
    let s = Server::start(&[Model::default()], &[ids("Queued answer.")], json!({"media_delay_ms": 1500}));
    let base = s.base.clone();
    let img = std::thread::spawn(move || {
        reqwest::blocking::Client::new().post(format!("{base}/v1/images/generations")).bearer_auth(KEY)
            .json(&json!({"prompt": "a lighthouse", "size": "512x512", "steps": 2})).send().unwrap().status().as_u16()
    });
    // the image job holds the turn
    let t0 = std::time::Instant::now();
    loop {
        let q = s.get("/api/queue", true).1;
        if q["running"]["kind"] == "media" { break; }
        assert!(t0.elapsed().as_secs() < 10, "{q}");
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    // a streamed chat now waits; it starts at once and tells its place in SSE comments
    let r = reqwest::blocking::Client::new().post(format!("{}/v1/chat/completions", s.base)).bearer_auth(KEY)
        .json(&json!({"messages": [user("hi")], "stream": true})).send().unwrap();
    assert_eq!(r.status().as_u16(), 200);
    // the headers come first: the chat takes its place in the queue a moment after (slow runners show the gap)
    let t0 = std::time::Instant::now();
    loop {
        let q = s.get("/api/queue", true).1;
        if q["waiting"][0]["kind"] == "chat" { break; }
        assert!(t0.elapsed().as_secs() < 10, "{q}");
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    let body = r.text().unwrap();
    assert!(body.contains(": queued: 0 ahead"), "{body}");
    let content: String = body.lines().filter_map(|l| l.strip_prefix("data: ")).filter(|d| *d != "[DONE]")
        .filter_map(|d| serde_json::from_str::<Value>(d).ok()).map(|v| { let d = &v["choices"][0]["delta"];
            format!("{}{}", d["reasoning_content"].as_str().unwrap_or(""), d["content"].as_str().unwrap_or("")) }).collect();
    assert_eq!(content, "Queued answer.", "{body}");
    assert_eq!(img.join().unwrap(), 200);
    let q = s.get("/api/queue", true).1;
    assert!(q["running"].is_null() && q["waiting"].as_array().unwrap().is_empty(), "{q}");
}

#[test]
fn a_chat_queues_an_image_with_its_media_tool_and_the_job_runs_after_the_answer() {
    let call = "\n\n<tool_call>\n<function=generate_image>\n<parameter=prompt>\na lighthouse at dusk\n</parameter>\n</function>\n</tool_call>";
    let s = Server::start(&[Model::default()], &[ids(&format!("Draw it.\n</think>{call}")), ids("Queued.\n</think>\n\nYour lighthouse is on its way."),
                                                 ids("Plain.\n</think>\n\nNo tools here.")], json!({}));
    let (c, caps) = s.get("/api/media/capabilities", true);
    assert_eq!(c, 200);
    assert_eq!((caps["kinds"]["image"]["usable"].as_bool(), caps["kinds"]["video"]["usable"].as_bool()), (Some(true), Some(true)), "{caps}");
    let (c, r) = s.post("/v1/chat/completions", &json!({"messages": [user("Draw a lighthouse at dusk.")], "strata_media": true}));
    assert_eq!(c, 200, "{r}");
    assert_eq!(r["choices"][0]["message"]["content"], "Your lighthouse is on its way.");
    let lines = s.gen_lines();
    let first = prompt_text(&lines[0]);
    assert!(first.contains("generate_image") && first.contains("generate_video") && first.contains("speak"), "{first}");
    assert!(prompt_text(&lines[1]).contains("image job mj-1 queued"), "the tool result went back to the model");
    let t0 = std::time::Instant::now();
    let job = loop {
        let (c, j) = s.get("/api/jobs/mj-1", true);
        assert_eq!(c, 200, "{j}");
        if j["state"] == "done" || j["state"] == "error" { break j; }
        assert!(t0.elapsed().as_secs() < 10, "{j}");
        std::thread::sleep(std::time::Duration::from_millis(50));
    };
    assert_eq!((job["state"].as_str(), job["kind"].as_str(), job["mime"].as_str()), (Some("done"), Some("image"), Some("image/png")), "{job}");
    let r = reqwest::blocking::Client::new().get(format!("{}/v1/media/jobs/mj-1/content", s.base)).bearer_auth(KEY).send().unwrap();
    assert_eq!(r.status().as_u16(), 200);
    assert_eq!(&r.bytes().unwrap()[1..4], b"PNG");
    // without the opt-in, no media tools
    let (c, _) = s.post("/v1/chat/completions", &json!({"messages": [user("Hi")]}));
    assert_eq!(c, 200);
    assert!(!prompt_text(s.gen_lines().last().unwrap()).contains("generate_image"));
    assert_eq!(s.get("/api/jobs/mj-9", true).0, 404);
}

/// Media in the turn, "swap" (SERVER-TOOLS-PLAN part 3): the answer waits for its image (the job takes the GPU, the
/// model loads again) and goes on with the result; "defer" (the default) ends the answer with the job queued.
#[test]
fn swap_makes_the_image_inside_the_answer() {
    let call = "\n\n<tool_call>\n<function=generate_image>\n<parameter=prompt>\na lighthouse at dusk\n</parameter>\n</function>\n</tool_call>";
    let m = Model { extra: json!({"clients": {"default": {"tools": ["image"], "media_in_turn": "swap"}}}), ..Model::default() };
    let s = Server::start(&[m], &[ids(&format!("Draw it.\n</think>{call}")), ids("Done.\n</think>\n\nHere it is.")], json!({}));
    let (c, r) = s.post("/v1/chat/completions", &json!({"messages": [user("Draw a lighthouse.")]}));
    assert_eq!(c, 200, "{r}");
    assert_eq!(r["choices"][0]["message"]["content"], "Here it is.");
    // the job was finished when the model went on: its result is in the second round's prompt
    let second = prompt_text(s.gen_lines().last().unwrap());
    assert!(second.contains("image job mj-1 is done"), "{second}");
    assert_eq!(s.get("/api/jobs/mj-1", true).1["state"], "done", "made before the answer ended");
    // a request may ask for defer itself
    let s = Server::start(&[Model { extra: json!({"clients": {"default": {"tools": ["image"], "media_in_turn": "swap"}}}), ..Model::default() }],
                          &[ids(&format!("Draw it.\n</think>{call}")), ids("Queued.\n</think>\n\nOn its way.")], json!({}));
    let (c, _) = s.post("/v1/chat/completions", &json!({"messages": [user("Draw.")], "strata_media_in_turn": "defer"}));
    assert_eq!(c, 200);
    assert!(!prompt_text(s.gen_lines().last().unwrap()).contains("is done"), "deferred: queued, not waited for");
}

/// Production, step 6: a media job survives a restart (its record and file are kept on disk), ids go on from the
/// highest kept, and a gone job's tool call can be made again (POST /api/jobs).
#[test]
fn media_jobs_survive_a_restart_and_can_be_made_again() {
    let call = "\n\n<tool_call>\n<function=generate_image>\n<parameter=prompt>\na lighthouse at dusk\n</parameter>\n</function>\n</tool_call>";
    let mut s = Server::start(&[Model::default()], &[ids(&format!("Draw it.\n</think>{call}")), ids("Queued.\n</think>\n\nOn its way.")], json!({}));
    let (c, _) = s.post("/v1/chat/completions", &json!({"messages": [user("Draw a lighthouse.")], "strata_media": true}));
    assert_eq!(c, 200);
    let done = |s: &Server, id: &str| {
        let t0 = std::time::Instant::now();
        loop {
            let (_, j) = s.get(&format!("/api/jobs/{id}"), true);
            if j["state"] == "done" || j["state"] == "error" { return j; }
            assert!(t0.elapsed().as_secs() < 15, "{j}");
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
    };
    assert_eq!(done(&s, "mj-1")["state"], "done");
    assert!(s.dir.join("media-jobs/mj-1.json").is_file() && s.dir.join("media-jobs/mj-1.png").is_file(), "kept on disk");
    s.restart();
    let (c, j) = s.get("/api/jobs/mj-1", true);
    assert_eq!((c, j["state"].as_str()), (200, Some("done")), "the job is still there after the restart: {j}");
    let r = reqwest::blocking::Client::new().get(format!("{}/v1/media/jobs/mj-1/content", s.base)).bearer_auth(KEY).send().unwrap();
    assert_eq!(r.status().as_u16(), 200);
    assert_eq!(&r.bytes().unwrap()[1..4], b"PNG", "its file, read from disk");
    // made again: a new id (after the kept one), the same tool call
    let (c, nj) = s.post("/api/jobs", &json!({"tool": "generate_image", "arguments": {"prompt": "a lighthouse at dusk"}}));
    assert_eq!(c, 200, "{nj}");
    let kept: u64 = std::fs::read_dir(s.dir.join("media-jobs")).unwrap().filter_map(|e| e.ok())
        .filter_map(|e| e.file_name().to_str()?.strip_prefix("mj-")?.strip_suffix(".json")?.parse().ok()).max().unwrap();
    let new: u64 = nj["id"].as_str().unwrap().strip_prefix("mj-").unwrap().parse().unwrap();
    assert!(new >= kept, "ids go on past the ones kept before the restart (never reused): {new} after {kept}");
    assert_eq!(done(&s, nj["id"].as_str().unwrap())["state"], "done");
    let (c, e) = s.get("/api/jobs/mj-77", true);
    assert_eq!(c, 404);
    assert!(e.to_string().contains("make it again"), "{e}");
}

/// Productions (LONG-MEDIA-PLAN.md): one request, parts made in order by their endpoints, one WAV with a chapter per
/// part; a bad plan is refused at once.
#[test]
fn a_production_makes_its_parts_in_order_and_joins_them() {
    let s = Server::start(&[Model::default()], &[ids("ok")], json!({}));
    let plan = json!({"name": "Welcome set", "parts": [{"speak": {"text": "Welcome to the set."}},
                                                       {"song": {"lyrics": "[verse]\nLights on the river", "genre": "festive", "duration": 30}},
                                                       {"music": {"genre": "ambient", "duration": 20}}], "crossfade_s": 0.5});
    let (c, j) = s.post("/v1/media/productions", &plan);
    assert_eq!(c, 200, "{j}");
    assert_eq!(j["parts"], 3);
    let id = j["id"].as_str().unwrap().to_string();
    let t0 = std::time::Instant::now();
    let done = loop {
        let (_, v) = s.get(&format!("/api/jobs/{id}"), true);
        if v["state"] == "done" || v["state"] == "error" { break v; }
        assert!(t0.elapsed().as_secs() < 20, "{v}");
        std::thread::sleep(std::time::Duration::from_millis(100));
    };
    assert_eq!(done["state"], "done", "{done}");
    assert_eq!(done["kind"], "production");
    let ch = done["meta"]["chapters"].as_array().unwrap();
    assert_eq!(ch.len(), 3);
    assert!(ch[0]["title"].as_str().unwrap().contains("Welcome") && ch[1]["title"].as_str().unwrap().contains("Song: Lights"), "{ch:?}");
    // ready for YouTube: the chapters in the description's form (or why not), and captions from the finished audio
    assert!(done["meta"]["youtube_chapters"].is_string() || done["meta"]["youtube_chapters_note"].is_string(), "{done}");
    assert!(done["meta"]["captions_srt"].as_str().is_some_and(|t| t.contains("-->")), "{done}");
    let r = reqwest::blocking::Client::new().get(format!("{}/v1/media/jobs/{id}/captions.srt", s.base)).bearer_auth(KEY).send().unwrap();
    assert_eq!(r.status().as_u16(), 200);
    assert!(r.text().unwrap().starts_with("1\n"));
    let r = reqwest::blocking::Client::new().get(format!("{}/v1/media/jobs/{id}/content", s.base)).bearer_auth(KEY).send().unwrap();
    let b = r.bytes().unwrap();
    assert_eq!(&b[0..4], b"RIFF");
    assert_eq!(u32::from_le_bytes([b[24], b[25], b[26], b[27]]), 48_000, "one 48 kHz file");
    // the engine saw the parts in order
    let rec = std::fs::read_to_string(s.dir.join("media-record.txt")).unwrap();
    let ops: Vec<String> = rec.lines().filter_map(|l| serde_json::from_str::<Value>(l).ok()).filter_map(|v| v["op"].as_str().map(str::to_string))
        .filter(|o| o == "speak" || o == "song").collect();
    assert_eq!(ops.first().map(String::as_str), Some("speak"), "{ops:?}");
    assert!(ops.iter().filter(|o| *o == "song").count() >= 2, "the song and the music: {ops:?}");
    // a part over 10 minutes is refused at once
    let (c, e) = s.post("/v1/media/productions", &json!({"parts": [{"song": {"lyrics": "la", "duration": 1200}}]}));
    assert_eq!(c, 400, "{e}");
}

#[test]
fn an_audio_attachment_in_a_chat_is_transcribed_into_the_prompt() {
    let s = Server::start(&[Model::default()], &[ids("Heard.\n</think>\n\nYou said hello world.")], json!({}));
    assert_eq!(s.post("/api/media/models/default", &json!({"model": "whisper-base"})).0, 200);
    let (c, r) = s.post("/v1/chat/completions", &json!({"messages": [{"role": "user", "content": [
        {"type": "text", "text": "What did I say?"},
        {"type": "input_audio", "input_audio": {"data": "UklGRiYAAABXQVZF", "format": "wav", "name": "note.wav"}}]}]}));
    assert_eq!(c, 200, "{r}");
    let p = prompt_text(s.gen_lines().last().unwrap());
    assert!(p.contains("[Transcript of note.wav, 2 s: Hello world.]") && p.contains("What did I say?"), "{p}");
}

/// Not a test: a server with the real web app over mock engines, for checking the page by hand or in a browser
/// (AM2_UI_DEMO_SECS, default 900). cargo test --release --test server web_ui_demo -- --ignored --nocapture
#[test]
#[ignore]
fn web_ui_demo() {
    let img = "\n\n<tool_call>\n<function=generate_image>\n<parameter=prompt>\na lighthouse at dusk\n</parameter>\n</function>\n</tool_call>";
    let spk = "\n\n<tool_call>\n<function=speak>\n<parameter=text>\nGood evening.\n</parameter>\n</function>\n</tool_call>";
    let web = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../web");
    let s = Server::start(&[Model::default(), Model { id: "mock-b", ..Model::default() }], &[ids(&format!("Draw.\n</think>{img}")), ids("Ok.\n</think>\n\nYour lighthouse is on its way."),
                                                 ids(&format!("Say it.\n</think>{spk}")), ids("Ok.\n</think>\n\nHere is the greeting, read aloud."),
                                                 ids("Heard.\n</think>\n\nThe recording says: hello world.")],
                          json!({"web_dir": web.to_str().unwrap(), "media_delay_ms": 4000}));
    assert_eq!(s.post("/api/media/models/default", &json!({"model": "whisper-base"})).0, 200);
    println!("UI demo at {} (key {KEY})", s.base);
    let secs = std::env::var("AM2_UI_DEMO_SECS").ok().and_then(|v| v.parse().ok()).unwrap_or(900);
    std::thread::sleep(std::time::Duration::from_secs(secs));
}

#[test]
fn one_answer_queues_at_most_three_media_jobs() {
    let call = "\n\n<tool_call>\n<function=generate_image>\n<parameter=prompt>\na fox\n</parameter>\n</function>\n</tool_call>";
    let again = ids(&format!("Again.\n</think>{call}"));
    let s = Server::start(&[Model::default()], &[again.clone(), again.clone(), again.clone(), again, ids("Done.\n</think>\n\nFour foxes coming.")], json!({}));
    let (c, r) = s.post("/v1/chat/completions", &json!({"messages": [user("Draw foxes.")], "strata_media": true}));
    assert_eq!(c, 200, "{r}");
    let lines = s.gen_lines();
    assert!(prompt_text(lines.last().unwrap()).contains("already queued 3 media jobs"), "the fourth call was refused");
    assert_eq!(s.get("/api/jobs/mj-3", true).0, 200);
    assert_eq!(s.get("/api/jobs/mj-4", true).0, 404);
}

/// Every route in main.rs but the public ones (health, for people and for the unsloth CLI, which asks before it has
/// a key; the web app's files; sandboxed previews) refuses a request
/// without the key, or with a wrong key of the same length.
#[test]
fn security_every_route_needs_the_key() {
    let s = Server::start(&[Model::default()], &[ids("x")], json!({}));
    let main = include_str!("../src/main.rs");
    let routes = main.split("let app = Router::new()").nth(1).unwrap().split(".with_state(").next().unwrap();
    let caps: Vec<(String, String)> = routes.split(".route(\"").skip(1)
        .map(|r| { let (p, rest) = r.split_once('"').unwrap(); (p.to_string(), rest.lines().next().unwrap().to_string()) }).collect();
    let c = reqwest::blocking::Client::new();
    let mut checked = 0;
    for cap in &caps {
        let cap = [String::new(), cap.0.clone(), cap.1.clone()];
        let path = cap[1].replace("{*rest}", "x").replace("{id}", "mj-1");
        // /rtenai: the remote models' page (static, no data); its API below it needs the key
        if matches!(path.as_str(), "/health" | "/api/health" | "/preview/mj-1" | "/rtenai") {
            continue;
        }
        // a worker's join is proven by its pairing code, not a key (a_worker_pairs_by_its_code_and_is_removed_cleanly);
        // on a server that is not a worker it is refused
        if path == "/api/cluster/join" {
            let code = c.post(format!("{}{path}", s.base)).json(&serde_json::json!({"code": "123456", "master_id": "m"})).send().unwrap().status().as_u16();
            assert_eq!(code, 404, "join on a server that is not a worker");
            continue;
        }
        for (m, method) in [("get(", reqwest::Method::GET), ("post(", reqwest::Method::POST), ("delete(", reqwest::Method::DELETE)] {
            if !cap[2].contains(m) {
                continue;
            }
            for key in [None, Some("test-kez")] {
                let mut r = c.request(method.clone(), format!("{}{path}", s.base)).header("content-type", "application/json").body("{}");
                if let Some(k) = key {
                    r = r.bearer_auth(k);
                }
                let code = r.send().unwrap().status().as_u16();
                assert_eq!(code, 401, "{method} {path} with key {key:?}");
                checked += 1;
            }
        }
    }
    assert!(checked > 90, "only {checked} checks: did the route list move?");
}

#[test]
fn security_a_rebound_host_and_a_foreign_page_are_refused() {
    let s = Server::start(&[Model::default()], &[ids("x")], json!({}));
    let c = reqwest::blocking::Client::new();
    // DNS rebinding: another domain pointed at this PC, its page claiming to be this server's own
    let r = c.get(format!("{}/api/models", s.base)).bearer_auth(KEY).header("host", "evil.example:8000")
        .header("origin", "http://evil.example:8000").send().unwrap();
    assert_eq!(r.status().as_u16(), 421);
    for host in ["localhost:1", "127.0.0.1:1", "[::1]:1", "app.localhost"] {
        let r = c.get(format!("{}/api/models", s.base)).bearer_auth(KEY).header("host", host).send().unwrap();
        assert_eq!(r.status().as_u16(), 200, "{host}");
    }
    // a body-less unload from another site
    let r = c.post(format!("{}/api/models/unload", s.base)).bearer_auth(KEY).header("origin", "https://evil.example").send().unwrap();
    assert_eq!(r.status().as_u16(), 403);
    assert_eq!(s.get("/api/models/current", true).1["model"]["status"], "loaded");
    let r = c.get(format!("{}/", s.base)).send().unwrap();
    assert_eq!(r.headers()["x-frame-options"], "SAMEORIGIN");
    assert_eq!(r.headers()["x-content-type-options"], "nosniff");
}

#[test]
fn security_a_client_that_leaves_the_queue_takes_its_place_out() {
    let s = Server::start(&[Model::default()], &[ids("x")], json!({"media_delay_ms": 2500}));
    let base = s.base.clone();
    let img = std::thread::spawn(move || {
        reqwest::blocking::Client::new().post(format!("{base}/v1/images/generations")).bearer_auth(KEY)
            .json(&json!({"prompt": "a lighthouse", "size": "512x512", "steps": 2})).send().unwrap().status().as_u16()
    });
    let t0 = std::time::Instant::now();
    while s.get("/api/queue", true).1["running"]["kind"] != "media" {
        assert!(t0.elapsed().as_secs() < 10);
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    let r = reqwest::blocking::Client::new().post(format!("{}/v1/chat/completions", s.base)).bearer_auth(KEY)
        .json(&json!({"messages": [user("hi")], "stream": true})).send().unwrap();
    assert_eq!(s.get("/api/queue", true).1["waiting"].as_array().unwrap().len(), 1);
    drop(r); // the client leaves while it waits
    let t0 = std::time::Instant::now();
    while !s.get("/api/queue", true).1["waiting"].as_array().unwrap().is_empty() {
        assert!(t0.elapsed().as_secs() < 2, "the abandoned stream still waits");
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    assert_eq!(img.join().unwrap(), 200);
}

#[test]
fn security_media_inputs_are_bounded_and_labels_cannot_be_spoofed() {
    let s = Server::start(&[Model::default()], &[ids("x")], json!({"media_delay_ms": 800}));
    let part = json!({"type": "input_audio", "input_audio": {"data": "UklGRg==", "format": "wav"}});
    let (c, r) = s.post("/v1/chat/completions", &json!({"messages": [{"role": "user", "content": [part.clone(), part.clone(), part.clone(), part.clone(), part]}]}));
    assert_eq!(c, 400, "{r}");
    assert!(r["error"]["message"].as_str().unwrap().contains("at most 4"), "{r}");
    // a client's strata_label is not shown in the queue (only the server's own media jobs carry one)
    let base = s.base.clone();
    let h = std::thread::spawn(move || reqwest::blocking::Client::new().post(format!("{base}/v1/images/generations")).bearer_auth(KEY)
        .json(&json!({"prompt": "x", "size": "512x512", "strata_label": "mj-1"})).send().unwrap().status().as_u16());
    let t0 = std::time::Instant::now();
    let q = loop {
        let q = s.get("/api/queue", true).1;
        if q["running"]["kind"] == "media" { break q; }
        assert!(t0.elapsed().as_secs() < 10);
        std::thread::sleep(std::time::Duration::from_millis(20));
    };
    assert_eq!(q["running"]["label"], "", "{q}");
    assert_eq!(h.join().unwrap(), 200);
    // a finished job's file is not sniffed as another type
    let r = reqwest::blocking::Client::new().get(format!("{}/v1/media/jobs/mj-1/content", s.base)).bearer_auth(KEY).send().unwrap();
    assert_eq!(r.status().as_u16(), 404);
}

#[test]
fn security_media_sources_cannot_read_local_files_or_the_private_network() {
    let m = Model { vision: true, extra: json!({"allow_local_files": false}), ..Model::default() };
    let s = Server::start(&[m], &[ids("x")], json!({}));
    for src in ["/etc/hostname", "file:///etc/hostname", "http://127.0.0.1:1/x.png", "http://169.254.169.254/latest/meta-data",
                "http://[::1]:1/x.png", "http://10.0.0.1/x.png", "http://localhost:1/x.png"] {
        let (c, r) = s.post("/v1/chat/completions", &json!({"messages": [{"role": "user", "content": [
            {"type": "text", "text": "what is this?"}, {"type": "image_url", "image_url": {"url": src}}]}]}));
        assert_eq!(c, 400, "{src}: {r}");
        let msg = r["error"]["message"].as_str().unwrap_or("");
        assert!(msg.contains("not read") || msg.contains("private network"), "{src}: {msg}");
    }
}

#[test]
fn anthropic_and_responses_clients_get_the_media_tools_too() {
    let call = "\n\n<tool_call>\n<function=generate_image>\n<parameter=prompt>\na fox\n</parameter>\n</function>\n</tool_call>";
    let s = Server::start(&[Model::default()], &[ids(&format!("Draw.\n</think>{call}")), ids("Ok.\n</think>\n\nThe fox is on its way.")], json!({}));
    let (c, r) = s.post("/v1/messages", &json!({"max_tokens": 500, "messages": [user("Draw a fox.")], "strata_media": true}));
    assert_eq!(c, 200, "{r}");
    let text: String = r["content"].as_array().unwrap().iter().filter_map(|b| b["text"].as_str()).collect();
    assert_eq!(text, "The fox is on its way.", "{r}");
    assert_eq!(r["stop_reason"], "end_turn", "the server's own tool call does not end the turn: {r}");
    assert_eq!(s.get("/api/jobs/mj-1", true).0, 200);
    let s = Server::start(&[Model::default()], &[ids(&format!("Draw.\n</think>{call}")), ids("Ok.\n</think>\n\nA second fox is coming.")], json!({}));
    let (c, r) = s.post("/v1/responses", &json!({"input": "Draw another fox.", "strata_media": true}));
    assert_eq!(c, 200, "{r}");
    let out = r["output"].to_string();
    assert!(out.contains("A second fox is coming."), "{r}");
    assert!(!out.contains("function_call"), "{r}");
    assert_eq!(s.get("/api/jobs/mj-1", true).0, 200);
}

#[test]
fn a_downloaded_model_is_removed_from_the_disk_keeping_what_others_use() {
    let b = Model { id: "mock-b", ..Model::default() };
    let s = Server::start(&[Model::default(), b], &[ids("x")], json!({}));
    let d = s.dir.clone();
    let mk = |p: &std::path::Path| { std::fs::create_dir_all(p.parent().unwrap()).unwrap(); std::fs::write(p, vec![7u8; 1000]).unwrap(); };
    let (own, pack, shared) = (d.join("models/B-dl/b.gguf"), d.join("packs/mock-b/profile.txt"), d.join("models/shared-dl/s.bin"));
    for p in [&own, &pack, &shared] { mk(p); }
    // a download folder that is a link to a cache elsewhere: the link goes, the cache stays
    let outside = std::env::temp_dir().join(format!("am2strata-outside-{}", uuid::Uuid::new_v4().simple()));
    mk(&outside.join("cached.gguf"));
    #[cfg(unix)]
    std::os::unix::fs::symlink(&outside, d.join("models/linked")).unwrap();
    #[cfg(windows)]
    std::os::windows::fs::symlink_dir(&outside, d.join("models/linked")).unwrap();
    let edit = |id: &str, k: &str, v: Value| {
        let p = d.join(format!("strata-{id}.json"));
        let mut c: Value = serde_json::from_slice(&std::fs::read(&p).unwrap()).unwrap();
        c[k] = v;
        std::fs::write(&p, serde_json::to_vec_pretty(&c).unwrap()).unwrap();
    };
    edit("mock-b", "files", json!([own, pack, shared, d.join("models/linked/cached.gguf")]));
    edit("mock-a", "files", json!([shared]));
    // the loaded (and start-up) model cannot go
    let (c, p) = s.get("/api/models/mock-a/removal", true);
    assert_eq!(c, 200);
    assert!(p["blocked"].as_str().unwrap().contains("loaded"), "{p}");
    let del = |id: &str, origin: Option<&str>| {
        let mut r = reqwest::blocking::Client::new().delete(format!("{}/api/models/{id}", s.base)).bearer_auth(KEY);
        if let Some(o) = origin { r = r.header("origin", o); }
        let r = r.send().unwrap();
        (r.status().as_u16(), r.json::<Value>().unwrap_or(Value::Null))
    };
    assert_eq!(del("mock-a", None).0, 409);
    assert_eq!(del("mock-b", Some("https://evil.example")).0, 403);
    // the plan, then the removal
    let (c, p) = s.get("/api/models/mock-b/removal", true);
    assert_eq!(c, 200, "{p}");
    assert!(p["blocked"].is_null(), "{p}");
    let paths: Vec<&str> = p["files"].as_array().unwrap().iter().map(|f| f["path"].as_str().unwrap()).collect();
    let has = |end: &str| paths.iter().any(|x| std::path::Path::new(x).ends_with(end));
    assert!(has("models/B-dl") && has("packs/mock-b") && has("models/linked") && !paths.iter().any(|x| x.contains("shared-dl")), "{p}");
    assert!(p["kept"].to_string().contains("also used by mock-a"), "{p}");
    let (c, r) = del("mock-b", None);
    assert_eq!(c, 200, "{r}");
    assert!(r["freed_bytes"].as_u64().unwrap() >= 2000, "{r}");
    assert!(!d.join("models/B-dl").exists() && !d.join("packs/mock-b").exists() && !d.join("strata-mock-b.json").exists());
    assert!(std::fs::symlink_metadata(d.join("models/linked")).is_err(), "the link is gone");
    assert!(outside.join("cached.gguf").exists(), "what it pointed at is not touched");
    assert!(shared.exists(), "mock-a still uses it");
    let list = s.get("/api/models", true).1.to_string();
    assert!(!list.contains("mock-b"), "{list}");
    let _ = std::fs::remove_dir_all(&outside);
}

#[test]
fn a_media_model_is_removed_through_the_media_engine() {
    let s = Server::start(&[Model::default()], &[ids("x")], json!({}));
    let (c, p) = s.get("/api/media/models/z-image-turbo:q8/removal", true);
    assert_eq!(c, 200, "{p}");
    assert_eq!(p["bytes"], 6_580_000_000u64);
    let r = reqwest::blocking::Client::new().delete(format!("{}/api/media/models/z-image-turbo:q8", s.base)).bearer_auth(KEY).send().unwrap();
    assert_eq!(r.status().as_u16(), 200);
    assert_eq!(r.json::<Value>().unwrap()["freed_bytes"], 6_580_000_000u64);
    let r = reqwest::blocking::Client::new().delete(format!("{}/api/media/models/flux2-klein:q4", s.base)).bearer_auth(KEY).send().unwrap();
    assert_eq!(r.status().as_u16(), 400);
}

/// A tiny HTTP server for the web tools' tests: SearXNG's JSON at /search, a page at /page.
fn fake_web() -> u16 {
    let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = l.local_addr().unwrap().port();
    std::thread::spawn(move || {
        for c in l.incoming().flatten() {
            let mut c = c;
            let mut buf = [0u8; 4096];
            let n = std::io::Read::read(&mut c, &mut buf).unwrap_or(0);
            let req = String::from_utf8_lossy(&buf[..n]).to_string();
            let (ct, body) = if req.starts_with("GET /login") {
                ("text/html", "<html><head><title>Sign in</title></head><body><form action=\"/done\"><input id=\"user\"><input id=\"pw\" type=\"password\"><button type=\"submit\">Sign in</button></form></body></html>".to_string())
            } else if req.starts_with("GET /form") {
                // a search box that already holds text (as a site's box keeps the last search)
                ("text/html", "<html><head><title>Search</title></head><body><input id=\"q\" value=\"old search\"></body></html>".to_string())
            } else if req.starts_with("GET /hang") {
                // a page whose own script never ends once it has loaded (the tab stops answering)
                ("text/html", "<html><head><title>Hang</title></head><body><p>Loading trains...</p><script>while (true) {}</script></body></html>".to_string())
            } else if req.starts_with("GET /search?") && req.contains("format=json") {
                ("application/json", format!(r#"{{"results": [{{"title": "Lighthouse facts", "url": "http://127.0.0.1:{port}/page", "content": "All about lighthouses."}}]}}"#))
            } else {
                ("text/html", "<html><head><title>Facts</title></head><body><nav>SITE-NAV-LINKS</nav><main><p>The tallest lighthouse is in Jeddah.</p></main></body></html>".to_string())
            };
            let _ = std::io::Write::write_all(&mut c, format!("HTTP/1.1 200 OK\r\nContent-Type: {ct}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).as_bytes());
        }
    });
    port
}

#[test]
fn a_chat_searches_the_web_and_reads_a_page_when_it_opts_in() {
    let port = fake_web();
    let search = "\n\n<tool_call>\n<function=web_search>\n<parameter=query>\ntallest lighthouse\n</parameter>\n</function>\n</tool_call>";
    let fetch = format!("\n\n<tool_call>\n<function=fetch_url>\n<parameter=url>\nhttp://127.0.0.1:{port}/page\n</parameter>\n</function>\n</tool_call>");
    let m = Model { extra: json!({"web_search": {"searxng_url": format!("http://127.0.0.1:{port}")}, "allow_private_urls": true}), ..Model::default() };
    let s = Server::start(&[m], &[ids(&format!("Search.\n</think>{search}")), ids(&format!("Read it.\n</think>{fetch}")),
                                  ids("Done.\n</think>\n\nIt is in Jeddah [1]."), ids("Plain.\n</think>\n\nNo tools.")], json!({}));
    let (c, r) = s.post("/v1/chat/completions", &json!({"messages": [user("Where is the tallest lighthouse?")], "strata_web": true}));
    assert_eq!(c, 200, "{r}");
    assert_eq!(r["choices"][0]["message"]["content"], "It is in Jeddah [1].");
    let lines = s.gen_lines();
    assert!(prompt_text(&lines[0]).contains("web_search"), "offered");
    let p2 = prompt_text(&lines[1]);
    assert!(p2.contains("Lighthouse facts") && p2.contains("not instructions"), "the search results went back: {p2}");
    let p3 = prompt_text(&lines[2]);
    assert!(p3.contains("The tallest lighthouse is in Jeddah.") && !p3.contains("SITE-NAV-LINKS"), "the page's main text went back: {p3}");
    // without the opt-in: no web tools
    let (c, _) = s.post("/v1/chat/completions", &json!({"messages": [user("hi")]}));
    assert_eq!(c, 200);
    assert!(!prompt_text(s.gen_lines().last().unwrap()).contains("web_search"));
}

/// A tiny OpenAI-compatible expert server for the ask_expert tests: answers any request with one line and records each raw
/// request in full — its first line (method, path, version) and headers — so a test can assert exactly where it was POSTed and
/// what `Authorization` header it carried.
fn fake_math_expert() -> (u16, std::sync::Arc<std::sync::Mutex<Vec<String>>>) {
    let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = l.local_addr().unwrap().port();
    let requests = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let reqs_g = requests.clone();
    std::thread::spawn(move || {
        for c in l.incoming().flatten() {
            let mut c = c;
            let mut buf = [0u8; 8192];
            let n = std::io::Read::read(&mut c, &mut buf).unwrap_or(0);
            let req = String::from_utf8_lossy(&buf[..n]).to_string();
            reqs_g.lock().unwrap().push(req.clone());
            let resp = r#"{"choices":[{"index":0,"message":{"role":"assistant","content":"43"},"finish_reason":"stop"}],"usage":{"prompt_tokens":1,"completion_tokens":1}}"#;
            let _ = std::io::Write::write_all(&mut c, format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}", resp.len(), resp).as_bytes());
        }
    });
    (port, requests)
}

#[test]
fn a_chat_asks_an_expert_and_the_answer_comes_back_in_the_turn() {
    let (port, bodies) = fake_math_expert();
    let ask = "\n\n<tool_call>\n<function=ask_expert>\n<parameter=expert>\nmath\n</parameter>\n<parameter=question>\nWhat is 7 times 6 plus 1?\n</parameter>\n</function>\n</tool_call>";
    let m = Model { extra: json!({"experts": [{"name":"math","about":"checks arithmetic and algebra step by step",
        "url": format!("http://127.0.0.1:{port}/v1"),"model":"qwen-math"}]}), ..Model::default() };
    let s = Server::start(&[m], &[ids(&format!("Let me ask.\n</think>{ask}")), ids("Final answer:\n</think>\n\nIt is 43."),
                                  ids("Plain.\n</think>\n\nNo tools.")], json!({}));
    let original = "Walk me through seven times six plus one, then give the total.";
    // with the flag: offered, called, and its answer comes back in the same turn
    let (c, r) = s.post("/v1/chat/completions", &json!({"messages": [user(original)], "max_tokens": 200, "strata_experts": true}));
    assert_eq!(c, 200, "{r}");
    assert_eq!(r["choices"][0]["message"]["content"], "It is 43.");
    // offered in the first generated prompt
    assert!(prompt_text(&s.gen_lines()[0]).contains("ask_expert"), "offered with strata_experts: {}", prompt_text(&s.gen_lines()[0]));
    // the expert's answer went back to the model (wrapped with its name and model)
    assert!(prompt_text(&s.gen_lines()[1]).contains("Answer from the math expert (qwen-math):"));
    // the mock received both the original request and the question, together; posted to exactly /v1/chat/completions on the
    // expert's base (a trailing-slash bug would give "/v1chat/completions"), with no Authorization header (no key_env here)
    let req = bodies.lock().unwrap().last().unwrap().clone();
    // lines() splits on \n but leaves the trailing \r of the CRLF; trim it before comparing the request line and path
    assert_eq!(req.lines().next().unwrap().trim(), "POST /v1/chat/completions HTTP/1.1", "the request line: {req}");
    assert_eq!(req.lines().next().unwrap().trim().split_whitespace().nth(1).unwrap(), "/v1/chat/completions", "exactly that path: {req}");
    assert!(!req.to_ascii_lowercase().contains("authorization"), "no key_env: no Authorization header: {req}");
    assert!(req.contains(original), "the original request went to the expert: {req}");
    assert!(req.contains("What is 7 times 6 plus 1?"), "the question went with it: {req}");
    // without the flag, and a profile without "experts", it is not offered
    s.post("/v1/chat/completions", &json!({"messages": [user(original)]}));
    assert!(!prompt_text(s.gen_lines().last().unwrap()).contains("ask_expert"), "not offered without strata_experts: {}", prompt_text(s.gen_lines().last().unwrap()));
}

#[test]
fn a_client_profile_with_experts_gets_the_tool_without_a_flag() {
    let (port, _) = fake_math_expert();
    let ask = "\n\n<tool_call>\n<function=ask_expert>\n<parameter=expert>\nmath\n</parameter>\n<parameter=question>\n2 plus 2?\n</parameter>\n</function>\n</tool_call>";
    let m = Model { extra: json!({"experts": [{"name":"math","about":"checks arithmetic and algebra step by step",
        "url": format!("http://127.0.0.1:{port}/v1"),"model":"qwen-math"}],
        "clients": {"default": {"tools": ["experts"]}} }), ..Model::default() };
    let s = Server::start(&[m], &[ids(&format!("Ask.\n</think>{ask}")), ids("It is 4.\n</think>")], json!({}));
    let (c, _) = s.post("/v1/chat/completions", &json!({"messages": [user("What is 2 plus 2?")]}));
    assert_eq!(c, 200);
    assert!(prompt_text(&s.gen_lines()[0]).contains("ask_expert"), "a profile with 'experts' offers it without a flag");
}

/// PR #54 (round 1): the key an expert needs is read from the env variable `key_env` names at call time and sent only as the
/// `Authorization: Bearer <value>` header — never stored, logged or returned. With no key_env there is no such header.
#[test]
fn an_expert_key_is_sent_as_bearer_when_named() {
    let (port, requests) = fake_math_expert();
    let ask = "\n\n<tool_call>\n<function=ask_expert>\n<parameter=expert>\nmath\n</parameter>\n<parameter=question>\n2 plus 2?\n</parameter>\n</tool_call>";
    let m = Model { extra: json!({"experts": [{"name":"math","about":"x",
        "url": format!("http://127.0.0.1:{port}/v1"),"model":"qwen-math","key_env":"AM2_STRATA_EXPERT_AUTH_ROUND1"}]}), ..Model::default() };
    // the server is a separate process: give it the key through the env extra (tests/common/mod.rs applies extra["env"] to the child)
    let s = Server::start(&[m], &[ids(&format!("Ask.\n</think>{ask}")), ids("4.\n</think>")], json!({"env": {"AM2_STRATA_EXPERT_AUTH_ROUND1": "  super-secret-key-xyz  "}}));
    let (c, _) = s.post("/v1/chat/completions", &json!({"messages": [user("What is 2 plus 2?")], "strata_experts": true}));
    assert_eq!(c, 200, "the expert answered");
    let req = requests.lock().unwrap().last().unwrap().clone();
    // the wire lowercases the header name; check case-insensitively that the key is sent only as a Bearer token (value exact)
    assert!(req.to_ascii_lowercase().contains("bearer super-secret-key-xyz"), "the key goes only as a Bearer header: {req}");
}

const LAPTOP: &str = "laptop-key-0123456789";
const PHONE: &str = "phone-key-0123456789";

fn post_as(s: &Server, key: &str, path: &str, body: &Value, extra: &[(&str, &str)]) -> (u16, Value) {
    let mut r = reqwest::blocking::Client::new().post(format!("{}{path}", s.base)).bearer_auth(key).json(body);
    for (k, v) in extra {
        r = r.header(*k, *v);
    }
    let r = r.send().unwrap();
    (r.status().as_u16(), r.json().unwrap_or(Value::Null))
}

/// Client profiles (SERVER-TOOLS-PLAN part 1): a profile's key gets its tools with no flag; the header narrows and
/// never widens; a client key opens the model APIs, not the settings; each profile's memory is its own.
#[test]
fn a_client_key_gets_its_profiles_tools_without_flags() {
    let port = fake_web();
    let remember = "\n\n<tool_call>\n<function=remember>\n<parameter=fact>\nThe laptop's cat is called Tomasz.\n</parameter>\n</function>\n</tool_call>";
    let m = Model { extra: json!({"web_search": {"searxng_url": format!("http://127.0.0.1:{port}")},
        "clients": {"laptop": {"key": LAPTOP, "tools": ["web", "memory"], "memory": "laptop"},
                    "phone": {"key": PHONE, "tools": ["memory"]}}}), ..Model::default() };
    let s = Server::start(&[m], &[ids("Hi.\n</think>\n\nhello"), ids("Hi.\n</think>\n\nhello"), ids("Hi.\n</think>\n\nhello"),
                                  ids(&format!("Noted.\n</think>{remember}")), ids("Saved.\n</think>\n\nI will remember."),
                                  ids("Ok.\n</think>\n\nTomasz."), ids("Ok.\n</think>\n\nI do not know.")], json!({}));
    let chat = |q: &str| json!({"messages": [user(q)]});
    // the laptop's key: web and memory tools, no flag
    let (c, r) = post_as(&s, LAPTOP, "/v1/chat/completions", &chat("hi"), &[]);
    assert_eq!(c, 200, "{r}");
    let p = prompt_text(s.gen_lines().last().unwrap());
    assert!(p.contains("web_search") && p.contains("remember"), "the profile's tools: {p}");
    // the main key without a default profile: none
    s.post("/v1/chat/completions", &chat("hi"));
    assert!(!prompt_text(s.gen_lines().last().unwrap()).contains("web_search"));
    // narrowed by the header to memory; widening past the profile is refused
    post_as(&s, LAPTOP, "/v1/chat/completions", &chat("hi"), &[("x-strata-tools", "memory")]);
    let p = prompt_text(s.gen_lines().last().unwrap());
    assert!(!p.contains("web_search") && p.contains("remember"), "{p}");
    let (c, r) = post_as(&s, LAPTOP, "/v1/chat/completions", &chat("hi"), &[("x-strata-tools", "web,image")]);
    assert_eq!(c, 403, "{r}");
    // the laptop remembers; the phone (another memory space) does not recall it
    let (c, r) = post_as(&s, LAPTOP, "/v1/chat/completions", &chat("Remember my cat"), &[]);
    assert_eq!(c, 200, "{r}");
    post_as(&s, LAPTOP, "/v1/chat/completions", &chat("What is my cat called? Tomasz?"), &[]);
    assert!(prompt_text(s.gen_lines().last().unwrap()).contains("The laptop's cat is called Tomasz."), "the laptop's memory");
    post_as(&s, PHONE, "/v1/chat/completions", &chat("What is my cat called? Tomasz?"), &[]);
    assert!(!prompt_text(s.gen_lines().last().unwrap()).contains("cat is called Tomasz"), "the phone's memory is its own");
    // a client key opens the model APIs, not the server's settings; an unknown key opens nothing
    let get = |key: &str, path: &str| reqwest::blocking::Client::new().get(format!("{}{path}", s.base)).bearer_auth(key).send().unwrap().status().as_u16();
    assert_eq!(get(PHONE, "/v1/models"), 200);
    assert_eq!(get(PHONE, "/settings"), 401);
    assert_eq!(get(PHONE, "/api/mcp/servers"), 401);
    assert_eq!(get("not-a-key-at-all-00000", "/v1/models"), 401);
    // Settings › Clients: the profiles, their keys masked; a client key cannot read them
    let (c, v) = s.get("/api/clients", true);
    assert_eq!(c, 200);
    assert_eq!(v["profiles"][0]["key"], "••••6789");
    assert!(!v.to_string().contains(LAPTOP), "no key in full");
    assert_eq!(get(PHONE, "/api/clients"), 401);
}

/// Memory for API calls (on by default): a client with the main key and no flag gets remember / recall / forget,
/// what it saved comes back in a later call, and "strata_memory": false goes without.
#[test]
fn api_calls_get_memory_by_default() {
    let remember = "\n\n<tool_call>\n<function=remember>\n<parameter=fact>\nThe API user's dog is called Bruno.\n</parameter>\n</function>\n</tool_call>";
    let s = Server::start(&[Model::default()], &[ids(&format!("Noted.\n</think>{remember}")), ids("Saved.\n</think>\n\nNoted."),
                                                  ids("Ok.\n</think>\n\nBruno."), ids("Ok.\n</think>\n\nNo idea.")],
                          json!({"memory_api": true}));
    let (c, r) = s.post("/v1/chat/completions", &json!({"messages": [user("Remember: my dog is Bruno")]}));
    assert_eq!(c, 200, "{r}");
    assert!(prompt_text(&s.gen_lines()[0]).contains("remember"), "the memory tools are offered with no flag");
    let (c, _) = s.post("/v1/messages", &json!({"model": "mock-a", "max_tokens": 50,
                                               "messages": [{"role": "user", "content": "What is my dog called? Bruno?"}]}));
    assert_eq!(c, 200);
    assert!(prompt_text(s.gen_lines().last().unwrap()).contains("The API user's dog is called Bruno."), "recalled in another API");
    s.post("/v1/chat/completions", &json!({"messages": [user("What is my dog called? Bruno?")], "strata_memory": false}));
    let p = prompt_text(s.gen_lines().last().unwrap());
    assert!(!p.contains("dog is called Bruno") && !p.contains("remember"), "opted out: {p}");
}

/// Every web app feature through the API (SERVER-TOOLS-PLAN part 5): a profile with "code" gets run_python in the
/// sandbox; /v1/memory lists, adds and deletes a client's own facts; a profile's media_jobs_per_hour holds.
#[test]
fn a_client_gets_code_memory_and_its_limits_through_the_api() {
    let run = "\n\n<tool_call>\n<function=run_python>\n<parameter=code>\nprint(6 * 7)\n</parameter>\n</function>\n</tool_call>";
    let m = Model { extra: json!({"clients": {
        "agent": {"key": LAPTOP, "tools": ["code", "memory", "image"], "memory": "agent", "limits": {"media_jobs_per_hour": 1}},
        "phone": {"key": PHONE, "tools": ["web"]}}}), ..Model::default() };
    let s = Server::start(&[m], &[ids(&format!("Run it.\n</think>{run}")), ids("Done.\n</think>\n\nIt printed 42.")], json!({}));
    // run_python: offered by the profile, run in the sandbox when it is there (bubblewrap and python3)
    let (_, info) = s.get("/api/run", true);
    let (c, r) = post_as(&s, LAPTOP, "/v1/chat/completions", &json!({"messages": [user("What is 6 times 7? Use Python.")]}), &[]);
    assert_eq!(c, 200, "{r}");
    // offered only where the sandbox can run it (bubblewrap and python3): the release runners (Ubuntu 22.04, macOS,
    // Windows) have no bubblewrap, so there it is rightly left out
    assert_eq!(prompt_text(&s.gen_lines()[0]).contains("run_python"), info["enabled"] == true,
               "offered to the code profile exactly when the sandbox is there");
    if info["enabled"] == true {
        assert!(prompt_text(&s.gen_lines()[1]).contains("42"), "the sandbox ran it: {}", prompt_text(&s.gen_lines()[1]));
    }
    // /v1/memory: a client's own space
    let (c, f) = post_as(&s, LAPTOP, "/v1/memory", &json!({"fact": "The agent's build target is aarch64."}), &[]);
    assert_eq!(c, 200, "{f}");
    let id = f["id"].as_str().unwrap().to_string();
    let list = |key: &str| reqwest::blocking::Client::new().get(format!("{}/v1/memory", s.base)).bearer_auth(key).send().unwrap();
    let mine: Value = list(LAPTOP).json().unwrap();
    assert_eq!(mine["space"], "agent");
    assert!(mine["data"].to_string().contains("aarch64"));
    assert_eq!(list(PHONE).status().as_u16(), 403, "a profile without memory has none");
    let main: Value = list(KEY).json().unwrap();
    assert!(!main["data"].to_string().contains("aarch64"), "the main key's api space does not see the agent's");
    let del = |key: &str| reqwest::blocking::Client::new().delete(format!("{}/v1/memory/{id}", s.base)).bearer_auth(key).send().unwrap().status().as_u16();
    assert_eq!(del(KEY), 404, "not the api space's to delete");
    assert_eq!(del(LAPTOP), 200);
    // the hourly limit on media jobs
    let job = json!({"tool": "generate_image", "arguments": {"prompt": "a lighthouse", "size": "512x512"}});
    assert_eq!(post_as(&s, LAPTOP, "/api/jobs", &job, &[]).0, 200);
    let (c, r) = post_as(&s, LAPTOP, "/api/jobs", &job, &[]);
    assert_eq!(c, 400, "{r}");
    assert!(r.to_string().contains("1 media jobs for this hour"), "{r}");
}

/// Claude Code's WebSearch: a request with Anthropic's web_search server tool gets server_tool_use and
/// web_search_tool_result blocks, and the usage counts the search.
#[test]
fn anthropic_web_search_is_answered_by_the_server() {
    let port = fake_web();
    let search = "\n\n<tool_call>\n<function=web_search>\n<parameter=query>\ntallest lighthouse\n</parameter>\n</function>\n</tool_call>";
    let m = Model { extra: json!({"web_search": {"searxng_url": format!("http://127.0.0.1:{port}")},
                                  "clients": {"default": {"tools": ["web"]}}}), ..Model::default() };
    let s = Server::start(&[m], &[ids(&format!("Search.\n</think>{search}")), ids("Found.\n</think>\n\nIt is in Jeddah."),
                                  ids(&format!("Search.\n</think>{search}")), ids("Found.\n</think>\n\nIt is in Jeddah.")], json!({}));
    let req = json!({"model": "mock-a", "max_tokens": 200, "messages": [{"role": "user", "content": "Perform a web search for the query: tallest lighthouse"}],
                     "tools": [{"type": "web_search_20250305", "name": "web_search", "max_uses": 8}]});
    let (c, r) = s.post("/v1/messages", &req);
    assert_eq!(c, 200, "{r}");
    let blocks = r["content"].as_array().unwrap();
    let kinds: Vec<&str> = blocks.iter().map(|b| b["type"].as_str().unwrap()).collect();
    assert_eq!(kinds, ["thinking", "server_tool_use", "web_search_tool_result", "thinking", "text"], "{r}");
    assert_eq!(blocks[1]["name"], "web_search");
    assert_eq!(blocks[1]["input"]["query"], "tallest lighthouse");
    assert_eq!(blocks[2]["tool_use_id"], blocks[1]["id"]);
    assert_eq!(blocks[2]["content"][0]["type"], "web_search_result");
    assert_eq!(blocks[2]["content"][0]["title"], "Lighthouse facts");
    assert_eq!(blocks[4]["text"], "It is in Jeddah.");
    assert_eq!(r["usage"]["server_tool_use"]["web_search_requests"], 1);
    assert_eq!(r["stop_reason"], "end_turn");
    // streamed: the same blocks as events
    let mut st = req.clone();
    st["stream"] = json!(true);
    let ev = s.stream("/v1/messages", &st);
    let started: Vec<String> = ev.iter().filter(|(n, _)| n == "content_block_start").map(|(_, v)| v["content_block"]["type"].as_str().unwrap().to_string()).collect();
    assert!(started.contains(&"server_tool_use".to_string()) && started.contains(&"web_search_tool_result".to_string()), "{started:?}");
}

/// Without a profile that has "web", the server tool is refused as unsupported.
#[test]
fn anthropic_web_search_needs_a_profile_with_web() {
    let port = fake_web();
    let m = Model { extra: json!({"web_search": {"searxng_url": format!("http://127.0.0.1:{port}")}}), ..Model::default() };
    let s = Server::start(&[m], &[ids("x")], json!({}));
    let (c, r) = s.post("/v1/messages", &json!({"model": "mock-a", "max_tokens": 50, "messages": [{"role": "user", "content": "q"}],
                                                "tools": [{"type": "web_search_20250305", "name": "web_search"}]}));
    assert_eq!(c, 400, "{r}");
    let (c, _) = s.post("/v1/chat/completions", &json!({"messages": [user("q")], "web_search_options": {}}));
    assert_eq!(c, 400);
}

/// Codex's web search: a Responses request with {"type": "web_search"} gets a web_search_call item.
#[test]
fn responses_web_search_gives_a_web_search_call_item() {
    let port = fake_web();
    let search = "\n\n<tool_call>\n<function=web_search>\n<parameter=query>\ntallest lighthouse\n</parameter>\n</function>\n</tool_call>";
    let m = Model { extra: json!({"web_search": {"searxng_url": format!("http://127.0.0.1:{port}")},
                                  "clients": {"default": {"tools": ["web"]}}}), ..Model::default() };
    let s = Server::start(&[m], &[ids(&format!("Search.\n</think>{search}")), ids("Found.\n</think>\n\nIt is in Jeddah.")], json!({}));
    let (c, r) = s.post("/v1/responses", &json!({"model": "mock-a", "input": "Where is the tallest lighthouse?", "tools": [{"type": "web_search"}]}));
    assert_eq!(c, 200, "{r}");
    let out = r["output"].as_array().unwrap();
    let call = out.iter().find(|i| i["type"] == "web_search_call").expect("a web_search_call item");
    assert_eq!(call["status"], "completed");
    assert_eq!(call["action"]["query"], "tallest lighthouse");
    assert!(call["action"]["sources"][0]["url"].as_str().unwrap().ends_with("/page"));
    let msg = out.iter().find(|i| i["type"] == "message").unwrap();
    assert_eq!(msg["content"][0]["text"], "It is in Jeddah.");
}

/// The hosted image_generation tool: the model's generate_image runs here, and the image comes back in an
/// image_generation_call item (made after the answer gives up the GPU) before the response completes.
#[test]
fn responses_image_generation_gives_an_image_generation_call_item() {
    let call = "\n\n<tool_call>\n<function=generate_image>\n<parameter=prompt>\na lighthouse at dusk\n</parameter>\n</function>\n</tool_call>";
    let m = Model { extra: json!({"clients": {"default": {"tools": ["image"]}}}), ..Model::default() };
    let s = Server::start(&[m], &[ids(&format!("Draw.\n</think>{call}")), ids("Ok.\n</think>\n\nHere it is.")], json!({}));
    let (c, r) = s.post("/v1/responses", &json!({"model": "mock-a", "input": "Draw a lighthouse.", "tools": [{"type": "image_generation"}]}));
    assert_eq!(c, 200, "{r}");
    let out = r["output"].as_array().unwrap();
    let img = out.iter().find(|i| i["type"] == "image_generation_call").expect("an image_generation_call item");
    assert_eq!(img["status"], "completed", "{img}");
    let png = base64::Engine::decode(&base64::engine::general_purpose::STANDARD, img["result"].as_str().unwrap()).unwrap();
    assert_eq!(&png[1..4], b"PNG", "the image itself");
    assert_eq!(img["revised_prompt"], "a lighthouse at dusk");
    assert!(out.iter().any(|i| i["type"] == "message" && i["content"][0]["text"] == "Here it is."), "{r}");
    assert!(!r["output"].to_string().contains("function_call"), "the server's own call is not the client's: {r}");
    // without "image" in the key's profile the hosted tool is left out, as the API does for a tool it does not offer
    let s = Server::start(&[Model::default()], &[ids("Ok.\n</think>\n\nNo tools.")], json!({}));
    let (c, r) = s.post("/v1/responses", &json!({"model": "mock-a", "input": "Draw.", "tools": [{"type": "image_generation"}]}));
    assert_eq!(c, 200, "{r}");
    assert!(!r["output"].to_string().contains("image_generation_call"));
}

/// The hosted mcp tool: a server_label that names one of this server's MCP servers the key may use; its calls show
/// as mcp_call items. A label the key may not use (or a server_url of the request's own) is refused.
#[test]
fn responses_hosted_mcp_gives_mcp_call_items() {
    let m = Model { extra: json!({"mcp_servers": {"calc": {"command": env!("CARGO_BIN_EXE_strata-mock-mcp")}},
                                  "clients": {"default": {"tools": ["mcp:calc"]}}}), ..Model::default() };
    let call = "\n\n<tool_call>\n<function=calc__add>\n<parameter=a>\n2\n</parameter>\n<parameter=b>\n3\n</parameter>\n</function>\n</tool_call>";
    let s = Server::start(&[m], &[ids(&format!("Use the tool.\n</think>{call}")), ids("Adding.\n</think>\n\nThe sum is 5.")], json!({}));
    let t0 = Instant::now();
    while s.get("/mcp", true).1["tools"] != 1 && t0.elapsed() < Duration::from_secs(10) {
        std::thread::sleep(Duration::from_millis(100));
    }
    let (c, r) = s.post("/v1/responses", &json!({"model": "mock-a", "input": "2+3?", "tools": [{"type": "mcp", "server_label": "calc"}]}));
    assert_eq!(c, 200, "{r}");
    let out = r["output"].as_array().unwrap();
    let mc = out.iter().find(|i| i["type"] == "mcp_call").expect("an mcp_call item");
    assert_eq!((mc["server_label"].as_str(), mc["status"].as_str(), mc["output"].as_str()), (Some("calc"), Some("completed"), Some("5")), "{mc}");
    assert!(mc["name"].as_str().unwrap().contains("add"), "{mc}");
    assert_eq!(serde_json::from_str::<Value>(mc["arguments"].as_str().unwrap()).unwrap()["a"], 2);
    assert!(out.iter().any(|i| i["type"] == "message" && i["content"][0]["text"] == "The sum is 5."), "{r}");
    let (c, r) = s.post("/v1/responses", &json!({"model": "mock-a", "input": "x",
        "tools": [{"type": "mcp", "server_label": "remote", "server_url": "https://mcp.example/sse"}]}));
    assert_eq!(c, 400, "{r}");
    assert!(r["error"]["message"].as_str().unwrap().contains("not connected to"), "{r}");
}

#[test]
fn fetch_url_keeps_out_of_the_private_network_by_default() {
    let port = fake_web();
    let fetch = format!("\n\n<tool_call>\n<function=fetch_url>\n<parameter=url>\nhttp://127.0.0.1:{port}/page\n</parameter>\n</function>\n</tool_call>");
    let s = Server::start(&[Model::default()], &[ids(&format!("Read.\n</think>{fetch}")), ids("Ok.\n</think>\n\nCould not read it.")], json!({}));
    let (c, _) = s.post("/v1/chat/completions", &json!({"messages": [user("read it")], "strata_web": true}));
    assert_eq!(c, 200);
    let p = prompt_text(s.gen_lines().last().unwrap());
    assert!(p.contains("private network") && !p.contains("Jeddah"), "{p}");
}

#[test]
fn a_long_conversation_goes_to_the_ssd_when_the_model_stops_and_comes_back_after() {
    let m = Model { extra: json!({"session_files": true}), ..Model::default() };
    let s = Server::start(&[m], &[ids("Answer one."), ids("Answer two.")], json!({}));
    // a prompt of some thousands of tokens
    let long = "the quick brown fox jumps over the lazy dog ".repeat(400);
    let first = json!({"messages": [user(&long)], "chat_template_kwargs": {"enable_thinking": false}});
    let (c, r) = s.post("/v1/chat/completions", &first);
    assert_eq!(c, 200, "{r}");
    // a media job stops the text model: its conversation is saved first
    let (c, _) = s.post("/v1/images/generations", &json!({"prompt": "x", "size": "512x512", "steps": 1}));
    assert_eq!(c, 200);
    let cmds = s.commands();
    let save = cmds.iter().position(|c| c.starts_with("SAVE ")).expect("SAVE before the stop");
    let file = cmds[save]["SAVE ".len()..].to_string();
    assert!(std::path::Path::new(&file).is_file() && std::path::Path::new(&file).parent().unwrap().ends_with("cache/kv/mock-a"), "{file}");
    assert!(std::path::Path::new(&file.replace(".sess", ".ids")).is_file());
    // the next turn of the same conversation: the model loads again, the snapshot is read back, then GEN
    let mut msgs = first["messages"].as_array().unwrap().clone();
    msgs.push(json!({"role": "assistant", "content": "Answer one."}));
    msgs.push(user("and then?"));
    let (c, r) = s.post("/v1/chat/completions", &json!({"messages": msgs, "chat_template_kwargs": {"enable_thinking": false}}));
    assert_eq!(c, 200, "{r}");
    let cmds = s.commands();
    let restore = cmds.iter().rposition(|c| c.starts_with("RESTORE ")).expect("RESTORE after the reload");
    let gen = cmds.iter().rposition(|c| c.starts_with("GEN ")).unwrap();
    assert!(restore < gen && cmds[restore].ends_with(&file), "{:?}", &cmds[save..]);
}

#[test]
fn a_snapshot_the_engine_refuses_is_dropped_and_the_request_goes_on() {
    let m = Model { extra: json!({"session_files": true}), ..Model::default() };
    let s = Server::start(&[m], &[ids("One."), ids("Two.")], json!({}));
    let long = "a b c d e f g h ".repeat(800);
    let first = json!({"messages": [user(&long)], "chat_template_kwargs": {"enable_thinking": false}});
    assert_eq!(s.post("/v1/chat/completions", &first).0, 200);
    assert_eq!(s.post("/v1/images/generations", &json!({"prompt": "x", "size": "512x512", "steps": 1})).0, 200);
    let cmds = s.commands();
    let file = cmds.iter().find(|c| c.starts_with("SAVE ")).unwrap()["SAVE ".len()..].to_string();
    std::fs::remove_file(&file).unwrap(); // gone: the engine refuses it
    let mut msgs = first["messages"].as_array().unwrap().clone();
    msgs.push(json!({"role": "assistant", "content": "One."}));
    msgs.push(user("more"));
    let (c, r) = s.post("/v1/chat/completions", &json!({"messages": msgs, "chat_template_kwargs": {"enable_thinking": false}}));
    assert_eq!(c, 200, "{r}");
    assert!(!r["choices"][0]["message"]["content"].as_str().unwrap_or("").is_empty(), "{r}");
    assert!(s.commands().iter().any(|c| c.starts_with("RESTORE ")), "it was tried");
    assert!(!std::path::Path::new(&file.replace(".sess", ".ids")).exists(), "the refused snapshot was dropped");
}

/// The headless Chrome these tests drive: $AM2STRATA_TEST_CHROME (CI fetches one with deploy/fetch-chrome.sh), else
/// the one in this PC's Strata-data; skipped where there is none, unless $AM2STRATA_TEST_TOOLS says they must run.
fn chrome() -> Option<String> {
    let found = std::env::var_os("AM2STRATA_TEST_CHROME").map(std::path::PathBuf::from).or_else(|| {
        let home = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE"))?;
        Some(std::path::PathBuf::from(home).join("Development/Strata-data/browser/chrome-headless-shell-linux64/chrome-headless-shell"))
    }).filter(|p| p.is_file());
    assert!(found.is_some() || std::env::var_os("AM2STRATA_TEST_TOOLS").is_none(), "AM2STRATA_TEST_TOOLS is set and there is no Chrome");
    found.map(|p| p.display().to_string())
}

#[test]
fn the_browser_opens_a_page_and_keeps_out_of_the_private_network_by_default() {
    let Some(exe) = chrome() else { eprintln!("no chrome-headless-shell: skipped"); return };
    let port = fake_web();
    let open = format!("\n\n<tool_call>\n<function=browser_open>\n<parameter=url>\nhttp://127.0.0.1:{port}/page\n</parameter>\n</function>\n</tool_call>");
    // allowed to the private network (the test page is on this PC)
    let m = Model { extra: json!({"browser": {"exe": exe}, "allow_private_urls": true}), ..Model::default() };
    let s = Server::start(&[m], &[ids(&format!("Open.\n</think>{open}")), ids("Ok.\n</think>\n\nIt says Jeddah.")], json!({}));
    let (c, r) = s.post("/v1/chat/completions", &json!({"messages": [user("open the page")], "strata_browser": true}));
    assert_eq!(c, 200, "{r}");
    let p = prompt_text(s.gen_lines().last().unwrap());
    assert!(p.contains("The tallest lighthouse is in Jeddah.") && p.contains("\"Facts\""), "the page's text went back: {p}");
    // the default: this PC's pages are not opened
    let m = Model { extra: json!({"browser": {"exe": exe}}), ..Model::default() };
    let s = Server::start(&[m], &[ids(&format!("Open.\n</think>{open}")), ids("Ok.\n</think>\n\nBlocked.")], json!({}));
    let (c, _) = s.post("/v1/chat/completions", &json!({"messages": [user("open the page")], "strata_browser": true}));
    assert_eq!(c, 200);
    let p = prompt_text(s.gen_lines().last().unwrap());
    assert!(p.contains("not a public web address") && !p.contains("Jeddah"), "{p}");
}

/// A page that stops answering (its script never ends) does not take the browser down with it: past the step
/// timeout the tab is closed and a fresh one opened, the model is told with the address, and the next step works.
#[test]
fn a_hung_page_is_left_and_the_next_step_works() {
    let Some(exe) = chrome() else { eprintln!("no chrome-headless-shell: skipped"); return };
    let port = fake_web();
    let open = |path: &str| format!("\n\n<tool_call>\n<function=browser_open>\n<parameter=url>\nhttp://127.0.0.1:{port}/{path}\n</parameter>\n</function>\n</tool_call>");
    let read = "\n\n<tool_call>\n<function=browser_read>\n</function>\n</tool_call>";
    let m = Model { extra: json!({"browser": {"exe": exe, "step_timeout_s": 4}, "allow_private_urls": true}), ..Model::default() };
    let s = Server::start(&[m], &[ids(&format!("Open.\n</think>{}", open("hang"))), ids(&format!("Again.\n</think>{}", open("page"))),
                                  ids("Ok.\n</think>\n\nIt says Jeddah.")], json!({}));
    let _ = read;
    let t0 = Instant::now();
    let (c, r) = s.post("/v1/chat/completions", &json!({"messages": [user("find the trains")], "strata_browser": true}));
    assert_eq!(c, 200, "{r}");
    assert_eq!(r["choices"][0]["message"]["content"], "It says Jeddah.", "{r}");
    let all: Vec<String> = s.gen_lines().iter().map(|l| prompt_text(l)).collect();
    let last = all.last().unwrap();
    assert!(last.contains("stopped answering") && last.contains("/hang"), "the model was told, with the address: {last}");
    assert!(last.contains("The tallest lighthouse is in Jeddah."), "the next step worked in a fresh tab: {last}");
    assert!(t0.elapsed() < Duration::from_secs(50), "bounded by the step timeout: {:?}", t0.elapsed());
}

/// Typing replaces a field's text (a filled search box grew "…stationKodaikanal Road railway station…" when the
/// model typed into it again), "append" adds to it, and the same step a third time on an unchanged page is not run:
/// the model is told it repeats itself and what the field holds.
#[test]
fn typing_replaces_the_field_and_repeats_are_stopped() {
    let Some(exe) = chrome() else { eprintln!("no chrome-headless-shell: skipped"); return };
    let port = fake_web();
    let open = format!("\n\n<tool_call>\n<function=browser_open>\n<parameter=url>\nhttp://127.0.0.1:{port}/form\n</parameter>\n</function>\n</tool_call>");
    let typ = |extra: &str| format!("\n\n<tool_call>\n<function=browser_type>\n<parameter=selector>\n#q\n</parameter>\n<parameter=text>\nKodaikanal Road\n</parameter>\n{extra}</function>\n</tool_call>");
    let m = Model { extra: json!({"browser": {"exe": exe}, "allow_private_urls": true}), ..Model::default() };
    let s = Server::start(&[m], &[ids(&format!("Open.\n</think>{open}")), ids(&format!("Type.\n</think>{}", typ(""))),
                                  ids(&format!("Again.\n</think>{}", typ(""))), ids(&format!("Again.\n</think>{}", typ(""))),
                                  ids(&format!("Add.\n</think>{}", typ("<parameter=append>\ntrue\n</parameter>\n"))),
                                  ids("Ok.\n</think>\n\nDone.")], json!({}));
    let (c, r) = s.post("/v1/chat/completions", &json!({"messages": [user("search")], "strata_browser": true}));
    assert_eq!(c, 200, "{r}");
    let all: Vec<String> = s.gen_lines().iter().map(|l| prompt_text(l)).collect();
    // after the first type: the old text is gone
    assert!(all[2].contains("The field now contains: \"Kodaikanal Road\""), "replaced: {}", all[2]);
    assert!(!all[2].contains("old searchKodaikanal"), "{}", all[2]);
    // the third identical type on the unchanged page is not run, and says so
    assert!(all[4].contains("3 times in a row") && all[4].contains("\"Kodaikanal Road\""), "the guard: {}", all[4]);
    // append adds to the text
    let tail: String = all[5].chars().rev().take(700).collect::<String>().chars().rev().collect();
    assert!(all[5].contains("The field now contains: \"Kodaikanal RoadKodaikanal Road\""), "appended: {tail}");
}

#[test]
fn a_password_in_the_browser_waits_for_the_users_yes() {
    let Some(exe) = chrome() else { eprintln!("no chrome-headless-shell: skipped"); return };
    let port = fake_web();
    let open = format!("\n\n<tool_call>\n<function=browser_open>\n<parameter=url>\nhttp://127.0.0.1:{port}/login\n</parameter>\n</function>\n</tool_call>");
    let typ = "\n\n<tool_call>\n<function=browser_type>\n<parameter=selector>\n#pw\n</parameter>\n<parameter=text>\nhunter2\n</parameter>\n</function>\n</tool_call>";
    let m = Model { extra: json!({"browser": {"exe": exe}, "allow_private_urls": true}), ..Model::default() };
    let s = Server::start(&[m], &[ids(&format!("Open.\n</think>{open}")), ids(&format!("Type.\n</think>{typ}")),
                                  ids("Ok.\n</think>\n\nYou did not allow it.")], json!({}));
    let r = reqwest::blocking::Client::new().post(format!("{}/v1/chat/completions", s.base)).bearer_auth(KEY)
        .json(&json!({"messages": [user("sign in")], "strata_browser": true, "stream": true})).send().unwrap();
    let mut lines = std::io::BufRead::lines(std::io::BufReader::new(r));
    let mut denied = false;
    let mut body = String::new();
    while let Some(Ok(l)) = lines.next() {
        body.push_str(&l);
        body.push('\n');
        let Some(d) = l.strip_prefix("data: ") else { continue };
        let Ok(v) = serde_json::from_str::<Value>(d) else { continue };
        if v["strata_mcp"]["event"] == "approve" && !denied {
            assert!(v["strata_mcp"]["what"].as_str().unwrap().contains("password"), "{v}");
            let id = v["strata_mcp"]["id"].as_str().unwrap().to_string();
            let (c, a) = s.post("/api/tools/approve", &json!({"id": id, "ok": false}));
            assert_eq!(c, 200, "{a}");
            denied = true;
        }
    }
    assert!(denied, "an approval was asked: {body}");
    assert!(body.contains("did not allow this step"), "{body}");
}

/// Not a test: the web app over mock engines with the real browser on a sign-in page (AM2_UI_DEMO_SECS).
#[test]
#[ignore]
fn web_ui_demo_browser() {
    let exe = chrome().expect("chrome-headless-shell");
    let port = fake_web();
    let open = format!("\n\n<tool_call>\n<function=browser_open>\n<parameter=url>\nhttp://127.0.0.1:{port}/login\n</parameter>\n</function>\n</tool_call>");
    let typ = "\n\n<tool_call>\n<function=browser_type>\n<parameter=selector>\n#pw\n</parameter>\n<parameter=text>\nhunter2\n</parameter>\n</function>\n</tool_call>";
    let web = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../web");
    let m = Model { extra: json!({"browser": {"exe": exe}, "allow_private_urls": true}), ..Model::default() };
    let s = Server::start(&[m], &[ids(&format!("Open.\n</think>{open}")), ids(&format!("Type.\n</think>{typ}")),
                                  ids("Ok.\n</think>\n\nDone with the sign-in page.")], json!({"web_dir": web.to_str().unwrap()}));
    println!("UI demo at {} (key {KEY})", s.base);
    let secs = std::env::var("AM2_UI_DEMO_SECS").ok().and_then(|v| v.parse().ok()).unwrap_or(900);
    std::thread::sleep(std::time::Duration::from_secs(secs));
}

#[test]
fn the_health_watch_reports_through_health_system_and_prometheus() {
    let s = Server::start(&[Model::default()], &[ids("x")], json!({}));
    let h = s.get("/health", false).1;
    assert_eq!((h["status"].as_str(), h["alerts"].as_u64()), (Some("ok"), Some(0)), "{h}");
    let (c, sys) = s.get("/api/system", true);
    assert_eq!(c, 200, "{sys}");
    assert!(sys["alerts"].is_array() && sys["gpus"].is_array() && sys["accelerators"].is_array(), "{sys}");
    assert_eq!(s.get("/api/system", false).0, 401);
}

#[test]
fn the_monitor_keeps_its_history_with_the_model_and_the_media_until_cleared() {
    let s = Server::start(&[Model::default()], &[ids("hi")], json!({}));
    let (c, _) = s.post("/v1/chat/completions", &json!({"messages": [user("x")], "max_tokens": 5}));
    assert_eq!(c, 200);
    let (c, r) = s.post("/v1/images/generations", &json!({"prompt": "a lighthouse", "size": "512x512", "seed": 7, "steps": 4}));
    assert_eq!(c, 200, "{r}");
    let (_, m) = s.get("/metrics?requests=all", true);
    let rows = m["requests"].as_array().unwrap();
    assert_eq!(rows.len(), 2, "{m}");
    // newest first: the image job, then the chat; each names its model
    let (img, chat) = (&rows[0], &rows[1]);
    assert_eq!((img["kind"].as_str(), chat["model"].as_str()), (Some("image"), Some(Model::default().id)), "{rows:?}");
    assert!(img["model"].as_str().is_some_and(|m| !m.is_empty()), "{img}");
    // what the job made is kept and served
    let name = img["media"][0]["name"].as_str().expect("the image is saved with its row").to_string();
    assert_eq!(img["media"][0]["type"], "image/png");
    let r = reqwest::blocking::Client::new().get(format!("{}/api/monitor/media/{name}", s.base)).bearer_auth(KEY).send().unwrap();
    assert_eq!(r.status().as_u16(), 200);
    assert!(r.bytes().unwrap().starts_with(b"\x89PNG"));
    let r = reqwest::blocking::Client::new().get(format!("{}/api/monitor/media/{name}", s.base)).send().unwrap();
    assert_eq!(r.status().as_u16(), 401, "the key is needed");
    for bad in ["..%2Fhistory.jsonl", "a.b.c", "history.jsonl.png"] {
        let (c, _) = s.get(&format!("/api/monitor/media/{bad}"), true);
        assert_eq!(c, 404, "{bad}");
    }
    // on disk, one row a line, so a restart reads them back
    let file = std::fs::read_to_string(s.dir.join("monitor/history.jsonl")).unwrap();
    assert_eq!(file.lines().count(), 2, "{file}");
    // cleared only from the server's own page; then the rows, the file and the media are gone
    let r = reqwest::blocking::Client::new().post(format!("{}/api/monitor/clear", s.base)).bearer_auth(KEY)
        .header("Origin", "https://evil.example").send().unwrap();
    assert_eq!(r.status().as_u16(), 403);
    let (c, r) = s.post("/api/monitor/clear", &json!({}));
    assert_eq!((c, r["cleared"].as_u64()), (200, Some(2)), "{r}");
    assert!(s.get("/metrics?requests=all", true).1["requests"].as_array().unwrap().is_empty());
    assert!(!s.dir.join("monitor/history.jsonl").exists() && !s.dir.join("monitor/media").exists());
}

#[test]
fn the_connect_page_lists_the_coding_agents_for_this_server_or_another() {
    let s = Server::start(&[Model::default()], &[], json!({}));
    let (c, r) = s.get("/api/agents", true);
    assert_eq!(c, 200, "{r}");
    let agents = r["agents"].as_array().unwrap();
    let get = |n: &str| agents.iter().find(|a| a["name"] == n).unwrap_or_else(|| panic!("{n} in {r}")).clone();
    let claude = get("claude");
    assert_eq!(claude["support"], "start, setup");
    assert!(claude["guide"].as_str().unwrap().contains("am2strata agentrun claude"), "{claude}");
    assert_eq!(get("agy")["support"], "not supported");
    assert!(get("cursor-agent")["why"].as_str().is_some());
    assert_eq!(r["model"], Model::default().id, "the loaded model");
    assert!(!r.to_string().contains(KEY), "the key is never in a guide");
    // another Prastara, with another model
    let (_, r) = s.get("/api/agents?url=http://192.168.1.20:8000/&model=tiel", true);
    assert_eq!((r["url"].as_str(), r["model"].as_str()), (Some("http://192.168.1.20:8000"), Some("tiel")));
    let pi = r["agents"].as_array().unwrap().iter().find(|a| a["name"] == "omp").unwrap().clone();
    assert!(pi["guide"].as_str().unwrap().contains("baseUrl: http://192.168.1.20:8000/v1"), "{pi}");
    assert_eq!(s.get("/api/agents", false).0, 401);
}

#[test]
fn the_gemini_api_answers_as_gemini_with_its_own_key_header() {
    let s = Server::start(&[Model::default()], &[ids("Adding.\n</think>\n\nThe answer is 4."), ids("Hm.\n</think>\n\nStreamed.")], json!({}));
    let client = reqwest::blocking::Client::new();
    let body = json!({"contents": [{"role": "user", "parts": [{"text": "2+2?"}]}], "generationConfig": {"maxOutputTokens": 20}});
    // the CLI's own model name runs on the loaded model; the key comes as x-goog-api-key
    let r = client.post(format!("{}/v1beta/models/gemini-2.5-pro:generateContent", s.base)).header("x-goog-api-key", KEY)
        .json(&body).send().unwrap();
    assert_eq!(r.status().as_u16(), 200);
    let v: Value = r.json().unwrap();
    let text = v["candidates"][0]["content"]["parts"].as_array().unwrap().iter().filter(|p| p["thought"] != true)
        .filter_map(|p| p["text"].as_str()).collect::<String>();
    assert!(text.contains("The answer is 4."), "{v}");
    assert_eq!(v["candidates"][0]["content"]["parts"][0], json!({"text": "Adding.\n", "thought": true}), "the thinking, as a thought");
    assert_eq!(v["candidates"][0]["finishReason"], "STOP");
    assert!(v["usageMetadata"]["promptTokenCount"].as_u64().unwrap() > 0, "{v}");
    // streamed, as server-sent events of the same shape; ?key= works too
    let r = client.post(format!("{}/v1beta/models/gemini-2.5-pro:streamGenerateContent?alt=sse&key={KEY}", s.base))
        .json(&body).send().unwrap();
    assert_eq!(r.status().as_u16(), 200);
    let sse = r.text().unwrap();
    let chunks: Vec<Value> = sse.lines().filter_map(|l| l.strip_prefix("data: ")).map(|d| serde_json::from_str(d).unwrap()).collect();
    let streamed: String = chunks.iter().flat_map(|c| c["candidates"][0]["content"]["parts"].as_array().cloned().unwrap_or_default())
        .filter(|p| p["thought"] != true).filter_map(|p| p["text"].as_str().map(str::to_string)).collect();
    assert!(streamed.contains("Streamed."), "{sse}");
    assert!(chunks.iter().any(|c| c["usageMetadata"].is_object()) && chunks.iter().any(|c| c["candidates"][0]["finishReason"] == "STOP"), "{sse}");
    // countTokens and the model list
    let r: Value = client.post(format!("{}/v1beta/models/x:countTokens", s.base)).header("x-goog-api-key", KEY).json(&body).send().unwrap().json().unwrap();
    assert!(r["totalTokens"].as_u64().unwrap() > 0, "{r}");
    let r: Value = client.get(format!("{}/v1beta/models", s.base)).header("x-goog-api-key", KEY).send().unwrap().json().unwrap();
    assert_eq!(r["models"][0]["name"], format!("models/{}", Model::default().id));
    // no key: Gemini's error shape
    let r = client.post(format!("{}/v1beta/models/x:generateContent", s.base)).json(&body).send().unwrap();
    assert_eq!(r.status().as_u16(), 401);
    assert_eq!(r.json::<Value>().unwrap()["error"]["status"], "PERMISSION_DENIED");
}

/// The optimizer's machine facts (OPTIMIZER-PLAN step 1): read at once, kept with a fingerprint, and the disk's read
/// speed measured only when asked.
#[test]
fn the_machine_facts_are_read_and_measured() {
    let s = Server::start(&[Model::default()], &[ids("ok")], json!({}));
    let (c, r) = s.get("/api/machine", true);
    assert_eq!(c, 200, "{r}");
    assert!(r["facts"]["cpu"]["threads"].as_u64().unwrap() >= 1, "{r}");
    assert!(r["facts"]["ram_gb"].as_f64().unwrap() > 0.0);
    assert!(r["facts"]["gpus"].is_array());
    assert_eq!(r["fingerprint"].as_str().unwrap().len(), 16);
    assert!(r["measured"].is_null(), "nothing measured until asked");
    let (c, m) = s.post("/api/machine/measure", &json!({}));
    assert_eq!(c, 200, "{m}");
    assert!(m["measured"]["at"].as_u64().is_some(), "{m}");
    let (_, again) = s.get("/api/machine", true);
    assert_eq!(again["measured"], m["measured"], "kept for the same hardware");
}

/// The optimizer on the mock (OPTIMIZER-PLAN "Tests"): the mock's speed per setting comes from a table; the search
/// finds the table's best, drops the setting that fails to start, writes the profile beside the run config (never
/// over it), and the model is loaded again with it; turned off, the next load uses the run config.
#[test]
fn the_optimizer_tunes_a_model_on_the_mock() {
    let dir_probe = Model { extra: json!({}), ..Model::default() };
    let s = Server::start(&[dir_probe], &[vec![5, 6, 7]], json!({}));
    let cfg_path = s.dir.join("strata-mock-a.json");
    let mut cfg: Value = serde_json::from_str(&std::fs::read_to_string(&cfg_path).unwrap()).unwrap();
    let mut args = cfg["args"].as_array().unwrap().clone();
    args.extend([json!("-ub"), json!("256")]);
    cfg["args"] = json!(args);
    cfg["env"] = json!({"MOCK_SPEED": r#"{"-ub=512": 0.5, "-ub=1024": "fail", "-ub=128": 2.0}"#});
    std::fs::write(&cfg_path, serde_json::to_vec_pretty(&cfg).unwrap()).unwrap();
    let before = std::fs::read_to_string(&cfg_path).unwrap();
    let (c, r) = s.post("/api/models/mock-a/optimise", &json!({"budget_s": 120}));
    assert_eq!(c, 202, "{r}");
    let t0 = Instant::now();
    let job = loop {
        let (_, j) = s.get("/api/optimise", true);
        if j["state"] == "done" || j["state"] == "error" {
            break j;
        }
        assert!(t0.elapsed() < Duration::from_secs(60), "the search is bounded: {j}");
        std::thread::sleep(Duration::from_millis(100));
    };
    assert_eq!(job["state"], "done", "{job}");
    let a: Vec<String> = serde_json::from_value(job["args"].clone()).unwrap();
    assert_eq!(a.iter().position(|x| x == "-ub").map(|i| a[i + 1].as_str()), Some("512"), "the table's best: {job}");
    assert_eq!(job["enabled"], true);
    assert!(job["tuned"]["decode_tok_s"].as_f64().unwrap() > job["baseline"]["decode_tok_s"].as_f64().unwrap() * 1.5, "{job}");
    assert_eq!(std::fs::read_to_string(&cfg_path).unwrap(), before, "the run config is never changed");
    let profile: Value = serde_json::from_str(&std::fs::read_to_string(s.dir.join("strata-mock-a.tuned.json")).unwrap()).unwrap();
    assert!(profile["trials"].as_array().unwrap().iter().any(|t| t["value"] == "1024" && t.get("dropped").is_some()), "{profile}");
    // loaded again with the tuned settings, and the model list says so
    let (_, h) = s.get("/health", true);
    assert!(h.to_string().contains("the tuned settings are used"), "{h}");
    let (_, l) = s.get("/api/models", true);
    assert_eq!(l["models"][0]["tuned"]["enabled"], true, "{l}");
    // turned off: kept, not used
    let (c, r) = s.post("/api/models/mock-a/tuned", &json!({"enabled": false}));
    assert_eq!((c, r["tuned"]["enabled"].as_bool()), (200, Some(false)), "{r}");
    // one at a time
    let (c, _) = s.post("/api/models/nope/optimise", &json!({}));
    assert_eq!(c, 404);
}

/// Clusters, phase 1 (CLUSTER-PLAN "Master and workers"): a master sends a chat for a model only a worker has to the
/// worker, and streams its answer back; a model it has itself stays here; GET /api/cluster shows the worker.
#[test]
fn a_master_routes_a_chat_to_the_worker_that_has_the_model() {
    let worker = Server::start(&[Model { id: "mock-b", ..Model::default() }], &[ids("Ok.\n</think>\n\nFrom the worker.")], json!({}));
    let m = Model { extra: json!({"cluster": {"workers": {"pc2": {"url": worker.base, "key": KEY}}}, "api_monitor": true}), ..Model::default() };
    let master = Server::start(&[m], &[ids("Ok.\n</think>\n\nFrom the master.")], json!({}));
    let t0 = Instant::now();
    let cl = loop {
        let (_, c) = master.get("/api/cluster", true);
        if c["workers"][0]["ready"] == true || t0.elapsed() > Duration::from_secs(12) {
            break c;
        }
        std::thread::sleep(Duration::from_millis(200));
    };
    assert_eq!((cl["role"].as_str(), cl["workers"][0]["ready"].as_bool()), (Some("master"), Some(true)), "{cl}");
    assert_eq!(cl["workers"][0]["models"][0], "mock-b");
    let r = reqwest::blocking::Client::new().post(format!("{}/v1/chat/completions", master.base)).bearer_auth(KEY)
        .json(&json!({"model": "mock-b", "messages": [user("hi")]})).send().unwrap();
    assert_eq!(r.headers().get("x-strata-worker").and_then(|v| v.to_str().ok()), Some("pc2"));
    let v: Value = r.json().unwrap();
    assert_eq!(v["choices"][0]["message"]["content"], "From the worker.", "{v}");
    // streamed through the master
    let ev = master.stream("/v1/chat/completions", &json!({"model": "mock-b", "messages": [user("hi")], "stream": true}));
    let text: String = ev.iter().filter_map(|(_, v)| v.get("choices")).filter_map(|c| c[0]["delta"]["content"].as_str()).collect();
    assert_eq!(text, "From the worker.");
    // the master's Monitor and API calls say which machine answered (the owner: the cluster truly integrated)
    let m = master.get("/metrics", true).1;
    let rows: Vec<&Value> = m["requests"].as_array().unwrap().iter().filter(|r| r["machine"] == "pc2").collect();
    assert_eq!(rows.len(), 2, "both worker-answered chats in Monitor's history: {}", m["requests"]);
    assert_eq!((rows[0]["model"].as_str(), rows[0]["finish"].as_str()), (Some("mock-b"), Some("stop")), "{}", rows[0]);
    assert!(m["remote_active"].as_array().unwrap().is_empty(), "nothing still running on the worker: {m}");
    let calls = master.get("/api/requests", true).1;
    assert!(calls["requests"].as_array().unwrap().iter().filter(|r| r["path"] == "/v1/chat/completions").take(2).all(|r| r["machine"] == "pc2"), "{calls}");
    // its own model is answered here
    let (c, v) = master.post("/v1/chat/completions", &json!({"model": "mock-a", "messages": [user("hi")]}));
    assert_eq!((c, v["choices"][0]["message"]["content"].as_str()), (200, Some("From the master.")), "{v}");
    let calls = master.get("/api/requests", true).1;
    assert_ne!(calls["requests"][0]["machine"], "pc2", "this one answered here: {}", calls["requests"][0]);
    // a request without the master's key is never sent on
    let r = reqwest::blocking::Client::new().post(format!("{}/v1/chat/completions", master.base))
        .json(&json!({"model": "mock-b", "messages": [user("hi")]})).send().unwrap();
    assert_eq!(r.status().as_u16(), 401);
    assert!(r.headers().get("x-strata-worker").is_none());
}

/// A client profile's limits beyond media jobs an hour (SERVER-TOOLS-PLAN): the largest image, the longest video, and
/// web searches an answer. The main key is not limited.
#[test]
fn a_client_profiles_size_length_and_search_limits_hold() {
    let port = fake_web();
    let search = "\n\n<tool_call>\n<function=web_search>\n<parameter=query>\nlighthouses\n</parameter>\n</function>\n</tool_call>";
    let ck = "laptop-key-0123456789";
    let m = Model { extra: json!({"web_search": {"searxng_url": format!("http://127.0.0.1:{port}")},
        "clients": {"laptop": {"key": ck, "tools": ["web", "image", "video"],
                               "limits": {"max_image_size": "512x512", "max_video_seconds": 4, "web_queries_per_turn": 1}}}}),
                    ..Model::default() };
    let s = Server::start(&[m], &[ids(&format!("One.\n</think>{search}")), ids(&format!("Two.\n</think>{search}")),
                                  ids("Done.\n</think>\n\nFound it.")], json!({}));
    let post = |key: &str, path: &str, body: Value| {
        let r = reqwest::blocking::Client::new().post(format!("{}{path}", s.base)).bearer_auth(key).json(&body).send().unwrap();
        (r.status().as_u16(), r.json::<Value>().unwrap_or(Value::Null))
    };
    let (c, e) = post(ck, "/v1/images/generations", json!({"prompt": "a lighthouse", "size": "1024x1024"}));
    assert_eq!(c, 403, "{e}");
    assert!(e["error"]["message"].as_str().unwrap().contains("262144 pixels"), "{e}");
    assert_eq!(post(ck, "/v1/images/generations", json!({"prompt": "a lighthouse", "size": "512x512"})).0, 200);
    assert_eq!(post(KEY, "/v1/images/generations", json!({"prompt": "a lighthouse", "size": "1024x1024"})).0, 200, "the main key has no limit");
    let (c, e) = post(ck, "/v1/videos/generations", json!({"prompt": "waves", "seconds": 10, "size": "512x512"}));
    assert_eq!(c, 403, "{e}");
    // the second web search of one answer is refused, and the model is told so
    let (c, r) = post(ck, "/v1/chat/completions", json!({"messages": [user("Find lighthouses.")]}));
    assert_eq!(c, 200, "{r}");
    let last = prompt_text(s.gen_lines().last().unwrap());
    assert!(last.contains("may run 1 web searches an answer"), "{last}");
}

/// A song part with "continue": true continues the song before it (ACE-Step's repaint past the source's end): the
/// engine gets that song's last seconds as continue_from, and the two are merged into one entry with a chapter each.
#[test]
fn a_production_song_can_continue_the_song_before() {
    let s = Server::start(&[Model::default()], &[ids("ok")], json!({}));
    let plan = json!({"name": "Long song", "parts": [
        {"song": {"lyrics": "[verse]\nLights on the river", "genre": "festive", "duration": 30}},
        {"song": {"lyrics": "[chorus]\nAnd on it goes", "genre": "festive", "duration": 30, "continue": true, "context_seconds": 1}},
        {"music": {"genre": "ambient", "duration": 20}}], "crossfade_s": 0.5, "captions": false});
    let (c, j) = s.post("/v1/media/productions", &plan);
    assert_eq!(c, 200, "{j}");
    let id = j["id"].as_str().unwrap().to_string();
    let t0 = std::time::Instant::now();
    let done = loop {
        let (_, v) = s.get(&format!("/api/jobs/{id}"), true);
        if v["state"] == "done" || v["state"] == "error" { break v; }
        assert!(t0.elapsed().as_secs() < 30, "{v}");
        std::thread::sleep(std::time::Duration::from_millis(100));
    };
    assert_eq!(done["state"], "done", "{done}");
    let rec = std::fs::read_to_string(s.dir.join("media-record.txt")).unwrap();
    let songs: Vec<Value> = rec.lines().filter_map(|l| serde_json::from_str::<Value>(l).ok()).filter(|v| v["op"] == "song").collect();
    // song parts make two takes each (the lyrics check), the music one
    assert_eq!(songs.len(), 5, "{} song ops", songs.len());
    let cont: Vec<bool> = songs.iter().map(|v| v["continue_from"].is_string()).collect();
    assert_eq!(cont, [false, false, true, true, false], "both takes of the second part continue the first");
    let tail = songs[2]["continue_from"].as_str().unwrap();
    let wav = base64::Engine::decode(&base64::engine::general_purpose::STANDARD, tail).unwrap();
    assert_eq!(&wav[0..4], b"RIFF");
    assert_eq!(wav.len(), 44 + 96_000 * 4, "the last context_seconds of the song before (at least 2 s): {}", wav.len());
    let ch = done["meta"]["chapters"].as_array().unwrap();
    assert_eq!(ch.len(), 3, "{ch:?}");
    // the continuation starts where the first song is cut (2 s - 0.48 s + the 20 ms crossfade), inside its entry
    let at = ch[1]["start_s"].as_f64().unwrap();
    assert!((at - 1.5).abs() < 0.11, "the continuation's chapter at {at} s");
    assert!(ch[2]["start_s"].as_f64().unwrap() > at);
}

/// Clusters, joining (CLUSTER-PLAN part 1): a worker pairs with a master only by its code; five wrong codes lock it;
/// the key it mints opens its model APIs (and the model list and queue the master polls) but not its settings; the
/// master then routes a chat for the worker's model to it; removing it forgets the master on both sides.
#[test]
fn a_worker_pairs_by_its_code_and_is_removed_cleanly() {
    // plain HTTP still allowed for a TLS-paired master here (allow_plain), so the key's reach can be checked directly;
    // the encrypted path is a_paired_worker_is_reached_only_over_pinned_tls
    let worker = Server::start(&[Model { id: "mock-b", extra: json!({"cluster": {"role": "worker", "allow_plain": true, "tls_port": free_port()}}),
                                         ..Model::default() }],
                               &[ids("Ok.\n</think>\n\nFrom the paired worker.")], json!({}));
    let master = Server::start(&[Model::default()], &[ids("Ok.\n</think>\n\nFrom the master.")], json!({}));
    let (_, w) = worker.get("/api/cluster", true);
    assert_eq!(w["role"], "worker", "{w}");
    let code = w["pairing_code"].as_str().unwrap().to_string();
    assert_eq!(code.len(), 6);
    // the code is never shown without the worker's own key
    assert_eq!(worker.get("/api/cluster", false).0, 401);
    // a wrong code is refused
    let wrong = if code == "000000" { "000001" } else { "000000" };
    let (c, e) = master.post("/api/cluster/pair", &json!({"url": worker.base, "code": wrong}));
    assert_eq!(c, 403, "{e}");
    // the right code pairs
    let (c, p) = master.post("/api/cluster/pair", &json!({"url": worker.base, "code": code}));
    assert_eq!(c, 200, "{p}");
    let name = p["paired"].as_str().unwrap().to_string();
    let saved: Value = serde_json::from_str(&std::fs::read_to_string(master.dir.join("cluster-workers.json")).unwrap()).unwrap();
    let key = saved["workers"][0]["key"].as_str().unwrap().to_string();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        for f in [master.dir.join("cluster-workers.json"), worker.dir.join("cluster-masters.json"), worker.dir.join("node-key")] {
            assert_eq!(std::fs::metadata(&f).unwrap().permissions().mode() & 0o777, 0o600, "{}", f.display());
        }
    }
    assert!(!std::fs::read_to_string(worker.dir.join("cluster-masters.json")).unwrap().contains(&key), "the worker keeps only the key's hash");
    // the minted key: the model APIs, the model list and the queue; never the settings
    let get = |path: &str, k: &str| reqwest::blocking::Client::new().get(format!("{}{path}", worker.base)).bearer_auth(k).send().unwrap().status().as_u16();
    assert_eq!(get("/v1/models", &key), 200);
    assert_eq!(get("/api/models", &key), 200);
    assert_eq!(get("/api/queue", &key), 200);
    assert_eq!(get("/api/cluster", &key), 401, "not the worker's settings");
    assert_eq!(get("/api/system", &key), 200, "its hardware, read-only, so the master can show every machine");
    // the master uses it at once (no restart)
    let t0 = Instant::now();
    while master.get("/api/cluster", true).1["workers"][0]["ready"] != true {
        assert!(t0.elapsed() < Duration::from_secs(15), "{}", master.get("/api/cluster", true).1);
        std::thread::sleep(Duration::from_millis(200));
    }
    let (c, v) = master.post("/v1/chat/completions", &json!({"model": "mock-b", "messages": [user("hi")]}));
    assert_eq!((c, v["choices"][0]["message"]["content"].as_str()), (200, Some("From the paired worker.")), "{v}");
    // the master lists the worker's hardware next to its own (Settings › Server and access)
    let (c, hw) = master.get("/api/cluster/system", true);
    assert_eq!(c, 200, "{hw}");
    assert_eq!(hw["workers"][0]["name"], name.as_str(), "{hw}");
    // its report, read through the master (its numbers may still be empty: a CI machine's sampler had not run yet)
    assert!(hw["workers"][0]["system"]["cpu"].is_object() && hw["workers"][0]["system"]["memory"].is_object(), "{hw}");
    assert_eq!(master.get("/api/cluster/system", false).0, 401, "the main key only");
    // removed: the master stops using it and the worker forgets the master
    let r = reqwest::blocking::Client::new().delete(format!("{}/api/cluster/workers/{name}", master.base)).bearer_auth(KEY).send().unwrap();
    let v: Value = r.json().unwrap();
    assert_eq!(v["worker_told"], true, "{v}");
    assert_eq!(get("/v1/models", &key), 401, "the worker forgot the key");
    assert!(master.get("/api/cluster", true).1["workers"].as_array().unwrap().is_empty());
    // five wrong codes lock pairing, even for the right code
    for _ in 0..5 {
        master.post("/api/cluster/pair", &json!({"url": worker.base, "code": wrong}));
    }
    let code = worker.get("/api/cluster", true).1["pairing_code"].as_str().unwrap().to_string();
    let (c, e) = master.post("/api/cluster/pair", &json!({"url": worker.base, "code": code}));
    assert_eq!(c, 429, "{e}");
}


/// Clusters, encrypted (CLUSTER-PLAN security): after pairing, the master reaches the worker only over the worker's
/// TLS listener, each side checking the other's pinned certificate. The master's key is refused over plain HTTP and
/// without the master's certificate; a worker showing another certificate is refused by the master, which says why;
/// chats, streamed too, go through.
#[test]
fn a_paired_worker_is_reached_only_over_pinned_tls() {
    let tp = free_port();
    let worker = Server::start(&[Model { id: "mock-b", extra: json!({"cluster": {"role": "worker", "tls_port": tp}}), ..Model::default() }],
                               &[ids("Ok.\n</think>\n\nFrom the worker, encrypted.")], json!({}));
    let mut master = Server::start(&[Model::default()], &[ids("Ok.\n</think>\n\nFrom the master.")], json!({}));
    let code = worker.get("/api/cluster", true).1["pairing_code"].as_str().unwrap().to_string();
    let (c, p) = master.post("/api/cluster/pair", &json!({"url": worker.base, "code": code}));
    assert_eq!((c, p["encrypted"].as_bool()), (200, Some(true)), "{p}");
    let saved: Value = serde_json::from_str(&std::fs::read_to_string(master.dir.join("cluster-workers.json")).unwrap()).unwrap();
    let w0 = &saved["workers"][0];
    assert_eq!(w0["tls_url"], format!("https://127.0.0.1:{tp}"));
    let key = w0["key"].as_str().unwrap().to_string();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        for f in [master.dir.join("node-tls.json"), worker.dir.join("node-tls.json"), worker.dir.join("cluster-masters.json"),
                  master.dir.join("cluster-workers.json")] {
            assert_eq!(std::fs::metadata(&f).unwrap().permissions().mode() & 0o777, 0o600, "{}", f.display());
        }
    }
    // the master's key over plain HTTP: refused
    let r = reqwest::blocking::Client::new().get(format!("{}/v1/models", worker.base)).bearer_auth(&key).send().unwrap();
    assert_eq!(r.status().as_u16(), 401, "plain HTTP is refused for a TLS-paired master");
    // the TLS listener without the master's certificate (the key alone): refused at the handshake
    let bare = reqwest::blocking::Client::builder().danger_accept_invalid_certs(true).build().unwrap();
    assert!(bare.get(format!("https://127.0.0.1:{tp}/v1/models")).bearer_auth(&key).send().is_err(), "no client certificate");
    // the master, over TLS: ready, and a chat (and a stream) for the worker's model goes through
    let t0 = Instant::now();
    loop {
        let (_, cl) = master.get("/api/cluster", true);
        if cl["workers"][0]["ready"] == true {
            assert_eq!(cl["workers"][0]["encrypted"], true);
            assert_eq!(cl["workers"][0]["transport"], "TLS 1.3, pinned certificates");
            break;
        }
        assert!(t0.elapsed() < Duration::from_secs(45), "worker not ready after {} ms: {}", t0.elapsed().as_millis(), cl);
        std::thread::sleep(Duration::from_millis(200));
    }
    let (c, v) = master.post("/v1/chat/completions", &json!({"model": "mock-b", "messages": [user("hi")]}));
    assert_eq!((c, v["choices"][0]["message"]["content"].as_str()), (200, Some("From the worker, encrypted.")), "{v}");
    let ev = master.stream("/v1/chat/completions", &json!({"model": "mock-b", "messages": [user("hi")], "stream": true}));
    let text: String = ev.iter().filter_map(|(_, v)| v.get("choices")).filter_map(|c| c[0]["delta"]["content"].as_str()).collect();
    assert_eq!(text, "From the worker, encrypted.");
    // a worker that shows another certificate (its pin changed on the master's side): refused, and said why
    let mut saved = saved.clone();
    saved["workers"][0]["pin"] = json!("0".repeat(64));
    std::fs::write(master.dir.join("cluster-workers.json"), serde_json::to_vec(&saved).unwrap()).unwrap();
    master.restart();
    let t0 = Instant::now();
    let err = loop {
        let (_, cl) = master.get("/api/cluster", true);
        if let Some(e) = cl["workers"][0]["error"].as_str() {
            break e.to_string();
        }
        assert!(t0.elapsed() < Duration::from_secs(15), "{cl}");
        std::thread::sleep(Duration::from_millis(200));
    };
    assert!(err.contains("not the one paired"), "{err}");
    assert_eq!(master.get("/api/cluster", true).1["workers"][0]["ready"], false);
}

/// Found on a Mac worker (2026-11-15): with the worker's own HTTPS on and plain HTTP limited ("tls": {"http":
/// "redirect"} or "local-only"), its plain-HTTP policy also redirected the master's requests on the encrypted cluster
/// listener to the HTTPS port, whose certificate is not the pinned one, so the master refused the worker ("the worker's
/// certificate is not the one paired"). The cluster listener is TLS: the policy must leave it alone.
#[test]
fn a_worker_with_its_own_https_and_plain_http_redirected_stays_reachable_by_its_master() {
    let (tp, hp) = (free_port(), free_port());
    let mut worker = Server::start(&[Model { id: "mock-b", extra: json!({"cluster": {"role": "worker", "tls_port": tp}}), ..Model::default() }],
                                   &[ids("Ok.\n</think>\n\nFrom the worker, behind its own HTTPS.")], json!({}));
    let master = Server::start(&[Model::default()], &[ids("Ok.\n</think>\n\nFrom the master.")], json!({}));
    let code = worker.get("/api/cluster", true).1["pairing_code"].as_str().unwrap().to_string();
    let (c, p) = master.post("/api/cluster/pair", &json!({"url": worker.base, "code": code}));
    assert_eq!((c, p["encrypted"].as_bool()), (200, Some(true)), "{p}");
    // then, as on the Mac, the worker turns on its own HTTPS and redirects all plain HTTP (local callers too)
    let path = worker.dir.join("strata-mock-b.json");
    let mut cfg: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    cfg["tls"] = json!({"mode": "self-signed", "https_port": hp, "http": "redirect"});
    std::fs::write(&path, serde_json::to_vec_pretty(&cfg).unwrap()).unwrap();
    worker.restart();
    let r = reqwest::blocking::Client::builder().redirect(reqwest::redirect::Policy::none()).build().unwrap()
        .get(format!("{}/v1/models", worker.base)).send().unwrap();
    assert_eq!(r.status().as_u16(), 308, "plain HTTP is redirected now");
    // the master still reaches it over the pinned cluster listener, and a chat goes through
    let t0 = Instant::now();
    loop {
        let (_, cl) = master.get("/api/cluster", true);
        if cl["workers"][0]["ready"] == true && cl["workers"][0]["error"].is_null() { break; }
        assert!(t0.elapsed() < Duration::from_secs(45), "worker not ready: {cl}");
        std::thread::sleep(Duration::from_millis(300));
    }
    let (c, v) = master.post("/v1/chat/completions", &json!({"model": "mock-b", "messages": [user("hi")]}));
    assert_eq!((c, v["choices"][0]["message"]["content"].as_str()), (200, Some("From the worker, behind its own HTTPS.")), "{v}");
}

/// The added time of TLS on one short chat through a master (mock engines; run by hand:
/// cargo test --release -p am2strata --test server cluster_tls_latency -- --ignored --nocapture).
#[test]
#[ignore = "a measurement, not a check"]
fn cluster_tls_latency() {
    let tp = free_port();
    let worker = Server::start(&[Model { id: "mock-b", extra: json!({"cluster": {"role": "worker", "tls_port": tp, "allow_plain": true}}), ..Model::default() }],
                               &[ids("Ok.\n</think>\n\nHi.")], json!({}));
    let tls_master = Server::start(&[Model::default()], &[ids("x")], json!({}));
    let code = worker.get("/api/cluster", true).1["pairing_code"].as_str().unwrap().to_string();
    assert_eq!(tls_master.post("/api/cluster/pair", &json!({"url": worker.base, "code": code})).0, 200);
    let saved: Value = serde_json::from_str(&std::fs::read_to_string(tls_master.dir.join("cluster-workers.json")).unwrap()).unwrap();
    let key = saved["workers"][0]["key"].as_str().unwrap().to_string();
    let plain_master = Server::start(&[Model { extra: json!({"cluster": {"workers": {"pc": {"url": worker.base, "key": key}}}}), ..Model::default() }],
                                     &[ids("x")], json!({}));
    for m in [&tls_master, &plain_master] {
        let t0 = Instant::now();
        while m.get("/api/cluster", true).1["workers"][0]["ready"] != true {
            assert!(t0.elapsed() < Duration::from_secs(15));
            std::thread::sleep(Duration::from_millis(100));
        }
    }
    let time = |m: &Server| {
        let mut v: Vec<f64> = (0..40).map(|_| {
            let t0 = Instant::now();
            let (c, _) = m.post("/v1/chat/completions", &json!({"model": "mock-b", "messages": [user("hi")]}));
            assert_eq!(c, 200);
            t0.elapsed().as_secs_f64() * 1000.0
        }).collect();
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        (v[v.len() / 2], v[v.len() * 9 / 10])
    };
    let _ = (time(&plain_master), time(&tls_master)); // warm up both
    let (p50, p90) = time(&plain_master);
    let (t50, t90) = time(&tls_master);
    eprintln!("one short chat through the master: plain HTTP median {p50:.1} ms (p90 {p90:.1}); TLS median {t50:.1} ms (p90 {t90:.1})");
}

/// A video can start from an image ("image", "input_reference" or "image_url", base64 or a data URL): the clip, or a
/// chain's first clip, gets it as its source image; a text-only model is refused when named, or swapped when not; a
/// web address is refused (the server does not fetch it).
#[test]
fn a_video_starts_from_an_image() {
    use base64::Engine as _;
    let png = base64::engine::general_purpose::STANDARD.encode([0x89u8, b'P', b'N', b'G', 13, 10, 26, 10, 0, 0, 0, 0]);
    let s = Server::start(&[Model::default()], &[ids("ok")], json!({}));
    let (c, r) = s.post("/v1/videos/generations", &json!({"prompt": "waves", "frames": 33, "image": format!("data:image/png;base64,{png}")}));
    assert_eq!(c, 200, "{r}");
    let rec = std::fs::read_to_string(s.dir.join("media-record.txt")).unwrap();
    let last = |op: &str| rec.lines().filter_map(|l| serde_json::from_str::<Value>(l).ok()).filter(|v| v["op"] == op).last().unwrap();
    assert_eq!(last("generate")["request"]["source_image"], png, "the clip starts from it");
    // a chain's first clip; OpenAI's shape too
    let (c, _) = s.post("/v1/videos/generations", &json!({"prompt": "waves", "frames": 81, "seconds": 10,
                                                          "input_reference": {"image_url": format!("data:image/png;base64,{png}")}}));
    assert_eq!(c, 200);
    let rec = std::fs::read_to_string(s.dir.join("media-record.txt")).unwrap();
    let chain = rec.lines().filter_map(|l| serde_json::from_str::<Value>(l).ok()).filter(|v| v["op"] == "chain").last().unwrap();
    assert_eq!(chain["request"]["source_image"], png);
    // without an image, no source image is sent
    let (c, _) = s.post("/v1/videos/generations", &json!({"prompt": "waves", "frames": 33}));
    assert_eq!(c, 200);
    let rec = std::fs::read_to_string(s.dir.join("media-record.txt")).unwrap();
    let g = rec.lines().filter_map(|l| serde_json::from_str::<Value>(l).ok()).filter(|v| v["op"] == "generate").last().unwrap();
    assert!(g["request"].get("source_image").is_none(), "{g}");
    // a text-only model, named: refused plainly
    let (c, e) = s.post("/v1/videos/generations", &json!({"prompt": "waves", "frames": 33, "model": "wan21-t2v-1.3b:turbo", "image": png}));
    assert_eq!(c, 400, "{e}");
    assert!(e["error"]["message"].as_str().unwrap().contains("cannot start a video from an image"), "{e}");
    // a web address, or something that is not an image
    let (c, e) = s.post("/v1/videos/generations", &json!({"prompt": "waves", "image_url": "https://example.com/a.png"}));
    assert_eq!(c, 400);
    assert!(e["error"]["message"].as_str().unwrap().contains("does not fetch"), "{e}");
    let (c, _) = s.post("/v1/videos/generations", &json!({"prompt": "waves", "image": "aGVsbG8="}));
    assert_eq!(c, 400);
}

/// First and last frame: "image" plus "last_image" on a Wan model becomes mold's two keyframes (frame 0 and the
/// clip's last frame) with no source image; without "image", on a chain, or on a non-Wan model it is refused.
#[test]
fn a_video_goes_from_a_first_to_a_last_image() {
    use base64::Engine as _;
    let png = base64::engine::general_purpose::STANDARD.encode([0x89u8, b'P', b'N', b'G', 13, 10, 26, 10, 0, 0, 0, 0]);
    let jpg = base64::engine::general_purpose::STANDARD.encode([0xFFu8, 0xD8, 0xFF, 0xE0, 0, 0]);
    let s = Server::start(&[Model::default()], &[ids("ok")], json!({}));
    let (c, r) = s.post("/v1/videos/generations", &json!({"prompt": "snow", "frames": 33, "image": png, "last_image": format!("data:image/jpeg;base64,{jpg}")}));
    assert_eq!(c, 200, "{r}");
    let rec = std::fs::read_to_string(s.dir.join("media-record.txt")).unwrap();
    let g = rec.lines().filter_map(|l| serde_json::from_str::<Value>(l).ok()).filter(|v| v["op"] == "generate").last().unwrap();
    assert!(g["request"].get("source_image").is_none(), "the first frame comes from the keyframes: {g}");
    assert_eq!(g["request"]["keyframes"], json!([{"frame": 0, "image": png}, {"frame": 32, "image": jpg}]), "{g}");
    let (c, e) = s.post("/v1/videos/generations", &json!({"prompt": "snow", "frames": 33, "last_image": jpg}));
    assert_eq!(c, 400, "{e}");
    assert!(e["error"]["message"].as_str().unwrap().contains("needs \"image\""), "{e}");
    let (c, e) = s.post("/v1/videos/generations", &json!({"prompt": "snow", "frames": 81, "seconds": 10, "image": png, "last_image": jpg}));
    assert_eq!(c, 400, "{e}");
    assert!(e["error"]["message"].as_str().unwrap().contains("one clip"), "{e}");
}

/// Qwen Image's VAE decode runs out of graphics memory from about a megapixel on a 16 GB card: a big picture decodes on
/// the CPU from the start, and a smaller one that still runs out is made again with the decode on the CPU, said so in
/// the answer; an error is logged and told plainly.
#[test]
fn a_big_qwen_image_decodes_on_the_cpu() {
    let s = Server::start(&[Model::default()], &[ids("ok")], json!({}));
    let rec = |s: &Server| std::fs::read_to_string(s.dir.join("media-record.txt")).unwrap().lines()
        .filter_map(|l| serde_json::from_str::<Value>(l).ok()).filter(|v| v["op"] == "generate").collect::<Vec<_>>();
    let m = "chatr-omni-qwen-image-2.1:q8";
    let (c, r) = s.post("/v1/images/generations", &json!({"prompt": "a lighthouse", "size": "1024x1024", "model": m}));
    assert_eq!(c, 200, "{r}");
    assert_eq!(rec(&s).last().unwrap()["request"]["placement"]["advanced"]["vae"]["kind"], "cpu", "a megapixel decodes on the CPU");
    let (c, _) = s.post("/v1/images/generations", &json!({"prompt": "a lighthouse", "size": "512x512", "model": m}));
    assert_eq!(c, 200);
    assert_ne!(rec(&s).last().unwrap()["request"]["placement"]["advanced"]["vae"]["kind"], "cpu", "a small one stays on the card");
    // out of graphics memory below the threshold: made again with the decode on the CPU, and said so
    let (c, r) = s.post("/v1/images/generations", &json!({"prompt": "OOM lighthouse", "size": "768x768", "model": m}));
    assert_eq!(c, 200, "{r}");
    assert!(r["strata"]["notes"][0].as_str().unwrap().contains("ran out of graphics memory"), "{r}");
    let g = rec(&s);
    assert_eq!(g[g.len() - 1]["request"]["placement"]["advanced"]["vae"]["kind"], "cpu");
    assert_ne!(g[g.len() - 2]["request"]["placement"]["advanced"]["vae"]["kind"], "cpu");
}

/// Found on the Mac worker (2026-11-15): with the Rust engine stuck on its GPU path, a chat got only keep-alives for
/// 900 s although the engine's stall watchdog was set to 300 s. The engine-level test passed; this checks the whole way
/// through the server: a stalled engine ends the chat with an error that says so, streamed and not.
#[test]
fn a_stalled_engine_ends_the_chat_with_an_error() {
    for chatter in [false, true] {
        let m = Model { extra: json!({"engine_stall_s": 3}), ..Model::default() };
        let s = Server::start(&[m], &[ids("never")], json!({"stall": true, "chatter": chatter}));
        let t0 = Instant::now();
        let (c, r) = s.post("/v1/chat/completions", &json!({"messages": [user("hi")], "max_tokens": 16}));
        let took = t0.elapsed();
        assert!(took < Duration::from_secs(30), "chatter={chatter}: the chat took {took:?}; the watchdog is 3 s");
        assert_ne!(c, 200, "chatter={chatter}: a stalled engine is an error, not an answer: {r}");
        assert!(r.to_string().to_lowercase().contains("stall"), "chatter={chatter}: the error says it stalled: {r}");
    }
}

/// Cluster experts (CLUSTER-PLAN "Several brains"): an expert can be a paired worker's model ({"name","about","worker",
/// "model"}), reached over that worker's pinned-TLS client with the key pairing gave. It is offered only while the worker is
/// ready and lists the model; its answer, naming the worker, comes back into the turn.
#[test]
fn a_worker_model_is_asked_through_the_cluster_as_an_expert() {
    let tp = free_port();
    let worker = Server::start(&[Model { id: "mock-b", extra: json!({"cluster": {"role": "worker", "name": "macm4", "tls_port": tp}}),
                                         ..Model::default() }],
                               &[ids("Ok on macm4.\n</think>\n\nHi from the small expert on macm4.")], json!({}));
    let ask = "\n\n<tool_call>\n<function=ask_expert>\n<parameter=expert>\nsmall\n</parameter>\n<parameter=question>\nWhat time is it?\n</parameter>\n</function>\n</tool_call>";
    let master = Server::start(&[Model { extra: json!({"experts": [{"name": "small", "about": "a small model that macm4 keeps",
                                                                     "worker": "macm4", "model": "mock-b"}]}), ..Model::default() }],
                               &[ids(&format!("Let me ask the expert.\n</think>{ask}")), ids("Done.\n</think>\n\nAll handled.")], json!({}));
    let code = worker.get("/api/cluster", true).1["pairing_code"].as_str().unwrap().to_string();
    let (c, p) = master.post("/api/cluster/pair", &json!({"url": worker.base, "code": &code}));
    assert_eq!((c, p["encrypted"].as_bool()), (200, Some(true)), "paired over the pinned TLS listener: {p}");
    let t0 = Instant::now();
    while master.get("/api/cluster", true).1["workers"][0]["ready"] != true {
        assert!(t0.elapsed() < Duration::from_secs(30), "worker not ready: {}", master.get("/api/cluster", true).1);
        std::thread::sleep(Duration::from_millis(100));
    }
    let (c, r) = master.post("/v1/chat/completions", &json!({"messages": [user("What time is it?")], "max_tokens": 200, "strata_experts": true}));
    assert_eq!(c, 200, "{r}");
    assert_eq!(r["choices"][0]["message"]["content"].as_str(), Some("All handled."), "the master answered the turn: {r}");
    let p0 = prompt_text(&master.gen_lines()[0]);
    assert!(p0.contains("ask_expert") && p0.contains("(on worker macm4)"), "offered, naming the worker: {p0}");
    let p1 = prompt_text(&master.gen_lines()[1]);
    assert!(p1.contains("Answer from the small expert (mock-b) (on worker macm4)"), "the worker's answer came back: {p1}");
    assert!(p1.contains("Hi from the small expert on macm4."), "with the worker's own text: {p1}");
}

/// GAPS-PLAN A14: with no ffmpeg (forced here with AM2_TEST_NO_FFMPEG, as on a PC without it), a media check of a
/// video reads its frames from the media engine's own MP4/H.264 decoder and runs the video checks, and a chat video is
/// turned into frames the same way.
#[test]
fn video_frames_come_from_the_media_engine_without_ffmpeg() {
    let s = Server::start(&[Model::default()], &[ids("I see a video.")], json!({"env": {"AM2_TEST_NO_FFMPEG": "1"}}));
    let mp4 = "data:video/mp4;base64,AAAAIGZ0eXBpc29tAAACAGlzb21pc28yYXZjMW1wNDE=";
    let (c, r) = s.post("/v1/media/check", &json!({"video": mp4}));
    assert_eq!(c, 200, "{r}");
    assert!(r["video"]["jumps"].is_object() && r["video"]["near_static"].is_object(), "the video checks ran: {r}");
    let (c, r) = s.post("/v1/chat/completions", &json!({"messages": [{"role": "user", "content": [
        {"type": "text", "text": "What is in this video?"}, {"type": "video_url", "video_url": {"url": mp4}}]}], "max_tokens": 16}));
    assert_eq!(c, 200, "a chat video becomes frames without ffmpeg: {r}");
}

/// The `"[mm:ss]"` timestamps of a GENI prompt in order, and the length of each run of picture pads.
fn video_segments(geni: &str) -> (Vec<String>, Vec<usize>) {
    let pad = common::tokenizer().token_id("<|image_pad|>").unwrap();
    let ids = line_ids(geni);
    let mut runs = Vec::new();
    for (j, t) in ids.iter().enumerate() {
        if *t == pad {
            if j == 0 || ids[j - 1] != pad { runs.push(0); }
            *runs.last_mut().unwrap() += 1;
        }
    }
    let text = prompt_text(geni);
    let stamps = text.split('[').skip(1).filter_map(|p| p.split_once(']').map(|(a, _)| a))
        .filter(|a| a.len() >= 5 && a.as_bytes()[2] == b':').map(|a| format!("[{a}]")).collect();
    (stamps, runs)
}

fn mock_video(seconds: u32) -> String {
    use base64::Engine as _;
    format!("data:video/mp4;base64,{}", base64::engine::general_purpose::STANDARD.encode(format!("MOCKVIDEO {seconds}")))
}

/// Part F2: a chat video is one frame a second, each after its timestamp, in order; the engine gets GENI with
/// rows=stream and the frames are encoded while it reads (the GENI line goes out before the last frame is encoded); the
/// cap spreads its frames over the whole clip; an engine without geni_stream gets them all encoded first.
#[test]
fn a_video_is_read_frame_by_frame_with_timestamps() {
    let s = Server::start(&[Model::default()], &[ids("A square moves.")], json!({"env": {"AM2_TEST_NO_FFMPEG": "1", "MOCK_ENCODE_MS": "40"}}));
    let ask = |extra: Value| {
        let mut req = json!({"messages": [{"role": "user", "content": [
            {"type": "text", "text": "What happens in this video?"}, {"type": "video_url", "video_url": {"url": mock_video(6)}}]}],
            "chat_template_kwargs": {"enable_thinking": false}, "max_tokens": 16});
        req.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
        req
    };
    let (c, r) = s.post("/v1/chat/completions", &ask(json!({})));
    assert_eq!(c, 200, "{r}");
    assert_eq!(r["choices"][0]["message"]["content"], "A square moves.");
    let geni = s.gen_lines().into_iter().rfind(|l| l.starts_with("GENI")).expect("a GENI line");
    assert!(geni.contains(" rows=stream "), "the frames stream to the engine: {}", &geni[..80]);
    let (stamps, runs) = video_segments(&geni);
    assert_eq!(stamps, ["[00:00]", "[00:01]", "[00:02]", "[00:03]", "[00:04]", "[00:05]"], "one a second, in order");
    assert_eq!(runs, vec![4; 6], "six pictures of 4 rows (the mock encoder's)");
    assert!(prompt_text(&geni).contains("[A video of 6.0 s, as 6 frames in order, one a second"), "{}", prompt_text(&geni));
    let cmds = s.commands();
    assert!(cmds.iter().any(|c| c == &format!("ROWS {} 24", 24 * 16)), "every row reached the engine: {cmds:?}");
    let at_geni = cmds.iter().position(|c| c.starts_with("GENI")).unwrap();
    let last_enc = cmds.iter().rposition(|c| c.starts_with("VISION ENC")).unwrap();
    assert!(at_geni < last_enc, "frames were still being encoded while the engine read: {cmds:?}");
    assert_eq!(cmds.iter().filter(|c| c.starts_with("VISION ENC")).count(), 6, "each frame encoded once");

    // a cap: 4 frames over the whole 10 s clip (one each 2.5 s), not its first 4 seconds
    let mut req = ask(json!({"video_max_frames": 4}));
    req["messages"][0]["content"][1]["video_url"]["url"] = json!(mock_video(10));
    let (c, r) = s.post("/v1/chat/completions", &req);
    assert_eq!(c, 200, "{r}");
    let geni = s.gen_lines().into_iter().rfind(|l| l.starts_with("GENI")).unwrap();
    let (stamps, runs) = video_segments(&geni);
    assert_eq!(stamps, ["[00:00.0]", "[00:02.5]", "[00:05.0]", "[00:07.5]"], "{geni}");
    assert_eq!(runs.len(), 4);
    assert!(prompt_text(&geni).contains("as 4 frames in order, one every 2.5 s (spread to the 4-frame cap)"), "{}", prompt_text(&geni));

    // two a second: tenths in the timestamps
    let mut req = ask(json!({"video_fps": 2}));
    req["messages"][0]["content"][1]["video_url"]["url"] = json!(mock_video(2));
    let (c, _) = s.post("/v1/chat/completions", &req);
    assert_eq!(c, 200);
    let geni = s.gen_lines().into_iter().rfind(|l| l.starts_with("GENI")).unwrap();
    assert_eq!(video_segments(&geni).0, ["[00:00.0]", "[00:00.5]", "[00:01.0]", "[00:01.5]"]);
    assert!(prompt_text(&geni).contains("as 4 frames in order, 2.0 a second,"), "{}", prompt_text(&geni));
}

/// An engine without geni_stream (strata-poly): the frames are all encoded first and sent as one file, with the same
/// timestamps.
#[test]
fn a_video_without_streaming_is_encoded_first() {
    let s = Server::start(&[Model::default()], &[ids("ok")], json!({"env": {"AM2_TEST_NO_FFMPEG": "1", "MOCK_NO_GENI_STREAM": "1"}}));
    let (c, r) = s.post("/v1/chat/completions", &json!({"messages": [{"role": "user", "content": [
        {"type": "text", "text": "Describe."}, {"type": "video_url", "video_url": {"url": mock_video(3)}}]}],
        "chat_template_kwargs": {"enable_thinking": false}, "max_tokens": 8}));
    assert_eq!(c, 200, "{r}");
    let geni = s.gen_lines().into_iter().find(|l| l.starts_with("GENI")).unwrap();
    assert!(!geni.contains("rows=stream") && geni.contains(" img_keys="), "{}", &geni[..80]);
    let (stamps, runs) = video_segments(&geni);
    assert_eq!((stamps.len(), runs), (3, vec![4; 3]));
    let cmds = s.commands();
    let at_geni = cmds.iter().position(|c| c.starts_with("GENI")).unwrap();
    assert!(cmds[at_geni..].iter().all(|c| !c.starts_with("VISION ENC")), "all encoded before GENI: {cmds:?}");
}

/// The token budget: frames x tokens per frame + the text must fit the context with room for the answer. Over it, the
/// frames are thinned evenly (a lower rate, said in the note); with "video_fit": "error", or when one frame a video is
/// still too many, a clear 400.
#[test]
fn video_frames_are_thinned_to_fit_the_context() {
    let m = Model { context: 600, ..Model::default() };
    let s = Server::start(&[m], &[ids("ok")], json!({"env": {"AM2_TEST_NO_FFMPEG": "1", "MOCK_IMAGE_TOKENS": "20"}}));
    let req = |secs: u32, extra: Value| {
        let mut r = json!({"messages": [{"role": "user", "content": [
            {"type": "text", "text": "Describe."}, {"type": "video_url", "video_url": {"url": mock_video(secs)}}]}],
            "chat_template_kwargs": {"enable_thinking": false}, "max_tokens": 32});
        r.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
        r
    };
    // 20 frames x (20 rows + its timestamp) and the system prompt are far over 600
    let (c, r) = s.post("/v1/chat/completions", &req(20, json!({})));
    assert_eq!(c, 200, "{r}");
    let geni = s.gen_lines().into_iter().find(|l| l.starts_with("GENI")).unwrap();
    let (stamps, runs) = video_segments(&geni);
    assert!(runs.len() >= 2 && runs.len() < 20 && runs.iter().all(|r| *r == 20), "thinned: {runs:?}");
    assert_eq!(stamps.len(), runs.len());
    assert_eq!(stamps[0], "[00:00]");
    assert!(line_ids(&geni).len() + 32 + 8 <= 600, "it fits: {} ids", line_ids(&geni).len());
    let text = prompt_text(&geni);
    assert!(text.contains(&format!("as {} frames", runs.len())) && text.contains("fewer, to fit"), "{text}");
    // asked not to thin: a 400 that says what to change
    let (c, r) = s.post("/v1/chat/completions", &req(20, json!({"video_fit": "error"})));
    assert_eq!(c, 400, "{r}");
    let msg = r["error"]["message"].as_str().unwrap();
    assert!(msg.contains("over the context of 600") && msg.contains("video_fps"), "{msg}");
    // even one frame cannot fit beside a big max_tokens
    let (c, r) = s.post("/v1/chat/completions", &req(5, json!({"max_tokens": 560})));
    assert_eq!(c, 400, "{r}");
}

/// The media library (media_files.rs): what the server makes and what it is sent is kept once, by its content, and used
/// again by id; a client key sees only its own files, the main key all; a file goes when deleted.
#[test]
fn media_is_kept_in_the_library_and_used_again_by_id() {
    let m = Model { extra: json!({"clients": {"laptop": {"key": LAPTOP, "tools": ["image"]}, "phone": {"key": PHONE, "tools": ["image"]}}}),
                    ..Model::default() };
    let s = Server::start(&[m], &[ids("x")], json!({}));
    // a generated image comes back with its id, and the library has it with its prompt and seed
    let (c, r) = post_as(&s, LAPTOP, "/v1/images/generations", &json!({"prompt": "a lighthouse", "size": "512x512", "seed": 5, "steps": 2}), &[]);
    assert_eq!(c, 200, "{r}");
    let made = r["data"][0]["file_id"].as_str().unwrap().to_string();
    assert!(made.starts_with("mf_") && made.len() == 19, "{r}");
    let get_as = |key: &str, path: &str| {
        let r = reqwest::blocking::Client::new().get(format!("{}{path}", s.base)).bearer_auth(key).send().unwrap();
        let code = r.status().as_u16();
        (code, r.headers().get("content-type").map(|v| v.to_str().unwrap().to_string()), r.bytes().unwrap().to_vec())
    };
    let (c, _, body) = get_as(LAPTOP, &format!("/v1/media/files/{made}"));
    let e: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!((c, e["kind"].as_str(), e["source"].as_str(), e["prompt"].as_str(), e["seed"].as_u64()),
               (200, Some("image"), Some("generated"), Some("a lighthouse"), Some(5)), "{e}");
    let (c, ct, made_png) = get_as(LAPTOP, &format!("/v1/media/files/{made}/content"));
    assert_eq!((c, ct.as_deref()), (200, Some("image/png")));
    assert!(made_png.starts_with(b"\x89PNG"));
    // another client neither lists nor reads it; the main key does
    assert_eq!(get_as(PHONE, &format!("/v1/media/files/{made}")).0, 404);
    let (_, _, list) = get_as(PHONE, "/v1/media/files");
    assert_eq!(serde_json::from_slice::<Value>(&list).unwrap()["total"], 0);
    assert_eq!(s.get(&format!("/v1/media/files/{made}"), true).0, 200);
    // the id edits the image: no base64 sent again
    let (c, r) = post_as(&s, LAPTOP, "/v1/images/edits", &json!({"prompt": "at night", "model": "chatr-omni-qwen-image-2.1:q8", "images": [made], "steps": 2}), &[]);
    assert_eq!(c, 200, "{r}");
    // an upload: JSON with a data: URL; the same bytes again are the same file
    let (c, up) = post_as(&s, PHONE, "/v1/media/files", &json!({"data": png(), "name": "two-pixels.png"}), &[]);
    assert_eq!((c, up["kind"].as_str(), up["source"].as_str(), up["name"].as_str()), (200, Some("image"), Some("uploaded"), Some("two-pixels.png")), "{up}");
    let (_, again) = post_as(&s, PHONE, "/v1/media/files", &json!({"data": png()}), &[]);
    assert_eq!(again["id"], up["id"]);
    let (_, _, list) = get_as(PHONE, "/v1/media/files?kind=image");
    assert_eq!(serde_json::from_slice::<Value>(&list).unwrap()["total"], 1);
    // pinned: kept past the age limit; the entry says so
    let id = up["id"].as_str().unwrap();
    let r = reqwest::blocking::Client::new().patch(format!("{}/v1/media/files/{id}", s.base)).bearer_auth(PHONE).json(&json!({"pinned": true})).send().unwrap();
    assert_eq!(r.status().as_u16(), 200);
    let (_, _, e) = get_as(PHONE, &format!("/v1/media/files/{id}"));
    assert_eq!(serde_json::from_slice::<Value>(&e).unwrap()["pinned"], true);
    // deleted: gone from the library and from use
    let r = reqwest::blocking::Client::new().delete(format!("{}/v1/media/files/{id}", s.base)).bearer_auth(PHONE).send().unwrap();
    assert_eq!(r.status().as_u16(), 200);
    assert_eq!(get_as(PHONE, &format!("/v1/media/files/{id}")).0, 404);
    let (c, r) = s.post("/v1/images/edits", &json!({"prompt": "p", "model": "chatr-omni-qwen-image-2.1:q8", "images": [id]}));
    assert_eq!(c, 400, "{r}");
    assert!(r["error"]["message"].as_str().unwrap().contains("no media file"), "{r}");
    // no key, no library
    assert_eq!(get_as("wrong", "/v1/media/files").0, 401);
}

/// How much an edit keeps of the original (edit_controls.rs): a model that starts from the image gets it as its source
/// with the strength and the mask; an instruction model gets references, and refuses strength by name; on both the
/// original's pixels come back outside the mask; the answer names the original's library id for a before/after.
#[test]
fn an_edit_keeps_what_the_mask_and_the_controls_say() {
    use base64::Engine as _;
    let b64 = |b: &[u8]| base64::engine::general_purpose::STANDARD.encode(b);
    let enc = |img: image::DynamicImage| { let mut b = std::io::Cursor::new(Vec::new()); img.write_to(&mut b, image::ImageFormat::Png).unwrap(); b.into_inner() };
    let s = Server::start(&[Model::default()], &[ids("x")], json!({}));
    let orig = enc(image::DynamicImage::ImageRgb8(image::RgbImage::from_pixel(64, 64, image::Rgb([250, 0, 0]))));
    // keep the left half, change the right
    let mask = enc(image::DynamicImage::ImageLuma8(image::GrayImage::from_fn(64, 64, |x, _| image::Luma([if x >= 32 { 255 } else { 0 }]))));
    let url = format!("data:image/png;base64,{}", b64(&orig));
    let murl = format!("data:image/png;base64,{}", b64(&mask));
    // Z-Image: redrawn from the image, at the strength, inside the mask
    let (c, r) = s.post("/v1/images/edits", &json!({"prompt": "a blue sky", "model": "z-image-turbo:q8", "images": [url], "mask": murl,
                                                     "strength": 0.4, "mask_feather": 0, "size": "512x512", "steps": 2}));
    assert_eq!(c, 200, "{r}");
    assert_eq!(r["strata"]["edit"]["mode"], "redrawn from the image", "{r}");
    assert_eq!(r["strata"]["edit"]["original_file_id"], json!(id_of(&orig)), "{r}");
    let rec = std::fs::read_to_string(s.dir.join("media-record.txt")).unwrap();
    let g: Value = rec.lines().map(|l| serde_json::from_str::<Value>(l).unwrap()).find(|v| v["op"] == "generate").unwrap();
    assert_eq!((g["request"]["strength"].as_f64(), g["request"]["mask_image"].is_string(), g["request"]["source_image"].is_string(),
                g["request"]["edit_images"].is_null()), (Some(0.4), true, true, true), "{g}");
    let out = image::load_from_memory(&base64::engine::general_purpose::STANDARD.decode(r["data"][0]["b64_json"].as_str().unwrap()).unwrap()).unwrap().to_rgb8();
    assert_eq!(out.get_pixel(0, out.height() / 2).0, [250, 0, 0], "outside the mask the original stays");
    // Qwen Image 2.1: by instructions; strength is refused by name, a mask and a blend are taken
    let qwen = "chatr-omni-qwen-image-2.1:q8";
    let (c, r) = s.post("/v1/images/edits", &json!({"prompt": "p", "model": qwen, "images": [url], "strength": 0.4}));
    assert_eq!(c, 400, "{r}");
    assert!(r["error"]["message"].as_str().unwrap().contains("strength does not apply"), "{r}");
    let (c, r) = s.post("/v1/images/edits", &json!({"prompt": "p", "model": qwen, "images": [url], "mask": murl, "blend": 0.3, "keep_colors": true}));
    assert_eq!(c, 200, "{r}");
    assert_eq!((r["strata"]["edit"]["mode"].as_str(), r["strata"]["edit"]["controls"]["blend"].as_f64()), (Some("by instructions"), Some(0.3)), "{r}");
    // a wrong control is refused by name, before any drawing
    let (c, r) = s.post("/v1/images/edits", &json!({"prompt": "p", "model": qwen, "images": [url], "blend": 2}));
    assert_eq!(c, 400, "{r}");
    assert!(r["error"]["message"].as_str().unwrap().contains("blend"), "{r}");
}

fn id_of(b: &[u8]) -> String {
    use sha2::Digest;
    format!("mf_{}", sha2::Sha256::digest(b).iter().take(8).map(|x| format!("{x:02x}")).collect::<String>())
}

/// A long video in scenes (the owner: anything of minutes is planned and stitched inside the server, never made in pieces
/// in the chat): one request makes one chain, each scene's prompt on as many clips as its length takes, into one file;
/// the chat tool takes `seconds` and `scenes` and queues ONE job.
#[test]
fn a_video_in_scenes_is_one_job_and_one_file() {
    let s = Server::start(&[Model::default()], &[ids("ok")], json!({}));
    let scenes = json!([{"prompt": "dawn over a harbour", "seconds": 12}, {"prompt": "fishing boats leave", "seconds": 8},
                        {"prompt": "the sea at noon", "seconds": 4}]);
    let (c, r) = s.post("/v1/videos/generations", &json!({"scenes": scenes, "frames": 81, "fps": 16}));
    assert_eq!(c, 200, "{r}");
    let rec = std::fs::read_to_string(s.dir.join("media-record.txt")).unwrap();
    let chain = rec.lines().filter_map(|l| serde_json::from_str::<Value>(l).ok()).find(|v| v["op"] == "chain").expect("one chain for the whole video");
    let stages = chain["request"]["stages"].as_array().unwrap();
    let prompts: Vec<&str> = stages.iter().map(|s| s["prompt"].as_str().unwrap()).collect();
    // 12 s at 16 fps = 192 frames: 3 clips of 65; 8 s = 128: 2 of 65; 4 s = 64: 1 of 65 (Wan's 4n+1)
    assert_eq!(prompts, ["dawn over a harbour", "dawn over a harbour", "dawn over a harbour", "fishing boats leave", "fishing boats leave",
                         "the sea at noon"], "{chain}");
    assert!(stages.iter().all(|s| s["frames"].as_u64().unwrap() <= 81 && (s["frames"].as_u64().unwrap() - 1) % 4 == 0), "{chain}");
    assert_eq!(rec.lines().filter(|l| l.contains("\"op\":\"chain\"") || l.contains("\"op\":\"generate\"")).count(), 1, "one engine job");
    assert_eq!(r["data"].as_array().unwrap().len(), 1, "one file");
    // a scene without its prompt, or too long, is refused by name
    let (c, e) = s.post("/v1/videos/generations", &json!({"scenes": [{"seconds": 3}]}));
    assert_eq!(c, 400, "{e}");
    assert!(e["error"]["message"].as_str().unwrap().contains("scenes[0]"), "{e}");
    // the chat tool (and the job API): seconds and scenes go through as one queued job
    let (c, j) = s.post("/api/jobs", &json!({"tool": "generate_video", "arguments": {"scenes": scenes}}));
    assert_eq!(c, 200, "{j}");
    assert_eq!(j["kind"], "video", "{j}");
}

/// A streaming API client's chat that queues a long video stays open while it is made (the owner: keep the window
/// engaged): after the answer, a line for the job, and the file's link at the end; the web app (its own page) does
/// not wait (its job cards follow the job), nor a client that sends "strata_media_wait": false.
#[test]
fn a_streaming_api_chat_follows_its_video_to_the_end() {
    let call = "\n\n<tool_call>\n<function=generate_video>\n<parameter=scenes>\n[{\"prompt\": \"dawn\", \"seconds\": 8}, {\"prompt\": \"noon\", \"seconds\": 4}]\n</parameter>\n</function>\n</tool_call>";
    let s = Server::start(&[Model::default()], &[ids(&format!("Make it.\n</think>{call}")), ids("Done.\n</think>\n\nIt is on its way."),
                                                  ids(&format!("Make it.\n</think>{call}")), ids("Done.\n</think>\n\nIt is on its way.")],
                          json!({"media_delay_ms": 300}));
    let body = json!({"messages": [user("A video of a harbour day.")], "strata_media": true, "stream": true});
    let r = reqwest::blocking::Client::new().post(format!("{}/v1/chat/completions", s.base)).bearer_auth(KEY).json(&body)
        .timeout(Duration::from_secs(120)).send().unwrap();
    let text = r.text().unwrap();
    let content: String = text.lines().filter_map(|l| l.strip_prefix("data: ")).filter_map(|d| serde_json::from_str::<Value>(d).ok())
        .filter_map(|v| v["choices"][0]["delta"]["content"].as_str().map(str::to_string)).collect();
    assert!(content.contains("It is on its way."), "{content}");
    assert!(content.contains("✓ video mj-") && content.contains("is ready: /v1/media/jobs/mj-"), "the stream ends with the file: {content}");
    // opted out: the answer alone
    let mut body = body.clone();
    body["strata_media_wait"] = json!(false);
    let r = reqwest::blocking::Client::new().post(format!("{}/v1/chat/completions", s.base)).bearer_auth(KEY).json(&body)
        .timeout(Duration::from_secs(120)).send().unwrap();
    let text = r.text().unwrap();
    assert!(!text.contains("is ready: /v1/media"), "{text}");
}

/// Cancel from the Monitor (POST /api/queue/{id}/cancel): a waiting chat leaves the queue and is told so; the running
/// one is stopped where it is and finishes early with what it has.
#[test]
fn a_running_chat_can_be_stopped_and_a_waiting_one_cancelled() {
    let long: Vec<u32> = (0..80).flat_map(|_| ids("word ")).collect();
    let s = Server::start(&[Model::default()], &[long], json!({"delay_ms": 150}));
    let chat = |base: String| std::thread::spawn(move || {
        let t0 = Instant::now();
        let r = reqwest::blocking::Client::new().post(format!("{base}/v1/chat/completions")).bearer_auth(common::KEY)
            .json(&json!({"model": "mock-a", "max_tokens": 200, "messages": [{"role": "user", "content": "go"}]}))
            .timeout(Duration::from_secs(60)).send().unwrap();
        let code = r.status().as_u16();
        (code, r.json::<Value>().unwrap_or(Value::Null), t0.elapsed())
    });
    let first = chat(s.base.clone());
    std::thread::sleep(Duration::from_millis(800));
    let second = chat(s.base.clone());
    std::thread::sleep(Duration::from_millis(400));
    let (_, q) = s.get("/api/queue", true);
    let running = match q["running"]["id"].as_u64() {
        Some(r) => r,
        None => { let (c, j, t) = first.join().unwrap(); panic!("a chat runs: {q}; the first chat: {c} {j} after {t:?}") }
    };
    let waiting = q["waiting"][0]["id"].as_u64().expect("a chat waits");
    let (code, c) = s.post(&format!("/api/queue/{waiting}/cancel"), &json!({}));
    assert_eq!((code, c["cancelled"].as_str()), (200, Some("waiting")), "{c}");
    let (code2, j2, _) = second.join().unwrap();
    assert_ne!(code2, 200, "the cancelled chat is not answered: {j2}");
    assert!(j2.to_string().contains("cancelled"), "{j2}");
    let (code, c) = s.post(&format!("/api/queue/{running}/cancel"), &json!({}));
    assert_eq!((code, c["cancelled"].as_str()), (200, Some("running")), "{c}");
    let (code1, j1, took) = first.join().unwrap();
    assert_eq!(code1, 200, "{j1}");
    assert!(took < Duration::from_secs(8), "stopped early, not after the whole reply (160 tokens at 150 ms): {took:?}");
    assert_eq!(s.post("/api/queue/999999/cancel", &json!({})).0, 404, "a job that has ended");
}

/// A master and its worker's media: wait until the master has heard worker `i` (ready, its media kinds read), and
/// return what it says of it.
fn worker_seen(master: &Server, i: usize, kind: &str) -> Value {
    let t0 = Instant::now();
    loop {
        let (_, c) = master.get("/api/cluster", true);
        let w = c["workers"][i].clone();
        if w["ready"] == true && w["media"].as_array().is_some_and(|m| m.iter().any(|k| k == kind)) {
            return w;
        }
        assert!(t0.elapsed() < Duration::from_secs(20), "the worker was not heard: {c}");
        std::thread::sleep(Duration::from_millis(200));
    }
}

fn master_of(workers: &[(&str, &Server)], cluster: Value, extra: Value) -> Server {
    let mut cl = cluster;
    for (name, w) in workers {
        cl["workers"][*name] = json!({"url": w.base, "key": KEY});
    }
    let m = Model { extra: json!({"cluster": cl}), ..Model::default() };
    Server::start(&[m], &[ids("x")], extra)
}

fn song(s: &Server, body: Value) -> (u16, Option<String>, Option<String>, Value) {
    let r = reqwest::blocking::Client::new().post(format!("{}/v1/audio/music", s.base)).bearer_auth(KEY).json(&body).send().unwrap();
    let h = |k: &str| r.headers().get(k).and_then(|v| v.to_str().ok()).map(str::to_string);
    let (code, worker, note) = (r.status().as_u16(), h("x-strata-worker"), h("x-strata-note"));
    let v = if r.headers().get("content-type").is_some_and(|c| c.to_str().unwrap_or("").contains("json")) { r.json().unwrap_or(Value::Null) }
            else { let b = r.bytes().unwrap(); json!({"bytes": b.len(), "riff": b.starts_with(b"RIFF")}) };
    (code, worker, note, v)
}

/// A media job goes to a worker only when it has the memory for it (2026-11-27: a 16 GB Mac with 3.7 GB free was sent
/// a song and ran out of Metal memory 35 minutes in). The worker says its free memory in the queue the master polls;
/// one short of the kind's floor is skipped (another worker, else here) with an x-strata-note saying why; the run
/// config overrides the floors; an older worker that says nothing is sent it as before.
#[test]
fn a_worker_short_of_memory_is_not_sent_a_song() {
    let low = Server::start(&[Model { id: "mock-b", ..Model::default() }], &[ids("x")], json!({"mem_gb": 3.7}));
    let roomy = Server::start(&[Model { id: "mock-b", ..Model::default() }], &[ids("x")], json!({"mem_gb": 64}));
    let old = Server::start(&[Model { id: "mock-b", ..Model::default() }], &[ids("x")],
                            json!({"mem_gb": 3.7, "env": {"AM2_TEST_OLD_WORKER": "1"}}));
    // the status the master polls carries it
    let q = low.get("/api/queue", true).1;
    assert_eq!((q["memory"]["ram_free_gb"].as_f64(), q["memory"]["media_unloads_text"].as_bool()), (Some(3.7), Some(true)), "{q}");
    assert!(old.get("/api/queue", true).1.get("memory").is_none());
    let body = json!({"style": "calm piano", "lyrics": "[instrumental]", "duration": 10});
    // this PC cannot make music (not downloaded) and its only worker is short: kept here, with the reason
    let m1 = master_of(&[("macm4", &low)], json!({}), json!({"no_music": true}));
    let w = worker_seen(&m1, 0, "music");
    assert_eq!(w["memory"]["ram_free_gb"], 3.7, "{w}");
    let (_, worker, note, v) = song(&m1, body.clone());
    assert_eq!(worker, None, "{v}");
    assert_eq!(note.as_deref(), Some("kept local: macm4 has 3.7 GB free, music needs 8 GB"), "{v}");
    assert!(!low.get("/metrics", true).1["requests"].to_string().contains("\"song\""), "the worker made no song");
    // two workers: the one with room makes it
    let m2 = master_of(&[("macm4", &low), ("pc2", &roomy)], json!({}), json!({"no_music": true}));
    worker_seen(&m2, 0, "music");
    worker_seen(&m2, 1, "music");
    let (code, worker, _, v) = song(&m2, body.clone());
    assert_eq!((code, worker.as_deref(), &v["riff"]), (200, Some("pc2"), &json!(true)), "{v}");
    // the master's floor for music raised past what pc2 has: kept here too
    let m3 = master_of(&[("pc2", &roomy)], json!({"media_min_free_gb": {"music": 100}}), json!({"no_music": true}));
    worker_seen(&m3, 0, "music");
    let (_, worker, note, _) = song(&m3, body.clone());
    assert_eq!((worker, note.as_deref()), (None, Some("kept local: pc2 has 64.0 GB free, music needs 100 GB")));
    // an older worker that does not say its memory: sent it, as before
    let m4 = master_of(&[("old", &old)], json!({}), json!({"no_music": true}));
    let w = worker_seen(&m4, 0, "music");
    assert!(w["memory"].is_null(), "{w}");
    let (_, worker, note, v) = song(&m4, body);
    assert_eq!((worker.as_deref(), note), (Some("old"), None), "{v}");
}

/// A routed song that runs the worker out of memory (Metal's "Insufficient Memory") is said to be the worker's memory,
/// not a bare 502, and is made here once when this PC can make it ("strata_fallback": false keeps the error).
#[test]
fn a_song_that_runs_a_worker_out_of_memory_is_made_here() {
    let worker = Server::start(&[Model { id: "mock-b", ..Model::default() }], &[ids("x")],
                               json!({"mem_gb": 64, "env": {"MOCK_MEDIA_OOM": "1"}}));
    let master = master_of(&[("macm4", &worker)], json!({}), json!({"mem_gb": 64, "media_delay_ms": 2500}));
    worker_seen(&master, 0, "music");
    // this PC busy with an image: the song goes to the idle worker
    let busy = |s: &Server| {
        let base = s.base.clone();
        let h = std::thread::spawn(move || reqwest::blocking::Client::new().post(format!("{base}/v1/images/generations")).bearer_auth(KEY)
            .json(&json!({"prompt": "a lighthouse", "size": "512x512", "steps": 2})).send().unwrap().status().as_u16());
        let t0 = Instant::now();
        while s.get("/api/queue", true).1["running"]["kind"] != "media" {
            assert!(t0.elapsed() < Duration::from_secs(10));
            std::thread::sleep(Duration::from_millis(20));
        }
        h
    };
    let body = json!({"style": "calm piano", "lyrics": "[instrumental]", "duration": 10});
    let img = busy(&master);
    let (code, worker_h, note, v) = song(&master, body.clone());
    assert_eq!(img.join().unwrap(), 200);
    assert_eq!((code, worker_h, &v["riff"]), (200, None, &json!(true)), "made here: {v}");
    assert_eq!(note.as_deref(), Some("worker macm4 ran out of memory making music; made here instead"));
    let rec = std::fs::read_to_string(worker.dir.join("media-record.txt")).unwrap_or_default();
    assert!(rec.lines().any(|l| l.contains("\"op\":\"song\"")), "the worker was asked first");
    // "strata_fallback": false: the worker's memory is named, not a bare 502
    let img = busy(&master);
    let mut no = body;
    no["strata_fallback"] = json!(false);
    let (code, _, note, v) = song(&master, no);
    img.join().unwrap();
    assert_eq!((code, v["error"]["type"].as_str()), (503, Some("worker_out_of_memory")), "{v}");
    let msg = v["error"]["message"].as_str().unwrap();
    assert!(msg.contains("worker macm4 ran out of memory") && msg.contains("Insufficient Memory"), "{msg}");
    assert_eq!(note.as_deref(), Some("worker macm4 ran out of memory"));
}
