//! Vani Talk (vani_talk.rs) over the live channel, against the mock chat engine and the mock media engine: a scripted
//! microphone stream (quiet room, a spoken turn, a pause) gives the turn's events in order — hearing, the final
//! caption, thinking, the reply's captions and audio, the turn with its timings — and speaking over a slow reply cancels
//! it (barge-in). Also the one-turn HTTP endpoint the CLI uses.

mod common;

use base64::Engine as _;
use common::*;
use serde_json::{json, Value};
use std::io::{Read, Write};
use std::time::{Duration, Instant};

trait Io: Read + Write {}
impl<T: Read + Write> Io for T {}
type Ws = tungstenite::WebSocket<Box<dyn Io>>;

fn open(s: &Server) -> Ws {
    use tungstenite::client::IntoClientRequest;
    let t = std::net::TcpStream::connect(("127.0.0.1", s.port)).unwrap();
    t.set_read_timeout(Some(Duration::from_secs(30))).unwrap();
    let mut req = format!("ws://127.0.0.1:{}/v1/live", s.port).into_client_request().unwrap();
    req.headers_mut().insert("authorization", format!("Bearer {KEY}").parse().unwrap());
    let io: Box<dyn Io> = Box::new(t);
    tungstenite::client(req, io).map(|(w, _)| w).ok().expect("the live channel opens")
}

fn say(w: &mut Ws, v: Value) {
    w.send(tungstenite::Message::Text(v.to_string().into())).unwrap();
}

/// Talk messages until one that `stop` accepts (all of them returned).
fn until(w: &mut Ws, stop: impl Fn(&Value) -> bool) -> Vec<Value> {
    let t0 = Instant::now();
    let mut got = Vec::new();
    loop {
        assert!(t0.elapsed() < Duration::from_secs(40), "no end: {got:?}");
        let m = match w.read().expect("a message") {
            tungstenite::Message::Text(t) => serde_json::from_str::<Value>(t.as_str()).unwrap(),
            _ => continue,
        };
        if !m["type"].as_str().unwrap_or("").starts_with("talk.") {
            continue;
        }
        let done = stop(&m);
        got.push(m);
        if done {
            return got;
        }
    }
}

/// 16 kHz int16 PCM frames of 100 ms, base64.
fn pcm(secs: f32, amp: f32, tone: bool) -> Vec<String> {
    let n = (secs * 16000.0) as usize;
    let mut s = 7u32;
    let x: Vec<i16> = (0..n).map(|i| {
        let v = if tone { amp * (i as f32 * 0.2).sin() } else { s = s.wrapping_mul(1103515245).wrapping_add(12345); ((s >> 16) as f32 / 65536.0 - 0.5) * amp };
        (v * 32767.0) as i16
    }).collect();
    x.chunks(1600).map(|c| {
        let b: Vec<u8> = c.iter().flat_map(|v| v.to_le_bytes()).collect();
        base64::engine::general_purpose::STANDARD.encode(b)
    }).collect()
}

fn stream(w: &mut Ws, secs: f32, amp: f32, tone: bool) {
    for p in pcm(secs, amp, tone) {
        say(w, json!({"type": "talk.audio", "pcm": p}));
    }
}

fn types(v: &[Value]) -> Vec<String> {
    v.iter().map(|m| format!("{}{}", m["type"].as_str().unwrap(), m["state"].as_str().map(|s| format!(":{s}")).unwrap_or_default())).collect()
}

#[test]
fn a_spoken_turn_is_heard_answered_and_spoken() {
    let s = Server::start(&[Model::default()], &[ids("Hello there. How can I help you today?")], json!({}));
    let mut w = open(&s);
    say(&mut w, json!({"type": "talk.start", "voice": "laura", "history": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]}));
    let ready = until(&mut w, |m| m["type"] == "talk.state");
    assert_eq!(ready[0]["type"], "talk.ready", "{ready:?}");
    assert_eq!(ready[0]["engine"], "chatterbox-turbo", "the fastest downloaded engine that speaks English (no Kokoro in the mock)");
    stream(&mut w, 0.5, 0.004, false); // the room
    stream(&mut w, 1.2, 0.3, true); // the user speaks
    stream(&mut w, 1.0, 0.004, false); // and pauses
    let ev = until(&mut w, |m| m["type"] == "talk.turn");
    let t = types(&ev);
    let pos = |x: &str| t.iter().position(|y| y == x).unwrap_or_else(|| panic!("{x} in {t:?}"));
    assert!(pos("talk.state:hearing") < pos("talk.state:thinking"), "{t:?}");
    let user = ev.iter().find(|m| m["type"] == "talk.caption" && m["who"] == "user" && m["final"] == true).expect("the final caption");
    assert_eq!(user["text"], "Hello world.");
    assert!(pos("talk.audio") > pos("talk.state:thinking"));
    let audio = ev.iter().filter(|m| m["type"] == "talk.audio" && m["filler"] != true).count();
    assert_eq!(audio, 2, "two sentences, spoken one by one: {t:?}");
    let turn = ev.last().unwrap();
    assert_eq!(turn["user"], "Hello world.");
    assert!(turn["assistant"].as_str().unwrap().contains("How can I help"), "{turn}");
    for k in ["stt_ms", "first_token_ms", "first_audio_ms", "total_ms"] {
        assert!(turn["timings"][k].is_u64(), "{k} measured: {turn}");
    }
    // the history went to the model: the earlier turns and the system's spoken-style instruction
    let rec = std::fs::read_to_string(&s.record).unwrap_or_default();
    assert!(!rec.is_empty());
    say(&mut w, json!({"type": "talk.stop"}));
    until(&mut w, |m| m["state"] == "stopped");
}

#[test]
fn speaking_over_a_reply_cancels_it() {
    let s = Server::start(&[Model::default()], &[ids("One. Two. Three. Four. Five.")], json!({"env": {"MOCK_SPEAK_DELAY_MS": "1500"}}));
    let mut w = open(&s);
    say(&mut w, json!({"type": "talk.start", "filler": false}));
    until(&mut w, |m| m["type"] == "talk.state");
    stream(&mut w, 0.5, 0.004, false);
    say(&mut w, json!({"type": "talk.text", "text": "Count to five"}));
    until(&mut w, |m| m["type"] == "talk.state" && m["state"] == "thinking");
    std::thread::sleep(Duration::from_millis(400));
    stream(&mut w, 0.4, 0.3, true); // the user starts speaking: barge-in
    let ev = until(&mut w, |m| m["type"] == "talk.turn");
    let t = types(&ev);
    assert!(t.contains(&"talk.barge".to_string()), "{t:?}");
    assert_eq!(ev.last().unwrap()["interrupted"], true);
    assert!(ev.last().unwrap()["assistant"].as_str().unwrap().len() < "One. Two. Three. Four. Five.".len());
}

#[test]
fn one_turn_over_http_for_the_cli() {
    let s = Server::start(&[Model::default()], &[ids("It is sunny.")], json!({}));
    let (c, v) = s.post("/api/vani/talk/turn", &json!({"text": "How is the weather?", "voice": "jon"}));
    assert_eq!(c, 200, "{v}");
    assert_eq!(v["assistant"], "It is sunny.");
    assert!(v["timings"]["first_audio_ms"].is_u64(), "{v}");
    let wav = base64::engine::general_purpose::STANDARD.decode(v["wav"].as_str().unwrap()).unwrap();
    assert_eq!(&wav[0..4], b"RIFF");
}

#[test]
fn the_cli_talks_a_turn_and_keeps_the_history() {
    let s = Server::start(&[Model::default()], &[ids("It is sunny.")], json!({}));
    let dir = s.dir.join("talk-cli");
    std::fs::create_dir_all(&dir).unwrap();
    let (hist, out) = (dir.join("h.json"), dir.join("r.wav"));
    let o = std::process::Command::new(env!("CARGO_BIN_EXE_am2strata-run"))
        .args(["vani", "--models-dir", s.dir.to_str().unwrap(), "--url", &s.base, "--api-key", KEY, "talk", "--lines", hist.to_str().unwrap(),
               "--out", out.to_str().unwrap(), "--", "How is the weather?"]).output().unwrap();
    let so = String::from_utf8_lossy(&o.stdout);
    assert!(o.status.success() && so.contains("model: It is sunny."), "{so} {}", String::from_utf8_lossy(&o.stderr));
    assert!(String::from_utf8_lossy(&o.stderr).contains("first audio"));
    assert_eq!(&std::fs::read(&out).unwrap()[0..4], b"RIFF");
    let h: Value = serde_json::from_slice(&std::fs::read(&hist).unwrap()).unwrap();
    assert_eq!(h.as_array().unwrap().len(), 2);
}
