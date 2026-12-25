//! Vani Talk: a spoken conversation with the loaded chat model, hands-free, over the live channel (`wss://` on HTTPS).
//!
//! The browser streams its microphone (16 kHz mono, 16-bit) in `talk.audio` messages; here a voice-activity detector
//! finds where the user starts and stops speaking (a short silence ends the turn), Whisper hears the turn (and, while
//! the user is still speaking, gives partial captions), the chat model answers with the conversation so far (the same
//! history as the text chat, which the web app keeps), and its reply is cut into sentences as it streams, each spoken
//! by the chosen Vani voice and sent back as soon as it is made, so the browser plays them one after another without
//! gaps. When the user starts speaking while the reply is being made or played (barge-in), the turn is cancelled at
//! once: the model stops, no more speech is made, and the browser stops playing.
//!
//! Messages from the client: `talk.start` {voice?, engine?, language?, history?: [{role, content}], system?,
//! filler?, silence_ms?, stt?}, `talk.audio` {pcm: base64 int16 LE at 16 kHz}, `talk.text` {text}, `talk.barge`,
//! `talk.voice` {voice?, engine?}, `talk.stop`.
//! To the client: `talk.ready`, `talk.state` {state: listening | hearing | thinking | speaking}, `talk.caption`
//! {who, text, final, turn}, `talk.audio` {turn, seq, wav (base64), text, filler?}, `talk.barge` {turn}, `talk.turn`
//! {turn, user, assistant, interrupted, timings: {stt_ms, first_token_ms, first_audio_ms, total_ms}}, `talk.error`.
//! The timings run from the end of the user's speech: to the final transcript, to the model's first token, to the
//! first audio sent.
//!
//! The engine is any speech engine Vani has; the default is the fastest for live talk (Kokoro when it is downloaded
//! and speaks the language, else Chatterbox, else Parler). A Talk session is private conversation: licences are shown
//! but the monetised flag does not apply.

use crate::AppState;
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use base64::Engine as _;
use futures::StreamExt;
use serde_json::{json, Value};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::sync::mpsc;

pub const RATE: u32 = 16_000;
const FRAME: usize = 320; // 20 ms

// ------------------------------------------------------------------------------------------- voice activity detection

#[derive(Clone, Debug)]
pub struct VadCfg {
    /// speech frames (20 ms) in a row that start an utterance
    pub start_frames: usize,
    /// the silence that ends one
    pub end_ms: usize,
    /// how far above the noise floor speech is (dB)
    pub margin_db: f32,
    /// the quietest level counted as speech whatever the floor (dBFS)
    pub min_db: f32,
    /// audio kept from before the start (the first syllable's onset)
    pub preroll_ms: usize,
    /// an utterance is cut here even without a pause
    pub max_s: f32,
}

impl Default for VadCfg {
    fn default() -> Self {
        VadCfg { start_frames: 3, end_ms: 700, margin_db: 12.0, min_db: -48.0, preroll_ms: 300, max_s: 30.0 }
    }
}

#[derive(Debug, PartialEq)]
pub enum VadEvent {
    /// the user started speaking
    Start,
    /// the utterance ended: its samples (with the pre-roll)
    End(Vec<f32>),
}

/// An energy detector with an adaptive noise floor: frames above the floor by a margin are speech; `start_frames` of
/// them begin an utterance, `end_ms` of non-speech end it (endpointing).
pub struct Vad {
    cfg: VadCfg,
    floor_db: f32,
    speaking: bool,
    run: usize,
    quiet: usize,
    pending: Vec<f32>,
    pre: std::collections::VecDeque<f32>,
    utt: Vec<f32>,
    /// frames heard so far while learning the room (the first 200 ms are never speech)
    learned: usize,
}

const LEARN_FRAMES: usize = 10;

pub fn frame_db(x: &[f32]) -> f32 {
    let e = x.iter().map(|v| v * v).sum::<f32>() / x.len().max(1) as f32;
    10.0 * (e + 1e-12).log10()
}

impl Vad {
    pub fn new(cfg: VadCfg) -> Vad {
        Vad { cfg, floor_db: -60.0, speaking: false, run: 0, quiet: 0, pending: Vec::new(), pre: Default::default(), utt: Vec::new(), learned: 0 }
    }

    pub fn speaking(&self) -> bool {
        self.speaking
    }

    /// The utterance so far (for partial captions).
    pub fn current(&self) -> &[f32] {
        &self.utt
    }

    /// The utterance in progress ended now (push-to-talk released), if there is one.
    pub fn flush(&mut self) -> Option<Vec<f32>> {
        if !self.speaking {
            return None;
        }
        self.speaking = false;
        self.run = 0;
        self.quiet = 0;
        Some(std::mem::take(&mut self.utt))
    }

    pub fn push(&mut self, samples: &[f32]) -> Vec<VadEvent> {
        let mut ev = Vec::new();
        self.pending.extend_from_slice(samples);
        let pre_max = self.cfg.preroll_ms * RATE as usize / 1000;
        while self.pending.len() >= FRAME {
            let f: Vec<f32> = self.pending.drain(..FRAME).collect();
            let db = frame_db(&f);
            if self.learned < LEARN_FRAMES {
                // the room's level: the mean of the first frames
                self.floor_db = if self.learned == 0 { db } else { self.floor_db + (db - self.floor_db) / (self.learned + 1) as f32 };
                self.learned += 1;
                self.pre.extend(f.iter().copied());
                continue;
            }
            let speech = db > (self.floor_db + self.cfg.margin_db).max(self.cfg.min_db);
            if self.speaking {
                self.utt.extend_from_slice(&f);
                self.quiet = if speech { 0 } else { self.quiet + 1 };
                let too_long = self.utt.len() as f32 > self.cfg.max_s * RATE as f32;
                if self.quiet * 20 >= self.cfg.end_ms || too_long {
                    self.speaking = false;
                    self.run = 0;
                    // the trailing silence off, but for 200 ms
                    let trail = self.quiet.saturating_sub(10) * FRAME;
                    let keep = self.utt.len().saturating_sub(trail);
                    self.utt.truncate(keep);
                    self.quiet = 0;
                    ev.push(VadEvent::End(std::mem::take(&mut self.utt)));
                }
            } else {
                if speech {
                    self.run += 1;
                } else {
                    self.run = 0;
                    // the floor follows the room while nobody speaks (faster down than up)
                    let k = if db < self.floor_db { 0.3 } else { 0.05 };
                    self.floor_db += k * (db - self.floor_db);
                }
                self.pre.extend(f.iter().copied());
                while self.pre.len() > pre_max + FRAME * self.cfg.start_frames {
                    self.pre.pop_front();
                }
                if self.run >= self.cfg.start_frames {
                    self.speaking = true;
                    self.quiet = 0;
                    self.utt = self.pre.drain(..).collect();
                    ev.push(VadEvent::Start);
                }
            }
        }
        ev
    }
}

// ------------------------------------------------------------------------------------------------- sentence chunks

/// The reply cut into pieces to speak as it streams: at each sentence end, and the first piece already at a comma
/// once it is long enough (the first audio sooner); Markdown marks dropped.
#[derive(Default)]
pub struct Chunker {
    buf: String,
    sent: usize,
}

const ENDS: &[char] = &['.', '!', '?', '।', '…', '\n', '。', '？', '！'];

impl Chunker {
    pub fn push(&mut self, delta: &str) -> Vec<String> {
        self.buf.push_str(delta);
        let mut out = Vec::new();
        loop {
            let chars: Vec<(usize, char)> = self.buf.char_indices().collect();
            let mut cut = None;
            for (k, (i, c)) in chars.iter().enumerate() {
                let next_space = chars.get(k + 1).map(|x| x.1.is_whitespace()).unwrap_or(false);
                let n = self.buf[..*i].chars().count();
                if ENDS.contains(c) && (next_space || *c == '\n') && n >= 2 {
                    cut = Some(i + c.len_utf8());
                    break;
                }
                if self.sent == 0 && matches!(c, ',' | ';' | ':' | '—') && next_space && n >= 30 {
                    cut = Some(i + c.len_utf8());
                    break;
                }
            }
            if cut.is_none() && self.buf.chars().count() > 220 {
                cut = self.buf.rfind(' ').filter(|p| *p > 0);
            }
            let Some(c) = cut else { break };
            let piece: String = self.buf.drain(..c).collect();
            if let Some(p) = clean(&piece) {
                self.sent += 1;
                out.push(p);
            }
        }
        out
    }

    pub fn finish(&mut self) -> Option<String> {
        let rest = std::mem::take(&mut self.buf);
        let p = clean(&rest);
        if p.is_some() {
            self.sent += 1;
        }
        p
    }
}

/// Speakable text: Markdown emphasis, headings, code marks and link targets out; None when nothing is left to say.
pub fn clean(t: &str) -> Option<String> {
    let link = regex::Regex::new(r"\[([^\]]*)\]\([^)]*\)").unwrap();
    let t = link.replace_all(t, "$1");
    let t: String = t.chars().filter(|c| !matches!(c, '*' | '#' | '`' | '_' | '>' | '|')).collect();
    let t = t.split_whitespace().collect::<Vec<_>>().join(" ");
    (t.chars().any(|c| c.is_alphanumeric())).then_some(t)
}

// ------------------------------------------------------------------------------------------------------ the engine

/// The engine for live talk: the one asked for, else one that clones for a cloned voice, else the fastest one that
/// speaks the language (Kokoro, then Chatterbox, then Parler).
pub fn talk_engine(engines: &[Value], asked: Option<&str>, voice: Option<&Value>, language: &str) -> Result<String, String> {
    let have = |n: &str| engines.iter().any(|e| e["name"] == n && e["downloaded"] == true && e["task"] == "tts");
    if let Some(a) = asked.filter(|a| !a.is_empty()) {
        return if have(a) { Ok(a.to_string()) } else { Err(format!("{a} is not a downloaded speech engine")) };
    }
    let speaks = |n: &str| engines.iter().find(|e| e["name"] == n).is_some_and(|e| match e["languages"].as_array() {
        Some(a) => a.iter().any(|l| l["code"] == language),
        None => language == "en",
    });
    let clip = voice.is_some_and(|v| v["kind"] == "clone" || (v["kind"] == "design" && v["audio_ext"].is_string()));
    let order: &[&str] = if clip && voice.is_some_and(|v| v["kind"] == "clone") {
        // Maya 2 Native first for an Indic language (commercial), Chatterbox first for English
        crate::vani::clone_order(language)
    } else {
        &["kokoro", "chatterbox-turbo", "chatterbox-multilingual", "parler-tts-mini-v1", "parler-tts-mini-multilingual", "indic-parler-tts", "omnivoice"]
    };
    order.iter().find(|n| have(n) && speaks(n)).or_else(|| order.iter().find(|n| have(n)))
        .map(|n| n.to_string()).ok_or_else(|| "no speech engine is downloaded (Settings > Models > Audio)".into())
}

// ------------------------------------------------------------------------------------------------------ the session

pub enum In {
    Audio(Vec<f32>),
    Text(String),
    Barge,
    /// the user let go of push-to-talk: the utterance ends now
    End,
    Voice(Option<String>, Option<String>),
    Stop,
}

#[derive(Clone)]
struct Cfg {
    voice: Option<Value>,
    engine: String,
    family: String,
    language: Option<String>,
    stt: Option<String>,
    system: String,
    filler: bool,
}

/// int16 little-endian PCM (base64) as samples.
pub fn pcm16(b64: &str) -> Vec<f32> {
    let b = base64::engine::general_purpose::STANDARD.decode(b64.trim()).unwrap_or_default();
    b.chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]]) as f32 / 32768.0).collect()
}

fn wav16k(x: &[f32]) -> Vec<u8> {
    wav_at(x, RATE)
}

/// Mono 16-bit PCM WAV at `rate`.
pub fn wav_at(x: &[f32], rate: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity(44 + x.len() * 2);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + x.len() as u32 * 2).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&rate.to_le_bytes());
    out.extend_from_slice(&(rate * 2).to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&(x.len() as u32 * 2).to_le_bytes());
    for v in x {
        out.extend_from_slice(&((v.clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes());
    }
    out
}

const SYSTEM: &str = "You are talking aloud with the user, as in a spoken conversation. Answer briefly and naturally, in \
    the user's language, in plain sentences: no Markdown, lists, tables, code or emojis. Ask a short question back when it helps.";

async fn configure(s: &AppState, start: &Value) -> Result<Cfg, String> {
    let dir = crate::vani::voices_dir(&s.data_dir);
    let voice = match start["voice"].as_str().filter(|v| !v.is_empty()) {
        Some(v) => Some(crate::vani::resolve_voice(&dir, v).ok_or_else(|| format!("no voice {v:?} in the library"))?),
        None => None,
    };
    let language = start["language"].as_str().filter(|l| !l.is_empty() && *l != "auto").map(str::to_lowercase);
    let engines = crate::vani::engines(s).await;
    let engine = talk_engine(&engines, start["engine"].as_str(), voice.as_ref(), language.as_deref().unwrap_or("en"))?;
    let family = engines.iter().find(|e| e["name"] == engine.as_str()).and_then(|e| e["family"].as_str()).unwrap_or("").to_string();
    // the fastest Whisper downloaded, unless one is asked for
    let stt = start["stt"].as_str().map(str::to_string).or_else(|| {
        let d: Vec<&Value> = engines.iter().filter(|e| e["task"] == "stt" && e["downloaded"] == true).collect();
        ["whisper-base", "whisper-small", "whisper-large-v3-turbo"].iter().find(|n| d.iter().any(|e| e["name"] == **n)).map(|n| n.to_string())
            .or_else(|| d.first().and_then(|e| e["name"].as_str().map(str::to_string)))
    });
    let system = start["system"].as_str().map(|x| format!("{SYSTEM}\n\n{x}")).unwrap_or_else(|| SYSTEM.to_string());
    Ok(Cfg { voice, engine, family, language, stt, system, filler: start["filler"] != false })
}

async fn hear(s: &AppState, cfg: &Cfg, x: &[f32]) -> Result<String, String> {
    hear_bytes(s, cfg, &wav16k(x)).await
}

async fn hear_bytes(s: &AppState, cfg: &Cfg, file: &[u8]) -> Result<String, String> {
    let body = json!({"file": format!("data:application/octet-stream;base64,{}", base64::engine::general_purpose::STANDARD.encode(file)),
                      "response_format": "json", "model": cfg.stt, "language": cfg.language});
    let rq = axum::http::Request::builder().method("POST").uri("/v1/audio/transcriptions")
        .header(axum::http::header::CONTENT_TYPE, "application/json").body(axum::body::Body::from(body.to_string())).unwrap();
    let r = crate::audio_api::transcriptions(State(s.clone()), crate::media_jobs::own_key(s), rq).await;
    let ok = r.status().is_success();
    let b = axum::body::to_bytes(r.into_body(), 16 << 20).await.map(|b| b.to_vec()).unwrap_or_default();
    let v: Value = serde_json::from_slice(&b).unwrap_or(Value::Null);
    if !ok {
        return Err(v["error"]["message"].as_str().unwrap_or("speech to text failed").to_string());
    }
    Ok(v["text"].as_str().unwrap_or("").trim().to_string())
}

async fn say(s: &AppState, cfg: &Cfg, text: &str, seed: u64) -> Result<Vec<u8>, String> {
    let body = crate::vani::speech_body(&crate::vani::voices_dir(&s.data_dir), &cfg.engine, &cfg.family, cfg.voice.as_ref(), text,
                                        cfg.language.as_deref(), Some(seed), "talk")?;
    let mut body = body;
    body["check"] = json!(false); // live speech: no second take
    if body.get("voice").is_none() && cfg.voice.is_none() {
        body["voice"] = json!("laura");
    }
    Ok(crate::vani::speak(s, body).await?.0)
}

pub type Send = Arc<dyn Fn(Value) + std::marker::Send + Sync>;

/// Stops a spawned task when dropped: an aborted reply (barge-in, stop) takes its speaker with it.
struct AbortOnDrop(tokio::task::AbortHandle);
impl Drop for AbortOnDrop {
    fn drop(&mut self) {
        self.0.abort();
    }
}

/// One turn: the reply streamed from the model, cut into sentences, each spoken and sent as it is made. Returns the
/// reply text as far as it went. `spoken` holds the text of the pieces already sent (for an interrupted turn).
async fn reply(s: AppState, cfg: Cfg, history: Vec<Value>, user: String, turn: u64, t_end: Instant, timings: Arc<Mutex<Value>>,
               spoken: Arc<Mutex<String>>, out: Send) -> String {
    let mut msgs = vec![json!({"role": "system", "content": cfg.system})];
    msgs.extend(history);
    msgs.push(json!({"role": "user", "content": user}));
    // no thinking aloud before a spoken answer: it would only delay the first words
    let req = json!({"messages": msgs, "stream": true, "max_tokens": 400, "temperature": 0.7, "reasoning_effort": "none"});
    let (tx, mut rx) = mpsc::channel::<String>(16);
    // the speaker: each piece spoken in order as soon as it is cut
    let sp = {
        let (s, cfg, out, timings, spoken) = (s.clone(), cfg.clone(), out.clone(), timings.clone(), spoken.clone());
        tokio::spawn(async move {
            let mut seq = 0u64;
            while let Some(p) = rx.recv().await {
                match say(&s, &cfg, &p, turn * 100 + seq).await {
                    Ok(wav) => {
                        if seq == 0 {
                            timings.lock().unwrap()["first_audio_ms"] = json!(t_end.elapsed().as_millis() as u64);
                            out(json!({"type": "talk.state", "state": "speaking", "turn": turn}));
                        }
                        out(json!({"type": "talk.audio", "turn": turn, "seq": seq, "text": p,
                                   "wav": base64::engine::general_purpose::STANDARD.encode(wav)}));
                        let mut sp = spoken.lock().unwrap();
                        if !sp.is_empty() { sp.push(' '); }
                        sp.push_str(&p);
                        seq += 1;
                    }
                    Err(e) => out(json!({"type": "talk.error", "turn": turn, "message": format!("speech: {e}")})),
                }
            }
        })
    };
    let _stop_speaker = AbortOnDrop(sp.abort_handle());
    let r = crate::openai::chat(State(s.clone()), crate::media_jobs::own_key(&s), Json(req)).await;
    let mut text = String::new();
    if !r.status().is_success() {
        let b = axum::body::to_bytes(r.into_body(), 1 << 20).await.map(|b| b.to_vec()).unwrap_or_default();
        let v: Value = serde_json::from_slice(&b).unwrap_or(Value::Null);
        out(json!({"type": "talk.error", "turn": turn, "message": v["error"]["message"].as_str().unwrap_or("the model did not answer")}));
        drop(tx);
        let _ = sp.await;
        return text;
    }
    let mut chunker = Chunker::default();
    let mut stream = r.into_body().into_data_stream();
    let mut line = String::new();
    let mut first = true;
    'read: while let Some(Ok(bytes)) = stream.next().await {
        line.push_str(&String::from_utf8_lossy(&bytes));
        while let Some(nl) = line.find('\n') {
            let l: String = line.drain(..=nl).collect();
            let Some(data) = l.trim().strip_prefix("data:") else { continue };
            let data = data.trim();
            if data == "[DONE]" {
                break 'read;
            }
            let v: Value = serde_json::from_str(data).unwrap_or(Value::Null);
            let Some(d) = v["choices"][0]["delta"]["content"].as_str().filter(|d| !d.is_empty()) else { continue };
            if first {
                first = false;
                timings.lock().unwrap()["first_token_ms"] = json!(t_end.elapsed().as_millis() as u64);
            }
            text.push_str(d);
            out(json!({"type": "talk.caption", "who": "assistant", "text": text, "final": false, "turn": turn}));
            for p in chunker.push(d) {
                let _ = tx.send(p).await;
            }
        }
    }
    if let Some(p) = chunker.finish() {
        let _ = tx.send(p).await;
    }
    drop(tx);
    let _ = sp.await;
    text
}

/// A Talk session on a live-channel connection: until `talk.stop` or the connection closes.
pub async fn session(s: AppState, start: Value, mut rx: mpsc::Receiver<In>, out: Send) {
    let mut cfg = match configure(&s, &start).await {
        Ok(c) => c,
        Err(e) => {
            out(json!({"type": "talk.error", "message": e}));
            return;
        }
    };
    let mut history: Vec<Value> = start["history"].as_array().cloned().unwrap_or_default().into_iter()
        .filter(|m| matches!(m["role"].as_str(), Some("user" | "assistant")) && m["content"].is_string()).collect();
    let mut vcfg = VadCfg::default();
    if let Some(ms) = start["silence_ms"].as_u64() {
        vcfg.end_ms = ms.clamp(300, 3000) as usize;
    }
    let mut vad = Vad::new(vcfg);
    // the filler ("hmm"), made once in the session's voice, for a reply whose first audio would come late
    let filler: Arc<Mutex<Option<Vec<u8>>>> = Arc::new(Mutex::new(None));
    if cfg.filler {
        let (s2, c2, f2) = (s.clone(), cfg.clone(), filler.clone());
        tokio::spawn(async move {
            let line = if c2.language.as_deref() == Some("hi") { "हम्म, एक पल।" } else { "Hmm, let me think." };
            if let Ok(w) = say(&s2, &c2, line, 7).await {
                *f2.lock().unwrap() = Some(w);
            }
        });
    }
    out(json!({"type": "talk.ready", "engine": cfg.engine, "voice": cfg.voice.as_ref().map(|v| v["name"].clone()), "stt": cfg.stt,
               "licence": crate::vani::engines(&s).await.iter().find(|e| e["name"] == cfg.engine.as_str()).map(|e| e["licence"].clone())}));
    out(json!({"type": "talk.state", "state": "listening"}));
    let mut turn = 0u64;
    let mut running: Option<(tokio::task::JoinHandle<()>, Arc<Mutex<String>>, String)> = None;
    let (done_tx, mut done_rx) = mpsc::channel::<(u64, String, String, Value)>(8);
    let mut partial_at = Instant::now();
    let partial_busy = Arc::new(std::sync::atomic::AtomicBool::new(false));
    loop {
        let msg = tokio::select! {
            m = rx.recv() => m,
            Some((t, user, assistant, timings)) = done_rx.recv() => {
                if running.as_ref().is_some_and(|_| t == turn) {
                    running = None;
                    history.push(json!({"role": "user", "content": user}));
                    history.push(json!({"role": "assistant", "content": assistant}));
                    out(json!({"type": "talk.turn", "turn": t, "user": user, "assistant": assistant, "interrupted": false, "timings": timings}));
                    out(json!({"type": "talk.state", "state": "listening"}));
                }
                continue;
            }
        };
        let utterance: Option<(Option<Vec<f32>>, Option<String>)> = match msg {
            None | Some(In::Stop) => break,
            Some(In::Barge) => {
                barge(&mut running, &mut history, turn, &out);
                None
            }
            Some(In::Voice(v, e)) => {
                let mut st = start.clone();
                if let Some(v) = v { st["voice"] = json!(v); }
                if let Some(e) = e { st["engine"] = json!(e); } else { st.as_object_mut().map(|o| o.remove("engine")); }
                match configure(&s, &st).await {
                    Ok(c) => {
                        cfg = c;
                        *filler.lock().unwrap() = None;
                        out(json!({"type": "talk.ready", "engine": cfg.engine, "voice": cfg.voice.as_ref().map(|v| v["name"].clone()), "stt": cfg.stt}));
                    }
                    Err(e) => out(json!({"type": "talk.error", "message": e})),
                }
                None
            }
            Some(In::Text(t)) => Some((None, Some(t))),
            Some(In::End) => vad.flush().map(|a| (Some(a), None)),
            Some(In::Audio(x)) => {
                let mut found = None;
                for ev in vad.push(&x) {
                    match ev {
                        VadEvent::Start => {
                            barge(&mut running, &mut history, turn, &out);
                            out(json!({"type": "talk.state", "state": "hearing"}));
                            partial_at = Instant::now();
                        }
                        VadEvent::End(a) => found = Some((Some(a), None)),
                    }
                }
                // partial captions while the user speaks (one at a time)
                if vad.speaking() && partial_at.elapsed() > Duration::from_millis(1200) && !partial_busy.load(std::sync::atomic::Ordering::Relaxed) {
                    partial_at = Instant::now();
                    partial_busy.store(true, std::sync::atomic::Ordering::Relaxed);
                    let (s2, c2, o2, pb, a, t) = (s.clone(), cfg.clone(), out.clone(), partial_busy.clone(), vad.current().to_vec(), turn + 1);
                    tokio::spawn(async move {
                        if let Ok(text) = hear(&s2, &c2, &a).await {
                            if !text.is_empty() {
                                o2(json!({"type": "talk.caption", "who": "user", "text": text, "final": false, "turn": t}));
                            }
                        }
                        pb.store(false, std::sync::atomic::Ordering::Relaxed);
                    });
                }
                found
            }
        };
        let Some((audio, typed)) = utterance else { continue };
        let t_end = Instant::now();
        turn += 1;
        out(json!({"type": "talk.state", "state": "thinking", "turn": turn}));
        let user = match (audio, typed) {
            (_, Some(t)) => t,
            (Some(a), None) => match hear(&s, &cfg, &a).await {
                Ok(t) => t,
                Err(e) => {
                    out(json!({"type": "talk.error", "turn": turn, "message": format!("speech to text: {e}")}));
                    out(json!({"type": "talk.state", "state": "listening"}));
                    continue;
                }
            },
            _ => continue,
        };
        if user.trim().is_empty() || !user.chars().any(|c| c.is_alphanumeric()) {
            out(json!({"type": "talk.state", "state": "listening"}));
            continue;
        }
        let timings = Arc::new(Mutex::new(json!({"stt_ms": t_end.elapsed().as_millis() as u64})));
        out(json!({"type": "talk.caption", "who": "user", "text": user, "final": true, "turn": turn}));
        let spoken = Arc::new(Mutex::new(String::new()));
        let (s2, c2, h2, o2, tm, sp, dt, u2) = (s.clone(), cfg.clone(), history.clone(), out.clone(), timings.clone(), spoken.clone(), done_tx.clone(), user.clone());
        let (f2, t_now) = (filler.clone(), turn);
        let handle = tokio::spawn(async move {
            // the filler, when the first audio would come after about 1.5 s
            let watch = {
                let (tm, o3, f3) = (tm.clone(), o2.clone(), f2.clone());
                tokio::spawn(async move {
                    tokio::time::sleep(Duration::from_millis(1500)).await;
                    if tm.lock().unwrap()["first_audio_ms"].is_null() {
                        if let Some(w) = f3.lock().unwrap().clone() {
                            o3(json!({"type": "talk.audio", "turn": t_now, "seq": -1, "filler": true, "text": "",
                                      "wav": base64::engine::general_purpose::STANDARD.encode(w)}));
                        }
                    }
                })
            };
            let text = reply(s2, c2, h2, u2.clone(), t_now, t_end, tm.clone(), sp, o2).await;
            watch.abort();
            let mut t = tm.lock().unwrap().clone();
            t["total_ms"] = json!(t_end.elapsed().as_millis() as u64);
            let _ = dt.send((t_now, u2, text, t)).await;
        });
        running = Some((handle, spoken, user));
    }
    if let Some((h, _, _)) = running.take() {
        h.abort();
    }
    out(json!({"type": "talk.state", "state": "stopped"}));
}

/// Barge-in: the turn in progress cancelled (the model stops, no more speech), what was already said kept in the
/// history, and the browser told to stop playing.
fn barge(running: &mut Option<(tokio::task::JoinHandle<()>, Arc<Mutex<String>>, String)>, history: &mut Vec<Value>, turn: u64, out: &Send) {
    if let Some((h, spoken, user)) = running.take() {
        h.abort();
        let said = spoken.lock().unwrap().clone();
        history.push(json!({"role": "user", "content": user}));
        history.push(json!({"role": "assistant", "content": if said.is_empty() { "…".to_string() } else { format!("{said} …") }}));
        out(json!({"type": "talk.barge", "turn": turn}));
        out(json!({"type": "talk.turn", "turn": turn, "user": user, "assistant": said, "interrupted": true}));
    } else {
        // the reply may still be playing in the browser: it stops too
        out(json!({"type": "talk.barge", "turn": turn}));
    }
}

// ------------------------------------------------------------------------------------------- one turn over HTTP

/// POST /api/vani/talk/turn `{"audio" | "text", "voice"?, "engine"?, "language"?, "history"?}`: one spoken turn without
/// a microphone stream (the CLI's `vani talk` and tests): what was heard, the reply, its speech (one WAV) and the
/// timings of each stage.
pub async fn turn(State(s): State<AppState>, headers: HeaderMap, Json(req): Json<Value>) -> Response {
    if !crate::authorized(&s, &headers) {
        return crate::error(StatusCode::UNAUTHORIZED, "authentication_error", "a valid API key is required");
    }
    if crate::foreign_origin(&s, &headers) {
        return crate::not_own_page("Talk turns can be made");
    }
    let cfg = match configure(&s, &req).await {
        Ok(c) => c,
        Err(e) => return crate::error(StatusCode::BAD_REQUEST, "invalid_request_error", e),
    };
    let t_end = Instant::now();
    let user = match (req["text"].as_str(), req["audio"].as_str()) {
        (Some(t), _) => t.to_string(),
        (None, Some(a)) => {
            let bytes = match crate::media::load_source(a).await {
                Ok(b) => b,
                Err(e) => return crate::error(StatusCode::BAD_REQUEST, "invalid_request_error", format!("audio: {e:#}")),
            };
            // the same fast Whisper the live session hears with
            match hear_bytes(&s, &cfg, &bytes).await {
                Ok(t) => t,
                Err(e) => return crate::error(StatusCode::BAD_GATEWAY, "audio_error", e),
            }
        }
        _ => return crate::error(StatusCode::BAD_REQUEST, "invalid_request_error", "send \"audio\" (a recording) or \"text\""),
    };
    let timings = Arc::new(Mutex::new(json!({"stt_ms": t_end.elapsed().as_millis() as u64})));
    let pieces: Arc<Mutex<Vec<Vec<u8>>>> = Arc::new(Mutex::new(Vec::new()));
    let p2 = pieces.clone();
    let out: Send = Arc::new(move |v: Value| {
        if v["type"] == "talk.audio" {
            if let Some(w) = v["wav"].as_str().and_then(|w| base64::engine::general_purpose::STANDARD.decode(w).ok()) {
                p2.lock().unwrap().push(w);
            }
        }
    });
    let history = req["history"].as_array().cloned().unwrap_or_default();
    let text = reply(s.clone(), cfg.clone(), history, user.clone(), 1, t_end, timings.clone(), Arc::new(Mutex::new(String::new())), out).await;
    let mut t = timings.lock().unwrap().clone();
    t["total_ms"] = json!(t_end.elapsed().as_millis() as u64);
    // the pieces joined into one WAV at the first piece's rate
    let mut joined: Vec<f32> = Vec::new();
    let mut rate = 24_000;
    for w in pieces.lock().unwrap().iter() {
        if let Ok((r, ch, x)) = crate::production::read_wav(w) {
            rate = r;
            let mono: Vec<f32> = x.chunks(ch.max(1) as usize).map(|c| c.iter().sum::<f32>() / c.len() as f32).collect();
            joined.extend(mono);
            joined.extend(std::iter::repeat(0f32).take(rate as usize / 10));
        }
    }
    let wav = wav_at(&joined, rate);
    Json(json!({"user": user, "assistant": text, "engine": cfg.engine, "stt": cfg.stt, "timings": t,
                "wav": base64::engine::general_purpose::STANDARD.encode(wav)})).into_response()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone(secs: f32, amp: f32) -> Vec<f32> {
        (0..(secs * RATE as f32) as usize).map(|i| amp * (i as f32 * 0.2).sin()).collect()
    }

    fn noise(secs: f32, amp: f32) -> Vec<f32> {
        let mut s = 1u32;
        (0..(secs * RATE as f32) as usize).map(|_| { s = s.wrapping_mul(1103515245).wrapping_add(12345); ((s >> 16) as f32 / 65536.0 - 0.5) * amp }).collect()
    }

    #[test]
    fn speech_starts_and_a_short_silence_ends_it() {
        let mut v = Vad::new(VadCfg::default());
        let mut ev = v.push(&noise(1.0, 0.002)); // a quiet room
        assert!(ev.is_empty(), "{ev:?}");
        ev = v.push(&tone(1.0, 0.3));
        assert_eq!(ev, vec![VadEvent::Start]);
        assert!(v.speaking());
        ev = v.push(&noise(0.4, 0.002)); // a pause inside speech: not the end yet
        assert!(ev.is_empty());
        ev = v.push(&tone(0.5, 0.3));
        assert!(ev.is_empty());
        ev = v.push(&noise(0.8, 0.002)); // 700 ms of silence ends the turn
        assert_eq!(ev.len(), 1);
        let VadEvent::End(a) = &ev[0] else { panic!("{ev:?}") };
        let secs = a.len() as f32 / RATE as f32;
        assert!(secs > 2.3 && secs < 2.6, "the utterance with its pre-roll, the trailing silence trimmed: {secs} s");
        assert!(!v.speaking());
        // push-to-talk: the utterance ends when the button is let go
        v.push(&tone(0.5, 0.3));
        assert!(v.flush().is_some_and(|a| a.len() > RATE as usize / 3));
        assert!(v.flush().is_none());
    }

    #[test]
    fn the_noise_floor_follows_the_room() {
        let mut v = Vad::new(VadCfg::default());
        // a loud steady fan is not speech once the floor has learned it
        assert!(v.push(&noise(2.0, 0.05)).len() <= 2);
        let mut v = Vad::new(VadCfg::default());
        v.push(&noise(3.0, 0.05));
        assert!(!v.speaking());
        assert_eq!(v.push(&tone(0.5, 0.5)), vec![VadEvent::Start], "speech over the fan still starts");
    }

    #[test]
    fn a_long_monologue_is_cut() {
        let mut v = Vad::new(VadCfg { max_s: 2.0, ..Default::default() });
        v.push(&noise(0.3, 0.002));
        let ev = v.push(&tone(3.0, 0.3));
        assert!(ev.iter().any(|e| matches!(e, VadEvent::End(_))));
    }

    #[test]
    fn replies_are_cut_into_sentences_as_they_stream() {
        let mut c = Chunker::default();
        let mut got = Vec::new();
        for d in ["Sure", "! The **river** is", " long, and it flows to the sea", ", where it ends. Do you", " want more?"] {
            got.extend(c.push(d));
        }
        got.extend(c.finish());
        assert_eq!(got, vec!["Sure!", "The river is long, and it flows to the sea, where it ends.", "Do you want more?"]);
        // the first piece is cut at a comma once it is long enough: the first audio comes sooner
        let mut c = Chunker::default();
        assert_eq!(c.push("Well, the river is long and slow in the summer, so we swam"), vec!["Well, the river is long and slow in the summer,"]);
        let mut c = Chunker::default();
        assert_eq!(c.push("नमस्ते। आप कैसे हैं? "), vec!["नमस्ते।", "आप कैसे हैं?"]);
        assert!(Chunker::default().push("3.14 is pi").is_empty(), "a decimal point is no sentence end");
        let mut c = Chunker::default();
        assert_eq!(c.push(&"word ".repeat(60)).len(), 1, "a very long run without punctuation is cut at a space");
        assert_eq!(clean("```"), None);
        assert_eq!(clean("[link](http://x) and *this*").as_deref(), Some("link and this"));
    }

    fn eng(name: &str, langs: &[&str], downloaded: bool) -> Value {
        json!({"name": name, "task": "tts", "downloaded": downloaded,
               "languages": if langs.is_empty() { Value::Null } else { json!(langs.iter().map(|l| json!({"code": l})).collect::<Vec<_>>()) }})
    }

    #[test]
    fn the_fastest_engine_is_picked_for_talk() {
        let all = vec![eng("parler-tts-mini-v1", &[], true), eng("chatterbox-turbo", &[], true), eng("kokoro", &["en", "hi"], true),
                       eng("chatterbox-multilingual", &["hi", "es"], true), eng("omnivoice", &["ml", "ta", "hi", "en"], true)];
        assert_eq!(talk_engine(&all, None, None, "en").unwrap(), "kokoro");
        assert_eq!(talk_engine(&all, None, None, "hi").unwrap(), "kokoro");
        assert_eq!(talk_engine(&all, None, None, "es").unwrap(), "chatterbox-multilingual");
        assert_eq!(talk_engine(&all, None, None, "ml").unwrap(), "omnivoice");
        let clone = json!({"kind": "clone"});
        assert_eq!(talk_engine(&all, None, Some(&clone), "en").unwrap(), "chatterbox-turbo");
        // a cloned voice speaking an Indic language talks through Maya 2 Native when it is there
        let mut with = all.clone();
        with.push(eng("maya2", &["hi", "ml", "ta", "en"], true));
        assert_eq!(talk_engine(&with, None, Some(&clone), "ml").unwrap(), "maya2");
        assert_eq!(talk_engine(&with, None, Some(&clone), "hi").unwrap(), "maya2");
        assert_eq!(talk_engine(&with, None, Some(&clone), "en").unwrap(), "chatterbox-turbo");
        assert_eq!(talk_engine(&with, None, None, "hi").unwrap(), "kokoro");
        assert_eq!(talk_engine(&all, Some("parler-tts-mini-v1"), None, "en").unwrap(), "parler-tts-mini-v1");
        assert!(talk_engine(&all, Some("nope"), None, "en").is_err());
        assert!(talk_engine(&[], None, None, "en").is_err());
    }

    #[test]
    fn microphone_pcm_is_read() {
        let b = base64::engine::general_purpose::STANDARD.encode([0u8, 0x40, 0, 0xC0]);
        assert_eq!(pcm16(&b), vec![0.5, -0.5]);
    }
}
