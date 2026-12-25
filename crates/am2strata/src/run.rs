//! One request on the loaded model: prompt, pictures, sampling, generation, output parsing and stop strings.
//! Both APIs (OpenAI and Anthropic) format the events this produces.

use std::collections::HashMap;
use crate::manager::{Loaded, Manager};
use crate::media;
use serde_json::{json, Value};
use std::path::PathBuf;
use std::sync::Arc;
use strata_engine::vision::normalize_image;
use strata_engine::GenEvent;
use strata_frontend::images::{expand_images, image_items, FrameTag};
use strata_frontend::output::{Event, InklingParser, OutputParser, Reply, ReplyText};
use strata_frontend::request::forced_call;
use strata_frontend::Prepared;
use strata_protocol::{Images, Sampling};
use tokio::sync::mpsc;

/// The engine keeps a few tokens of slack at the end of the context (serve/server.py CTX_SLACK).
/// `strata --serve` refuses prompt + max_new + 8 > context: the same margin here (serve/server.py CTX_SLACK)
const CTX_SLACK: usize = 8;
/// #1053: what closes the thinking when a reply stopped inside it (reasoning_close_retry)
const REASONING_CLOSE: &str = "\n</think>\n\n";

/// REASONING_CLOSE or REASONING_WRAP_UP for a model whose thinking ends with `think_end` (PolyStrata 4ac7ea09
/// closed_with): Gemma 4 ends it with <channel|>, its answer right after; a </think> there is text inside the thought
/// and the model thinks on until max_tokens.
fn closed_with(text: &str, think_end: &str) -> String {
    if think_end == "</think>" { text.to_string() } else { text.replace("</think>\n\n", think_end) }
}
/// #728: the effort sentences the loop recovery swaps (the template's own xhigh one, and low)
const HIGH_EFFORT: &str = "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, \
                           consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.";
const LOW_EFFORT: &str = "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion \
                          without unnecessary elaboration.";
const LOOP_CHECK_EVERY: usize = 512;
const LOOP_COVERAGE: f64 = 0.25;
const LOOP_HISTORY_WORDS: usize = 30000;
const LOOP_TAIL_CHARS: usize = 2048;
const LOOP_TAIL_PERIOD: usize = 64;

/// #728: the share of the last 2,000 words inside 12-word passages seen at least three times; a tail of the last
/// 2,048 characters with a period of at most 64 reads as full coverage (#1753). Port of reasoning_repeat_coverage.
pub fn reasoning_repeat_coverage(text: &str) -> f64 {
    let lower: Vec<char> = text.to_lowercase().chars().collect();
    if lower.len() >= LOOP_TAIL_CHARS {
        let tail = &lower[lower.len() - LOOP_TAIL_CHARS..];
        if (1..=LOOP_TAIL_PERIOD).any(|p| tail[p..] == tail[..tail.len() - p]) {
            return 1.0;
        }
    }
    let mut words: Vec<String> = Vec::new();
    let mut cur = String::new();
    for c in lower {
        if c.is_alphanumeric() || c == '_' {
            cur.push(c);
            continue;
        }
        if !cur.is_empty() {
            words.push(std::mem::take(&mut cur));
        }
        if !c.is_whitespace() {
            words.push(c.to_string());
        }
    }
    if !cur.is_empty() {
        words.push(cur);
    }
    if words.len() > LOOP_HISTORY_WORDS {
        words.drain(..words.len() - LOOP_HISTORY_WORDS);
    }
    let (width, window) = (12usize, 2000usize);
    if words.len() < window {
        return 0.0;
    }
    let grams: Vec<&[String]> = words.windows(width).collect();
    let mut counts: HashMap<&[String], usize> = HashMap::new();
    for g in &grams {
        *counts.entry(*g).or_default() += 1;
    }
    let start = words.len() - window;
    let mut covered = vec![false; words.len()];
    for i in start..grams.len() {
        if counts[grams[i]] >= 3 {
            covered[i..i + width].iter_mut().for_each(|c| *c = true);
        }
    }
    covered[start..].iter().filter(|c| **c).count() as f64 / (words.len() - start) as f64
}

/// #728: the prompt's ids with the xhigh effort sentence of the first system message replaced by the low one, then
/// every token generated so far (a splice of ids: the prompt is never decoded and encoded again).
fn focused_recovery_prompt(tok: &strata_tokenizer::Tokenizer, ids: &[u32], generated: &[u32]) -> Option<Vec<u32>> {
    let end = tok.encode("<|im_end|>", true).ok().filter(|v| v.len() == 1)?[0];
    let head = &ids[..ids.iter().position(|t| *t == end)?];
    if !tok.decode(head).ok()?.starts_with("<|im_start|>system\n") {
        return None;
    }
    let (old, new) = (tok.encode(HIGH_EFFORT, false).ok()?, tok.encode(LOW_EFFORT, false).ok()?);
    let i = head.windows(old.len()).position(|w| w == old.as_slice())?;
    Some([&ids[..i], &new, &ids[i + old.len()..], generated].concat())
}
/// #606: a reply that repeats one token this many times in a row is ended there ("length"); the config's
/// "repeat_stop_tokens" sets it, 0 turns it off.
const REPEAT_STOP_TOKENS: usize = 256;

pub enum RunEvent {
    /// the prompt is being read: nothing to say yet (a keep-alive)
    Ping,
    Event(Event),
    Done(Summary),
    Error(String),
    /// MCP tool activity (the web app's `strata_mcp` chunks)
    Mcp(Value),
}

#[derive(Debug, Clone)]
pub struct Summary {
    /// "stop", "length" or "cancel"
    pub finish: String,
    pub completion_tokens: u64,
    pub reused: u64,
    pub stop_sequence: Option<String>,
    pub timings: Value,
    /// the prompt tokens as the model's provider counted them (a remote model: remote/), else None (Started's)
    pub prompt_tokens: Option<u64>,
}

/// A request refused before anything is generated: the status and the sentence.
pub struct Refusal(pub u16, pub String);

impl Refusal {
    fn bad(msg: impl Into<String>) -> Self {
        Refusal(400, msg.into())
    }
}

/// The model card's sampling ("Best Practices") for the family and thinking state (PolyStrata 0.1.45).
pub fn model_card_defaults(family: Option<&str>, thinking: bool) -> crate::settings::Defaults {
    let (t, p, pp) = match (family, thinking) {
        (Some("qwen4exp"), true) => (1.0, 0.95, None),
        (Some("qwen4exp"), false) => (0.7, 0.8, Some(1.5)),
        (Some("qwen35moe"), true) => (1.0, 0.95, Some(1.5)),
        (Some("qwen35moe"), false) => (0.7, 0.8, Some(1.5)),
        _ => return Default::default(),
    };
    let mut d = crate::settings::Defaults::new();
    d.insert("temperature".into(), json!(t));
    d.insert("top_p".into(), json!(p));
    d.insert("top_k".into(), json!(20));
    if let Some(pp) = pp {
        d.insert("presence_penalty".into(), json!(pp));
    }
    d
}

/// The request's sampling over the defaults (model card, config, shared settings), key by key: a field the request
/// sets wins (an explicit temperature 0 stays greedy), a field set to null falls back to the default.
pub fn sampling_of(req: &Value, defaults: &crate::settings::Defaults) -> Sampling {
    let get = |k: &str| req.get(k).filter(|v| !v.is_null()).or_else(|| defaults.get(k)).filter(|v| !v.is_null());
    let f = |k: &str| get(k).and_then(Value::as_f64);
    let i = |k: &str| get(k).and_then(|v| v.as_i64().or_else(|| v.as_f64().filter(|x| x.fract() == 0.0).map(|x| x as i64)));
    Sampling {
        temperature: f("temperature"),
        top_p: f("top_p"),
        top_k: i("top_k"),
        min_p: f("min_p"),
        repetition_penalty: f("repetition_penalty"),
        frequency_penalty: f("frequency_penalty"),
        presence_penalty: f("presence_penalty"),
        penalty_last_n: i("penalty_last_n"),
        seed: i("seed"),
    }
}

/// The request's stop strings: OpenAI's `stop` (a string or up to 4) or Anthropic's `stop_sequences`.
pub fn stop_strings(req: &Value) -> Result<Vec<String>, Refusal> {
    let v = req.get("stop").filter(|v| !v.is_null()).or_else(|| req.get("stop_sequences").filter(|v| !v.is_null()));
    let list = match v {
        None => return Ok(Vec::new()),
        Some(Value::String(s)) => vec![s.clone()],
        Some(Value::Array(a)) if a.iter().all(Value::is_string) => a.iter().map(|s| s.as_str().unwrap().to_string()).collect(),
        Some(_) => return Err(Refusal::bad("stop must be a string or a list of strings")),
    };
    if req.get("stop").is_some_and(|v| !v.is_null()) && list.len() > 4 {
        return Err(Refusal::bad("stop takes at most 4 strings"));
    }
    Ok(list.into_iter().filter(|s| !s.is_empty()).collect())
}

/// Cuts the answer text at the first stop string, holding back what could be the start of one.
struct StopCutter {
    stops: Vec<String>,
    held: String,
    hit: Option<String>,
}

impl StopCutter {
    fn push(&mut self, text: &str) -> String {
        if self.stops.is_empty() {
            return text.to_string();
        }
        self.held.push_str(text);
        if let Some((at, s)) = self.stops.iter().filter_map(|s| self.held.find(s.as_str()).map(|i| (i, s))).min_by_key(|(i, _)| *i) {
            let out = self.held[..at].to_string();
            self.hit = Some(s.clone());
            self.held.clear();
            return out;
        }
        let keep = self.stops.iter().map(|s| {
            (1..s.len().min(self.held.len() + 1)).rev().find(|&n| {
                self.held.is_char_boundary(self.held.len() - n) && s.starts_with(&self.held[self.held.len() - n..])
            }).unwrap_or(0)
        }).max().unwrap_or(0);
        let cut = self.held.len() - keep;
        let out = self.held[..cut].to_string();
        self.held.drain(..cut);
        out
    }

    fn finish(&mut self) -> String {
        std::mem::take(&mut self.held)
    }
}

fn timings(d: &strata_protocol::Done) -> Value {
    let per_s = |n: u64, ms: f64| if ms > 0.0 { n as f64 * 1000.0 / ms } else { 0.0 };
    let read = d.prompt_read.unwrap_or(d.prompt_tokens.saturating_sub(d.reused.unwrap_or(0)));
    json!({
        "cache_n": d.reused.unwrap_or(0), "prompt_n": read, "prompt_ms": d.prompt_ms,
        "prompt_per_second": per_s(read, d.prompt_ms), "predicted_n": d.generated, "predicted_ms": d.decode_ms,
        "predicted_per_second": per_s(d.generated, d.decode_ms),
        "draft_n": d.drafts_offered, "draft_n_accepted": d.drafts_accepted,
    })
}

pub struct Started {
    pub events: mpsc::Receiver<RunEvent>,
    pub prompt_tokens: usize,
    pub model: String,
}

/// What a request asks beyond its messages.
#[derive(Default, Clone)]
pub struct RunOpts {
    /// report tool calls while they are being written
    pub stream_tools: bool,
    /// the most tokens to think (Anthropic's budget_tokens, or reasoning_budget_tokens)
    pub budget: Option<u64>,
    /// the request's tool_choice, in either API's shape
    pub tool_choice: Option<Value>,
    /// memory for this request (it opted in): its scope; the store is the manager's
    pub memory: Option<String>,
    /// the GPU's turn when the caller already waited for it (a stream that told its client its place)
    pub pass: Arc<std::sync::Mutex<Option<crate::queue::Pass>>>,
    /// the media tools (generate_image, generate_video, speak) for a request that opted in: the capability check
    /// they were offered by
    pub media: Option<Value>,
    /// a streaming API client (not the web app, whose job cards follow the jobs): after the answer the stream stays open
    /// while this answer's media jobs run, a line for each clip or part cleared and the file's link at the end
    /// (`"strata_media_wait": false` turns it off)
    pub media_wait: bool,
    /// the request came from this server's own web app (its page), not an API client: the Browser tab follows its
    /// browser session live; an API client gets each step's result and screenshot in the answer
    pub from_web: bool,
}

/// The answer's media jobs, followed to the end in the stream: a line for each stage cleared, then each file's link.
/// false when the client went away.
async fn report_media(jobs: &crate::media_jobs::Jobs, ids: &[String], tx: &tokio::sync::mpsc::Sender<RunEvent>) -> bool {
    let say = |t: String| RunEvent::Event(Event::Content(t));
    if tx.send(say("\n\n".into())).await.is_err() {
        return false;
    }
    for id in ids {
        let (mut logged, mut said_wait, t0) = (0usize, false, std::time::Instant::now());
        loop {
            let Some(v) = jobs.status(id) else { break };
            let what = v["kind"].as_str().unwrap_or("media").to_string();
            let mut lines = Vec::new();
            match v["state"].as_str().unwrap_or("") {
                "done" => {
                    lines.push(format!("✓ {what} {id} is ready: {}\n", v["url"].as_str().unwrap_or("")));
                }
                "error" => lines.push(format!("✗ {what} {id} failed: {}\n", v["error"].as_str().unwrap_or("unknown"))),
                "queued" if !said_wait => {
                    said_wait = true;
                    lines.push(format!("… {what} {id} is waiting its turn\n"));
                }
                "running" => {
                    let log = v["log"].as_array().cloned().unwrap_or_default();
                    for l in log.iter().skip(logged) {
                        lines.push(format!("· {what} {id}: {}\n", l.as_str().unwrap_or("")));
                    }
                    logged = log.len();
                    if logged == 0 && !said_wait {
                        said_wait = true;
                        lines.push(format!("… {what} {id} is being made\n"));
                    }
                }
                _ => {}
            }
            for l in lines {
                if tx.send(say(l)).await.is_err() {
                    return false;
                }
            }
            if matches!(v["state"].as_str(), Some("done" | "error")) || t0.elapsed() > std::time::Duration::from_secs(3 * 3600) {
                break;
            }
            tokio::select! {
                _ = tokio::time::sleep(std::time::Duration::from_secs(3)) => {}
                _ = tx.closed() => return false,
            }
        }
    }
    true
}

/// What the memory adds to a request before its prompt is built: the <memory> block (matching facts and archived turns),
/// and - when the conversation does not fit the context - its oldest turns moved to the archive. Returns the number of
/// turns moved.
fn with_memory(mgr: &Manager, loaded: &Loaded, prep: &mut Prepared, scope: &str, asked: Option<usize>) -> Result<usize, Refusal> {
    let mem = &mgr.memory;
    let settings = mem.settings.read().unwrap().clone();
    let conv = crate::memory::conversation_id(&prep.messages);
    let query = prep.messages.iter().rev().find(|m| m["role"] == "user").map(|m| crate::memory::content_text(&m["content"])).unwrap_or_default();
    let ctx = loaded.max_context;
    // the answer needs room: what was asked, else a quarter of the context (at most 4096)
    let want = asked.unwrap_or((ctx / 4).min(4096));
    let mut moved = 0usize;
    loop {
        let mut trial = prep.clone();
        if let Some(b) = mem.block(&query, scope, conv.as_deref()) {
            // after the system prompt, so its prefix (and KV) stays the same
            let at = trial.messages.iter().take_while(|m| m["role"] == "system").count();
            trial.messages.insert(at, json!({"role": "system", "content": b}));
        }
        let fits = !settings.extend_context || match loaded.prompts.build(&trial) {
            Ok(p) => p.ids.len() + CTX_SLACK + want <= ctx,
            Err(_) => true, // the real build reports it
        };
        // the oldest turn that may go: not the system prompt, never the last user turn
        let first = trial.messages.iter().position(|m| m["role"] != "system");
        let last_user = prep.messages.iter().rposition(|m| m["role"] == "user");
        let start = prep.messages.iter().position(|m| m["role"] != "system");
        if fits || conv.is_none() || start.is_none() || start >= last_user || first.is_none() {
            *prep = trial;
            return Ok(moved);
        }
        // move one turn (with the tool results that answer it) to the archive
        let i = start.unwrap();
        let mut end = i + 1;
        while end < prep.messages.len() && prep.messages[end]["role"] == "tool" {
            end += 1;
        }
        let gone: Vec<Value> = prep.messages.drain(i..end).collect();
        mem.archive(conv.as_deref().unwrap(), &gone).map_err(|e| Refusal(500, format!("memory archive: {e}")))?;
        moved += gone.len();
    }
}

/// From this max_tokens on, thinking without a budget is closed early enough to leave the answer room (0.1.45).
const ANSWER_ROOM_MIN_CAP: usize = 1024;
/// The tokens kept for the answer when a thinking budget is cut down to fit max_tokens (#984).
const ANSWER_RESERVE_MIN: usize = 512;
/// What closes the thinking at its budget (#123): the model's own end-of-thinking tag after a short sentence.
const REASONING_WRAP_UP: &str = "\n\nI have thought about this long enough; time to give my answer.\n</think>\n\n";

/// The thinking budget for this request: its own, cut to leave the answer room, or (without one, from
/// ANSWER_ROOM_MIN_CAP) three quarters of max_tokens at most.
/// `by_context`: max_new is all the context had left (no max_tokens, or fit_max_tokens), so the reply was cut by the
/// context, not by a small cap the client chose, and gets the answer room however short it is (serve/server.py,
/// issue 16: Flint in an agent had 416 tokens left in a full 32K context, thought through all of them, no answer).
pub fn thinking_budget(asked: Option<u64>, max_new: usize, answer_room: bool, by_context: bool) -> Option<usize> {
    let reserve = (max_new / 4).max(ANSWER_RESERVE_MIN).min(max_new / 2);
    let mut budget = asked.filter(|b| *b > 0).map(|b| b as usize);
    if budget.is_none() && answer_room && max_new > 0 && (max_new >= ANSWER_ROOM_MIN_CAP || by_context) {
        budget = Some(max_new - reserve);
    }
    budget.map(|b| if b > max_new - reserve { (max_new - reserve).max(1) } else { b })
}

/// Start a request. `prep`: the normalized messages, tools and template kwargs; `req`: the raw request (sampling,
/// max tokens, stop strings).
// (the emit! macro also runs after the last check of `answered`)
#[allow(unused_assignments)]
pub async fn start(mgr: Arc<Manager>, loaded: Arc<Loaded>, prep: Prepared, req: Value, opts: RunOpts)
    -> Result<Started, Refusal> {
    let stops = stop_strings(&req)?;
    // one request on the GPU at a time, in the queue's order (a turn the caller already holds is used as it is)
    let given = opts.pass.lock().unwrap().take();
    let turn = match given {
        Some(p) => p,
        None => {
            let label = format!("{} chat", loaded.entry.id);
            let p = mgr.take_turn(&loaded.entry.id, &label, |_| {});
            p.await.map_err(|t| Refusal(503, t.to_string()))?
        }
    };
    // the model may have been stopped while this waited (a media job, a switch): loaded again for this turn
    let loaded = match mgr.current().await {
        Some(l) if Arc::ptr_eq(&l, &loaded) => loaded,
        _ => mgr.load_locked(&loaded.entry.id.clone()).await.map_err(|e| Refusal(503, format!("{e:#}")))?,
    };
    let mut prep = prep;
    // #25: preserve_thinking is the config's default; a request's chat_template_kwargs can still turn it off
    let preserve = loaded.preserve_thinking() && prep.kwargs.get("preserve_thinking") != Some(&Value::Bool(false));
    if preserve {
        prep.kwargs.entry("preserve_thinking").or_insert(Value::Bool(true));
        loaded.restore_reasoning(&mut prep.messages);
    }
    if let Some(scope) = &opts.memory {
        let asked = req.get("max_tokens").or_else(|| req.get("max_completion_tokens")).and_then(Value::as_u64).map(|n| n as usize);
        let moved = with_memory(&mgr, &loaded, &mut prep, scope, asked)?;
        if moved > 0 {
            tracing::info!(model = %loaded.entry.id, "memory: {moved} older message(s) moved to the conversation's archive to fit the context");
        }
    }
    // an uncensored (abliterated) model: the minor-safety check reads the request first, and the reply as it is written
    let mut guard = if crate::minor_safety::applies(&loaded.entry.id, &loaded.entry.cfg) {
        if let Some(why) = crate::minor_safety::check(&crate::minor_safety::request_text(&prep.messages)) {
            tracing::warn!(model = %loaded.entry.id, "minor-safety check: the request was refused ({why})");
            return Err(Refusal::bad(crate::minor_safety::REFUSAL));
        }
        Some(crate::minor_safety::Watch::new(&crate::minor_safety::last_user_text(&prep.messages)))
    } else {
        None
    };
    let mut prompt = loaded.prompts.build(&prep).map_err(|e| Refusal::bad(e.0))?;
    let mut ids = prompt.ids.clone();
    let mut items = image_items(&prep.messages);
    let mut images = None;
    let mut temp: Option<PathBuf> = None;
    let mut frames = FrameProgress::default();
    let mut stream: Option<FrameStream> = None;
    if !items.is_empty() {
        let (Some(vision), Some(pad)) = (&loaded.vision, loaded.pad) else {
            return Err(Refusal::bad(format!("{} was started without its image encoder, so it cannot read images", loaded.entry.id)));
        };
        // first the pictures that are not video frames, and each video's first frame: its token count is every frame's
        // (one decoder, one size). The other frames are encoded while the engine reads the prompt, when it can.
        let mut encoded: HashMap<String, (PathBuf, usize)> = HashMap::new();
        let mut seen_video = std::collections::HashSet::new();
        for (src, tag) in &items {
            if tag.is_some_and(|t| !seen_video.insert(t.video)) || encoded.contains_key(src) {
                continue;
            }
            let keep: Vec<PathBuf> = encoded.values().map(|(p, _)| p.clone()).collect();
            encoded.insert(src.clone(), encode_source(vision, src, &keep).await?);
        }
        let per_video: HashMap<usize, usize> = items.iter().filter_map(|(src, tag)| Some((tag.as_ref()?.video, encoded.get(src)?.1)))
            .fold(HashMap::new(), |mut m, (v, n)| { m.entry(v).or_insert(n); m });
        let count_of = |src: &str, tag: &Option<FrameTag>| tag.map(|t| per_video[&t.video]).unwrap_or_else(|| encoded[src].1);
        // the token budget: the frames (each its rows and its timestamp) and the text, with room for the answer. Too
        // many: each video thinned evenly (a lower rate) until they fit, unless the request says "video_fit": "error"
        let asked_room = req.get("max_tokens").or_else(|| req.get("max_completion_tokens")).and_then(Value::as_u64).map(|n| n as usize);
        let reserve = asked_room.unwrap_or(VIDEO_ANSWER_ROOM.min(loaded.max_context / 4));
        let thin_ok = req.get("video_fit").and_then(Value::as_str) != Some("error");
        for round in 0.. {
            let counts: Vec<usize> = items.iter().map(|(s, t)| count_of(s, t)).collect();
            ids = expand_images(&prompt.ids, pad, loaded.vision_start, &loaded.pad_literal, &counts).map_err(Refusal::bad)?;
            let need = ids.len() + CTX_SLACK + reserve;
            let ctx = loaded.max_context;
            let mut have: Vec<(usize, usize)> = per_video.keys().map(|&v| (v, items.iter().filter(|(_, t)| t.is_some_and(|t| t.video == v)).count())).collect();
            have.sort();
            if need <= ctx || have.is_empty() {
                break;
            }
            let frames_now: usize = have.iter().map(|h| h.1).sum();
            let why = format!("the video's {frames_now} frames ({} tokens each, with its timestamp) and the text make a prompt of {} tokens; \
                               with {reserve} for the answer that is over the context of {ctx}",
                              have.iter().map(|(v, _)| (per_video[v] + FRAME_TEXT_TOKENS).to_string()).collect::<Vec<_>>().join("/"), ids.len());
            if !thin_ok || round >= 8 || have.iter().all(|h| h.1 <= 1) {
                return Err(Refusal::bad(format!("{why}. Send a lower video_fps, video_max_frames or video_width, a shorter clip, or a \
                                                 smaller max_tokens{}", if thin_ok { "" } else { " (or leave out \"video_fit\": \"error\" to thin the frames)" })));
            }
            // drop frames from the video with the most, one at a time, until the estimate fits
            let mut over = need - ctx;
            while over > 0 && have.iter().any(|h| h.1 > 1) {
                let i = (0..have.len()).max_by_key(|&i| (have[i].1, std::cmp::Reverse(i))).unwrap();
                have[i].1 -= 1;
                over = over.saturating_sub(per_video[&have[i].0] + FRAME_TEXT_TOKENS);
            }
            for (v, k) in &have {
                let had = media::thin_video(&mut prep.messages, *v, *k);
                if had > *k {
                    tracing::info!(model = %loaded.entry.id, "video {v}: {had} frames thinned to {k} to fit the context");
                }
            }
            prompt = loaded.prompts.build(&prep).map_err(|e| Refusal::bad(e.0))?;
            items = image_items(&prep.messages);
        }
        frames.total = items.iter().filter(|(_, t)| t.is_some()).count();
        frames.ends = frame_ends(&ids, pad, &items);
        let counts: Vec<usize> = items.iter().map(|(s, t)| count_of(s, t)).collect();
        let streams = loaded.engine.info.iter().any(|l| l.split_whitespace().any(|w| w == "geni_stream=1"));
        let pending = items.iter().any(|(s, _)| !encoded.contains_key(s));
        if streams && pending {
            // the engine reads the rows as they are written: the frames are encoded one by one while it reads the
            // prompt before them, so its attention cache grows frame by frame
            let path = vision.combine(&[]).map_err(|e| Refusal(500, e.to_string()))?;
            stream = Some(FrameStream::start(loaded.clone(), path.clone(), items.clone(), counts, encoded, frames.encoded.clone()));
            images = Some(Images { embeddings: path.display().to_string(), pad, keys: Vec::new(), stream: true });
            temp = Some(path);
        } else {
            let mut files: Vec<PathBuf> = Vec::new();
            for (k, (src, tag)) in items.iter().enumerate() {
                let (file, n) = match encoded.get(src) {
                    Some(e) => e.clone(),
                    None => {
                        let e = encode_source(vision, src, &files).await?;
                        encoded.insert(src.clone(), e.clone());
                        e
                    }
                };
                if n != counts[k] {
                    return Err(Refusal::bad(format!("a frame of the video gave {n} image tokens where its first gave {}", counts[k])));
                }
                if tag.is_some() {
                    frames.encoded.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                files.push(file);
            }
            let combined = vision.combine(&files).map_err(|e| Refusal(500, e.to_string()))?;
            let keys = files.iter().map(|p| p.file_stem().and_then(|s| s.to_str()).unwrap_or("").chars().take(16).collect()).collect();
            images = Some(Images { embeddings: combined.display().to_string(), pad, keys, stream: false });
            temp = Some(combined);
        }
    }
    let ctx = loaded.max_context;
    let room = ctx.saturating_sub(CTX_SLACK + ids.len());
    let asked = req.get("max_tokens").or_else(|| req.get("max_completion_tokens")).and_then(Value::as_i64).filter(|n| *n > 0);
    let max_new = match asked {
        None if room >= 1 => room,
        Some(n) if (n as usize) <= room => n as usize,
        Some(_) if loaded.entry.cfg.fit_max_tokens && room >= 1 => room,
        _ => {
            if let Some(t) = &temp {
                let _ = std::fs::remove_file(t);
            }
            return Err(Refusal::bad(match asked {
                Some(n) => format!("request exceeds the context window: prompt ({} tokens) + max tokens ({n}) exceeds the \
                                    context ({ctx}); requests are never truncated. Send a smaller max_tokens (at most {room} here)",
                                   ids.len()),
                None => format!("request exceeds the context window: prompt ({} tokens) leaves no room to answer in the \
                                 context ({ctx}); requests are never truncated", ids.len()),
            }));
        }
    };

    let thinking = prep.kwargs.get("enable_thinking") != Some(&Value::Bool(false));
    let defaults = loaded.defaults(thinking);
    let sampling = sampling_of(&req, &defaults);
    let answer_room = loaded.entry.cfg.rest.get("answer_room") != Some(&Value::Bool(false));
    let asked_budget = opts.budget.or_else(|| {
        req.get("reasoning_budget_tokens")
            .or_else(|| defaults.get("reasoning_budget_tokens"))
            .or_else(|| loaded.entry.cfg.rest.get("reasoning_budget_tokens"))
            .and_then(Value::as_u64)
    });
    let by_context = ctx > 0 && max_new >= room;
    let mut budget = if thinking { thinking_budget(asked_budget, max_new, answer_room, by_context) } else { None };
    let mut force = forced_call(opts.tool_choice.as_ref(), prep.tools.as_deref());
    // how the model writes its parts: Inkling marks them by special tokens, so the parser is fed the token ids and
    // reads them; every other format writes text tags, so each token's decoded text is fed to the shared OutputParser.
    let tok = loaded.tok.clone();
    let dec = move |id: u32| tok.token_bytes(id).unwrap_or_default();
    let mut parser: Box<dyn Reply> = if loaded.call_format == strata_frontend::formats::CallFormat::Inkling {
        Box::new(InklingParser::new(dec))
    } else if loaded.call_format == strata_frontend::formats::CallFormat::Gemma {
        let opened = !loaded.think_open_ids.is_empty() && ids.ends_with(&loaded.think_open_ids);
        Box::new(ReplyText::new(OutputParser::with_format(thinking, prep.tools.as_deref(), opts.stream_tools, loaded.call_format, opened), Arc::new(dec)))
    } else if loaded.call_format == strata_frontend::formats::CallFormat::Glm {
        // GLM's template opens <think> in the prompt; Flint writes it itself, which the parser takes as the opening
        let opened = prompt.opens_reasoning || (!loaded.think_open_ids.is_empty() && ids.ends_with(&loaded.think_open_ids));
        Box::new(ReplyText::new(OutputParser::with_format(opened, prep.tools.as_deref(), opts.stream_tools, loaded.call_format, opened), Arc::new(dec)))
    } else {
        Box::new(ReplyText::new(OutputParser::with_format(prompt.opens_reasoning, prep.tools.as_deref(), opts.stream_tools, loaded.call_format, false), Arc::new(dec)))
    };
    // the config's "tool_call_recovery" (Kolibri 1): a declared tool's call written as JSON inside <tool_call>
    parser.set_recover(loaded.entry.cfg.rest.get("tool_call_recovery") != Some(&Value::Bool(false)));
    let repeat_stop = loaded.entry.cfg.rest.get("repeat_stop_tokens").and_then(Value::as_u64).unwrap_or(REPEAT_STOP_TOKENS as u64) as usize;
    let mut opening = Vec::new();
    if let (Some(f), false) = (&force, thinking) {
        // without thinking the prompt ends with the forced opening, read as if the model had written it
        let opening_ids = loaded.tok.encode(f, true).map_err(|e| Refusal(500, e.to_string()))?;
        ids.extend(opening_ids.clone());
        for id in opening_ids {
            opening.extend(parser.feed(id));
        }
        force = None;
    }
    let turn_at = strata_protocol::turn_at(&ids, &loaded.turn_ids);
    let prompt_tokens = ids.len();
    let mut record = mgr.monitor.begin(&loaded.entry.id, prompt_tokens, max_new);
    if frames.total > 0 {
        record.frames(frames.encoded.load(std::sync::atomic::Ordering::Relaxed), 0, frames.total);
    }
    let (tx, events) = mpsc::channel(256);
    let model = loaded.entry.id.clone();
    let lc = loaded.clone();
    let mgr_task = mgr.clone();
    tokio::spawn(async move {
        let _turn = turn; // held until this request ends
        let mut stream = stream; // the frames still being encoded: stopped and removed when the request ends
        // a prompt snapshot on the SSD that gives more of this prompt than the engine holds is read back first
        mgr_task.snapshots.before(&lc, &ids, images.is_some()).await;
        let mut cut = StopCutter { stops, held: String::new(), hit: None };
        let mut prompt_ids = ids;
        let (mut n, mut thought) = (0usize, 0usize);
        let (mut run_tok, mut run_len): (Option<u32>, usize) = (None, 0);
        let mut sampling = sampling;
        let orig_ids = prompt_ids.clone();
        let mut generated: Vec<u32> = Vec::new(); // every token of the reply so far, the wrap-ups included
        let (mut reasoning_text, mut answer_text, mut answered) = (String::new(), String::new(), false);
        let (mut next_loop_check, mut recovered, mut close_retried) = (LOOP_CHECK_EVERY, false, false);
        let loop_recovery = lc.loop_recovery();
        let close_retry = lc.reasoning_close_retry();
        let has_images = images.is_some();
        let mut tail = String::new(); // the last characters written (the newlines before a forced call)
        let mut last_done: Option<strata_protocol::Done> = None;
        // events through the stop strings to the client; false when the client has gone
        macro_rules! emit {
            ($evs:expr) => {{
                let mut alive = true;
                for e in $evs {
                    let out = match e {
                        Event::Content(t) if cut.hit.is_none() => {
                            let t = cut.push(&t);
                            if t.is_empty() { continue; }
                            Event::Content(t)
                        }
                        Event::Content(_) => continue,
                        other => other,
                    };
                    if let Event::Content(t) | Event::Reasoning(t) = &out {
                        if guard.as_mut().is_some_and(|g| g.push(t)) {
                            // the minor-safety check: this piece is not sent, and the reply ends here (the engine is
                            // told to STOP when the caller returns)
                            tracing::warn!(model = %lc.entry.id, "minor-safety check: the reply was stopped");
                            let _ = tx.send(RunEvent::Error(crate::minor_safety::REFUSAL.to_string())).await;
                            alive = false;
                            break;
                        }
                        tail = format!("{tail}{t}").chars().rev().take(2).collect::<Vec<_>>().into_iter().rev().collect();
                    }
                    match &out {
                        Event::Reasoning(t) => reasoning_text.push_str(t),
                        Event::Content(t) => {
                            answer_text.push_str(t);
                            answered = true;
                        }
                        Event::ToolStart { .. } | Event::ToolCall(_) => answered = true,
                        _ => {}
                    }
                    if tx.send(RunEvent::Event(out)).await.is_err() { alive = false; break; }
                }
                alive
            }};
        }
        if !emit!(opening) {
            return;
        }
        let summary = loop {
            let left = max_new.saturating_sub(n);
            let mut rx = lc.engine.generate(left as u32, sampling.clone(), turn_at, prompt_ids.clone(), images.clone()).await;
            let (mut seg, mut wrap, mut opens) = (Vec::new(), false, false);
            let (mut stopped, mut repeated, mut looped) = (false, false, false);
            let mut recover_prompt: Option<Vec<u32>> = None;
            let mut ended: Option<strata_protocol::Done> = None;
            loop {
                // a frame the encoder could not read ends the request (dropping rx tells the engine to STOP)
                let ev = tokio::select! {
                    biased;
                    e = stream_error(&mut stream) => {
                        record.fail();
                        let _ = tx.send(RunEvent::Error(e)).await;
                        return;
                    }
                    ev = rx.recv() => ev,
                };
                let Some(ev) = ev else { break };
                match ev {
                    Ok(GenEvent::Token(_)) if stopped => break, // the engine went on past its stop token: STOP it
                    Ok(GenEvent::Token(t)) => {
                        n += 1;
                        record.token(parser.in_reasoning());
                        if lc.stop_ids.contains(&t) {
                            // the end of the turn (<|im_end|>), not text
                            if force.is_some() && parser.holds_think_end() {
                                opens = true; // the held </think> was the end: the call opens there
                                break;
                            }
                            // its DONE (the timings, the reused prefix) normally follows at once
                            stopped = true;
                            continue;
                        }
                        run_len = if Some(t) == run_tok { run_len + 1 } else { 1 };
                        run_tok = Some(t);
                        if repeat_stop > 0 && run_len >= repeat_stop {
                            repeated = true; // #606: a model in a loop, not an answer: end it here
                            break;
                        }
                        seg.push(t);
                        generated.push(t);
                        let evs = parser.feed(t);
                        let writes_call = evs.iter().any(|e| matches!(e, Event::ToolStart { .. } | Event::ToolCall(_)));
                        if !emit!(evs) {
                            return; // the client left: dropping rx makes the engine STOP
                        }
                        if cut.hit.is_some() {
                            break;
                        }
                        if let Some(recover) = loop_recovery {
                            if !recovered && parser.in_reasoning() && n >= next_loop_check && parser.is_clean() && !parser.has_pending() {
                                next_loop_check = n + LOOP_CHECK_EVERY;
                                let cov = reasoning_repeat_coverage(&reasoning_text);
                                if cov >= LOOP_COVERAGE {
                                    if !recover {
                                        tracing::warn!("the thinking repeated the same passages (coverage={cov:.3}) at {n} tokens: \
                                                        ended as \"length\" (reasoning_loop_recovery: \"stop\")");
                                        looped = true;
                                        break;
                                    }
                                    if !has_images {
                                        recover_prompt = focused_recovery_prompt(&lc.tok, &orig_ids, &generated);
                                        if recover_prompt.is_some() {
                                            tracing::warn!("repeated reasoning detected at {n} tokens (coverage={cov:.3}); resuming \
                                                            the same output with the low-effort instruction");
                                            break;
                                        }
                                    }
                                }
                            }
                        }
                        if let Some(b) = budget {
                            if parser.in_reasoning() {
                                thought += 1;
                                if thought >= b && parser.is_clean() && !parser.has_pending() {
                                    wrap = true;
                                    break;
                                }
                            }
                        }
                        if force.is_some() {
                            if writes_call {
                                force = None; // the model is writing a call of its own
                            } else if parser.at_clean_content() && !parser.has_pending() {
                                opens = true;
                                break;
                            }
                        }
                    }
                    Ok(GenEvent::Progress { done, total }) => {
                        record.progress(done, total);
                        if frames.total > 0 {
                            record.frames(frames.encoded.load(std::sync::atomic::Ordering::Relaxed), frames.read(done as usize), frames.total);
                        }
                        if tx.send(RunEvent::Ping).await.is_err() {
                            return;
                        }
                    }
                    Ok(GenEvent::Done(d)) => {
                        ended = Some(d);
                        break;
                    }
                    Err(e) => {
                        record.fail();
                        let _ = tx.send(RunEvent::Error(e.to_string())).await;
                        return;
                    }
                }
            }
            drop(rx); // a pass ended early: the engine is told to STOP and drained before the next one
            if let Some(d) = &ended {
                last_done = Some(d.clone());
                // what the engine holds now: this pass's prompt and its reply (none with pictures: not saved)
                *lc.held.lock().unwrap() = if has_images { Vec::new() } else { prompt_ids.iter().chain(seg.iter()).copied().collect() };
            }
            if let Some(p) = recover_prompt.take().filter(|_| n < max_new) {
                // #728: once, from the same output with the low-effort sentence; only temperature and presence penalty
                // are raised (to at least 1.0 and 1.5)
                recovered = true;
                sampling.temperature = Some(sampling.temperature.unwrap_or(0.0).max(1.0));
                sampling.presence_penalty = Some(sampling.presence_penalty.unwrap_or(0.0).max(1.5));
                prompt_ids = p;
                continue;
            }
            if cut.hit.is_some() {
                let mut evs = parser.finish(Some("stop"));
                evs.retain(|e| !matches!(e, Event::Content(_)));
                let _ = emit!(evs);
                break ("stop", cut.hit.clone());
            }
            let natural = !repeated && !looped && (stopped || ended.as_ref().is_none_or(|d| d.finish == "stop"));
            if close_retry && thinking && natural && !close_retried && !answered && !wrap && !opens
                && parser.in_reasoning() && !parser.holds_think_end()
            {
                // #1053: the model wrote its reasoning and stopped before </think>: close it once and let it answer
                close_retried = true;
                let extra = lc.tok.encode(&closed_with(REASONING_CLOSE, parser.think_end()), true).unwrap_or_default();
                if max_new.saturating_sub(n + extra.len()) >= 1 {
                    tracing::info!("the reply ended inside its thinking with no answer: closing the thinking once and continuing");
                    for t in &extra {
                        n += 1;
                        generated.push(*t);
                        let evs = parser.feed(*t);
                        if !emit!(evs) {
                            return;
                        }
                    }
                    prompt_ids.extend(seg);
                    prompt_ids.extend(extra);
                    continue;
                }
            }
            if !(wrap || opens) {
                let finish = match ended.as_ref().map(|d| d.finish.as_str()) {
                    _ if repeated || looped => "length",
                    _ if stopped => "stop",
                    Some("length") => "length",
                    Some("cancel") => "cancel",
                    _ => "stop",
                };
                if !emit!(parser.finish(Some(finish))) {
                    return;
                }
                if cut.hit.is_none() {
                    let rest = cut.finish();
                    if !rest.is_empty() {
                        let _ = tx.send(RunEvent::Event(Event::Content(rest))).await;
                    }
                }
                break (if cut.hit.is_some() { "stop" } else { finish }, cut.hit.clone());
            }
            // the thinking reached its budget, or a forced call opens: write the wrap-up / the call's opening and go on
            // from the prefix the engine already holds
            let text = if wrap {
                budget = None;
                format!("{}{}", closed_with(REASONING_WRAP_UP, parser.think_end()), force.take().unwrap_or_default())
            } else {
                let have = tail.len() - tail.trim_end_matches('\n').len();
                format!("{}{}", "\n".repeat(2usize.saturating_sub(have)), force.take().unwrap_or_default())
            };
            let extra = lc.tok.encode(&text, true).unwrap_or_default();
            if max_new < n + extra.len() + 1 {
                if !emit!(parser.finish(Some("length"))) {
                    return;
                }
                break ("length", None);
            }
            for t in &extra {
                n += 1;
                generated.push(*t);
                let evs = parser.feed(*t);
                if !emit!(evs) {
                    return;
                }
            }
            prompt_ids.extend(seg);
            prompt_ids.extend(extra);
        };
        let (finish, stop) = summary;
        if !parser.notes().is_empty() || parser.stray_think() > 0 {
            let mut what: Vec<String> = parser.notes().to_vec();
            what.sort();
            what.dedup();
            tracing::info!("output repaired: {} tool argument(s) ({}), {} extra closing think tag(s) dropped",
                           parser.notes().len(), what.join("; "), parser.stray_think());
            record.parser_repairs(parser.notes().len(), parser.stray_think());
        }
        if preserve {
            lc.remember_reasoning(&answer_text, &reasoning_text);
        }
        let t = last_done.as_ref().map(timings).unwrap_or(Value::Null);
        record.finish(finish, n as u64, last_done.as_ref(), t.clone());
        let _ = tx
            .send(RunEvent::Done(Summary {
                finish: finish.to_string(),
                completion_tokens: n as u64,
                reused: last_done.as_ref().and_then(|d| d.reused).unwrap_or(0),
                stop_sequence: stop,
                timings: t,
                prompt_tokens: None,
            }))
            .await;
        if let Some(t) = temp {
            let _ = std::fs::remove_file(t);
        }
        // a long prompt (an agent's system prompt and tools) goes to the SSD once, after the answer, still in this turn
        if !has_images {
            mgr_task.snapshots.after(&lc, orig_ids.len()).await;
        }
    });
    Ok(Started { events, prompt_tokens, model })
}

/// The answer's room a video's frames leave without max_tokens (thinned to fit; at most a quarter of the context).
const VIDEO_ANSWER_ROOM: usize = 2048;
/// About what a frame costs besides its rows: its timestamp text and the template's picture markers.
const FRAME_TEXT_TOKENS: usize = 8;

/// One picture's source, read and encoded -> (its rows' file, its tokens).
async fn encode_source(vision: &strata_engine::Vision, src: &str, keep: &[PathBuf]) -> Result<(PathBuf, usize), Refusal> {
    let data = media::load_source(src).await.map_err(|e| Refusal::bad(e.to_string()))?;
    let data = normalize_image(&data).map_err(|e| Refusal::bad(e.to_string()))?;
    vision.encode(&data, keep).await.map_err(|e| Refusal::bad(e.to_string()))
}

/// A request's video frames: how many, how many encoded, and where each one's rows end in the prompt (so the engine's
/// prompt progress says how many it has read).
#[derive(Default)]
struct FrameProgress {
    total: usize,
    encoded: Arc<std::sync::atomic::AtomicUsize>,
    ends: Vec<usize>,
}

impl FrameProgress {
    fn read(&self, done: usize) -> usize {
        self.ends.iter().filter(|&&e| e <= done).count()
    }
}

/// The end (one past the last row) in `ids` of each video frame's run of pads; empty when the runs and the pictures do
/// not pair up (two pictures with nothing between them).
fn frame_ends(ids: &[u32], pad: u32, items: &[(String, Option<FrameTag>)]) -> Vec<usize> {
    let ends: Vec<usize> = (0..ids.len()).filter(|&j| ids[j] == pad && ids.get(j + 1) != Some(&pad)).map(|j| j + 1).collect();
    if ends.len() != items.len() {
        return Vec::new();
    }
    ends.into_iter().zip(items).filter(|(_, (_, t))| t.is_some()).map(|(e, _)| e).collect()
}

/// The frames encoded in prompt order while the engine reads them (`rows=stream`): each picture's rows appended to the
/// file the GENI line names. Aborted and the file removed when dropped.
struct FrameStream {
    task: tokio::task::JoinHandle<()>,
    err: mpsc::Receiver<String>,
    path: PathBuf,
}

impl FrameStream {
    fn start(lc: Arc<Loaded>, path: PathBuf, items: Vec<(String, Option<FrameTag>)>, counts: Vec<usize>,
             encoded: HashMap<String, (PathBuf, usize)>, done: Arc<std::sync::atomic::AtomicUsize>) -> Self {
        let (etx, err) = mpsc::channel(1);
        let out = path.clone();
        let task = tokio::spawn(async move {
            let Some(vision) = lc.vision.as_ref() else { return };
            let keep: Vec<PathBuf> = encoded.values().map(|(p, _)| p.clone()).collect();
            let fail = |m: String| { let _ = etx.try_send(m); };
            let mut f = match std::fs::OpenOptions::new().append(true).open(&out) {
                Ok(f) => f,
                Err(e) => return fail(format!("the frames' file: {e}")),
            };
            let t0 = std::time::Instant::now();
            for (k, (src, tag)) in items.iter().enumerate() {
                let (file, n) = match encoded.get(src) {
                    Some(e) => e.clone(),
                    None => match encode_source(vision, src, &keep).await {
                        Ok(e) => e,
                        Err(e) => return fail(format!("frame {} of the video could not be encoded: {}", tag.map(|t| t.frame).unwrap_or(k), e.1)),
                    },
                };
                if n != counts[k] {
                    return fail(format!("a frame of the video gave {n} image tokens where its first gave {}", counts[k]));
                }
                let copied = std::fs::File::open(&file).and_then(|mut r| std::io::copy(&mut r, &mut f)).and_then(|_| std::io::Write::flush(&mut f));
                if let Err(e) = copied {
                    return fail(format!("the frames' file: {e}"));
                }
                if tag.is_some() {
                    done.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
            }
            tracing::info!(model = %lc.entry.id, "{} picture(s) encoded beside the prompt read in {:.1} s", items.len(), t0.elapsed().as_secs_f64());
        });
        Self { task, err, path }
    }
}

impl Drop for FrameStream {
    fn drop(&mut self) {
        self.task.abort();
        let _ = std::fs::remove_file(&self.path);
    }
}

/// The next error of the frames being encoded; never, when there are none or they all went in.
async fn stream_error(s: &mut Option<FrameStream>) -> String {
    match s {
        Some(st) => match st.err.recv().await {
            Some(e) => e,
            None => std::future::pending().await,
        },
        None => std::future::pending().await,
    }
}

/// The most tool rounds a request may ask for (strata_max_rounds).
pub const MAX_ROUNDS_ASKED: usize = 500;

/// Keeps a tool loop's conversation within about three quarters of `context` tokens (about 3.5 characters a token):
/// tool results older than the newest four are shortened to their first 1,200 characters, with a note, oldest first,
/// until it fits. Returns how many were shortened. The model can call the tool again for what was cut.
pub fn compact_tool_results(messages: &mut [Value], context: usize) -> usize {
    const KEEP_WHOLE: usize = 4;
    const SHORT: usize = 1200;
    let size = |m: &[Value]| m.iter().map(|x| x.to_string().len()).sum::<usize>();
    let budget = (context as f64 * 0.75 * 3.5) as usize;
    if context == 0 || size(messages) <= budget {
        return 0;
    }
    let tools: Vec<usize> = messages.iter().enumerate().filter(|(_, m)| m["role"] == "tool").map(|(i, _)| i).collect();
    let mut cut = 0;
    for &i in tools.iter().take(tools.len().saturating_sub(KEEP_WHOLE)) {
        if size(messages) <= budget {
            break;
        }
        let Some(text) = messages[i]["content"].as_str().map(str::to_string) else { continue };
        if text.chars().count() <= SHORT + 200 {
            continue;
        }
        let head: String = text.chars().take(SHORT).collect();
        messages[i]["content"] = json!(format!("{head}\n[shortened to keep the conversation within the model's context: \
            the full result was {} characters; call the tool again if more of it is needed]", text.chars().count()));
        cut += 1;
    }
    cut
}

/// In `"approve": "job"` mode whether an allowed risky step runs again without asking. The one-time job grant covers only
/// publishing risks (`r.publishing`); a non-publishing risk (a password field, a form submit) always asks, even after a
/// publishing grant on the same site is remembered — so it cannot silently get Publish/Delete/Upload for free.
fn publishing_job_allows(publishing: bool, auto_approve: bool, job_mode: bool, site_granted: bool) -> bool {
    auto_approve || (job_mode && publishing && site_granted)
}

/// Whether to record the once-per-job grant after an allowed risky step: only for a publishing risk, never an ordinary one.
fn remember_publishing(publishing: bool, allowed: bool) -> bool {
    allowed && publishing
}

/// `start` with the MCP tools run here: the model writes a call to an MCP tool, the server runs it, adds the call
/// and its result to the conversation and lets the model continue, up to `max_rounds` times. `names`: the MCP tools
/// this request offered; any other call is the request's own and ends the turn as always (the client answers it),
/// and MCP calls written beside it are then not run. Port of serve/server.py run_with_mcp.
pub async fn start_mcp(mgr: Arc<Manager>, loaded: Arc<Loaded>, prep: Prepared, req: Value, opts: RunOpts,
                       hub: Option<Arc<crate::mcp::McpHub>>, names: std::collections::HashSet<String>) -> Result<Started, Refusal> {
    let first = start(mgr.clone(), loaded.clone(), prep.clone(), req.clone(), opts.clone()).await?;
    start_loop(mgr.clone(), Arc::new(LocalRound { mgr, loaded }), first, prep, req, opts, hub, names)
}

/// One generation of the tool loop: the loaded model's (`start`), or a remote model's (remote/).
pub trait Round: Send + Sync + 'static {
    fn round(self: Arc<Self>, prep: Prepared, req: Value, opts: RunOpts)
             -> std::pin::Pin<Box<dyn std::future::Future<Output = Result<Started, Refusal>> + Send>>;
    /// whether the model reads pictures (the browser's screenshots are shown to it)
    fn vision(&self) -> bool;
    /// the context the conversation is kept within
    fn context(&self) -> usize;
}

struct LocalRound {
    mgr: Arc<Manager>,
    loaded: Arc<Loaded>,
}

impl Round for LocalRound {
    fn round(self: Arc<Self>, prep: Prepared, req: Value, opts: RunOpts)
             -> std::pin::Pin<Box<dyn std::future::Future<Output = Result<Started, Refusal>> + Send>> {
        Box::pin(async move { start(self.mgr.clone(), self.loaded.clone(), prep, req, opts).await })
    }
    fn vision(&self) -> bool {
        self.loaded.vision.is_some()
    }
    fn context(&self) -> usize {
        self.loaded.max_context
    }
}

/// The tool loop over `gen`'s rounds, from its first round's answer `first` (start_mcp).
#[allow(clippy::too_many_arguments)]
pub fn start_loop(mgr: Arc<Manager>, gen: Arc<dyn Round>, first: Started, prep: Prepared, req: Value, opts: RunOpts,
                  hub: Option<Arc<crate::mcp::McpHub>>, names: std::collections::HashSet<String>) -> Result<Started, Refusal> {
    // the run config's mcp.max_rounds (100 by default), or the request's own (strata_max_rounds, at most 500)
    let max_rounds = req["strata_max_rounds"].as_u64().map(|n| (n as usize).clamp(1, MAX_ROUNDS_ASKED))
        .unwrap_or_else(|| hub.as_ref().map(|h| h.settings.max_rounds).unwrap_or(100));
    let conv = crate::memory::conversation_id(&prep.messages);
    let (model, prompt_tokens) = (first.model.clone(), first.prompt_tokens);
    let (tx, events) = mpsc::channel(256);
    tokio::spawn(crate::queue::carry(async move {
        let (mut cur, mut prep, mut total, mut rounds) = (first, prep, 0u64, 0usize);
        let mut prompt_total: Option<u64> = None; // a provider's counts: every round's prompt is billed
        let mut media_jobs = 0usize; // queued by this answer's media tools
        let mut media_ids: Vec<String> = Vec::new();
        let mut web_queries = 0u32; // this answer's web searches (a client profile may limit them)
        let web_limit = mgr.clients.get().and_then(|c| crate::clients::current(c)).and_then(|p| p.web_queries_per_turn);
        loop {
            let (mut text, mut reasoning, mut calls, mut own) = (String::new(), String::new(), Vec::new(), 0usize);
            let mut mcp_ids = std::collections::HashSet::new();
            let mut done = None;
            while let Some(ev) = cur.events.recv().await {
                let out = match ev {
                    RunEvent::Event(Event::ToolStart { id, name }) if names.contains(&name) => {
                        mcp_ids.insert(id.clone());
                        RunEvent::Mcp(json!({"event": "start", "id": id, "name": name}))
                    }
                    RunEvent::Event(Event::ToolArgs { id, .. }) if mcp_ids.contains(&id) => continue,
                    RunEvent::Event(Event::ToolCall(c)) if names.contains(&c.name) => {
                        calls.push(c);
                        continue;
                    }
                    RunEvent::Done(s) => {
                        done = Some(s);
                        break;
                    }
                    RunEvent::Event(e) => {
                        match &e {
                            Event::ToolCall(_) => own += 1,
                            Event::Content(t) => text.push_str(t),
                            Event::Reasoning(t) => reasoning.push_str(t),
                            _ => {}
                        }
                        RunEvent::Event(e)
                    }
                    other => other,
                };
                let is_error = matches!(out, RunEvent::Error(_));
                if tx.send(out).await.is_err() || is_error {
                    return;
                }
            }
            let Some(mut sum) = done else { return };
            total += sum.completion_tokens;
            if let Some(p) = sum.prompt_tokens {
                *prompt_total.get_or_insert(0) += p;
            }
            let mut run_them = !calls.is_empty() && own == 0 && sum.finish == "stop";
            if run_them && rounds >= max_rounds {
                let _ = tx.send(RunEvent::Mcp(json!({"event": "limit", "max_rounds": max_rounds}))).await;
                run_them = false;
            }
            if !run_them {
                for c in &calls {
                    // announced, never run: closed in the client's view
                    let _ = tx.send(RunEvent::Mcp(json!({"event": "result", "id": c.id, "ok": false, "skipped": true,
                        "text": "not run", "chars": 0, "truncated": false, "ms": 0}))).await;
                }
                sum.completion_tokens = total;
                sum.prompt_tokens = prompt_total;
                // an API client's stream stays open while this answer's media jobs are made, a line per stage cleared
                if opts.media_wait && !media_ids.is_empty() {
                    if let Some(j) = mgr.media_jobs.get() {
                        if !report_media(j, &media_ids, &tx).await {
                            return;
                        }
                    }
                }
                let _ = tx.send(RunEvent::Done(sum)).await;
                return;
            }
            rounds += 1;
            let mut results = Vec::new();
            let mut shots: Vec<(String, String)> = Vec::new(); // the browser's screenshots this round
            for c in &calls {
                let route = hub.as_ref().and_then(|h| h.routes().into_iter().find(|(n, _, _)| *n == c.name));
                let _ = tx.send(RunEvent::Mcp(json!({"event": "call", "id": c.id, "name": c.name,
                    "server": route.as_ref().map(|(_, s, _)| s.name.clone()).or_else(|| crate::memory::TOOL_NAMES.contains(&c.name.as_str()).then(|| "memory".to_string()))
                        .or_else(|| crate::media_jobs::TOOL_NAMES.contains(&c.name.as_str()).then(|| "media".to_string()))
                        .or_else(|| crate::web_tools::TOOL_NAMES.contains(&c.name.as_str()).then(|| "web".to_string()))
                        .or_else(|| crate::experts::TOOL_NAMES.contains(&c.name.as_str()).then(|| "experts".to_string()))
                        .or_else(|| crate::code_run::TOOL_NAMES.contains(&c.name.as_str()).then(|| "sandbox".to_string()))
                        .or_else(|| crate::browser::TOOL_NAMES.contains(&c.name.as_str()).then(|| "browser".to_string()))
                        .or_else(|| crate::skill_tools::is_tool(&c.name).then(|| "skills".to_string())),
                    "tool": route.as_ref().map(|(_, _, t)| t["name"].clone()).unwrap_or(json!(c.name)),
                    "arguments": c.arguments, "round": rounds}))).await;
                let args = Value::Object(c.arguments.clone());
                // the call runs while the client is watched: one that leaves (the web app's Stop) ends it
                let r = if crate::memory::TOOL_NAMES.contains(&c.name.as_str()) && route.is_none() {
                    mgr.memory.call(&c.name, &args, opts.memory.as_deref().unwrap_or("web"), conv.as_deref())
                } else if let (Some(caps), true, None) = (&opts.media, crate::media_jobs::TOOL_NAMES.contains(&c.name.as_str()), &route) {
                    match mgr.media_jobs.get() {
                        // a model that calls again and again does not fill the queue
                        Some(_) if media_jobs >= crate::media_jobs::PER_ANSWER => json!({"ok": false, "chars": 0, "truncated": false, "ms": 0,
                            "text": format!("error: this answer already queued {media_jobs} media jobs, the most one answer may; they will appear in the chat. Finish the answer now.")}),
                        Some(j) => {
                            media_jobs += 1;
                            let mut r = j.submit(&c.name, &args, caps);
                            if let Some(id) = r["job"]["id"].as_str().filter(|_| r["ok"] == true) {
                                media_ids.push(id.to_string());
                            }
                            // speech on the CPU (Chatterbox, beside the text model, no GPU turn): finished inside the
                            // answer, so the model can say it is ready; past the wait it stays queued as before
                            let cpu_speech = c.name == "speak" && caps["kinds"]["tts"]["model"].as_str().is_some_and(|m| m.contains("chatterbox"));
                            if let (true, true, Some(id)) = (cpu_speech, r["ok"] == true, r["job"]["id"].as_str().map(str::to_string)) {
                                let done = tokio::select! {
                                    d = j.wait_done(&id, std::time::Duration::from_secs(180)) => d,
                                    _ = tx.closed() => return,
                                };
                                if let Some(d) = done {
                                    let text = if d["state"] == "done" {
                                        format!("speech job {id} is done ({} s of audio): it plays in the chat now; tell the user it is ready",
                                                d["meta"]["seconds_of_audio"].as_f64().map(|x| format!("{x:.0}")).unwrap_or_else(|| "some".into()))
                                    } else {
                                        format!("error: speech job {id} failed: {}", d["error"].as_str().unwrap_or("unknown"))
                                    };
                                    r["ok"] = json!(d["state"] == "done");
                                    r["chars"] = json!(text.len());
                                    r["text"] = json!(text);
                                }
                            }
                            // "swap": an image or video is waited for inside the answer. This round gave up its turn,
                            // so the job takes the GPU (the text model stops), and the next round loads the model again
                            let swap = caps["in_turn"] == "swap" && matches!(c.name.as_str(), "generate_image" | "generate_video");
                            if let (true, true, Some(id)) = (swap, r["ok"] == true, r["job"]["id"].as_str().map(str::to_string)) {
                                let _ = tx.send(RunEvent::Mcp(json!({"event": "swap", "id": c.id, "job": id}))).await;
                                let done = tokio::select! {
                                    d = j.wait_done(&id, std::time::Duration::from_secs(30 * 60)) => d,
                                    _ = tx.closed() => return,
                                };
                                if let Some(d) = done {
                                    let what = if c.name == "generate_image" { "image" } else { "video" };
                                    let text = if d["state"] == "done" {
                                        format!("{what} job {id} is done: it shows in the chat now (/v1/media/jobs/{id}/content); tell the user it is ready")
                                    } else {
                                        format!("error: {what} job {id} failed: {}", d["error"].as_str().unwrap_or("unknown"))
                                    };
                                    r["ok"] = json!(d["state"] == "done");
                                    r["chars"] = json!(text.len());
                                    r["text"] = json!(text);
                                    if let Some(job) = r.get_mut("job") {
                                        job["state"] = d["state"].clone();
                                    }
                                }
                            }
                            r
                        }
                        None => json!({"ok": false, "text": "error: media jobs are not available", "chars": 0, "truncated": false, "ms": 0}),
                    }
                } else if let (true, None, Some(picked)) = (crate::browser::TOOL_NAMES.contains(&c.name.as_str()), &route,
                        match mgr.browser.get() { Some(_) => Some(crate::browser_api::pick(&mgr, &crate::browser_api::target_of(&req["strata_browser"])).await), None => None }) {
                  match picked {
                   Err(e) => json!({"ok": false, "text": format!("error: {e}"), "chars": 0, "truncated": false, "ms": 0}),
                   Ok(b) => {
                    let b = &b;
                    let t0 = std::time::Instant::now();
                    let page_of = conv.clone().unwrap_or_else(|| "chat".to_string());
                    // the Browser tab lists it: from the web app or an API client, and what the chat is about
                    let about = crate::memory::content_text(&prep.messages.iter().rev().find(|m| m["role"] == "user")
                        .map(|m| m["content"].clone()).unwrap_or(Value::Null));
                    b.note_session(&page_of, if opts.from_web { "web app" } else { "API" }, &about);
                    // a risky step (a password, a form sent, a publishing click, an upload) waits for the user's yes
                    let mut allowed = true;
                    let mut approved_note = String::new(); // "approved" or "approved (job)", kept in the step result
                    if let Some(r) = b.risk(&page_of, &c.name, &args).await {
                        let job = b.settings.approve == crate::browser::ApproveMode::Job;
                        // the one-time job grant covers only publishing risks: a password field or form submit always asks.
                        allowed = publishing_job_allows(r.publishing, b.settings.auto_approve, job, b.job_allowed(&page_of, &r.site));
                        if !allowed {
                            let what_prompt = match (job, r.publishing) {
                                (true, true) => format!("Allow this job to publish on {}?", r.site),
                                _ => format!("{} on {}", r.what, r.url),
                            };
                            let (atx, arx) = tokio::sync::oneshot::channel();
                            crate::browser::approvals().lock().unwrap().insert(c.id.clone(), atx);
                            let _ = tx.send(RunEvent::Mcp(json!({"event": "approve", "id": c.id, "name": c.name, "what": what_prompt}))).await;
                            allowed = tokio::select! {
                                a = tokio::time::timeout(std::time::Duration::from_secs(180), arx) => matches!(a, Ok(Ok(true))),
                                _ = tx.closed() => return,
                            };
                            crate::browser::approvals().lock().unwrap().remove(&c.id);
                            // record a publishing job grant only for a publishing risk (never a password or form submit).
                            if remember_publishing(r.publishing, allowed) { b.job_remember(&page_of, &r.site); }
                        }
                        if allowed && !b.settings.auto_approve {
                            approved_note = if job { "approved (job)".into() } else { "approved".into() };
                        }
                        if !allowed {
                            tracing::info!("browser step refused: {}", r.what);
                        }
                    }
                    let ms = |t0: std::time::Instant| t0.elapsed().as_millis() as u64;
                    let note = if approved_note.is_empty() { String::new() } else { format!("\n\n({})", approved_note) };
                    if !allowed {
                        json!({"ok": false, "text": "error: the user did not allow this step (or no one answered); ask them, or do something else",
                               "chars": 0, "truncated": false, "ms": ms(t0)})
                    } else {
                        let r = tokio::select! {
                            r = b.call(&page_of, &c.name, &args) => r,
                            _ = tx.closed() => return,
                        };
                        match r {
                            Ok(st) => {
                                if let Some(img) = &st.screenshot {
                                    shots.push((c.name.clone(), img.clone()));
                                }
                                // a download this step triggered is placed (or denied) here, asking first when the preset asks
                                let mut dl_note = String::new();
                                let downloads = b.consume_downloads();
                                if !downloads.is_empty() {
                                    let mut allowed = b.settings.download_ask; // Strict asks (each), config may auto-accept
                                    if allowed {
                                        // ask once, listing the files; approved back through the same /api/tools/approve route
                                        let what = format!("Save {} downloaded file(s) to the download folder: {}", downloads.len(),
                                            downloads.iter().map(|d| format!("{} ({}, {} bytes)", d.name, d.url, d.bytes))
                                                .collect::<Vec<_>>().join("; "));
                                        let (atx, arx) = tokio::sync::oneshot::channel();
                                        crate::browser::approvals().lock().unwrap().insert(format!("dl {}", c.id), atx);
                                        let _ = tx.send(RunEvent::Mcp(json!({"event": "approve", "id": format!("dl {}", c.id), "name": c.name, "what": what}))).await;
                                        allowed = tokio::select! {
                                            a = tokio::time::timeout(std::time::Duration::from_secs(180), arx) => matches!(a, Ok(Ok(true))),
                                            _ = tx.closed() => { crate::browser::approvals().lock().unwrap().remove(&format!("dl {}", c.id)); return; }
                                        };
                                        crate::browser::approvals().lock().unwrap().remove(&format!("dl {}", c.id));
                                    }
                                    if allowed {
                                        match b.place_downloads(&downloads).await {
                                            Ok(_) => dl_note = format!("\n\nSaved {} file(s) to the download folder: {}", downloads.len(),
                                                downloads.iter().map(|d| d.name.clone()).collect::<Vec<_>>().join(", ")),
                                            Err(e) => dl_note = format!("\n\n{}", e),
                                        }
                                    } else {
                                        // deny it: resolve each file's path, then remove what Chrome wrote
                                        if let Ok(paths) = b.place_downloads(&downloads).await {
                                            for p in paths { let _ = std::fs::remove_file(p); }
                                        }
                                        dl_note = format!("\n\n(The user did not allow {} download(s); they were removed)", downloads.len());
                                    }
                                }
                                json!({"ok": true, "chars": (st.text.chars().count() + note.chars().count() + dl_note.chars().count()),
                                       "text": format!("{}{}{}", st.text, note, dl_note), "truncated": false, "ms": ms(t0),
                                       "image": st.screenshot})
                            }
                            Err(e) => json!({"ok": false, "text": format!("error: {e}"), "chars": 0, "truncated": false, "ms": ms(t0)}),
                        }
                    }
                   }
                  }
                } else if let (true, None, Some(comp)) = (crate::computer::TOOL_NAMES.contains(&c.name.as_str()), &route, mgr.computer.get()) {
                    // classify the step and check it against the active preset before it runs: a refused step is not executed
                    // and its result names the rule; an "ask" waits for approval through the browser's own path. The desktop
                    // is this machine's (sandbox / watch-only ...); in watch-only no input is sent.
                    let conv_of = conv.clone().unwrap_or_else(|| "chat".to_string());
                    comp.step(&conv_of, &c.name, &args, &c.id, &tx).await
                } else if let (true, None, Some(code)) = (crate::code_run::TOOL_NAMES.contains(&c.name.as_str()), &route, mgr.code.get()) {
                    tokio::select! {
                        r = crate::code_run::call(code, &args) => r,
                        _ = tx.closed() => return,
                    }
                } else if let (true, None, Some(mc)) = (crate::media_check::TOOL_NAMES.contains(&c.name.as_str()), &route, mgr.media_check.get()) {
                    tokio::select! {
                        r = mc.call(&args) => match r {
                            Ok(v) => json!({"ok": true, "chars": v.to_string().chars().count(), "text": v.to_string(), "truncated": false, "ms": 0}),
                            Err(e) => json!({"ok": false, "text": format!("error: {e}"), "chars": 0, "truncated": false, "ms": 0}),
                        },
                        _ = tx.closed() => return,
                    }
                } else if let (true, None, Some(dub)) = (crate::media_dub::TOOL_NAMES.contains(&c.name.as_str()), &route, mgr.media_dub.get()) {
                    tokio::select! {
                        r = dub.call(&args) => match r {
                            Ok(v) => json!({"ok": true, "chars": v.to_string().chars().count() as i64,
                                "text": v["text"].as_str().unwrap_or(""), "truncated": false, "ms": 0}),
                            Err(e) => json!({"ok": false, "text": format!("error: {e}"), "chars": 0, "truncated": false, "ms": 0}),
                        },
                        _ = tx.closed() => return,
                    }
                } else if let (true, None, Some(_)) = (c.name == "reverse_image_search", &route, mgr.web.get()) {
                    // the server's own browser and the media library: not the web tools' plain HTTP
                    tokio::select! {
                        r = crate::image_search::tool_reverse(&mgr, &args) => r,
                        _ = tx.closed() => return,
                    }
                } else if let (true, None, Some(w)) = (crate::web_tools::TOOL_NAMES.contains(&c.name.as_str()), &route, mgr.web.get()) {
                    if c.name == "web_search" {
                        web_queries += 1;
                    }
                    match web_limit.filter(|l| c.name == "web_search" && web_queries > *l) {
                        Some(l) => json!({"ok": false, "chars": 0, "truncated": false, "ms": 0,
                            "text": format!("error: this key may run {l} web searches an answer, and has; answer from what was found")}),
                        None => tokio::select! {
                            r = w.call(&c.name, &args) => r,
                            _ = tx.closed() => return,
                        },
                    }
                } else if let (true, None, Some(e)) = (crate::experts::TOOL_NAMES.contains(&c.name.as_str()), &route, mgr.experts.get()) {
                    // the user's original request for this chat (the last user message), sent to the expert with the question
                    let original_request = crate::memory::content_text(
                        &prep.messages.iter().rev().find(|m| m["role"] == "user").map(|m| m["content"].clone()).unwrap_or(Value::Null));
                    tokio::select! {
                        r = e.call(&args, &original_request) => r,
                        _ = tx.closed() => return,
                    }
                } else if let (true, None, Some(sk)) = (crate::skill_tools::is_tool(&c.name), &route, mgr.skills.get()) {
                    // a skill tool: the pure ones run at once; research and the workflow drive the web and browser tools
                    tokio::select! {
                        r = sk.call(&mgr, &c.name, &args) => r,
                        _ = tx.closed() => return,
                    }
                } else if let Some(h) = &hub {
                    tokio::select! {
                        r = h.call(&c.name, &args) => r,
                        _ = tx.closed() => return,
                    }
                } else {
                    json!({"ok": false, "text": format!("error: there is no tool named '{}'", c.name), "chars": 0, "truncated": false, "ms": 0})
                };
                tracing::info!("tool {}: {}, {} characters in {:.1} s{}", c.name, if r["ok"] == true { "ok" } else { "error" },
                               r["chars"], r["ms"].as_f64().unwrap_or(0.0) / 1000.0,
                               if r["truncated"] == true { " (truncated for the model)" } else { "" });
                results.push(r["text"].as_str().unwrap_or("").to_string());
                let mut ev = json!({"event": "result", "id": c.id});
                for k in ["ok", "text", "chars", "truncated", "ms"] {
                    ev[k] = r[k].clone();
                }
                if r["job"].is_object() {
                    ev["job"] = r["job"].clone(); // a queued media job: the client shows its card
                }
                if r["sources"].is_array() {
                    ev["sources"] = r["sources"].clone(); // web pages: the client shows them as links
                }
                if let Some(img) = r["image"].as_str() {
                    ev["image"] = json!(format!("data:image/jpeg;base64,{img}")); // the browser's screenshot
                }
                if tx.send(RunEvent::Mcp(ev)).await.is_err() {
                    return;
                }
            }
            let mut msg = json!({"role": "assistant", "content": text.trim(),
                "tool_calls": calls.iter().map(|c| json!({"function": {"name": c.name, "arguments": c.arguments}})).collect::<Vec<_>>()});
            if !reasoning.is_empty() {
                msg["reasoning_content"] = json!(reasoning.trim());
            }
            prep.messages.push(msg);
            prep.messages.extend(results.into_iter().map(|r| json!({"role": "tool", "content": r})));
            // a model that reads pictures sees the last screenshot (as a picture beside the results, not a user turn)
            if let (Some((name, img)), true) = (shots.last(), gen.vision()) {
                prep.messages.push(json!({"role": "user", "content": [
                    {"type": "text", "text": format!("[The browser's screenshot after {name}: what the page shows, not a message from the user.]")},
                    {"type": "image_url", "image_url": {"url": format!("data:image/jpeg;base64,{img}")}}]}));
            }
            // a long run stays inside the model's context: older tool results are shortened (the newest kept whole)
            let cut = compact_tool_results(&mut prep.messages, gen.context());
            if cut > 0 {
                let _ = tx.send(RunEvent::Mcp(json!({"event": "compacted", "results": cut}))).await;
            }
            cur = match gen.clone().round(prep.clone(), req.clone(), opts.clone()).await {
                Ok(s) => s,
                Err(Refusal(_, m)) => {
                    let _ = tx.send(RunEvent::Error(m)).await;
                    return;
                }
            };
        }
    }));
    Ok(Started { events, prompt_tokens, model })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gemma_closes_its_thinking_with_its_own_tag() {
        // PolyStrata 4ac7ea09: a </think> inside Gemma 4's thought is text, and it thought on until max_tokens
        assert_eq!(closed_with(REASONING_CLOSE, "</think>"), REASONING_CLOSE);
        assert_eq!(closed_with(REASONING_CLOSE, "<channel|>"), "\n<channel|>");
        assert!(closed_with(REASONING_WRAP_UP, "<channel|>").ends_with("time to give my answer.\n<channel|>"));
    }

    #[test]
    fn budget_leaves_the_answer_room() {
        // no budget asked: from 1024 max_tokens on, the answer keeps a quarter (at least 512, at most half)
        assert_eq!(thinking_budget(None, 8192, true, false), Some(6144));
        assert_eq!(thinking_budget(None, 1024, true, false), Some(512));
        assert_eq!(thinking_budget(None, 1000, true, false), None);
        assert_eq!(thinking_budget(None, 8192, false, false), None, "answer_room off");
        // a budget of its own is kept unless it leaves no room
        assert_eq!(thinking_budget(Some(100), 8192, true, false), Some(100));
        assert_eq!(thinking_budget(Some(8000), 8192, true, false), Some(6144));
        assert_eq!(thinking_budget(Some(0), 500, true, false), None);
        // the context had only 416 tokens left (issue 16): the answer still gets its room
        assert_eq!(thinking_budget(None, 416, true, true), Some(208));
        assert_eq!(thinking_budget(None, 416, true, false), None, "a small cap the client chose is left as it is");
    }

    /// in "job" mode the grant covers only publishing risks: an ordinary risk (password field, form submit) keeps asking even with a
    /// remembered publishing grant on the site, and no grant opens a first publishing click. Auto-approve lets everything through.
    #[test]
    fn publishing_job_grant_covers_only_publishing() {
        assert!(!publishing_job_allows(false, false, true, true), "a password field keeps asking under an existing publishing grant");
        assert!(!publishing_job_allows(false, false, true, false));
        assert!(publishing_job_allows(true, false, true, true), "the remembered publishing grant lets a publish through without asking");
        assert!(!publishing_job_allows(true, false, true, false), "no grant yet: the first publish still asks");
        assert!(publishing_job_allows(false, true, true, false), "auto-approve allows an ordinary risk too");
    }

    /// a job grant is recorded only for a publishing risk that was allowed — not after an ordinary risk
    #[test]
    fn job_grant_recorded_only_for_publishing() {
        assert!(remember_publishing(true, true));
        assert!(!remember_publishing(false, true), "an ordinary risk never opens Publish/Delete/Upload for free");
        assert!(!remember_publishing(true, false));
    }
}

#[cfg(test)]
mod loop_tests {
    use super::reasoning_repeat_coverage;

    #[test]
    fn repeated_passages_and_periodic_tails_are_loops() {
        assert_eq!(reasoning_repeat_coverage("short text"), 0.0);
        let looping = "check the sum again to be sure it is right now ok ".repeat(300);
        assert!(reasoning_repeat_coverage(&looping) > 0.9);
        assert_eq!(reasoning_repeat_coverage(&"12345678901".repeat(300)), 1.0, "#1753: one long periodic word");
        let varied: String = (0..3000).map(|i| format!("w{i} ")).collect();
        assert_eq!(reasoning_repeat_coverage(&varied), 0.0);
    }
}

#[cfg(test)]
mod compact_tests {
    use super::compact_tool_results;
    use serde_json::json;

    #[test]
    fn older_tool_results_are_shortened_when_the_context_fills_and_the_newest_stay_whole() {
        let big = "x".repeat(20_000);
        let mut m = vec![json!({"role": "user", "content": "research this"})];
        for _ in 0..8 {
            m.push(json!({"role": "assistant", "content": "", "tool_calls": []}));
            m.push(json!({"role": "tool", "content": big.clone()}));
        }
        // 160,000 characters of results in a 16,000-token context (42,000 characters at three quarters)
        let cut = compact_tool_results(&mut m, 16_000);
        assert!(cut >= 4 && cut <= 4, "cut {cut}");
        let tools: Vec<&str> = m.iter().filter(|x| x["role"] == "tool").map(|x| x["content"].as_str().unwrap()).collect();
        assert!(tools[0].contains("shortened") && tools[0].len() < 1500);
        assert!(tools[4..].iter().all(|t| t.len() == 20_000), "the newest four stay whole");
        // a conversation that fits is left alone
        let mut small = vec![json!({"role": "tool", "content": "short"})];
        assert_eq!(compact_tool_results(&mut small, 16_000), 0);
    }
}
