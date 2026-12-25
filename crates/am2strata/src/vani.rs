//! Vani, Prastara's voice studio: speech in a chosen voice, voices cloned from a clip or designed from a sentence, dubs,
//! transcripts and audiobooks, over the speech engines the media engine already runs (Whisper, Parler-TTS, Chatterbox,
//! Maya 2 Native, OmniVoice, Kokoro). Maya 2 Native (Apache-2.0) is the default cloner for the Indic languages, so a
//! monetised Indic clone job has a commercial engine. The web app's Vani tab and `am2strata-run vani …` are two faces of the same API:
//!
//! - `GET /api/vani` — the engines (each with its licence: commercial or not), the voice library and the preset voices.
//! - `GET /api/vani/voices`, `DELETE /api/vani/voices/{id}`, `GET /api/vani/voices/{id}/audio` — the voice library.
//! - `POST /api/vani/jobs` `{"kind": "speak" | "clone" | "design" | "dub" | "transcribe" | "audiobook", …, "monetised"?}`
//!   queues a media job (media_jobs.rs, kind "vani"); `GET /api/jobs/{id}` follows it and
//!   `/v1/media/jobs/{id}/content` is its file. `GET /api/vani/jobs` lists the Vani jobs, newest first (the batch view).
//!
//! Every engine and every voice carries a licence flag (`commercial`, plus the licence's name). A job marked
//! `"monetised": true` is refused when its engine or its voice is not commercially usable (OmniVoice's CC-BY-NC weights,
//! F5-TTS, a clone whose speaker gave consent for personal use only).
//!
//! The voice library lives in `<data>/vani/voices/`: `<id>.json` (name, kind, engine, language, transcript or
//! description, licence, rights) beside `<id>.<ext>`, the reference clip. A clone needs `"consent": true`: only clone
//! voices you have permission to use.
//!
//! Jobs run one at a time (a batch or a watch folder queues many; they run in order).

use crate::{error, AppState};
use axum::body::Body;
use axum::extract::{Path, State};
use axum::http::{header, HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use base64::Engine as _;
use serde_json::{json, Value};
use std::path::PathBuf;

/// Separating the voice from the music needs Demucs (htdemucs, MIT), downloaded beside the other models.
pub const ISOLATION_MISSING: &str = "vocal isolation needs Demucs (htdemucs, MIT, 84 MB) in models/demucs beside the media folder; \
    dub without \"isolate\", or give the music as \"background\"";

pub const KINDS: [&str; 6] = ["speak", "clone", "design", "dub", "transcribe", "audiobook"];

/// The consent line every clone shows (the web app and the CLI print it too).
pub const CONSENT: &str = "Only clone voices you have permission to use.";

// ------------------------------------------------------------------------------------------------------- licences

/// Engines whose weights may not be used commercially, whatever their code's licence: (name prefix, licence).
const NON_COMMERCIAL: &[(&str, &str)] = &[
    ("omnivoice", "CC-BY-NC-4.0 (weights); audio tokenizer: Boson Higgs Audio 2 Community License"),
    ("f5-tts", "CC-BY-NC-4.0 (weights)"),
    ("xtts", "Coqui Public Model License (non-commercial)"),
    ("spark-tts", "CC-BY-NC-SA-4.0"),
    ("maskgct", "CC-BY-NC-4.0"),
    ("fish-speech", "CC-BY-NC-SA-4.0"),
];

/// Licences that allow commercial use (attribution aside).
const COMMERCIAL: &[&str] = &["MIT", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause", "CC-BY-4.0", "CC0-1.0", "ISC", "Unlicense"];

/// An engine's licence flag: `{"commercial": bool, "name": "<licence>"}`. A known non-commercial engine is flagged
/// whatever its catalog entry says; an unknown licence counts as non-commercial (the safe side).
pub fn licence_of(engine: &str, declared: Option<&str>) -> Value {
    let e = engine.to_ascii_lowercase();
    if let Some((_, l)) = NON_COMMERCIAL.iter().find(|(p, _)| e.starts_with(p)) {
        return json!({"commercial": false, "name": l});
    }
    match declared.map(str::trim).filter(|d| !d.is_empty()) {
        Some(d) if COMMERCIAL.iter().any(|c| c.eq_ignore_ascii_case(d)) => json!({"commercial": true, "name": d}),
        Some(d) => json!({"commercial": false, "name": d}),
        None => json!({"commercial": false, "name": "unknown (treated as non-commercial)"}),
    }
}

/// A monetised job needs a commercially usable engine and voice: the reason it is refused, if it is.
pub fn check_monetised(monetised: bool, engine: &str, engine_lic: &Value, voice: Option<&Value>) -> Result<(), String> {
    if !monetised {
        return Ok(());
    }
    if engine_lic["commercial"] != true {
        return Err(format!("{engine} is not commercially usable ({}); this job is marked monetised: pick a commercial engine",
                           engine_lic["name"].as_str().unwrap_or("?")));
    }
    if let Some(v) = voice {
        if v["licence"]["commercial"] == false {
            return Err(format!("the voice {:?} is not cleared for commercial use ({}); this job is marked monetised",
                               v["name"].as_str().unwrap_or("?"), v["licence"]["name"].as_str().unwrap_or("?")));
        }
    }
    Ok(())
}

// --------------------------------------------------------------------------------------------------- voice library

/// The preset voices every engine offers by name (synthetic voices: no person's recording).
pub const PRESETS: &[(&str, &str)] = &[("laura", "female"), ("jon", "male"), ("lea", "female"), ("gary", "male"),
                                      ("gautham", "male"), ("female", "female"), ("male", "male")];

pub fn voices_dir(data_dir: &std::path::Path) -> PathBuf {
    data_dir.join("vani").join("voices")
}

/// A voice id is `v-` and lowercase hex (it names files: nothing else is accepted).
pub fn valid_id(id: &str) -> bool {
    id.strip_prefix("v-").is_some_and(|h| (6..=32).contains(&h.len()) && h.bytes().all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()))
}

fn new_id(name: &str) -> String {
    use sha2::Digest;
    let mut h = sha2::Sha256::new();
    h.update(name.as_bytes());
    h.update(std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default().as_nanos().to_le_bytes());
    h.update(rand::random::<u64>().to_le_bytes());
    format!("v-{}", h.finalize().iter().take(6).map(|b| format!("{b:02x}")).collect::<String>())
}

/// A clip's file extension from its first bytes.
pub fn audio_ext(b: &[u8]) -> &'static str {
    if b.len() >= 12 && &b[0..4] == b"RIFF" && &b[8..12] == b"WAVE" { "wav" }
    else if b.starts_with(b"OggS") { "ogg" }
    else if b.starts_with(b"fLaC") { "flac" }
    else if b.starts_with(&[0x1A, 0x45, 0xDF, 0xA3]) { "webm" }
    else if b.starts_with(b"ID3") || (b.len() > 1 && b[0] == 0xFF && b[1] & 0xE0 == 0xE0) { "mp3" }
    else if b.len() > 8 && &b[4..8] == b"ftyp" { "m4a" }
    else { "bin" }
}

pub fn list_voices(dir: &std::path::Path) -> Vec<Value> {
    let mut v: Vec<Value> = std::fs::read_dir(dir).into_iter().flatten().flatten()
        .filter(|e| e.path().extension().is_some_and(|x| x == "json"))
        .filter_map(|e| std::fs::read(e.path()).ok().and_then(|b| serde_json::from_slice::<Value>(&b).ok()))
        .filter(|v| v["id"].as_str().is_some_and(valid_id))
        .collect();
    v.sort_by(|a, b| b["created"].as_u64().cmp(&a["created"].as_u64()));
    v
}

pub fn get_voice(dir: &std::path::Path, id: &str) -> Option<Value> {
    if !valid_id(id) {
        return None;
    }
    std::fs::read(dir.join(format!("{id}.json"))).ok().and_then(|b| serde_json::from_slice(&b).ok())
}

pub fn voice_audio(dir: &std::path::Path, v: &Value) -> Option<Vec<u8>> {
    let id = v["id"].as_str().filter(|i| valid_id(i))?;
    let ext = v["audio_ext"].as_str().filter(|e| e.chars().all(|c| c.is_ascii_alphanumeric()))?;
    std::fs::read(dir.join(format!("{id}.{ext}"))).ok()
}

/// Saves a voice (its id made here) with its reference clip; returns the record.
pub fn save_voice(dir: &std::path::Path, mut meta: Value, audio: &[u8]) -> Result<Value, String> {
    std::fs::create_dir_all(dir).map_err(|e| format!("the voice library: {e}"))?;
    let name = meta["name"].as_str().map(str::trim).filter(|n| !n.is_empty()).ok_or("a voice needs a name")?.chars().take(80).collect::<String>();
    let id = new_id(&name);
    let ext = audio_ext(audio);
    meta["id"] = json!(id);
    meta["name"] = json!(name);
    meta["created"] = json!(crate::now());
    meta["audio_ext"] = json!(ext);
    meta["audio_bytes"] = json!(audio.len());
    std::fs::write(dir.join(format!("{id}.{ext}")), audio).map_err(|e| format!("the voice's clip: {e}"))?;
    std::fs::write(dir.join(format!("{id}.json")), serde_json::to_vec_pretty(&meta).unwrap_or_default())
        .map_err(|e| format!("the voice: {e}"))?;
    Ok(meta)
}

pub fn delete_voice(dir: &std::path::Path, id: &str) -> bool {
    let Some(v) = get_voice(dir, id) else { return false };
    if let Some(ext) = v["audio_ext"].as_str().filter(|e| e.chars().all(|c| c.is_ascii_alphanumeric())) {
        let _ = std::fs::remove_file(dir.join(format!("{id}.{ext}")));
    }
    std::fs::remove_file(dir.join(format!("{id}.json"))).is_ok()
}

/// A voice by its id (`v-…`), a preset's name (`laura`, or `preset:laura`), or the name of a saved voice.
pub fn resolve_voice(dir: &std::path::Path, asked: &str) -> Option<Value> {
    let a = asked.trim();
    if a.is_empty() {
        return None;
    }
    if let Some(v) = get_voice(dir, a) {
        return Some(v);
    }
    let p = a.strip_prefix("preset:").unwrap_or(a).to_lowercase();
    if let Some((n, g)) = PRESETS.iter().find(|(n, _)| *n == p) {
        return Some(preset(n, g));
    }
    list_voices(dir).into_iter().find(|v| v["name"].as_str().is_some_and(|n| n.eq_ignore_ascii_case(a)))
}

fn preset(name: &str, gender: &str) -> Value {
    json!({"id": format!("preset:{name}"), "name": name, "kind": "preset", "gender": gender,
           "licence": {"commercial": true, "name": "synthetic preset voice"}})
}

pub fn presets() -> Vec<Value> {
    PRESETS.iter().map(|(n, g)| preset(n, g)).collect()
}

// ------------------------------------------------------------------------------------------------------ text helpers

/// Light Markdown to speakable text: emphasis, code marks and link targets dropped, list bullets and quote marks off.
pub fn plain(md: &str) -> String {
    let link = regex::Regex::new(r"!?\[([^\]]*)\]\([^)]*\)").unwrap();
    let mut out = Vec::new();
    for l in md.lines() {
        let t = l.trim();
        if t.starts_with("```") || t == "---" || t == "***" {
            continue;
        }
        let t = t.trim_start_matches(['>', ' ']).trim_start();
        let t = t.strip_prefix("- ").or_else(|| t.strip_prefix("* ")).or_else(|| t.strip_prefix("+ ")).unwrap_or(t);
        let t = link.replace_all(t, "$1");
        out.push(t.replace(['*', '`'], "").replace("__", ""));
    }
    out.join("\n").trim().to_string()
}

/// A book in Markdown (or plain text) as chapters: each `#`/`##` heading starts one; text before the first heading is
/// "Opening". Plain text without headings is one chapter named `fallback`.
pub fn chapters_of(text: &str, fallback: &str) -> Vec<(String, String)> {
    let mut out: Vec<(String, String)> = Vec::new();
    let mut title = String::new();
    let mut body = String::new();
    let flush = |title: &str, body: &str, out: &mut Vec<(String, String)>| {
        let b = plain(body);
        if !b.is_empty() {
            let t = if title.is_empty() { if out.is_empty() { "Opening".to_string() } else { format!("Part {}", out.len() + 1) } } else { title.to_string() };
            out.push((t, b));
        }
    };
    for l in text.lines() {
        let t = l.trim_start();
        if (t.starts_with("# ") || t.starts_with("## ")) && !t.starts_with("###") {
            flush(&title, &body, &mut out);
            title = plain(t.trim_start_matches('#').trim());
            body.clear();
        } else {
            body.push_str(l);
            body.push('\n');
        }
    }
    flush(&title, &body, &mut out);
    if out.len() == 1 && out[0].0 == "Opening" {
        out[0].0 = fallback.to_string();
    }
    out
}

/// A long chapter split at paragraph (else sentence) ends into pieces of at most `max` characters.
pub fn split_text(text: &str, max: usize) -> Vec<String> {
    if text.chars().count() <= max {
        return vec![text.to_string()];
    }
    let mut out = Vec::new();
    let mut cur = String::new();
    // sentences: after . ! ? । and a newline
    let mut pieces = Vec::new();
    let mut s = String::new();
    for c in text.chars() {
        s.push(c);
        if matches!(c, '.' | '!' | '?' | '।' | '\n') {
            pieces.push(std::mem::take(&mut s));
        }
    }
    if !s.is_empty() {
        pieces.push(s);
    }
    for p in pieces {
        if cur.chars().count() + p.chars().count() > max && !cur.trim().is_empty() {
            out.push(cur.trim().to_string());
            cur.clear();
        }
        if p.chars().count() > max {
            // one sentence longer than a part: cut at a space
            let mut w = String::new();
            for word in p.split_inclusive(' ') {
                if w.chars().count() + word.chars().count() > max && !w.is_empty() {
                    out.push(w.trim().to_string());
                    w.clear();
                }
                w.push_str(word);
            }
            cur.push_str(&w);
        } else {
            cur.push_str(&p);
        }
    }
    if !cur.trim().is_empty() {
        out.push(cur.trim().to_string());
    }
    out
}

/// Languages the Indic Parler model speaks (the design default for them).
const INDIC: &[&str] = &["hi", "bn", "ta", "te", "mr", "gu", "kn", "ml", "or", "pa", "as", "ne"];

/// A short line to hear a new voice by, in its language.
pub fn sample_line(language: &str) -> &'static str {
    match language {
        "hi" => "नमस्ते, यह मेरी आवाज़ का एक छोटा सा नमूना है।",
        "ml" => "നമസ്കാരം, ഇത് എന്റെ ശബ്ദത്തിന്റെ ഒരു ചെറിയ മാതൃകയാണ്.",
        "ta" => "வணக்கம், இது என் குரலின் ஒரு சிறிய மாதிரி.",
        "es" => "Hola, esta es una breve muestra de mi voz.",
        "fr" => "Bonjour, voici un court extrait de ma voix.",
        "de" => "Hallo, dies ist eine kurze Probe meiner Stimme.",
        _ => "Hello, this is a short sample of my voice, recorded calmly and clearly.",
    }
}

// ------------------------------------------------------------------------------------------------------- engines

/// The speech engines (text to speech and speech to text) with their licence flags, from the media engine's catalog.
pub async fn engines(s: &AppState) -> Vec<Value> {
    let list = s.media.list().await.unwrap_or_default();
    list["models"].as_array().into_iter().flatten()
        .filter(|m| m["kind"] == "audio" && matches!(m["task"].as_str(), Some("tts" | "stt" | "separate")))
        .map(|m| {
            let name = m["name"].as_str().unwrap_or("");
            let mut e = json!({"name": name, "display_name": m["display_name"].as_str().unwrap_or(name), "task": m["task"],
                               "family": m["family"], "downloaded": m["downloaded"], "size_gb": m["size_gb"], "languages": m["languages"],
                               "licence": licence_of(name, m["licence"].as_str())});
            e["clones"] = json!(clones(m["family"].as_str().unwrap_or("")));
            e["designs"] = json!(m["family"].as_str().unwrap_or("").starts_with("parler") || m["family"] == "omnivoice");
            if m["private"] == true {
                e["private"] = json!(true);
            }
            e
        })
        .collect()
}

/// A family that speaks in the voice of a reference clip.
pub fn clones(family: &str) -> bool {
    matches!(family, "chatterbox" | "omnivoice" | "maya2")
}

/// The Indic languages Maya 2 Native speaks (it also speaks English): it clones first in these.
pub const MAYA2_INDIC: &[&str] = &["as", "bn", "gu", "hi", "kn", "ml", "mr", "or", "pa", "ta", "te"];

/// The engines that clone, in the order they are tried for `lang`.
pub fn clone_order(lang: &str) -> &'static [&'static str] {
    if MAYA2_INDIC.contains(&lang) {
        &["maya2", "chatterbox-multilingual", "omnivoice", "chatterbox-turbo"]
    } else if lang == "en" {
        &["chatterbox-turbo", "chatterbox-multilingual", "maya2", "omnivoice"]
    } else {
        &["chatterbox-multilingual", "omnivoice", "chatterbox-turbo"]
    }
}

fn find<'a>(engines: &'a [Value], name: &str) -> Option<&'a Value> {
    engines.iter().find(|e| e["name"] == name)
}

/// The engine a job uses: the one asked for, the voice's own, or the default for what it does.
pub fn pick_engine(engines: &[Value], kind: &str, asked: Option<&str>, voice: Option<&Value>, language: Option<&str>,
                   tts_default: &str) -> Result<String, String> {
    if kind == "transcribe" {
        return Ok(asked.unwrap_or("").to_string());
    }
    if let Some(a) = asked.filter(|a| !a.is_empty()) {
        let e = find(engines, a).ok_or_else(|| format!("{a} is not a speech engine here (GET /api/vani lists them)"))?;
        if e["task"] != "tts" {
            return Err(format!("{a} is speech to text, not a voice"));
        }
        return Ok(a.to_string());
    }
    let have = |n: &str| find(engines, n).is_some_and(|e| e["downloaded"] == true);
    let needs_clone = kind == "clone" || voice.is_some_and(|v| v["kind"] == "clone");
    if let Some(e) = voice.and_then(|v| v["engine"].as_str()).filter(|e| have(e)) {
        if kind != "design" {
            return Ok(e.to_string());
        }
    }
    let lang = language.unwrap_or("en");
    if needs_clone {
        return clone_order(lang).iter().find(|n| have(n)).map(|n| n.to_string())
            .ok_or_else(|| "a cloned voice needs an engine that clones (Maya 2, Chatterbox or OmniVoice): download one in Settings > Models".into());
    }
    if kind == "design" {
        let order: &[&str] = if INDIC.contains(&lang) { &["indic-parler-tts", "omnivoice", "parler-tts-mini-v1"] }
                             else if lang == "en" { &["parler-tts-mini-v1", "parler-tts-mini-multilingual", "indic-parler-tts", "omnivoice"] }
                             else { &["parler-tts-mini-multilingual", "omnivoice", "parler-tts-mini-v1"] };
        return order.iter().find(|n| have(n)).map(|n| n.to_string())
            .ok_or_else(|| "designing a voice needs Parler-TTS or OmniVoice: download one in Settings > Models".into());
    }
    Ok(tts_default.to_string())
}

// --------------------------------------------------------------------------------------------------------- the API

fn bad(msg: impl Into<String>) -> Response {
    error(StatusCode::BAD_REQUEST, "invalid_request_error", msg)
}

fn unauthorized() -> Response {
    error(StatusCode::UNAUTHORIZED, "authentication_error", "a valid API key is required")
}

/// GET /api/vani
pub async fn overview(State(s): State<AppState>, headers: HeaderMap) -> Response {
    if !crate::api_authorized(&s, &headers) {
        return unauthorized();
    }
    let dir = voices_dir(&s.data_dir);
    Json(json!({"engines": engines(&s).await, "voices": list_voices(&dir), "presets": presets(), "kinds": KINDS,
                "tts_default": s.media.tts_model(), "stt_default": s.media.stt_model(), "consent": CONSENT,
                "available": s.media.available()})).into_response()
}

/// GET /api/vani/voices
pub async fn voices(State(s): State<AppState>, headers: HeaderMap) -> Response {
    if !crate::api_authorized(&s, &headers) {
        return unauthorized();
    }
    Json(json!({"voices": list_voices(&voices_dir(&s.data_dir)), "presets": presets()})).into_response()
}

/// DELETE /api/vani/voices/{id}
pub async fn voice_delete(State(s): State<AppState>, headers: HeaderMap, Path(id): Path<String>) -> Response {
    if !crate::api_authorized(&s, &headers) {
        return unauthorized();
    }
    if crate::foreign_origin(&s, &headers) {
        return crate::not_own_page("voices can be deleted");
    }
    if delete_voice(&voices_dir(&s.data_dir), &id) {
        Json(json!({"deleted": id})).into_response()
    } else {
        error(StatusCode::NOT_FOUND, "not_found", format!("no voice {id}"))
    }
}

/// GET /api/vani/voices/{id}/audio: the reference clip.
pub async fn voice_clip(State(s): State<AppState>, headers: HeaderMap, Path(id): Path<String>) -> Response {
    if !crate::api_authorized(&s, &headers) {
        return unauthorized();
    }
    let dir = voices_dir(&s.data_dir);
    let Some(v) = get_voice(&dir, &id) else { return error(StatusCode::NOT_FOUND, "not_found", format!("no voice {id}")) };
    let Some(b) = voice_audio(&dir, &v) else { return error(StatusCode::NOT_FOUND, "not_found", "the voice's clip is gone") };
    let mime = match v["audio_ext"].as_str().unwrap_or("") { "wav" => "audio/wav", "ogg" => "audio/ogg", "flac" => "audio/flac",
                                                              "webm" => "audio/webm", "mp3" => "audio/mpeg", "m4a" => "audio/mp4", _ => "application/octet-stream" };
    ([(header::CONTENT_TYPE, mime)], Body::from(b)).into_response()
}

/// GET /api/vani/jobs: the Vani jobs, newest first (the batch queue view).
pub async fn jobs(State(s): State<AppState>, headers: HeaderMap) -> Response {
    if !crate::api_authorized(&s, &headers) {
        return unauthorized();
    }
    Json(json!({"jobs": s.media_jobs.newest_of("vani", 64)})).into_response()
}

/// POST /api/vani/jobs
pub async fn submit(State(s): State<AppState>, headers: HeaderMap, Json(req): Json<Value>) -> Response {
    if !crate::api_authorized(&s, &headers) {
        return unauthorized();
    }
    if crate::foreign_origin(&s, &headers) {
        return crate::not_own_page("Vani jobs can be queued");
    }
    if !s.media.available() {
        return error(StatusCode::NOT_IMPLEMENTED, "not_available", "the media engine is not built");
    }
    match queue(&s, req).await {
        Ok(v) => Json(v).into_response(),
        Err(e) => bad(e),
    }
}

fn text_of<'a>(req: &'a Value, k: &str) -> Option<&'a str> {
    req[k].as_str().map(str::trim).filter(|t| !t.is_empty())
}

/// A request checked and queued (the web app, the CLI and the watch folders all come here).
pub async fn queue(s: &AppState, mut req: Value) -> Result<Value, String> {
    let kind = req["kind"].as_str().unwrap_or("").to_string();
    if !KINDS.contains(&kind.as_str()) {
        return Err(format!("kind: one of {}", KINDS.join(", ")));
    }
    let dir = voices_dir(&s.data_dir);
    let engines = engines(s).await;
    let monetised = req["monetised"] == true;
    let language = text_of(&req, "language").filter(|l| *l != "auto").map(str::to_lowercase);
    let voice = match text_of(&req, "voice") {
        Some(v) if kind != "clone" && kind != "design" && kind != "transcribe" =>
            Some(resolve_voice(&dir, v).ok_or_else(|| format!("no voice {v:?} in the library (GET /api/vani/voices)"))?),
        _ => None,
    };
    let what: String = match kind.as_str() {
        "speak" => text_of(&req, "text").ok_or("speak needs \"text\"")?.to_string(),
        "design" => text_of(&req, "description").ok_or("design needs \"description\": the voice in words")?.to_string(),
        "clone" => {
            if req["consent"] != true {
                return Err(format!("{CONSENT} Send \"consent\": true to confirm you have it"));
            }
            text_of(&req, "audio").ok_or("clone needs \"audio\": a clip of the voice (5 to 20 s of one person speaking)")?;
            text_of(&req, "name").ok_or("clone needs \"name\" for the voice")?.to_string()
        }
        "transcribe" => { text_of(&req, "audio").ok_or("transcribe needs \"audio\"")?; "audio".into() }
        "dub" => {
            text_of(&req, "audio").ok_or("dub needs \"audio\": the speech to dub (a WAV, or a job or library id)")?;
            format!("into {}", language.clone().ok_or("dub needs \"language\": the language to dub into")?)
        }
        _ => {
            let text = text_of(&req, "text");
            if text.is_none() && !req["chapters"].as_array().is_some_and(|a| !a.is_empty()) {
                return Err("audiobook needs \"text\" (Markdown: each # heading a chapter) or \"chapters\": [{\"title\", \"text\"}]".into());
            }
            text_of(&req, "title").unwrap_or("audiobook").to_string()
        }
    };
    if kind == "speak" && what.chars().count() > crate::audio_api::MAX_SPEECH_CHARS {
        return Err(format!("text: at most {} characters; make it an audiobook", crate::audio_api::MAX_SPEECH_CHARS));
    }
    if kind == "dub" && req["isolate"] == true && !engines.iter().any(|e| e["name"] == "demucs" && e["downloaded"] == true) {
        return Err(ISOLATION_MISSING.into());
    }
    let engine = pick_engine(&engines, &kind, text_of(&req, "engine"), voice.as_ref(), language.as_deref(), &s.media.tts_model())?;
    if kind != "transcribe" {
        let e = find(&engines, &engine).ok_or_else(|| format!("{engine} is not a speech engine here"))?;
        if e["downloaded"] != true {
            return Err(format!("{engine} is not downloaded: download it in Settings > Models ({} GB)", e["size_gb"]));
        }
        if voice.as_ref().is_some_and(|v| v["kind"] == "clone") && !clones(e["family"].as_str().unwrap_or("")) {
            return Err(format!("{engine} does not speak in a cloned voice; pick Maya 2, Chatterbox or OmniVoice"));
        }
        let lic = e["licence"].clone();
        check_monetised(monetised, &engine, &lic, voice.as_ref())?;
        if kind == "clone" && monetised && req["rights"] != "commercial" {
            return Err("this clone is marked monetised: set \"rights\": \"commercial\" only when the speaker agreed to commercial use".into());
        }
        req["engine"] = json!(engine);
        req["licence"] = lic;
    }
    if let Some(v) = &voice {
        req["voice_record"] = v.clone();
    }
    let label = format!("{kind}: {}", what.chars().take(80).collect::<String>());
    s.media_jobs.submit_vani(if kind == "transcribe" { "whisper" } else { &engine }, &label, &req)
        .map(|mut j| { j["licence"] = req["licence"].clone(); j })
}

// ---------------------------------------------------------------------------------------------------------- the run

static ONE_AT_A_TIME: tokio::sync::Semaphore = tokio::sync::Semaphore::const_new(1);

/// A Vani job's run (media_jobs.rs calls it): its file, the file's type and the job's meta.
pub async fn run_job(s: &AppState, n: u64, req: &Value) -> Result<(String, Vec<u8>, Value), String> {
    let _turn = ONE_AT_A_TIME.acquire().await.map_err(|e| e.to_string())?;
    let kind = req["kind"].as_str().unwrap_or("");
    s.media_jobs.set_meta(n, json!({"now": kind}));
    let r = match kind {
        "speak" => run_speak(s, n, req).await,
        "design" => run_design(s, n, req).await,
        "clone" => run_clone(s, n, req).await,
        "transcribe" => run_transcribe(s, req).await,
        "dub" => run_dub(s, n, req).await,
        "audiobook" => run_audiobook(s, n, req).await,
        k => Err(format!("unknown Vani job kind {k:?}")),
    };
    r.map(|(mime, data, mut meta)| {
        meta["vani"] = json!(kind);
        meta["engine"] = req["engine"].clone();
        meta["licence"] = req["licence"].clone();
        (mime, data, meta)
    })
}

async fn source(s: &AppState, src: &str) -> Result<Vec<u8>, String> {
    if let Some(b) = s.media_jobs.bytes(src) {
        return Ok(b);
    }
    crate::media::load_source(src).await.map_err(|e| format!("{e:#}"))
}

fn b64(b: &[u8]) -> String {
    base64::engine::general_purpose::STANDARD.encode(b)
}

/// The speech request for `text` in `voice` on `engine` (a body for /v1/audio/speech).
pub fn speech_body(s_dir: &std::path::Path, engine: &str, family: &str, voice: Option<&Value>, text: &str, language: Option<&str>,
                   seed: Option<u64>, label: &str) -> Result<Value, String> {
    let mut b = json!({"input": text, "model": engine, "strata_label": label});
    if let Some(l) = language {
        b["language"] = json!(l);
    }
    if let Some(sd) = seed {
        b["seed"] = json!(sd);
    }
    let Some(v) = voice else { return Ok(b) };
    let parler = family.starts_with("parler");
    match v["kind"].as_str().unwrap_or("") {
        "preset" => b["voice"] = v["name"].clone(),
        "design" if parler => b["voice"] = v["description"].clone(),
        "design" | "clone" => {
            if !clones(family) {
                return Err(format!("{engine} does not speak in a cloned voice; pick Maya 2, Chatterbox or OmniVoice"));
            }
            let clip = voice_audio(s_dir, v).ok_or("the voice's reference clip is gone from the library")?;
            b["voice_audio"] = json!(b64(&clip));
            if let Some(t) = v["transcript"].as_str() {
                b["voice_text"] = json!(t);
            }
            // the clip's own language (Maya 2 tags the reference with it; the text may be in another)
            if let Some(l) = v["language"].as_str().filter(|l| !l.is_empty() && *l != "auto") {
                b["voice_language"] = json!(l);
            }
            if v["kind"] == "design" {
                if let Some(d) = v["description"].as_str() {
                    b["voice_description"] = json!(d);
                }
            }
        }
        _ => {}
    }
    Ok(b)
}

pub(crate) async fn family_of(s: &AppState, engine: &str) -> String {
    engines(s).await.iter().find(|e| e["name"] == engine).and_then(|e| e["family"].as_str().map(str::to_string)).unwrap_or_default()
}

pub(crate) async fn speak(s: &AppState, body: Value) -> Result<(Vec<u8>, Value), String> {
    let r = crate::audio_api::speech(State(s.clone()), crate::media_jobs::own_key(s), Json(body)).await;
    let ok = r.status().is_success();
    let info = {
        let hdr = |k: &str| r.headers().get(k).and_then(|v| v.to_str().ok()).map(str::to_string);
        json!({"seconds": hdr("x-strata-seconds").and_then(|v| v.parse::<f64>().ok()), "model": hdr("x-strata-model"),
               "language": hdr("x-strata-language")})
    };
    let bytes = axum::body::to_bytes(r.into_body(), 512 << 20).await.map(|b| b.to_vec()).unwrap_or_default();
    if !ok {
        let v: Value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
        return Err(v["error"]["message"].as_str().map(str::to_string).unwrap_or_else(|| String::from_utf8_lossy(&bytes).into_owned()));
    }
    Ok((bytes, info))
}

/// Whisper over a clip: `format` json | text | srt | vtt | verbose_json; the answer as text (JSON for json formats).
pub async fn transcribe(s: &AppState, audio: &[u8], language: Option<&str>, format: &str) -> Result<String, String> {
    // the chosen speech-to-text model, or another one that is downloaded
    let chosen = s.media.stt_model();
    let all: Vec<Value> = engines(s).await.into_iter().filter(|e| e["task"] == "stt" && e["downloaded"] == true).collect();
    let model = all.iter().find(|m| m["name"] == chosen.as_str()).or(all.first()).and_then(|m| m["name"].as_str().map(str::to_string))
        .unwrap_or(chosen);
    let body = json!({"file": format!("data:application/octet-stream;base64,{}", b64(audio)), "response_format": format,
                      "language": language, "model": model});
    let mut rq = axum::http::Request::builder().method("POST").uri("/v1/audio/transcriptions")
        .header(header::CONTENT_TYPE, "application/json");
    for (k, v) in crate::media_jobs::own_key(s).iter() {
        rq = rq.header(k, v);
    }
    let r = crate::audio_api::transcriptions(State(s.clone()), crate::media_jobs::own_key(s), rq.body(Body::from(body.to_string())).unwrap()).await;
    let ok = r.status().is_success();
    let text = axum::body::to_bytes(r.into_body(), 64 << 20).await.map(|b| String::from_utf8_lossy(&b).into_owned()).unwrap_or_default();
    if !ok {
        let v: Value = serde_json::from_str(&text).unwrap_or(Value::Null);
        return Err(v["error"]["message"].as_str().map(str::to_string).unwrap_or(text));
    }
    Ok(text)
}

fn voice_of(req: &Value) -> Option<&Value> {
    Some(&req["voice_record"]).filter(|v| v.is_object())
}

async fn run_speak(s: &AppState, n: u64, req: &Value) -> Result<(String, Vec<u8>, Value), String> {
    let engine = req["engine"].as_str().unwrap_or("");
    let fam = family_of(s, engine).await;
    let body = speech_body(&voices_dir(&s.data_dir), engine, &fam, voice_of(req), req["text"].as_str().unwrap_or(""),
                           text_of(req, "language").filter(|l| *l != "auto"), req["seed"].as_u64(), &format!("mj-{n}"))?;
    let (wav, info) = speak(s, body).await?;
    Ok(("audio/wav".into(), wav, json!({"seconds_of_audio": info["seconds"], "language": info["language"],
                                        "voice": voice_of(req).map(|v| v["name"].clone())})))
}

async fn run_design(s: &AppState, n: u64, req: &Value) -> Result<(String, Vec<u8>, Value), String> {
    let engine = req["engine"].as_str().unwrap_or("");
    let fam = family_of(s, engine).await;
    let desc = req["description"].as_str().unwrap_or("").trim().to_string();
    let lang = text_of(req, "language").filter(|l| *l != "auto").unwrap_or("en").to_string();
    let line = text_of(req, "text").map(str::to_string).unwrap_or_else(|| sample_line(&lang).to_string());
    let v = json!({"kind": "design", "name": "design", "description": desc});
    let mut body = speech_body(&voices_dir(&s.data_dir), engine, &fam, Some(&v), &line, Some(&lang), req["seed"].as_u64(), &format!("mj-{n}"))?;
    if !fam.starts_with("parler") {
        // OmniVoice designs from the description alone (no clip)
        body.as_object_mut().map(|o| o.remove("voice_audio"));
        body["voice_description"] = json!(desc);
    }
    let (wav, info) = speak(s, body).await?;
    let mut meta = json!({"seconds_of_audio": info["seconds"], "description": desc});
    if req["save"] != false {
        let name = text_of(req, "name").map(str::to_string).unwrap_or_else(|| desc.chars().take(40).collect());
        let rec = save_voice(&voices_dir(&s.data_dir), json!({"name": name, "kind": "design", "engine": engine, "language": lang,
            "description": desc, "transcript": line, "licence": req["licence"], "seed": req["seed"]}), &wav)?;
        meta["voice"] = json!({"id": rec["id"], "name": rec["name"]});
    }
    Ok(("audio/wav".into(), wav, meta))
}

async fn run_clone(s: &AppState, n: u64, req: &Value) -> Result<(String, Vec<u8>, Value), String> {
    let clip = source(s, req["audio"].as_str().unwrap_or("")).await?;
    if clip.len() > 12 << 20 {
        return Err("the clip is over 12 MB: 5 to 20 seconds of one person speaking is enough".into());
    }
    let lang = text_of(req, "language").filter(|l| *l != "auto").map(str::to_string);
    let transcript = match text_of(req, "transcript") {
        Some(t) => t.to_string(),
        None => {
            s.media_jobs.set_meta(n, json!({"now": "transcript"}));
            let t = transcribe(s, &clip, lang.as_deref(), "json").await?;
            serde_json::from_str::<Value>(&t).ok().and_then(|v| v["text"].as_str().map(|x| x.trim().to_string())).unwrap_or_default()
        }
    };
    let commercial = req["rights"] == "commercial";
    let rec = save_voice(&voices_dir(&s.data_dir), json!({"name": req["name"], "kind": "clone", "engine": req["engine"],
        "language": lang.clone().unwrap_or_else(|| crate::langdetect::detect(&transcript).to_string()), "transcript": transcript,
        "consent": true, "rights": if commercial { "commercial" } else { "personal" },
        "licence": if commercial { json!({"commercial": true, "name": "speaker's consent: commercial use"}) }
                   else { json!({"commercial": false, "name": "speaker's consent: personal use only"}) }}), &clip)?;
    let mut meta = json!({"voice": {"id": rec["id"], "name": rec["name"]}, "transcript": rec["transcript"]});
    // a preview in the new voice when asked; else the clip itself is the job's file
    if let Some(p) = text_of(req, "preview_text") {
        s.media_jobs.set_meta(n, json!({"now": "preview"}));
        let engine = req["engine"].as_str().unwrap_or("");
        let fam = family_of(s, engine).await;
        let body = speech_body(&voices_dir(&s.data_dir), engine, &fam, Some(&rec), p, lang.as_deref(), None, &format!("mj-{n}"))?;
        let (wav, info) = speak(s, body).await?;
        meta["seconds_of_audio"] = info["seconds"].clone();
        return Ok(("audio/wav".into(), wav, meta));
    }
    let mime = match audio_ext(&clip) { "wav" => "audio/wav", "ogg" => "audio/ogg", "flac" => "audio/flac", "webm" => "audio/webm",
                                        "mp3" => "audio/mpeg", _ => "audio/mp4" };
    Ok((mime.into(), clip, meta))
}

async fn run_transcribe(s: &AppState, req: &Value) -> Result<(String, Vec<u8>, Value), String> {
    let audio = source(s, req["audio"].as_str().unwrap_or("")).await?;
    let format = match req["format"].as_str().unwrap_or("text") { f @ ("text" | "srt" | "vtt" | "json" | "verbose_json") => f, _ => "text" };
    let lang = text_of(req, "language").filter(|l| *l != "auto");
    let mime = match format { "srt" => "application/x-subrip", "vtt" => "text/vtt", "json" | "verbose_json" => "application/json", _ => "text/plain" };
    if req["diarize"] == true {
        // who speaks when: Whisper's segments, then a speaker label for each (the media engine's diarize op)
        let t = transcribe(s, &audio, lang, "verbose_json").await?;
        let mut v: Value = serde_json::from_str(&t).map_err(|e| format!("the transcript: {e}"))?;
        let segs = v["segments"].as_array().cloned().unwrap_or_default();
        let labels = diarize(s, &audio, &segs, req["speakers"].as_u64()).await?;
        let speakers = labels.iter().copied().max().map(|m| m + 1).unwrap_or(0);
        if let Some(a) = v["segments"].as_array_mut() {
            for (g, l) in a.iter_mut().zip(&labels) {
                g["speaker"] = json!(speaker_name(*l));
            }
        }
        let out = speaker_transcript(&v["segments"], format, &v);
        return Ok((mime.into(), out.into_bytes(), json!({"format": format, "speakers": speakers, "diarized": true})));
    }
    let out = transcribe(s, &audio, lang, format).await?;
    let words = if format == "text" { out.split_whitespace().count() } else { 0 };
    Ok((mime.into(), out.into_bytes(), json!({"format": format, "words": words})))
}

pub fn speaker_name(l: usize) -> String {
    format!("S{}", l + 1)
}

/// The speaker label of each Whisper segment (0, 1, … in order of first appearance).
async fn diarize(s: &AppState, audio: &[u8], segs: &[Value], speakers: Option<u64>) -> Result<Vec<usize>, String> {
    if segs.is_empty() {
        return Ok(Vec::new());
    }
    let segments: Vec<Value> = segs.iter().map(|g| json!({"start": g["start"], "end": g["end"]})).collect();
    let mut cmd = json!({"op": "diarize", "audio": b64(audio), "segments": segments});
    if let Some(n) = speakers.filter(|n| *n > 0) {
        cmd["speakers"] = json!(n);
    }
    let r = s.media.call(cmd, |_| {}).await.map_err(|e| format!("speaker diarization: {e:#}"))?;
    let labels: Vec<usize> = r["labels"].as_array().map(|a| a.iter().map(|x| x.as_u64().unwrap_or(0) as usize).collect()).unwrap_or_default();
    if labels.len() != segs.len() {
        return Err("speaker diarization: the labels do not match the segments".into());
    }
    Ok(labels)
}

fn stamp(t: f64, sep: char) -> String {
    let ms = (t * 1000.0).round() as u64;
    format!("{:02}:{:02}:{:02}{sep}{:03}", ms / 3_600_000, ms / 60_000 % 60, ms / 1000 % 60, ms % 1000)
}

/// A diarized transcript as text ("S1: …" per turn), SRT/VTT ("[S1] …") or JSON (segments with "speaker").
pub fn speaker_transcript(segs: &Value, format: &str, whole: &Value) -> String {
    let a = segs.as_array().cloned().unwrap_or_default();
    match format {
        "json" | "verbose_json" => {
            let mut w = whole.clone();
            w["segments"] = json!(a);
            serde_json::to_string_pretty(&w).unwrap_or_default()
        }
        "srt" | "vtt" => {
            let sep = if format == "vtt" { '.' } else { ',' };
            let mut out = if format == "vtt" { "WEBVTT\n\n".to_string() } else { String::new() };
            for (i, g) in a.iter().enumerate() {
                if format == "srt" {
                    out.push_str(&format!("{}\n", i + 1));
                }
                out.push_str(&format!("{} --> {}\n[{}] {}\n\n", stamp(g["start"].as_f64().unwrap_or(0.0), sep),
                                      stamp(g["end"].as_f64().unwrap_or(0.0), sep), g["speaker"].as_str().unwrap_or("S1"),
                                      g["text"].as_str().unwrap_or("").trim()));
            }
            out
        }
        _ => {
            // one line per turn: consecutive segments of one speaker joined
            let mut out: Vec<(String, String)> = Vec::new();
            for g in &a {
                let sp = g["speaker"].as_str().unwrap_or("S1").to_string();
                let t = g["text"].as_str().unwrap_or("").trim().to_string();
                match out.last_mut() {
                    Some((p, txt)) if *p == sp => { txt.push(' '); txt.push_str(&t); }
                    _ => out.push((sp, t)),
                }
            }
            out.iter().map(|(p, t)| format!("{p}: {t}")).collect::<Vec<_>>().join("\n") + "\n"
        }
    }
}

/// The lines translated by the loaded text model, one for one (the source when they are already in `language`).
async fn translate(s: &AppState, lines: &[String], language: &str) -> Result<Vec<String>, String> {
    let name = crate::audio_api::language_name(language);
    let ask = json!({"messages": [
        {"role": "system", "content": format!("You translate subtitles into {name}. Answer with only a JSON array of strings: one translation for each \
            input line, in the same order, the same number of lines, natural spoken {name}, about as long as the original.")},
        {"role": "user", "content": serde_json::to_string(lines).unwrap_or_default()}], "temperature": 0.2, "max_tokens": 4096});
    let r = crate::openai::chat(State(s.clone()), crate::media_jobs::own_key(s), Json(ask)).await;
    let ok = r.status().is_success();
    let b = axum::body::to_bytes(r.into_body(), 16 << 20).await.map(|b| b.to_vec()).unwrap_or_default();
    let v: Value = serde_json::from_slice(&b).unwrap_or(Value::Null);
    if !ok {
        return Err(format!("the translation: {}", v["error"]["message"].as_str().unwrap_or("the text model did not answer")));
    }
    let text = v["choices"][0]["message"]["content"].as_str().unwrap_or("");
    parse_lines(text, lines.len()).ok_or_else(|| format!("the text model's translation did not come back as {} lines; send \"lines\" yourself", lines.len()))
}

/// A JSON array of `n` strings somewhere in a model's answer.
pub fn parse_lines(text: &str, n: usize) -> Option<Vec<String>> {
    let (a, b) = (text.find('[')?, text.rfind(']')?);
    let v: Vec<String> = serde_json::from_str::<Vec<Value>>(text.get(a..=b)?).ok()?.into_iter()
        .map(|x| x.as_str().map(str::to_string).unwrap_or_else(|| x.to_string())).collect();
    (v.len() == n).then_some(v)
}

async fn run_dub(s: &AppState, n: u64, req: &Value) -> Result<(String, Vec<u8>, Value), String> {
    let audio = source(s, req["audio"].as_str().unwrap_or("")).await?;
    let target = text_of(req, "language").unwrap_or("en").to_lowercase();
    // the voice taken out of the music first (Demucs): Whisper hears the voice alone, and the music stays under the
    // new voice (unless a background was given)
    let mut isolated_bg: Option<Vec<u8>> = None;
    let audio = if req["isolate"] == true {
        s.media_jobs.set_meta(n, json!({"now": "isolating the voice"}));
        let r = s.media.call(json!({"op": "separate", "audio": b64(&audio)}), |_| {}).await.map_err(|e| format!("vocal isolation: {e:#}"))?;
        let dec = |k: &str| base64::engine::general_purpose::STANDARD.decode(r[k].as_str().unwrap_or("")).map_err(|e| format!("vocal isolation: {e}"));
        isolated_bg = Some(dec("background")?);
        dec("vocals")?
    } else {
        audio
    };
    s.media_jobs.set_meta(n, json!({"now": "transcript"}));
    let t = transcribe(s, &audio, text_of(req, "source_language"), "verbose_json").await?;
    let tv: Value = serde_json::from_str(&t).map_err(|e| format!("the transcript: {e}"))?;
    let segs: Vec<(f64, f64, String)> = tv["segments"].as_array().into_iter().flatten()
        .map(|g| (g["start"].as_f64().unwrap_or(0.0), g["end"].as_f64().unwrap_or(0.0), g["text"].as_str().unwrap_or("").trim().to_string()))
        .filter(|g| !g.2.is_empty()).collect();
    if segs.is_empty() {
        return Err("no speech was heard in the audio".into());
    }
    let source_text: Vec<String> = segs.iter().map(|g| g.2.clone()).collect();
    let lines: Vec<String> = match req["lines"].as_array() {
        Some(a) => {
            let l: Vec<String> = a.iter().filter_map(|x| x.as_str().map(str::to_string)).collect();
            if l.len() != segs.len() {
                return Err(format!("lines: {} given for {} heard lines; the transcript is in the error's meta", l.len(), segs.len()));
            }
            l
        }
        None if tv["language"].as_str() == Some(target.as_str()) => source_text.clone(),
        None => {
            s.media_jobs.set_meta(n, json!({"now": "translation"}));
            translate(s, &source_text, &target).await?
        }
    };
    let engine = req["engine"].as_str().unwrap_or("");
    let fam = family_of(s, engine).await;
    let dir = voices_dir(&s.data_dir);
    // several speakers: a label per heard line, and each speaker's own voice ("voices": {"S1": …, "S2": …})
    let speakers: Vec<String> = if req["diarize"] == true {
        s.media_jobs.set_meta(n, json!({"now": "speakers"}));
        let segv: Vec<Value> = segs.iter().map(|g| json!({"start": g.0, "end": g.1})).collect();
        diarize(s, &audio, &segv, req["speakers"].as_u64()).await?.into_iter().map(speaker_name).collect()
    } else {
        vec!["S1".to_string(); segs.len()]
    };
    let mut per_speaker: std::collections::HashMap<String, Value> = std::collections::HashMap::new();
    if let Some(m) = req["voices"].as_object() {
        for (k, v) in m {
            let name = v.as_str().unwrap_or("");
            let rec = resolve_voice(&dir, name).ok_or_else(|| format!("voices.{k}: no voice {name:?} in the library"))?;
            if rec["kind"] == "clone" && !clones(&fam) {
                return Err(format!("voices.{k}: {engine} does not speak in a cloned voice"));
            }
            if req["monetised"] == true && rec["licence"]["commercial"] == false {
                return Err(format!("voices.{k}: {name:?} is not cleared for commercial use; this job is marked monetised"));
            }
            per_speaker.insert(k.clone(), rec);
        }
    }
    let mut takes = Vec::new();
    for (i, l) in lines.iter().enumerate() {
        s.media_jobs.set_meta(n, json!({"now": "speech", "part": i + 1, "parts": lines.len()}));
        let v = per_speaker.get(&speakers[i]).or(voice_of(req));
        let body = speech_body(&dir, engine, &fam, v, l, Some(&target), req["seed"].as_u64(), &format!("mj-{n}"))?;
        let (wav, _) = speak(s, body).await.map_err(|e| format!("line {}: {e}", i + 1))?;
        takes.push(json!(format!("data:audio/wav;base64,{}", b64(&wav))));
    }
    s.media_jobs.set_meta(n, json!({"now": "mix"}));
    let dlines: Vec<Value> = segs.iter().zip(&lines).zip(&speakers)
        .map(|((g, l), sp)| json!({"speaker": sp, "text": l, "t0": g.0, "dur": (g.1 - g.0).max(0.1)})).collect();
    let mut dreq = json!({"lines": dlines, "takes": takes, "language": target});
    if let Some(bg) = text_of(req, "background") {
        let b = source(s, bg).await?;
        dreq["stems"] = json!(format!("data:audio/wav;base64,{}", b64(&b)));
    } else if let Some(b) = &isolated_bg {
        dreq["stems"] = json!(format!("data:audio/wav;base64,{}", b64(b)));
    }
    let out = crate::media_dub::build(s, &dreq, false).await?;
    let raw = out["soundtrack"].as_str().unwrap_or("").split_once(";base64,").map(|(_, b)| b).unwrap_or("");
    let wav = base64::engine::general_purpose::STANDARD.decode(raw.trim_end_matches(';')).map_err(|e| format!("the soundtrack: {e}"))?;
    let pairs: Vec<Value> = source_text.iter().zip(&lines).zip(&segs).zip(&speakers)
        .map(|(((a, b), g), sp)| json!({"t0": g.0, "speaker": sp, "source": a, "dub": b})).collect();
    Ok(("audio/wav".into(), wav, json!({"seconds_of_audio": out["seconds"], "report": out["report"], "lines": pairs,
                                        "source_language": tv["language"], "language": target})))
}

/// The audiobook's chapters as production parts (each chapter one or more speech parts, its title on the first).
pub fn audiobook_parts(req: &Value) -> Result<Vec<(String, String)>, String> {
    let title = text_of(req, "title").unwrap_or("Chapter 1");
    let chapters: Vec<(String, String)> = match req["chapters"].as_array() {
        Some(a) if !a.is_empty() => a.iter().enumerate().map(|(i, c)| (
            c["title"].as_str().map(str::trim).filter(|t| !t.is_empty()).map(str::to_string).unwrap_or_else(|| format!("Chapter {}", i + 1)),
            plain(c["text"].as_str().unwrap_or("")))).filter(|c| !c.1.is_empty()).collect(),
        _ => chapters_of(req["text"].as_str().unwrap_or(""), title),
    };
    if chapters.is_empty() {
        return Err("the audiobook has no text".into());
    }
    let mut parts = Vec::new();
    for (t, body) in chapters {
        let pieces = split_text(&body, 4000);
        let k = pieces.len();
        for (j, p) in pieces.into_iter().enumerate() {
            parts.push((if k == 1 { t.clone() } else { format!("{t} ({}/{k})", j + 1) }, p));
        }
    }
    if parts.len() > crate::production::MAX_PARTS {
        return Err(format!("{} parts: an audiobook is at most {} parts of up to 4,000 characters; split the book", parts.len(), crate::production::MAX_PARTS));
    }
    Ok(parts)
}

async fn run_audiobook(s: &AppState, n: u64, req: &Value) -> Result<(String, Vec<u8>, Value), String> {
    let parts = audiobook_parts(req)?;
    let engine = req["engine"].as_str().unwrap_or("");
    let fam = family_of(s, engine).await;
    let dir = voices_dir(&s.data_dir);
    let lang = text_of(req, "language").filter(|l| *l != "auto");
    let mut plan_parts = Vec::new();
    for (t, p) in &parts {
        let mut b = speech_body(&dir, engine, &fam, voice_of(req), p, lang, req["seed"].as_u64().or(Some(0)), &format!("mj-{n}"))?;
        b["title"] = json!(t);
        plan_parts.push(json!({"speak": b}));
    }
    let plan = json!({"name": text_of(req, "title").unwrap_or("audiobook"), "parts": plan_parts,
                      "crossfade_s": req["crossfade_s"].as_f64().unwrap_or(0.0), "captions": req["captions"] == true,
                      "language": lang});
    let (mime, wav, mut meta) = crate::media_jobs::run_production(s, n, &plan).await?;
    meta["title"] = json!(text_of(req, "title").unwrap_or("audiobook"));
    Ok((mime, wav, meta))
}

// ------------------------------------------------------------------------------------------- batches and watch folders

/// POST /api/vani/batch `{"items": [{"kind", …}, …]}` (or `{"texts": ["…"], "voice", "engine", …}`): each item checked
/// and queued in order (they run one at a time). Returns each item's job, or why it was not queued.
pub async fn batch(State(s): State<AppState>, headers: HeaderMap, Json(req): Json<Value>) -> Response {
    if !crate::api_authorized(&s, &headers) {
        return unauthorized();
    }
    if crate::foreign_origin(&s, &headers) {
        return crate::not_own_page("Vani jobs can be queued");
    }
    let items = batch_items(&req);
    if items.is_empty() || items.len() > 200 {
        return bad("items: 1 to 200 jobs (or \"texts\": a list of texts to speak)");
    }
    let mut out = Vec::new();
    for it in items {
        out.push(match queue(&s, it).await {
            Ok(j) => json!({"ok": true, "job": j}),
            Err(e) => json!({"ok": false, "error": e}),
        });
    }
    let queued = out.iter().filter(|x| x["ok"] == true).count();
    Json(json!({"queued": queued, "items": out})).into_response()
}

/// A batch's items: given as they are, or texts to speak with the shared settings.
pub fn batch_items(req: &Value) -> Vec<Value> {
    if let Some(a) = req["items"].as_array() {
        return a.clone();
    }
    let shared: serde_json::Map<String, Value> = req.as_object().map(|o| o.iter().filter(|(k, _)| *k != "texts")
        .map(|(k, v)| (k.clone(), v.clone())).collect()).unwrap_or_default();
    req["texts"].as_array().map(|a| a.iter().filter_map(|t| t.as_str()).map(|t| {
        let mut v = Value::Object(shared.clone());
        v["kind"] = json!(if t.chars().count() > 4000 || t.lines().any(|l| l.starts_with("# ")) { "audiobook" } else { "speak" });
        v["text"] = json!(t);
        v
    }).collect()).unwrap_or_default()
}

fn watch_file(data: &std::path::Path) -> PathBuf {
    data.join("vani").join("watch.json")
}

/// The watch folders and what each has made: `{"watches": [...], "seen": {path: {mtime, size, job, out, state}}}`.
pub fn watch_load(data: &std::path::Path) -> Value {
    std::fs::read(watch_file(data)).ok().and_then(|b| serde_json::from_slice(&b).ok())
        .unwrap_or_else(|| json!({"watches": [], "seen": {}}))
}

fn watch_save(data: &std::path::Path, v: &Value) {
    let f = watch_file(data);
    if let Some(p) = f.parent() {
        let _ = std::fs::create_dir_all(p);
    }
    let _ = std::fs::write(f, serde_json::to_vec_pretty(v).unwrap_or_default());
}

static WATCH_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

/// A watch's folders checked: both inside the server's Workshop folders.
fn watch_paths(folder: &str, out: Option<&str>) -> Result<(PathBuf, PathBuf), String> {
    let ws = crate::workshop::get().ok_or("watch folders need the Workshop's folders (the server has none)")?;
    let dir = ws.allowed(folder, true)?;
    if !dir.is_dir() {
        return Err(format!("{folder} is not a folder"));
    }
    let out = match out.map(str::trim).filter(|o| !o.is_empty()) {
        Some(o) => ws.allowed(o, false)?,
        None => ws.allowed(&dir.join("vani-audio").display().to_string(), false)?,
    };
    Ok((dir, out))
}

/// GET /api/vani/watch
pub async fn watch_get(State(s): State<AppState>, headers: HeaderMap) -> Response {
    if !crate::authorized(&s, &headers) {
        return unauthorized();
    }
    let v = watch_load(&s.data_dir);
    let roots: Vec<String> = crate::workshop::get().map(|w| w.roots().iter().map(|r| r.display().to_string()).collect()).unwrap_or_default();
    Json(json!({"watches": v["watches"], "files": v["seen"], "allowed": roots})).into_response()
}

/// POST /api/vani/watch `{"folder", "out"?, "voice"?, "engine"?, "language"?, "monetised"?}`: text (.txt) and
/// Markdown (.md) files put in the folder become audio in `out` (default <folder>/vani-audio), in the chosen voice.
pub async fn watch_post(State(s): State<AppState>, headers: HeaderMap, Json(req): Json<Value>) -> Response {
    if !crate::authorized(&s, &headers) {
        return unauthorized();
    }
    if crate::foreign_origin(&s, &headers) {
        return crate::not_own_page("watch folders can be set");
    }
    let Some(folder) = text_of(&req, "folder") else { return bad("folder: a folder inside the Workshop's folders") };
    let (dir, out) = match watch_paths(folder, text_of(&req, "out")) {
        Ok(x) => x,
        Err(e) => return bad(e),
    };
    // the voice and engine are checked now, as a job would be
    let engines = engines(&s).await;
    let vdir = voices_dir(&s.data_dir);
    let voice = match text_of(&req, "voice") {
        Some(v) => match resolve_voice(&vdir, v) { Some(x) => Some(x), None => return bad(format!("no voice {v:?} in the library")) },
        None => None,
    };
    let engine = match pick_engine(&engines, "speak", text_of(&req, "engine"), voice.as_ref(), text_of(&req, "language"), &s.media.tts_model()) {
        Ok(e) => e,
        Err(e) => return bad(e),
    };
    if let Some(e) = find(&engines, &engine) {
        if let Err(why) = check_monetised(req["monetised"] == true, &engine, &e["licence"], voice.as_ref()) {
            return bad(why);
        }
    }
    let _g = WATCH_LOCK.lock().await;
    let mut v = watch_load(&s.data_dir);
    let id = format!("w{}", crate::now());
    let w = json!({"id": id, "folder": dir, "out": out, "voice": req["voice"], "engine": req["engine"], "language": req["language"],
                   "monetised": req["monetised"] == true, "created": crate::now()});
    if let Some(a) = v["watches"].as_array_mut() {
        if a.iter().any(|x| x["folder"] == json!(dir)) {
            return bad(format!("{} is already watched", dir.display()));
        }
        a.push(w.clone());
    }
    watch_save(&s.data_dir, &v);
    Json(w).into_response()
}

/// DELETE /api/vani/watch/{id}
pub async fn watch_delete(State(s): State<AppState>, headers: HeaderMap, Path(id): Path<String>) -> Response {
    if !crate::authorized(&s, &headers) {
        return unauthorized();
    }
    if crate::foreign_origin(&s, &headers) {
        return crate::not_own_page("watch folders can be removed");
    }
    let _g = WATCH_LOCK.lock().await;
    let mut v = watch_load(&s.data_dir);
    let before = v["watches"].as_array().map(Vec::len).unwrap_or(0);
    if let Some(a) = v["watches"].as_array_mut() {
        a.retain(|w| w["id"] != id.as_str());
    }
    if v["watches"].as_array().map(Vec::len).unwrap_or(0) == before {
        return error(StatusCode::NOT_FOUND, "not_found", format!("no watch {id}"));
    }
    watch_save(&s.data_dir, &v);
    Json(json!({"deleted": id})).into_response()
}

/// The text and Markdown files of a folder (not in sub-folders), with their modification time and size.
pub fn watch_candidates(dir: &std::path::Path) -> Vec<(PathBuf, u64, u64)> {
    let mut v: Vec<(PathBuf, u64, u64)> = std::fs::read_dir(dir).into_iter().flatten().flatten()
        // the entry itself, not where a symlink points: a link could lead out of the Workshop's folders
        .filter(|e| e.file_type().is_ok_and(|t| t.is_file()))
        .filter(|e| e.path().extension().and_then(|x| x.to_str()).is_some_and(|x| matches!(x.to_ascii_lowercase().as_str(), "txt" | "md")))
        .filter_map(|e| {
            let m = e.metadata().ok()?;
            let t = m.modified().ok()?.duration_since(std::time::UNIX_EPOCH).ok()?.as_secs();
            Some((e.path(), t, m.len()))
        })
        .collect();
    v.sort();
    v
}

/// One pass over the watch folders: new or changed files queued; finished jobs' audio written to their out folder.
pub async fn watch_tick(s: &AppState) {
    let _g = WATCH_LOCK.lock().await;
    let mut v = watch_load(&s.data_dir);
    let watches = v["watches"].as_array().cloned().unwrap_or_default();
    let now = crate::now();
    let mut changed = false;
    for w in &watches {
        let (Some(folder), Some(out)) = (w["folder"].as_str(), w["out"].as_str()) else { continue };
        // checked again each time: the Workshop's folders may have changed since the watch was made
        let Ok((dir, out)) = watch_paths(folder, Some(out)) else { continue };
        for (path, mtime, size) in watch_candidates(&dir) {
            let key = path.display().to_string();
            let seen = &v["seen"][&key];
            if seen["mtime"] == mtime && seen["size"] == size {
                continue;
            }
            // still being written: the next pass takes it
            if now.saturating_sub(mtime) < 2 || size > 2 << 20 {
                continue;
            }
            let text = std::fs::read_to_string(&path).unwrap_or_default();
            let stem = path.file_stem().and_then(|x| x.to_str()).unwrap_or("text").to_string();
            let mut req = json!({"text": text, "title": stem, "watch": w["id"]});
            for k in ["voice", "engine", "language", "monetised"] {
                if !w[k].is_null() {
                    req[k] = w[k].clone();
                }
            }
            let md = path.extension().is_some_and(|x| x.eq_ignore_ascii_case("md"));
            req["kind"] = json!(if md || text.chars().count() > 4000 { "audiobook" } else { "speak" });
            let target = out.join(format!("{stem}.wav"));
            let entry = match queue(s, req).await {
                Ok(j) => json!({"mtime": mtime, "size": size, "job": j["id"], "out": target, "state": "queued"}),
                Err(e) => json!({"mtime": mtime, "size": size, "state": "error", "error": e}),
            };
            v["seen"][&key] = entry;
            changed = true;
        }
    }
    // finished jobs: their audio written beside the others
    let keys: Vec<String> = v["seen"].as_object().map(|o| o.keys().cloned().collect()).unwrap_or_default();
    for k in keys {
        let e = v["seen"][&k].clone();
        if e["state"] != "queued" {
            continue;
        }
        let Some(id) = e["job"].as_str() else { continue };
        match s.media_jobs.status(id).map(|j| j["state"].as_str().unwrap_or("").to_string()).as_deref() {
            Some("done") => {
                let out = e["out"].as_str().unwrap_or("");
                let written = crate::workshop::get().ok_or("no Workshop folders".to_string())
                    .and_then(|ws| ws.allowed(out, false))
                    .and_then(|p| s.media_jobs.bytes(id).ok_or("the job's file is gone".to_string()).and_then(|b| std::fs::write(&p, b).map_err(|e| e.to_string())));
                v["seen"][&k]["state"] = json!(if written.is_ok() { "done" } else { "error" });
                if let Err(why) = written {
                    v["seen"][&k]["error"] = json!(why);
                }
                changed = true;
            }
            Some("error") | None => {
                v["seen"][&k]["state"] = json!("error");
                v["seen"][&k]["error"] = json!(s.media_jobs.status(id).and_then(|j| j["error"].as_str().map(str::to_string))
                    .unwrap_or_else(|| "the job is gone".into()));
                changed = true;
            }
            _ => {}
        }
    }
    if changed {
        watch_save(&s.data_dir, &v);
    }
}

/// The watch folders' loop (every 10 s; AM2_VANI_WATCH_SECS for the tests).
pub fn start_watch(s: AppState) {
    let every = std::env::var("AM2_VANI_WATCH_SECS").ok().and_then(|v| v.parse::<u64>().ok()).unwrap_or(10).max(1);
    tokio::spawn(async move {
        loop {
            tokio::time::sleep(std::time::Duration::from_secs(every)).await;
            if watch_load(&s.data_dir)["watches"].as_array().is_some_and(|a| !a.is_empty()) {
                watch_tick(&s).await;
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn licences_are_flagged() {
        assert_eq!(licence_of("parler-tts-mini-v1", Some("Apache-2.0"))["commercial"], true);
        assert_eq!(licence_of("chatterbox-turbo", Some("MIT"))["commercial"], true);
        // OmniVoice's weights are non-commercial even if a catalog said otherwise
        let o = licence_of("omnivoice", Some("Apache-2.0"));
        assert_eq!(o["commercial"], false);
        assert!(o["name"].as_str().unwrap().contains("CC-BY-NC"));
        assert!(o["name"].as_str().unwrap().contains("Higgs"));
        // Maya 2 Native: Apache-2.0 weights and code, commercial
        assert_eq!(licence_of("maya2", Some("Apache-2.0"))["commercial"], true);
        assert_eq!(licence_of("f5-tts-v1", None)["commercial"], false);
        assert_eq!(licence_of("someone-tts", Some("CC-BY-NC-4.0"))["commercial"], false);
        assert_eq!(licence_of("someone-tts", None)["commercial"], false, "unknown is non-commercial");
    }

    #[test]
    fn monetised_jobs_refuse_non_commercial_engines_and_voices() {
        let nc = licence_of("omnivoice", None);
        let c = licence_of("parler-tts-mini-v1", Some("Apache-2.0"));
        assert!(check_monetised(false, "omnivoice", &nc, None).is_ok());
        let e = check_monetised(true, "omnivoice", &nc, None).unwrap_err();
        assert!(e.contains("omnivoice") && e.contains("monetised"), "{e}");
        assert!(check_monetised(true, "parler-tts-mini-v1", &c, None).is_ok());
        let personal = json!({"name": "Asha", "licence": {"commercial": false, "name": "speaker's consent: personal use only"}});
        assert!(check_monetised(true, "parler-tts-mini-v1", &c, Some(&personal)).unwrap_err().contains("Asha"));
        assert!(check_monetised(true, "parler-tts-mini-v1", &c, Some(&preset("laura", "female"))).is_ok());
    }

    #[test]
    fn voice_ids_name_files_safely() {
        assert!(valid_id("v-0a1b2c3d4e5f"));
        for bad in ["v-../../etc", "v-ABCDEF", "x-123456", "v-12", "preset:laura", "v-0a1b2c/../x"] {
            assert!(!valid_id(bad), "{bad}");
        }
    }

    #[test]
    fn the_library_saves_resolves_and_deletes() {
        let dir = std::env::temp_dir().join(format!("vani-lib-{}-{}", std::process::id(), rand::random::<u32>()));
        let wav = crate::production::wav(&vec![0.0f32; 960]);
        let v = save_voice(&dir, json!({"name": "Asha", "kind": "clone", "engine": "chatterbox-multilingual", "transcript": "hi"}), &wav).unwrap();
        let id = v["id"].as_str().unwrap().to_string();
        assert!(valid_id(&id));
        assert_eq!(v["audio_ext"], "wav");
        assert_eq!(resolve_voice(&dir, &id).unwrap()["name"], "Asha");
        assert_eq!(resolve_voice(&dir, "asha").unwrap()["id"], id.as_str(), "by name, any case");
        assert_eq!(resolve_voice(&dir, "laura").unwrap()["kind"], "preset");
        assert_eq!(resolve_voice(&dir, "preset:jon").unwrap()["gender"], "male");
        assert!(resolve_voice(&dir, "nobody").is_none());
        assert_eq!(voice_audio(&dir, &v).unwrap(), wav);
        assert_eq!(list_voices(&dir).len(), 1);
        assert!(delete_voice(&dir, &id));
        assert!(list_voices(&dir).is_empty());
        assert!(!delete_voice(&dir, "v-../../x"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn markdown_books_become_chapters() {
        let book = "Some words before.\n\n# The River\nIt *flowed* past [the mill](http://x).\n\n- a list item\n\n## Night\n`Quiet` now.\n### a sub-heading stays text\n";
        let c = chapters_of(book, "Book");
        assert_eq!(c.len(), 3, "{c:?}");
        assert_eq!(c[0].0, "Opening");
        assert_eq!(c[1].0, "The River");
        assert_eq!(c[1].1, "It flowed past the mill.\n\na list item");
        assert_eq!(c[2].0, "Night");
        assert!(c[2].1.contains("Quiet now.") && c[2].1.contains("sub-heading"));
        let one = chapters_of("Just one paragraph.", "My story");
        assert_eq!(one, vec![("My story".to_string(), "Just one paragraph.".to_string())]);
    }

    #[test]
    fn long_text_splits_at_sentences() {
        let s = "One sentence here. Another one there! A third? ".repeat(40);
        let parts = split_text(&s, 200);
        assert!(parts.len() > 1);
        assert!(parts.iter().all(|p| p.chars().count() <= 200), "{parts:?}");
        assert!(parts.iter().all(|p| p.ends_with(['.', '!', '?'])));
        assert_eq!(parts.join(" ").split_whitespace().count(), s.split_whitespace().count(), "no words lost");
        let hindi = "यह पहला वाक्य है। यह दूसरा वाक्य है। ".repeat(30);
        assert!(split_text(&hindi, 100).iter().all(|p| p.ends_with('।')));
    }

    #[test]
    fn audiobook_parts_keep_chapter_titles() {
        let p = audiobook_parts(&json!({"chapters": [{"title": "One", "text": "Hello."}, {"text": "World."}, {"title": "Empty", "text": " "}]})).unwrap();
        assert_eq!(p, vec![("One".into(), "Hello.".into()), ("Chapter 2".into(), "World.".into())]);
        let long = audiobook_parts(&json!({"text": format!("# Big\n{}", "A sentence of words. ".repeat(400))})).unwrap();
        assert!(long.len() >= 2 && long[0].0 == "Big (1/3)", "{:?}", long.iter().map(|x| &x.0).collect::<Vec<_>>());
        assert!(audiobook_parts(&json!({"text": ""})).is_err());
    }

    #[test]
    fn translations_are_read_from_a_json_array() {
        assert_eq!(parse_lines("Sure:\n[\"नमस्ते\", \"दुनिया\"]", 2), Some(vec!["नमस्ते".into(), "दुनिया".into()]));
        assert_eq!(parse_lines("[\"a\"]", 2), None);
        assert_eq!(parse_lines("no json", 1), None);
    }

    fn eng(name: &str, family: &str, task: &str, downloaded: bool) -> Value {
        json!({"name": name, "family": family, "task": task, "downloaded": downloaded, "licence": licence_of(name, Some("MIT"))})
    }

    #[test]
    fn engines_are_picked_for_what_the_job_does() {
        let all = vec![eng("parler-tts-mini-v1", "parler-tts", "tts", true), eng("indic-parler-tts", "parler-tts-hf", "tts", true),
                       eng("chatterbox-turbo", "chatterbox", "tts", true), eng("chatterbox-multilingual", "chatterbox", "tts", true),
                       eng("omnivoice", "omnivoice", "tts", false), eng("whisper-base", "whisper", "stt", true)];
        let clone = json!({"kind": "clone", "engine": "chatterbox-multilingual"});
        assert_eq!(pick_engine(&all, "speak", None, None, None, "parler-tts-mini-v1").unwrap(), "parler-tts-mini-v1");
        assert_eq!(pick_engine(&all, "speak", None, Some(&clone), Some("hi"), "parler-tts-mini-v1").unwrap(), "chatterbox-multilingual");
        assert_eq!(pick_engine(&all, "clone", None, None, Some("en"), "x").unwrap(), "chatterbox-turbo");
        assert_eq!(pick_engine(&all, "design", None, None, Some("ml"), "x").unwrap(), "indic-parler-tts");
        assert_eq!(pick_engine(&all, "design", None, None, Some("en"), "x").unwrap(), "parler-tts-mini-v1");
        assert!(pick_engine(&all, "speak", Some("whisper-base"), None, None, "x").is_err());
        assert!(pick_engine(&all, "speak", Some("nope"), None, None, "x").is_err());
        let none = vec![eng("parler-tts-mini-v1", "parler-tts", "tts", true)];
        assert!(pick_engine(&none, "clone", None, None, None, "x").unwrap_err().contains("clones"));
        // Maya 2 Native clones first in the Indic languages, after Chatterbox in English, not at all elsewhere
        let mut with = all.clone();
        with.push(eng("maya2", "maya2", "tts", true));
        assert_eq!(pick_engine(&with, "clone", None, None, Some("hi"), "x").unwrap(), "maya2");
        assert_eq!(pick_engine(&with, "clone", None, None, Some("ml"), "x").unwrap(), "maya2");
        assert_eq!(pick_engine(&with, "clone", None, None, Some("en"), "x").unwrap(), "chatterbox-turbo");
        assert_eq!(pick_engine(&with, "clone", None, None, Some("es"), "x").unwrap(), "chatterbox-multilingual");
        let only = vec![eng("maya2", "maya2", "tts", true)];
        assert_eq!(pick_engine(&only, "clone", None, None, Some("en"), "x").unwrap(), "maya2");
        assert!(pick_engine(&only, "clone", None, None, Some("es"), "x").is_err());
        assert_eq!(pick_engine(&with, "speak", None, Some(&json!({"kind": "clone"})), Some("ta"), "x").unwrap(), "maya2");
        assert!(clones("maya2"));
    }

    #[test]
    fn speech_bodies_carry_the_voice_the_engine_reads() {
        let dir = std::env::temp_dir().join(format!("vani-body-{}-{}", std::process::id(), rand::random::<u32>()));
        let wav = crate::production::wav(&vec![0.0f32; 480]);
        let cl = save_voice(&dir, json!({"name": "Ravi", "kind": "clone", "transcript": "namaste"}), &wav).unwrap();
        let ds = save_voice(&dir, json!({"name": "Calm", "kind": "design", "description": "A calm low voice."}), &wav).unwrap();
        let b = speech_body(&dir, "parler-tts-mini-v1", "parler-tts", Some(&preset("jon", "male")), "hi", None, None, "mj-1").unwrap();
        assert_eq!(b["voice"], "jon");
        let b = speech_body(&dir, "parler-tts-mini-v1", "parler-tts", Some(&ds), "hi", Some("en"), Some(7), "mj-1").unwrap();
        assert_eq!((b["voice"].as_str(), b["seed"].as_u64(), b["language"].as_str()), (Some("A calm low voice."), Some(7), Some("en")));
        let b = speech_body(&dir, "chatterbox-turbo", "chatterbox", Some(&cl), "hi", None, None, "mj-1").unwrap();
        assert_eq!(b["voice_text"], "namaste");
        // Maya 2 gets the clip's own language beside the text's
        let hi = save_voice(&dir, json!({"name": "Asha", "kind": "clone", "transcript": "नमस्ते", "language": "hi"}), &wav).unwrap();
        let b = speech_body(&dir, "maya2", "maya2", Some(&hi), "Hello", Some("en"), None, "mj-1").unwrap();
        assert_eq!((b["voice_text"].as_str(), b["voice_language"].as_str(), b["language"].as_str()), (Some("नमस्ते"), Some("hi"), Some("en")));
        assert_eq!(base64::engine::general_purpose::STANDARD.decode(b["voice_audio"].as_str().unwrap()).unwrap(), wav);
        assert!(speech_body(&dir, "parler-tts-mini-v1", "parler-tts", Some(&cl), "hi", None, None, "mj-1").is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn diarized_transcripts_name_the_speakers() {
        let segs = json!([{"start": 0.0, "end": 1.5, "text": " Hello.", "speaker": "S1"}, {"start": 1.5, "end": 3.0, "text": "How are you?", "speaker": "S1"},
                          {"start": 3.0, "end": 4.2, "text": "Fine.", "speaker": "S2"}]);
        assert_eq!(speaker_transcript(&segs, "text", &json!({})), "S1: Hello. How are you?\nS2: Fine.\n");
        let srt = speaker_transcript(&segs, "srt", &json!({}));
        assert!(srt.starts_with("1\n00:00:00,000 --> 00:00:01,500\n[S1] Hello.\n\n"), "{srt}");
        assert!(speaker_transcript(&segs, "vtt", &json!({})).contains("00:00:03.000 --> 00:00:04.200\n[S2] Fine."));
        let j: Value = serde_json::from_str(&speaker_transcript(&segs, "json", &json!({"text": "x"}))).unwrap();
        assert_eq!(j["segments"][2]["speaker"], "S2");
    }

    #[test]
    fn batches_take_items_or_texts() {
        let b = batch_items(&json!({"texts": ["one", "# Title\nbody"], "voice": "laura"}));
        assert_eq!(b.len(), 2);
        assert_eq!((b[0]["kind"].as_str(), b[0]["voice"].as_str()), (Some("speak"), Some("laura")));
        assert_eq!(b[1]["kind"], "audiobook");
        assert_eq!(batch_items(&json!({"items": [{"kind": "speak", "text": "x"}]})).len(), 1);
        assert!(batch_items(&json!({})).is_empty());
    }

    #[test]
    fn watch_folders_list_text_and_markdown_only() {
        let dir = std::env::temp_dir().join(format!("vani-watch-{}-{}", std::process::id(), rand::random::<u32>()));
        std::fs::create_dir_all(dir.join("sub")).unwrap();
        for f in ["a.txt", "b.MD", "c.wav", "sub/d.txt"] {
            std::fs::write(dir.join(f), "x").unwrap();
        }
        let names: Vec<String> = watch_candidates(&dir).iter().map(|c| c.0.file_name().unwrap().to_string_lossy().into_owned()).collect();
        assert_eq!(names, vec!["a.txt", "b.MD"]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn clips_are_known_by_their_first_bytes() {
        assert_eq!(audio_ext(&crate::production::wav(&[0.0; 4])), "wav");
        assert_eq!(audio_ext(b"OggS\0\0\0\0"), "ogg");
        assert_eq!(audio_ext(&[0x1A, 0x45, 0xDF, 0xA3, 0, 0]), "webm");
        assert_eq!(audio_ext(b"ID3\x04"), "mp3");
    }
}
