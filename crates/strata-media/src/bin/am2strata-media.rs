//! am2strata-media: the media engine process (images now; video and voice next), driven by Prastara's server over
//! JSON lines on stdin/stdout, as the text engines are driven over their line protocol. One request at a time.
//!
//!   -> {"op":"pull","model":"z-image-turbo:q8"}           <- {"event":"progress","file","file_index","files","done","total"} ...
//!                                                         <- {"event":"pulled","model":...}
//!   -> {"op":"load","model":"z-image-turbo:q8"}           <- {"event":"loaded","model":...,"vram_bytes":...}
//!   -> {"op":"generate","request":{prompt,width,...}}     <- {"event":"step","step":3,"total":8} ...
//!                                                         <- {"event":"image","index":0,"width":..,"height":..,"png":"<base64>"}
//!                                                         <- {"event":"video","format":"mp4","frames":..,"fps":..,"data":"<base64>"}
//!                                                         <- {"event":"done","ms":...}
//!   -> {"op":"animate","image","video","prompt",...}      <- {"event":"progress"} ... {"event":"video"} (Wan-Animate-2)
//!   -> {"op":"unload"}                                    <- {"event":"unloaded"}
//!   -> {"op":"list"}                                      <- {"event":"models","models":[{name,kind,family,...}]}
//!   -> {"op":"accept_license","id":"qwen-research"}       <- {"event":"accepted","id":...}  (the user agreed, in the app)
//!   a generate request's edit_images (base64 PNG/JPEG): the first is edited, the rest are references
//!   -> {"op":"transcribe","model":"whisper-large-v3-turbo","audio":"<base64 file>","language"?,"translate"?,"device"?}
//!                                                         <- {"event":"segment","start":..,"end":..,"text":..} ...
//!                                                         <- {"event":"transcript","text":..,"language":..,"segments":[..],"duration":..}
//!   -> {"op":"analyze","audio":"<base64 file>","from_s"?,"seconds"?}  (CPU only: no model - tempo, repeat period, tonic...)
//!                                                         <- {"event":"analysis", "loudness","tempo","repeat","pitch","phrases", ...}
//!   -> {"op":"sing_check","audio":"<base64 file>","score":{...Score},"tonic_hz"?,"start_s"?}  (CPU only: no model - pitch vs note, onset)
//!                                                         <- {"event":"sing_check","events":[...],"faults":[...],"summary":{median_abs_cents,...}}
//!   -> {"op":"syllables","audio":"<base64 file>","texts":[...]|"text":<word>}  (CPU only: a spoken word split into syllables)
//!                                                         <- {"event":"syllables","syllables":[{text,start_s,vowel_start_s,vowel_end_s,end_s}],"hum_score","hum","confidence","trusted","seconds"}
//!   -> {"op":"video_frames","file":<path>,"every_s":<f>,"max":<n>,"width":<w>}  (MP4/H.264 in Rust, no ffmpeg)
//!                                                         <- {"event":"frames","fps","duration_s","width","height","frames":[{"t":..,"png":"<base64>"}]}
//!   -> {"op":"speak","model":"parler-tts-mini-v1","text":..,"voice"?,"seed"?,"device"?}
//!      a chatterbox-* model (the onnx feature) also takes "voice_audio" (base64 clip of the voice), "language",
//!      "exaggeration", "temperature", "threads"; a named voice is a clip Parler made once (audio/voices/<name>.wav)
//!      maya2 (Maya 2 Native) clones from "voice_audio" + "voice_text" + "voice_language" (the clip's language), or speaks
//!      in one of its named voices ("voice": "Ahana", or a preset name), in "language" (hi, bn, ta, te, ml, ... en)
//!                                                         <- {"event":"part","done":1,"total":3} ...
//!                                                         <- {"event":"speech","format":"wav","sample_rate":..,"seconds":..,"data":"<base64>"}
//!   -> {"op":"unload_audio"}                              <- {"event":"unloaded"}  (Whisper and Parler only)
//!   -> {"op":"remove_plan","model":...}  <- {"event":"removal","model","files":[{path,bytes}],"kept":[{path,used_by}],"bytes"}
//!   -> {"op":"remove","model":...}       <- {"event":"removed","model","freed_bytes","removed":[...],"warnings":[...]}
//!   any failure                                           <- {"event":"error","message":...}
//!
//! Models and their files come from mold's catalog, stored under $MOLD_HOME (Prastara sets <Strata-data>/media).

use anyhow::{anyhow, bail, Context, Result};
use base64::Engine as _;
use mold_inference::engine::{InferenceEngine, LoadStrategy};
use mold_inference::progress::ProgressEvent;
use serde_json::{json, Value};
use std::io::{BufRead, Cursor, Write};
use openh264::decoder::Decoder;
use std::sync::{Arc, Mutex};

#[path = "../audio.rs"]
mod audio;
#[path = "../analyze.rs"]
mod analyze;
#[path = "../sing.rs"]
#[allow(dead_code)] // the syllabifier is used by later ops (sing); this binary calls check() today
mod sing;
#[path = "../parler_hf.rs"]
mod parler_hf;
#[path = "../higgs_codec.rs"]
mod higgs_codec;
#[path = "../diarize.rs"]
mod diarize;
#[path = "../demucs.rs"]
mod demucs;
#[path = "../omnivoice.rs"]
mod omnivoice;
#[path = "../kokoro.rs"]
mod kokoro;
#[path = "../maya2.rs"]
mod maya2;
#[path = "../ecapa.rs"]
mod ecapa;
#[path = "../kokoro_g2p.rs"]
mod kokoro_g2p;
#[path = "../acestep/mod.rs"]
mod acestep;
#[path = "../chain_hold.rs"]
mod chain_hold;
#[cfg(feature = "onnx")]
#[path = "../chatterbox.rs"]
mod chatterbox;

fn emit(v: Value) {
    let mut out = std::io::stdout().lock();
    let _ = writeln!(out, "{v}");
    let _ = out.flush();
}

struct State {
    config: mold_core::Config,
    engine: Option<Box<dyn InferenceEngine>>,
    model: Option<String>,
    /// the device placement the loaded model was loaded with (a request's "placement"; None: mold's own choice)
    placement: Option<Value>,
    whisper: Option<audio::Whisper>,
    parler: Option<audio::Parler>,
    #[cfg(feature = "onnx")]
    chatterbox: Option<chatterbox::Chatterbox>,
    song: Option<acestep::pipeline::AceStep>,
    omnivoice: Option<omnivoice::OmniVoice>,
    kokoro: Option<(kokoro::Kokoro, Option<kokoro_g2p::English>)>,
    demucs: Option<demucs::Demucs>,
    maya2: Option<maya2::Maya2>,
    /// the last voice Maya 2 cloned, by a hash of its clip, transcript and language (an audiobook's chapters reuse it)
    maya2_voice: Option<(u64, maya2::Voice)>,
}

impl State {
    /// Frees the speech models (Whisper, Parler, Chatterbox).
    fn drop_audio(&mut self) {
        self.whisper = None;
        self.parler = None;
        self.omnivoice = None;
        self.kokoro = None;
        self.maya2 = None;
        self.maya2_voice = None;
        self.demucs = None;
        #[cfg(feature = "onnx")]
        {
            self.chatterbox = None;
        }
    }
}

/// What removing `model` deletes (its own files) and keeps (files another model also uses).
fn removal(st: &mut State, model: &str) -> Result<Value> {
    if model == acestep::NAME {
        let dir = acestep::folder();
        if !dir.exists() {
            return Err(anyhow!("{model} is not downloaded"));
        }
        let bytes = audio::disk_bytes(&dir);
        return Ok(json!({"event": "removal", "model": model, "files": [{"path": dir, "bytes": bytes}], "kept": [], "bytes": bytes}));
    }
    if let Some(e) = audio::entry(model) {
        let dir = audio::folder(e);
        if !dir.exists() {
            return Err(anyhow!("{model} is not downloaded"));
        }
        let bytes = audio::disk_bytes(&dir);
        return Ok(json!({"event": "removal", "model": model, "files": [{"path": dir, "bytes": bytes}], "kept": [], "bytes": bytes}));
    }
    st.config = mold_core::Config::load_or_default();
    let canonical = mold_core::manifest::resolve_model_name(model);
    let plan = mold_core::removal::plan_removal(&st.config, &canonical);
    if plan.unique_files.is_empty() && plan.shared_files.is_empty() {
        return Err(anyhow!("{model} is not downloaded"));
    }
    let bytes: u64 = plan.unique_files.iter().map(|(_, b)| b).sum();
    Ok(json!({"event": "removal", "model": canonical,
              "files": plan.unique_files.iter().map(|(p, b)| json!({"path": p, "bytes": b})).collect::<Vec<_>>(),
              "kept": plan.shared_files.iter().map(|(p, by)| json!({"path": p, "used_by": by})).collect::<Vec<_>>(),
              "bytes": bytes}))
}

fn transcribe(st: &mut State, cmd: &Value) -> Result<Value> {
    let name = cmd["model"].as_str().unwrap_or("whisper-large-v3-turbo");
    let e = audio::entry(name).filter(|e| e.task == "stt").ok_or_else(|| anyhow!("{name} is not a speech-to-text model"))?;
    if st.whisper.as_ref().is_none_or(|w| w.name != name) {
        st.whisper = None;
        st.whisper = Some(audio::Whisper::load(e, cmd)?);
    }
    let bytes = base64::engine::general_purpose::STANDARD.decode(cmd["audio"].as_str().unwrap_or("")).context("audio: base64")?;
    let (pcm, rate, warnings) = audio::decode(bytes)?;
    let pcm = audio::resample(&pcm, rate, 16000);
    let t0 = std::time::Instant::now();
    let mut r = st.whisper.as_mut().unwrap().run(&pcm, cmd["language"].as_str().filter(|l| !l.is_empty()),
        cmd["translate"].as_bool().unwrap_or(false), &mut |seg| {
            let mut ev = seg.clone();
            ev["event"] = json!("segment");
            emit(ev);
        })?;
    r["event"] = json!("transcript");
    r["warnings"] = json!(warnings);
    r["ms"] = json!(t0.elapsed().as_millis() as u64);
    r["model"] = json!(name);
    Ok(r)
}

/// {"op":"analyze","audio":"<base64|data URL>","from_s"?,"seconds"?}: the music facts of from_s/seconds into the file
/// (loudness, tempo, repeat period, tonic, range, swaras and phrases). CPU only - no model.
fn analyze_op(_st: &mut State, cmd: &Value) -> Result<Value> {
    let raw = match cmd["audio"].as_str() {
        Some(s) if !s.is_empty() => s.split_once(";base64,").map(|(_, b)| b).unwrap_or(s),
        _ => bail!("analyze: no \"audio\""),
    };
    let bytes = base64::engine::general_purpose::STANDARD.decode(raw.trim()).context("audio: base64")?;
    let (pcm, rate, warnings) = audio::decode(bytes)?;
    let from_s = cmd["from_s"].as_f64().unwrap_or(0.0).max(0.0);
    let seconds = cmd["seconds"].as_f64().filter(|s| *s > 0.0).unwrap_or(0.0);
    let t0 = std::time::Instant::now();
    let mut r = analyze::run(&pcm, rate, from_s, seconds);
    r["event"] = json!("analysis");
    r["ms"] = json!(t0.elapsed().as_millis() as u64);
    if !warnings.is_empty() {
        r["warnings"] = json!(warnings);
    }
    Ok(r)
}

/// {"op":"sing_check","audio":"<base64|data URL>","score":{...Score},"tonic_hz"?,"start_s?}: the per-syllable pitch error in
/// cents, the vowel's onset (ms) against the beat and how voiced each syllable was, plus the faults that break the link between
/// words (SINGING-PLAN: inside a word flows, between words there is a clear dip, no hard cut). CPU only - no model: it reuses
/// analyze.rs's pitch picker over each event's fundamental measured against the note the score asks for. -> {"event":"sing_check",
/// "events":[...],"faults":[...],"summary":{median_abs_cents, median_abs_onset_ms, faults, syllables}, ...}
fn sing_check_op(_st: &mut State, cmd: &Value) -> Result<Value> {
    let raw = match cmd["audio"].as_str() {
        Some(s) if !s.is_empty() => s.split_once(";base64,").map(|(_, b)| b).unwrap_or(s),
        _ => bail!("sing_check: no \"audio\""),
    };
    let bytes = base64::engine::general_purpose::STANDARD.decode(raw.trim()).context("audio: base64")?;
    let (pcm, rate, _warnings) = audio::decode(bytes)?;
    // the score: inline JSON (`score`), or a file on disk (`score_path`) - either parses to the same Score.
    let score: sing::Score = if cmd["score"].is_object() {
        serde_json::from_value(cmd["score"].clone()).context("the song's score JSON")?
    } else if let Some(path) = cmd["score_path"].as_str() {
        sing::load_score(path)?
    } else {
        bail!("sing_check: send a \"score\" (JSON) or \"score_path\"");
    };
    // the tonic (Sa) every note is read against; 130 Hz (A below middle C) when not asked for, since a take has no drone here.
    let tonic_hz = cmd["tonic_hz"].as_f64().filter(|t| *t > 0.0).unwrap_or(130.0);
    let start_s = cmd["start_s"].as_f64().unwrap_or(0.0);
    let t0 = std::time::Instant::now();
    let mut r = sing::check(&pcm, rate, &score, start_s, tonic_hz);
    r["event"] = json!("sing_check");
    r["ms"] = json!(t0.elapsed().as_millis() as u64);
    Ok(r)
}

/// {"op":"syllables","audio":"<base64|data URL>","texts":[...]} or "text":<word> (split with the syllabifier): where each
/// syllable of a spoken word starts and ends and where its vowel sits, for `media sing` to keep the consonant and stretch
/// the vowel; plus how much the take is a steady hum. CPU only, no model. -> {"event":"syllables","syllables":[Cut...],
/// "hum_score":x,"hum":bool,"seconds":s}
fn syllables_op(cmd: &Value) -> Result<Value> {
    let raw = match cmd["audio"].as_str() {
        Some(s) if !s.is_empty() => s.split_once(";base64,").map(|(_, b)| b).unwrap_or(s),
        _ => bail!("syllables: no \"audio\""),
    };
    let bytes = base64::engine::general_purpose::STANDARD.decode(raw.trim()).context("audio: base64")?;
    let (pcm, rate, _warnings) = audio::decode(bytes)?;
    let texts: Vec<String> = match (cmd["texts"].as_array(), cmd["text"].as_str()) {
        (Some(a), _) => a.iter().filter_map(|t| t.as_str().map(str::to_string)).collect(),
        (None, Some(w)) => sing::syllables(w).into_iter().map(|s| s.text).collect(),
        _ => bail!("syllables: send \"texts\" (the word's syllables) or \"text\" (the word)"),
    };
    if texts.is_empty() { bail!("syllables: no syllables to find"); }
    let refs: Vec<&str> = texts.iter().map(String::as_str).collect();
    let hum = sing::hum_score(&pcm, rate);
    let r = |x: f64| (x * 1000.0).round() / 1000.0;
    let mut out = json!({"event": "syllables", "hum_score": r(hum), "hum": hum >= sing::HUM_AT,
                         "seconds": r(pcm.len() as f64 / rate as f64)});
    // a take that cannot be split (a hum, too few vowels) still answers, with an empty list and the reason, so word mode
    // can speak it again
    match sing::split(&pcm, rate, &refs) {
        Ok(s) => { out["syllables"] = json!(s.cuts); out["confidence"] = json!(s.confidence);
                   out["trusted"] = json!(!(hum >= sing::HUM_AT) && s.confidence >= sing::SPLIT_TRUST); }
        Err(e) => { out["syllables"] = json!([]); out["confidence"] = json!(0.0); out["trusted"] = json!(false);
                    out["problem"] = json!(e.to_string()); }
    }
    Ok(out)
}

/// `{"op": "separate", "audio": <base64 file>}`: Demucs (htdemucs) on the CPU, or "device": "cuda". The voice and the
/// rest (drums, bass and other music summed) as mono 44.1 kHz WAVs: `{"vocals", "background"}`, base64.
fn separate_op(st: &mut State, cmd: &Value) -> Result<Value> {
    let b64 = cmd["audio"].as_str().ok_or_else(|| anyhow!("separate needs \"audio\""))?;
    let bytes = base64::engine::general_purpose::STANDARD.decode(b64).context("audio: base64")?;
    if st.demucs.is_none() {
        let dir = demucs::find_dir(mold_home().as_deref())
            .ok_or_else(|| anyhow!("Demucs is not downloaded (its folder: models/demucs beside the media folder, or AM2STRATA_DEMUCS_DIR)"))?;
        let dev = if cmd["device"] == "cuda" { candle_core::Device::cuda_if_available(0)? } else { candle_core::Device::Cpu };
        st.demucs = Some(demucs::Demucs::load(&dir, &dev)?);
    }
    let (stereo, secs) = audio::decode_stereo(bytes, demucs::RATE)?;
    let t0 = std::time::Instant::now();
    let stems = st.demucs.as_ref().unwrap().separate(&stereo, &mut |done, total| emit(json!({"event": "part", "done": done, "total": total})))?;
    let n = stems[0][0].len();
    let mono = |s: usize| -> Vec<f32> { (0..n).map(|i| (stems[s][0][i] + stems[s][1][i]) / 2.0).collect() };
    let vocals = mono(3);
    let background: Vec<f32> = (0..n).map(|i| (0..3).map(|s| (stems[s][0][i] + stems[s][1][i]) / 2.0).sum()).collect();
    let enc = |x: &[f32]| base64::engine::general_purpose::STANDARD.encode(audio::wav(x, demucs::RATE));
    Ok(json!({"event": "separated", "sample_rate": demucs::RATE, "seconds": secs, "ms": t0.elapsed().as_millis() as u64,
              "vocals": enc(&vocals), "background": enc(&background)}))
}

/// `{"op": "diarize", "audio": <base64 file>, "segments"?: [{"start", "end"}], "speakers"?: N, "threshold"?: 0.12}`:
/// a speaker label (0, 1, …) per segment (fixed 2 s windows without segments). CPU only, no model (diarize.rs).
fn diarize_op(cmd: &Value) -> Result<Value> {
    let b64 = cmd["audio"].as_str().ok_or_else(|| anyhow!("diarize needs \"audio\""))?;
    let (pcm, r, _) = audio::decode(base64::engine::general_purpose::STANDARD.decode(b64).context("audio: base64")?)?;
    let x = audio::resample(&pcm, r, diarize::RATE);
    let secs = x.len() as f64 / diarize::RATE as f64;
    let segs: Vec<(f64, f64)> = match cmd["segments"].as_array() {
        Some(a) => a.iter().map(|g| (g["start"].as_f64().unwrap_or(0.0), g["end"].as_f64().unwrap_or(0.0))).collect(),
        None => diarize::windows(secs, 2.0),
    };
    let speakers = cmd["speakers"].as_u64().filter(|n| *n > 0).map(|n| n as usize);
    let labels = diarize::diarize(&x, &segs, speakers, cmd["threshold"].as_f64().map(|t| t as f32).unwrap_or(diarize::THRESHOLD));
    let n = labels.iter().copied().max().map(|m| m + 1).unwrap_or(0);
    Ok(json!({"event": "diarized", "labels": labels, "speakers": n,
              "segments": segs.iter().zip(&labels).map(|((a, b), l)| json!({"start": a, "end": b, "speaker": l})).collect::<Vec<_>>()}))
}

fn speak(st: &mut State, cmd: &Value) -> Result<Value> {
    let name = cmd["model"].as_str().unwrap_or("parler-tts-mini-v1");
    let e = audio::entry(name).filter(|e| e.task == "tts").ok_or_else(|| anyhow!("{name} is not a text-to-speech model"))?;
    if e.family == "chatterbox" {
        return speak_chatterbox(st, e, cmd);
    }
    if e.family == "omnivoice" {
        return speak_omnivoice(st, e, cmd);
    }
    if e.family == "kokoro" {
        return speak_kokoro(st, e, cmd);
    }
    if e.family == "maya2" {
        return speak_maya2(st, e, cmd);
    }
    if st.parler.as_ref().is_none_or(|p| p.name != name) {
        st.parler = None;
        st.parler = Some(audio::Parler::load(e, cmd)?);
    }
    let text = cmd["text"].as_str().filter(|t| !t.trim().is_empty()).ok_or_else(|| anyhow!("no text to speak"))?;
    let voice = cmd["voice"].as_str().unwrap_or("laura");
    let indic = name.contains("indic").then(|| audio::indic_description(voice, cmd["language"].as_str().unwrap_or("hi"))).flatten();
    let description = indic.or_else(|| audio::VOICES.iter().find(|v| v.0 == voice.to_lowercase()).map(|v| v.1.to_string()))
        .unwrap_or_else(|| voice.to_string());
    let t0 = std::time::Instant::now();
    let (pcm, rate) = st.parler.as_mut().unwrap().speak(text, &description, cmd["seed"].as_u64().unwrap_or(0),
        cmd["temperature"].as_f64().unwrap_or(0.7), // a round trip through Whisper: 2% WER at 0.7, 25% at 1.0
        &mut |done, total| emit(json!({"event": "part", "done": done, "total": total})))?;
    Ok(json!({"event": "speech", "format": "wav", "sample_rate": rate, "seconds": (pcm.len() as f64 / rate as f64 * 100.0).round() / 100.0,
              "ms": t0.elapsed().as_millis() as u64, "model": name,
              "data": base64::engine::general_purpose::STANDARD.encode(audio::wav(&pcm, rate))}))
}

/// OmniVoice (Vani): a clip to clone ("voice_audio", with "voice_text" when known), a voice designed from tags or a
/// description ("voice_description"), else its own voice (the first piece speaks for the rest of a long text).
/// Runs on the CPU unless "device" is "cuda" (and this engine was built with it).
fn speak_omnivoice(st: &mut State, e: &'static audio::Entry, cmd: &Value) -> Result<Value> {
    let text = cmd["text"].as_str().filter(|t| !t.trim().is_empty()).ok_or_else(|| anyhow!("no text to speak"))?.to_string();
    if st.omnivoice.is_none() {
        let dir = omnivoice::find_dir(mold_home().as_deref())
            .ok_or_else(|| anyhow!("OmniVoice is not downloaded (its folder: Strata-data/models/omnivoice, or AM2STRATA_OMNIVOICE_DIR)"))?;
        let dev = if cmd["device"] == "cuda" { candle_core::Device::cuda_if_available(0)? } else { candle_core::Device::Cpu };
        st.omnivoice = Some(omnivoice::OmniVoice::load(&dir, e.name, &dev)?);
    }
    let ov = st.omnivoice.as_mut().unwrap();
    let mut s = omnivoice::Settings { seed: cmd["seed"].as_u64().unwrap_or(0), ..Default::default() };
    if let Some(n) = cmd["steps"].as_u64() {
        s.steps = n.clamp(4, 64) as usize;
    }
    if let Some(g) = cmd["guidance"].as_f64() {
        s.guidance = g as f32;
    }
    if let Some(x) = cmd["speed"].as_f64() {
        s.speed = x.clamp(0.5, 2.0);
    }
    let language = cmd["language"].as_str().filter(|l| !l.is_empty() && *l != "auto" && l.len() <= 3);
    let t0 = std::time::Instant::now();
    let reference = match cmd["voice_audio"].as_str().filter(|b| !b.is_empty()) {
        Some(b64) => {
            let bytes = base64::engine::general_purpose::STANDARD.decode(b64).context("voice_audio: base64")?;
            let (pcm, r, _) = audio::decode(bytes)?;
            let said = cmd["voice_text"].as_str().unwrap_or("").to_string();
            if said.trim().is_empty() {
                bail!("OmniVoice clones from a clip and what it says: send \"voice_text\" (Vani fills it with Whisper)");
            }
            Some(ov.reference(&pcm, r, &said)?)
        }
        None => None,
    };
    let instruct = if reference.is_none() {
        cmd["voice_description"].as_str().or(cmd["voice"].as_str()).and_then(|d| {
            // a named voice's gender, or tags found in a description
            audio::VOICE_GENDER.iter().find(|v| v.0 == d.to_lowercase()).map(|v| v.1.to_string()).or_else(|| omnivoice::instruct_from(d))
        })
    } else {
        None
    };
    let pcm = ov.speak(&text, reference, language, instruct.as_deref(), &s,
                       &mut |done, total| emit(json!({"event": "part", "done": done, "total": total})))?;
    let rate = omnivoice::RATE;
    let secs = pcm.len() as f64 / rate as f64;
    let ms = t0.elapsed().as_millis() as u64;
    Ok(json!({"event": "speech", "format": "wav", "sample_rate": rate, "seconds": (secs * 100.0).round() / 100.0,
              "ms": ms, "model": e.name, "instruct": instruct, "rtf": ((ms as f64 / 1000.0 / secs.max(0.01)) * 100.0).round() / 100.0,
              "data": base64::engine::general_purpose::STANDARD.encode(audio::wav(&pcm, rate))}))
}

/// Maya 2 Native (Vani's Indic cloner, Apache-2.0): a clip to clone ("voice_audio" with "voice_text", what it says, and
/// "voice_language", its language), one of its twenty named voices or a preset mapped to one ("voice"), else its plain
/// voice. CPU, on "threads" threads; "seed" fixes the sampling.
fn speak_maya2(st: &mut State, e: &'static audio::Entry, cmd: &Value) -> Result<Value> {
    let text = cmd["text"].as_str().filter(|t| !t.trim().is_empty()).ok_or_else(|| anyhow!("no text to speak"))?.to_string();
    let language = cmd["language"].as_str().unwrap_or("hi").to_string();
    if !maya2::LANGUAGES.contains(&language.as_str()) {
        bail!("Maya 2 does not speak {} (it speaks {})", audio::language_name(&language), maya2::LANGUAGES.join(", "));
    }
    if st.maya2.is_none() {
        let dir = maya2::find_dir(mold_home().as_deref())
            .ok_or_else(|| anyhow!("Maya 2 Native is not installed (models/maya2-native with mimi and ecapa beside it, or AM2STRATA_MAYA2_DIR)"))?;
        let mimi = maya2::sibling(&dir, "mimi").ok_or_else(|| anyhow!("Maya 2 needs Mimi (models/mimi beside it)"))?;
        st.maya2 = Some(maya2::Maya2::load(&dir, &mimi, maya2::sibling(&dir, "ecapa").as_deref())?);
    }
    let threads = cmd["threads"].as_u64().map(|n| n.clamp(1, 64) as usize)
        .unwrap_or_else(|| std::thread::available_parallelism().map(|n| (n.get() / 2).max(1)).unwrap_or(4));
    let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build()?;
    let t0 = std::time::Instant::now();
    let voice = match cmd["voice_audio"].as_str().filter(|b| !b.is_empty()) {
        Some(b64) => {
            let said = cmd["voice_text"].as_str().unwrap_or("").trim().to_string();
            if said.is_empty() {
                bail!("Maya 2 clones from a clip and what it says: send \"voice_text\" (Vani fills it with Whisper)");
            }
            let clip_lang = cmd["voice_language"].as_str().filter(|l| maya2::LANGUAGES.contains(l)).unwrap_or(&language).to_string();
            let key = {
                use std::hash::{Hash, Hasher};
                let mut h = std::collections::hash_map::DefaultHasher::new();
                (b64, &said, &clip_lang).hash(&mut h);
                h.finish()
            };
            match &st.maya2_voice {
                Some((k, v)) if *k == key => v.clone(),
                _ => {
                    let bytes = base64::engine::general_purpose::STANDARD.decode(b64).context("voice_audio: base64")?;
                    let (pcm, r, _) = audio::decode(bytes)?;
                    let m = st.maya2.as_mut().unwrap();
                    let v = pool.install(|| m.clone_voice(&pcm, r, &said, &clip_lang))?;
                    st.maya2_voice = Some((key, v.clone()));
                    v
                }
            }
        }
        None => match cmd["voice"].as_str().and_then(audio::maya2_voice) {
            Some(n) => maya2::Voice::named(n),
            None => maya2::Voice::plain(),
        },
    };
    let mut s = maya2::Settings::default();
    if let Some(sd) = cmd["seed"].as_u64().filter(|s| *s > 0) {
        s.seed = sd;
    }
    let m = st.maya2.as_mut().unwrap();
    let mut last = 0usize;
    let sp = pool.install(|| m.speak(&text, &language, &voice, &s, &mut |done, total| {
        // about a hundred progress lines however long the text
        if done == total || done >= last + total / 100 {
            last = done;
            emit(json!({"event": "part", "done": done, "total": total}));
        }
    }))?;
    let rate = maya2::RATE;
    let secs = sp.pcm.len() as f64 / rate as f64;
    let ms = t0.elapsed().as_millis() as u64;
    Ok(json!({"event": "speech", "format": "wav", "sample_rate": rate, "seconds": (secs * 100.0).round() / 100.0, "ms": ms,
              "model": e.name, "voice": voice.name, "cloned": voice.clip.is_some(), "stops": sp.stops,
              "rtf": ((ms as f64 / 1000.0 / secs.max(0.01)) * 100.0).round() / 100.0,
              "data": base64::engine::general_purpose::STANDARD.encode(audio::wav(&sp.pcm, rate))}))
}

/// Kokoro (Vani's live talk): English or Hindi text in a Kokoro voice (or a named voice mapped to one), sentence by
/// sentence, with a short pause between. CPU unless "device" is "cuda".
fn speak_kokoro(st: &mut State, e: &'static audio::Entry, cmd: &Value) -> Result<Value> {
    let text = cmd["text"].as_str().filter(|t| !t.trim().is_empty()).ok_or_else(|| anyhow!("no text to speak"))?.to_string();
    let dir = kokoro::find_dir(mold_home().as_deref()).ok_or_else(|| anyhow!("Kokoro is not downloaded (its folder: models/kokoro beside the media folder, or AM2STRATA_KOKORO_DIR)"))?;
    if st.kokoro.is_none() {
        let dev = if cmd["device"] == "cuda" { candle_core::Device::cuda_if_available(0)? } else { candle_core::Device::Cpu };
        st.kokoro = Some((kokoro::Kokoro::load(&dir, &dev)?, None));
    }
    let language = cmd["language"].as_str().unwrap_or("en");
    let hindi = language == "hi" || text.chars().any(|c| ('\u{0900}'..='\u{097F}').contains(&c));
    let (k, eng) = st.kokoro.as_mut().unwrap();
    if !hindi && eng.is_none() {
        *eng = Some(kokoro_g2p::English::load(&dir)?);
    }
    let voice = audio::kokoro_voice(cmd["voice"].as_str().unwrap_or("laura"), if hindi { "hi" } else { "en" });
    let speed = cmd["speed"].as_f64().unwrap_or(1.0).clamp(0.5, 2.0) as f32;
    let seed = cmd["seed"].as_u64().unwrap_or(0);
    let t0 = std::time::Instant::now();
    let pieces = omnivoice::chunk_text(&text, 1);
    let mut pcm: Vec<f32> = Vec::new();
    for (i, p) in pieces.iter().enumerate() {
        let ph = if hindi { kokoro_g2p::hindi(p) } else { eng.as_ref().unwrap().phonemes(p) };
        // a phoneme string over Kokoro's 510 tokens is cut at a space
        let mut rest = ph.as_str();
        while !rest.trim().is_empty() {
            let cut = if rest.chars().count() <= 400 { rest.len() } else {
                let idx = rest.char_indices().nth(400).map(|x| x.0).unwrap_or(rest.len());
                rest[..idx].rfind(' ').filter(|c| *c > 0).unwrap_or(idx)
            };
            let (a, b) = rest.split_at(cut);
            if !a.trim().is_empty() {
                let (y, _) = k.speak_phonemes(a.trim(), &voice, speed, kokoro::Noise::Seed(seed.wrapping_add(i as u64)))?;
                if !pcm.is_empty() {
                    pcm.extend(std::iter::repeat(0f32).take(kokoro::RATE as usize / 10));
                }
                pcm.extend(y);
            }
            rest = b;
        }
        emit(json!({"event": "part", "done": i + 1, "total": pieces.len()}));
    }
    let rate = kokoro::RATE;
    let secs = pcm.len() as f64 / rate as f64;
    let ms = t0.elapsed().as_millis() as u64;
    Ok(json!({"event": "speech", "format": "wav", "sample_rate": rate, "seconds": (secs * 100.0).round() / 100.0, "ms": ms,
              "model": e.name, "voice": voice, "rtf": ((ms as f64 / 1000.0 / secs.max(0.01)) * 100.0).round() / 100.0,
              "data": base64::engine::general_purpose::STANDARD.encode(audio::wav(&pcm, rate))}))
}

/// The clip a named voice is cloned from: made once with Parler from the voice's description (seed 3), kept in
/// audio/voices/<name>.wav, so "laura" sounds the same in every model that clones a voice.
#[cfg_attr(not(feature = "onnx"), allow(dead_code))]
fn voice_clip(st: &mut State, voice: &str, rate: u32, language: Option<&str>) -> Result<Vec<f32>> {
    let voice = voice.to_lowercase();
    // another language than English: the native voice of the named voice's gender, made once by a multilingual Parler
    // model speaking that language (a synthetic voice), so the language is not spoken with an English accent
    if let (Some(lang), Some((_, gender))) = (language.filter(|l| *l != "en"), audio::VOICE_GENDER.iter().find(|v| v.0 == voice)) {
        let path = audio::voices_dir().join(format!("{lang}-{gender}.wav"));
        if !path.exists() {
            if let (Some(maker), Some((_, line)), Some((_, desc))) = (audio::native_maker(lang), audio::NATIVE_LINES.iter().find(|l| l.0 == lang),
                                                                       audio::NATIVE_VOICES.iter().find(|v| v.0 == *gender)) {
                if st.parler.as_ref().is_none_or(|p| p.name != maker.name) {
                    st.parler = None;
                    st.parler = Some(audio::Parler::load(maker, &json!({"device": "cpu"}))?);
                }
                let (pcm, r) = st.parler.as_mut().unwrap().speak(line, desc, 3, 0.7, &mut |_, _| {})?;
                std::fs::create_dir_all(audio::voices_dir())?;
                std::fs::write(&path, audio::wav(&pcm, r))?;
            }
        }
        if path.exists() {
            let (pcm, r, _) = audio::decode(std::fs::read(&path)?)?;
            return Ok(audio::resample(&pcm, r, rate));
        }
        // no native voice for this language yet: the English clip of that gender
    }
    let voice = match voice.as_str() { "female" => "laura".to_string(), "male" => "jon".to_string(), _ => voice };
    let (_, description) = audio::VOICES.iter().find(|v| v.0 == voice)
        .ok_or_else(|| anyhow!("no voice {voice:?}: give one of {} or a clip of the voice (voice_audio)",
                               audio::VOICES.iter().map(|v| v.0).collect::<Vec<_>>().join(", ")))?;
    let path = audio::voices_dir().join(format!("{voice}.wav"));
    if !path.exists() {
        let maker = audio::VOICE_MAKERS.iter().find(|m| m.0 == voice).map(|m| m.1).unwrap_or("parler-tts-mini-v1");
        let parler = audio::entry(maker).unwrap();
        if !audio::downloaded(parler) {
            bail!("the voice {voice:?} is made with {maker} the first time: download it, or give a clip of the voice (voice_audio)");
        }
        if st.parler.as_ref().is_none_or(|p| p.name != parler.name) {
            st.parler = None;
            st.parler = Some(audio::Parler::load(parler, &json!({"device": "cpu"}))?);
        }
        let line = "Hello, and welcome. This is a short sample of my natural speaking voice, recorded calmly and clearly for you today.";
        let (pcm, r) = st.parler.as_mut().unwrap().speak(line, description, 3, 0.7, &mut |_, _| {})?;
        std::fs::create_dir_all(audio::voices_dir())?;
        std::fs::write(&path, audio::wav(&pcm, r))?;
    }
    let (pcm, r, _) = audio::decode(std::fs::read(&path)?)?;
    Ok(audio::resample(&pcm, r, rate))
}

#[cfg(feature = "onnx")]
fn speak_chatterbox(st: &mut State, e: &'static audio::Entry, cmd: &Value) -> Result<Value> {
    let text = cmd["text"].as_str().filter(|t| !t.trim().is_empty()).ok_or_else(|| anyhow!("no text to speak"))?.to_string();
    let clip = match cmd["voice_audio"].as_str().filter(|b| !b.is_empty()) {
        Some(b64) => {
            let bytes = base64::engine::general_purpose::STANDARD.decode(b64).context("voice_audio: base64")?;
            let (pcm, r, _) = audio::decode(bytes)?;
            audio::resample(&pcm, r, chatterbox::RATE)
        }
        None => voice_clip(st, cmd["voice"].as_str().unwrap_or("laura"), chatterbox::RATE, cmd["language"].as_str())?,
    };
    if st.chatterbox.as_ref().is_none_or(|c| c.name != e.name) {
        st.chatterbox = None;
        st.chatterbox = Some(chatterbox::Chatterbox::load(e, cmd["threads"].as_u64().unwrap_or(0) as usize)?);
    }
    let mut s = chatterbox::Sampling { seed: cmd["seed"].as_u64().unwrap_or(0), ..Default::default() };
    if let Some(t) = cmd["temperature"].as_f64() {
        s.temperature = t as f32;
    }
    // the take check: Whisper (the model the request names, on the CPU) hears each part, and a part that does not
    // match its text is made again (see Chatterbox::speak)
    let language = cmd["language"].as_str().filter(|l| !l.is_empty());
    let mut whisper = None;
    if let Some(e) = cmd["check_model"].as_str().and_then(audio::entry).filter(|e| e.task == "stt" && audio::downloaded(e)) {
        whisper = match st.whisper.take() {
            Some(w) if w.name == e.name => Some(w),
            _ => Some(audio::Whisper::load(e, &json!({"device": "cpu"}))?),
        };
    }
    let mut takes = 0usize;
    let mut check = |said: &str, pcm: &[f32]| -> Option<f32> {
        let w = whisper.as_mut()?;
        takes += 1;
        let heard = w.run(&audio::resample(pcm, chatterbox::RATE, 16000), language, false, &mut |_| {}).ok()?;
        Some(audio::words_score(said, heard["text"].as_str().unwrap_or("")))
    };
    let t0 = std::time::Instant::now();
    let pcm = st.chatterbox.as_mut().unwrap().speak(&text, &clip, language,
        cmd["exaggeration"].as_f64().unwrap_or(0.5) as f32, &s,
        &mut |done, total| emit(json!({"event": "part", "done": done, "total": total})), &mut check)?;
    st.whisper = whisper.or(st.whisper.take());
    let rate = chatterbox::RATE;
    Ok(json!({"event": "speech", "format": "wav", "sample_rate": rate, "seconds": (pcm.len() as f64 / rate as f64 * 100.0).round() / 100.0,
              "ms": t0.elapsed().as_millis() as u64, "model": e.name, "checked_takes": takes,
              "data": base64::engine::general_purpose::STANDARD.encode(audio::wav(&pcm, rate))}))
}

#[cfg(not(feature = "onnx"))]
fn speak_chatterbox(_: &mut State, e: &'static audio::Entry, _: &Value) -> Result<Value> {
    bail!("{} runs on ONNX Runtime: this media engine was built without it (build with --features onnx)", e.name)
}

/// Models Prastara adds to mold's catalog: another transformer on a family mold runs, with that family's shared
/// files (text encoder, VAE, tokenizer) from the mold manifest named, and the licence those weights carry.
struct Extra {
    name: &'static str,
    base: &'static str,
    repo: &'static str,
    file: &'static str,
    size: u64,
    sha256: &'static str,
    description: &'static str,
    steps: u32,
    guidance: f64,
    negative: &'static str,
    license: &'static mold_core::license_acceptance::ThirdPartyLicense,
}

/// ChatR Labs' Omni LoRA merged into Qwen-Image 2.1 at strength 1.0 (text-to-image and editing). Their model card's
/// settings: 35 steps, true CFG 5.0 with a single-space negative prompt (an empty one turns CFG off).
const EXTRAS: &[Extra] = &[
    Extra { name: "chatr-omni-qwen-image-2.1:q8", base: "qwen-image-2.1:q8", repo: "chatrlabs/Qwen-Image-2.1-Uncensored-Omni-Quantized",
            file: "qwen-image-2.1-step90000-Q8_0.gguf", size: 7_687_183_136,
            sha256: "58ab4d7baaa58ad7bdda18e6aafc22eebce1f494932d08c34667b88ab4fee5ca",
            description: "ChatR Labs Uncensored Omni on Qwen Image 2.1, Q8_0: text to image and editing (Qwen Research License, non-commercial)",
            steps: 35, guidance: 5.0, negative: " ", license: &mold_core::license_acceptance::QWEN_RESEARCH },
    Extra { name: "chatr-omni-qwen-image-2.1:bf16", base: "qwen-image-2.1:q8", repo: "chatrlabs/Qwen-Image-2.1-Uncensored-Omni-Quantized",
            file: "qwen-image-2.1-step90000-BF16.gguf", size: 14_230_297_376,
            sha256: "027501fd6abb571a2415e9728c128e96acdf3271222ea4fbf69f9efad4f136d3",
            description: "ChatR Labs Uncensored Omni on Qwen Image 2.1, BF16: text to image and editing (Qwen Research License, non-commercial)",
            steps: 35, guidance: 5.0, negative: " ", license: &mold_core::license_acceptance::QWEN_RESEARCH },
];

fn extra(model: &str) -> Option<&'static Extra> {
    EXTRAS.iter().find(|e| e.name == model)
}

/// The extra's manifest: its base's, with the transformer swapped.
fn extra_manifest(e: &Extra) -> Option<mold_core::manifest::ModelManifest> {
    use mold_core::manifest::{ModelComponent, ModelFile};
    let mut m = mold_core::manifest::find_manifest(e.base)?.clone();
    m.files.retain(|f| !matches!(f.component, ModelComponent::Transformer | ModelComponent::TransformerShard));
    m.files.insert(0, ModelFile { hf_repo: e.repo.to_string(), hf_filename: e.file.to_string(), component: ModelComponent::Transformer,
                                  size_bytes: e.size, gated: false, sha256: Some(e.sha256) });
    m.name = e.name.to_string();
    m.description = e.description.to_string();
    m.defaults.steps = e.steps;
    m.defaults.guidance = e.guidance;
    m.defaults.negative_prompt = Some(e.negative.to_string());
    Some(m)
}

fn mold_home() -> Option<std::path::PathBuf> {
    mold_core::Config::mold_dir()
}

/// A download's progress for the server (the Models page shows the percent, speed and time left from it): at most
/// every half second, and at each file's end. Bytes are this download's only, without files already here.
fn pull_progress(model: &str, file: &str, index: usize, files: usize, done: u64, total: u64, force: bool) {
    static LAST: Mutex<Option<std::time::Instant>> = Mutex::new(None);
    let mut last = LAST.lock().unwrap();
    if !force && last.is_some_and(|t| t.elapsed().as_millis() < 500) {
        return;
    }
    *last = Some(std::time::Instant::now());
    emit(json!({"event": "progress", "model": model, "file": file, "file_index": index, "files": files, "done": done, "total": total}));
}

/// mold's download callback, as progress events.
fn mold_progress(model: &str) -> mold_core::download::DownloadProgressCallback {
    use mold_core::download::DownloadProgressEvent as E;
    let model = model.to_string();
    Arc::new(move |e| match e {
        E::FileStart { filename, file_index, total_files, batch_bytes_downloaded, batch_bytes_total, .. } =>
            pull_progress(&model, &filename, file_index + 1, total_files, batch_bytes_downloaded, batch_bytes_total, true),
        E::FileProgress { filename, file_index, batch_bytes_downloaded, batch_bytes_total, .. } =>
            pull_progress(&model, &filename, file_index + 1, 0, batch_bytes_downloaded, batch_bytes_total, false),
        E::FileDone { filename, file_index, total_files, batch_bytes_downloaded, batch_bytes_total, .. } =>
            pull_progress(&model, &filename, file_index + 1, total_files, batch_bytes_downloaded, batch_bytes_total, true),
        E::Status { .. } => {}
    })
}

fn pull(rt: &tokio::runtime::Runtime, model: &str) -> Result<()> {
    let mut on = |file: &str, index: usize, files: usize, done: u64, total: u64| pull_progress(model, file, index, files, done, total, false);
    if let Some(e) = audio::entry(model) {
        return audio::pull(e, &mut on);
    }
    if model == acestep::NAME {
        return acestep::pull(&mut on);
    }
    if let Some(e) = extra(model) {
        // mold gates its own Qwen Image 2.1 tiers on this licence by name; an extra on the same weights asks the same
        if !mold_home().is_some_and(|h| mold_core::license_acceptance::is_accepted(&h, e.license)) {
            return Err(anyhow!("{model} needs the {} accepted first ({}): {}", e.license.name, e.license.canonical, e.license.summary));
        }
        let m = extra_manifest(e).ok_or_else(|| anyhow!("mold's catalog has no {}", e.base))?;
        let paths = rt.block_on(mold_core::download::pull_model_with_callback(&m, mold_progress(model), &mold_core::download::PullOptions::default()))
            .map_err(|e| anyhow!("{e}"))?;
        // the paths go into mold's config, where ModelPaths::resolve and the engine factory (by family) find them
        let mut mc = m.to_model_config(&paths);
        mc.family = Some(m.family.clone());
        mc.default_steps = Some(e.steps);
        mc.default_guidance = Some(e.guidance);
        mc.negative_prompt = Some(e.negative.to_string());
        mc.description = Some(e.description.to_string());
        let mut config = mold_core::Config::load_or_default();
        config.upsert_model(m.name.clone(), mc);
        config.save().context("saving mold's config")?;
        return Ok(());
    }
    let manifest = mold_core::manifest::find_manifest(model).ok_or_else(|| anyhow!("no model {model:?} in the catalog"))?;
    rt.block_on(mold_core::download::pull_model_with_callback(manifest, mold_progress(model), &mold_core::download::PullOptions::default()))
        .map_err(|e| anyhow!("{e}"))?;
    Ok(())
}

/// The catalog: every generation model mold knows, with its kind (image or video) and whether it is downloaded.
fn list(st: &mut State) -> Value {
    st.config = mold_core::Config::load_or_default();
    let extras: Vec<mold_core::manifest::ModelManifest> = EXTRAS.iter().filter_map(extra_manifest).collect();
    let home = mold_home();
    let mut all: Vec<&mold_core::manifest::ModelManifest> = mold_core::manifest::visible_manifests().filter(|m| m.is_generation_model()).collect();
    all.extend(extras.iter());
    let models: Vec<Value> = all.into_iter()
        .map(|m| {
            let f = m.family.to_lowercase();
            let kind = if f.starts_with("hunyuan3d") {
                "3d"
            } else if f.starts_with("wan") || f.starts_with("ltx") || f.contains("video") || f.starts_with("minimax-h3") {
                "video"
            } else {
                "image"
            };
            // the licence mold gates the download on (accepted here, not on Hugging Face)
            let license = extra(&m.name).map(|e| e.license)
                .or_else(|| mold_core::license_acceptance::licenses_for_manifest(m).into_iter().next());
            let mut v = json!({"name": m.name, "display_name": m.display_name(), "family": m.family, "kind": kind,
                   "description": m.description, "size_gb": (m.total_size_bytes() as f64 / 1e8).round() / 10.0, "gated": m.is_gated(),
                   "downloaded": mold_core::ModelPaths::resolve(&m.name, &st.config).is_some(),
                   "loaded": st.model.as_deref() == Some(m.name.as_str()),
                   // takes edit images: the first is edited, the rest are references
                   "edits": m.family == "qwen-image21" || m.family.contains("edit") || m.name.contains("edit"),
                   // a video model that continues from a frame (image to video), so it can make a long video as a chain
                   "continues": kind == "video" && !(m.family.starts_with("wan") && m.name.contains("t2v") && !m.name.contains("ti2v")),
                   "defaults": {"steps": m.defaults.steps, "guidance": m.defaults.guidance, "width": m.defaults.width,
                                "height": m.defaults.height, "frames": m.defaults.frames, "fps": m.defaults.fps,
                                "negative_prompt": m.defaults.negative_prompt}});
            if let Some(l) = license {
                v["license"] = json!({"id": l.id, "name": l.name, "url": l.canonical, "summary": l.summary,
                                      "accepted": home.as_deref().is_some_and(|h| mold_core::license_acceptance::is_accepted(h, l))});
            }
            v
        })
        .collect();
    let mut models = models;
    models.extend(audio::list());
    models.push(acestep::entry());
    json!({"event": "models", "models": models})
}

/// A song (ACE-Step 1.5 in Rust): {"op":"song","caption","lyrics","language","duration","seed","bpm","key","time_signature",
/// "steps","device","planner" (default true),"planner_temperature","planner_cfg","planner_top_p"} -> {"event":"step",...}... then {"event":"song","format":"wav","data":<base64>,"seconds",...}.
/// {"op": "song", caption, lyrics, duration, ..., "continue_from"?: base64 WAV of the song before (its end),
/// "context_seconds"?: 10, "timbre_from_source"?: true} -> {"event": "song", ..., "continued", "replaces_s"}: with
/// continue_from, only the continuation's audio, starting replaces_s before the source's end.
fn song(st: &mut State, cmd: &Value) -> Result<Value> {
    let dir = acestep::local().ok_or_else(|| anyhow!("{} is not downloaded (pull it first)", acestep::NAME))?;
    if st.song.is_none() {
        // the image or video model leaves the card first
        if let Some(mut e) = st.engine.take() {
            e.unload();
        }
        st.model = None;
        let device = match cmd["device"].as_str() {
            Some("cpu") => candle_core::Device::Cpu,
            _ if audio::gpu_kind().is_some() => audio::gpu(cmd["gpu"].as_u64().unwrap_or(0) as usize)?,
            _ => candle_core::Device::Cpu,
        };
        st.song = Some(acestep::pipeline::AceStep::load(&dir, &device)?);
    }
    let text = |k: &str| cmd[k].as_str().map(str::trim).filter(|s| !s.is_empty()).map(str::to_string);
    let duration = (cmd["duration"].as_u64().unwrap_or(60) as u32).clamp(acestep::pipeline::MIN_SECONDS, acestep::pipeline::MAX_SECONDS);
    let s = acestep::pipeline::Song {
        caption: text("caption").ok_or_else(|| anyhow!("caption: describe the song (genre, instruments, voice, mood)"))?,
        lyrics: text("lyrics").unwrap_or_else(|| "[Instrumental]".into()),
        language: text("language").unwrap_or_else(|| "en".into()),
        metas: acestep::text::Metas { bpm: cmd["bpm"].as_u64().map(|b| b as u32), time_signature: text("time_signature"),
                                      key_scale: text("key"), duration_s: duration },
        seed: cmd["seed"].as_u64().unwrap_or(0),
        steps: (cmd["steps"].as_u64().unwrap_or(8) as usize).clamp(1, 20),
        shift: cmd["shift"].as_f64().unwrap_or(1.0) as f32,
        // the song planner unless asked not to ("planner": false), when its files are downloaded
        plan: (cmd["planner"].as_bool() != Some(false)).then(|| acestep::planner::Sampling {
            temperature: cmd["planner_temperature"].as_f64().unwrap_or(0.85) as f32,
            cfg_scale: cmd["planner_cfg"].as_f64().unwrap_or(2.0) as f32,
            top_p: cmd["planner_top_p"].as_f64().unwrap_or(0.9) as f32,
            seed: cmd["seed"].as_u64().unwrap_or(0),
        }),
    };
    let t0 = std::time::Instant::now();
    // a continuation of the song before: "continue_from" is a WAV (base64) of its end, of which the last
    // "context_seconds" (default 10) are kept and continued (ACE-Step's repaint past the source's end)
    if let Some(b64) = cmd["continue_from"].as_str().filter(|b| !b.is_empty()) {
        let bytes = base64::engine::general_purpose::STANDARD.decode(b64.split_once(";base64,").map(|(_, b)| b).unwrap_or(b64))
            .context("continue_from: not base64")?;
        let source = stereo_48k(&bytes)?;
        // a song that ends in silence is continued from its last sound (measured: from a 6 s silent tail the
        // continuation's lyrics were not heard); the silence is replaced too
        let full = source.dim(1)?;
        let n = sounding_end(&source)?;
        let silent_tail = (full - n) as f64 / 48_000.0;
        let ctx = cmd["context_seconds"].as_f64().unwrap_or(10.0).clamp(2.0, 60.0);
        let take = ((ctx * 48_000.0) as usize).min(n);
        if take < 48_000 {
            bail!("continue_from: less than a second of sound to continue");
        }
        let source = source.narrow(1, n - take, take)?;
        let mut s = s;
        // the planner's codes for the new part, as its context where frames are made (ACE-Step's reference skips the
        // planner for a repaint). On by default: measured on one song, 3 seeds, Whisper base, the new part's lyrics
        // heard 91/73/55% with them against 32/14/23% without, the join the same; "continue_planner": false for
        // the reference's way. "planner": false turns it off too.
        if cmd["continue_planner"].as_bool() == Some(false) {
            s.plan = None;
        }
        let planned = s.plan.is_some() && st.song.as_ref().unwrap().has_planner();
        let song = st.song.as_mut().unwrap();
        let audio = song.continuation(&s, &source, cmd["timbre_from_source"].as_bool() != Some(false),
                                      &mut |step, total| emit(json!({"event": "step", "step": step, "total": total})))?;
        let replaces = acestep::pipeline::CROSSFADE as f64 * acestep::oobleck::HOP as f64 / 48_000.0 + silent_tail;
        let wav = acestep::pipeline::wav(&audio)?;
        return Ok(json!({"event": "song", "format": "wav", "sample_rate": acestep::oobleck::SAMPLE_RATE,
                         "seconds": audio.dim(1)? as f64 / 48_000.0, "ms": t0.elapsed().as_millis() as u64, "model": acestep::NAME,
                         "seed": s.seed, "planner": planned, "continued": true, "context_seconds": take as f64 / 48_000.0,
                         "silent_tail_s": silent_tail,
                         // the audio starts this many seconds before the previous song's end: those are replaced
                         "replaces_s": replaces,
                         "data": base64::engine::general_purpose::STANDARD.encode(wav)}));
    }
    let planned = s.plan.is_some() && st.song.as_ref().unwrap().has_planner();
    let audio = st.song.as_mut().unwrap().song(&s, &mut |step, total| emit(json!({"event": "step", "step": step, "total": total})))?;
    let wav = acestep::pipeline::wav(&audio)?;
    Ok(json!({"event": "song", "format": "wav", "sample_rate": acestep::oobleck::SAMPLE_RATE, "seconds": duration,
              "ms": t0.elapsed().as_millis() as u64, "model": acestep::NAME, "seed": s.seed, "planner": planned,
              // what the planner's reasoning wrote for a song asked without them
              "planned": st.song.as_ref().unwrap().last_thought().map(|t| json!({"bpm": t.bpm, "key": t.key_scale,
                                                                                 "time_signature": t.time_signature})),
              "data": base64::engine::general_purpose::STANDARD.encode(wav)}))
}

/// Where `audio` [2, samples] last sounds: the end of its last quarter second louder than -40 dBFS (RMS).
fn sounding_end(audio: &candle_core::Tensor) -> Result<usize> {
    let v = audio.mean(0)?.to_vec1::<f32>()?;
    let w = 12_000;
    let mut end = v.len();
    while end >= w {
        let rms = (v[end - w..end].iter().map(|x| x * x).sum::<f32>() / w as f32).sqrt();
        if rms > 0.01 {
            break;
        }
        end -= w;
    }
    Ok(end)
}

/// A WAV (PCM 16-bit or float 32-bit, mono or stereo, any rate) as stereo 48 kHz [2, samples] (linear resampling).
fn stereo_48k(b: &[u8]) -> Result<candle_core::Tensor> {
    if b.len() < 12 || &b[0..4] != b"RIFF" || &b[8..12] != b"WAVE" {
        bail!("continue_from: not a WAV file");
    }
    let (mut fmt, mut data) = (None, None);
    let mut o = 12;
    while o + 8 <= b.len() {
        let len = u32::from_le_bytes(b[o + 4..o + 8].try_into()?) as usize;
        let body = &b[o + 8..(o + 8 + len).min(b.len())];
        match &b[o..o + 4] {
            b"fmt " => fmt = Some(body),
            b"data" => data = Some(body),
            _ => {}
        }
        o += 8 + len + (len & 1);
    }
    let (fmt, data) = (fmt.ok_or_else(|| anyhow!("continue_from: no fmt chunk"))?, data.ok_or_else(|| anyhow!("continue_from: no data"))?);
    let (format, ch, rate, bits) = (u16::from_le_bytes([fmt[0], fmt[1]]), u16::from_le_bytes([fmt[2], fmt[3]]) as usize,
                                    u32::from_le_bytes(fmt[4..8].try_into()?), u16::from_le_bytes([fmt[14], fmt[15]]));
    let samples: Vec<f32> = match (format, bits) {
        (1, 16) => data.chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]]) as f32 / 32768.0).collect(),
        (3, 32) | (0xFFFE, 32) => data.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect(),
        _ => bail!("continue_from: a {bits}-bit WAV (format {format}) is not read; send 16-bit PCM or 32-bit float"),
    };
    if ch == 0 {
        bail!("continue_from: no channels");
    }
    let frames = samples.len() / ch;
    let chan = |c: usize| -> Vec<f32> { (0..frames).map(|i| samples[i * ch + c.min(ch - 1)]).collect() };
    let (l, r) = (chan(0), chan(1));
    let resample = |x: Vec<f32>| -> Vec<f32> {
        if rate == 48_000 { return x; }
        let n = (x.len() as f64 * 48_000.0 / rate as f64) as usize;
        (0..n).map(|i| {
            let p = i as f64 * rate as f64 / 48_000.0;
            let (a, f) = (p.floor() as usize, (p - p.floor()) as f32);
            let (u, v) = (x[a.min(x.len() - 1)], x[(a + 1).min(x.len() - 1)]);
            u + (v - u) * f
        }).collect()
    };
    let (l, r) = (resample(l), resample(r));
    let n = l.len();
    Ok(candle_core::Tensor::from_vec([l, r].concat(), (2, n), &candle_core::Device::Cpu)?)
}

fn load(st: &mut State, model: &str) -> Result<()> {
    load_placed(st, model, None)
}

/// Loads `model`, with `request`'s placement when it has one (its components on the devices it names); a loaded model
/// placed otherwise is loaded again.
fn load_placed(st: &mut State, model: &str, request: Option<&mold_core::GenerateRequest>) -> Result<()> {
    // a song model on the card goes first
    st.song = None;
    let placement = request.and_then(|r| r.placement.as_ref()).map(|p| serde_json::to_value(p).unwrap_or(Value::Null));
    if st.model.as_deref() == Some(model) && st.placement == placement && st.engine.as_ref().is_some_and(|e| e.is_loaded()) {
        return Ok(());
    }
    if let Some(mut e) = st.engine.take() {
        e.unload();
    }
    st.config = mold_core::Config::load_or_default();
    let paths = mold_core::ModelPaths::resolve(model, &st.config)
        .ok_or_else(|| anyhow!("{model} is not downloaded (pull it first)"))?;
    let mut engine = mold_inference::create_engine(model.to_string(), paths, &st.config, LoadStrategy::Eager, 0, false)
        .with_context(|| format!("creating the engine for {model}"))?;
    match request.filter(|r| r.placement.is_some()) {
        Some(r) => engine.load_for_request(r),
        None => engine.load(),
    }.with_context(|| format!("loading {model}"))?;
    st.engine = Some(engine);
    st.model = Some(model.to_string());
    st.placement = placement;
    Ok(())
}

/// mold's own messages (where each part was placed, what it loaded, how long it took) go to stderr, which the server's
/// log keeps: without them a slow or failed video cannot be told apart.
fn log_progress(ev: &ProgressEvent) {
    match ev {
        ProgressEvent::Info { message } => eprintln!("[media] {message}"),
        ProgressEvent::StageStart { name } => eprintln!("[media] {name}..."),
        ProgressEvent::StageDone { name, elapsed } => eprintln!("[media] {name}: {:.1} s", elapsed.as_secs_f64()),
        _ => {}
    }
}

fn generate(st: &mut State, req: &Value) -> Result<()> {
    let mut req = req.clone();
    if req.get("model").is_none() {
        req["model"] = json!(st.model.clone().ok_or_else(|| anyhow!("no model loaded"))?);
    }
    let model = req["model"].as_str().unwrap_or_default().to_string();
    // what the request leaves out comes from the model: its config entry (an extra), else its manifest
    let mc = st.config.lookup_model_config(&model);
    let man = mold_core::manifest::find_manifest(&model).cloned().or_else(|| extra(&model).and_then(extra_manifest));
    if req.get("steps").is_none_or(Value::is_null) {
        req["steps"] = json!(mc.as_ref().and_then(|c| c.default_steps).or(man.as_ref().map(|m| m.defaults.steps)).unwrap_or(20));
    }
    if req.get("guidance").is_none_or(Value::is_null) {
        if let Some(g) = mc.as_ref().and_then(|c| c.default_guidance).or(man.as_ref().map(|m| m.defaults.guidance)) {
            req["guidance"] = json!(g);
        }
    }
    if req.get("negative_prompt").is_none_or(Value::is_null) {
        if let Some(n) = mc.as_ref().and_then(|c| c.negative_prompt.clone()).or(man.and_then(|m| m.defaults.negative_prompt)) {
            req["negative_prompt"] = json!(n);
        }
    }
    let request: mold_core::GenerateRequest = serde_json::from_value(req).context("the request")?;
    load_placed(st, &model, Some(&request))?;
    let engine = st.engine.as_mut().unwrap();
    let t0 = std::time::Instant::now();
    let last = Arc::new(Mutex::new(0usize));
    let seen = last.clone();
    engine.set_on_progress(Box::new(move |ev| {
        if let ProgressEvent::DenoiseStep { step, total, .. } = ev {
            *seen.lock().unwrap() = step;
            emit(json!({"event": "step", "step": step, "total": total}));
        } else {
            log_progress(&ev);
        }
    }));
    let resp = engine.generate(&request);
    engine.clear_on_progress();
    let resp = resp?;
    for img in &resp.images {
        emit(json!({"event": "image", "index": img.index, "width": img.width, "height": img.height,
                    "png": base64::engine::general_purpose::STANDARD.encode(&img.data)}));
    }
    if let Some(v) = &resp.video {
        let format = serde_json::to_value(v.format).ok().and_then(|f| f.as_str().map(str::to_string)).unwrap_or_default();
        emit(json!({"event": "video", "format": format, "width": v.width, "height": v.height, "frames": v.frames, "fps": v.fps,
                    "data": base64::engine::general_purpose::STANDARD.encode(&v.data)}));
    }
    emit(json!({"event": "done", "ms": t0.elapsed().as_millis() as u64, "seed": resp.seed_used}));
    Ok(())
}

/// A long video as a chain of clips (mold's chain: each clip continues from the one before, with its motion tail as
/// the next clip's conditioning on a model that takes a source image, then stitched and encoded as one MP4):
/// {"op": "chain", "request": mold's ChainRequest (model, prompt + total_frames + clip_frames, or stages; width,
/// height, fps, steps, guidance, seed, motion_tail_frames)} -> {"event": "step", "step", "total", "stage", "stages"}...
/// then {"event": "video", ...} as a one-clip generate gives, and {"event": "done"}.
fn chain(st: &mut State, req: &Value) -> Result<()> {
    let model = req["model"].as_str().map(str::to_string).or_else(|| st.model.clone()).ok_or_else(|| anyhow!("no model named"))?;
    let mut r = req.clone();
    r["model"] = json!(model);
    for (k, v) in [("strength", json!(1.0)), ("output_format", json!("mp4")), ("steps", json!(20)), ("guidance", json!(5.0))] {
        if r.get(k).is_none_or(Value::is_null) {
            r[k] = v;
        }
    }
    let family = mold_core::manifest::find_manifest(&model).map(|m| m.family.clone()).unwrap_or_else(|| "wan".into());
    let parse = |r: &Value| -> Result<mold_core::ChainRequest> {
        let request: mold_core::ChainRequest = serde_json::from_value(r.clone()).context("the chain request")?;
        request.normalise_with_family(Some(&family)).map_err(|e| anyhow!("{e}"))
    };
    let mut request = parse(&r)?;
    // Wan (one carried frame): colour held to clip 1 and overlapped crossfades (chain_hold.rs), unless asked not to.
    // "overlap_frames" (default 8) and "hold_colour" (default: when every clip has the same prompt).
    let wan = family.starts_with("wan") && request.stages.iter().all(|s| s.transition == mold_core::TransitionMode::Smooth);
    let overlap = if wan { req["overlap_frames"].as_u64().unwrap_or(8).min(32) as usize } else { 0 };
    let one_scene = request.stages.windows(2).all(|w| w[0].prompt == w[1].prompt);
    let hold = wan && req["hold_colour"].as_bool().unwrap_or(one_scene);
    // each overlap costs frames: ask mold for enough more that the stitched video still has the frames asked for
    // (normalise clears total_frames once it has made the stages, so it is read from the request)
    let wanted = r["total_frames"].as_u64().map(|t| t as u32);
    if let (Some(total), true) = (wanted, overlap > 0) {
        for _ in 0..4 {
            let extra = (request.stages.len().saturating_sub(1) * overlap) as u32;
            let mut r2 = r.clone();
            r2["total_frames"] = json!(total + extra);
            let next = parse(&r2)?;
            let same = next.stages.len() == request.stages.len();
            request = next;
            if same {
                break;
            }
        }
    }
    // a short last clip comes out broken (measured): the last clip is made whole, and the video cut to length after
    if let (Some(total), true) = (wanted, wan && request.stages.len() > 1) {
        let (full, last) = (request.stages[0].frames, request.stages.last().map(|s| s.frames).unwrap_or(0));
        if last < full {
            let extra = (request.stages.len().saturating_sub(1) * overlap) as u32 + (full - last);
            let mut r2 = r.clone();
            r2["total_frames"] = json!(total + extra);
            let next = parse(&r2)?;
            if next.stages.len() == request.stages.len() {
                request = next;
            }
        }
    }
    let smooth = wan && req["smooth_start"].as_bool().unwrap_or(false);
    // "redraw_start": strength (0.1-0.6): an image model redraws the carried frame (image to image) before it starts
    // the next clip, so the artefacts a clip passes on are drawn over; loaded for each redraw and unloaded after, so
    // the GPU is the video model's again ("redraw_model", default z-image-turbo:q8)
    // on by default at 0.4 (measured: the 30 s chain stays clean to its last clip; 0 turns it off); a redraw that
    // fails (the image model not downloaded) leaves the frame as it was
    let redraw_strength = req["redraw_start"].as_f64().or(Some(0.4)).filter(|s| wan && *s > 0.0).map(|s| s.clamp(0.1, 0.6));
    let redraw_model = req["redraw_model"].as_str().unwrap_or("z-image-turbo:q8").to_string();
    let redraw_cfg = st.config.clone();
    let prompt = request.stages.first().map(|s| s.prompt.clone()).unwrap_or_default();
    let base_seed = request.seed;
    let mut redraw_n = 0u64;
    load_placed(st, &model, None)?;
    let engine = st.engine.as_mut().unwrap();
    let t0 = std::time::Instant::now();
    let stages = request.stages.len() as u64;
    // Wan's stage renderer does not pass its denoise steps to the chain, so they are taken from the engine's own events
    let stage = Arc::new(std::sync::atomic::AtomicU64::new(0));
    let st2 = stage.clone();
    engine.set_on_progress(Box::new(move |ev| match ev {
        ProgressEvent::DenoiseStep { step, total, .. } => {
            let i = st2.load(std::sync::atomic::Ordering::Relaxed);
            emit(json!({"event": "step", "step": i * total as u64 + step as u64, "total": stages * total as u64,
                        "stage": i + 1, "stages": stages}));
        }
        ev => log_progress(&ev),
    }));
    let renderer = engine.as_chain_renderer().ok_or_else(|| anyhow!("{model} cannot chain clips"))?;
    let mut progress = |ev: mold_core::ChainProgressEvent| {
        if let mold_core::ChainProgressEvent::StageStart { stage_idx } = ev {
            stage.store(stage_idx as u64, std::sync::atomic::Ordering::Relaxed);
        }
    };
    if wan {
        eprintln!("[media] chain: {stages} clips ({:?} frames), colour held: {hold}, overlap: {overlap} frames, smoothed start: {smooth}",
                  request.stages.iter().map(|s| s.frames).collect::<Vec<_>>());
    }
    let out = if wan {
        let rm = redraw_model.clone();
        let redraw: Option<chain_hold::Redraw> = redraw_strength.map(|strength| -> chain_hold::Redraw {
            let redraw_model = rm;
            Box::new(move |frame: &image::RgbImage| -> Result<image::RgbImage> {
                redraw_n += 1;
                let paths = mold_core::ModelPaths::resolve(&redraw_model, &redraw_cfg)
                    .ok_or_else(|| anyhow!("{redraw_model} is not downloaded"))?;
                let mut e = mold_inference::create_engine(redraw_model.clone(), paths, &redraw_cfg, LoadStrategy::Eager, 0, false)?;
                e.load()?;
                let mut png = std::io::Cursor::new(Vec::new());
                frame.write_to(&mut png, image::ImageFormat::Png)?;
                let man = mold_core::manifest::find_manifest(&redraw_model);
                let (w, h) = (frame.width() / 16 * 16, frame.height() / 16 * 16);
                let r: mold_core::GenerateRequest = serde_json::from_value(json!({
                    "model": redraw_model, "prompt": prompt, "width": w, "height": h, "batch_size": 1,
                    "steps": man.map(|m| m.defaults.steps).unwrap_or(9), "guidance": man.map(|m| m.defaults.guidance).unwrap_or(0.0),
                    "seed": base_seed.unwrap_or(7) + redraw_n, "strength": strength,
                    "source_image": base64::engine::general_purpose::STANDARD.encode(png.into_inner())}))?;
                let resp = e.generate(&r);
                e.unload();
                let resp = resp?;
                let img = resp.images.first().ok_or_else(|| anyhow!("the image model returned no image"))?;
                Ok(image::load_from_memory(&img.data)?.to_rgb8())
            })
        });
        if let Some(s) = redraw_strength {
            eprintln!("[media] the carried frame is redrawn by {redraw_model} at strength {s}");
        }
        let mut held = chain_hold::Held::new(renderer, hold, overlap, smooth, redraw);
        mold_inference::chain::ChainOrchestrator::new(&mut held).run(&request, Some(&mut progress))
    } else {
        mold_inference::chain::ChainOrchestrator::new(renderer).run(&request, Some(&mut progress))
    }
    .map_err(|e| anyhow!("the chain: {e:?}"));
    engine.clear_on_progress();
    let out = out?;
    let n = out.stage_frames.len();
    let frames = if wan {
        let mut f = chain_hold::stitch(out.stage_frames, overlap);
        if let Some(t) = wanted {
            f.truncate(t as usize);
        }
        f
    } else {
        let boundaries: Vec<mold_core::TransitionMode> = request.stages.iter().skip(1).map(|s| s.transition).collect();
        let fade_lens: Vec<u32> = request.stages.iter().skip(1).map(|s| s.fade_frames.unwrap_or(8)).collect();
        let plan = mold_inference::chain::stitch::StitchPlan { clips: out.stage_frames, boundaries, fade_lens,
                                                               motion_tail_frames: request.motion_tail_frames };
        plan.assemble().map_err(|e| anyhow!("stitching the clips: {e:?}"))?
    };
    let (w, h) = frames.first().map(|f| (f.width(), f.height())).unwrap_or((request.width, request.height));
    let enc = mold_inference::chain::encode::encode_chain_frames(&frames, request.fps, request.output_format, None)?;
    let format = serde_json::to_value(enc.format).ok().and_then(|f| f.as_str().map(str::to_string)).unwrap_or_default();
    emit(json!({"event": "video", "format": format, "width": w, "height": h, "frames": frames.len(), "fps": request.fps,
                "clips": n, "data": base64::engine::general_purpose::STANDARD.encode(&enc.bytes)}));
    emit(json!({"event": "done", "ms": t0.elapsed().as_millis() as u64, "seed": request.seed}));
    Ok(())
}

/// Wan-Animate-2: {"op": "animate", "image": <base64 PNG/JPEG of the character>, "video": <base64 MP4 of the motion>
/// (or "video_path"), "prompt": <what the picture shows>, "prompt_ref"?, "negative"?, "frames"? (4n+1, <= 81, default
/// 81), "fps"? (16), "steps"? (10), "shift"? (5), "guidance"? (1; >1 adds an unconditional pass), "seed"?, "area"?
/// (pixels, default 832*480; the output keeps the picture's aspect), "base"? (true: the base weights' score bias)}
/// -> {"event": "progress", "message"}... then {"event": "video", ...} and {"event": "done"}, as "chain" gives.
fn animate(st: &mut State, cmd: &Value) -> Result<()> {
    use base64::Engine as _;
    let t0 = std::time::Instant::now();
    // the DiT takes most of the card: nothing else stays loaded
    if let Some(mut e) = st.engine.take() {
        e.unload();
    }
    st.model = None;
    st.drop_audio();
    st.song = None;
    let home = mold_home().ok_or_else(|| anyhow!("no MOLD_HOME"))?;
    let models = home.join("models");
    let dir = models.join("wan-animate2-14b");
    let pick = |name: &str| -> Result<std::path::PathBuf> {
        let p = dir.join(name);
        if p.exists() { Ok(p) } else { Err(anyhow!("{} is missing (Wan-Animate-2 is not installed)", p.display())) }
    };
    let gguf = cmd["weights"].as_str().unwrap_or("wan-animate2-14b-distill-q5k.gguf");
    let shared = models.join("shared").join("wan");
    let paths = mold_inference::wan::animate2::Animate2Paths {
        transformer: pick(gguf)?,
        umt5: vec![shared.join("split_files/text_encoders/umt5_xxl_fp16.safetensors")],
        tokenizer: shared.join("tokenizer.json"),
        vae: shared.join("split_files/vae/wan_2.1_vae.safetensors"),
        clip: pick("clip_vision_h.safetensors")?,
    };
    let b64 = |v: &Value, what: &str| -> Result<Vec<u8>> {
        let raw = v.as_str().ok_or_else(|| anyhow!("{what} is required"))?;
        let raw = raw.split_once(";base64,").map(|(_, b)| b).unwrap_or(raw);
        base64::engine::general_purpose::STANDARD.decode(raw.trim()).with_context(|| format!("{what}: base64"))
    };
    let image = b64(&cmd["image"], "image")?;
    let tmp;
    let video = match cmd["video_path"].as_str() {
        Some(p) => std::path::PathBuf::from(p),
        None => {
            let bytes = b64(&cmd["video"], "video")?;
            tmp = std::env::temp_dir().join(format!("am2strata-animate-{}.mp4", std::process::id()));
            std::fs::write(&tmp, bytes)?;
            tmp.clone()
        }
    };
    let prompt = cmd["prompt"].as_str().unwrap_or("").to_string();
    let mut req = mold_inference::wan::animate2::Animate2Request::defaults(image, video.clone(), prompt);
    req.prompt_ref = cmd["prompt_ref"].as_str().map(str::to_string);
    req.negative = cmd["negative"].as_str().map(str::to_string);
    if let Some(v) = cmd["frames"].as_u64() { req.frames = v as usize; }
    if let Some(v) = cmd["fps"].as_u64() { req.fps = v as u32; }
    if let Some(v) = cmd["steps"].as_u64() { req.steps = v as usize; }
    if let Some(v) = cmd["shift"].as_f64() { req.shift = v; }
    if let Some(v) = cmd["guidance"].as_f64() { req.guidance = v; }
    if let Some(v) = cmd["area"].as_u64() { req.area = v as u32; }
    req.seed = cmd["seed"].as_u64().unwrap_or_else(|| std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.subsec_nanos() as u64).unwrap_or(0));
    req.distilled = !cmd["base"].as_bool().unwrap_or(false);
    let gpu = cmd["gpu"].as_u64().unwrap_or(0) as usize;
    let result = mold_inference::wan::animate2::run(&paths, &req, gpu, &mut |m: &str| {
        emit(json!({"event": "progress", "message": m}));
    });
    if cmd["video_path"].as_str().is_none() {
        let _ = std::fs::remove_file(&video);
    }
    let out = result?;
    let enc = mold_inference::chain::encode::encode_chain_frames(&out.frames, out.fps, mold_core::OutputFormat::Mp4, None)?;
    emit(json!({"event": "video", "format": "mp4", "width": out.width, "height": out.height, "frames": out.frames.len(),
                "fps": out.fps, "clips": 1, "data": base64::engine::general_purpose::STANDARD.encode(&enc.bytes)}));
    emit(json!({"event": "done", "ms": t0.elapsed().as_millis() as u64, "seed": req.seed}));
    Ok(())
}

// --------------------------------------------------------------- video (A14): MP4/H.264 in Rust, no ffmpeg

/// A length-prefixed sample payload back into its individual (raw) NAL payloads, each one carrying its own length.
fn sample_to_nals(b: &[u8]) -> Vec<Vec<u8>> {
    let mut out = Vec::new();
    let mut i = 0;
    while i + 4 <= b.len() {
        let len = u32::from_be_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]]) as usize;
        i += 4;
        if i + len > b.len() { break; }
        out.push(b[i..i + len].to_vec());
        i += len;
    }
    out
}

/// One frame's NAL payloads into a single MP4 sample payload: each NAL carried by its own big-endian 4-byte length.
fn nals_to_sample(nals: &[Vec<u8>]) -> Vec<u8> {
    let mut out = Vec::new();
    for n in nals {
        out.extend_from_slice(&(n.len() as u32).to_be_bytes());
        out.extend_from_slice(n);
    }
    out
}

/// The start-coded Annex-B output of one encoded frame into its raw NAL payloads: a start code before each NAL, and an
/// empty leading unit (before the first start code) dropped so the SPS/PPS come through intact.
fn annex_to_nals(a: &[u8]) -> Vec<Vec<u8>> {
    let mut out = Vec::new();
    let mut cur = Vec::new();
    let mut i = 0;
    while i < a.len() {
        if i + 2 < a.len() && a[i] == 0 && a[i + 1] == 0 && (a[i + 2] == 1 || (i + 3 < a.len() && a[i + 2] == 0 && a[i + 3] == 1)) {
            let u = std::mem::take(&mut cur);
            if !u.is_empty() { out.push(u); }
            i += if a[i + 2] == 1 { 3 } else { 4 };
        } else {
            cur.push(a[i]);
            i += 1;
        }
    }
    if !cur.is_empty() { out.push(cur); }
    out
}

/// Start-code-prefix every NAL so openh264's decoder reads them as separate units (Annex-B framing).
fn nals_to_packet(nals: &[Vec<u8>]) -> Vec<u8> {
    let mut out = Vec::new();
    for n in nals {
        out.extend_from_slice(&[0, 0, 0, 1]);
        out.extend_from_slice(n);
    }
    out
}

/// Encode an RGB frame as PNG, scaled to `width` keeping the aspect (never larger than the original).
fn rgb_to_png(rgb: &[u8], ow: usize, oh: usize, width: usize) -> Result<Vec<u8>> {
    let img = image::RgbImage::from_raw(ow as u32, oh as u32, rgb.to_vec()).context("the decoded frame was the wrong size")?;
    let want = (width.min(ow)).max(1) as u32;
    let have = ((oh as f64 * want as f64 / ow as f64).round() as u32).max(1);
    let scaled = image::imageops::resize(&img, want, have, image::imageops::FilterType::CatmullRom);
    let mut buf = Cursor::new(Vec::new());
    scaled.write_to(&mut buf, image::ImageFormat::Png).context("encoding the frame as PNG")?;
    Ok(buf.into_inner())
}

/// The frames one every `every_s` seconds of a `total`-frame video at `fps`: the frame nearest each time 0, every_s,
/// 2 every_s, ... At most `max`; with `fit`, a video longer than `max` steps is sampled `max` times evenly over its whole
/// length instead of cut off (the rate lowered to fit).
fn pick_every(total: usize, fps: f64, every_s: f64, max: usize, fit: bool) -> Vec<usize> {
    if total == 0 || max == 0 {
        return Vec::new();
    }
    let duration = total as f64 / fps;
    let mut step = every_s;
    if fit && (duration / step).ceil() as usize > max {
        step = duration / max as f64;
    }
    let mut v: Vec<usize> = Vec::new();
    let mut k = 0usize;
    loop {
        let t = k as f64 * step;
        if t >= duration - 1e-9 || v.len() >= max {
            break;
        }
        let i = ((t * fps).round() as usize).min(total - 1);
        if v.last() != Some(&i) {
            v.push(i);
        }
        k += 1;
    }
    v
}

/// {"op":"video_frames","file":<path>,"every_s":<f>,"max":<n>,"width":<w>[,"fit":true]} ->
/// {"event":"frames","fps","duration_s","width","height","frames":[{"t":..,"png":"<base64>"}]}. Anything that is not an
/// MP4/H.264 answers with {"event":"error","message":"... needs ffmpeg ...", naming the format}.
fn video_frames(cmd: &Value) -> Result<Value> {
    let path = cmd["file"].as_str().ok_or_else(|| anyhow!("video_frames: no \"file\""))?;
    if !std::path::Path::new(path).is_file() {
        bail!("{path}: the file was not found");
    }
    let ext = std::path::Path::new(path).extension().and_then(|e| e.to_str()).unwrap_or("").to_lowercase();
    let bytes = std::fs::read(path).with_context(|| format!("reading {path}"))?;
    let mut reader = mp4::Mp4Reader::read_header(Cursor::new(&bytes), bytes.len() as u64)
        .map_err(|_| anyhow!("{ext:?}: not an MP4 file — that needs ffmpeg (only .mp4 with H.264 decodes in Rust here)"))?;

    // the first video track: its fps and how many frames, plus the SPS/PPS (an H.264 sequence parameter set starts with
    // 0x67; anything else is not read here), all copied out so the borrow of `reader` ends before samples are read.
    let mut info = None;
    for (&id, t) in reader.tracks() {
        if t.track_type().is_ok_and(|ty| ty == mp4::TrackType::Video) {
            let sps = t.sequence_parameter_set()?.to_vec();
            let pps = t.picture_parameter_set()?.to_vec();
            info = Some((id, t.frame_rate(), t.sample_count(), sps, pps));
            break;
        }
    }
    let Some((vid, mut fps, total, sps, pps)) = info else {
        bail!("{ext:?}: the file has no video stream — that needs ffmpeg (only .mp4 with H.264 decodes in Rust here)");
    };
    if sps.first() != Some(&0x67) {
        bail!("{ext:?}: a non-H.264 ({}) video — install ffmpeg (only .mp4 with H.264 decodes in Rust here)",
            if sps.first() == Some(&0x42) { "HEVC/H.265" } else { "something else" });
    }

    fps = fps.max(0.001);
    let duration = reader.duration().as_secs_f64();
    let total = total as usize;
    let max = cmd["max"].as_u64().map(|n| n as usize).unwrap_or(total).min(total).max(1);
    let width = cmd["width"].as_u64().map(|w| w as usize).unwrap_or(720).max(1);
    let every_s = cmd["every_s"].as_f64().unwrap_or(0.0);

    // which frames to keep: one each `every_s` (>0; with "fit", spread wider so that `max` cover the whole video), else
    // evenly spread up to `max`.
    let fit = cmd["fit"].as_bool().unwrap_or(false);
    let keep: Vec<usize> = if every_s > 0.0 {
        pick_every(total, fps, every_s, max, fit)
    } else if total <= max {
        (0..total).collect()
    } else {
        (0..max).map(|k| ((k as f64 * (total - 1) as f64 / (max - 1) as f64).round() as usize).min(total - 1)).collect()
    };

    let mut init = Vec::new();
    init.extend_from_slice(&[0, 0, 0, 1]);
    init.extend_from_slice(&sps);
    init.extend_from_slice(&[0, 0, 0, 1]);
    init.extend_from_slice(&pps);
    let new_decoder = || -> Result<Decoder> {
        let mut d = Decoder::new().map_err(|e| anyhow!("opening the H.264 decoder: {e}"))?;
        d.decode(&init).map_err(|e| anyhow!("reading the video's parameters: {e}"))?;
        Ok(d)
    };
    let mut samples = Vec::with_capacity(total);
    for i in 0..total {
        samples.push(reader.read_sample(vid, (i + 1) as u32).map_err(|e| anyhow!("read sample {}: {e}", i))?.ok_or_else(|| anyhow!("no sample {i}"))?);
    }
    // B-frames (x264's default): frames shown in another order than stored, which the OpenH264 decoder cannot read. A
    // composition offset on any sample marks them. Then only the keyframes (each self-contained) can be read here.
    let bframes = samples.iter().any(|s| s.rendering_offset != 0);
    let all_needed = every_s <= 0.0 && max >= total;
    if bframes && all_needed {
        bail!("this MP4's H.264 uses B-frames (x264's default), which the built-in decoder cannot read: install ffmpeg, \
               or re-encode the video without B-frames (ffmpeg -bf 0, or x264 --bframes 0)");
    }
    let keep: Vec<usize> = if bframes {
        let keys: Vec<usize> = (0..total).filter(|&i| samples[i].is_sync).collect();
        let kept: Vec<usize> = if every_s > 0.0 {
            let mut v = Vec::new();
            let mut last = -1.0;
            for &i in &keys {
                let t = i as f64 / fps;
                if last < 0.0 || t - last >= every_s { v.push(i); last = t; if v.len() >= max { break; } }
            }
            v
        } else if keys.len() <= max {
            keys.clone()
        } else {
            let mut v: Vec<usize> = (0..max).map(|k| keys[(k as f64 * (keys.len() - 1) as f64 / (max - 1).max(1) as f64).round() as usize]).collect();
            v.dedup();
            v
        };
        kept
    } else {
        keep
    };

    let b64 = |b: Vec<u8>| base64::engine::general_purpose::STANDARD.encode(b);
    let (mut out_w, mut out_h) = (0u32, 0u32);
    let mut frames = Vec::new();
    let mut dec = new_decoder()?;
    for i in 0..total {
        if bframes && !keep.contains(&i) { continue; }
        if bframes {
            // each keyframe decoded on its own: a fresh decoder, its parameters, the one frame
            dec = new_decoder()?;
        }
        let s = &samples[i];
        let Some(y) = dec.decode(&nals_to_packet(&sample_to_nals(&s.bytes))).map_err(|e| anyhow!("decode frame {}: {e}", i))? else { continue };
        if !keep.contains(&i) { continue; }
        // dimensions_uv() is the chroma plane (half the res for I420); full res is twice that.
        let (ow, oh) = (y.dimensions_uv().0 * 2, y.dimensions_uv().1 * 2);
        let mut rgb = vec![0u8; ow * oh * 3];
        y.write_rgb8(&mut rgb);
        let want = (width.min(ow)).max(1) as u32;
        let have = ((oh as f64 * want as f64 / ow as f64).round() as u32).max(1);
        let png = rgb_to_png(&rgb, ow, oh, width)?;
        if frames.is_empty() { out_w = want; out_h = have; }
        frames.push(json!({"t": i as f64 / fps, "png": b64(png)}));
    }

    if frames.is_empty() {
        bail!("no frame of this MP4 could be decoded here: install ffmpeg");
    }
    let mut out = json!({"event": "frames", "fps": (fps * 1000.0).round() / 1000.0, "duration_s": (duration * 1000.0).round() / 1000.0, "width": out_w, "height": out_h, "frames": frames});
    if bframes {
        out["keyframes_only"] = json!(true);
        out["note"] = json!("this video uses B-frames, which the built-in decoder cannot read: only its keyframes are shown (install ffmpeg for every frame)");
    }
    Ok(out)
}

fn main() {
    let rt = tokio::runtime::Builder::new_multi_thread().enable_all().build().expect("tokio");
    let mut st = State { config: mold_core::Config::load_or_default(), engine: None, model: None, placement: None, whisper: None, parler: None,
                         #[cfg(feature = "onnx")]
                         chatterbox: None, song: None, omnivoice: None, kokoro: None, demucs: None, maya2: None, maya2_voice: None };
    // the video formats this build can encode (mold: mp4 with its mp4 feature, webp with its webp feature)
    // "cuda" is the server's flag for "this engine has a GPU" (the Mac's Metal counts); "gpu" names which
    emit(json!({"event": "ready", "cuda": audio::gpu_kind().is_some(), "gpu": audio::gpu_kind(), "version": env!("CARGO_PKG_VERSION"),
                "video_formats": ["mp4", "apng", "gif"]}));
    for line in std::io::stdin().lock().lines() {
        let Ok(line) = line else { break };
        if line.trim().is_empty() {
            continue;
        }
        let r: Result<()> = (|| {
            let cmd: Value = serde_json::from_str(&line).context("not a JSON command")?;
            let model = cmd.get("model").and_then(Value::as_str).unwrap_or_default().to_string();
            match cmd.get("op").and_then(Value::as_str).unwrap_or_default() {
                "pull" => {
                    pull(&rt, &model)?;
                    emit(json!({"event": "pulled", "model": model}));
                }
                "load" => {
                    load(&mut st, &model)?;
                    let vram = st.engine.as_ref().and_then(|e| e.resident_vram_bytes());
                    emit(json!({"event": "loaded", "model": model, "vram_bytes": vram}));
                }
                "generate" => generate(&mut st, cmd.get("request").unwrap_or(&Value::Null))?,
                "chain" => chain(&mut st, cmd.get("request").unwrap_or(&Value::Null))?,
                "animate" => animate(&mut st, &cmd)?,
                "unload" => {
                    if let Some(mut e) = st.engine.take() {
                        e.unload();
                    }
                    st.model = None;
                    st.drop_audio();
                    st.song = None;
                    emit(json!({"event": "unloaded"}));
                }
                "list" => emit(list(&mut st)),
                "accept_license" => {
                    let id = cmd["id"].as_str().unwrap_or_default();
                    let l = mold_core::license_acceptance::license_by_id(id).ok_or_else(|| anyhow!("no licence {id:?}"))?;
                    let home = mold_home().ok_or_else(|| anyhow!("no MOLD_HOME"))?;
                    mold_core::license_acceptance::record_acceptance(&home, l).context("recording the acceptance")?;
                    emit(json!({"event": "accepted", "id": l.id}));
                }
                "unload_audio" => {
                    st.drop_audio();
                    emit(json!({"event": "unloaded"}));
                }
                "transcribe" => {
                    let r = transcribe(&mut st, &cmd)?;
                    emit(r)
                }
                "analyze" => {
                    let r = analyze_op(&mut st, &cmd)?;
                    emit(r)
                }
                "sing_check" => {
                    let r = sing_check_op(&mut st, &cmd)?;
                    emit(r)
                }
                "syllables" => emit(syllables_op(&cmd)?),
                "diarize" => emit(diarize_op(&cmd)?),
                "separate" => {
                    let r = separate_op(&mut st, &cmd)?;
                    emit(r)
                }
                "video_frames" => emit(video_frames(&cmd)?),
                "speak" => {
                    let r = speak(&mut st, &cmd)?;
                    emit(r)
                }
                "song" => {
                    let r = song(&mut st, &cmd)?;
                    emit(r)
                }
                "remove_plan" => emit(removal(&mut st, &model)?),
                "remove" => {
                    // out of memory first: the engine (or the speech models) may hold it
                    if st.model.as_deref() == Some(model.as_str()) {
                        if let Some(mut e) = st.engine.take() {
                            e.unload();
                        }
                        st.model = None;
                    }
                    if model == acestep::NAME {
                        st.song = None;
                        let dir = acestep::folder();
                        let bytes = audio::disk_bytes(&dir);
                        std::fs::remove_dir_all(&dir).with_context(|| format!("removing {}", dir.display()))?;
                        emit(json!({"event": "removed", "model": model, "bytes": bytes}));
                        return Ok(());
                    }
                    if let Some(e) = audio::entry(&model) {
                        st.drop_audio();
                        let dir = audio::folder(e);
                        let freed = audio::disk_bytes(&dir);
                        std::fs::remove_dir_all(&dir).with_context(|| format!("removing {}", dir.display()))?;
                        emit(json!({"event": "removed", "model": model, "freed_bytes": freed, "removed": [dir], "warnings": []}));
                    } else {
                        st.config = mold_core::Config::load_or_default();
                        let canonical = mold_core::manifest::resolve_model_name(&model);
                        let plan = mold_core::removal::plan_removal(&st.config, &canonical);
                        if plan.unique_files.is_empty() && plan.shared_files.is_empty() {
                            return Err(anyhow!("{model} is not downloaded"));
                        }
                        let out = mold_core::removal::execute_removal(&st.config, &plan);
                        mold_core::download::remove_pulling_marker(&canonical);
                        if st.config.models.contains_key(&canonical) {
                            st.config.remove_model(&canonical);
                            let _ = st.config.save();
                        }
                        emit(json!({"event": "removed", "model": canonical, "freed_bytes": out.freed_bytes,
                                    "removed": out.removed, "warnings": out.warnings}));
                    }
                }
                "quit" => std::process::exit(0),
                op => return Err(anyhow!("unknown op {op:?}")),
            }
            Ok(())
        })();
        if let Err(e) = r {
            emit(json!({"event": "error", "message": format!("{e:#}")}));
        }
    }
}

#[cfg(test)]
mod continue_tests {
    use super::*;

    #[test]
    fn a_silent_tail_is_found_and_a_wav_is_read() {
        // 2 s of a tone then 1.5 s of silence, as a 16-bit stereo WAV at 44.1 kHz
        let rate = 44_100usize;
        let mut pcm: Vec<i16> = Vec::new();
        for i in 0..rate * 7 / 2 {
            let v = if i < rate * 2 { ((i as f32 * 0.05).sin() * 8000.0) as i16 } else { 0 };
            pcm.extend([v, v]);
        }
        let mut w = Vec::new();
        w.extend_from_slice(b"RIFF");
        w.extend_from_slice(&(36 + pcm.len() as u32 * 2).to_le_bytes());
        w.extend_from_slice(b"WAVEfmt ");
        w.extend_from_slice(&[16, 0, 0, 0, 1, 0, 2, 0]);
        w.extend_from_slice(&(rate as u32).to_le_bytes());
        w.extend_from_slice(&(rate as u32 * 4).to_le_bytes());
        w.extend_from_slice(&[4, 0, 16, 0]);
        w.extend_from_slice(b"data");
        w.extend_from_slice(&(pcm.len() as u32 * 2).to_le_bytes());
        for v in pcm {
            w.extend_from_slice(&v.to_le_bytes());
        }
        let a = stereo_48k(&w).unwrap();
        assert_eq!(a.dim(0).unwrap(), 2);
        assert!((a.dim(1).unwrap() as f64 / 48_000.0 - 3.5).abs() < 0.01, "resampled to 48 kHz");
        let end = sounding_end(&a).unwrap() as f64 / 48_000.0;
        assert!((end - 2.0).abs() <= 0.25, "sound ends at {end} s");
    }
}

#[cfg(test)]
mod video_tests {
    use super::*;

    const W: usize = 64;
    const H: usize = 64;

    /// Build a short H.264 clip (first frame black, last white) and mux it into an MP4 with the mp4 crate's writer.
    fn make_clip() -> Vec<u8> { make_clip_with(false) }

    /// The same clip, with `bframes` marking every sample after the first with a composition offset (as a B-frame file
    /// has), with the first sample the only keyframe.
    fn make_clip_with(bframes: bool) -> Vec<u8> {
        use openh264::encoder::{Encoder, EncoderConfig, FrameRate};
        use openh264::formats::{RgbSliceU8, YUVBuffer};

        let vals: [u8; 5] = [0, 64, 128, 192, 255];
        let cfg = EncoderConfig::new().max_frame_rate(FrameRate::from_hz(10.0)).num_threads(1u16);
        let mut enc = Encoder::with_api_config(openh264::OpenH264API::from_source(), cfg).expect("encoder");

        let mut samples: Vec<Vec<Vec<u8>>> = Vec::new();
        for v in vals {
            let rgb = vec![v; W * H * 3];
            let yuv = YUVBuffer::from_rgb8_source(RgbSliceU8::new(&rgb, (W, H)));
            let bits = enc.encode(&yuv).expect("encode frame");
            samples.push(annex_to_nals(&bits.to_vec()));
        }

        let sps = samples[0][0].clone();
        let pps = samples[0][1].clone();
        let timescale: u32 = 1000;
        let mut clip: Vec<u8> = Vec::new();
        {
            let wc = mp4::Mp4Config { major_brand: mp4::FourCC { value: *b"mp41" }, minor_version: 0,
                compatible_brands: vec![mp4::FourCC { value: *b"mp41" }, mp4::FourCC { value: *b"iso5" }], timescale };
            let mut w = mp4::Mp4Writer::write_start(Cursor::new(&mut clip), &wc).expect("mux start");
            let tc = mp4::TrackConfig { track_type: mp4::TrackType::Video, timescale, language: "eng".into(),
                media_conf: mp4::MediaConfig::AvcConfig(mp4::AvcConfig { width: W as u16, height: H as u16,
                    seq_param_set: sps, pic_param_set: pps }) };
            w.add_track(&tc).expect("track");
            let fd = timescale / 10;
            for (i, nals) in samples.iter().enumerate() {
                let s = mp4::Mp4Sample { start_time: i as u64 * fd as u64, duration: fd as u32,
                    rendering_offset: if bframes && i > 0 { fd as i32 } else { 0 }, is_sync: i == 0,
                    bytes: mp4::Bytes::from(nals_to_sample(nals)) };
                w.write_sample(1, &s).expect("sample");
            }
            w.write_end().expect("mux end");
        }
        clip
    }

    /// Mean luma (ITU-R 601) of a decoded PNG.
    fn mean_luma(png: &[u8]) -> f64 {
        let img = image::load_from_memory(png).unwrap().to_rgb8();
        let px = img.as_raw();
        let n = img.width() as usize * img.height() as usize;
        (0..n).map(|i| 0.299 * px[i * 3] as f64 + 0.587 * px[i * 3 + 1] as f64 + 0.114 * px[i * 3 + 2] as f64)
            .sum::<f64>() / n as f64
    }

    /// A B-frame MP4 (composition offsets): asking for every frame is refused with a message that says why and what to
    /// do; asking for a few frames gives the keyframes, marked keyframes_only.
    #[test]
    fn a_b_frame_mp4_gives_keyframes_or_a_clear_refusal() {
        let dir = format!("{}/../target-media", env!("CARGO_MANIFEST_DIR"));
        std::fs::create_dir_all(&dir).unwrap();
        let file = format!("{dir}/video-bframes-test-{}.mp4", std::process::id());
        std::fs::write(&file, make_clip_with(true)).unwrap();
        let e = video_frames(&json!({"op": "video_frames", "file": file, "every_s": 0.0, "max": 100, "width": 64})).unwrap_err();
        let msg = format!("{e:#}");
        assert!(msg.contains("B-frames") && msg.contains("ffmpeg"), "{msg}");
        let r = video_frames(&json!({"op": "video_frames", "file": file, "every_s": 0.0, "max": 3, "width": 64})).unwrap();
        assert_eq!(r["keyframes_only"], json!(true), "{r}");
        assert_eq!(r["frames"].as_array().unwrap().len(), 1, "the one keyframe: {r}");
        let _ = std::fs::remove_file(&file);
    }

    /// Frames at a rate: the one nearest each second; a cap cuts a video off, unless "fit" spreads the cap over the
    /// whole video (a lower rate).
    #[test]
    fn frames_are_picked_at_the_rate_and_fit_the_cap() {
        // 10 s at 30 fps, one a second: frames 0, 30, ..., 270
        assert_eq!(pick_every(300, 30.0, 1.0, 64, true), (0..10).map(|k| k * 30).collect::<Vec<_>>());
        // 29.97 fps: the frame nearest each second, no drift
        let v = pick_every(600, 29.97, 1.0, 64, false);
        assert_eq!(v.len(), 21);
        assert_eq!((v[1], v[10], v[20]), (30, 300, 599));
        // capped at 4 without fit: the first 4 seconds
        assert_eq!(pick_every(300, 30.0, 1.0, 4, false), vec![0, 30, 60, 90]);
        // with fit: 4 frames over the whole 10 s, one each 2.5 s
        assert_eq!(pick_every(300, 30.0, 1.0, 4, true), vec![0, 75, 150, 225]);
        // two frames a second of a 1.5 s clip at 10 fps
        assert_eq!(pick_every(15, 10.0, 0.5, 64, true), vec![0, 5, 10]);
        // a clip shorter than the step: its first frame
        assert_eq!(pick_every(5, 10.0, 1.0, 64, true), vec![0]);
    }

    /// Encode a synthetic H.264 clip to an MP4, read it back with the video_frames op, and check the frame count, fps,
    /// duration and that the first frame is dark while the last is bright.
    #[test]
    fn video_frames_reads_an_mp4_without_ffmpeg() {
        let dir = format!("{}/../target-media", env!("CARGO_MANIFEST_DIR"));
        std::fs::create_dir_all(&dir).unwrap();
        let file = format!("{dir}/video-frame-test-{}.mp4", std::process::id());
        std::fs::write(&file, make_clip()).unwrap();

        let r = video_frames(&json!({"op": "video_frames", "file": file, "every_s": 0.0, "max": 5, "width": 64})).unwrap();
        assert_eq!(r["event"], json!("frames"), "{r}");
        let frames = r["frames"].as_array().unwrap();
        assert_eq!(frames.len(), 5, "every frame is kept");

        let fps = r["fps"].as_f64().unwrap();
        assert!((fps - 10.0).abs() < 0.5, "fps read from the track: {fps}");
        let dur = r["duration_s"].as_f64().unwrap();
        assert!((dur - 0.5).abs() < 0.2, "about half a second: {dur}");

        let first = base64::engine::general_purpose::STANDARD.decode(frames[0]["png"].as_str().unwrap()).unwrap();
        let last = base64::engine::general_purpose::STANDARD.decode(frames[4]["png"].as_str().unwrap()).unwrap();
        assert!(mean_luma(&first) < 20.0, "the first frame is dark: {}", mean_luma(&first));
        assert!(mean_luma(&last) > 200.0, "the last frame is bright: {}", mean_luma(&last));

        let _ = std::fs::remove_file(&file);
    }
}
