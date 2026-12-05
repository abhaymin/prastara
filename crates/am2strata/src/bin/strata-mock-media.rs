//! A stand-in for am2strata-media in the tests: the same JSON-lines protocol, a 1x1 PNG per image, every command
//! recorded to $MOCK_MEDIA_RECORD. A prompt containing FAIL answers with an error.

use base64::Engine as _;
use std::io::{BufRead, Write};

const PNG: &str = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==";

fn emit(v: serde_json::Value) {
    let mut o = std::io::stdout().lock();
    let _ = writeln!(o, "{v}");
    let _ = o.flush();
}

fn main() {
    let record = std::env::var("MOCK_MEDIA_RECORD").ok();
    emit(serde_json::json!({"event": "ready", "cuda": false, "version": "mock", "video_formats": ["mp4", "apng", "gif"]}));
    for line in std::io::stdin().lock().lines().map_while(Result::ok) {
        if let Some(r) = &record {
            if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(r) {
                let _ = writeln!(f, "{line}");
            }
        }
        let cmd: serde_json::Value = serde_json::from_str(&line).unwrap_or_default();
        match cmd["op"].as_str().unwrap_or("") {
            "chain" => {
                let r = &cmd["request"];
                // scenes come as the chain's own stages (one clip each); a single scene as total_frames
                let stages = r["stages"].as_array().map(|a| (a.len() as u64, a.iter().map(|s| s["frames"].as_u64().unwrap_or(0)).sum::<u64>()));
                let clips = stages.map(|s| s.0).unwrap_or_else(|| r["total_frames"].as_u64().unwrap_or(0).div_ceil(r["clip_frames"].as_u64().unwrap_or(1).max(1)));
                let total = stages.map(|s| serde_json::json!(s.1)).unwrap_or(r["total_frames"].clone());
                for st in 1..=3u64 {
                    emit(serde_json::json!({"event": "step", "step": st, "total": 3, "stage": 1, "stages": clips}));
                }
                emit(serde_json::json!({"event": "video", "format": r["output_format"], "width": r["width"], "height": r["height"],
                                        "frames": total, "fps": r["fps"], "clips": clips, "data": "AAAAIGZ0eXBpc29t"}));
                emit(serde_json::json!({"event": "done", "ms": 1}));
            }
            "generate" => {
                let r = &cmd["request"];
                // a slow job, for the queue's tests
                if let Some(ms) = std::env::var("MOCK_MEDIA_DELAY_MS").ok().and_then(|v| v.parse::<u64>().ok()) {
                    std::thread::sleep(std::time::Duration::from_millis(ms));
                }
                if r["prompt"].as_str().unwrap_or("").contains("FAIL") {
                    emit(serde_json::json!({"event": "error", "message": "mock failure"}));
                    continue;
                }
                // "OOM" in the prompt: the graphics card runs out of memory unless the VAE decodes on the CPU
                if r["prompt"].as_str().unwrap_or("").contains("OOM") && r["placement"]["advanced"]["vae"]["kind"] != "cpu" {
                    emit(serde_json::json!({"event": "error", "message": "DriverError(CUDA_ERROR_OUT_OF_MEMORY)"}));
                    continue;
                }
                let steps = r["steps"].as_u64().unwrap_or(8);
                for s in 1..=steps {
                    emit(serde_json::json!({"event": "step", "step": s, "total": steps}));
                }
                if r["frames"].is_u64() {
                    emit(serde_json::json!({"event": "video", "format": r["output_format"], "width": r["width"], "height": r["height"],
                                            "frames": r["frames"], "fps": r["fps"], "data": "AAAAIGZ0eXBpc29t"}));
                } else {
                    emit(serde_json::json!({"event": "image", "index": 0, "width": r["width"], "height": r["height"], "png": PNG}));
                }
                emit(serde_json::json!({"event": "done", "ms": 5, "seed": r["seed"]}));
            }
            // the MP4/H.264 frames op (am2strata-media's video_frames): `max` tiny frames, 4 fps, the file must exist
            "video_frames" => {
                let path = cmd["file"].as_str().unwrap_or("");
                if !std::path::Path::new(path).is_file() {
                    emit(serde_json::json!({"event": "error", "message": format!("{path}: the file was not found")}));
                } else if let Some(secs) = std::fs::read(path).ok().and_then(|b| String::from_utf8(b).ok())
                    .and_then(|t| t.strip_prefix("MOCKVIDEO ").and_then(|n| n.trim().parse::<f64>().ok()))
                {
                    // "MOCKVIDEO <seconds>": a clip of that length at 4 fps, sampled as the real op does (one frame each
                    // every_s, at most max; "fit" spreads max over the whole clip); each frame's bytes differ (its index
                    // after the PNG's end), so each is encoded on its own
                    let total = (secs * 4.0).round().max(1.0) as usize;
                    let max = cmd["max"].as_u64().unwrap_or(total as u64) as usize;
                    let mut step = cmd["every_s"].as_f64().filter(|e| *e > 0.0).unwrap_or(secs / max.max(1) as f64);
                    if cmd["fit"] == true && (secs / step).ceil() as usize > max {
                        step = secs / max as f64;
                    }
                    let png = base64::engine::general_purpose::STANDARD.decode(PNG).unwrap();
                    let mut frames = Vec::new();
                    let mut k = 0usize;
                    while (k as f64 * step) < secs - 1e-9 && frames.len() < max {
                        let i = ((k as f64 * step * 4.0).round() as usize).min(total - 1);
                        let mut b = png.clone();
                        b.extend_from_slice(format!("frame{i}").as_bytes());
                        frames.push(serde_json::json!({"t": i as f64 / 4.0, "png": base64::engine::general_purpose::STANDARD.encode(b)}));
                        k += 1;
                    }
                    emit(serde_json::json!({"event": "frames", "fps": 4.0, "duration_s": secs, "width": 1, "height": 1, "frames": frames}));
                } else {
                    let n = cmd["max"].as_u64().unwrap_or(4).min(4) as usize;
                    let frames: Vec<_> = (0..n).map(|i| serde_json::json!({"t": i as f64 * 0.25, "png": PNG})).collect();
                    emit(serde_json::json!({"event": "frames", "fps": 4.0, "duration_s": n as f64 * 0.25, "width": 1, "height": 1, "frames": frames}));
                }
            }
            "transcribe" => {
                let n = cmd["audio"].as_str().unwrap_or("").len();
                let text = if cmd["translate"] == true { "Hello in English." } else { "Hello world." };
                emit(serde_json::json!({"event": "segment", "id": 0, "start": 0.0, "end": 1.5, "text": text}));
                emit(serde_json::json!({"event": "transcript", "text": text, "language": cmd["language"].as_str().unwrap_or("en"),
                    "duration": 1.5, "task": if cmd["translate"] == true { "translate" } else { "transcribe" }, "bytes_b64": n,
                    "device": cmd["device"], "segments": [{"id": 0, "start": 0.0, "end": 1.5, "text": text}]}));
            }
            // media analyze (CPU only, no model): a fixed, plausible music analysis for the tests (window echoed so a test
            // can see from_s / seconds reached it); the real engine does the DSP over MP3, WAV, FLAC, AAC, OGG
            "analyze" => {
                let r = serde_json::json!({"event": "analysis", "from_s": cmd["from_s"].clone(), "seconds": cmd["seconds"].clone(),
                    "tempo": {"bpm": 60.0, "confidence": 0.25, "steady_pulse": false},
                    "repeat": {"period_s": 20.3, "confidence": 0.53, "repeats_in_section": 6.0},
                    "pitch": {"tonic": {"hz": 220.0, "note": "A3", "confidence": 0.70},
                              "range": {"low_hz": 140.0, "high_hz": 380.0},
                              "swaras": [{"name": "Sa", "share": 0.50}, {"name": "Pa", "share": 0.30}, {"name": "ma", "share": 0.20}]},
                    "phrases": [
                        {"start_s": 1.0, "end_s": 6.0, "median_note": "A3", "notes": ["Sa", "Pa"]},
                        {"start_s": 8.0, "end_s": 12.0, "median_note": "A3", "notes": ["Sa"]}]});
                emit(r);
            }
            // media sing-check (CPU only, no model): a fixed, plausible score comparison for the tests; the real engine runs
            // check() over the audio against the score. summary.syllables is the number of events in the received score, so a
            // test can see the score reached the engine unchanged (as an inline object or via `score` text).
            "sing_check" => {
                let syllables = match &cmd["score"] {
                    serde_json::Value::Array(a) => a.len(),
                    _ => cmd["score"].get("events").and_then(serde_json::Value::as_array).map(Vec::len).unwrap_or(0),
                };
                emit(serde_json::json!({"event":"sing_check","events":[],"faults":[],
                    "summary":{"median_abs_cents":0.0,"median_abs_onset_ms":0.0,"faults":0,"syllables":syllables}}));
            }
            // media syllables: one cut per syllable asked for (or one for a whole word), never a hum
            "syllables" => {
                let n = cmd["texts"].as_array().map(Vec::len).unwrap_or(1).max(1);
                let cuts: Vec<serde_json::Value> = (0..n).map(|k| { let t = k as f64 * 0.2;
                    serde_json::json!({"text": cmd["texts"][k].as_str().or(cmd["text"].as_str()).unwrap_or(""),
                                       "start_s": t, "vowel_start_s": t + 0.05, "vowel_end_s": t + 0.18, "end_s": t + 0.2}) }).collect();
                emit(serde_json::json!({"event": "syllables", "syllables": cuts, "hum_score": 0.05, "hum": false,
                                        "confidence": 1.0, "trusted": true, "seconds": 0.2 * n as f64}));
            }
            "song" => {
                for s in 1..=8u64 {
                    emit(serde_json::json!({"event": "step", "step": s, "total": 8}));
                }
                // MOCK_MEDIA_OOM: a Mac short of unified memory, as ACE-Step failed on one (2026-11-27)
                if std::env::var("MOCK_MEDIA_OOM").is_ok() {
                    emit(serde_json::json!({"event": "error", "message": "Metal error: Command buffer execution failed: Insufficient Memory (00000008:kIOGPUCommandBufferCallbackErrorOutOfMemory)"}));
                    continue;
                }
                // a 2 s stereo WAV at 48 kHz (a quiet tone); a continuation ("continue_from") answers as the engine
                // does: its audio starts replaces_s before the source's end
                let n = 96_000usize;
                let mut w: Vec<u8> = Vec::with_capacity(44 + n * 4);
                w.extend_from_slice(b"RIFF");
                w.extend_from_slice(&(36 + n as u32 * 4).to_le_bytes());
                w.extend_from_slice(b"WAVEfmt ");
                w.extend_from_slice(&[16, 0, 0, 0, 1, 0, 2, 0]);
                w.extend_from_slice(&48000u32.to_le_bytes());
                w.extend_from_slice(&(48000u32 * 4).to_le_bytes());
                w.extend_from_slice(&[4, 0, 16, 0]);
                w.extend_from_slice(b"data");
                w.extend_from_slice(&(n as u32 * 4).to_le_bytes());
                for i in 0..n {
                    let v = ((i as f32 * 0.05).sin() * 3000.0) as i16;
                    w.extend_from_slice(&v.to_le_bytes());
                    w.extend_from_slice(&v.to_le_bytes());
                }
                let continued = cmd["continue_from"].as_str().is_some_and(|c| !c.is_empty());
                emit(serde_json::json!({"event": "song", "format": "wav", "sample_rate": 48000, "seconds": 2.0,
                    "continued": continued, "replaces_s": if continued { 0.48 } else { 0.0 },
                    "data": base64::Engine::encode(&base64::engine::general_purpose::STANDARD, &w)}));
            }
            "speak" => {
                // slow speech, for Talk's barge-in test
                if let Some(ms) = std::env::var("MOCK_SPEAK_DELAY_MS").ok().and_then(|v| v.parse::<u64>().ok()) {
                    std::thread::sleep(std::time::Duration::from_millis(ms));
                }
                emit(serde_json::json!({"event": "part", "done": 1, "total": 1}));
                // a valid 1-sample WAV
                emit(serde_json::json!({"event": "speech", "format": "wav", "sample_rate": 44100, "seconds": 0.5,
                    "data": "UklGRiYAAABXQVZFZm10IBAAAAABAAEARKwAAIhYAQACABAAZGF0YQIAAAAAAA=="}));
            }
            // vocal isolation: the voice is the input, the background silence (a valid WAV each)
            "separate" => {
                emit(serde_json::json!({"event": "separated", "sample_rate": 44100, "seconds": 1.0, "vocals": cmd["audio"],
                    "background": "UklGRiYAAABXQVZFZm10IBAAAAABAAEARKwAAIhYAQACABAAZGF0YQIAAAAAAA=="}));
            }
            // speaker diarization: alternating speakers over the segments given (or one per 2 s window of a 4 s clip)
            "diarize" => {
                let n = cmd["segments"].as_array().map(|a| a.len()).unwrap_or(2);
                let labels: Vec<usize> = (0..n).map(|i| i % 2).collect();
                emit(serde_json::json!({"event": "diarized", "labels": labels, "speakers": n.min(2)}));
            }
            "unload" | "unload_audio" => emit(serde_json::json!({"event": "unloaded"})),
            "load" => emit(serde_json::json!({"event": "loaded", "model": cmd["model"]})),
            "pull" => {
                // a download's progress, as the engine reports it
                for done in [0u64, 400_000_000, 1_000_000_000] {
                    emit(serde_json::json!({"event": "progress", "model": cmd["model"], "file": "model.safetensors",
                                            "file_index": 1, "files": 1, "done": done, "total": 1_000_000_000u64}));
                    std::thread::sleep(std::time::Duration::from_millis(150));
                }
                emit(serde_json::json!({"event": "pulled", "model": cmd["model"]}))
            }
            "accept_license" => emit(serde_json::json!({"event": "accepted", "id": cmd["id"]})),
            "list" => emit(serde_json::json!({"event": "models", "models": [
                {"name": "z-image-turbo:q8", "kind": "image", "family": "z-image", "size_gb": 13.8, "downloaded": true, "gated": false},
                {"name": "flux2-klein:q4", "kind": "image", "family": "flux2", "size_gb": 10.1, "downloaded": false, "gated": false},
                {"name": "chatr-omni-qwen-image-2.1:q8", "kind": "image", "family": "qwen-image21", "size_gb": 26.6, "downloaded": true,
                 "gated": false, "edits": true, "license": {"id": "qwen-research", "name": "Qwen Research License Agreement", "accepted": false}},
                {"name": "whisper-base", "kind": "audio", "task": "stt", "family": "whisper", "size_gb": 0.29, "downloaded": true, "gated": false},
                {"name": "parler-tts-mini-v1", "kind": "audio", "task": "tts", "family": "parler-tts", "size_gb": 3.51, "downloaded": true, "gated": false,
                 "licence": "Apache-2.0"},
                {"name": "whisper-large-v3-turbo", "kind": "audio", "task": "stt", "family": "whisper", "size_gb": 1.62, "downloaded": false, "gated": false},
                {"name": "chatterbox-turbo", "kind": "audio", "task": "tts", "family": "chatterbox", "runtime": "onnx", "size_gb": 3.29,
                 "downloaded": true, "gated": false, "licence": "MIT"},
                {"name": "ace-step-1.5-turbo", "kind": "music", "family": "ace-step", "size_gb": 6.3,
                 "downloaded": std::env::var("MOCK_NO_MUSIC").is_err(), "gated": false},
                {"name": "chatterbox-multilingual", "kind": "audio", "task": "tts", "family": "chatterbox", "runtime": "onnx", "size_gb": 3.27,
                 "downloaded": std::env::var("MOCK_NO_MULTILINGUAL").is_err(), "gated": false,
                 "languages": [{"code": "es", "name": "Spanish"}, {"code": "fr", "name": "French"}, {"code": "hi", "name": "Hindi"},
                               {"code": "en", "name": "English"}]},
                {"name": "omnivoice", "kind": "audio", "task": "tts", "family": "omnivoice", "size_gb": 3.27, "downloaded": true,
                 "gated": false, "licence": "CC-BY-NC-4.0", "private": true,
                 "languages": [{"code": "hi", "name": "Hindi"}, {"code": "ml", "name": "Malayalam"}, {"code": "ta", "name": "Tamil"},
                               {"code": "en", "name": "English"}]},
                {"name": "maya2", "kind": "audio", "task": "tts", "family": "maya2", "size_gb": 5.47, "downloaded": true,
                 "gated": false, "licence": "Apache-2.0", "voices": ["laura", "jon", "Ahana", "Siddhant"],
                 "languages": [{"code": "hi", "name": "Hindi"}, {"code": "ml", "name": "Malayalam"}, {"code": "ta", "name": "Tamil"},
                               {"code": "en", "name": "English"}]},
                {"name": "demucs", "kind": "audio", "task": "separate", "family": "demucs", "size_gb": 0.08, "downloaded": true,
                 "gated": false, "licence": "MIT"},
                {"name": "wan21-t2v-1.3b:turbo", "kind": "video", "family": "wan", "size_gb": 4.2, "downloaded": true, "gated": false,
                 "continues": false, "defaults": {"steps": 3, "guidance": 1.0, "width": 832, "height": 480, "frames": 81, "fps": 16}},
                {"name": "wan22-ti2v-5b:q8", "kind": "video", "family": "wan", "size_gb": 16.9, "downloaded": true, "gated": false, "continues": true,
                 "defaults": {"steps": 30, "guidance": 5.0, "width": 1280, "height": 704, "frames": 121, "fps": 24}}]})),
            "remove_plan" if cmd["model"] == "z-image-turbo:q8" => emit(serde_json::json!({"event": "removal", "model": cmd["model"],
                "files": [{"path": "/mock/z-image-turbo-q8/z.gguf", "bytes": 6_580_000_000u64}],
                "kept": [{"path": "/mock/shared/z-image/vae.safetensors", "used_by": ["z-image-te"]}], "bytes": 6_580_000_000u64})),
            "remove" if cmd["model"] == "z-image-turbo:q8" => emit(serde_json::json!({"event": "removed", "model": cmd["model"],
                "freed_bytes": 6_580_000_000u64, "removed": ["/mock/z-image-turbo-q8/z.gguf"], "warnings": []})),
            "remove_plan" | "remove" => emit(serde_json::json!({"event": "error", "message": format!("{} is not downloaded", cmd["model"].as_str().unwrap_or(""))})),
            _ => emit(serde_json::json!({"event": "error", "message": "unknown op"})),
        }
    }
}
