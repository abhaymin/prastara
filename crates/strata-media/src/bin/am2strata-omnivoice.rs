//! `am2strata-omnivoice`: OmniVoice's Rust port on its own, for the parity checks against the reference and for timing
//! (the media engine runs the same code for Vani). CPU unless --cuda.
//!
//!   am2strata-omnivoice decode <codes.json> <out.wav>            codes [[8 rows of T]] -> 24 kHz WAV
//!   am2strata-omnivoice encode <in.wav> <codes.json>             a clip -> its codes (the codec's encoder)
//!   am2strata-omnivoice gen --text T [--lang hi] [--instruct "female, low pitch"] [--ref-wav a.wav --ref-text "…"]
//!                          [--ref-codes c.json] [--frames N] [--steps 32] [--pt 5] [--seed 0] [--codes out.json]
//!                          [--wav out.wav] [--logp0 out.json]
//!
//! Environment: AM2STRATA_OMNIVOICE_DIR or AM2STRATA_MODELS_DIR (its omnivoice folder).

#[path = "../higgs_codec.rs"]
mod higgs_codec;
#[path = "../omnivoice.rs"]
mod omnivoice;
#[path = "../kokoro.rs"]
#[allow(dead_code)]
mod kokoro;
#[path = "../demucs.rs"]
#[allow(dead_code)]
mod demucs;
#[path = "../maya2.rs"]
#[allow(dead_code)]
mod maya2;
#[path = "../ecapa.rs"]
#[allow(dead_code)]
mod ecapa;
#[path = "../audio.rs"]
#[allow(dead_code)]
mod audio;
#[path = "../parler_hf.rs"]
#[allow(dead_code)]
mod parler_hf;

use anyhow::{anyhow, Context, Result};
use serde_json::{json, Value};
use std::path::PathBuf;

fn arg(a: &[String], k: &str) -> Option<String> {
    a.iter().position(|x| x == k).and_then(|i| a.get(i + 1)).cloned()
}

fn read_codes(p: &str) -> Result<Vec<Vec<u32>>> {
    let v: Value = serde_json::from_slice(&std::fs::read(p).with_context(|| p.to_string())?)?;
    let rows = v.get("codes").unwrap_or(&v);
    Ok(rows.as_array().ok_or_else(|| anyhow!("codes: a list of 8 rows"))?.iter()
        .map(|r| r.as_array().map(|a| a.iter().map(|x| x.as_u64().unwrap_or(0) as u32).collect()).unwrap_or_default()).collect())
}

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let dev = if a.iter().any(|x| x == "--cuda") { candle_core::Device::cuda_if_available(0)? } else { candle_core::Device::Cpu };
    let dir = omnivoice::find_dir(None).map(Ok).unwrap_or_else(|| std::env::var("AM2STRATA_OMNIVOICE_DIR").map(PathBuf::from)
        .map_err(|_| anyhow!("OmniVoice's folder was not found: set AM2STRATA_OMNIVOICE_DIR")))?;
    let t0 = std::time::Instant::now();
    match a.get(1).map(String::as_str) {
        Some("decode") => {
            let vb = higgs_codec::open(&dir.join("audio_tokenizer/model.safetensors"), &dev)?;
            let d = higgs_codec::Decoder::load(&vb)?;
            let codes = read_codes(&a[2])?;
            let t1 = std::time::Instant::now();
            let pcm = d.decode(&codes, &dev)?;
            std::fs::write(&a[3], audio::wav(&pcm, higgs_codec::RATE))?;
            let secs = pcm.len() as f64 / higgs_codec::RATE as f64;
            println!("{}", json!({"samples": pcm.len(), "seconds": secs, "decode_s": t1.elapsed().as_secs_f64(),
                                  "rtf": t1.elapsed().as_secs_f64() / secs.max(1e-3)}));
        }
        Some("encode") => {
            let vb = higgs_codec::open(&dir.join("audio_tokenizer/model.safetensors"), &dev)?;
            let e = higgs_codec::Encoder::load(&vb)?;
            let (pcm, r, _) = audio::decode(std::fs::read(&a[2])?)?;
            let x = if r == higgs_codec::RATE { pcm } else { higgs_codec::resample_sinc(&pcm, r, higgs_codec::RATE) };
            let n = x.len() / higgs_codec::HOP * higgs_codec::HOP;
            let t1 = std::time::Instant::now();
            let codes = e.encode(&x[..n], &dev)?;
            std::fs::write(&a[3], serde_json::to_vec(&json!({"codes": codes}))?)?;
            println!("{}", json!({"frames": codes[0].len(), "encode_s": t1.elapsed().as_secs_f64()}));
        }
        Some("gen") => {
            let mut ov = omnivoice::OmniVoice::load(&dir, "omnivoice", &dev)?;
            let load_s = t0.elapsed().as_secs_f64();
            let text = arg(&a, "--text").ok_or_else(|| anyhow!("--text"))?;
            let lang = arg(&a, "--lang");
            let instruct = arg(&a, "--instruct");
            let mut s = omnivoice::Settings::default();
            if let Some(n) = arg(&a, "--steps") { s.steps = n.parse()?; }
            if let Some(n) = arg(&a, "--pt") { s.position_temperature = n.parse()?; }
            if let Some(n) = arg(&a, "--seed") { s.seed = n.parse()?; }
            if let Some(n) = arg(&a, "--guidance") { s.guidance = n.parse()?; }
            let reference = match (arg(&a, "--ref-codes"), arg(&a, "--ref-wav")) {
                (Some(c), _) => Some(omnivoice::Reference { codes: read_codes(&c)?, text: arg(&a, "--ref-text").unwrap_or_default(), rms: None }),
                (None, Some(w)) => {
                    let (pcm, r, _) = audio::decode(std::fs::read(&w)?)?;
                    Some(ov.reference(&pcm, r, &arg(&a, "--ref-text").unwrap_or_default())?)
                }
                _ => None,
            };
            let rref = reference.as_ref().map(|r| (r.text.as_str(), r.codes[0].len()));
            let frames = arg(&a, "--frames").map(|f| f.parse()).transpose()?.unwrap_or_else(|| omnivoice::estimate_frames(&text, rref, 1.0));
            if let Some(p) = arg(&a, "--logp0") {
                // the first step's log-probabilities of the conditional sequence (for the parity check)
                let (rows, audio_mask) = ov.prompt(&text, frames, reference.as_ref(), lang.as_deref(), instruct.as_deref(), s.denoise)?;
                let lp = ov.target_log_probs(&rows, &audio_mask, frames)?;
                let ids: Vec<u32> = rows[0].clone();
                std::fs::write(&p, serde_json::to_vec(&json!({"ids": ids, "logp": lp.to_vec3::<f32>()?}))?)?;
            }
            let t1 = std::time::Instant::now();
            let codes = ov.generate_codes(&text, frames, reference.as_ref(), lang.as_deref(), instruct.as_deref(), &s, &mut |_, _| {})?;
            let gen_s = t1.elapsed().as_secs_f64();
            if let Some(p) = arg(&a, "--codes") {
                std::fs::write(&p, serde_json::to_vec(&json!({"codes": codes}))?)?;
            }
            let t2 = std::time::Instant::now();
            let pcm = ov.decode(&codes)?;
            let dec_s = t2.elapsed().as_secs_f64();
            if let Some(p) = arg(&a, "--wav") {
                std::fs::write(&p, audio::wav(&pcm, higgs_codec::RATE))?;
            }
            let secs = pcm.len() as f64 / higgs_codec::RATE as f64;
            println!("{}", json!({"frames": frames, "seconds": secs, "load_s": load_s, "gen_s": gen_s, "decode_s": dec_s,
                                  "rtf": (gen_s + dec_s) / secs.max(1e-3), "steps": s.steps}));
        }
        _ => eprintln!("am2strata-omnivoice decode|encode|gen …"),
    }
    Ok(())
}
