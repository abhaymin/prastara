//! `am2strata-kokoro`: Kokoro-82M's Rust port on its own, for the parity checks and timing (the media engine runs the
//! same code). CPU unless --cuda.
//!
//!   am2strata-kokoro phonemes "<text>" [--lang en|hi]
//!   am2strata-kokoro speak (--phonemes P | --text T [--lang en|hi]) [--voice af_heart] [--speed 1] [--noise off|<seed>] --wav out.wav
//!
//! Environment: AM2STRATA_KOKORO_DIR or AM2STRATA_MODELS_DIR (its kokoro folder).

#[path = "../omnivoice.rs"]
#[allow(dead_code)]
mod omnivoice;
#[path = "../higgs_codec.rs"]
#[allow(dead_code)]
mod higgs_codec;
#[path = "../kokoro.rs"]
mod kokoro;
#[path = "../kokoro_g2p.rs"]
mod kokoro_g2p;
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

use anyhow::{anyhow, Result};
use serde_json::json;

fn arg(a: &[String], k: &str) -> Option<String> {
    a.iter().position(|x| x == k).and_then(|i| a.get(i + 1)).cloned()
}

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let dir = kokoro::find_dir(None).ok_or_else(|| anyhow!("Kokoro's folder was not found: set AM2STRATA_KOKORO_DIR"))?;
    let lang = arg(&a, "--lang").unwrap_or_else(|| "en".into());
    let g2p = |t: &str| -> Result<String> {
        Ok(if lang == "hi" { kokoro_g2p::hindi(t) } else { kokoro_g2p::English::load(&dir)?.phonemes(t) })
    };
    match a.get(1).map(String::as_str) {
        Some("phonemes") => println!("{}", g2p(a.get(2).ok_or_else(|| anyhow!("the text"))?)?),
        Some("speak") => {
            let dev = if a.iter().any(|x| x == "--cuda") { candle_core::Device::cuda_if_available(0)? } else { candle_core::Device::Cpu };
            let t0 = std::time::Instant::now();
            let mut k = kokoro::Kokoro::load(&dir, &dev)?;
            let load_s = t0.elapsed().as_secs_f64();
            let ph = match arg(&a, "--phonemes") { Some(p) => p, None => g2p(&arg(&a, "--text").ok_or_else(|| anyhow!("--text or --phonemes"))?)? };
            let noise = match arg(&a, "--noise").as_deref() { Some("off") => kokoro::Noise::Off, Some(s) => kokoro::Noise::Seed(s.parse()?), None => kokoro::Noise::Seed(0) };
            let voice = arg(&a, "--voice").unwrap_or_else(|| if lang == "hi" { "hf_alpha".into() } else { "af_heart".into() });
            let speed: f32 = arg(&a, "--speed").map(|s| s.parse()).transpose()?.unwrap_or(1.0);
            let t1 = std::time::Instant::now();
            let (pcm, frames) = k.speak_phonemes(&ph, &voice, speed, noise)?;
            let gen_s = t1.elapsed().as_secs_f64();
            if let Some(p) = arg(&a, "--wav") {
                if arg(&a, "--f32").is_some() || a.iter().any(|x| x == "--f32") {
                    let mut b = Vec::new();
                    for v in &pcm { b.extend_from_slice(&v.to_le_bytes()); }
                    std::fs::write(format!("{p}.f32"), b)?;
                }
                std::fs::write(&p, audio::wav(&pcm, kokoro::RATE))?;
            }
            let secs = pcm.len() as f64 / kokoro::RATE as f64;
            println!("{}", json!({"phonemes": ph, "durations": frames, "seconds": secs, "load_s": load_s, "gen_s": gen_s, "rtf": gen_s / secs.max(1e-3)}));
        }
        _ => eprintln!("am2strata-kokoro phonemes|speak …"),
    }
    Ok(())
}
