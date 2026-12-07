//! `am2strata-demucs`: the htdemucs Rust port on its own, for the parity checks and timing (the media engine runs the
//! same code). CPU unless --cuda.
//!
//!   am2strata-demucs separate <in.wav> <out-prefix> [--raw]   four stems: <prefix>-drums.wav … -vocals.wav
//!
//! Environment: AM2STRATA_DEMUCS_DIR or AM2STRATA_MODELS_DIR (its demucs folder).

#[path = "../demucs.rs"]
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
#[path = "../omnivoice.rs"]
#[allow(dead_code)]
mod omnivoice;
#[path = "../higgs_codec.rs"]
#[allow(dead_code)]
mod higgs_codec;
#[path = "../kokoro.rs"]
#[allow(dead_code)]
mod kokoro;

use anyhow::{anyhow, Result};

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let dev = if a.iter().any(|x| x == "--cuda") { candle_core::Device::cuda_if_available(0)? } else { candle_core::Device::Cpu };
    let dir = demucs::find_dir(None).ok_or_else(|| anyhow!("Demucs's folder was not found: set AM2STRATA_DEMUCS_DIR"))?;
    match a.get(1).map(String::as_str) {
        Some("separate") => {
            let (input, prefix) = (a.get(2).ok_or_else(|| anyhow!("the input"))?, a.get(3).ok_or_else(|| anyhow!("the output prefix"))?);
            let t0 = std::time::Instant::now();
            let m = demucs::Demucs::load(&dir, &dev)?;
            let load_s = t0.elapsed().as_secs_f64();
            let (stereo, secs) = audio::decode_stereo(std::fs::read(input)?, demucs::RATE)?;
            let t1 = std::time::Instant::now();
            let stems = m.separate(&stereo, &mut |i, n| eprintln!("segment {i} of {n}"))?;
            let sep_s = t1.elapsed().as_secs_f64();
            for (s, name) in demucs::SOURCES.iter().enumerate() {
                if a.iter().any(|x| x == "--raw") {
                    let mut b = Vec::new();
                    for i in 0..stems[s][0].len() {
                        for ch in 0..2 {
                            b.extend_from_slice(&stems[s][ch][i].to_le_bytes());
                        }
                    }
                    std::fs::write(format!("{prefix}-{name}.f32"), b)?;
                }
                let mono: Vec<f32> = (0..stems[s][0].len()).map(|i| (stems[s][0][i] + stems[s][1][i]) / 2.0).collect();
                std::fs::write(format!("{prefix}-{name}.wav"), audio::wav(&mono, demucs::RATE))?;
            }
            println!("{}", serde_json::json!({"seconds": secs, "load_s": load_s, "separate_s": sep_s, "rtf": sep_s / secs.max(1e-3)}));
        }
        Some("segment") => {
            // one segment through the network (the parity checks): <in.f32: 2 × 343980 interleaved> <out.f32>
            let m = demucs::Demucs::load(&dir, &dev)?;
            let b = std::fs::read(a.get(2).ok_or_else(|| anyhow!("the input"))?)?;
            let v: Vec<f32> = b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            let seg: [Vec<f32>; 2] = [v.iter().step_by(2).copied().collect(), v.iter().skip(1).step_by(2).copied().collect()];
            let y = m.forward(&seg)?;
            let mut o = Vec::new();
            for s in &y { for ch in s { for x in ch { o.extend_from_slice(&x.to_le_bytes()); } } }
            std::fs::write(a.get(3).ok_or_else(|| anyhow!("the output"))?, o)?;
        }
        _ => eprintln!("am2strata-demucs separate <in.wav> <out-prefix> [--raw]"),
    }
    Ok(())
}
