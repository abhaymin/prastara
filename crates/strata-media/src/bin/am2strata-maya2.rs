//! `am2strata-maya2`: Maya 2 Native's Rust port on its own, for the parity checks against the reference and for timing
//! (the media engine runs the same code for Vani). CPU only.
//!
//!   am2strata-maya2 ecapa <clip.wav> [<out.json>]                the ECAPA-192 speaker embedding (and the filterbank)
//!   am2strata-maya2 encode <clip.wav> <codes.json>               a clip -> its 32 Mimi codebooks
//!   am2strata-maya2 decode <codes.json> <out.wav>                codes [[32 rows of T]] -> 24 kHz WAV
//!   am2strata-maya2 gen --text T --lang hi [--ref-wav a.wav --ref-text "…" [--ref-lang hi]] [--ref-codes c.json --ecapa e.json]
//!                       [--voice Name] [--greedy] [--frames N] [--seed S] [--codes out.json] [--wav out.wav]
//!   am2strata-maya2 parity <oracle.json> --ref-codes c.json --ecapa e.json --ref-text T --ref-lang L --text T --lang L
//!                       the prompt, codebook 0 and the depth codes against a reference run (greedy), free-running and
//!                       teacher-forced
//!
//! Environment: AM2STRATA_MAYA2_DIR or AM2STRATA_MODELS_DIR (its maya2-native folder, with mimi and ecapa beside it).

#[path = "../maya2.rs"]
mod maya2;
#[path = "../ecapa.rs"]
mod ecapa;
#[path = "../higgs_codec.rs"]
#[allow(dead_code)]
mod higgs_codec;
#[path = "../omnivoice.rs"]
#[allow(dead_code)]
mod omnivoice;
#[path = "../kokoro.rs"]
#[allow(dead_code)]
mod kokoro;
#[path = "../demucs.rs"]
#[allow(dead_code)]
mod demucs;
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

fn read_json(p: &str) -> Result<Value> {
    Ok(serde_json::from_slice(&std::fs::read(p).with_context(|| p.to_string())?)?)
}

fn codes_of(v: &Value) -> Vec<Vec<u32>> {
    let rows = v.get("codes").unwrap_or(v);
    rows.as_array().into_iter().flatten()
        .map(|r| r.as_array().map(|a| a.iter().map(|x| x.as_u64().unwrap_or(0) as u32).collect()).unwrap_or_default()).collect()
}

fn floats(v: &Value) -> Vec<f32> {
    v.as_array().into_iter().flatten().map(|x| x.as_f64().unwrap_or(0.0) as f32).collect()
}

fn load_clip(p: &str) -> Result<(Vec<f32>, u32)> {
    let (pcm, r, _) = audio::decode(std::fs::read(p).with_context(|| p.to_string())?)?;
    Ok((pcm, r))
}

fn dirs() -> Result<(PathBuf, PathBuf, Option<PathBuf>)> {
    let dir = maya2::find_dir(None).ok_or_else(|| anyhow!("Maya 2's folder was not found: set AM2STRATA_MAYA2_DIR (mimi beside it)"))?;
    let mimi = maya2::sibling(&dir, "mimi").ok_or_else(|| anyhow!("Mimi's folder was not found beside Maya 2's"))?;
    Ok((dir.clone(), mimi, maya2::sibling(&dir, "ecapa")))
}

fn snr_db(reference: &[f32], x: &[f32]) -> f64 {
    let n = reference.len().min(x.len());
    let s: f64 = reference[..n].iter().map(|v| (*v as f64).powi(2)).sum();
    let e: f64 = reference[..n].iter().zip(&x[..n]).map(|(a, b)| (*a as f64 - *b as f64).powi(2)).sum();
    10.0 * (s / e.max(1e-30)).log10()
}

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let t0 = std::time::Instant::now();
    match a.get(1).map(String::as_str) {
        Some("ecapa") => {
            let (_, _, e) = dirs()?;
            let enc = ecapa::Ecapa::load(&e.ok_or_else(|| anyhow!("the ecapa folder was not found"))?)?;
            let (pcm, r) = load_clip(&a[2])?;
            let x = ecapa::resample_poly(&pcm, r, 24000);
            let t1 = std::time::Instant::now();
            let emb = enc.embed24(&x)?;
            let mut out = json!({"emb": emb, "seconds": t1.elapsed().as_secs_f64()});
            if let Some(o) = a.get(3) {
                let x16 = ecapa::resample_poly(&x, 24000, 16000);
                out["fbank"] = json!(ecapa::fbank(&x16));
                out["w16"] = json!(x16[..x16.len().min(4000)].to_vec());
                out["n16"] = json!(x16.len());
                std::fs::write(o, serde_json::to_vec(&out)?)?;
            }
            println!("{}", json!({"emb": &emb[..4], "seconds": out["seconds"]}));
        }
        Some("cmp-ecapa") => {
            // cmp-ecapa <rust.json> <oracle.json>: the resampled audio, the filterbank and the embedding
            let (r, o) = (read_json(&a[2])?, read_json(&a[3])?);
            let max_diff = |x: &Vec<f32>, y: &Vec<f32>| x.iter().zip(y).map(|(p, q)| (p - q).abs()).fold(0f32, f32::max);
            let w = max_diff(&floats(&r["w16"]), &floats(&o["w16"]));
            let fr: Vec<f32> = r["fbank"].as_array().into_iter().flatten().flat_map(floats).collect();
            let fo: Vec<f32> = o["fbank"].as_array().into_iter().flatten().flat_map(floats).collect();
            let (er, eo) = (floats(&r["emb"]), floats(&o["emb"]));
            let cos: f32 = er.iter().zip(&eo).map(|(p, q)| p * q).sum();
            println!("{}", json!({"n16": [r["n16"], o["n16"]], "w16_max_diff": w, "fbank_frames": [r["fbank"].as_array().map(|v| v.len()), o["fbank"].as_array().map(|v| v.len())],
                                  "fbank_max_diff": max_diff(&fr, &fo), "emb_max_diff": max_diff(&er, &eo), "emb_cosine": cos}));
        }
        Some("encode") => {
            let (dir, mimi, e) = dirs()?;
            let mut m = maya2::Maya2::load(&dir, &mimi, e.as_deref())?;
            let (pcm, r) = load_clip(&a[2])?;
            let x = ecapa::resample_poly(&pcm, r, 24000);
            let t1 = std::time::Instant::now();
            let codes = m.encode(&x)?;
            std::fs::write(&a[3], serde_json::to_vec(&json!({"codes": codes}))?)?;
            println!("{}", json!({"frames": codes[0].len(), "encode_s": t1.elapsed().as_secs_f64()}));
        }
        Some("cmp-codes") => {
            // cmp-codes <a.json> <b.json>: how many codes agree, per codebook
            let (x, y) = (codes_of(&read_json(&a[2])?), codes_of(&read_json(&a[3])?));
            let per: Vec<f64> = x.iter().zip(&y).map(|(p, q)| {
                let n = p.len().min(q.len());
                p.iter().zip(q).filter(|(u, v)| u == v).count() as f64 / n.max(1) as f64
            }).collect();
            println!("{}", json!({"frames": [x.first().map(|r| r.len()), y.first().map(|r| r.len())], "agree_per_codebook": per,
                                  "agree_all": per.iter().sum::<f64>() / per.len().max(1) as f64}));
        }
        Some("decode") => {
            let (dir, mimi, e) = dirs()?;
            let mut m = maya2::Maya2::load(&dir, &mimi, e.as_deref())?;
            let mut codes = codes_of(&read_json(&a[2])?);
            if codes.len() != 32 && codes.first().is_some_and(|r| r.len() == 32) {
                codes = (0..32).map(|q| codes.iter().map(|f| f[q]).collect()).collect();
            }
            let t1 = std::time::Instant::now();
            let pcm = m.decode(&codes)?;
            let dec_s = t1.elapsed().as_secs_f64();
            let out = &a[3];
            if out.ends_with(".f32") {
                std::fs::write(out, pcm.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
            } else {
                std::fs::write(out, audio::wav(&pcm, maya2::RATE))?;
            }
            let mut r = json!({"samples": pcm.len(), "decode_s": dec_s});
            if let Some(refp) = arg(&a, "--ref-f32") {
                let b = std::fs::read(&refp)?;
                let reference: Vec<f32> = b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
                r["snr_db"] = json!(snr_db(&reference, &pcm));
                r["ref_samples"] = json!(reference.len());
            }
            println!("{r}");
        }
        Some("gen") | Some("parity") => {
            let parity = a[1] == "parity";
            let (dir, mimi, e) = dirs()?;
            let mut m = maya2::Maya2::load(&dir, &mimi, e.as_deref())?;
            let load_s = t0.elapsed().as_secs_f64();
            let text = arg(&a, "--text").ok_or_else(|| anyhow!("--text"))?;
            let lang = arg(&a, "--lang").unwrap_or_else(|| "hi".into());
            let t1 = std::time::Instant::now();
            let voice = if let Some(n) = arg(&a, "--voice") {
                maya2::Voice::named(&n)
            } else if let Some(c) = arg(&a, "--ref-codes") {
                let codes = codes_of(&read_json(&c)?);
                let ecapa = arg(&a, "--ecapa").map(|p| read_json(&p).map(|v| floats(&v["emb"]))).transpose()?;
                maya2::Voice { clip: Some((codes, arg(&a, "--ref-text").unwrap_or_default(), arg(&a, "--ref-lang").unwrap_or_else(|| lang.clone()))),
                               ecapa, name: None }
            } else if let Some(w) = arg(&a, "--ref-wav") {
                let (pcm, r) = load_clip(&w)?;
                m.clone_voice(&pcm, r, &arg(&a, "--ref-text").unwrap_or_default(), &arg(&a, "--ref-lang").unwrap_or_else(|| lang.clone()))?
            } else {
                maya2::Voice::plain()
            };
            let voice_s = t1.elapsed().as_secs_f64();
            if parity {
                return parity_run(&m, &voice, &text, &lang, &read_json(&a[2])?);
            }
            let mut s = maya2::Settings::default();
            s.greedy = a.iter().any(|x| x == "--greedy");
            if let Some(n) = arg(&a, "--frames") {
                s.frames = Some(n.parse()?);
            }
            if let Some(n) = arg(&a, "--seed") {
                s.seed = n.parse()?;
            }
            let t2 = std::time::Instant::now();
            let sp = m.speak(&text, &lang, &voice, &s, &mut |_, _| {})?;
            let gen_s = t2.elapsed().as_secs_f64();
            if let Some(p) = arg(&a, "--codes") {
                std::fs::write(&p, serde_json::to_vec(&json!({"codes": sp.codes}))?)?;
            }
            if let Some(p) = arg(&a, "--wav") {
                std::fs::write(&p, audio::wav(&sp.pcm, maya2::RATE))?;
            }
            let secs = sp.pcm.len() as f64 / maya2::RATE as f64;
            println!("{}", json!({"frames": sp.codes[0].len(), "seconds": secs, "load_s": load_s, "voice_s": voice_s, "gen_s": gen_s,
                                  "rtf": gen_s / secs.max(1e-3), "stops": sp.stops,
                                  "threads": rayon::current_num_threads()}));
        }
        _ => eprintln!("am2strata-maya2 ecapa|encode|decode|gen|parity|cmp-ecapa|cmp-codes …"),
    }
    Ok(())
}

/// The reference run's prompt, codebook-0 logits and codes against this port: first free-running (greedy), then
/// teacher-forced on the reference's own frames (each frame's argmaxes from the reference's history).
fn parity_run(m: &maya2::Maya2, voice: &maya2::Voice, text: &str, lang: &str, o: &Value) -> Result<()> {
    let items = m.prompt(voice, text, lang)?;
    let toks: Vec<i64> = items.iter().map(|i| match i { maya2::Item::Token(t) => *t as i64, _ => -1 }).collect();
    let otoks: Vec<i64> = o["tokens"].as_array().into_iter().flatten().zip(o["kind"].as_array().into_iter().flatten())
        .map(|(t, k)| if k.as_i64() == Some(0) { t.as_i64().unwrap_or(-2) } else { -1 }).collect();
    let prompt_match = toks == otoks;
    let x = m.embed_prompt(&items, voice);
    let hid = 2048;
    let first: Vec<f32> = x[..hid].to_vec();
    let last: Vec<f32> = x[x.len() - hid..].to_vec();
    let md = |p: &[f32], q: &[f32]| p.iter().zip(q).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    let emb_first = md(&first, &floats(&o["prompt_first"]));
    let emb_last = md(&last, &floats(&o["prompt_last"]));
    if let Ok(d) = std::env::var("MAYA2_DUMP") {
        let rd = |p: String| -> Vec<f32> { std::fs::read(p).map(|b| b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()).unwrap_or_default() };
        let op = rd(format!("{d}.prompt.f32"));
        let rows: Vec<f32> = (0..items.len()).map(|r| md(&x[r * hid..(r + 1) * hid], &op[r * hid..(r + 1) * hid])).collect();
        let worst = (0..rows.len()).max_by(|a, b| rows[*a].total_cmp(&rows[*b])).unwrap_or(0);
        let l0 = m.prefix_layers(&items, voice, 1);
        let ol0 = rd(format!("{d}.l0.f32"));
        let (_, h0) = m.prefill(&items, voice);
        let oh0 = rd(format!("{d}.h0.f32"));
        println!("{}", json!({"prompt_rows_max_diff": rows[worst], "worst_row": worst, "worst_item": format!("{:?}", items[worst]).chars().take(40).collect::<String>(),
                              "layer0_last_max_diff": md(&l0, &ol0), "layer0_scale": ol0.iter().map(|v| v.abs()).fold(0f32, f32::max),
                              "h0_max_diff": md(&h0, &oh0), "h0_scale": oh0.iter().map(|v| v.abs()).fold(0f32, f32::max)}));
        return Ok(());
    }
    let t = std::time::Instant::now();
    let (cache0, h0) = m.prefill(&items, voice);
    let prefill_s = t.elapsed().as_secs_f64();
    let l0 = m.cb0_logits(&h0);
    let ol0 = floats(&o["cb0_logits0"]);
    let cross = m.speaker_cross(voice);
    let ocb0: Vec<i64> = o["cb0"].as_array().into_iter().flatten().map(|v| v.as_i64().unwrap_or(-1)).collect();
    let ocodes = codes_of(&o["codes"]); // [frames][32]
    let n = ocodes.len();
    let argmax = |x: &[f32]| (0..x.len()).max_by(|a, b| x[*a].total_cmp(&x[*b])).unwrap_or(0);
    // teacher-forced: the reference's frames fed back, this port's argmaxes compared at every frame and level
    let (mut cache, mut h) = (cache0.clone(), h0.clone());
    let (mut cb0_ok, mut depth_ok, mut depth_n) = (0usize, 0usize, 0usize);
    let mut level_ok = vec![0usize; 32];
    let mut max_dl = 0f32;
    let mut first_cb0_miss = None;
    let t = std::time::Instant::now();
    for f in 0..n {
        let lg = m.cb0_logits(&h);
        let c0 = argmax(&lg[..2048]);
        if c0 as i64 == ocb0[f] {
            cb0_ok += 1;
        } else if first_cb0_miss.is_none() {
            first_cb0_miss = Some(f);
        }
        // depth on the reference's cb0 and its own prefix of reference codes: level by level against the reference
        let of = &ocodes[f];
        let mut lvl = 0usize;
        let mut mine = Vec::new();
        let tops = &o["depth_top"][f];
        m.depth_frame(&h, of[0] as usize, &cross, &mut |level, l| {
            let am = argmax(l);
            mine.push(am as u32);
            if let Some(tv) = tops[level - 1][0].as_f64() {
                max_dl = max_dl.max((l[am] - tv as f32).abs());
            }
            lvl = level;
            of[level] as usize // forced
        });
        let _ = lvl;
        for (i, c) in mine.iter().enumerate() {
            depth_n += 1;
            if *c == of[i + 1] {
                depth_ok += 1;
                level_ok[i + 1] += 1;
            }
        }
        h = m.step(of, &mut cache);
    }
    let forced_s = t.elapsed().as_secs_f64();
    // free-running greedy
    let (mut cache, mut h) = (cache0, h0);
    let mut free: Vec<Vec<u32>> = Vec::new();
    let mut free_cb0 = Vec::new();
    let t = std::time::Instant::now();
    for _ in 0..n {
        let lg = m.cb0_logits(&h);
        let c0 = argmax(&lg[..2048]);
        free_cb0.push(c0 as i64);
        let fr = m.depth_frame(&h, c0, &cross, &mut |_, l| argmax(l));
        h = m.step(&fr, &mut cache);
        free.push(fr);
    }
    let free_s = t.elapsed().as_secs_f64();
    let same_prefix = free.iter().zip(&ocodes).take_while(|(a, b)| a == b).count();
    let cb0_prefix = free_cb0.iter().zip(&ocb0).take_while(|(a, b)| a == b).count();
    let margins: Vec<f64> = o["cb0_margin"].as_array().into_iter().flatten().filter_map(|v| v.as_f64()).collect();
    std::fs::write("parity_free_codes.json", serde_json::to_vec(&json!({"codes": (0..32).map(|q| free.iter().map(|f| f[q]).collect::<Vec<u32>>()).collect::<Vec<_>>()}))?)?;
    println!("{}", serde_json::to_string_pretty(&json!({
        "prompt_tokens_match": prompt_match, "prompt_len": [toks.len(), otoks.len()],
        "embed_max_diff_first_last": [emb_first, emb_last],
        "embed_abs_sum": [x.iter().map(|v| v.abs() as f64).sum::<f64>(), o["prompt_sum"].as_f64()],
        "cb0_logits0_max_diff": md(&l0, &ol0), "cb0_logits0_argmax": [argmax(&l0), argmax(&ol0)],
        "frames": n,
        "teacher_forced": {"cb0_agree": cb0_ok, "first_cb0_miss": first_cb0_miss,
                           "first_miss_ref_margin": first_cb0_miss.and_then(|f| margins.get(f)),
                           "depth_agree": depth_ok, "depth_total": depth_n, "depth_top_logit_max_diff": max_dl,
                           "per_level_agree": level_ok},
        "free_running": {"identical_frames_prefix": same_prefix, "cb0_identical_prefix": cb0_prefix},
        "seconds": {"prefill": prefill_s, "forced": forced_s, "free": free_s}
    }))?);
    Ok(())
}
