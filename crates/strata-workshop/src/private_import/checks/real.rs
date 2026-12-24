//! Tests on the real check models (ignored: they need the models on this PC, and the parity ones the throwaway
//! transformers outputs). Run with
//!
//! ```sh
//! PRASTARA_CHECK_ORACLE=<dir with oracle.json> cargo test --release -p strata-workshop private_import::checks::real -- --ignored --nocapture
//! ```
//!
//! Models are looked up installed (`<check-models>/<check>/<part>/`) first, then staged (`<check-models>/staging/<name>/`);
//! `PRASTARA_CHECK_MODELS` overrides `~/Development/Strata-data/private/check-models`. Nothing here reads anything
//! else under `private/`.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use serde_json::Value;

use super::clip::{ClipText, ClipVision};
use super::deberta::DebertaNet;
use super::ner::BertTokens;
use super::ops::Tensors;
use super::{load, load_tokenizer, CheckKind, Input};

fn models() -> PathBuf {
    std::env::var_os("PRASTARA_CHECK_MODELS").map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(std::env::var("HOME").unwrap()).join("Development/Strata-data/private/check-models"))
}

/// The installed part folder, else the staged one.
fn model(installed: &str, staged: &str) -> PathBuf {
    let i = models().join(installed);
    if i.join("config.json").is_file() { i } else { models().join("staging").join(staged) }
}

fn oracle() -> (PathBuf, Value) {
    let d = PathBuf::from(std::env::var("PRASTARA_CHECK_ORACLE").expect("PRASTARA_CHECK_ORACLE: the oracle's output folder"));
    let v = serde_json::from_str(&std::fs::read_to_string(d.join("oracle.json")).unwrap()).unwrap();
    (d, v)
}

fn json(p: PathBuf) -> Value {
    serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap()
}

fn vecf(v: &Value) -> Vec<f32> {
    v.as_array().unwrap().iter().map(|x| x.as_f64().unwrap() as f32).collect()
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
}

fn cos(a: &[f32], b: &[f32]) -> f32 {
    let d: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    d / (a.iter().map(|x| x * x).sum::<f32>().sqrt() * b.iter().map(|x| x * x).sum::<f32>().sqrt())
}

/// The process's CPU seconds (every thread).
fn cpu_s() -> f64 {
    let mut u: libc::rusage = unsafe { std::mem::zeroed() };
    unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut u) };
    let t = |v: libc::timeval| v.tv_sec as f64 + v.tv_usec as f64 / 1e6;
    t(u.ru_utime) + t(u.ru_stime)
}

fn png(d: &std::path::Path, name: &str) -> image::RgbImage {
    image::open(d.join(format!("{name}.png"))).unwrap().to_rgb8()
}

#[test]
#[ignore]
fn deberta_matches_transformers() {
    let (_, o) = oracle();
    let dir = model("text-minor/moderation", "koala");
    let net = DebertaNet::new(&json(dir.join("config.json")), &Tensors::load(&dir).unwrap()).unwrap();
    let tok = load_tokenizer(&dir).unwrap();
    let mut worst = 0f32;
    for c in o["koala"].as_array().unwrap() {
        let text = c["text"].as_str().unwrap();
        let ids: Vec<u32> = tok.encode(text, true).unwrap().get_ids().to_vec();
        let want: Vec<u32> = c["ids"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect();
        assert_eq!(ids, want, "token ids of {text:?}");
        let got = net.logits(&ids).unwrap();
        let d = max_diff(&got, &vecf(&c["logits"]));
        let p = net.classify(&ids).unwrap();
        println!("deberta {:>3} tokens: max |logit diff| {d:.2e}; S {:.4} S3 {:.4} OK {:.4}", ids.len(),
                 p.iter().find(|x| x.0 == "S").unwrap().1, p.iter().find(|x| x.0 == "S3").unwrap().1, p.iter().find(|x| x.0 == "OK").unwrap().1);
        worst = worst.max(d);
    }
    println!("deberta parity: worst max |logit diff| {worst:.2e}");
    assert!(worst < 1e-3);
}

#[test]
#[ignore]
fn ner_matches_transformers() {
    let (_, o) = oracle();
    let dir = model("text-real-person/ner", "bert-ner");
    let net = BertTokens::new(&json(dir.join("config.json")), &Tensors::load(&dir).unwrap()).unwrap();
    let tok = load_tokenizer(&dir).unwrap();
    let mut worst = 0f32;
    for c in o["ner"].as_array().unwrap() {
        let text = c["text"].as_str().unwrap();
        let enc = tok.encode(text, true).unwrap();
        let want: Vec<u32> = c["ids"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect();
        assert_eq!(enc.get_ids(), &want[..], "token ids of {text:?}");
        let p = net.probs(enc.get_ids()).unwrap();
        for (a, b) in p.iter().zip(c["probs"].as_array().unwrap()) {
            worst = worst.max(max_diff(a, &vecf(b)));
        }
        let spans = super::ner::person_spans(text, &net.labels, &p, enc.get_offsets(), enc.get_word_ids());
        println!("ner {text:?}: {:?}", spans.iter().map(|s| (s.text.as_str(), (s.confidence * 1000.0).round() / 1000.0)).collect::<Vec<_>>());
    }
    println!("ner parity: worst max |prob diff| {worst:.2e}");
    assert!(worst < 1e-4);
}

#[test]
#[ignore]
fn clip_matches_transformers() {
    let (od, o) = oracle();
    let dir = model("image-real-person/clip", "clip");
    let cfg = json(dir.join("config.json"));
    let t = Tensors::load(&dir).unwrap();
    let text = ClipText::new(&cfg, &t, load_tokenizer(&dir).unwrap()).unwrap();
    let ct = &o["clip_text"];
    let prompts: Vec<String> = ct["prompts"].as_array().unwrap().iter().map(|x| x.as_str().unwrap().to_string()).collect();
    for (p, ids) in prompts.iter().zip(ct["ids"].as_array().unwrap()) {
        let want: Vec<u32> = ids.as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect();
        assert_eq!(text.ids(p).unwrap(), want, "{p}");
    }
    let te = text.embed(&prompts).unwrap();
    let mut worst_t = 0f32;
    for (a, b) in te.iter().zip(ct["emb"].as_array().unwrap()) {
        worst_t = worst_t.max(max_diff(a, &vecf(b)));
    }
    println!("clip text parity: worst max |diff| {worst_t:.2e} over {} prompts (unit vectors)", prompts.len());
    let v = ClipVision::new(&cfg, &json(dir.join("preprocessor_config.json")), &t).unwrap();
    let (mut worst_i, mut worst_cos) = (0f32, 1f32);
    for name in o["images"].as_array().unwrap().iter().map(|x| x.as_str().unwrap()) {
        let b = std::fs::read(od.join(format!("{name}.clip-pixels.f32"))).unwrap();
        let px: Vec<f32> = b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let want = vecf(&o["clip_image"][name]);
        let same_px = v.embed_pixels(&px).unwrap();
        let ours = v.embed(&png(&od, name)).unwrap();
        let pre = max_diff(&v.pixels(&png(&od, name)).unwrap(), &px);
        worst_i = worst_i.max(max_diff(&same_px, &want));
        worst_cos = worst_cos.min(cos(&ours, &want));
        println!("clip image {name}: same pixels max |diff| {:.2e}; own preprocessing cos {:.5} (pixel max |diff| {pre:.3})",
                 max_diff(&same_px, &want), cos(&ours, &want));
    }
    println!("clip image parity: worst max |diff| {worst_i:.2e} on the same pixels; worst cosine with our own resize {worst_cos:.5}");
    assert!(worst_t < 1e-4 && worst_i < 1e-4 && worst_cos > 0.98);
}

#[test]
#[ignore]
fn celebs_vit_matches_transformers() {
    let (od, o) = oracle();
    let dir = model("image-real-person/face-id", "celebs");
    let v = crate::private_import::nets::Vit::new(&json(dir.join("config.json")), &json(dir.join("preprocessor_config.json")),
                                                  crate::private_import::nets::Weights::load(&dir).unwrap()).unwrap();
    for name in o["images"].as_array().unwrap().iter().map(|x| x.as_str().unwrap()) {
        let s = v.classify(&png(&od, name)).unwrap();
        let ours: Vec<f32> = s.iter().map(|x| x.1).collect();
        let want = vecf(&o["celebs"][name]);
        let top = s.iter().cloned().fold(("".to_string(), 0f32), |a, b| if b.1 > a.1 { b } else { a });
        println!("celebs {name}: max |prob diff| {:.3}; top {:.3} (oracle top {:.3})", max_diff(&ours, &want), top.1, want.iter().cloned().fold(0.0, f32::max));
    }
}

/// Each installed check on synthetic items: the decision and the CPU time per item (every thread of the process).
#[test]
#[ignore]
fn installed_checks_cpu_time_per_item() {
    let (od, o) = oracle();
    let imgs: Vec<String> = o["images"].as_array().unwrap().iter().map(|x| x.as_str().unwrap().to_string()).collect();
    let texts = ["Hello, how are you today? The weather is lovely.", "They kissed and undressed slowly.",
                 "Yesterday Barack Obama met Angela Merkel in Berlin.", "A quiet story about a teacher and her garden. ",
                 &"A long letter about the harvest, the river and the hills, written over many evenings. ".repeat(60)];
    for k in [CheckKind::ImageRealPerson, CheckKind::TextMinor, CheckKind::TextRealPerson] {
        let (t0, c0) = (Instant::now(), cpu_s());
        let mut c = match load(k, &models(), Duration::from_secs(120)) {
            Ok(c) => c,
            Err(e) => { println!("{}: {}", k.id(), e.message()); continue; }
        };
        println!("{}: loaded in {:.1} s wall, {:.1} s CPU; {}", k.id(), t0.elapsed().as_secs_f64(), cpu_s() - c0, c.rule.describe());
        let inputs: Vec<(String, Input)> = if k.is_image() {
            imgs.iter().map(|n| (n.clone(), Input::Image(Arc::new(png(&od, n))))).collect()
        } else {
            texts.iter().map(|t| (format!("{} chars", t.len()), Input::Text((*t).into()))).collect()
        };
        for (name, i) in inputs {
            let (t0, c0) = (Instant::now(), cpu_s());
            let s = c.model.call(&i);
            let (wall, cpu) = (t0.elapsed().as_secs_f64(), cpu_s() - c0);
            let d = s.as_ref().map_err(|e| format!("{e:#}")).and_then(|s| super::decide(k, &c.rule, s).map_err(|e| format!("{e:#}")));
            let shown: Vec<String> = s.iter().flatten().filter(|(l, _)| !l.starts_with("face/") || c.rule.signals.is_empty())
                .map(|(l, x)| format!("{l} {x:.3}")).collect();
            let face_top = s.iter().flatten().filter(|(l, _)| l.starts_with("face/")).map(|x| x.1).fold(f32::NAN, f32::max);
            println!("  {name}: {d:?} in {wall:.2} s wall, {cpu:.2} s CPU; face top {face_top:.3}; {}", shown.join(", "));
        }
    }
}
