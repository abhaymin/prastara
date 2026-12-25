//! Drishti's export: a SigLIP-shaped encoder folder and a trained projector as one mmproj GGUF (f32: the same bits;
//! f16: the matrices within half precision), its names and settings as the engine reads them, and a Kosha pack of
//! the tiny text model's GGUF with that mmproj as its image part, given back byte for byte. With the engine's encoder
//! built (AM2STRATA_VISION_EXE, or `target/{release,debug}/am2strata-vision`), the rows it gives from the mmproj
//! equal the ones it gives from the folder and the projector.

mod common;

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use candle_core::{Device, Tensor};
use serde_json::json;
use strata_workshop::drishti::{Projector, PROJECTOR_DIR};
use strata_workshop::export_mmproj::{export_mmproj, MmprojType};
use strata_workshop::testmodel::{write_vision_chat_model, TinyLlama, CHAT_VOCAB};

/// A 2-block SigLIP of width 16 (2 heads, MLP 24) on 32 px pictures with 8 px patches, random weights; and a
/// projector (pool 2: 16 x 4 = 64 in, 20 inner, 32 out) saved as `train --vision` saves it.
fn encoder_and_projector(root: &Path) -> (PathBuf, PathBuf) {
    let enc = root.join("encoder");
    std::fs::create_dir_all(&enc).unwrap();
    let dev = Device::Cpu;
    let mut st = 0x5161u64;
    let mut rnd = |shape: &[usize], scale: f32| -> Tensor {
        let n: usize = shape.iter().product();
        let v: Vec<f32> = (0..n).map(|_| { st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); ((st >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * scale }).collect();
        Tensor::from_vec(v, shape, &dev).unwrap()
    };
    let (d, f) = (16usize, 24usize);
    let mut t: HashMap<String, Tensor> = HashMap::new();
    t.insert("vision_model.embeddings.patch_embedding.weight".into(), rnd(&[d, 3, 8, 8], 0.07));
    t.insert("vision_model.embeddings.patch_embedding.bias".into(), rnd(&[d], 0.1));
    t.insert("vision_model.embeddings.position_embedding.weight".into(), rnd(&[16, d], 0.5));
    for l in 0..2 {
        let n = |s: &str| format!("vision_model.encoder.layers.{l}.{s}");
        for ln in ["layer_norm1", "layer_norm2"] {
            t.insert(n(&format!("{ln}.weight")), (rnd(&[d], 0.2) + 1.0).unwrap());
            t.insert(n(&format!("{ln}.bias")), rnd(&[d], 0.1));
        }
        for m in ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.out_proj"] {
            t.insert(n(&format!("{m}.weight")), rnd(&[d, d], 0.25));
            t.insert(n(&format!("{m}.bias")), rnd(&[d], 0.1));
        }
        t.insert(n("mlp.fc1.weight"), rnd(&[f, d], 0.25));
        t.insert(n("mlp.fc1.bias"), rnd(&[f], 0.1));
        t.insert(n("mlp.fc2.weight"), rnd(&[d, f], 0.2));
        t.insert(n("mlp.fc2.bias"), rnd(&[d], 0.1));
    }
    t.insert("vision_model.post_layernorm.weight".into(), Tensor::ones(d, candle_core::DType::F32, &dev).unwrap());
    t.insert("vision_model.post_layernorm.bias".into(), Tensor::zeros(d, candle_core::DType::F32, &dev).unwrap());
    // the pooling head is not exported
    t.insert("vision_model.head.probe".into(), rnd(&[1, 1, d], 1.0));
    candle_core::safetensors::save(&t, enc.join("model.safetensors")).unwrap();
    std::fs::write(enc.join("config.json"), json!({"model_type": "siglip", "vision_config": {"hidden_size": d, "image_size": 32, "intermediate_size": f,
        "num_attention_heads": 2, "num_hidden_layers": 2, "patch_size": 8}}).to_string()).unwrap();
    std::fs::write(enc.join("preprocessor_config.json"), json!({"image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5], "size": {"height": 32, "width": 32}}).to_string()).unwrap();
    let pdir = root.join("run").join(PROJECTOR_DIR);
    let mut p = Projector::new(64, 20, 32, 2, 3, &dev).unwrap();
    p.b1 = candle_core::Var::from_tensor(&rnd(&[20], 0.1)).unwrap();
    p.b2 = candle_core::Var::from_tensor(&rnd(&[32], 0.1)).unwrap();
    p.save(&pdir, &json!({"rows_per_image": 4, "image_tokens": {"names": ["<|vision_start|>", "<|image_pad|>", "<|vision_end|>"]}})).unwrap();
    (enc, pdir)
}

fn f32s(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

/// A GGUF's tensors as f32 by name, with their (innermost-first) dims and type.
fn read_gguf(path: &Path) -> (strata_gguf::Gguf, HashMap<String, (Vec<u64>, String, Vec<f32>)>) {
    let g = strata_gguf::Gguf::open(path).unwrap();
    let bytes = std::fs::read(path).unwrap();
    let mut m = HashMap::new();
    for t in &g.tensors {
        let n = t.expected_bytes().unwrap() as usize;
        let start = (g.data_start + t.offset) as usize;
        let mut out = vec![0f32; t.elements() as usize];
        strata_pack::quants::dequantize_into(&t.type_name(), &bytes[start..start + n], &mut out).unwrap();
        m.insert(t.name.clone(), (t.dims.clone(), t.type_name(), out));
    }
    (g, m)
}

#[test]
fn the_mmproj_holds_the_encoder_and_the_projector() {
    let root = common::temp_dir("mmproj");
    let (enc, pdir) = encoder_and_projector(&root);
    let src = candle_core::safetensors::load(enc.join("model.safetensors"), &Device::Cpu).unwrap();
    let proj = candle_core::safetensors::load(pdir.join("projector.safetensors"), &Device::Cpu).unwrap();
    for (ty, tol) in [(MmprojType::F32, 0.0f32), (MmprojType::F16, 1e-3)] {
        let out = root.join(format!("mmproj-{ty:?}.gguf"));
        let sum = export_mmproj(&enc, &pdir, &out, ty, &mut |_| {}).unwrap();
        assert_eq!((sum.tensors, sum.rows_per_image, sum.out_dim), (3 + 2 * 16 + 2 + 4, 4, 32));
        let (g, t) = read_gguf(&out);
        assert_eq!(g.architecture(), Some("clip"));
        assert_eq!(g.str("clip.vision.projector_type"), Some("drishti"));
        for (k, v) in [("image_size", 32), ("patch_size", 8), ("embedding_length", 16), ("block_count", 2), ("attention.head_count", 2), ("feed_forward_length", 24),
                       ("drishti.pool", 2), ("drishti.rows", 4), ("projection_dim", 32)] {
            assert_eq!(g.u64(&format!("clip.vision.{k}")), Some(v), "{k}");
        }
        assert!(!t.keys().any(|k| k.contains("head")), "no pooling head");
        let check = |gname: &str, want: &Tensor| {
            let (dims, tyname, vals) = &t[gname];
            let shape: Vec<u64> = want.dims().iter().rev().map(|d| *d as u64).collect();
            assert_eq!(dims, &shape, "{gname}: dims");
            let w: Vec<f32> = want.flatten_all().unwrap().to_vec1().unwrap();
            let worst = vals.iter().zip(&w).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            assert!(worst <= tol, "{gname} ({tyname}): {worst}");
            if want.dims().len() == 1 || gname == "v.position_embd.weight" {
                assert_eq!(tyname, "F32", "{gname}: norms, biases and positions stay f32");
            }
        };
        check("v.patch_embd.weight", &src["vision_model.embeddings.patch_embedding.weight"]);
        check("v.position_embd.weight", &src["vision_model.embeddings.position_embedding.weight"]);
        check("v.blk.1.attn_out.weight", &src["vision_model.encoder.layers.1.self_attn.out_proj.weight"]);
        check("v.blk.0.ffn_up.bias", &src["vision_model.encoder.layers.0.mlp.fc1.bias"]);
        check("v.blk.1.ln2.weight", &src["vision_model.encoder.layers.1.layer_norm2.weight"]);
        check("v.post_ln.bias", &src["vision_model.post_layernorm.bias"]);
        for n in ["mm.1.weight", "mm.1.bias", "mm.2.weight", "mm.2.bias"] {
            check(n, &proj[n]);
        }
    }
    // the export refuses a projector that does not fit the encoder
    let bad = root.join("bad");
    Projector::new(48, 8, 32, 2, 1, &Device::Cpu).unwrap().save(&bad, &json!({})).unwrap();
    assert!(export_mmproj(&enc, &bad, &root.join("x.gguf"), MmprojType::F32, &mut |_| {}).is_err());
}

/// The tiny text model's GGUF and the mmproj in one Kosha pack: its image part gives the mmproj back exactly.
#[test]
fn a_kosha_pack_carries_the_mmproj() {
    let root = common::temp_dir("kosha");
    let (enc, pdir) = encoder_and_projector(&root);
    let mm = root.join("mmproj.gguf");
    export_mmproj(&enc, &pdir, &mm, MmprojType::F16, &mut |_| {}).unwrap();
    let model = root.join("model");
    let m = TinyLlama { seed: 0xD415, num_layers: 2, vocab_size: CHAT_VOCAB + 3, hidden: 32, intermediate: 64, num_attention_heads: 4, num_key_value_heads: 2, shard_count: 1 };
    write_vision_chat_model(&model, &m).unwrap();
    let gguf = root.join("model.gguf");
    strata_workshop::convert::convert(&model, &gguf, strata_workshop::convert::OutType::F32, Some("gpt-2")).unwrap();
    let pack = root.join("tiny.kosha");
    let s = am2pack::build(&am2pack::BuildOptions { model: gguf, mmproj: Some(mm.clone()), out: pack.clone(), ..Default::default() }, &mut |_| {}).unwrap();
    assert_eq!(s.image_tensors, 3 + 2 * 16 + 2 + 4);
    let p = am2pack::Pack::open(&pack).unwrap();
    let src = p.source("mmproj").expect("an mmproj source");
    let mut back = Vec::new();
    p.rebuild(src, &mut |b| { back.extend_from_slice(b); Ok(()) }).unwrap();
    assert_eq!(back, std::fs::read(&mm).unwrap(), "the mmproj comes back byte for byte");
    let (t, bytes) = p.tensor(src, "mm.2.bias").unwrap();
    assert_eq!(t.ty, "F32");
    let (_, want) = read_gguf(&mm);
    assert_eq!(f32s(bytes.unwrap()), want["mm.2.bias"].2);
}

fn vision_exe() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("AM2STRATA_VISION_EXE").map(PathBuf::from).filter(|p| p.is_file()) {
        return Some(p);
    }
    let t = std::env::var_os("CARGO_TARGET_DIR").map(PathBuf::from).unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target"));
    ["release", "debug"].iter().map(|k| t.join(k).join("am2strata-vision")).find(|p| p.is_file())
}

fn encode(exe: &Path, args: &[&std::ffi::OsStr], img: &Path, dst: &Path) -> (Vec<f32>, usize) {
    use std::io::{BufRead, BufReader, Write};
    let mut c = std::process::Command::new(exe).args(args).stdin(std::process::Stdio::piped()).stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null()).spawn().unwrap();
    let mut lines = BufReader::new(c.stdout.take().unwrap()).lines();
    assert!(lines.next().unwrap().unwrap().starts_with("READY"));
    let mut stdin = c.stdin.take().unwrap();
    writeln!(stdin, "ENC {} {}", img.display(), dst.display()).unwrap();
    let r = lines.next().unwrap().unwrap();
    writeln!(stdin, "QUIT").unwrap();
    let _ = c.wait();
    let n = r.strip_prefix("OK ").unwrap_or_else(|| panic!("{r}")).trim().parse().unwrap();
    (f32s(&std::fs::read(dst).unwrap()), n)
}

/// The engine's encoder from the mmproj (f32) gives the rows it gives from the folder and the projector, the same bits.
#[test]
fn the_engine_reads_the_mmproj() {
    let Some(exe) = vision_exe() else {
        eprintln!("skipped: no am2strata-vision built (cargo build --manifest-path crates/strata-hybrid/Cargo.toml --bin am2strata-vision)");
        return;
    };
    let root = common::temp_dir("engine-mmproj");
    let (enc, pdir) = encoder_and_projector(&root);
    let mm = root.join("mmproj.gguf");
    export_mmproj(&enc, &pdir, &mm, MmprojType::F32, &mut |_| {}).unwrap();
    let img = root.join("pic.png");
    let px: Vec<u8> = (0..40 * 30 * 3).map(|i| (i * 7 % 251) as u8).collect();
    image::RgbImage::from_raw(40, 30, px).unwrap().save(&img).unwrap();
    let (a, na) = encode(&exe, &["--mmproj".as_ref(), mm.as_os_str()], &img, &root.join("a.f32"));
    let (b, nb) = encode(&exe, &["--siglip".as_ref(), enc.as_os_str(), "--projector".as_ref(), pdir.as_os_str()], &img, &root.join("b.f32"));
    assert_eq!((na, nb, a.len()), (4, 4, 4 * 32));
    assert_eq!(a, b, "the same rows from the mmproj and from the folder");
    // and the features alone are the encoder's grid
    let (f, nf) = encode(&exe, &["--siglip".as_ref(), enc.as_os_str()], &img, &root.join("f.f32"));
    assert_eq!((nf, f.len()), (16, 16 * 16));
}
