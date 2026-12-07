//! Growing Mula: K branch adapters and the root into one qwen3moe GGUF with MXFP4 experts (merge-branches), one more
//! expert added to it (grow), and a root made native (heal).

mod common;

use std::path::{Path, PathBuf};

use candle_core::{Device, Tensor};
use strata_workshop::finetune::{self, TrainSettings};
use strata_workshop::model::{adapter_config, adapter_tensors, BaseDtype, Ctx, LlamaModel, LoraSpec, NativeFormat, Target};
use strata_workshop::mula::{self, GrowOptions, MergeOptions};

const TOKENS: [u32; 9] = [1, 40, 41, 77, 3, 120, 9, 200, 2];

fn ffn_spec() -> LoraSpec {
    LoraSpec { r: 4, alpha: 8.0, targets: vec![Target::Gate, Target::Up, Target::Down], ..LoraSpec::default() }
}

/// A branch adapter with B = 0 (a fresh adapter, never trained), as a native branch's folder records it.
fn zero_branch(root: &Path, dir: &Path, name: &str, data: &Path) {
    let mut m = LlamaModel::load(root, BaseDtype::F32, &Device::Cpu).unwrap();
    m.add_lora(&ffn_spec()).unwrap();
    std::fs::create_dir_all(dir).unwrap();
    let tensors: std::collections::HashMap<String, Tensor> = adapter_tensors(&m).into_iter().collect();
    candle_core::safetensors::save(&tensors, dir.join(finetune::ADAPTER_FILE)).unwrap();
    let mut cfg = adapter_config(&ffn_spec(), &m.cfg, &root.display().to_string());
    cfg["prastara_native"] = serde_json::json!({"format": "mxfp4", "base_dtype": "f32"});
    cfg["prastara_branch"] = serde_json::json!({"name": name, "data": data.display().to_string()});
    std::fs::write(dir.join(finetune::CONFIG_FILE), cfg.to_string()).unwrap();
}

fn logits(m: &LlamaModel) -> Vec<Vec<f32>> {
    m.forward(&TOKENS, &Ctx::inference()).unwrap().to_dtype(candle_core::DType::F32).unwrap().to_vec2::<f32>().unwrap()
}

/// The largest difference, relative to the largest logit.
fn rel_diff(a: &[Vec<f32>], b: &[Vec<f32>]) -> f32 {
    assert_eq!(a.len(), b.len());
    let scale = a.iter().flatten().fold(0f32, |m, v| m.max(v.abs()));
    a.iter().flatten().zip(b.iter().flatten()).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max) / scale
}

fn opts(root: &Path, branches: Vec<PathBuf>, out: &Path) -> MergeOptions {
    let mut o = MergeOptions::new(root, branches, out);
    o.centroid_rows = 6;
    o.max_len = 64;
    o.dtype = BaseDtype::F32;
    o.pre_tokenizer = Some("gpt-2".into());
    o
}

fn native_root(root: &Path, dtype: BaseDtype) -> LlamaModel {
    let mut m = LlamaModel::load(root, dtype, &Device::Cpu).unwrap();
    m.set_native(NativeFormat::Mxfp4).unwrap();
    m
}

#[test]
fn zero_branches_merge_into_a_mixture_that_gives_the_roots_logits() {
    let (dir, model, data) = common::model_and_data("mula-zero");
    let (a, b) = (dir.join("a"), dir.join("b"));
    zero_branch(&model, &a, "alpha", &data);
    zero_branch(&model, &b, "beta", &data);
    let out = dir.join("mula.gguf");
    let mut o = opts(&model, vec![a.clone(), b.clone()], &out);
    o.root_expert = true;
    o.dense_type = "f32".into();
    let r = mula::merge_branches(&o, &mut |_| {}).unwrap();
    assert_eq!(r.experts, ["alpha", "beta", "root"]);
    let g = strata_gguf::Gguf::open(&out).unwrap();
    assert_eq!(g.architecture(), Some("qwen3moe"));
    for (k, v) in [("expert_count", 3), ("expert_used_count", 2), ("expert_feed_forward_length", 64), ("block_count", 3)] {
        assert_eq!(g.arch_u64(k), Some(v), "{k}");
    }
    assert_eq!(g.str(mula::FORMAT_KEY), Some("mxfp4"));
    let ty = |n: &str| g.tensors.iter().find(|t| t.name == n).unwrap().type_name();
    assert_eq!(ty("blk.0.ffn_gate_exps.weight"), "MXFP4");
    assert_eq!(ty("blk.0.ffn_down_exps.weight"), "MXFP4");
    assert_eq!(ty("blk.0.ffn_gate_inp.weight"), "F32");
    assert_eq!(ty("blk.0.attn_q.weight"), "F32");
    // every expert is the root's rounded feed-forward, so any routing gives the rounded root
    let want = logits(&native_root(&model, BaseDtype::F32));
    let got = mula::reference_logits(&out, &TOKENS).unwrap();
    let d = rel_diff(&want, &got);
    assert!(d < 1e-4, "an MoE of zero branches is the root within float tolerance: {d}");
    let unrounded = rel_diff(&logits(&LlamaModel::load(&model, BaseDtype::F32, &Device::Cpu).unwrap()), &got);
    assert!(unrounded > 10.0 * d.max(1e-7), "the check sees the rounding: {unrounded} against {d}");
    // in the default BF16 for attention and embeddings: within BF16's tolerance of the root held in bf16
    let out16 = dir.join("mula-bf16.gguf");
    mula::merge_branches(&opts(&model, vec![a, b], &out16), &mut |_| {}).unwrap();
    assert_eq!(strata_gguf::Gguf::open(&out16).unwrap().tensors.iter().find(|t| t.name == "blk.0.attn_q.weight").unwrap().type_name(), "BF16");
    let d16 = rel_diff(&logits(&native_root(&model, BaseDtype::BF16)), &mula::reference_logits(&out16, &TOKENS).unwrap());
    assert!(d16 < 2e-2, "bf16: {d16}");
    // the router rows are unit length
    let (_, router) = gguf_f32(&out, "blk.1.ffn_gate_inp.weight");
    for row in router.chunks(32) {
        let n: f32 = row.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((n - 1.0).abs() < 1e-4, "router row norm {n}");
    }
}

fn gguf_f32(path: &Path, name: &str) -> (Vec<u64>, Vec<f32>) {
    let g = strata_gguf::Gguf::open(path).unwrap();
    let t = g.tensors.iter().find(|t| t.name == name).unwrap_or_else(|| panic!("{name}"));
    assert_eq!(t.ggml_type, 0, "{name} is F32");
    let bytes = std::fs::read(path).unwrap();
    let start = (g.data_start + t.offset) as usize;
    let n = t.dims.iter().product::<u64>() as usize;
    (t.dims.clone(), bytes[start..start + 4 * n].chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}

fn train_branch(model: &Path, data: &Path, out: &Path, name: &str, dtype: BaseDtype, seed: u64) {
    let mut s = TrainSettings::new(model, data, out);
    s.lora = LoraSpec { r: 8, alpha: 16.0, dropout: 0.0, use_rslora: false, targets: vec![Target::Gate, Target::Up, Target::Down], train_layers: None, seed };
    s.lr = 2e-2;
    s.epochs = 1.0;
    s.accumulation = 2;
    s.max_len = 64;
    s.save_steps = 0;
    s.base_dtype = dtype;
    s.native = Some(NativeFormat::Mxfp4);
    s.branch = Some(name.into());
    finetune::train(&s, &mut |_| {}, &|| false).unwrap();
}

/// The trained branch on the root as its training ran it: native, the adapter loaded.
fn trained(model: &Path, adapter: &Path, dtype: BaseDtype) -> LlamaModel {
    let mut m = LlamaModel::load(model, dtype, &Device::Cpu).unwrap();
    m.load_adapter(adapter).unwrap();
    m.set_native(NativeFormat::Mxfp4).unwrap();
    m
}

#[test]
fn an_experts_bytes_are_its_trainings_rounding_and_grow_keeps_every_byte() {
    let (dir, model, data) = common::model_and_data("mula-grow");
    let (a, b) = (dir.join("a"), dir.join("b"));
    train_branch(&model, &data, &a, "alpha", BaseDtype::BF16, 3);
    train_branch(&model, &data, &b, "beta", BaseDtype::F32, 5);
    let one = dir.join("one.gguf");
    let mut o = opts(&model, vec![a.clone()], &one);
    o.top_k = 1;
    o.dense_type = "f32".into();
    mula::merge_branches(&o, &mut |_| {}).unwrap();
    // expert 0 is exactly the rounding the bf16 native training multiplied by, block by block
    let ma = trained(&model, &a, BaseDtype::BF16);
    for blk in 0..3 {
        for (t, g) in [(Target::Gate, "ffn_gate_exps"), (Target::Up, "ffn_up_exps"), (Target::Down, "ffn_down_exps")] {
            let w = ma.ffn_weight(blk, t).unwrap().flatten_all().unwrap().to_vec1::<f32>().unwrap();
            let bytes = mula::expert_slice(&one, &format!("blk.{blk}.{g}.weight"), 0).unwrap();
            assert_eq!(bytes, strata_workshop::mxfp4::quantize_row(&w), "block {blk} {g}");
            assert_eq!(strata_workshop::mxfp4::dequantize_row(&bytes), w, "block {blk} {g}: the values are the training's");
        }
    }
    // with one expert, the mixture is the trained branch (f32 base: within float tolerance)
    let mf = trained(&model, &b, BaseDtype::F32);
    let solo = dir.join("solo-b.gguf");
    let mut ob = opts(&model, vec![b.clone()], &solo);
    ob.top_k = 1;
    ob.dense_type = "f32".into();
    mula::merge_branches(&ob, &mut |_| {}).unwrap();
    let d = rel_diff(&logits(&mf), &mula::reference_logits(&solo, &TOKENS).unwrap());
    assert!(d < 1e-4, "a one-expert Mula is its branch: {d}");

    // grow: beta joins; alpha's bytes and router rows stay exactly as they were
    let two = dir.join("two.gguf");
    let mut go = GrowOptions::new(&one, &model, &b, &two);
    go.centroid_rows = 6;
    go.max_len = 64;
    go.dtype = BaseDtype::F32;
    go.top_k = Some(2);
    let names = mula::grow(&go, &mut |_| {}).unwrap();
    assert_eq!(names, ["alpha", "beta"]);
    let g = strata_gguf::Gguf::open(&two).unwrap();
    assert_eq!(g.arch_u64("expert_count"), Some(2));
    assert_eq!(g.arch_u64("expert_used_count"), Some(2));
    for blk in 0..3 {
        for gname in ["ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"] {
            let n = format!("blk.{blk}.{gname}.weight");
            assert_eq!(mula::expert_slice(&one, &n, 0).unwrap(), mula::expert_slice(&two, &n, 0).unwrap(), "{n}: expert 0 kept");
            // the new expert is what merge-branches makes of beta
            assert_eq!(mula::expert_slice(&solo, &n, 0).unwrap(), mula::expert_slice(&two, &n, 1).unwrap(), "{n}: expert 1 is beta's");
        }
        let (_, r1) = gguf_f32(&one, &format!("blk.{blk}.ffn_gate_inp.weight"));
        let (dims, r2) = gguf_f32(&two, &format!("blk.{blk}.ffn_gate_inp.weight"));
        assert_eq!(dims, [32, 2]);
        assert_eq!(&r2[..32], &r1[..], "alpha's router row kept");
        let (_, rb) = gguf_f32(&solo, &format!("blk.{blk}.ffn_gate_inp.weight"));
        assert_eq!(&r2[32..], &rb[..], "beta's row is its centroid");
    }
    // everything else is byte for byte the same tensor
    let (g1, gb) = (strata_gguf::Gguf::open(&one).unwrap(), std::fs::read(&one).unwrap());
    let g2b = std::fs::read(&two).unwrap();
    for t in g1.tensors.iter().filter(|t| !t.name.contains("_exps") && !t.name.contains("gate_inp")) {
        let t2 = g.tensors.iter().find(|x| x.name == t.name).unwrap();
        let n = t.expected_bytes().unwrap() as usize;
        let (s1, s2) = ((g1.data_start + t.offset) as usize, (g.data_start + t2.offset) as usize);
        assert_eq!(gb[s1..s1 + n], g2b[s2..s2 + n], "{}", t.name);
    }
    // the grown file runs
    assert!(mula::reference_logits(&two, &TOKENS).unwrap()[0].iter().all(|v| v.is_finite()));
    // refusals: the same branch twice, a file that is not a Mula
    assert!(mula::grow(&GrowOptions::new(&two, &model, &b, dir.join("three.gguf")), &mut |_| {}).unwrap_err().to_string().contains("already"));
}

#[test]
fn heal_makes_the_roots_feed_forward_native() {
    let (dir, model, data) = common::model_and_data("mula-heal");
    let ad = dir.join("heal-adapter");
    train_branch(&model, &data, &ad, "heal", BaseDtype::F32, 9);
    let healed = dir.join("healed");
    let mut m = strata_workshop::merge::Merger::new(&model, &ad, &healed);
    m.set_native(NativeFormat::Mxfp4, BaseDtype::F32);
    m.run().unwrap();
    // the healed root's plain forward is the native training's, and rounding it again changes nothing
    let plain = logits(&LlamaModel::load(&healed, BaseDtype::F32, &Device::Cpu).unwrap());
    let d = rel_diff(&logits(&trained(&model, &ad, BaseDtype::F32)), &plain);
    assert!(d < 1e-5, "healed = native trained: {d}");
    let again = logits(&native_root(&healed, BaseDtype::F32));
    assert_eq!(plain, again, "the healed feed-forward is on the grid");
}

#[test]
fn strata_pack_reads_mxfp4_as_the_workshop_writes_it() {
    let x: Vec<f32> = (0..256).map(|i| ((i * 37 % 101) as f32 - 50.0) * 0.013).collect();
    let b = strata_workshop::mxfp4::quantize_row(&x);
    assert_eq!(strata_pack::quants::dequantize("MXFP4", &b).unwrap(), strata_workshop::mxfp4::dequantize_row(&b));
}
