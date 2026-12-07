//! Growing Mula one expert at a time (Branch-Train-MiX, natively MXFP4).
//!
//! A **branch** is a LoRA run on the root (a dense Hugging Face folder of the Qwen3 or Llama layout) over its
//! feed-forward (gate, up, down; attention optional), trained natively in MXFP4 ([`crate::model::LlamaModel::set_native`]),
//! with a time budget and a regress gate ([`crate::finetune::TrainSettings`]). [`merge_branches`] turns the root and K
//! branch adapters into one `qwen3moe` GGUF:
//!
//! * **experts**: expert `e` is the root's feed-forward with branch `e`'s LoRA folded in, rounded to MXFP4 exactly as
//!   its training rounded it ([`native_ffn`]: the same base dtype, the same tensor arithmetic, the same rounding), then
//!   written as ggml MXFP4 blocks. Optionally the root itself is one more expert (its feed-forward rounded).
//! * **attention**, norms, embeddings and the head: the root's, except a projection some branches trained: the
//!   root's plus the mean of those branches' changes. Written BF16 (or F32 / F16), norms and the router F32.
//! * **router** (`ffn_gate_inp`): one row per expert and block, the expert's domain centroid ([`centroids`]): the mean
//!   direction of the feed-forward's input on a few hundred rows of the branch's data, through the root, unit length.
//!   Uncentered, so adding an expert never moves the others' rows ([`grow`]).
//! * metadata as `export-moe` writes it, plus `prastara.mula.experts` (the branch names in expert order) and
//!   `prastara.mula.format`.
//!
//! [`grow`] adds one branch's expert to a merged Mula: the file is rewritten with `expert_count + 1`, one more router
//! row per block, and the new expert after the others; every byte of the existing experts is copied as it was.
//!
//! **Healing** ([`crate::merge::Merger::set_native`]): a root run that makes the root itself native MXFP4 before any
//! branch: a native LoRA over the feed-forward, merged into a Hugging Face folder whose feed-forward weights lie on the
//! MXFP4 grid (exact in bf16 and f32), so every later branch starts from a root the rounding does not change.
//!
//! The reference forward ([`reference_logits`]) runs a `qwen3moe` GGUF in plain Rust, for the tests and for checking a
//! merge against the root.
//!
//! Not done: a router-only tune after the merge (the centroid router is the start such a tune would begin from), and
//! a Hugging Face safetensors form of the mixture (the GGUF is the product; `export-moe` covers HF-trained upcycles).

use std::collections::HashMap;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use anyhow::{anyhow, bail, Context as _, Result};
use candle_core::{DType, Device, Tensor};
use serde_json::{json, Value as Json};
use strata_pack::gguf_write::{Kv, TensorSpec, Writer};

use crate::chatdata::{read_jsonl, ChatTokenizer, DataFormat};
use crate::convert::{long_context_kv, loop_parts, qwen3_header, tensor_f32};
use crate::model::{BaseDtype, Ctx, LlamaModel, ModelConfig, NativeFormat, Target};
use crate::quantize_gguf::{encode, raw_kvs, type_id, type_nbytes};
use crate::safetensors_io::{Shard, TensorDesc};

/// The GGUF key naming the experts (branch names, in expert order; `root` for the root's own).
pub const EXPERTS_KEY: &str = "prastara.mula.experts";
/// The GGUF key of the experts' format (`mxfp4`).
pub const FORMAT_KEY: &str = "prastara.mula.format";
/// The name the root's own expert takes.
pub const ROOT_EXPERT: &str = "root";

const FFN: [(Target, &str); 3] = [(Target::Gate, "ffn_gate_exps"), (Target::Up, "ffn_up_exps"), (Target::Down, "ffn_down_exps")];
const ATTN: [(Target, &str); 4] = [(Target::Q, "attn_q"), (Target::K, "attn_k"), (Target::V, "attn_v"), (Target::O, "attn_output")];

// ------------------------------------------------------------------------------------------------------- branches

/// A branch adapter as the merge reads it.
pub struct Branch {
    pub dir: PathBuf,
    pub name: String,
    pub scaling: f64,
    /// the base dtype its feed-forward was rounded from (its training's; f32 for a branch not trained natively)
    pub base_dtype: BaseDtype,
    pub native: bool,
    /// the data it trained on (for its centroid), as its config records it
    pub data: Option<PathBuf>,
    tensors: HashMap<String, Tensor>,
}

fn stem(block: usize, t: Target) -> String {
    format!("base_model.model.model.layers.{block}.{}.{}", t.module(), t.as_str())
}

impl Branch {
    pub fn open(dir: &Path) -> Result<Branch> {
        let d = dir.display();
        let cfg: Json = serde_json::from_str(&std::fs::read_to_string(dir.join(crate::finetune::CONFIG_FILE))
            .with_context(|| format!("{d}: no {}", crate::finetune::CONFIG_FILE))?)?;
        if !cfg["prastara_moe"].is_null() {
            bail!("{d}: an upcycled model's adapter; a branch is a LoRA on the dense root");
        }
        if cfg["use_dora"] == true {
            bail!("{d}: a DoRA adapter; branches are plain LoRA");
        }
        let r = cfg["r"].as_f64().ok_or_else(|| anyhow!("{d}: adapter_config.json has no r"))?;
        let alpha = cfg["lora_alpha"].as_f64().ok_or_else(|| anyhow!("{d}: adapter_config.json has no lora_alpha"))?;
        let scaling = if cfg["use_rslora"] == true { alpha / r.max(1.0).sqrt() } else { alpha / r.max(1.0) };
        let native = cfg["prastara_native"]["format"].as_str();
        if let Some(f) = native {
            NativeFormat::from_s(f)?.ok_or_else(|| anyhow!("{d}: prastara_native format {f:?}"))?;
        }
        let base_dtype = match (native, cfg["prastara_native"]["base_dtype"].as_str()) {
            (Some(_), Some(s)) => BaseDtype::from_s(s)?,
            _ => BaseDtype::F32,
        };
        let name = cfg["prastara_branch"]["name"].as_str().map(str::to_string)
            .unwrap_or_else(|| dir.file_name().and_then(|n| n.to_str()).unwrap_or("branch").to_string());
        let data = cfg["prastara_branch"]["data"].as_str().map(PathBuf::from);
        let tensors = candle_core::safetensors::load(dir.join(crate::finetune::ADAPTER_FILE), &Device::Cpu)
            .with_context(|| format!("{d}: {}", crate::finetune::ADAPTER_FILE))?
            .into_iter().map(|(k, t)| Ok((k, t.to_dtype(DType::F32)?))).collect::<Result<HashMap<_, _>>>()?;
        Ok(Branch { dir: dir.to_path_buf(), name, scaling, base_dtype, native: native.is_some(), data, tensors })
    }

    /// This branch's (A, B) on `target` of `block`, when it has one.
    pub fn lora(&self, block: usize, t: Target) -> Option<(&Tensor, &Tensor)> {
        let s = stem(block, t);
        Some((self.tensors.get(&format!("{s}.lora_A.weight"))?, self.tensors.get(&format!("{s}.lora_B.weight"))?))
    }

    /// Whether it trained any attention projection.
    pub fn trains_attention(&self, layers: usize) -> bool {
        (0..layers).any(|b| ATTN.iter().any(|(t, _)| self.lora(b, *t).is_some()))
    }

    fn check(&self, cfg: &ModelConfig) -> Result<()> {
        for k in self.tensors.keys() {
            let block = k.strip_prefix("base_model.model.model.layers.").and_then(|r| r.split('.').next()).and_then(|b| b.parse::<usize>().ok());
            match block {
                Some(b) if b < cfg.num_hidden_layers => {}
                _ => bail!("{}: {k} is not an adapter of this root's {} blocks", self.dir.display(), cfg.num_hidden_layers),
            }
        }
        Ok(())
    }
}

/// The feed-forward matrix `w` (`[out, in]`, f32 values as the root stores them) of one expert, rounded to MXFP4
/// exactly as a native training run computes it: `w` held in `dtype` (the run's base dtype), plus `s · B A` when
/// the expert's branch trained it, then rounded ([`crate::mxfp4::fake_quant_effective`] / [`crate::mxfp4::fake_quant`]).
pub fn native_ffn(w: Vec<f32>, out: usize, inn: usize, dtype: BaseDtype, lora: Option<(&Tensor, &Tensor, f64)>) -> Result<Vec<f32>> {
    let w = Tensor::from_vec(w, (out, inn), &Device::Cpu)?.to_dtype(dtype.dtype())?;
    let q = match lora {
        Some((a, b, s)) => {
            if a.dims() != [a.dim(0)?, inn] || b.dims() != [out, a.dim(0)?] {
                bail!("adapter shapes {:?} and {:?} do not fit a [{out}, {inn}] weight", a.dims(), b.dims());
            }
            crate::mxfp4::fake_quant_effective(&w, a, b, s)?
        }
        None => crate::mxfp4::fake_quant(&w)?,
    };
    Ok(q.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?)
}

// ------------------------------------------------------------------------------------------------------ centroids

/// The domain centroids of `data` through `model` (no adapters): per block, the mean of the unit-length
/// feed-forward inputs (the post-attention norm's output, what a router reads) over every token of the first `rows`
/// conversations, normalised to unit length. `[block][hidden]`.
pub fn centroids(model: &mut LlamaModel, tok: &ChatTokenizer, data: &Path, rows: usize, max_len: usize) -> Result<Vec<Vec<f32>>> {
    let (records, _) = read_jsonl(data, DataFormat::Auto).with_context(|| format!("{}", data.display()))?;
    let (layers, h) = (model.cfg.num_hidden_layers, model.cfg.hidden_size);
    model.set_first_trained(0);
    let mut sum = vec![vec![0f64; h]; layers];
    let mut used = 0;
    for rec in records.iter() {
        if used == rows {
            break;
        }
        let Ok(ex) = tok.encode(rec, max_len, true) else { continue };
        let ctx = Ctx::probing();
        model.forward(&ex.tokens, &ctx)?;
        let probe = ctx.take_probe();
        let passes = probe.len() / layers.max(1);
        if probe.len() != passes * layers || passes == 0 {
            bail!("the probe saw {} feed-forward inputs for {layers} blocks", probe.len());
        }
        for (i, (x, _)) in probe.iter().enumerate() {
            let x = x.to_dtype(DType::F32)?.to_device(&Device::Cpu)?;
            let norm = x.sqr()?.sum_keepdim(1)?.sqrt()?.clamp(1e-12f32, f32::MAX)?;
            let unit = x.broadcast_div(&norm)?.sum(0)?.to_vec1::<f32>()?;
            for (s, u) in sum[i % layers].iter_mut().zip(unit) {
                *s += u as f64;
            }
        }
        used += 1;
    }
    if used == 0 {
        bail!("{}: no conversation fits (max {max_len} tokens)", data.display());
    }
    Ok(sum.into_iter().map(|v| unit(&v)).collect())
}

fn unit(v: &[f64]) -> Vec<f32> {
    let n = v.iter().map(|x| x * x).sum::<f64>().sqrt();
    v.iter().map(|x| if n > 0.0 { (x / n) as f32 } else { 0.0 }).collect()
}

/// The root, loaded for the centroid passes, its feed-forward rounded to MXFP4 as the experts are.
fn probe_model(root: &Path, dtype: BaseDtype, devices: &[String]) -> Result<(LlamaModel, ChatTokenizer)> {
    let devs = crate::finetune::open_devices(devices)?;
    let mut m = LlamaModel::load_on(root, dtype, &devs)?;
    m.set_native(NativeFormat::Mxfp4)?;
    Ok((m, ChatTokenizer::load(root, None)?))
}

// ---------------------------------------------------------------------------------------------- merge-branches

/// What [`merge_branches`] builds.
#[derive(Debug, Clone)]
pub struct MergeOptions {
    pub root: PathBuf,
    pub branches: Vec<PathBuf>,
    pub out: PathBuf,
    /// experts each token goes to (default 2)
    pub top_k: usize,
    /// the root's own feed-forward as one more expert (the last)
    pub root_expert: bool,
    /// the root expert's centroid data (default: the mean of the branches' centroids)
    pub root_data: Option<PathBuf>,
    /// each branch's centroid data, in order, instead of what its config records
    pub data: Vec<PathBuf>,
    /// conversations per centroid (default 256)
    pub centroid_rows: usize,
    /// tokens per conversation in the centroid pass (default 512)
    pub max_len: usize,
    /// the centroid pass's base dtype (default bf16) and devices (default the CPU)
    pub dtype: BaseDtype,
    pub devices: Vec<String>,
    /// attention, embeddings and the head: BF16 (default), F16 or F32
    pub dense_type: String,
    pub pre_tokenizer: Option<String>,
}

impl MergeOptions {
    pub fn new(root: impl Into<PathBuf>, branches: Vec<PathBuf>, out: impl Into<PathBuf>) -> Self {
        MergeOptions { root: root.into(), branches, out: out.into(), top_k: 2, root_expert: false, root_data: None, data: Vec::new(),
                       centroid_rows: 256, max_len: 512, dtype: BaseDtype::BF16, devices: Vec::new(), dense_type: "BF16".into(), pre_tokenizer: None }
    }

    fn dense(&self) -> Result<&'static str> {
        Ok(match self.dense_type.to_ascii_uppercase().as_str() {
            "BF16" => "BF16",
            "F16" => "F16",
            "F32" => "F32",
            t => bail!("--dense-type {t}: bf16, f16 or f32"),
        })
    }
}

/// What was written.
#[derive(Debug, Clone)]
pub struct MergeReport {
    pub out: PathBuf,
    pub experts: Vec<String>,
    pub top_k: usize,
    pub total_params: u64,
    pub active_params: u64,
    pub bytes: u64,
    /// attention projections averaged over the branches that trained them
    pub attention_merged: usize,
    pub notes: Vec<String>,
}

/// A dense root folder's shards, and where each tensor is.
struct Root {
    dir: PathBuf,
    config: Json,
    cfg: ModelConfig,
    files: Vec<PathBuf>,
    shards: Vec<Shard>,
    prefix: &'static str,
}

impl Root {
    fn open(dir: &Path) -> Result<Root> {
        let d = dir.display();
        let config: Json = serde_json::from_str(&std::fs::read_to_string(dir.join("config.json")).with_context(|| format!("{d}: no config.json"))?)?;
        let cfg = ModelConfig::from_json(&config).with_context(|| format!("{d}"))?;
        if cfg.moe.is_some() {
            bail!("{d}: an upcycled folder; the root of Mula is a dense model");
        }
        if config["prastara_abliterated"].is_object() || config["prastara_abliterated"] == true {
            bail!("{d}: an abliterated base; merge-branches does not carry the refusal direction (merge it dense first)");
        }
        let (h, ff) = (cfg.hidden_size, cfg.intermediate_size);
        if h % crate::mxfp4::BLOCK != 0 || ff % crate::mxfp4::BLOCK != 0 {
            bail!("{d}: the hidden size {h} and the intermediate size {ff} must be multiples of {} for MXFP4", crate::mxfp4::BLOCK);
        }
        let mut files: Vec<PathBuf> = crate::model::weight_files(dir)?;
        files.retain(|p| !matches!(p.file_name().and_then(|s| s.to_str()), Some(crate::model::LOOP_FILE | crate::model::MOE_INIT_FILE)));
        let shards: Vec<Shard> = files.iter().map(|f| Shard::open(f)).collect::<Result<_>>()?;
        let mut r = Root { dir: dir.to_path_buf(), config, cfg, files, shards, prefix: "" };
        r.prefix = if r.find("model.embed_tokens.weight").is_some() { "model." } else { "" };
        Ok(r)
    }

    fn find(&self, name: &str) -> Option<(usize, TensorDesc)> {
        self.shards.iter().enumerate().find_map(|(i, s)| s.get(name).cloned().map(|t| (i, t)))
    }

    fn need(&self, name: &str) -> Result<(usize, TensorDesc)> {
        self.find(name).ok_or_else(|| anyhow!("{}: tensor {name} is missing", self.dir.display()))
    }

    fn values(&self, (i, t): &(usize, TensorDesc)) -> Result<Vec<f32>> {
        tensor_f32(&self.shards[*i], t, &self.files[*i])
    }

    fn hf(&self, b: usize, k: &str) -> String {
        format!("{}layers.{b}.{k}", self.prefix)
    }

    fn ffn(&self, b: usize, t: Target) -> Result<(Vec<f32>, usize, usize)> {
        let (h, ff) = (self.cfg.hidden_size, self.cfg.intermediate_size);
        let (o, i) = if t == Target::Down { (h, ff) } else { (ff, h) };
        let d = self.need(&self.hf(b, &format!("mlp.{}.weight", t.as_str())))?;
        if d.1.shape() != [o, i] {
            bail!("{}: mlp.{} of block {b} has shape {:?}, the config says [{o}, {i}]", self.dir.display(), t.as_str(), d.1.shape());
        }
        Ok((self.values(&d)?, o, i))
    }

    /// The expert of `branch` (None: the root's own, rounded from `dtype`) for `t` of block `b`, as MXFP4 bytes.
    fn expert_bytes(&self, b: usize, t: Target, branch: Option<&Branch>, dtype: BaseDtype) -> Result<Vec<u8>> {
        let (w, o, i) = self.ffn(b, t)?;
        let (dtype, lora) = match branch {
            Some(br) => (br.base_dtype, br.lora(b, t).map(|(a, bb)| (a, bb, br.scaling))),
            None => (dtype, None),
        };
        let q = native_ffn(w, o, i, dtype, lora).with_context(|| format!("block {b} {}", t.as_str()))?;
        Ok(crate::mxfp4::encode_matrix(&q, i))
    }
}

/// The parameters of a mixture of `experts` experts, `top_k` used, over a dense config: (total, active).
fn moe_params(cfg: &ModelConfig, experts: usize, top_k: usize) -> (u64, u64) {
    let (h, ff, l) = (cfg.hidden_size as u64, cfg.intermediate_size as u64, cfg.num_hidden_layers as u64);
    let dense = cfg.total_params();
    let ffn = 3 * h * ff;
    let router = experts as u64 * h;
    (dense + l * ((experts as u64 - 1) * ffn + router), dense + l * ((top_k as u64).saturating_sub(1) * ffn + router))
}

/// See the module documentation. `log` hears the progress.
pub fn merge_branches(o: &MergeOptions, log: &mut dyn FnMut(String)) -> Result<MergeReport> {
    if o.branches.is_empty() {
        bail!("merge-branches needs at least one branch adapter");
    }
    if !o.data.is_empty() && o.data.len() != o.branches.len() {
        bail!("--data: give one file per branch ({} branches, {} files)", o.branches.len(), o.data.len());
    }
    let dense = o.dense()?;
    let root = Root::open(&o.root)?;
    let cfg = root.cfg.clone();
    let (h, ff, layers) = (cfg.hidden_size, cfg.intermediate_size, cfg.num_hidden_layers);
    let branches: Vec<Branch> = o.branches.iter().map(|d| Branch::open(d)).collect::<Result<_>>()?;
    let mut notes = Vec::new();
    let mut names: Vec<String> = Vec::new();
    for br in &branches {
        br.check(&cfg)?;
        if names.contains(&br.name) {
            bail!("two branches are named {:?} ({}): rename one (its adapter_config.json prastara_branch.name)", br.name, br.dir.display());
        }
        names.push(br.name.clone());
        if !br.native {
            notes.push(format!("{}: not trained natively; its expert is rounded to MXFP4 here for the first time", br.name));
        }
    }
    if o.root_expert {
        names.push(ROOT_EXPERT.into());
    }
    let n_exp = names.len();
    if o.top_k == 0 || o.top_k > n_exp {
        bail!("--top-k {}: 1 to the {n_exp} experts", o.top_k);
    }
    // the root expert rounds from the base dtype the native branches trained from (f32 when none did)
    let root_dtype = branches.iter().find(|b| b.native).map_or(BaseDtype::F32, |b| b.base_dtype);

    // the router: one centroid per expert and block, through the root
    log(format!("centroids: {} conversations per expert through the root ({} base)", o.centroid_rows, o.dtype.as_str()));
    let (mut probe, tok) = probe_model(&o.root, o.dtype, &o.devices)?;
    let mut rows: Vec<Vec<Vec<f32>>> = Vec::new();
    for (e, br) in branches.iter().enumerate() {
        let data = o.data.get(e).cloned().or_else(|| br.data.clone())
            .ok_or_else(|| anyhow!("{}: its config records no data; give --data for each branch", br.dir.display()))?;
        rows.push(centroids(&mut probe, &tok, &data, o.centroid_rows, o.max_len).with_context(|| format!("branch {}", br.name))?);
        log(format!("centroid of {} from {}", br.name, data.display()));
    }
    if o.root_expert {
        let c = match &o.root_data {
            Some(d) => centroids(&mut probe, &tok, d, o.centroid_rows, o.max_len)?,
            None => (0..layers).map(|b| unit(&(0..h).map(|j| rows.iter().map(|r| r[b][j] as f64).sum::<f64>()).collect::<Vec<_>>())).collect(),
        };
        rows.push(c);
    }
    drop(probe);

    // the plan: (GGUF name, numpy shape, type)
    let arch = "qwen3moe";
    let mut plan: Vec<(String, Vec<u64>, &'static str)> = Vec::new();
    let shape_of = |d: &TensorDesc| d.shape().iter().map(|&x| x as u64).collect::<Vec<u64>>();
    let p = root.prefix;
    let ty2 = |shape: &[u64]| if shape.len() <= 1 { "F32" } else { dense };
    let embd = root.need(&format!("{p}embed_tokens.weight"))?;
    plan.push(("token_embd.weight".into(), shape_of(&embd.1), ty2(&shape_of(&embd.1))));
    plan.push(("output_norm.weight".into(), vec![h as u64], "F32"));
    let head = root.find("lm_head.weight").filter(|_| !cfg.tie_word_embeddings);
    if let Some(t) = &head {
        plan.push(("output.weight".into(), shape_of(&t.1), dense));
    }
    for b in 0..layers {
        plan.push((format!("blk.{b}.attn_norm.weight"), vec![h as u64], "F32"));
        for (t, g) in ATTN {
            let d = root.need(&root.hf(b, &format!("self_attn.{}.weight", t.as_str())))?;
            plan.push((format!("blk.{b}.{g}.weight"), shape_of(&d.1), dense));
            if let Some(bias) = root.find(&root.hf(b, &format!("self_attn.{}.bias", t.as_str()))) {
                plan.push((format!("blk.{b}.{g}.bias"), shape_of(&bias.1), "F32"));
            }
        }
        for (g, k) in [("attn_q_norm", "self_attn.q_norm.weight"), ("attn_k_norm", "self_attn.k_norm.weight")] {
            if let Some(t) = root.find(&root.hf(b, k)) {
                plan.push((format!("blk.{b}.{g}.weight"), shape_of(&t.1), "F32"));
            }
        }
        plan.push((format!("blk.{b}.ffn_norm.weight"), vec![h as u64], "F32"));
        plan.push((format!("blk.{b}.ffn_gate_inp.weight"), vec![n_exp as u64, h as u64], "F32"));
        for (t, g) in FFN {
            let shape = if t == Target::Down { vec![n_exp as u64, h as u64, ff as u64] } else { vec![n_exp as u64, ff as u64, h as u64] };
            plan.push((format!("blk.{b}.{g}.weight"), shape, "MXFP4"));
        }
    }
    let lp = loop_parts(&o.root, arch, h, layers)?;
    let (loop_kv, gates) = lp.unwrap_or_default();
    for (name, _) in &gates {
        plan.push((name.clone(), vec![h as u64], "F32"));
    }

    let (total, active) = moe_params(&cfg, n_exp, o.top_k);
    let mut kv = qwen3_header(&o.root, &root.config, arch, total, crate::mxfp4::FILE_TYPE_MOE, o.pre_tokenizer.as_deref())?;
    kv.push((format!("{arch}.expert_count"), Kv::U32(n_exp as u32)));
    kv.push((format!("{arch}.expert_used_count"), Kv::U32(o.top_k as u32)));
    kv.push((format!("{arch}.expert_feed_forward_length"), Kv::U32(ff as u32)));
    kv.extend(loop_kv);
    let yarn = cfg.yarn.map(|y| (y, cfg.max_position_embeddings));
    kv.extend(long_context_kv(arch, yarn, &cfg.layer_sliding, cfg.sliding_window));
    kv.push((EXPERTS_KEY.into(), Kv::Strings(names.clone())));
    kv.push((FORMAT_KEY.into(), Kv::Str("mxfp4".into())));
    let specs: Vec<TensorSpec> = plan.iter().map(|(g, shape, t)| TensorSpec {
        name: g.clone(), shape: shape.clone(), ggml_type: type_id(t), nbytes: type_nbytes(t, shape.iter().product::<u64>() as usize),
    }).collect();
    let kv_ref: Vec<(&str, Kv)> = kv.iter().map(|(k, v)| (k.as_str(), v.clone())).collect();
    if let Some(p) = o.out.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(p)?;
    }
    let partial = o.out.with_extension("gguf.part");
    let mut w = Writer::create_typed(&partial, &kv_ref, specs)?;
    let mut attention_merged = 0;
    let gate_vals: HashMap<String, Vec<f32>> = gates.into_iter().collect();
    for (g, _shape, t) in &plan {
        let (b, kind) = match g.strip_prefix("blk.").and_then(|r| r.split_once('.')) {
            Some((b, k)) => (b.parse::<usize>().ok(), k),
            None => (None, g.as_str()),
        };
        let cols = |d: &TensorDesc| *d.shape().last().unwrap_or(&0);
        match (b, kind) {
            (None, "token_embd.weight") => w.tensor_data(&crate::export_moe::encode_par(&root.values(&embd)?, t, cols(&embd.1)))?,
            (None, "output_norm.weight") => w.tensor_data(&encode(&root.values(&root.need(&format!("{p}norm.weight"))?)?, t))?,
            (None, "output.weight") => {
                let d = head.as_ref().expect("planned with a head");
                w.tensor_data(&crate::export_moe::encode_par(&root.values(d)?, t, cols(&d.1)))?
            }
            (None, name) => {
                let v = gate_vals.get(name).ok_or_else(|| anyhow!("{name}: not planned"))?;
                w.tensor_data(&encode(v, t))?
            }
            (Some(b), "attn_norm.weight") => w.tensor_data(&encode(&root.values(&root.need(&root.hf(b, "input_layernorm.weight"))?)?, t))?,
            (Some(b), "ffn_norm.weight") => w.tensor_data(&encode(&root.values(&root.need(&root.hf(b, "post_attention_layernorm.weight"))?)?, t))?,
            (Some(b), "attn_q_norm.weight") => w.tensor_data(&encode(&root.values(&root.need(&root.hf(b, "self_attn.q_norm.weight"))?)?, t))?,
            (Some(b), "attn_k_norm.weight") => w.tensor_data(&encode(&root.values(&root.need(&root.hf(b, "self_attn.k_norm.weight"))?)?, t))?,
            (Some(b), "ffn_gate_inp.weight") => {
                let v: Vec<f32> = rows.iter().flat_map(|r| r[b].iter().copied()).collect();
                w.tensor_data(&encode(&v, t))?
            }
            (Some(b), k) if k.ends_with(".bias") => {
                let (tg, _) = ATTN.iter().find(|(_, g)| k == format!("{g}.bias")).ok_or_else(|| anyhow!("{g}: not planned"))?;
                w.tensor_data(&encode(&root.values(&root.need(&root.hf(b, &format!("self_attn.{}.bias", tg.as_str())))?)?, t))?
            }
            (Some(b), k) if FFN.iter().any(|(_, g)| k == format!("{g}.weight")) => {
                let (tg, _) = FFN.iter().find(|(_, g)| k == format!("{g}.weight")).unwrap();
                for br in &branches {
                    w.tensor_data(&root.expert_bytes(b, *tg, Some(br), root_dtype)?)?;
                }
                if o.root_expert {
                    w.tensor_data(&root.expert_bytes(b, *tg, None, root_dtype)?)?;
                }
            }
            (Some(b), k) => {
                let (tg, _) = ATTN.iter().find(|(_, g)| k == format!("{g}.weight")).ok_or_else(|| anyhow!("{g}: not planned"))?;
                let d = root.need(&root.hf(b, &format!("self_attn.{}.weight", tg.as_str())))?;
                let mut v = root.values(&d)?;
                let (out, inn) = (d.1.shape()[0], d.1.shape()[1]);
                let trained: Vec<&Branch> = branches.iter().filter(|br| br.lora(b, *tg).is_some()).collect();
                if !trained.is_empty() {
                    // the root's plus the mean of the trained branches' changes
                    let mut acc = Tensor::zeros((out, inn), DType::F32, &Device::Cpu)?;
                    for br in &trained {
                        let (a, bb) = br.lora(b, *tg).unwrap();
                        if a.dim(1)? != inn || bb.dim(0)? != out {
                            bail!("{}: block {b} {} adapter shapes do not fit [{out}, {inn}]", br.name, tg.as_str());
                        }
                        acc = (acc + (bb.matmul(a)? * br.scaling)?)?;
                    }
                    let mean = (acc / trained.len() as f64)?.flatten_all()?.to_vec1::<f32>()?;
                    v.iter_mut().zip(mean).for_each(|(x, d)| *x += d);
                    attention_merged += 1;
                }
                w.tensor_data(&crate::export_moe::encode_par(&v, t, inn))?
            }
        }
        w.end_tensor()?;
        log(format!("wrote {g}"));
    }
    w.finish()?;
    std::fs::rename(&partial, &o.out).with_context(|| format!("moving the finished file to {}", o.out.display()))?;
    if attention_merged > 0 {
        notes.push(format!("{attention_merged} attention projections are the root's plus the mean of the branches that trained them"));
    }
    let bytes = std::fs::metadata(&o.out).map(|m| m.len()).unwrap_or(0);
    Ok(MergeReport { out: o.out.clone(), experts: names, top_k: o.top_k, total_params: total, active_params: active, bytes, attention_merged, notes })
}

// --------------------------------------------------------------------------------------------------------- grow

/// What [`grow`] does.
#[derive(Debug, Clone)]
pub struct GrowOptions {
    /// the merged Mula GGUF to grow
    pub mula: PathBuf,
    pub root: PathBuf,
    pub branch: PathBuf,
    pub out: PathBuf,
    /// the branch's centroid data instead of what its config records
    pub data: Option<PathBuf>,
    pub centroid_rows: usize,
    pub max_len: usize,
    pub dtype: BaseDtype,
    pub devices: Vec<String>,
    /// a new `top_k` (default: the file's)
    pub top_k: Option<usize>,
}

impl GrowOptions {
    pub fn new(mula: impl Into<PathBuf>, root: impl Into<PathBuf>, branch: impl Into<PathBuf>, out: impl Into<PathBuf>) -> Self {
        GrowOptions { mula: mula.into(), root: root.into(), branch: branch.into(), out: out.into(), data: None, centroid_rows: 256, max_len: 512,
                      dtype: BaseDtype::BF16, devices: Vec::new(), top_k: None }
    }
}

/// See the module documentation: one more expert, every existing byte kept. Returns the experts' names.
pub fn grow(o: &GrowOptions, log: &mut dyn FnMut(String)) -> Result<Vec<String>> {
    let g = strata_gguf::Gguf::open(&o.mula)?;
    let arch = g.architecture().unwrap_or("");
    if arch != "qwen3moe" || g.str(FORMAT_KEY) != Some("mxfp4") {
        bail!("{}: not a merged Mula (a qwen3moe GGUF with {FORMAT_KEY} = mxfp4, as merge-branches writes)", o.mula.display());
    }
    let n_exp = g.arch_u64("expert_count").ok_or_else(|| anyhow!("{}: no expert_count", o.mula.display()))? as usize;
    let mut names: Vec<String> = g.metadata.get(EXPERTS_KEY).and_then(|v| v.as_array())
        .map(|a| a.iter().filter_map(|x| x.as_str().map(str::to_string)).collect()).unwrap_or_default();
    if names.len() != n_exp {
        bail!("{}: {EXPERTS_KEY} names {} experts, expert_count is {n_exp}", o.mula.display(), names.len());
    }
    let root = Root::open(&o.root)?;
    let cfg = root.cfg.clone();
    let (h, layers) = (cfg.hidden_size, cfg.num_hidden_layers);
    if g.arch_u64("block_count") != Some(layers as u64) || g.arch_u64("embedding_length") != Some(h as u64)
        || g.arch_u64("expert_feed_forward_length") != Some(cfg.intermediate_size as u64) {
        bail!("{}: its shape is not this root's ({} blocks, hidden {h}, feed-forward {})", o.mula.display(), layers, cfg.intermediate_size);
    }
    let br = Branch::open(&o.branch)?;
    br.check(&cfg)?;
    if names.contains(&br.name) {
        bail!("{}: an expert named {:?} is already in the file", o.mula.display(), br.name);
    }
    if br.trains_attention(layers) {
        log(format!("{}: its attention adapters are not folded in by grow (the experts' shared attention stays as it is); merge-branches again to average them", br.name));
    }
    let top_k = o.top_k.unwrap_or(g.arch_u64("expert_used_count").unwrap_or(2) as usize);
    if top_k == 0 || top_k > n_exp + 1 {
        bail!("--top-k {top_k}: 1 to the {} experts", n_exp + 1);
    }
    let data = o.data.clone().or_else(|| br.data.clone()).ok_or_else(|| anyhow!("{}: its config records no data; give --data", br.dir.display()))?;
    let (mut probe, tok) = probe_model(&o.root, o.dtype, &o.devices)?;
    let row = centroids(&mut probe, &tok, &data, o.centroid_rows, o.max_len)?;
    drop(probe);
    log(format!("centroid of {} from {}", br.name, data.display()));

    // the header: the file's own keys, as they are, but the expert count, top-k and the names
    let mut f = std::fs::File::open(&o.mula)?;
    let mut header = vec![0u8; g.data_start as usize];
    f.read_exact(&mut header)?;
    names.push(br.name.clone());
    let mut kv: Vec<(String, Kv)> = Vec::new();
    for (k, ty, payload) in raw_kvs(&header)? {
        let v = if k == format!("{arch}.expert_count") {
            Kv::U32(names.len() as u32)
        } else if k == format!("{arch}.expert_used_count") {
            Kv::U32(top_k as u32)
        } else if k == EXPERTS_KEY {
            Kv::Strings(names.clone())
        } else {
            Kv::Raw { ty, payload }
        };
        kv.push((k, v));
    }
    let root_dtype = BaseDtype::F32;
    let mut specs = Vec::new();
    for t in &g.tensors {
        let mut shape: Vec<u64> = t.dims.iter().rev().copied().collect();
        let tn = t.type_name();
        let grows = t.name.ends_with("ffn_gate_inp.weight") || FFN.iter().any(|(_, s)| t.name.ends_with(&format!("{s}.weight")));
        if grows {
            if shape[0] != n_exp as u64 {
                bail!("{}: {} has {} experts, expert_count is {n_exp}", o.mula.display(), t.name, shape[0]);
            }
            shape[0] += 1;
        }
        specs.push(TensorSpec { name: t.name.clone(), ggml_type: t.ggml_type, nbytes: type_nbytes(&tn, shape.iter().product::<u64>() as usize), shape });
    }
    let kv_ref: Vec<(&str, Kv)> = kv.iter().map(|(k, v)| (k.as_str(), v.clone())).collect();
    if let Some(p) = o.out.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(p)?;
    }
    let partial = o.out.with_extension("gguf.part");
    let mut w = Writer::create_typed(&partial, &kv_ref, specs)?;
    for t in &g.tensors {
        let n = t.expected_bytes().ok_or_else(|| anyhow!("{}: {} is of an encoding with no known size", o.mula.display(), t.name))?;
        let mut bytes = vec![0u8; n as usize];
        f.seek(SeekFrom::Start(g.data_start + t.offset))?;
        f.read_exact(&mut bytes)?;
        // the existing bytes, verbatim (the expert dimension is the outermost: a new expert goes after them)
        w.tensor_data(&bytes)?;
        let b = t.name.strip_prefix("blk.").and_then(|r| r.split('.').next()).and_then(|b| b.parse::<usize>().ok());
        if let Some(b) = b {
            if t.name.ends_with("ffn_gate_inp.weight") {
                if t.ggml_type != 0 {
                    bail!("{}: {} is not F32", o.mula.display(), t.name);
                }
                w.tensor_data(&encode(&row[b], "F32"))?;
            } else if let Some((tg, _)) = FFN.iter().find(|(_, s)| t.name.ends_with(&format!("{s}.weight"))) {
                if t.ggml_type != crate::mxfp4::GGML_TYPE {
                    bail!("{}: {} is not MXFP4", o.mula.display(), t.name);
                }
                w.tensor_data(&root.expert_bytes(b, *tg, Some(&br), root_dtype)?)?;
            }
        }
        w.end_tensor()?;
    }
    w.finish()?;
    std::fs::rename(&partial, &o.out).with_context(|| format!("moving the finished file to {}", o.out.display()))?;
    log(format!("{} experts now: {}", names.len(), names.join(", ")));
    Ok(names)
}

// ------------------------------------------------------------------------------------------- reference forward

/// A GGUF's tensors as f32 (dequantized), by name, with their numpy shapes.
fn read_all(path: &Path) -> Result<(strata_gguf::Gguf, HashMap<String, (Vec<usize>, Vec<f32>)>)> {
    let g = strata_gguf::Gguf::open(path)?;
    let bytes = std::fs::read(path)?;
    let mut out = HashMap::new();
    for t in &g.tensors {
        let n = t.expected_bytes().ok_or_else(|| anyhow!("{}: unknown size", t.name))? as usize;
        let s = (g.data_start + t.offset) as usize;
        let mut v = vec![0f32; t.elements() as usize];
        strata_pack::quants::dequantize_into(&t.type_name(), &bytes[s..s + n], &mut v).map_err(|e| anyhow!("{}: {e}", t.name))?;
        out.insert(t.name.clone(), (t.dims.iter().rev().map(|&d| d as usize).collect(), v));
    }
    Ok((g, out))
}

fn matvec(w: &[f32], rows: usize, cols: usize, x: &[f32]) -> Vec<f32> {
    (0..rows).map(|r| w[r * cols..(r + 1) * cols].iter().zip(x).map(|(a, b)| a * b).sum()).collect()
}

fn rms(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let m = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let s = 1.0 / (m + eps).sqrt();
    x.iter().zip(w).map(|(v, g)| v * s * g).collect()
}

/// The logits (`[tokens][vocab]`) of a `qwen3moe` GGUF on `tokens`, in plain Rust and f32: embeddings, RMS norms,
/// q/k head norms when the file has them, NEOX rotary positions, grouped-query causal attention, a softmax router
/// with its top-k renormalised, SwiGLU experts, the final norm and the head (tied when there is none).
pub fn reference_logits(path: &Path, tokens: &[u32]) -> Result<Vec<Vec<f32>>> {
    let (g, t) = read_all(path)?;
    let a = |k: &str| g.arch_u64(k).ok_or_else(|| anyhow!("no {k}"));
    let (layers, h, heads, kvh) = (a("block_count")? as usize, a("embedding_length")? as usize, a("attention.head_count")? as usize, a("attention.head_count_kv")? as usize);
    let hd = g.arch_u64("attention.key_length").map_or(h / heads, |v| v as usize);
    let (n_exp, top_k, ff) = (a("expert_count")? as usize, a("expert_used_count")? as usize, a("expert_feed_forward_length")? as usize);
    let f = |k: &str| -> Result<f32> {
        match g.metadata.get(&format!("qwen3moe.{k}")) {
            Some(v) => v.as_f64().map(|x| x as f32).ok_or_else(|| anyhow!("{k} is not a number")),
            None => bail!("no {k}"),
        }
    };
    let (eps, theta) = (f("attention.layer_norm_rms_epsilon")?, f("rope.freq_base")?);
    let get = |n: &str| t.get(n).ok_or_else(|| anyhow!("no tensor {n}"));
    let (_, emb) = get("token_embd.weight")?;
    let vocab = emb.len() / h;
    let mut x: Vec<Vec<f32>> = tokens.iter().map(|&id| emb[id as usize * h..(id as usize + 1) * h].to_vec()).collect();
    let n = tokens.len();
    let rope = |v: &mut [f32], pos: usize| {
        for i in 0..hd / 2 {
            let fr = theta.powf(-2.0 * i as f32 / hd as f32) * pos as f32;
            let (c, s) = (fr.cos(), fr.sin());
            let (a0, a1) = (v[i], v[i + hd / 2]);
            v[i] = a0 * c - a1 * s;
            v[i + hd / 2] = a1 * c + a0 * s;
        }
    };
    for b in 0..layers {
        let p = |k: &str| format!("blk.{b}.{k}");
        let (_, an) = get(&p("attn_norm.weight"))?;
        let (wq, wk, wv, wo) = (&get(&p("attn_q.weight"))?.1, &get(&p("attn_k.weight"))?.1, &get(&p("attn_v.weight"))?.1, &get(&p("attn_output.weight"))?.1);
        let (qn, kn) = (t.get(&p("attn_q_norm.weight")).map(|x| &x.1), t.get(&p("attn_k_norm.weight")).map(|x| &x.1));
        let bias = |k: &str| t.get(&p(&format!("{k}.bias"))).map(|x| x.1.clone());
        let (bq, bk, bv) = (bias("attn_q"), bias("attn_k"), bias("attn_v"));
        let add = |mut v: Vec<f32>, b: &Option<Vec<f32>>| { if let Some(b) = b { v.iter_mut().zip(b).for_each(|(x, y)| *x += y) } v };
        let mut qs = Vec::new();
        let mut ks = Vec::new();
        let mut vs = Vec::new();
        for (pos, xi) in x.iter().enumerate() {
            let hn = rms(xi, an, eps);
            let mut q = add(matvec(wq, heads * hd, h, &hn), &bq);
            let mut k = add(matvec(wk, kvh * hd, h, &hn), &bk);
            let v = add(matvec(wv, kvh * hd, h, &hn), &bv);
            for hh in 0..heads {
                let s = &mut q[hh * hd..(hh + 1) * hd];
                if let Some(w) = qn { let r = rms(s, w, eps); s.copy_from_slice(&r); }
                rope(s, pos);
            }
            for hh in 0..kvh {
                let s = &mut k[hh * hd..(hh + 1) * hd];
                if let Some(w) = kn { let r = rms(s, w, eps); s.copy_from_slice(&r); }
                rope(s, pos);
            }
            qs.push(q);
            ks.push(k);
            vs.push(v);
        }
        let group = heads / kvh;
        for i in 0..n {
            let mut out = vec![0f32; heads * hd];
            for hh in 0..heads {
                let kv = hh / group;
                let q = &qs[i][hh * hd..(hh + 1) * hd];
                let sc: Vec<f32> = (0..=i).map(|j| q.iter().zip(&ks[j][kv * hd..(kv + 1) * hd]).map(|(a, b)| a * b).sum::<f32>() / (hd as f32).sqrt()).collect();
                let m = sc.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let e: Vec<f32> = sc.iter().map(|s| (s - m).exp()).collect();
                let z: f32 = e.iter().sum();
                for (j, ej) in e.iter().enumerate() {
                    for d in 0..hd {
                        out[hh * hd + d] += ej / z * vs[j][kv * hd + d];
                    }
                }
            }
            let o = matvec(wo, h, heads * hd, &out);
            x[i].iter_mut().zip(o).for_each(|(a, b)| *a += b);
        }
        let (_, fnw) = get(&p("ffn_norm.weight"))?;
        let (_, router) = get(&p("ffn_gate_inp.weight"))?;
        let (gw, uw, dw) = (&get(&p("ffn_gate_exps.weight"))?.1, &get(&p("ffn_up_exps.weight"))?.1, &get(&p("ffn_down_exps.weight"))?.1);
        for xi in x.iter_mut() {
            let hn = rms(xi, fnw, eps);
            let logits = matvec(router, n_exp, h, &hn);
            let m = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let p: Vec<f32> = logits.iter().map(|l| (l - m).exp()).collect();
            let z: f32 = p.iter().sum();
            let mut order: Vec<usize> = (0..n_exp).collect();
            order.sort_by(|a, b| p[*b].total_cmp(&p[*a]));
            let chosen = &order[..top_k];
            let zk: f32 = chosen.iter().map(|e| p[*e] / z).sum();
            let mut y = vec![0f32; h];
            for &e in chosen {
                let wgt = p[e] / z / zk;
                let gte = matvec(&gw[e * ff * h..(e + 1) * ff * h], ff, h, &hn);
                let up = matvec(&uw[e * ff * h..(e + 1) * ff * h], ff, h, &hn);
                let act: Vec<f32> = gte.iter().zip(&up).map(|(g, u)| g / (1.0 + (-g).exp()) * u).collect();
                let dn = matvec(&dw[e * h * ff..(e + 1) * h * ff], h, ff, &act);
                y.iter_mut().zip(dn).for_each(|(a, b)| *a += wgt * b);
            }
            xi.iter_mut().zip(y).for_each(|(a, b)| *a += b);
        }
    }
    let (_, on) = get("output_norm.weight")?;
    let head = t.get("output.weight").map(|x| &x.1).unwrap_or(emb);
    Ok(x.iter().map(|xi| matvec(head, vocab, h, &rms(xi, on, eps))).collect())
}

/// The bytes of one expert `e` of a stacked MXFP4 tensor of `path` (for checks: identical across a grow).
pub fn expert_slice(path: &Path, tensor: &str, e: usize) -> Result<Vec<u8>> {
    let g = strata_gguf::Gguf::open(path)?;
    let t = g.tensors.iter().find(|t| t.name == tensor).ok_or_else(|| anyhow!("{}: no {tensor}", path.display()))?;
    let n_exp = *t.dims.last().unwrap() as usize;
    let all = t.expected_bytes().ok_or_else(|| anyhow!("{tensor}: unknown size"))? as usize;
    let per = all / n_exp;
    let mut f = std::fs::File::open(path)?;
    f.seek(SeekFrom::Start(g.data_start + t.offset + (e * per) as u64))?;
    let mut b = vec![0u8; per];
    f.read_exact(&mut b)?;
    Ok(b)
}

/// A summary of a merge for the command's output.
pub fn report_json(r: &MergeReport) -> Json {
    json!({"out": r.out.display().to_string(), "experts": r.experts, "top_k": r.top_k, "total_params": r.total_params,
           "active_params": r.active_params, "bytes": r.bytes, "attention_merged": r.attention_merged, "notes": r.notes})
}
