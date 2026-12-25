//! Drishti's mmproj: the image encoder (SigLIP2's `vision_model.*` from its Hugging Face folder) and the trained
//! projector ([`crate::drishti::Projector`]) as one GGUF, `general.architecture clip` with
//! `clip.vision.projector_type drishti` — what the Rust engine's `am2strata-vision --mmproj` reads (its
//! `siglip::Siglip::load_gguf`), and what a Kosha pack carries as its image part (`am2pack` takes any mmproj).
//!
//! Names are llama.cpp's clip names: `v.patch_embd.{weight,bias}`, `v.position_embd.weight`,
//! `v.blk.N.{ln1,ln2,attn_q,attn_k,attn_v,attn_out,ffn_up,ffn_down}.{weight,bias}`, `v.post_ln.{weight,bias}`,
//! `mm.1.*`, `mm.2.*`. Matrices are F16 or F32 (`--type`); norms, biases and the positions stay F32. The pooling
//! is `clip.vision.drishti.pool`, the rows a picture gives `clip.vision.drishti.rows`, and the picture tokens'
//! names `clip.vision.drishti.image_tokens`. The text model's GGUF (`export-moe`) is unchanged.

use std::path::Path;

use anyhow::{anyhow, bail, Context as _, Result};
use strata_pack::gguf_write::{Kv, TensorSpec, Writer};

use crate::drishti::{self, EncoderInfo};

/// The matrices' encoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MmprojType {
    F32,
    F16,
}

impl MmprojType {
    pub fn from_s(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "f32" => Ok(MmprojType::F32),
            "f16" => Ok(MmprojType::F16),
            _ => bail!("--type {s:?}: f16 or f32"),
        }
    }
}

/// A Hugging Face name (without `vision_model.`) -> its GGUF name; the engine's `siglip::gguf_name` is the inverse.
pub fn gguf_name(name: &str) -> String {
    const BLOCK: &[(&str, &str)] = &[("layer_norm1", "ln1"), ("layer_norm2", "ln2"), ("self_attn.q_proj", "attn_q"), ("self_attn.k_proj", "attn_k"),
                                     ("self_attn.v_proj", "attn_v"), ("self_attn.out_proj", "attn_out"), ("mlp.fc1", "ffn_up"), ("mlp.fc2", "ffn_down")];
    if let Some(rest) = name.strip_prefix("encoder.layers.") {
        let (l, rest) = rest.split_once('.').unwrap_or((rest, ""));
        for (hf, gg) in BLOCK {
            if let Some(suffix) = rest.strip_prefix(hf) {
                return format!("v.blk.{l}.{gg}{suffix}");
            }
        }
    }
    match name {
        "embeddings.patch_embedding.weight" => "v.patch_embd.weight".into(),
        "embeddings.patch_embedding.bias" => "v.patch_embd.bias".into(),
        "embeddings.position_embedding.weight" => "v.position_embd.weight".into(),
        "post_layernorm.weight" => "v.post_ln.weight".into(),
        "post_layernorm.bias" => "v.post_ln.bias".into(),
        other => other.to_string(),
    }
}

/// What was written.
#[derive(Debug, Clone)]
pub struct Summary {
    pub tensors: usize,
    pub bytes: u64,
    pub rows_per_image: usize,
    pub out_dim: usize,
}

fn to_f32(data: &[u8], dtype: safetensors::Dtype, name: &str) -> Result<Vec<f32>> {
    Ok(match dtype {
        safetensors::Dtype::F32 => data.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
        safetensors::Dtype::F16 => data.chunks_exact(2).map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32()).collect(),
        safetensors::Dtype::BF16 => data.chunks_exact(2).map(|c| half::bf16::from_le_bytes([c[0], c[1]]).to_f32()).collect(),
        d => bail!("{name}: dtype {d:?} is not read here"),
    })
}

/// Write `encoder` (a SigLIP Hugging Face folder) and `projector` (a projector folder) as an mmproj GGUF at `out`.
pub fn export_mmproj(encoder: &Path, projector: &Path, out: &Path, ty: MmprojType, on_log: &mut dyn FnMut(String)) -> Result<Summary> {
    let info = EncoderInfo::from_dir(encoder)?;
    let cfg: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(encoder.join("config.json"))?)?;
    let vc = if cfg["vision_config"].is_object() { &cfg["vision_config"] } else { &cfg };
    let u = |k: &str| vc[k].as_u64().map(|v| v as u32).ok_or_else(|| anyhow!("the encoder's config has no {k}"));
    let (n_layer, n_head, ffn) = (u("num_hidden_layers")?, u("num_attention_heads")?, u("intermediate_size")?);
    let eps = vc["layer_norm_eps"].as_f64().unwrap_or(1e-6) as f32;
    let pre: serde_json::Value = std::fs::read_to_string(encoder.join("preprocessor_config.json")).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or_default();
    let three = |k: &str| -> Vec<f32> { pre[k].as_array().filter(|a| a.len() == 3).map_or(vec![0.5; 3], |a| a.iter().map(|v| v.as_f64().unwrap_or(0.5) as f32).collect()) };
    let meta = drishti::read_config(projector)?;
    let pool = meta["pool"].as_u64().ok_or_else(|| anyhow!("{}: no pool", projector.display()))? as usize;
    let proj = candle_core::safetensors::load(projector.join(drishti::PROJECTOR_FILE), &candle_core::Device::Cpu)
        .with_context(|| format!("{}", projector.join(drishti::PROJECTOR_FILE).display()))?;
    let (in_dim, out_dim) = (proj["mm.1.weight"].dims2()?.1, proj["mm.2.weight"].dims2()?.0);
    if in_dim != info.pooled_width(pool) {
        bail!("the projector takes {in_dim} values; this encoder pooled {pool}x{pool} gives {}", info.pooled_width(pool));
    }
    // the encoder's tensors: every vision_model.* but the pooling head
    let st_path = encoder.join("model.safetensors");
    let f = std::fs::File::open(&st_path).with_context(|| format!("{}", st_path.display()))?;
    let mm = unsafe { memmap2::Mmap::map(&f)? };
    let st = safetensors::SafeTensors::deserialize(&mm).map_err(|e| anyhow!("{}: {e}", st_path.display()))?;
    let mut names: Vec<String> = st.names().into_iter().filter_map(|n| n.strip_prefix("vision_model.").map(str::to_string))
        .filter(|n| !n.starts_with("head.")).collect();
    // in the order the encoder runs: embeddings, the blocks by number, the post norm
    let key = |n: &str| -> (usize, usize, String) {
        if let Some(r) = n.strip_prefix("encoder.layers.") {
            let (l, rest) = r.split_once('.').unwrap_or((r, ""));
            (1, l.parse().unwrap_or(0), rest.to_string())
        } else if n.starts_with("embeddings.") { (0, 0, n.to_string()) } else { (2, 0, n.to_string()) }
    };
    names.sort_by_key(|n| key(n));
    let want = 3 + 16 * n_layer as usize + 2;
    if names.len() != want {
        bail!("{}: {} vision tensors (without the head); a {n_layer}-block SigLIP has {want}", st_path.display(), names.len());
    }
    // (gguf name, shape, f16?, values)
    let mut specs = Vec::new();
    let mut sources: Vec<(String, Vec<f32>, bool)> = Vec::new();
    let mut push = |gname: String, shape: Vec<usize>, vals: Vec<f32>| {
        let half = ty == MmprojType::F16 && shape.len() >= 2 && gname != "v.position_embd.weight";
        let nbytes = vals.len() as u64 * if half { 2 } else { 4 };
        specs.push(TensorSpec { name: gname.clone(), shape: shape.iter().map(|d| *d as u64).collect(), ggml_type: if half { 1 } else { 0 }, nbytes });
        sources.push((gname, vals, half));
    };
    for n in &names {
        let t = st.tensor(&format!("vision_model.{n}"))?;
        push(gguf_name(n), t.shape().to_vec(), to_f32(t.data(), t.dtype(), n)?);
    }
    for n in ["mm.1.weight", "mm.1.bias", "mm.2.weight", "mm.2.bias"] {
        let t = &proj[n];
        push(n.to_string(), t.dims().to_vec(), t.flatten_all()?.to_dtype(candle_core::DType::F32)?.to_vec1::<f32>()?);
    }
    let rows = info.rows(pool);
    let tokens = meta["image_tokens"]["names"].as_array().map(|a| a.iter().filter_map(|v| v.as_str().map(str::to_string)).collect())
        .unwrap_or_else(|| vec![drishti::START_TOKEN.to_string(), drishti::PAD_TOKEN.to_string(), drishti::END_TOKEN.to_string()]);
    let kv: Vec<(&str, Kv)> = vec![
        ("general.architecture", Kv::Str("clip".into())),
        ("general.name", Kv::Str(format!("drishti {}", encoder.file_name().and_then(|n| n.to_str()).unwrap_or("siglip")))),
        ("general.file_type", Kv::U32(if ty == MmprojType::F16 { 1 } else { 0 })),
        ("clip.has_vision_encoder", Kv::Bool(true)),
        ("clip.has_text_encoder", Kv::Bool(false)),
        ("clip.projector_type", Kv::Str(drishti::PROJECTOR_TYPE.into())),
        ("clip.vision.projector_type", Kv::Str(drishti::PROJECTOR_TYPE.into())),
        ("clip.vision.image_size", Kv::U32(info.image_size as u32)),
        ("clip.vision.patch_size", Kv::U32(info.patch as u32)),
        ("clip.vision.embedding_length", Kv::U32(info.width as u32)),
        ("clip.vision.feed_forward_length", Kv::U32(ffn)),
        ("clip.vision.block_count", Kv::U32(n_layer)),
        ("clip.vision.attention.head_count", Kv::U32(n_head)),
        ("clip.vision.attention.layer_norm_epsilon", Kv::F32(eps)),
        ("clip.vision.projection_dim", Kv::U32(out_dim as u32)),
        ("clip.vision.image_mean", Kv::Floats(three("image_mean"))),
        ("clip.vision.image_std", Kv::Floats(three("image_std"))),
        ("clip.vision.drishti.pool", Kv::U32(pool as u32)),
        ("clip.vision.drishti.rows", Kv::U32(rows as u32)),
        ("clip.vision.drishti.image_tokens", Kv::Strings(tokens)),
        ("clip.use_gelu", Kv::Bool(true)),
    ];
    if let Some(d) = out.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(d)?;
    }
    let n = specs.len();
    let bytes: u64 = specs.iter().map(|t| t.nbytes).sum();
    on_log(format!("mmproj: {n} tensors, {} ({}), {rows} rows a picture of {out_dim}", crate::profile::human_bytes(bytes), if ty == MmprojType::F16 { "f16 matrices" } else { "f32" }));
    let tmp = out.with_extension("gguf.tmp");
    let mut w = Writer::create_typed(&tmp, &kv, specs)?;
    for (_, vals, half) in sources {
        if half {
            w.tensor_data(&vals.iter().flat_map(|v| half::f16::from_f32(*v).to_le_bytes()).collect::<Vec<u8>>())?;
        } else {
            w.tensor_data(&vals.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
        }
        w.end_tensor()?;
    }
    w.finish()?;
    std::fs::rename(&tmp, out)?;
    Ok(Summary { tensors: n, bytes, rows_per_image: rows, out_dim })
}
