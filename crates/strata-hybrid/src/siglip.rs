//! Drishti's image encoder: SigLIP2 so400m/14 at 384 px (google/siglip2-so400m-patch14-384, Apache-2.0) on the CPU,
//! in Rust, and the Workshop's projector after it (Mula's pictures).
//!
//! The math follows transformers' `SiglipVisionTransformer` (the model's config says `model_type: siglip`):
//! - preprocessing (`SiglipImageProcessor`, its preprocessor_config.json): resized to 384 x 384 (bilinear), x / 255,
//!   then (x - 0.5) / 0.5 per channel;
//! - a 14 x 14 convolution with stride 14 and a bias (27 x 27 = 729 patches, row-major), plus learned positions;
//! - 27 pre-norm blocks: `x + out(attn(ln1(x)))`, `x + fc2(gelu_tanh(fc1(ln2(x))))`, full attention, 16 heads;
//! - the post layer norm: `last_hidden_state`, [729, 1152], is what the projector reads (the pooling head is not used).
//!
//! The projector ([`Projector`], trained by the Workshop's `train --vision`): the 27 x 27 grid padded with zero rows to
//! a multiple of `pool` and each `pool x pool` square's rows put side by side (dy outer, dx inner, as
//! [`merge_patches`]), then `mm.2(gelu_erf(mm.1(x)))` to the text model's width. `pool` 2 gives 14 x 14 = 196 rows.
//!
//! Weights come from the Hugging Face folder (`model.safetensors`, `vision_model.*`) or from an mmproj GGUF with
//! `clip.vision.projector_type = drishti` (what `am2strata-workshop export-mmproj` writes; see [`GGUF_NAMES`]).
//! Every product is in f32 (an F16 GGUF's weights are widened once at load).

use crate::vision::{attention, gelu_erf, layer_norm, merge_patches, Linear};
use rayon::prelude::*;
use std::collections::HashMap;
use std::path::Path;

/// The projector type an mmproj GGUF of this encoder names.
pub const PROJECTOR_TYPE: &str = "drishti";

/// GGUF tensor names for the Hugging Face ones (per block `v.blk.N.` + the second part), llama.cpp's clip names.
pub const GGUF_NAMES: &[(&str, &str)] = &[
    ("layer_norm1", "ln1"), ("layer_norm2", "ln2"), ("self_attn.q_proj", "attn_q"), ("self_attn.k_proj", "attn_k"),
    ("self_attn.v_proj", "attn_v"), ("self_attn.out_proj", "attn_out"), ("mlp.fc1", "ffn_up"), ("mlp.fc2", "ffn_down"),
];

struct Block {
    ln1: (Vec<f32>, Vec<f32>),
    ln2: (Vec<f32>, Vec<f32>),
    q: Linear,
    k: Linear,
    v: Linear,
    out: Linear,
    fc1: Linear,
    fc2: Linear,
}

/// The trained projector: pooling and two layers.
pub struct Projector {
    pub pool: usize,
    pub mm1: Linear,
    pub mm2: Linear,
}

pub struct Siglip {
    pub image_size: usize,
    pub patch: usize,
    pub n_embd: usize,
    pub n_head: usize,
    eps: f32,
    mean: [f32; 3],
    std: [f32; 3],
    patch_embd: Linear,
    /// [grid * grid][n_embd]
    pos: Vec<f32>,
    blocks: Vec<Block>,
    post_ln: (Vec<f32>, Vec<f32>),
    pub projector: Option<Projector>,
}

/// transformers' `gelu_pytorch_tanh`.
pub fn gelu_tanh(v: &mut [f32]) {
    const C: f32 = 0.797_884_6; // sqrt(2 / pi)
    v.par_iter_mut().for_each(|x| {
        let u = *x;
        *x = 0.5 * u * (1.0 + (C * (u + 0.044_715 * u * u * u)).tanh());
    });
}

/// Pad a `grid x grid` map of `d`-wide rows with zero rows to a multiple of `pool` and merge each `pool x pool` square
/// (see the module's notes): [(g / pool)^2][d * pool^2], g the padded side.
pub fn pool_rows(x: &[f32], d: usize, grid: usize, pool: usize) -> Vec<f32> {
    if pool <= 1 {
        return x.to_vec();
    }
    let g = grid.div_ceil(pool) * pool;
    let mut padded = vec![0f32; g * g * d];
    for y in 0..grid {
        padded[y * g * d..(y * g + grid) * d].copy_from_slice(&x[y * grid * d..(y + 1) * grid * d]);
    }
    merge_patches(&padded, d, g, g, pool)
}

/// The rows a picture becomes: `(grid / pool, rounded up)^2`.
pub fn pooled_tokens(grid: usize, pool: usize) -> usize {
    let s = grid.div_ceil(pool.max(1));
    s * s
}

/// One weight read from a source: values as f32 and the shape outermost first (numpy order).
type Tensor = (Vec<f32>, Vec<usize>);

/// A Hugging Face safetensors file (or the shards an index names), memory-mapped.
struct SafeTensors {
    files: Vec<(memmap2::Mmap, usize, serde_json::Map<String, serde_json::Value>)>,
}

impl SafeTensors {
    fn open(dir: &Path) -> Result<SafeTensors, String> {
        let single = dir.join("model.safetensors");
        let paths: Vec<std::path::PathBuf> = if single.exists() {
            vec![single]
        } else {
            let idx = dir.join("model.safetensors.index.json");
            let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&idx).map_err(|e| format!("{}: {e}", idx.display()))?)
                .map_err(|e| format!("{}: {e}", idx.display()))?;
            let mut names: Vec<String> = v["weight_map"].as_object().ok_or("the index has no weight_map")?.values()
                .filter_map(|f| f.as_str().map(str::to_string)).collect();
            names.sort();
            names.dedup();
            names.into_iter().map(|n| dir.join(n)).collect()
        };
        let mut files = Vec::new();
        for p in paths {
            let f = std::fs::File::open(&p).map_err(|e| format!("{}: {e}", p.display()))?;
            let mm = unsafe { memmap2::Mmap::map(&f) }.map_err(|e| e.to_string())?;
            if mm.len() < 8 {
                return Err(format!("{}: not a safetensors file", p.display()));
            }
            let n = u64::from_le_bytes(mm[..8].try_into().unwrap()) as usize;
            let head: serde_json::Value = serde_json::from_slice(&mm[8..8 + n]).map_err(|e| format!("{}: {e}", p.display()))?;
            let head = head.as_object().cloned().ok_or("a safetensors header that is not an object")?;
            files.push((mm, 8 + n, head));
        }
        Ok(SafeTensors { files })
    }

    fn get(&self, name: &str) -> Result<Tensor, String> {
        for (mm, base, head) in &self.files {
            let Some(t) = head.get(name) else { continue };
            let shape: Vec<usize> = t["shape"].as_array().ok_or("no shape")?.iter().map(|d| d.as_u64().unwrap_or(0) as usize).collect();
            let off = t["data_offsets"].as_array().ok_or("no data_offsets")?;
            let (a, b) = (off[0].as_u64().unwrap_or(0) as usize + base, off[1].as_u64().unwrap_or(0) as usize + base);
            let raw = &mm[a..b];
            let vals: Vec<f32> = match t["dtype"].as_str().unwrap_or("") {
                "F32" => raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
                "F16" => raw.chunks_exact(2).map(|c| strata_pack::num::f16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect(),
                "BF16" => raw.chunks_exact(2).map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16)).collect(),
                d => return Err(format!("{name}: dtype {d} is not read here")),
            };
            if vals.len() != shape.iter().product::<usize>() {
                return Err(format!("{name}: {} values for shape {shape:?}", vals.len()));
            }
            return Ok((vals, shape));
        }
        Err(format!("tensor {name} is missing"))
    }
}

/// Where the weights come from: names are the Hugging Face ones without `vision_model.` (`embeddings.…`,
/// `encoder.layers.N.…`, `post_layernorm.…`) and the projector's `mm.1.…` / `mm.2.…`.
trait Source {
    fn get(&self, name: &str) -> Result<Tensor, String>;
    fn has(&self, name: &str) -> bool;
}

struct HfSource {
    st: SafeTensors,
    projector: Option<SafeTensors>,
}

impl Source for HfSource {
    fn get(&self, name: &str) -> Result<Tensor, String> {
        if name.starts_with("mm.") {
            return self.projector.as_ref().ok_or("no projector")?.get(name);
        }
        self.st.get(&format!("vision_model.{name}"))
    }
    fn has(&self, name: &str) -> bool {
        self.get(name).is_ok()
    }
}

struct GgufSource {
    g: strata_gguf::Gguf,
    mm: memmap2::Mmap,
    names: HashMap<String, usize>,
}

/// The GGUF name of a Hugging Face (prefix-less) tensor name.
pub fn gguf_name(name: &str) -> String {
    if name.starts_with("mm.") {
        return name.to_string();
    }
    if let Some(rest) = name.strip_prefix("encoder.layers.") {
        let (l, rest) = rest.split_once('.').unwrap_or((rest, ""));
        for (hf, gg) in GGUF_NAMES {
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

impl Source for GgufSource {
    fn get(&self, name: &str) -> Result<Tensor, String> {
        let gn = gguf_name(name);
        let &i = self.names.get(&gn).ok_or_else(|| format!("tensor {gn} is missing"))?;
        let t = &self.g.tensors[i];
        let n = t.expected_bytes().ok_or_else(|| format!("{gn}: unsupported type {}", t.type_name()))? as usize;
        let start = (self.g.data_start + t.offset) as usize;
        let mut out = vec![0f32; t.elements() as usize];
        strata_pack::quants::dequantize_into(&t.type_name(), &self.mm[start..start + n], &mut out)?;
        Ok((out, t.dims.iter().rev().map(|d| *d as usize).collect()))
    }
    fn has(&self, name: &str) -> bool {
        self.names.contains_key(&gguf_name(name))
    }
}

fn linear(src: &dyn Source, name: &str) -> Result<Linear, String> {
    let (w, shape) = src.get(&format!("{name}.weight"))?;
    if shape.len() != 2 {
        return Err(format!("{name}.weight: shape {shape:?}"));
    }
    let b = if src.has(&format!("{name}.bias")) { Some(src.get(&format!("{name}.bias"))?.0) } else { None };
    Ok(Linear::new(w, b, shape[1], shape[0], false))
}

fn norm(src: &dyn Source, name: &str) -> Result<(Vec<f32>, Vec<f32>), String> {
    Ok((src.get(&format!("{name}.weight"))?.0, src.get(&format!("{name}.bias"))?.0))
}

/// The encoder's settings as config.json (`vision_config`) and preprocessor_config.json give them.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Config {
    pub image_size: usize,
    pub patch: usize,
    pub n_embd: usize,
    pub n_head: usize,
    pub n_layer: usize,
    pub ffn: usize,
    pub eps: f32,
    pub mean: [f32; 3],
    pub std: [f32; 3],
}

impl Config {
    pub fn from_dir(dir: &Path) -> Result<Config, String> {
        let read = |n: &str| -> Result<serde_json::Value, String> {
            let p = dir.join(n);
            serde_json::from_str(&std::fs::read_to_string(&p).map_err(|e| format!("{}: {e}", p.display()))?).map_err(|e| format!("{}: {e}", p.display()))
        };
        let c = read("config.json")?;
        let v = if c["vision_config"].is_object() { &c["vision_config"] } else { &c };
        let u = |k: &str, d: usize| v[k].as_u64().map_or(d, |x| x as usize);
        let pre = read("preprocessor_config.json").unwrap_or(serde_json::Value::Null);
        let arr = |k: &str| -> [f32; 3] {
            match pre[k].as_array() {
                Some(a) if a.len() == 3 => [0, 1, 2].map(|i| a[i].as_f64().unwrap_or(0.5) as f32),
                _ => [0.5; 3],
            }
        };
        if let Some(act) = v["hidden_act"].as_str() {
            if act != "gelu_pytorch_tanh" {
                return Err(format!("hidden_act {act}: this encoder runs gelu_pytorch_tanh (SigLIP's)"));
            }
        }
        let image_size = pre["size"]["height"].as_u64().map_or(u("image_size", 384), |x| x as usize);
        Ok(Config {
            image_size, patch: u("patch_size", 14), n_embd: u("hidden_size", 1152), n_head: u("num_attention_heads", 16),
            n_layer: u("num_hidden_layers", 27), ffn: u("intermediate_size", 4304),
            eps: v["layer_norm_eps"].as_f64().unwrap_or(1e-6) as f32, mean: arr("image_mean"), std: arr("image_std"),
        })
    }

    pub fn grid(&self) -> usize {
        self.image_size / self.patch
    }
}

impl Siglip {
    fn build(src: &dyn Source, c: Config, pool: Option<usize>) -> Result<Siglip, String> {
        let (pw, pshape) = src.get("embeddings.patch_embedding.weight")?;
        if pshape != [c.n_embd, 3, c.patch, c.patch] {
            return Err(format!("the patch embedding has shape {pshape:?}, the config says [{}, 3, {}, {}]", c.n_embd, c.patch, c.patch));
        }
        let pb = src.get("embeddings.patch_embedding.bias")?.0;
        let patch_embd = Linear::new(pw, Some(pb), 3 * c.patch * c.patch, c.n_embd, false);
        let (pos, posshape) = src.get("embeddings.position_embedding.weight")?;
        let grid = c.grid();
        if posshape != [grid * grid, c.n_embd] {
            return Err(format!("the positions have shape {posshape:?}, a {grid} x {grid} grid of {} needs [{}, {}]", c.n_embd, grid * grid, c.n_embd));
        }
        let mut blocks = Vec::with_capacity(c.n_layer);
        for l in 0..c.n_layer {
            let p = |n: &str| format!("encoder.layers.{l}.{n}");
            blocks.push(Block {
                ln1: norm(src, &p("layer_norm1"))?, ln2: norm(src, &p("layer_norm2"))?,
                q: linear(src, &p("self_attn.q_proj"))?, k: linear(src, &p("self_attn.k_proj"))?, v: linear(src, &p("self_attn.v_proj"))?,
                out: linear(src, &p("self_attn.out_proj"))?, fc1: linear(src, &p("mlp.fc1"))?, fc2: linear(src, &p("mlp.fc2"))?,
            });
        }
        if src.has(&format!("encoder.layers.{}.layer_norm1.weight", c.n_layer)) {
            return Err(format!("the weights have more than the {} blocks the config names", c.n_layer));
        }
        let projector = match pool {
            Some(pool) => {
                let (mm1, mm2) = (linear(src, "mm.1")?, linear(src, "mm.2")?);
                if mm1.n_in() != c.n_embd * pool * pool || mm2.n_in() != mm1.n_out() {
                    return Err(format!("the projector takes {} values ({} after its first layer); pooling {pool} x {pool} of {}-wide rows gives {}",
                                       mm1.n_in(), mm2.n_in(), c.n_embd, c.n_embd * pool * pool));
                }
                Some(Projector { pool, mm1, mm2 })
            }
            None => None,
        };
        Ok(Siglip {
            image_size: c.image_size, patch: c.patch, n_embd: c.n_embd, n_head: c.n_head, eps: c.eps, mean: c.mean, std: c.std,
            patch_embd, pos, blocks, post_ln: norm(src, "post_layernorm")?, projector,
        })
    }

    /// From the Hugging Face folder; `projector`: a folder with `projector.safetensors` and `projector.json` (the
    /// Workshop's), or none for the features alone.
    pub fn load_hf(dir: &Path, projector: Option<&Path>) -> Result<Siglip, String> {
        let c = Config::from_dir(dir)?;
        let (proj, pool) = match projector {
            Some(p) => {
                let meta: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(p.join("projector.json")).map_err(|e| format!("{}: {e}", p.display()))?)
                    .map_err(|e| e.to_string())?;
                let pool = meta["pool"].as_u64().ok_or("projector.json has no pool")? as usize;
                let st = SafeTensors { files: SafeTensors::open_file(&p.join("projector.safetensors"))? };
                (Some(st), Some(pool))
            }
            None => (None, None),
        };
        Siglip::build(&HfSource { st: SafeTensors::open(dir)?, projector: proj }, c, pool)
    }

    /// From an mmproj GGUF (`projector_type drishti`).
    pub fn load_gguf(path: &Path) -> Result<Siglip, String> {
        let g = strata_gguf::Gguf::open(path).map_err(|e| e.to_string())?;
        let pt = g.str("clip.vision.projector_type").unwrap_or("");
        if pt != PROJECTOR_TYPE {
            return Err(format!("{}: projector type {pt:?}; this encoder reads {PROJECTOR_TYPE}", path.display()));
        }
        let u = |k: &str| g.u64(&format!("clip.vision.{k}")).map(|v| v as usize).ok_or_else(|| format!("clip.vision.{k} is missing"));
        let arr3 = |k: &str| -> [f32; 3] {
            match g.metadata.get(&format!("clip.vision.{k}")).and_then(|v| v.as_array()) {
                Some(a) if a.len() == 3 => [0, 1, 2].map(|i| a[i].as_f64().unwrap_or(0.5) as f32),
                _ => [0.5; 3],
            }
        };
        let c = Config {
            image_size: u("image_size")?, patch: u("patch_size")?, n_embd: u("embedding_length")?, n_head: u("attention.head_count")?,
            n_layer: u("block_count")?, ffn: u("feed_forward_length")?,
            eps: g.metadata.get("clip.vision.attention.layer_norm_epsilon").and_then(|v| v.as_f64()).unwrap_or(1e-6) as f32,
            mean: arr3("image_mean"), std: arr3("image_std"),
        };
        let pool = u("drishti.pool")?;
        let f = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let mm = unsafe { memmap2::Mmap::map(&f) }.map_err(|e| e.to_string())?;
        let names = g.tensors.iter().enumerate().map(|(i, t)| (t.name.clone(), i)).collect();
        Siglip::build(&GgufSource { g, mm, names }, c, Some(pool))
    }

    pub fn grid(&self) -> usize {
        self.image_size / self.patch
    }

    /// The width of what [`encode`](Self::encode) gives: the projector's output, or the features'.
    pub fn out_dim(&self) -> usize {
        self.projector.as_ref().map_or(self.n_embd, |p| p.mm2.n_out())
    }

    /// The rows one picture becomes.
    pub fn n_tokens(&self) -> usize {
        match &self.projector {
            Some(p) => pooled_tokens(self.grid(), p.pool),
            None => self.grid() * self.grid(),
        }
    }

    /// RGB8 pixels -> [size][size][3] normalised floats: a bilinear resize to the encoder's size (the image crate's
    /// triangle filter, which widens its support when shrinking, as PIL's BILINEAR does), x / 255, (x - mean) / std.
    pub fn preprocess(&self, rgb: &[u8], width: usize, height: usize) -> Vec<f32> {
        let s = self.image_size;
        let resized;
        let px = if (width, height) == (s, s) {
            rgb
        } else {
            let img = image::RgbImage::from_raw(width as u32, height as u32, rgb.to_vec()).expect("rgb buffer");
            resized = image::imageops::resize(&img, s as u32, s as u32, image::imageops::FilterType::Triangle).into_raw();
            &resized[..]
        };
        px.iter().enumerate().map(|(i, v)| (*v as f32 / 255.0 - self.mean[i % 3]) / self.std[i % 3]).collect()
    }

    /// Preprocessed pixels ([size][size][3]) -> the features, `last_hidden_state`: [grid^2][n_embd].
    pub fn features(&self, pixels: &[f32]) -> Vec<f32> {
        let (ps, d, size) = (self.patch, self.n_embd, self.image_size);
        assert_eq!(pixels.len(), size * size * 3, "a {size} x {size} RGB picture");
        let g = self.grid();
        let n = g * g;
        // im2col: each patch's values, channel, then row, then column (the convolution weight's order)
        let k = 3 * ps * ps;
        let mut cols = vec![0f32; n * k];
        cols.par_chunks_mut(k).enumerate().for_each(|(p, o)| {
            let (px, py) = (p % g, p / g);
            for c in 0..3 {
                for ky in 0..ps {
                    for kx in 0..ps {
                        o[(c * ps + ky) * ps + kx] = pixels[((py * ps + ky) * size + px * ps + kx) * 3 + c];
                    }
                }
            }
        });
        let mut x = self.patch_embd.forward(&cols, n, true);
        x.par_iter_mut().zip(self.pos.par_iter()).for_each(|(a, b)| *a += b);
        let hd = d / self.n_head;
        for blk in &self.blocks {
            let h = layer_norm(&x, d, &blk.ln1.0, &blk.ln1.1, self.eps);
            let (q, kk, v) = (blk.q.forward(&h, n, true), blk.k.forward(&h, n, true), blk.v.forward(&h, n, true));
            let att = attention(&q, &kk, &v, n, self.n_head, hd);
            let o = blk.out.forward(&att, n, true);
            x.par_iter_mut().zip(o.par_iter()).for_each(|(a, b)| *a += b);
            let h = layer_norm(&x, d, &blk.ln2.0, &blk.ln2.1, self.eps);
            let mut u = blk.fc1.forward(&h, n, true);
            gelu_tanh(&mut u);
            let f = blk.fc2.forward(&u, n, true);
            x.par_iter_mut().zip(f.par_iter()).for_each(|(a, b)| *a += b);
        }
        layer_norm(&x, d, &self.post_ln.0, &self.post_ln.1, self.eps)
    }

    /// Features -> the text model's rows (the projector), or the features unchanged without one.
    pub fn project(&self, features: &[f32]) -> Vec<f32> {
        let Some(p) = &self.projector else { return features.to_vec() };
        let pooled = pool_rows(features, self.n_embd, self.grid(), p.pool);
        let n = pooled.len() / p.mm1.n_in();
        let mut y = p.mm1.forward(&pooled, n, true);
        gelu_erf(&mut y);
        p.mm2.forward(&y, n, true)
    }

    /// Decode an image file and encode it: (rows, how many).
    pub fn encode_file(&self, path: &Path) -> Result<(Vec<f32>, usize), String> {
        let img = image::ImageReader::open(path).map_err(|e| e.to_string())?.with_guessed_format().map_err(|e| e.to_string())?
            .decode().map_err(|e| format!("the image could not be decoded ({e})"))?;
        let rgb = img.to_rgb8();
        let px = self.preprocess(rgb.as_raw(), rgb.width() as usize, rgb.height() as usize);
        Ok((self.project(&self.features(&px)), self.n_tokens()))
    }
}

impl SafeTensors {
    fn open_file(p: &Path) -> Result<Vec<(memmap2::Mmap, usize, serde_json::Map<String, serde_json::Value>)>, String> {
        let f = std::fs::File::open(p).map_err(|e| format!("{}: {e}", p.display()))?;
        let mm = unsafe { memmap2::Mmap::map(&f) }.map_err(|e| e.to_string())?;
        let n = u64::from_le_bytes(mm.get(..8).ok_or("a short file")?.try_into().unwrap()) as usize;
        let head: serde_json::Value = serde_json::from_slice(&mm[8..8 + n]).map_err(|e| format!("{}: {e}", p.display()))?;
        let head = head.as_object().cloned().ok_or("a safetensors header that is not an object")?;
        Ok(vec![(mm, 8 + n, head)])
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;

    /// A tiny SigLIP-shaped folder: random weights at O(1) activations, a 4 x 4 grid of 8 x 8 patches (32 px), 2
    /// blocks of width 16 and 2 heads; and, with `proj_out`, a projector at pooling `pool`.
    pub fn write_tiny(dir: &Path, proj_out: Option<(usize, usize)>) -> Config {
        let c = Config { image_size: 32, patch: 8, n_embd: 16, n_head: 2, n_layer: 2, ffn: 24, eps: 1e-6, mean: [0.5; 3], std: [0.5; 3] };
        std::fs::create_dir_all(dir).unwrap();
        let mut state = 0x51_6C_1Bu64;
        let mut rnd = |n: usize, scale: f32| -> Vec<f32> {
            (0..n).map(|_| {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((state >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * scale
            }).collect()
        };
        let mut t: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
        let (d, f, p) = (c.n_embd, c.ffn, c.patch);
        t.push(("vision_model.embeddings.patch_embedding.weight".into(), vec![d, 3, p, p], rnd(d * 3 * p * p, 1.0 / (3.0 * (p * p) as f32).sqrt())));
        t.push(("vision_model.embeddings.patch_embedding.bias".into(), vec![d], rnd(d, 0.1)));
        t.push(("vision_model.embeddings.position_embedding.weight".into(), vec![16, d], rnd(16 * d, 0.5)));
        for l in 0..c.n_layer {
            let n = |s: &str| format!("vision_model.encoder.layers.{l}.{s}");
            for ln in ["layer_norm1", "layer_norm2"] {
                t.push((n(&format!("{ln}.weight")), vec![d], rnd(d, 0.2).iter().map(|v| 1.0 + v).collect()));
                t.push((n(&format!("{ln}.bias")), vec![d], rnd(d, 0.1)));
            }
            for m in ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.out_proj"] {
                t.push((n(&format!("{m}.weight")), vec![d, d], rnd(d * d, 1.0 / (d as f32).sqrt())));
                t.push((n(&format!("{m}.bias")), vec![d], rnd(d, 0.1)));
            }
            t.push((n("mlp.fc1.weight"), vec![f, d], rnd(f * d, 1.0 / (d as f32).sqrt())));
            t.push((n("mlp.fc1.bias"), vec![f], rnd(f, 0.1)));
            t.push((n("mlp.fc2.weight"), vec![d, f], rnd(d * f, 1.0 / (f as f32).sqrt())));
            t.push((n("mlp.fc2.bias"), vec![d], rnd(d, 0.1)));
        }
        t.push(("vision_model.post_layernorm.weight".into(), vec![d], vec![1.0; d]));
        t.push(("vision_model.post_layernorm.bias".into(), vec![d], vec![0.0; d]));
        write_st(&dir.join("model.safetensors"), &t);
        std::fs::write(dir.join("config.json"), serde_json::json!({"model_type": "siglip", "vision_config": {
            "hidden_size": d, "image_size": 32, "intermediate_size": f, "num_attention_heads": 2, "num_hidden_layers": 2, "patch_size": 8}}).to_string()).unwrap();
        std::fs::write(dir.join("preprocessor_config.json"), serde_json::json!({"image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5],
            "size": {"height": 32, "width": 32}}).to_string()).unwrap();
        if let Some((pool, out)) = proj_out {
            let pd = dir.join("projector");
            std::fs::create_dir_all(&pd).unwrap();
            let (i, m) = (d * pool * pool, out);
            write_st(&pd.join("projector.safetensors"), &[
                ("mm.1.weight".into(), vec![m, i], rnd(m * i, 1.0 / (i as f32).sqrt())), ("mm.1.bias".into(), vec![m], rnd(m, 0.1)),
                ("mm.2.weight".into(), vec![out, m], rnd(out * m, 1.0 / (m as f32).sqrt())), ("mm.2.bias".into(), vec![out], rnd(out, 0.1)),
            ]);
            std::fs::write(pd.join("projector.json"), serde_json::json!({"pool": pool}).to_string()).unwrap();
        }
        c
    }

    pub fn write_st(path: &Path, t: &[(String, Vec<usize>, Vec<f32>)]) {
        let mut head = serde_json::Map::new();
        let mut off = 0usize;
        for (n, s, v) in t {
            head.insert(n.clone(), serde_json::json!({"dtype": "F32", "shape": s, "data_offsets": [off, off + v.len() * 4]}));
            off += v.len() * 4;
        }
        let h = serde_json::Value::Object(head).to_string();
        let mut b = (h.len() as u64).to_le_bytes().to_vec();
        b.extend(h.as_bytes());
        for (_, _, v) in t {
            b.extend(v.iter().flat_map(|x| x.to_le_bytes()));
        }
        std::fs::write(path, b).unwrap();
    }

    fn tmp(tag: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!("am2-siglip-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        d
    }

    fn picture(c: &Config) -> Vec<f32> {
        (0..c.image_size * c.image_size * 3).map(|i| ((i * 37 % 101) as f32 / 50.0) - 1.0).collect()
    }

    /// A plain, slow SigLIP block by block (no rayon, no matrixmultiply, f64 sums): the reference the fast path is
    /// checked against.
    fn reference(e: &Siglip, px: &[f32]) -> Vec<f32> {
        let (d, g, ps, s) = (e.n_embd, e.grid(), e.patch, e.image_size);
        let n = g * g;
        let lin = |l: &Linear, x: &[f32]| -> Vec<f32> {
            let (i, o) = (l.n_in(), l.n_out());
            let w = l.weights();
            (0..x.len() / i).flat_map(|t| (0..o).map(move |r| (0..i).map(|c| w[r * i + c] as f64 * x[t * i + c] as f64).sum::<f64>() as f32
                + l.bias().map_or(0.0, |b| b[r]))).collect()
        };
        let ln = |x: &[f32], w: &[f32], b: &[f32]| -> Vec<f32> {
            x.chunks(d).flat_map(|r| {
                let m = r.iter().map(|v| *v as f64).sum::<f64>() / d as f64;
                let var = r.iter().map(|v| (*v as f64 - m).powi(2)).sum::<f64>() / d as f64;
                r.iter().zip(w).zip(b).map(move |((v, w), b)| (((*v as f64 - m) / (var + 1e-6).sqrt()) as f32) * w + b).collect::<Vec<_>>()
            }).collect()
        };
        let mut cols = Vec::new();
        for p in 0..n {
            let (px_, py) = (p % g, p / g);
            for c in 0..3 { for ky in 0..ps { for kx in 0..ps { cols.push(px[((py * ps + ky) * s + px_ * ps + kx) * 3 + c]); } } }
        }
        let mut x: Vec<f32> = lin(&e.patch_embd, &cols).iter().zip(&e.pos).map(|(a, b)| a + b).collect();
        let (nh, hd) = (e.n_head, d / e.n_head);
        for b in &e.blocks {
            let h = ln(&x, &b.ln1.0, &b.ln1.1);
            let (q, k, v) = (lin(&b.q, &h), lin(&b.k, &h), lin(&b.v, &h));
            let mut att = vec![0f32; n * d];
            for hh in 0..nh {
                for i in 0..n {
                    let sc: Vec<f64> = (0..n).map(|j| (0..hd).map(|c| q[i * d + hh * hd + c] as f64 * k[j * d + hh * hd + c] as f64).sum::<f64>() / (hd as f64).sqrt()).collect();
                    let mx = sc.iter().cloned().fold(f64::MIN, f64::max);
                    let ex: Vec<f64> = sc.iter().map(|v| (v - mx).exp()).collect();
                    let sum: f64 = ex.iter().sum();
                    for c in 0..hd {
                        att[i * d + hh * hd + c] = (0..n).map(|j| ex[j] / sum * v[j * d + hh * hd + c] as f64).sum::<f64>() as f32;
                    }
                }
            }
            x = x.iter().zip(lin(&b.out, &att)).map(|(a, b)| a + b).collect();
            let h = ln(&x, &b.ln2.0, &b.ln2.1);
            let mut u = lin(&b.fc1, &h);
            u.iter_mut().for_each(|v| { let t = *v as f64; *v = (0.5 * t * (1.0 + ((2.0 / std::f64::consts::PI).sqrt() * (t + 0.044715 * t * t * t)).tanh())) as f32; });
            x = x.iter().zip(lin(&b.fc2, &u)).map(|(a, b)| a + b).collect();
        }
        ln(&x, &e.post_ln.0, &e.post_ln.1)
    }

    /// The features are [grid^2, width], deterministic, and equal the plain reference.
    #[test]
    fn tiny_features_match_the_reference_and_repeat() {
        let dir = tmp("feat");
        let c = write_tiny(&dir, None);
        let e = Siglip::load_hf(&dir, None).unwrap();
        assert_eq!((e.grid(), e.n_tokens(), e.out_dim()), (4, 16, 16));
        let px = picture(&c);
        let a = e.features(&px);
        assert_eq!(a.len(), 16 * 16);
        assert_eq!(a, e.features(&px), "the same bits twice");
        let r = reference(&e, &px);
        let diff = a.iter().zip(&r).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
        assert!(diff < 1e-4, "max abs diff {diff}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Pooling 2 x 2 over an odd grid pads with zero rows: 3 x 3 -> 2 x 2 squares, dy outer and dx inner.
    #[test]
    fn pooling_pads_an_odd_grid() {
        let x: Vec<f32> = (1..=9).map(|i| i as f32).collect();
        let p = pool_rows(&x, 1, 3, 2);
        assert_eq!(p, vec![1.0, 2.0, 4.0, 5.0, 3.0, 0.0, 6.0, 0.0, 7.0, 8.0, 0.0, 0.0, 9.0, 0.0, 0.0, 0.0]);
        assert_eq!(pooled_tokens(27, 2), 196);
        assert_eq!(pooled_tokens(27, 3), 81);
        assert_eq!(pooled_tokens(27, 1), 729);
    }

    /// The projector: pooled rows through mm.1, GELU (erf), mm.2, checked against a plain computation.
    #[test]
    fn projector_rows() {
        let dir = tmp("proj");
        let c = write_tiny(&dir, Some((2, 12)));
        let e = Siglip::load_hf(&dir, Some(&dir.join("projector"))).unwrap();
        assert_eq!((e.n_tokens(), e.out_dim()), (4, 12));
        let feats = e.features(&picture(&c));
        let rows = e.project(&feats);
        assert_eq!(rows.len(), 4 * 12);
        let p = e.projector.as_ref().unwrap();
        let pooled = pool_rows(&feats, 16, 4, 2);
        for t in 0..4 {
            let x = &pooled[t * 64..(t + 1) * 64];
            let h: Vec<f64> = (0..12).map(|r| {
                let v = (0..64).map(|i| p.mm1.weights()[r * 64 + i] as f64 * x[i] as f64).sum::<f64>() + p.mm1.bias().unwrap()[r] as f64;
                0.5 * v * (1.0 + libm::erf(v / std::f64::consts::SQRT_2))
            }).collect();
            for r in 0..12 {
                let want = (0..12).map(|i| p.mm2.weights()[r * 12 + i] as f64 * h[i]).sum::<f64>() + p.mm2.bias().unwrap()[r] as f64;
                assert!((rows[t * 12 + r] as f64 - want).abs() < 1e-4, "row {t} {r}: {} vs {want}", rows[t * 12 + r]);
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The 32 x 32 picture keeps its pixels: only the normalisation; another size is resized to 32 x 32.
    #[test]
    fn preprocess_normalises_and_resizes() {
        let dir = tmp("pre");
        write_tiny(&dir, None);
        let e = Siglip::load_hf(&dir, None).unwrap();
        let rgb: Vec<u8> = (0..32 * 32 * 3).map(|i| (i % 256) as u8).collect();
        let px = e.preprocess(&rgb, 32, 32);
        assert_eq!(px[0], -1.0);
        assert_eq!(px[255], 1.0);
        assert!((px[128] - (128.0 / 255.0 - 0.5) / 0.5).abs() < 1e-7);
        let big = vec![255u8; 70 * 50 * 3];
        let px = e.preprocess(&big, 70, 50);
        assert_eq!(px.len(), 32 * 32 * 3);
        assert!(px.iter().all(|v| (*v - 1.0).abs() < 1e-6));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The real encoder, when its folder is on this machine (AM2_SIGLIP_DIR): shape, determinism, and, with
    /// AM2_SIGLIP_ORACLE=<dir> holding `pixels.f32` (the preprocessed picture) and `features.f32` (a reference's
    /// last_hidden_state), the max abs diff against it.
    #[test]
    #[ignore]
    fn real_siglip2() {
        let Ok(dir) = std::env::var("AM2_SIGLIP_DIR") else { return };
        let t0 = std::time::Instant::now();
        let e = Siglip::load_hf(Path::new(&dir), None).unwrap();
        eprintln!("loaded in {} ms: grid {}, width {}", t0.elapsed().as_millis(), e.grid(), e.n_embd);
        let read = |p: &Path| -> Vec<f32> { std::fs::read(p).unwrap().chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect() };
        let (px, want) = match std::env::var("AM2_SIGLIP_ORACLE") {
            Ok(o) => (read(&Path::new(&o).join("pixels.f32")), Some(read(&Path::new(&o).join("features.f32")))),
            Err(_) => ((0..384 * 384 * 3).map(|i| ((i * 37 % 101) as f32 / 50.0) - 1.0).collect(), None),
        };
        let t1 = std::time::Instant::now();
        let a = e.features(&px);
        eprintln!("encoded in {} ms", t1.elapsed().as_millis());
        assert_eq!(a.len(), 729 * 1152);
        assert_eq!(a, e.features(&px), "deterministic");
        if let Some(w) = want {
            let diff = a.iter().zip(&w).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
            let mean = a.iter().zip(&w).map(|(x, y)| (x - y).abs() as f64).sum::<f64>() / a.len() as f64;
            let scale = w.iter().map(|v| v.abs()).fold(0f32, f32::max);
            eprintln!("against the reference: max abs diff {diff:.3e}, mean abs diff {mean:.3e} (largest value {scale:.2})");
            assert!(diff < 2e-2, "max abs diff {diff}");
            // and the whole path from the file (AM2_SIGLIP_PICTURE: the picture the oracle resized with PIL)
            if let Ok(pic) = std::env::var("AM2_SIGLIP_PICTURE") {
                let img = image::open(&pic).unwrap().to_rgb8();
                let ours = e.preprocess(img.as_raw(), img.width() as usize, img.height() as usize);
                let pd = ours.iter().zip(&px).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
                let pm = ours.iter().zip(&px).map(|(x, y)| (x - y).abs() as f64).sum::<f64>() / px.len() as f64;
                let f = e.features(&ours);
                let worst = f.chunks(1152).zip(w.chunks(1152)).map(|(a, b)| {
                    let dot: f64 = a.iter().zip(b).map(|(p, q)| *p as f64 * *q as f64).sum();
                    dot / (a.iter().map(|p| (*p as f64).powi(2)).sum::<f64>().sqrt() * b.iter().map(|q| (*q as f64).powi(2)).sum::<f64>().sqrt())
                }).fold(1f64, f64::min);
                eprintln!("preprocessing against PIL's: max abs {pd:.3e}, mean abs {pm:.3e} (one level is {:.3e}); end to end worst row cosine {worst:.5}", 2.0 / 255.0);
            }
        }
    }
}
