//! Drishti: pictures for Mula. The image encoder (SigLIP2 so400m/14 at 384, Apache-2.0) stays frozen and runs in the
//! Rust engine's `am2strata-vision --siglip` (one implementation, the one inference uses); the Workshop trains the
//! **projector** that maps its features to the text model's embedding rows, with the text model frozen (or its
//! LoRA trained along, `--train-lora`).
//!
//! **Data.** Chat JSONL rows with a list of pictures beside the messages:
//! `{"messages": [{"role": "user", "content": "<image>\nWhat does the sign say?"}, {"role": "assistant", ...}],
//!   "images": ["pics/sign.png"]}` — paths relative to the JSONL file's folder; each [`IMAGE_MARKER`] in a user
//! message is the place of the next picture (none: all of them at the start of the first user message). A picture
//! becomes `<|vision_start|>`, [`EncoderInfo::rows`] image-pad tokens and `<|vision_end|>`
//! ([`crate::chatdata::ChatTokenizer::encode_with_images`]); rows without `images` are plain text conversations.
//!
//! **Features.** Each picture's features (`last_hidden_state`, [729, 1152] f32) are computed once and kept in a
//! [`FeatureCache`] keyed by the picture's bytes, the encoder's files and the entry's [`FeatureLayout`]: by default
//! after the fixed pooling (pool 2: [196, 4608], zero padding included) in f16, 1.8 MB a picture (the first format,
//! raw f32 before the pooling, was 3.4 MB). The pooling is a fixed rearrangement before the projector's first
//! (learned) layer, so caching after it changes nothing the training sees beyond the f16 rounding; it is a
//! space-to-depth (the squares' rows side by side), not an average, so it keeps every value and the entry is about as
//! large as the pre-pool one: `--feature-prepool` keeps the grid as it comes instead (1.7 MB in f16, usable by a
//! projector of any pool). A run computes the missing entries before it starts (`am2strata-workshop drishti-encode`
//! fills them ahead), and reads them back to f32 per pass.
//!
//! **Projector.** [`Projector`]: the features' 27 x 27 grid padded with zero rows to a multiple of `pool` and each
//! `pool x pool` square's rows side by side ([`pool_rows`], dy outer and dx inner), then
//! `mm.2(gelu_erf(mm.1(x)))`. Pool 2 (the default) gives 196 rows a picture, 3 gives 81, 1 all 729. In a pass the
//! projected rows replace the embeddings of the image-pad tokens in order, so a packed sequence's pictures keep the
//! positions their conversations give them (each from 0), and the gradient reaches the projector through every block
//! (the run starts its trained part at block 0; the activation cache and LISA are off).
//!
//! **Output.** `<out>/projector/` (`projector.safetensors`: `mm.1.weight` `[mid, in]`, `mm.1.bias`, `mm.2.weight`
//! `[out, mid]`, `mm.2.bias`; `projector.json`: pool, widths, the encoder and the picture tokens), beside the adapter
//! when the LoRA trained too. `am2strata-workshop export-mmproj` writes the encoder and the projector as one mmproj
//! GGUF (`clip.vision.projector_type drishti`) for the engine and a Kosha pack ([`crate::export_mmproj`]).

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use anyhow::{anyhow, bail, Context as _, Result};
use candle_core::{DType, Device, Tensor, Var};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

/// Where a picture goes in a message.
pub const IMAGE_MARKER: &str = "<image>";
/// The mmproj GGUF's `clip.vision.projector_type` (the engine's reader checks it).
pub const PROJECTOR_TYPE: &str = "drishti";
pub const DEFAULT_POOL: usize = 2;
pub const PROJECTOR_DIR: &str = "projector";
pub const PROJECTOR_FILE: &str = "projector.safetensors";
pub const PROJECTOR_CONFIG: &str = "projector.json";
/// The encoder program (the Rust engine's crate builds it).
pub const VISION_EXE: &str = "am2strata-vision";
/// The picture tokens (Qwen-VL's, in Qwen3's vocabulary too).
pub const START_TOKEN: &str = "<|vision_start|>";
pub const PAD_TOKEN: &str = "<|image_pad|>";
pub const END_TOKEN: &str = "<|vision_end|>";

/// Where the projector starts from.
#[derive(Debug, Clone, PartialEq)]
pub enum ProjectorInit {
    /// fresh, seeded by the run's seed
    New,
    /// a projector folder (`projector.safetensors` + `projector.json`) to train further
    Dir(PathBuf),
}

/// A run's picture settings (`train --vision`).
#[derive(Debug, Clone, PartialEq)]
pub struct VisionSettings {
    /// the encoder's Hugging Face folder (config.json, preprocessor_config.json, model.safetensors)
    pub encoder: PathBuf,
    pub projector: ProjectorInit,
    /// k x k pooling of the encoder's grid (a new projector; one from a folder keeps its own)
    pub pool: usize,
    /// the projector's inner width (a new one; default the text model's hidden size)
    pub mid: Option<usize>,
    /// a trained LoRA adapter to put on the text model first (the upcycled Mula's experts live in it)
    pub adapter: Option<PathBuf>,
    /// train the LoRA too (the adapter's, or a fresh one by the run's LoRA settings); otherwise the text model is frozen
    pub train_lora: bool,
    /// the feature cache's root (default `~/.cache/prastara/drishti-features`)
    pub feature_cache: Option<PathBuf>,
    /// the encoder program (default: AM2STRATA_VISION_EXE, beside this program, or on the PATH)
    pub encoder_exe: Option<PathBuf>,
    /// the encoder's threads (0: its default)
    pub encoder_threads: usize,
    /// how the feature cache stores values (f16 by default; read back to f32)
    pub feature_dtype: FeatureDtype,
    /// cache the encoder's grid before the pooling (pool 1) instead of after it
    pub feature_prepool: bool,
}

impl VisionSettings {
    pub fn new(encoder: impl Into<PathBuf>) -> Self {
        VisionSettings { encoder: encoder.into(), projector: ProjectorInit::New, pool: DEFAULT_POOL, mid: None, adapter: None, train_lora: false,
                         feature_cache: None, encoder_exe: None, encoder_threads: 0, feature_dtype: FeatureDtype::F16, feature_prepool: false }
    }
}

/// The encoder's geometry, from its folder.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EncoderInfo {
    pub image_size: usize,
    pub patch: usize,
    /// patches a side: image_size / patch (the convolution drops what is left over)
    pub grid: usize,
    /// a feature row's width
    pub width: usize,
}

impl EncoderInfo {
    pub fn from_dir(dir: &Path) -> Result<Self> {
        let read = |n: &str| -> Result<Value> {
            let p = dir.join(n);
            Ok(serde_json::from_str(&std::fs::read_to_string(&p).with_context(|| format!("the encoder: {}", p.display()))?)?)
        };
        let c = read("config.json")?;
        let v = if c["vision_config"].is_object() { &c["vision_config"] } else { &c };
        let u = |k: &str, d: u64| v[k].as_u64().unwrap_or(d) as usize;
        let pre = read("preprocessor_config.json").unwrap_or(Value::Null);
        let image_size = pre["size"]["height"].as_u64().map_or(u("image_size", 384), |x| x as usize);
        let patch = u("patch_size", 14);
        if patch == 0 || image_size < patch {
            bail!("the encoder's image size {image_size} and patch {patch} make no grid");
        }
        Ok(EncoderInfo { image_size, patch, grid: image_size / patch, width: u("hidden_size", 1152) })
    }

    /// Feature values a picture has: grid^2 rows of `width`.
    pub fn feature_len(&self) -> usize {
        self.grid * self.grid * self.width
    }

    /// The rows a picture becomes with `pool`.
    pub fn rows(&self, pool: usize) -> usize {
        let s = self.grid.div_ceil(pool.max(1));
        s * s
    }

    /// The projector's input width with `pool`.
    pub fn pooled_width(&self, pool: usize) -> usize {
        self.width * pool.max(1) * pool.max(1)
    }
}

/// The picture tokens' ids.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImageTokens {
    pub start: Option<u32>,
    pub pad: u32,
    pub end: Option<u32>,
}

impl ImageTokens {
    pub fn of(tok: &crate::chatdata::ChatTokenizer) -> Result<Self> {
        let pad = tok.token_id(PAD_TOKEN).ok_or_else(|| anyhow!("the tokenizer has no {PAD_TOKEN}: a picture has no token to stand in"))?;
        Ok(ImageTokens { start: tok.token_id(START_TOKEN), pad, end: tok.token_id(END_TOKEN) })
    }

    pub fn to_json(&self) -> Value {
        json!({"start": self.start, "pad": self.pad, "end": self.end, "names": [START_TOKEN, PAD_TOKEN, END_TOKEN]})
    }
}

/// `grid x grid` rows of `d` padded with zero rows to a multiple of `pool`, each `pool x pool` square's rows side by
/// side (dy outer, dx inner): [(g / pool)^2][d * pool^2]. The engine's `siglip::pool_rows` is the same rearrangement.
pub fn pool_rows(x: &[f32], d: usize, grid: usize, pool: usize) -> Vec<f32> {
    let pool = pool.max(1);
    if pool == 1 {
        return x.to_vec();
    }
    let g = grid.div_ceil(pool) * pool;
    let s = g / pool;
    let mut out = vec![0f32; s * s * d * pool * pool];
    for yb in 0..s {
        for xb in 0..s {
            let o = &mut out[(yb * s + xb) * d * pool * pool..][..d * pool * pool];
            for dy in 0..pool {
                for dx in 0..pool {
                    let (y, xx) = (yb * pool + dy, xb * pool + dx);
                    if y < grid && xx < grid {
                        o[(dy * pool + dx) * d..][..d].copy_from_slice(&x[(y * grid + xx) * d..][..d]);
                    }
                }
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------------------------------------------------
// the projector
// ---------------------------------------------------------------------------------------------------------------------

/// Two layers with GELU (erf) between them, f32, on one device.
pub struct Projector {
    pub pool: usize,
    pub in_dim: usize,
    pub mid: usize,
    pub out_dim: usize,
    pub w1: Var,
    pub b1: Var,
    pub w2: Var,
    pub b2: Var,
}

fn uniform(seed: u64, n: usize, bound: f32) -> Vec<f32> {
    let mut state = seed;
    (0..n).map(|_| {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        ((z >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * bound
    }).collect()
}

impl Projector {
    /// Fresh: the weights uniform in ±1/sqrt(fan-in) (torch's nn.Linear bound), seeded; the biases zero.
    pub fn new(in_dim: usize, mid: usize, out_dim: usize, pool: usize, seed: u64, dev: &Device) -> Result<Self> {
        let w1 = Tensor::from_vec(uniform(seed ^ 0xD415_7101, mid * in_dim, 1.0 / (in_dim as f32).sqrt()), (mid, in_dim), dev)?;
        let w2 = Tensor::from_vec(uniform(seed ^ 0xD415_7102, out_dim * mid, 1.0 / (mid as f32).sqrt()), (out_dim, mid), dev)?;
        Ok(Projector { pool, in_dim, mid, out_dim, w1: Var::from_tensor(&w1)?, b1: Var::zeros(mid, DType::F32, dev)?, w2: Var::from_tensor(&w2)?,
                       b2: Var::zeros(out_dim, DType::F32, dev)? })
    }

    /// From a projector folder.
    pub fn load(dir: &Path, dev: &Device) -> Result<Self> {
        let meta = read_config(dir)?;
        let pool = meta["pool"].as_u64().ok_or_else(|| anyhow!("{}: no pool", dir.join(PROJECTOR_CONFIG).display()))? as usize;
        let t = candle_core::safetensors::load(dir.join(PROJECTOR_FILE), &Device::Cpu).with_context(|| format!("{}", dir.join(PROJECTOR_FILE).display()))?;
        let get = |n: &str| -> Result<Var> {
            Ok(Var::from_tensor(&t.get(n).ok_or_else(|| anyhow!("{}: no {n}", dir.display()))?.to_dtype(DType::F32)?.to_device(dev)?)?)
        };
        let (w1, b1, w2, b2) = (get("mm.1.weight")?, get("mm.1.bias")?, get("mm.2.weight")?, get("mm.2.bias")?);
        let (mid, in_dim) = w1.as_tensor().dims2()?;
        let (out_dim, mid2) = w2.as_tensor().dims2()?;
        if mid2 != mid || b1.as_tensor().dims() != [mid] || b2.as_tensor().dims() != [out_dim] {
            bail!("{}: the projector's shapes do not fit together", dir.display());
        }
        Ok(Projector { pool, in_dim, mid, out_dim, w1, b1, w2, b2 })
    }

    /// `[n, in]` -> `[n, out]`.
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let h = x.matmul(&self.w1.as_tensor().t()?)?.broadcast_add(self.b1.as_tensor())?.gelu_erf()?;
        Ok(h.matmul(&self.w2.as_tensor().t()?)?.broadcast_add(self.b2.as_tensor())?)
    }

    /// The trained variables under their names in a checkpoint (`projector.mm.1.weight`, …).
    pub fn vars(&self) -> Vec<(String, Var)> {
        [("mm.1.weight", &self.w1), ("mm.1.bias", &self.b1), ("mm.2.weight", &self.w2), ("mm.2.bias", &self.b2)]
            .into_iter().map(|(n, v)| (format!("projector.{n}"), v.clone())).collect()
    }

    pub fn params(&self) -> u64 {
        (self.mid * self.in_dim + self.mid + self.out_dim * self.mid + self.out_dim) as u64
    }

    /// The file's tensors (on the host).
    pub fn tensors(&self) -> Result<HashMap<String, Tensor>> {
        let mut m = HashMap::new();
        for (n, v) in self.vars() {
            m.insert(n.trim_start_matches("projector.").to_string(), v.as_tensor().detach().to_device(&Device::Cpu)?);
        }
        Ok(m)
    }

    /// Write `projector.safetensors` and `projector.json` (the widths and pool, plus `extra`'s keys) into `dir`.
    pub fn save(&self, dir: &Path, extra: &Value) -> Result<()> {
        std::fs::create_dir_all(dir)?;
        candle_core::safetensors::save(&self.tensors()?, dir.join(PROJECTOR_FILE))?;
        let mut meta = json!({"format": "drishti-projector", "version": 1, "pool": self.pool, "in_dim": self.in_dim, "mid": self.mid,
                              "out_dim": self.out_dim, "act": "gelu_erf"});
        if let (Some(m), Some(e)) = (meta.as_object_mut(), extra.as_object()) {
            for (k, v) in e {
                m.insert(k.clone(), v.clone());
            }
        }
        std::fs::write(dir.join(PROJECTOR_CONFIG), serde_json::to_string_pretty(&meta)?)?;
        Ok(())
    }
}

pub fn read_config(dir: &Path) -> Result<Value> {
    let p = dir.join(PROJECTOR_CONFIG);
    Ok(serde_json::from_str(&std::fs::read_to_string(&p).with_context(|| format!("{}: not a projector folder", p.display()))?)?)
}

// ---------------------------------------------------------------------------------------------------------------------
// the feature cache
// ---------------------------------------------------------------------------------------------------------------------

/// The encoder program: `explicit`, else `AM2STRATA_VISION_EXE`, else beside this program, else on the PATH.
pub fn find_encoder_exe(explicit: Option<&Path>) -> Result<PathBuf> {
    if let Some(p) = explicit {
        if !p.is_file() {
            bail!("--vision-exe {}: no such file", p.display());
        }
        return Ok(p.to_path_buf());
    }
    if let Some(p) = std::env::var_os("AM2STRATA_VISION_EXE").map(PathBuf::from).filter(|p| p.is_file()) {
        return Ok(p);
    }
    if let Some(p) = std::env::current_exe().ok().and_then(|e| e.parent().map(|d| d.join(VISION_EXE))).filter(|p| p.is_file()) {
        return Ok(p);
    }
    crate::sandbox::find_program(VISION_EXE).ok_or_else(|| anyhow!("no {VISION_EXE} beside this program or on the PATH: build it (cargo build --release \
                                                                    --manifest-path crates/strata-hybrid/Cargo.toml --bin {VISION_EXE}) or pass --vision-exe"))
}

pub fn default_feature_root() -> PathBuf {
    crate::layer_stream::default_cache_root().with_file_name("drishti-features")
}

/// What the features depend on: the encoder's config files and its weights' names, sizes and first MiB.
pub fn encoder_fingerprint(dir: &Path) -> Result<Value> {
    use std::io::Read as _;
    let mut files = Vec::new();
    let mut names: Vec<PathBuf> = std::fs::read_dir(dir).with_context(|| format!("the encoder {}", dir.display()))?.flatten().map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|e| e == "safetensors")).collect();
    names.sort();
    if names.is_empty() {
        bail!("{}: no safetensors weights", dir.display());
    }
    for f in names {
        let mut head = vec![0u8; 1 << 20];
        let mut file = std::fs::File::open(&f)?;
        let mut n = 0;
        while n < head.len() {
            let got = file.read(&mut head[n..])?;
            if got == 0 {
                break;
            }
            n += got;
        }
        files.push(json!({"file": f.file_name().and_then(|n| n.to_str()), "bytes": file.metadata()?.len(), "head_sha256": format!("{:x}", Sha256::digest(&head[..n]))}));
    }
    let sha = |n: &str| std::fs::read(dir.join(n)).map(|b| format!("{:x}", Sha256::digest(&b))).unwrap_or_default();
    Ok(json!({"format": 1, "features": "last_hidden_state f32", "config_sha256": sha("config.json"), "preprocessor_sha256": sha("preprocessor_config.json"), "weights": files}))
}

/// How a cached value is stored.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FeatureDtype {
    /// half the bytes; training reads them back to f32 (relative rounding 2^-11, the features' range fits)
    F16,
    /// the encoder's own bits
    F32,
}

impl FeatureDtype {
    pub fn from_s(s: &str) -> Result<Self> {
        match s {
            "f16" => Ok(FeatureDtype::F16),
            "f32" => Ok(FeatureDtype::F32),
            o => bail!("feature dtype {o:?}: f16 or f32"),
        }
    }

    pub fn name(&self) -> &'static str {
        match self {
            FeatureDtype::F16 => "f16",
            FeatureDtype::F32 => "f32",
        }
    }

    pub fn bytes(&self) -> usize {
        match self {
            FeatureDtype::F16 => 2,
            FeatureDtype::F32 => 4,
        }
    }
}

/// What a cache entry holds: a picture's features after the fixed `pool x pool` rearrangement ([`pool_rows`], the
/// zero padding included), in `dtype`. Pool 1 is the encoder's grid as it comes (pre-pool, usable by a projector of
/// any pool). Both are in the entry's file name (`<sha256>.p<pool>.<dtype>`), so entries of one layout are never read
/// as another's; the first cache's raw f32 files (`<sha256>.f32`) are a different name again, and [`FeatureCache::fill`]
/// converts them instead of encoding the picture again.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FeatureLayout {
    pub pool: usize,
    pub dtype: FeatureDtype,
}

impl Default for FeatureLayout {
    fn default() -> Self {
        FeatureLayout { pool: DEFAULT_POOL, dtype: FeatureDtype::F16 }
    }
}

impl FeatureLayout {
    /// A run's layout: its projector's pool (1 with `feature_prepool`) in its dtype.
    pub fn for_run(v: &VisionSettings, pool: usize) -> Self {
        FeatureLayout { pool: if v.feature_prepool { 1 } else { pool.max(1) }, dtype: v.feature_dtype }
    }

    /// The entry files' extension.
    pub fn ext(&self) -> String {
        format!("p{}.{}", self.pool, self.dtype.name())
    }

    /// Values an entry holds.
    pub fn values(&self, info: &EncoderInfo) -> usize {
        info.rows(self.pool) * info.pooled_width(self.pool)
    }

    /// Bytes an entry takes.
    pub fn bytes(&self, info: &EncoderInfo) -> usize {
        self.values(info) * self.dtype.bytes()
    }

    pub fn describe(&self, info: &EncoderInfo) -> String {
        if self.pool == 1 {
            format!("pre-pool {} x {} {}", info.grid * info.grid, info.width, self.dtype.name())
        } else {
            format!("pooled {p}x{p}: {} x {} {}", info.rows(self.pool), info.pooled_width(self.pool), self.dtype.name(), p = self.pool)
        }
    }
}

/// What [`FeatureCache::fill`] did.
#[derive(Debug, Clone, Default)]
pub struct FillReport {
    /// distinct pictures (by their bytes) asked for
    pub pictures: usize,
    /// already in the cache in this layout
    pub cached: usize,
    /// encoded now
    pub computed: usize,
    /// converted from the first cache's raw f32 entries (no encoding)
    pub converted: usize,
    /// pictures that could not be read or encoded, with the reason (left out)
    pub skipped: Vec<(PathBuf, String)>,
    pub seconds: f64,
}

/// The encoder's features of pictures, one file each in a [`FeatureLayout`], under a folder of the encoder's own.
pub struct FeatureCache {
    pub dir: PathBuf,
    pub info: EncoderInfo,
    pub layout: FeatureLayout,
    encoder: PathBuf,
    /// picture path -> its bytes' SHA-256 (computed once)
    keys: std::sync::Mutex<HashMap<PathBuf, String>>,
    pub computed: usize,
}

impl FeatureCache {
    /// The cache for `encoder` under `root` in the default layout (pool 2, f16).
    pub fn open(root: &Path, encoder: &Path) -> Result<Self> {
        Self::open_with(root, encoder, FeatureLayout::default())
    }

    /// The cache for `encoder` under `root`: `<root>/<fingerprint's hash>/` with a `manifest.json`, entries in `layout`.
    pub fn open_with(root: &Path, encoder: &Path, layout: FeatureLayout) -> Result<Self> {
        if !(1..=8).contains(&layout.pool) {
            bail!("feature pool {}: 1 to 8", layout.pool);
        }
        let fp = encoder_fingerprint(encoder)?;
        let h = format!("{:x}", Sha256::digest(fp.to_string().as_bytes()));
        let dir = root.join(&h[..16]);
        std::fs::create_dir_all(&dir).with_context(|| format!("{}", dir.display()))?;
        let manifest = dir.join("manifest.json");
        if !manifest.exists() {
            std::fs::write(&manifest, serde_json::to_string_pretty(&json!({"encoder": encoder.display().to_string(), "fingerprint": fp,
                "entries": "<sha256 of the picture>.p<pool>.<f16|f32>: the features pooled (pool_rows) in that dtype; <sha256>.f32: raw f32 (the first format)"}))?)?;
        }
        Ok(FeatureCache { dir, info: EncoderInfo::from_dir(encoder)?, layout, encoder: encoder.to_path_buf(), keys: Default::default(), computed: 0 })
    }

    /// A picture's key (its bytes' SHA-256).
    pub fn key_of(&self, image: &Path) -> Result<String> {
        if let Some(k) = self.keys.lock().unwrap().get(image) {
            return Ok(k.clone());
        }
        let bytes = std::fs::read(image).with_context(|| format!("the picture {}", image.display()))?;
        let k = format!("{:x}", Sha256::digest(&bytes));
        self.keys.lock().unwrap().insert(image.to_path_buf(), k.clone());
        Ok(k)
    }

    /// The cache file of a picture in this layout.
    pub fn path_of(&self, image: &Path) -> Result<PathBuf> {
        Ok(self.dir.join(format!("{}.{}", self.key_of(image)?, self.layout.ext())))
    }

    /// The first format's file (raw f32, pre-pool) of a picture.
    fn legacy_path(&self, key: &str) -> PathBuf {
        self.dir.join(format!("{key}.f32"))
    }

    /// The encoder's raw output ([grid^2, width] f32) as this layout's entry bytes.
    pub fn encode_entry(&self, raw: &[f32]) -> Result<Vec<u8>> {
        if raw.len() != self.info.feature_len() {
            bail!("{} feature values for a picture; the encoder gives {}", raw.len(), self.info.feature_len());
        }
        let pooled = pool_rows(raw, self.info.width, self.info.grid, self.layout.pool);
        Ok(match self.layout.dtype {
            FeatureDtype::F32 => pooled.iter().flat_map(|v| v.to_le_bytes()).collect(),
            FeatureDtype::F16 => pooled.iter().flat_map(|v| half::f16::from_f32(*v).to_le_bytes()).collect(),
        })
    }

    fn write_entry(&self, dst: &Path, raw: &[f32]) -> Result<()> {
        let bytes = self.encode_entry(raw)?;
        let tmp = dst.with_extension("tmp");
        std::fs::write(&tmp, bytes)?;
        std::fs::rename(&tmp, dst)?;
        Ok(())
    }

    /// Put features in for a picture: the encoder's raw output ([grid^2, width] f32), kept in this layout.
    pub fn put(&self, image: &Path, features: &[f32]) -> Result<()> {
        self.write_entry(&self.path_of(image)?, features)
    }

    /// A picture's entry as f32: [rows(pool), pooled width(pool)] of this layout.
    pub fn get(&self, image: &Path) -> Result<Vec<f32>> {
        let p = self.path_of(image)?;
        let b = std::fs::read(&p).with_context(|| format!("the features of {} ({}) are not in the cache", image.display(), p.display()))?;
        if b.len() != self.layout.bytes(&self.info) {
            bail!("{}: {} bytes, a picture's features are {} ({})", p.display(), b.len(), self.layout.bytes(&self.info), self.layout.describe(&self.info));
        }
        Ok(match self.layout.dtype {
            FeatureDtype::F32 => b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
            FeatureDtype::F16 => b.chunks_exact(2).map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32()).collect(),
        })
    }

    /// The pictures whose features are not in the cache yet in this layout (one of each, by bytes).
    pub fn missing(&self, images: &[PathBuf]) -> Result<Vec<PathBuf>> {
        let mut seen = std::collections::HashSet::new();
        let mut out = Vec::new();
        for i in images {
            let p = self.path_of(i)?;
            if !p.exists() && seen.insert(p) {
                out.push(i.clone());
            }
        }
        Ok(out)
    }

    /// Compute what is missing: an entry of the first format is converted, the rest go through the encoder program
    /// (one process for all of them, started only when needed). Each entry is written when its picture is done, so a
    /// stopped fill resumes where it stopped. Pictures that cannot be read or that the encoder refuses are left out
    /// (in the report); `on_log` hears the progress with the rate and the time left.
    pub fn fill(&mut self, images: &[PathBuf], exe: Option<&Path>, threads: usize, on_log: &mut dyn FnMut(String)) -> Result<FillReport> {
        use std::io::{BufRead, BufReader, Write};
        let t0 = std::time::Instant::now();
        let mut rep = FillReport::default();
        let mut seen = std::collections::HashSet::new();
        let mut todo = Vec::new();
        for img in images {
            match self.key_of(img) {
                Err(e) => {
                    if seen.insert(format!("unreadable:{}", img.display())) {
                        rep.skipped.push((img.clone(), format!("{e:#}")));
                    }
                }
                Ok(k) => {
                    if !seen.insert(k.clone()) {
                        continue;
                    }
                    rep.pictures += 1;
                    let dst = self.dir.join(format!("{k}.{}", self.layout.ext()));
                    if dst.exists() {
                        rep.cached += 1;
                        continue;
                    }
                    let old = self.legacy_path(&k);
                    if old.metadata().is_ok_and(|m| m.len() as usize == self.info.feature_len() * 4) {
                        let b = std::fs::read(&old)?;
                        let raw: Vec<f32> = b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
                        self.write_entry(&dst, &raw)?;
                        rep.converted += 1;
                        continue;
                    }
                    todo.push((img.clone(), dst));
                }
            }
        }
        if rep.converted > 0 {
            on_log(format!("picture features: {} converted from the first cache's raw f32 entries to {}", rep.converted, self.layout.describe(&self.info)));
        }
        if todo.is_empty() {
            rep.seconds = t0.elapsed().as_secs_f64();
            return Ok(rep);
        }
        let exe = find_encoder_exe(exe)?;
        on_log(format!("picture features: {} to compute with {} into {} ({} cached, {} each as {})", todo.len(), exe.display(), self.dir.display(), rep.cached,
                       crate::profile::human_bytes(self.layout.bytes(&self.info) as u64), self.layout.describe(&self.info)));
        let mut c = std::process::Command::new(&exe);
        c.arg("--siglip").arg(&self.encoder).stdin(std::process::Stdio::piped()).stdout(std::process::Stdio::piped()).stderr(std::process::Stdio::null());
        if threads > 0 {
            c.arg("--threads").arg(threads.to_string());
        }
        let mut child = c.spawn().with_context(|| format!("start {}", exe.display()))?;
        let mut stdin = child.stdin.take().ok_or_else(|| anyhow!("no stdin"))?;
        let mut lines = BufReader::new(child.stdout.take().ok_or_else(|| anyhow!("no stdout"))?).lines();
        let ready = lines.next().transpose()?.unwrap_or_default();
        if !ready.starts_with("READY") {
            let _ = child.wait();
            bail!("{}: {ready}", exe.display());
        }
        let t1 = std::time::Instant::now();
        let (mut done, mut last) = (0usize, 0f64);
        let part = self.dir.join(format!("encoding-{}.part", std::process::id()));
        for (k, (img, dst)) in todo.iter().enumerate() {
            let abs = std::path::absolute(img)?;
            let s = abs.display().to_string();
            if s.split_whitespace().count() != 1 {
                rep.skipped.push((img.clone(), "a path with white space (the encoder's protocol splits on it)".into()));
                continue;
            }
            writeln!(stdin, "ENC {s} {}", part.display())?;
            let reply = lines.next().transpose()?.ok_or_else(|| anyhow!("{} stopped", exe.display()))?;
            match reply.strip_prefix("OK ").and_then(|n| n.trim().parse::<usize>().ok()) {
                None => rep.skipped.push((img.clone(), reply.trim_start_matches("ERR ").to_string())),
                Some(n) if n != self.info.grid * self.info.grid => {
                    bail!("{}: {n} rows for {}; the encoder's grid is {} x {}", exe.display(), img.display(), self.info.grid, self.info.grid)
                }
                Some(_) => {
                    let b = std::fs::read(&part)?;
                    let raw: Vec<f32> = b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
                    self.write_entry(dst, &raw)?;
                    done += 1;
                }
            }
            let el = t1.elapsed().as_secs_f64();
            let n = k + 1;
            if n == todo.len() || n % 16 == 0 || el - last >= 30.0 {
                last = el;
                let rate = n as f64 / el.max(1e-9);
                on_log(format!("picture features: {n} of {} ({:.2} pictures a second, {:.2} s a picture){}{}", todo.len(), rate, el / n as f64,
                               if n < todo.len() { format!(", about {} left", crate::profile::human_seconds((todo.len() - n) as f64 / rate)) } else { String::new() },
                               if rep.skipped.is_empty() { String::new() } else { format!(", {} skipped", rep.skipped.len()) }));
            }
        }
        std::fs::remove_file(&part).ok();
        writeln!(stdin, "QUIT").ok();
        drop(stdin);
        let _ = child.wait();
        self.computed += done;
        rep.computed = done;
        rep.seconds = t0.elapsed().as_secs_f64();
        Ok(rep)
    }

    /// A pass's projector input: each picture's features pooled by `pool`, end to end: [pictures * rows, pooled
    /// width], f32. A pooled layout must have the run's pool; a pre-pool one (pool 1) is pooled here.
    pub fn pooled(&self, images: &[&PathBuf], pool: usize, dev: &Device) -> Result<Tensor> {
        let (rows, w) = (self.info.rows(pool), self.info.pooled_width(pool));
        if self.layout.pool != 1 && self.layout.pool != pool {
            bail!("the feature cache holds pictures pooled {} x {}; the projector pools {pool} x {pool}", self.layout.pool, self.layout.pool);
        }
        let mut x = Vec::with_capacity(images.len() * rows * w);
        for i in images {
            let f = self.get(i)?;
            if self.layout.pool == pool {
                x.extend(f);
            } else {
                x.extend(pool_rows(&f, self.info.width, self.info.grid, pool));
            }
        }
        Ok(Tensor::from_vec(x, (images.len() * rows, w), dev)?)
    }
}

/// The input rows of a pass with pictures: the token embeddings `h` ([n, hidden], from `tokens`), the image-pad
/// rows replaced, in order, by `projected` ([pads, hidden]). Through an index, so the gradient reaches `projected`.
pub fn splice_rows(h: &Tensor, projected: &Tensor, tokens: &[u32], pad: u32) -> Result<Tensor> {
    let n = tokens.len();
    let pads = tokens.iter().filter(|t| **t == pad).count();
    if projected.dim(0)? != pads {
        bail!("{pads} image-pad tokens in the pass for {} picture rows", projected.dim(0)?);
    }
    let mut j = 0u32;
    let idx: Vec<u32> = tokens.iter().enumerate().map(|(i, t)| if *t == pad { j += 1; n as u32 + j - 1 } else { i as u32 }).collect();
    let all = Tensor::cat(&[h, &projected.to_device(h.device())?], 0)?;
    Ok(all.index_select(&Tensor::from_vec(idx, n, h.device())?, 0)?)
}

/// Seconds the encoder takes a picture on 4 CPU threads (SigLIP2 so400m/14 at 384, measured with
/// `am2strata-vision --siglip` on the development machine; scales about with the threads).
pub const ENCODER_SECONDS_4_THREADS: f64 = 3.9;

/// What a run with pictures adds to the estimate (`profile`, and `train` before it starts): the rows a picture
/// takes, the pictures in the data and what their tokens add, the projector's size and memory, the feature cache's
/// size and the encoder's time for what is not cached.
pub fn estimate_lines(v: &VisionSettings, data: Option<&Path>, hidden: usize, threads: usize) -> Result<Vec<String>> {
    let info = EncoderInfo::from_dir(&v.encoder)?;
    let (pool, in_dim, mid) = match &v.projector {
        ProjectorInit::Dir(d) => {
            let c = read_config(d)?;
            let u = |k: &str| c[k].as_u64().map(|x| x as usize).ok_or_else(|| anyhow!("{}: no {k}", d.display()));
            (u("pool")?, u("in_dim")?, u("mid")?)
        }
        ProjectorInit::New => (v.pool, info.pooled_width(v.pool), v.mid.unwrap_or(hidden)),
    };
    let rows = info.rows(pool);
    let params = (mid * in_dim + mid + hidden * mid + hidden) as u64;
    let mut lines = vec![
        format!("Drishti: a {}x{} picture is a {g}x{g} grid of {}-wide features, pooled {pool}x{pool} to {rows} rows (+2 marker tokens)", info.image_size, info.image_size,
                info.width, g = info.grid),
        format!("projector {in_dim}-{mid}-{hidden}: {params} parameters, {} with its gradient and AdamW's moments (f32)", crate::profile::human_bytes(params * 16)),
        "the gradient reaches the projector through every block: no activation cache, the run's trained part starts at block 0".to_string(),
    ];
    if let Some(d) = data.filter(|d| !d.as_os_str().is_empty()) {
        let (rows_read, _) = crate::chatdata::read_jsonl_images(d, crate::chatdata::DataFormat::Auto)?;
        let pics: Vec<PathBuf> = rows_read.iter().flat_map(|(_, i)| i.iter().cloned()).collect();
        let with = rows_read.iter().filter(|(_, i)| !i.is_empty()).count();
        lines.push(format!("{}: {} conversations, {with} with pictures, {} pictures: {} picture tokens in all ({:.0} a conversation on average)", d.display(),
                           rows_read.len(), pics.len(), pics.len() * (rows + 2), (pics.len() * (rows + 2)) as f64 / rows_read.len().max(1) as f64));
        let root = v.feature_cache.clone().unwrap_or_else(default_feature_root);
        let layout = FeatureLayout::for_run(v, pool);
        let missing = match FeatureCache::open_with(&root, &v.encoder, layout) {
            Ok(c) => c.missing(&pics).map(|m| m.len()).unwrap_or(pics.len()),
            Err(_) => pics.len(),
        };
        let t = ENCODER_SECONDS_4_THREADS * 4.0 / threads.clamp(1, 64) as f64;
        lines.push(format!("feature cache: {} for the pictures ({} each, {}) under {}; {missing} to compute, about {} on {} CPU threads (drishti-encode fills it ahead)",
                           crate::profile::human_bytes((pics.len() * layout.bytes(&info)) as u64), crate::profile::human_bytes(layout.bytes(&info) as u64),
                           layout.describe(&info), root.display(), crate::profile::human_seconds(missing as f64 * t), threads.clamp(1, 64)));
    }
    Ok(lines)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The rearrangement the engine's siglip::pool_rows does (its test has the same numbers): 3 x 3 -> 2 x 2 squares.
    #[test]
    fn pooling_matches_the_engines() {
        let x: Vec<f32> = (1..=9).map(|i| i as f32).collect();
        assert_eq!(pool_rows(&x, 1, 3, 2), vec![1.0, 2.0, 4.0, 5.0, 3.0, 0.0, 6.0, 0.0, 7.0, 8.0, 0.0, 0.0, 9.0, 0.0, 0.0, 0.0]);
        let info = EncoderInfo { image_size: 384, patch: 14, grid: 27, width: 1152 };
        assert_eq!((info.rows(1), info.rows(2), info.rows(3)), (729, 196, 81));
        assert_eq!(info.pooled_width(2), 4608);
    }

    /// The spliced rows: text rows from the embeddings, pad rows from the projector in order, and the projector's rows
    /// get the gradient of the rows they became.
    #[test]
    fn splice_puts_rows_at_the_pads() {
        let dev = Device::Cpu;
        let h = Tensor::from_vec((0..12).map(|v| v as f32).collect::<Vec<_>>(), (6, 2), &dev).unwrap();
        let p = Var::from_tensor(&Tensor::from_vec(vec![100f32, 101., 200., 201.], (2, 2), &dev).unwrap()).unwrap();
        let tokens = [5u32, 9, 7, 9, 5, 5];
        let x = splice_rows(&h, p.as_tensor(), &tokens, 9).unwrap();
        assert_eq!(x.to_vec2::<f32>().unwrap(), vec![vec![0., 1.], vec![100., 101.], vec![4., 5.], vec![200., 201.], vec![8., 9.], vec![10., 11.]]);
        let w = Tensor::from_vec((0..12).map(|v| v as f32).collect::<Vec<_>>(), (6, 2), &dev).unwrap();
        let g = (x * w).unwrap().sum_all().unwrap().backward().unwrap();
        assert_eq!(g.get(&p).unwrap().to_vec2::<f32>().unwrap(), vec![vec![2., 3.], vec![6., 7.]]);
        assert!(splice_rows(&h, p.as_tensor(), &[9, 1, 2, 3, 4, 5], 9).is_err(), "one pad for two rows");
    }

    /// The projector's output against a plain computation, and a save/load round trip.
    #[test]
    fn projector_forward_and_round_trip() {
        let dev = Device::Cpu;
        let mut p = Projector::new(6, 5, 4, 2, 7, &dev).unwrap();
        p.b1 = Var::from_tensor(&Tensor::from_vec(vec![0.1f32, -0.2, 0.3, 0.0, 0.5], 5, &dev).unwrap()).unwrap();
        let x = Tensor::from_vec((0..12).map(|v| (v as f32 - 6.0) / 4.0).collect::<Vec<_>>(), (2, 6), &dev).unwrap();
        let y = p.forward(&x).unwrap().to_vec2::<f32>().unwrap();
        let (w1, b1, w2): (Vec<Vec<f32>>, Vec<f32>, Vec<Vec<f32>>) = (p.w1.as_tensor().to_vec2().unwrap(), p.b1.as_tensor().to_vec1().unwrap(), p.w2.as_tensor().to_vec2().unwrap());
        let xv = x.to_vec2::<f32>().unwrap();
        for t in 0..2 {
            let h: Vec<f64> = (0..5).map(|r| { let v = (0..6).map(|i| w1[r][i] as f64 * xv[t][i] as f64).sum::<f64>() + b1[r] as f64;
                                                0.5 * v * (1.0 + erf(v / std::f64::consts::SQRT_2)) }).collect();
            for o in 0..4 {
                let want: f64 = (0..5).map(|i| w2[o][i] as f64 * h[i]).sum();
                assert!((y[t][o] as f64 - want).abs() < 1e-5, "{} vs {want}", y[t][o]);
            }
        }
        let dir = std::env::temp_dir().join(format!("am2-drishti-proj-{}", std::process::id()));
        p.save(&dir, &json!({"encoder": {"grid": 27}})).unwrap();
        let q = Projector::load(&dir, &dev).unwrap();
        assert_eq!((q.pool, q.in_dim, q.mid, q.out_dim), (2, 6, 5, 4));
        assert_eq!(q.forward(&x).unwrap().to_vec2::<f32>().unwrap(), y);
        assert_eq!(read_config(&dir).unwrap()["encoder"]["grid"], 27);
        std::fs::remove_dir_all(&dir).ok();
    }

    fn erf(x: f64) -> f64 {
        // Abramowitz-Stegun 7.1.26 is too coarse here: a series to 1e-12 over the small range the test uses
        let mut sum = 0.0;
        let mut term = x;
        for n in 0..60 {
            sum += term / (2 * n + 1) as f64;
            term *= -x * x / (n + 1) as f64;
        }
        2.0 / std::f64::consts::PI.sqrt() * sum
    }
}
