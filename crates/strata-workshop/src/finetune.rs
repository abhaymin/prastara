//! LoRA fine-tuning of a real model ([`crate::model::LlamaModel`]) on chat data — the Workshop's `train`.
//!
//! One conversation at a time (batch 1). A step is `accumulation` conversations: each one's loss is back-propagated
//! on its own and the gradients are summed, so only one conversation's graph is ever alive; then the mean gradient is
//! clipped and AdamW ([`crate::train::AdamWState`], the crate's own, with its moments in the open) takes one step at
//! the rate of a warm-up + cosine schedule. The run is a pure function of the settings and the seed: the order of the
//! conversations, the dropout masks and the rate depend only on (seed, step), which is what makes a resumed run take
//! exactly the steps an uninterrupted one would.
//!
//! **Output.** `<out>/adapter_model.safetensors` + `adapter_config.json` in PEFT's format (the Workshop's `merge`,
//! PEFT and Unsloth read it), `training_report.json`, and `checkpoint-<step>/` folders holding the adapter, AdamW's
//! moments and the step, to resume from.
//!
//! **Limited resources.** See [`TrainSettings`]: a 16-bit base, LoRA in the top N blocks only (the blocks below run
//! as plain inference), and the activation cache ([`ActCache`]): the hidden state entering the first trained block is
//! computed once per conversation and stored on disk, so later epochs never run the lower blocks — which can then
//! leave memory, or never be loaded when the cache is already complete.
//!
//! **Layer by layer** (after Soup, Apache-2.0: its `training.stream_layers`, `lisa` and `freeze_layers`). Layer
//! streaming ([`crate::layer_stream`], `--stream-layers ram|disk|auto`) keeps the frozen base off the device and copies
//! each block in just before it runs; LISA (`--lisa-layers K --lisa-interval N`, [`lisa_sample`]) trains only K sampled
//! blocks' adapters for N steps at a time and clears the moments of the blocks it re-freezes; `--freeze-bottom N` is
//! Soup's name for training the top `blocks − N` ([`TrainSettings::apply_freeze_bottom`]).

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{anyhow, bail, Context as _, Result};
use candle_core::{DType, Device, Tensor, Var};
use candle_nn::ParamsAdamW;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use crate::chatdata::{self, ChatTokenizer, DataFormat, Example};
use crate::layer_stream::{StreamMode, StreamOptions, StreamStats};
use crate::model::{self, BaseDtype, Ctx, LlamaModel, LoraSpec, ModelConfig, NativeFormat, PassLayout};
use crate::packing::Schedule;
use crate::train::{hf_cosine_lr, AdamWState};

pub const ADAPTER_FILE: &str = "adapter_model.safetensors";
pub const CONFIG_FILE: &str = "adapter_config.json";
pub const OPTIMIZER_FILE: &str = "optimizer.safetensors";
pub const STATE_FILE: &str = "trainer_state.json";
pub const REPORT_FILE: &str = "training_report.json";

/// Where a run continues from.
#[derive(Debug, Clone, PartialEq)]
pub enum Resume {
    /// the newest `checkpoint-<step>` in the output folder, if there is one
    Auto,
    Dir(PathBuf),
}

/// Everything a training run depends on.
#[derive(Debug, Clone)]
pub struct TrainSettings {
    /// the base model: a Hugging Face folder
    pub model: PathBuf,
    pub data: PathBuf,
    pub data_format: DataFormat,
    /// a second file to measure on; otherwise `val_split` of the data is held out
    pub eval_data: Option<PathBuf>,
    pub val_split: f64,
    pub out: PathBuf,
    pub lora: LoraSpec,
    /// f16 / bf16 hold the frozen base in half the memory (LoRA and the loss stay f32)
    pub base_dtype: BaseDtype,
    /// peak learning rate
    pub lr: f64,
    pub epochs: f64,
    /// stop after this many optimizer steps, whatever `epochs` says
    pub max_steps: Option<usize>,
    /// conversations per optimizer step (the batch is always 1; this is the effective batch)
    pub accumulation: usize,
    /// longer conversations are cut to this many tokens
    pub max_len: usize,
    pub warmup_ratio: f64,
    pub weight_decay: f64,
    /// clip the gradient's norm to this (0: no clipping)
    pub max_grad_norm: f64,
    pub seed: u64,
    /// the activation cache's folder (needs `lora.train_layers`)
    pub cache_dir: Option<PathBuf>,
    /// write a checkpoint every N steps (0: only when stopped and at the end)
    pub save_steps: usize,
    /// measure the held-out loss every N steps (0: only at the end)
    pub eval_steps: usize,
    pub logging_steps: usize,
    pub resume: Option<Resume>,
    /// a chat template file, for a model that has none
    pub chat_template: Option<PathBuf>,
    /// score every token, not only the assistant's (Soup's `train_on_responses_only: false`)
    pub score_everything: bool,
    /// where the model trains: `cpu` (the default), or GPUs such as `cuda:0,cuda:1`, the blocks split between them
    pub devices: Vec<String>,
    /// recompute each trained block's activations in the backward pass instead of keeping them (less memory, about
    /// one more forward pass of work)
    pub gradient_checkpointing: bool,
    /// stream the blocks' frozen matrices from host memory or disk ([`crate::layer_stream`]); turns checkpointing on
    pub stream_layers: Option<StreamMode>,
    /// device buffers per device for the streamed blocks (2 to 8)
    pub stream_buffers: usize,
    /// the disk tier's shard cache root (default [`crate::layer_stream::default_cache_root`])
    pub stream_cache: Option<PathBuf>,
    /// LISA: only a few sampled blocks train at a time
    pub lisa: Option<Lisa>,
    /// Soup's `freeze_layers`: the bottom N blocks carry no adapters (resolved into `lora.train_layers` once the model's
    /// block count is known, [`TrainSettings::apply_freeze_bottom`])
    pub freeze_bottom: Option<usize>,
    /// sequence packing ([`crate::packing`]): whole conversations laid end to end into sequences of up to `max_len`
    /// tokens, each conversation attending only to itself from position 0; a step is then `accumulation` sequences.
    /// The command turns it on by default when the base is streamed.
    pub pack: bool,
    /// sequences (or, unpacked, conversations) that go through each block together in one pass: a streamed block's
    /// weights are copied once for all of them, forward and in the replay. The gradients are those of running them one
    /// by one (dropout's masks aside: they are drawn per pass). 0: auto, which the command resolves from the cards'
    /// free memory ([`crate::profile::auto_seqs_per_pass`]); here it is 1. At most `accumulation` are used.
    pub seqs_per_pass: usize,
    /// checkpointed blocks keep their saved inputs and outputs in host memory ([`crate::model::OFFLOAD_CHECKPOINTS`]):
    /// the device pool holds only the run's fixed state and the block running, and cannot fragment within a pass.
    /// Costs about five copies of the hidden state a block (measured on the synthetic block at 768 tokens: +76 ms on
    /// the USB4 card against a 133 ms block). None (auto, the default): off until a pass runs out of device memory,
    /// then on for the rest of the run.
    pub offload_checkpoints: Option<bool>,
    /// TF32 tensor cores for the f32 products on CUDA (about 15 % faster per block measured; not bit-exact: inputs
    /// rounded to 10 bits of mantissa, as PyTorch's `allow_tf32`)
    pub tf32: bool,
    /// Drishti: train an image projector on conversations with pictures ([`crate::drishti`])
    pub vision: Option<crate::drishti::VisionSettings>,
    /// train the feed-forward natively in this format (quantization-aware, [`LlamaModel::set_native`]): what is merged
    /// from the adapter rounds exactly as the training saw it
    pub native: Option<NativeFormat>,
    /// a time budget in hours: the run's steps are sized from a short measured pass (never more than `epochs` gives),
    /// and a run still going at the budget's end stops cleanly there with its adapter saved
    pub hours: Option<f64>,
    /// a regress suite ([`crate::regress::Suite`]) run on the model at step 0 (the root: B is zero), after
    /// `gate_at` of the steps and at the end: a test whose paired 95 % interval is wholly worse than the root's fails
    /// the run ("gate failed"). Judge tests are left out.
    pub gate: Option<PathBuf>,
    /// the early gate's place, a share of the steps (default 0.05)
    pub gate_at: f64,
    /// Branch-Train-MiX: this run is the branch `name` of Mula (recorded in the adapter's config as
    /// `prastara_branch`, for merge-branches), and starts with the step-0 check
    pub branch: Option<String>,
}

/// The step-0 check's tokens: a few, from the first conversation.
pub const STEP0_TOKENS: usize = 16;

/// LISA (Layerwise Importance Sampled AdamW, after Soup's `lisa`): every `interval` optimizer steps, `layers` of the
/// blocks that carry adapters are sampled (by `seed` and the interval's number alone, so a resumed run samples the
/// same ones); only their adapters (and an upcycled block's router and experts) train until the next sample, and the
/// AdamW moments of the blocks that stop training are cleared. The loop's gates, when they train, train throughout
/// (they are not a block's), as Soup keeps the embeddings and head on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Lisa {
    pub layers: usize,
    pub interval: usize,
    pub seed: u64,
}

/// The blocks LISA trains in interval `interval`: `k` of `candidates` (all of them when k is more), sorted.
pub fn lisa_sample(seed: u64, interval: usize, candidates: &[usize], k: usize) -> Vec<usize> {
    let order = permutation(seed ^ 0x115A_5A11, interval as u64 + 1, candidates.len());
    let mut chosen: Vec<usize> = order.into_iter().take(k.min(candidates.len())).map(|i| candidates[i]).collect();
    chosen.sort_unstable();
    chosen
}

/// The devices named by `--devices` (`cpu`, `cuda:N`, `metal[:N]`), opened.
pub fn open_devices(names: &[String]) -> Result<Vec<Device>> {
    if names.is_empty() {
        return Ok(vec![Device::Cpu]);
    }
    names.iter().map(|n| match n.trim() {
        "cpu" => Ok(Device::Cpu),
        g if g == "metal" || g.starts_with("metal:") => {
            let i: usize = if g == "metal" { 0 } else { g["metal:".len()..].parse().map_err(|_| anyhow!("device {g:?}: name metal or metal:N"))? };
            #[cfg(feature = "metal")]
            { Device::new_metal(i).map_err(|e| anyhow!("metal:{i}: {e}")) }
            #[cfg(not(feature = "metal"))]
            { let _ = i; bail!("device {g}: this Workshop was built without the metal feature (Apple Silicon builds have it)") }
        }
        g => {
            let i: usize = g.strip_prefix("cuda:").and_then(|i| i.parse().ok())
                .ok_or_else(|| anyhow!("device {g:?}: name cpu, cuda:N or metal[:N]"))?;
            #[cfg(feature = "cuda")]
            { Device::new_cuda(i).map_err(|e| anyhow!("cuda:{i}: {e}")) }
            #[cfg(not(feature = "cuda"))]
            { let _ = i; bail!("device {g}: this Workshop was built without the cuda feature") }
        }
    }).collect()
}

impl TrainSettings {
    /// Soup's defaults where it has them (epochs 3, warm-up 3 %, weight decay 0.01, clip 1.0, accumulation 4,
    /// 10 % held out, 2048 tokens), LoRA's usual rate.
    pub fn new(model: impl Into<PathBuf>, data: impl Into<PathBuf>, out: impl Into<PathBuf>) -> Self {
        Self {
            model: model.into(), data: data.into(), data_format: DataFormat::Auto, eval_data: None, val_split: 0.1, out: out.into(),
            lora: LoraSpec::default(), base_dtype: BaseDtype::F32, lr: 2e-4, epochs: 3.0, max_steps: None, accumulation: 4, max_len: 2048,
            warmup_ratio: 0.03, weight_decay: 0.01, max_grad_norm: 1.0, seed: 42, cache_dir: None, save_steps: 100, eval_steps: 0,
            logging_steps: 10, resume: None, chat_template: None, score_everything: false, devices: Vec::new(), gradient_checkpointing: false,
            stream_layers: None, stream_buffers: crate::layer_stream::DEFAULT_BUFFERS, stream_cache: None, lisa: None, freeze_bottom: None,
            pack: false, seqs_per_pass: 1, offload_checkpoints: None, tf32: false, vision: None, native: None, hours: None, gate: None,
            gate_at: 0.05, branch: None,
        }
    }

    /// Turn `freeze_bottom` into `lora.train_layers` for a model of `layers` blocks (a no-op without it).
    pub fn apply_freeze_bottom(&mut self, layers: usize) -> Result<()> {
        let Some(n) = self.freeze_bottom else { return Ok(()) };
        if n >= layers {
            bail!("--freeze-bottom {n}: the model has {layers} blocks; freeze 0 to {}", layers.saturating_sub(1));
        }
        match self.lora.train_layers {
            Some(t) if t != layers - n => bail!("--freeze-bottom {n} and --train-layers {t} disagree on a {layers}-block model: give one of them"),
            _ => self.lora.train_layers = (n > 0).then_some(layers - n),
        }
        self.freeze_bottom = None;
        Ok(())
    }

    pub fn validate(&self) -> Result<()> {
        if !(self.lr > 0.0 && self.lr.is_finite()) {
            bail!("the learning rate must be above 0");
        }
        if !(self.epochs > 0.0) {
            bail!("epochs must be above 0");
        }
        if self.accumulation == 0 {
            bail!("gradient accumulation must be 1 or more");
        }
        if self.max_len < 8 {
            bail!("a sequence length of {} is too short to hold a question and an answer", self.max_len);
        }
        if !(0.0..=0.5).contains(&self.val_split) {
            bail!("the validation split must be between 0 and 0.5");
        }
        if !(0.0..=0.5).contains(&self.warmup_ratio) {
            bail!("the warm-up ratio must be between 0 and 0.5");
        }
        crate::layer_stream::validate_buffers(self.stream_buffers)?;
        if let Some(l) = self.lisa {
            if l.layers == 0 || l.interval == 0 {
                bail!("LISA needs --lisa-layers and --lisa-interval of 1 or more");
            }
        }
        if let Some(f) = self.native {
            let f = f.as_str();
            if self.lora.dropout > 0.0 {
                bail!("--native {f}: LoRA dropout must be 0 (the rounded weight W + s·BA is one matrix for every row)");
            }
            if self.base_dtype == BaseDtype::F16 {
                bail!("--native {f}: hold the base in bf16 or f32 (f16 cannot hold MXFP4's smallest steps)");
            }
            if self.vision.is_some() {
                bail!("--native {f} with --vision is not supported");
            }
            if self.cache_dir.is_some() {
                bail!("--native {f}: the activation cache is off (the frozen blocks' feed-forward is rounded too; the cache holds the unrounded states)");
            }
        }
        if let Some(h) = self.hours {
            if !(h > 0.0 && h.is_finite()) {
                bail!("--hours {h}: a budget above 0");
            }
        }
        if !(self.gate_at > 0.0 && self.gate_at < 1.0) {
            bail!("--gate-at {}: a share of the steps between 0 and 1", self.gate_at);
        }
        if let Some(g) = &self.gate {
            crate::regress::Suite::load(g).with_context(|| format!("--gate-suite {}", g.display()))?;
        }
        if let Some(v) = &self.vision {
            if !(1..=8).contains(&v.pool) {
                bail!("--pool {}: 1 to 8", v.pool);
            }
            if self.cache_dir.is_some() {
                bail!("--vision: the activation cache is off (the gradient reaches the projector through every block)");
            }
            if self.lisa.is_some() {
                bail!("--vision with LISA is not supported: the projector trains through every block");
            }
            if v.adapter.is_some() && v.train_lora && self.lora.train_layers.is_some() {
                bail!("--vision --adapter --train-lora: the adapter's blocks train; --train-layers does not apply");
            }
        }
        Ok(())
    }

    /// The facts a checkpoint must share with the run that resumes it, or the steps would not be the same steps.
    fn fingerprint(&self, n_train: usize, total_steps: usize, units: usize) -> Value {
        let mut v = json!({
            "lr": self.lr, "accumulation": self.accumulation, "max_len": self.max_len, "seed": self.seed, "warmup_ratio": self.warmup_ratio,
            "weight_decay": self.weight_decay, "max_grad_norm": self.max_grad_norm, "train_examples": n_train, "total_steps": total_steps,
            "r": self.lora.r, "alpha": self.lora.alpha, "dropout": self.lora.dropout, "use_rslora": self.lora.use_rslora,
            "targets": self.lora.targets.iter().map(|t| t.as_str()).collect::<Vec<_>>(), "train_layers": self.lora.train_layers,
            "base_dtype": self.base_dtype.as_str(), "score_everything": self.score_everything,
        });
        // LISA changes which steps are taken (streaming does not: the same arithmetic, other memory)
        if let Some(l) = self.lisa {
            v["lisa_layers"] = json!(l.layers);
            v["lisa_interval"] = json!(l.interval);
            v["lisa_seed"] = json!(l.seed);
        }
        // packing changes the steps (sequences per pass does not: the same sums, other memory)
        if self.tf32 {
            v["tf32"] = json!(true);
        }
        if let Some(f) = self.native {
            v["native"] = json!(f.as_str());
        }
        if self.pack {
            v["pack"] = json!(true);
            v["packed_sequences"] = json!(units);
        }
        if let Some(vs) = &self.vision {
            v["vision"] = json!({"encoder": vs.encoder.display().to_string(), "pool": vs.pool, "mid": vs.mid, "train_lora": vs.train_lora,
                                 "adapter": vs.adapter.as_ref().map(|a| a.display().to_string()),
                                 "projector": match &vs.projector { crate::drishti::ProjectorInit::New => "new".to_string(), crate::drishti::ProjectorInit::Dir(d) => d.display().to_string() }});
        }
        v
    }
}

/// What a run tells its caller while it works.
#[derive(Debug, Clone)]
pub enum Event {
    Log(String),
    /// an optimizer step finished: `loss` is the mean over its conversations, before the update
    /// `aux`: on an upcycled model, the mean load-balancing loss of the step (1 when the router spreads the tokens
    /// evenly), which `loss` includes times [`crate::model::MOE_AUX_COEF`]
    Step { step: usize, total: usize, loss: f64, lr: f64, eta_seconds: f64, aux: Option<f64> },
    Eval { step: usize, loss: f64 },
    Checkpoint { step: usize, dir: PathBuf },
    /// the activation cache is being filled
    Cache { done: usize, total: usize },
}

/// The outcome of [`train`].
#[derive(Debug, Clone)]
pub struct TrainReport {
    pub out: PathBuf,
    pub steps_done: usize,
    pub total_steps: usize,
    /// true when a stop request ended the run early (a checkpoint was written)
    pub stopped: bool,
    /// the loss of every step taken in this process (before its update)
    pub losses: Vec<f64>,
    pub eval_loss: Option<f64>,
    pub train_examples: usize,
    pub eval_examples: usize,
    pub trainable_params: u64,
    pub seconds: f64,
    pub tokens_seen: u64,
    pub cache_hits: usize,
    pub cache_misses: usize,
    pub cache_bytes: u64,
    /// the lower blocks were never loaded (the cache was complete) or were freed after filling it
    pub lower_in_memory: bool,
    pub peak_rss_bytes: Option<u64>,
    /// what layer streaming copied (None: not streamed)
    pub stream: Option<StreamStats>,
    /// the time budget (`hours`) ended the run before its last step (the adapter was saved)
    pub budget_stopped: bool,
    /// the gate's measurements (`gate`), as written to `gate.json`
    pub gate: Option<Value>,
}

/// The gate's file in the output folder.
pub const GATE_FILE: &str = "gate.json";

/// A test hook: the micro-step with this number fails, after its backward pass, as if the device had run out of
/// memory (`usize::MAX`: never), [`INJECT_OOM_TIMES`] times. One failure is retried and must give the run it would
/// have had; two end the run.
pub static INJECT_OOM: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(usize::MAX);
pub static INJECT_OOM_TIMES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(1);
/// A test hook: the micro-step with this number fails while its gradients are being added into the step's sums,
/// after the first [`INJECT_COMMIT_AFTER`] parts (once; `usize::MAX`: never).
pub static INJECT_COMMIT_OOM: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(usize::MAX);
pub static INJECT_COMMIT_AFTER: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(3);

/// Whether `e` is a device's out-of-memory error (CUDA's or cuBLAS's, as candle and cudarc word them, or Metal's).
/// Not sticky on CUDA: the context stays usable, so the micro-step can run again.
pub fn is_out_of_memory(e: &anyhow::Error) -> bool {
    let t = format!("{e:#}");
    t.contains("CUDA_ERROR_OUT_OF_MEMORY") || t.contains("CUBLAS_STATUS_ALLOC_FAILED") || t.contains("out of memory") && (t.contains("CUDA") || t.contains("cuda") || t.contains("Metal"))
}

fn first_line(e: &anyhow::Error) -> String {
    format!("{e:#}").lines().next().unwrap_or("").chars().take(160).collect()
}

/// A run of at most this many steps reports every step's loss, whatever `logging_steps` says.
pub const SHORT_RUN_STEPS: usize = 50;

/// The process's peak resident memory (Linux `VmHWM`), when the OS says.
pub fn peak_rss_bytes() -> Option<u64> {
    let s = std::fs::read_to_string("/proc/self/status").ok()?;
    let kb: u64 = s.lines().find(|l| l.starts_with("VmHWM:"))?.split_whitespace().nth(1)?.parse().ok()?;
    Some(kb * 1024)
}

fn splitmix(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// A permutation of `0..n` that depends only on `(seed, salt)` (Fisher–Yates).
pub fn permutation(seed: u64, salt: u64, n: usize) -> Vec<usize> {
    let mut state = seed ^ salt.wrapping_mul(0xC2B2_AE3D_27D4_EB4F) ^ 0x51_7C_C1_B7_27_22_0A_95;
    let mut v: Vec<usize> = (0..n).collect();
    for i in (1..n).rev() {
        let j = (splitmix(&mut state) % (i as u64 + 1)) as usize;
        v.swap(i, j);
    }
    v
}

// ---------------------------------------------------------------------------------------------------------------------
// the activation cache
// ---------------------------------------------------------------------------------------------------------------------

/// The hidden states entering the first trained block, one file per conversation, keyed by its token ids.
///
/// The folder's `manifest.json` records what the states depend on — the model's files, the first trained block and
/// the base dtype — and a cache made for something else is refused, not reused. A state is stored as f32, exactly as
/// computed, so a run reading the cache has the same losses as one computing the states.
pub struct ActCache {
    dir: PathBuf,
    pub hits: usize,
    pub misses: usize,
    pub bytes_written: u64,
}

/// What the cached states depend on: the config, each weight file's name, size and first mebibyte, the first trained
/// block and the base dtype.
pub fn cache_fingerprint(model_dir: &Path, first_trained: usize, base_dtype: BaseDtype) -> Result<Value> {
    use std::io::Read as _;
    let mut weights = Vec::new();
    for f in model::weight_files(model_dir)? {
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
        weights.push(json!({"file": f.file_name().and_then(|n| n.to_str()), "bytes": file.metadata()?.len(), "head_sha256": format!("{:x}", Sha256::digest(&head[..n]))}));
    }
    let config = std::fs::read(model_dir.join("config.json"))?;
    Ok(json!({"format": 1, "config_sha256": format!("{:x}", Sha256::digest(&config)), "weights": weights,
              "first_trained_block": first_trained, "base_dtype": base_dtype.as_str()}))
}

impl ActCache {
    /// Open (or start) a cache folder for `fingerprint`.
    pub fn open(dir: &Path, fingerprint: &Value) -> Result<Self> {
        std::fs::create_dir_all(dir).with_context(|| format!("{}", dir.display()))?;
        let manifest = dir.join("manifest.json");
        match std::fs::read_to_string(&manifest) {
            Ok(text) => {
                let have: Value = serde_json::from_str(&text).with_context(|| format!("{}", manifest.display()))?;
                if &have != fingerprint {
                    bail!("the activation cache in {} was made for another model, base dtype or number of trained blocks; choose another folder or delete this one", dir.display());
                }
            }
            Err(_) => std::fs::write(&manifest, serde_json::to_string_pretty(fingerprint)?)?,
        }
        Ok(Self { dir: dir.to_path_buf(), hits: 0, misses: 0, bytes_written: 0 })
    }

    fn path(&self, tokens: &[u32]) -> PathBuf {
        // FNV-1a over the ids; the file also holds the ids, so a clash is detected, never used
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for t in tokens {
            for b in t.to_le_bytes() {
                h = (h ^ b as u64).wrapping_mul(0x0000_0100_0000_01B3);
            }
        }
        self.dir.join(format!("{h:016x}-{}.safetensors", tokens.len()))
    }

    pub fn has(&self, tokens: &[u32]) -> bool {
        self.path(tokens).exists()
    }

    pub fn get(&mut self, tokens: &[u32], dev: &Device) -> Result<Option<Tensor>> {
        let p = self.path(tokens);
        if !p.exists() {
            return Ok(None);
        }
        let mut t = candle_core::safetensors::load(&p, dev).with_context(|| format!("{}", p.display()))?;
        let ids: Vec<u32> = t.remove("tokens").ok_or_else(|| anyhow!("{}: no tokens", p.display()))?.to_vec1()?;
        if ids != tokens {
            return Ok(None);
        }
        self.hits += 1;
        Ok(Some(t.remove("h").ok_or_else(|| anyhow!("{}: no hidden state", p.display()))?))
    }

    /// Compute the states of `examples` without ever holding the frozen part in memory: the embeddings first, then
    /// one block at a time — load it, pass every conversation's state through it (the states wait on disk in
    /// `filling/`), drop it. Memory: the embeddings or one block, plus one conversation. The states are the same bits
    /// as [`LlamaModel::lower`] computes with everything loaded: the same operations in the same order.
    pub fn fill(&mut self, model_dir: &Path, dtype: BaseDtype, dev: &Device, first_trained: usize, examples: &[&Example], on_event: &mut dyn FnMut(Event)) -> Result<()> {
        let work = self.dir.join("filling");
        // a fill that was interrupted starts again: half-way states are of no use
        std::fs::remove_dir_all(&work).ok();
        std::fs::create_dir_all(&work)?;
        let part = |i: usize| work.join(format!("{i}.safetensors"));
        let save = |i: usize, h: &Tensor| -> Result<()> { Ok(candle_core::safetensors::save(&HashMap::from([("h".to_string(), h.clone())]), part(i))?) };
        // per conversation: the embeddings pass, then one pass per frozen block
        let passes_per_example = 1 + first_trained;
        let total = examples.len() * passes_per_example;
        let mut done = 0;
        let mut tick = |on_event: &mut dyn FnMut(Event)| {
            done += 1;
            if done % 16 == 0 || done == total {
                on_event(Event::Cache { done, total });
            }
        };
        {
            let embeddings = LlamaModel::load_parts(model_dir, dtype, dev, 0..0, true, false)?;
            for (i, ex) in examples.iter().enumerate() {
                save(i, &embeddings.embed_tokens(&ex.tokens)?)?;
                tick(on_event);
            }
        }
        for block in 0..first_trained {
            let one = LlamaModel::load_parts(model_dir, dtype, dev, block..block + 1, false, false)?;
            for i in 0..examples.len() {
                let h = candle_core::safetensors::load(part(i), dev)?.remove("h").ok_or_else(|| anyhow!("{}: no state", part(i).display()))?;
                save(i, &one.frozen_blocks(&h, block..block + 1)?)?;
                tick(on_event);
            }
        }
        for (i, ex) in examples.iter().enumerate() {
            let h = candle_core::safetensors::load(part(i), dev)?.remove("h").ok_or_else(|| anyhow!("{}: no state", part(i).display()))?;
            self.put(&ex.tokens, &h)?;
        }
        std::fs::remove_dir_all(&work).ok();
        Ok(())
    }

    pub fn put(&mut self, tokens: &[u32], h: &Tensor) -> Result<()> {
        let p = self.path(tokens);
        let tmp = p.with_extension("tmp");
        let map: HashMap<String, Tensor> = [("h".to_string(), h.to_dtype(DType::F32)?), ("tokens".to_string(), Tensor::from_vec(tokens.to_vec(), (tokens.len(),), h.device())?)].into();
        candle_core::safetensors::save(&map, &tmp)?;
        self.bytes_written += std::fs::metadata(&tmp)?.len();
        std::fs::rename(&tmp, &p)?;
        self.misses += 1;
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// data
// ---------------------------------------------------------------------------------------------------------------------

/// The tokenised training and held-out conversations of a run.
#[derive(Debug, Clone)]
pub struct Data {
    pub train: Vec<Example>,
    pub eval: Vec<Example>,
    /// what was left out or cut, for the log
    pub notes: Vec<String>,
}

/// Read, tokenise and split the data as `settings` says.
pub fn prepare_data(s: &TrainSettings) -> Result<Data> {
    let tok = ChatTokenizer::load(&s.model, s.chat_template.as_deref())?;
    let mut notes = Vec::new();
    // Drishti: the pictures' tokens and how many rows each takes
    let vision = match &s.vision {
        Some(v) => {
            let info = crate::drishti::EncoderInfo::from_dir(&v.encoder)?;
            let pool = match &v.projector {
                crate::drishti::ProjectorInit::Dir(d) => crate::drishti::read_config(d)?["pool"].as_u64().ok_or_else(|| anyhow!("{}: no pool", d.display()))? as usize,
                crate::drishti::ProjectorInit::New => v.pool,
            };
            Some((crate::drishti::ImageTokens::of(&tok)?, info.rows(pool)))
        }
        None => None,
    };
    let mut load = |path: &Path| -> Result<Vec<Example>> {
        if let Some((it, rows)) = vision {
            let (rows_read, bad) = chatdata::read_jsonl_images(path, s.data_format)?;
            if !bad.is_empty() {
                notes.push(format!("{}: {} unreadable rows left out (line {}: {})", path.display(), bad.len(), bad[0].0, bad[0].1));
            }
            let (mut examples, mut skipped, mut cut, mut pictures) = (Vec::new(), Vec::new(), 0usize, 0usize);
            for (i, (r, imgs)) in rows_read.iter().enumerate() {
                match tok.encode_with_images(r, imgs, &it, rows, s.max_len, s.score_everything) {
                    Ok(ex) => {
                        if ex.images.len() < imgs.len() || ex.tokens.len() == s.max_len {
                            cut += 1;
                        }
                        pictures += ex.images.len();
                        examples.push(ex);
                    }
                    Err(e) => skipped.push(format!("conversation {}: {e}", i + 1)),
                }
            }
            if !skipped.is_empty() {
                notes.push(format!("{}: {} conversations left out ({})", path.display(), skipped.len(), skipped.iter().take(5).cloned().collect::<Vec<_>>().join("; ")));
            }
            if cut > 0 {
                notes.push(format!("{}: {cut} conversations reach the {}-token cap and were cut there (a picture the cut reaches is left out whole)", path.display(), s.max_len));
            }
            notes.push(format!("{}: {} conversations, {pictures} pictures of {rows} rows each", path.display(), examples.len()));
            if examples.is_empty() {
                bail!("{}: no usable conversation", path.display());
            }
            return Ok(examples);
        }
        let (records, bad) = chatdata::read_jsonl(path, s.data_format)?;
        if !bad.is_empty() {
            notes.push(format!("{}: {} unreadable rows left out (line {}: {})", path.display(), bad.len(), bad[0].0, bad[0].1));
        }
        let t = chatdata::tokenize(&tok, &records, s.max_len, s.score_everything);
        if t.skipped_count > 0 {
            notes.push(format!("{}: {} conversations left out ({})", path.display(), t.skipped_count, t.skipped.join("; ")));
        }
        if t.truncated > 0 {
            notes.push(format!("{}: {} conversations reach the {}-token cap and were cut there", path.display(), t.truncated, s.max_len));
        }
        if t.examples.is_empty() {
            bail!("{}: no usable conversation", path.display());
        }
        Ok(t.examples)
    };
    let all = load(&s.data)?;
    let (train, eval) = match &s.eval_data {
        Some(p) => (all, load(p)?),
        None => {
            let n = all.len();
            let held = if s.val_split > 0.0 && n >= 2 { ((n as f64 * s.val_split).round() as usize).clamp(1, n - 1) } else { 0 };
            let order = permutation(s.seed, 0xE7A1, n);
            let is_eval: std::collections::HashSet<usize> = order[n - held..].iter().copied().collect();
            let (mut tr, mut ev) = (Vec::new(), Vec::new());
            for (i, ex) in all.into_iter().enumerate() {
                if is_eval.contains(&i) { ev.push(ex) } else { tr.push(ex) }
            }
            (tr, ev)
        }
    };
    Ok(Data { train, eval, notes })
}

/// Optimizer steps for `n` conversations: `ceil(ceil(n · epochs) / accumulation)`, capped by `max_steps`.
pub fn total_steps(n: usize, epochs: f64, accumulation: usize, max_steps: Option<usize>) -> usize {
    total_units_steps((n as f64 * epochs).ceil() as usize, accumulation, max_steps)
}

/// Optimizer steps for a run of `units` units (conversations, or packed sequences): `ceil(units / accumulation)`,
/// capped by `max_steps`.
pub fn total_units_steps(units: usize, accumulation: usize, max_steps: Option<usize>) -> usize {
    let steps = units.div_ceil(accumulation.max(1)).max(1);
    max_steps.map_or(steps, |m| steps.min(m.max(1)))
}

/// The training units (each a list of indices into `data.train`) of optimizer step `step` (0-based) of a run with
/// these settings: what a run and its resumption both take at that step.
pub fn step_batch(s: &TrainSettings, data: &Data, step: usize) -> Vec<Vec<usize>> {
    let lens: Vec<usize> = data.train.iter().map(|e| e.tokens.len()).collect();
    Schedule::new(&lens, s.seed, s.epochs, s.max_len, s.pack).step_units(step, s.accumulation).into_iter().map(<[usize]>::to_vec).collect()
}

// ---------------------------------------------------------------------------------------------------------------------
// the run
// ---------------------------------------------------------------------------------------------------------------------

/// The conversations of one pass, end to end, and how they lie ([`PassLayout`]).
struct Pass {
    examples: Vec<Example>,
    layout: PassLayout,
    tokens: Vec<u32>,
    supervised: Vec<bool>,
}

impl Pass {
    /// The pass of `units` (each a sequence: indices into `pool`).
    fn of(pool: &[Example], units: &[Vec<usize>]) -> Pass {
        let examples: Vec<Example> = units.iter().flatten().map(|i| pool[*i].clone()).collect();
        let layout = PassLayout { seqs: units.iter().map(|u| u.iter().map(|i| pool[*i].tokens.len()).collect()).collect() };
        let tokens = examples.iter().flat_map(|e| e.tokens.iter().copied()).collect();
        let supervised = examples.iter().flat_map(|e| e.supervised.iter().copied()).collect();
        Pass { examples, layout, tokens, supervised }
    }
}

/// What a pass gives the step: the sum of its conversations' losses, their mean router loss, its tokens and
/// conversations, and its gradients.
struct PassOut {
    value: f64,
    aux: Option<f64>,
    tokens: u64,
    conversations: usize,
    grads: candle_core::backprop::GradStore,
    extra: Vec<(Var, Tensor)>,
    /// the forward pass (to the loss) and the backward pass (the replays included), seconds
    forward_s: f64,
    backward_s: f64,
}

/// A loaded model with its adapters, optimizer and data: what `train` and `find_lr` both drive.
struct Runner {
    model: LlamaModel,
    names: Vec<String>,
    vars: Vec<Var>,
    opt: AdamWState,
    data: Data,
    cache: Option<ActCache>,
    seed: u64,
    accumulation: usize,
    max_grad_norm: f64,
    /// the run's training units in order: conversations, or packed sequences of them
    sched: Schedule,
    /// units per pass through the blocks (lowered for the rest of the run after a pass runs out of device memory)
    seqs_per_pass: usize,
    /// pack the held-out conversations too (the same mean, fewer passes)
    pack_eval: bool,
    /// turn [`crate::model::OFFLOAD_CHECKPOINTS`] on at the first out-of-memory error
    offload_auto: bool,
    max_len: usize,
    tokens_seen: u64,
    lower_in_memory: bool,
    /// the last step's mean load-balancing loss (an upcycled model only)
    last_aux: Option<f64>,
    /// the data is a private dataset (crate::private_data): the adapter is marked `prastara_private`
    private: bool,
    /// where each micro-step's memory high-water marks go on CUDA (`AM2_MEM_TRACE`, else `<out>/memory-trace.log`)
    mem_trace: Option<PathBuf>,
    lisa: Option<LisaRun>,
    /// each trainable variable's block (None: the loop's gates, which are no block's)
    var_block: Vec<Option<usize>>,
    /// lines for the log from inside a step (LISA's samples)
    pending: Vec<String>,
    /// keys written into the adapter's config beside PEFT's (`prastara_native`, `prastara_branch`)
    extra_config: Value,
    /// Drishti: the projector, the features and the picture tokens
    vision: Option<VisionRun>,
}

/// A run with pictures (see [`crate::drishti`]).
struct VisionRun {
    proj: crate::drishti::Projector,
    features: crate::drishti::FeatureCache,
    tokens: crate::drishti::ImageTokens,
    /// the LoRA settings the adapter is saved with (None: no LoRA trains, none is saved)
    lora: Option<LoraSpec>,
    /// written into projector.json
    meta: Value,
}

struct LisaRun {
    settings: Lisa,
    /// the blocks that carry adapters
    candidates: Vec<usize>,
    /// the interval sampled now, and its blocks
    current: Option<(usize, Vec<usize>)>,
}

/// The block an adapter variable belongs to, from its name (`…layers.N.…`), as Soup finds a parameter's layer.
fn block_of(name: &str) -> Option<usize> {
    let rest = &name[name.find("layers.")? + "layers.".len()..];
    rest[..rest.find('.')?].parse().ok()
}

impl Runner {
    fn new(s: &TrainSettings, data: Data, on_event: &mut dyn FnMut(Event)) -> Result<Self> {
        let dev = Device::Cpu;
        let cfg = ModelConfig::load(&s.model)?;
        let first = s.lora.first_trained(cfg.num_hidden_layers);
        if let Some(n) = s.lora.train_layers {
            if n == 0 || n > cfg.num_hidden_layers {
                bail!("--train-layers {n}: the model has {} blocks; choose 1 to {}", cfg.num_hidden_layers, cfg.num_hidden_layers);
            }
        }
        let mut cache = match &s.cache_dir {
            Some(_) if first == 0 => {
                on_event(Event::Log("the activation cache is off: every block trains, so there is no frozen part to cache (use --train-layers N)".into()));
                None
            }
            Some(dir) => Some(ActCache::open(dir, &cache_fingerprint(&s.model, first, s.base_dtype)?)?),
            None => None,
        };
        // with the cache, the frozen blocks are never all in memory: what is missing is computed one block at a time
        let mut lower_in_memory = true;
        if let Some(c) = cache.as_mut() {
            let missing: Vec<&Example> = data.train.iter().chain(&data.eval).filter(|ex| !c.has(&ex.tokens)).collect();
            if missing.is_empty() {
                on_event(Event::Log(format!("activation cache complete: blocks 0 to {} were not loaded", first - 1)));
            } else {
                c.fill(&s.model, s.base_dtype, &dev, first, &missing, on_event)?;
                on_event(Event::Log(format!("activation cache filled block by block ({} states, {:.1} MB): never more than one of the {first} frozen blocks was in memory",
                                            c.misses, c.bytes_written as f64 / 1e6)));
            }
            lower_in_memory = false;
        }
        let devs = open_devices(&s.devices)?;
        let skip = if cache.is_some() { first } else { 0 };
        let mut model = match s.stream_layers {
            Some(mode) => {
                let opts = StreamOptions { mode, buffers: s.stream_buffers, cache_root: s.stream_cache.clone() };
                LlamaModel::load_streamed(&s.model, s.base_dtype, &devs, skip..cfg.num_hidden_layers, skip == 0, true, &opts, &mut |l| on_event(Event::Log(l)))?
            }
            None => LlamaModel::load_parts_on(&s.model, s.base_dtype, &devs, skip..cfg.num_hidden_layers, skip == 0, true)?,
        };
        if let (Some(_), Some(note)) = (s.stream_layers, crate::layer_stream::host_memory_note()) {
            on_event(Event::Log(format!("host memory after the streamed load: {note}")));
        }
        // Drishti: the text model's LoRA is a loaded adapter (frozen unless --train-lora), a fresh one (--train-lora), or
        // none; every block is in the trained part, so the gradient reaches the projector
        let mut lora_trains = true;
        let mut vision_lora: Option<LoraSpec> = None;
        match &s.vision {
            None => model.add_lora(&s.lora)?,
            Some(v) => {
                if let Some(a) = &v.adapter {
                    let spec = model.load_adapter(a).with_context(|| format!("the adapter {}", a.display()))?;
                    on_event(Event::Log(format!("adapter {} on the text model (rank {}, {} trained blocks){}", a.display(), spec.r,
                                                cfg.num_hidden_layers - model.first_trained(), if v.train_lora { ", trained along" } else { ", frozen" })));
                    if v.train_lora {
                        vision_lora = Some(spec);
                    } else {
                        model.set_active_blocks(Some(&[]));
                        lora_trains = false;
                    }
                } else if v.train_lora {
                    model.add_lora(&s.lora)?;
                    vision_lora = Some(s.lora.clone());
                } else {
                    lora_trains = false;
                }
                model.set_first_trained(0);
            }
        }
        if s.branch.is_some() && model.cfg.loop_.is_some() {
            model.freeze_loop_gates();
            on_event(Event::Log("branch: the loop's gates stay the root's (every expert shares the loop merge-branches ships)".into()));
        }
        if let Some(f) = s.native {
            model.set_native(f)?;
            on_event(Event::Log(format!("native {}: the feed-forward of every block runs rounded (W + s·BA, then {}), the gradient passes straight through; attention, norms and embeddings stay {}",
                                        f.as_str(), f.as_str(), s.base_dtype.as_str())));
        }
        if s.stream_layers.is_some() && !s.gradient_checkpointing {
            on_event(Event::Log("layer streaming turns gradient checkpointing on: the backward pass replays each block from its streamed weights".into()));
        }
        model.set_checkpointing(s.gradient_checkpointing || s.stream_layers.is_some());
        model::OFFLOAD_CHECKPOINTS.store(s.offload_checkpoints == Some(true) && (s.gradient_checkpointing || s.stream_layers.is_some()), std::sync::atomic::Ordering::Relaxed);
        #[cfg(feature = "cuda")]
        candle_core::cuda::set_gemm_reduced_precision_f32(s.tf32);
        if s.tf32 {
            on_event(Event::Log("TF32 products: the f32 matrix products use the tensor cores (not bit-exact)".into()));
        }
        let (mut names, mut vars): (Vec<String>, Vec<Var>) = if lora_trains { model.lora_vars().into_iter().unzip() } else { (Vec::new(), Vec::new()) };
        let vision = match &s.vision {
            Some(v) => {
                let info = crate::drishti::EncoderInfo::from_dir(&v.encoder)?;
                let proj = match &v.projector {
                    crate::drishti::ProjectorInit::New => {
                        let mid = v.mid.unwrap_or(cfg.hidden_size);
                        crate::drishti::Projector::new(info.pooled_width(v.pool), mid, cfg.hidden_size, v.pool, s.seed, model.device())?
                    }
                    crate::drishti::ProjectorInit::Dir(d) => crate::drishti::Projector::load(d, model.device())?,
                };
                if proj.out_dim != cfg.hidden_size || proj.in_dim != info.pooled_width(proj.pool) {
                    bail!("the projector maps {} values to {}; this encoder pooled {} x {} gives {} and the text model takes {}", proj.in_dim, proj.out_dim,
                          proj.pool, proj.pool, info.pooled_width(proj.pool), cfg.hidden_size);
                }
                let mut features = crate::drishti::FeatureCache::open_with(&v.feature_cache.clone().unwrap_or_else(crate::drishti::default_feature_root), &v.encoder,
                                                                           crate::drishti::FeatureLayout::for_run(v, proj.pool))?;
                let images: Vec<PathBuf> = data.train.iter().chain(&data.eval).flat_map(|e| e.images.iter().cloned()).collect();
                let filled = features.fill(&images, v.encoder_exe.as_deref(), v.encoder_threads, &mut |l| on_event(Event::Log(l)))?;
                if let Some((p, why)) = filled.skipped.first() {
                    bail!("{} pictures could not be encoded (the first, {}: {why}); fix or drop their rows (drishti-encode lists them)", filled.skipped.len(), p.display());
                }
                let tokens = crate::drishti::ImageTokens::of(&ChatTokenizer::load(&s.model, s.chat_template.as_deref())?)?;
                on_event(Event::Log(format!("Drishti: {} pictures, {} rows each ({}x{} grid of {}-wide features pooled {}x{}), a {}-{}-{} projector of {} parameters{}",
                                            images.len(), info.rows(proj.pool), info.grid, info.grid, info.width, proj.pool, proj.pool, proj.in_dim, proj.mid, proj.out_dim,
                                            proj.params(), if lora_trains { " and the LoRA" } else { "; the text model is frozen" })));
                let meta = json!({"encoder": {"dir": v.encoder.display().to_string(), "image_size": info.image_size, "patch": info.patch, "grid": info.grid,
                                              "width": info.width, "fingerprint": crate::drishti::encoder_fingerprint(&v.encoder)?},
                                  "rows_per_image": info.rows(proj.pool), "image_tokens": tokens.to_json(), "base_model": s.model.display().to_string(),
                                  "adapter": v.adapter.as_ref().map(|a| a.display().to_string()), "lora_trained": lora_trains});
                for (n, var) in proj.vars() {
                    names.push(n);
                    vars.push(var);
                }
                Some(VisionRun { proj, features, tokens, lora: vision_lora, meta })
            }
            None => None,
        };
        let var_block: Vec<Option<usize>> = names.iter().map(|n| if n.starts_with("projector.") { None } else { block_of(n) }).collect();
        let lisa = s.lisa.map(|l| {
            let candidates: Vec<usize> = (first..cfg.num_hidden_layers).collect();
            on_event(Event::Log(format!("LISA: {} of the {} blocks with adapters train at a time, sampled anew every {} steps (seed {})",
                                        l.layers.min(candidates.len()), candidates.len(), l.interval, l.seed)));
            LisaRun { settings: l, candidates, current: None }
        });
        let mut params = ParamsAdamW::default();
        params.lr = s.lr;
        params.weight_decay = s.weight_decay;
        let opt = AdamWState::new(vars.clone(), params).map_err(|e| anyhow!("{e}"))?;
        let lens: Vec<usize> = data.train.iter().map(|e| e.tokens.len()).collect();
        let sched = Schedule::new(&lens, s.seed, s.epochs, s.max_len, s.pack);
        Ok(Self { model, names, vars, opt, data, cache, seed: s.seed, accumulation: s.accumulation, max_grad_norm: s.max_grad_norm, sched,
                  seqs_per_pass: s.seqs_per_pass.clamp(1, s.accumulation.max(1)), pack_eval: s.pack || s.seqs_per_pass > 1, max_len: s.max_len,
                  offload_auto: s.offload_checkpoints.is_none() && (s.gradient_checkpointing || s.stream_layers.is_some()),
                  tokens_seen: 0, lower_in_memory, last_aux: None, private: false,
                  mem_trace: std::env::var_os("AM2_MEM_TRACE").map(PathBuf::from).or_else(|| Some(s.out.join("memory-trace.log"))), lisa, var_block,
                  pending: Vec::new(), vision, extra_config: json!({}) })
    }

    /// The step-0 check: before any step, the model with its fresh adapters (B = 0) gives the root's logits exactly
    /// (bit for bit) on the first conversation's first [`STEP0_TOKENS`] tokens. Natively, the root is the rounded one.
    fn step0_check(&self) -> Result<String> {
        if self.cache.is_some() || self.vision.is_some() {
            return Ok("step-0 check skipped (the lower blocks are cached, or pictures lead the input)".into());
        }
        let ex = self.data.train.first().ok_or_else(|| anyhow!("no conversation to train on"))?;
        let tokens = &ex.tokens[..ex.tokens.len().min(STEP0_TOKENS)];
        let bits = |t: Tensor| -> Result<Vec<u32>> { Ok(t.flatten_all()?.to_dtype(DType::F32)?.to_vec1::<f32>()?.into_iter().map(f32::to_bits).collect()) };
        let with = bits(self.model.forward(tokens, &Ctx::inference())?)?;
        let root = bits(self.model.forward(tokens, &Ctx::root())?)?;
        let differ = with.iter().zip(&root).filter(|(a, b)| a != b).count();
        if differ > 0 {
            bail!("step-0 check failed: before training, the model with its adapters differs from the root in {differ} of {} logits \
                   (a fresh adapter's B must be zero)", with.len());
        }
        Ok(format!("step-0 check: the model before training gives the root's logits exactly ({} tokens, {} logits)", tokens.len(), with.len()))
    }

    /// Seconds an optimizer step takes, measured on two passes of the first units (the second counts: the first warms
    /// the caches). Their gradients are thrown away; nothing of the run changes.
    fn probe_step_seconds(&mut self) -> Result<f64> {
        let n = self.seqs_per_pass.min(self.accumulation).max(1).min(self.sched.total().max(1));
        let units: Vec<Vec<usize>> = (0..n).map(|j| self.sched.unit(j).to_vec()).collect();
        let mut last = 0.0;
        for _ in 0..2 {
            let t = Instant::now();
            let o = self.micro(0, 0, &units, 0.0)?;
            drop(o);
            last = t.elapsed().as_secs_f64();
        }
        Ok(last * self.accumulation.div_ceil(n) as f64)
    }

    /// The gate suite on the model as it is now.
    fn gate_run(&self, s: &TrainSettings, suite: &crate::regress::Suite, on_event: &mut dyn FnMut(Event), should_stop: &dyn Fn() -> bool)
                -> Result<Vec<crate::regress::TestResult>> {
        let tok = ChatTokenizer::load(&s.model, s.chat_template.as_deref())?;
        crate::regress::run_loaded(&self.model, tok, suite, s.max_len, &mut |l| on_event(Event::Log(format!("gate: {l}"))), should_stop)
    }

    /// LISA: the blocks of the interval step `step` is in. Moving to a new interval clears the moments of the blocks
    /// that stop training and starts those that begin again from zero (`restart`; off when a resumed run takes up the
    /// interval its checkpoint was in, whose moments it has just restored).
    fn lisa_select(&mut self, step: usize, restart: bool) -> Result<()> {
        let Some(l) = self.lisa.as_mut() else { return Ok(()) };
        let interval = step / l.settings.interval;
        if l.current.as_ref().is_some_and(|(c, _)| *c == interval) {
            return Ok(());
        }
        let new = lisa_sample(l.settings.seed, interval, &l.candidates, l.settings.layers);
        let old = l.current.take().map(|(_, b)| b);
        if restart {
            for (slot, b) in self.var_block.iter().enumerate() {
                let Some(b) = b else { continue };
                let (was, now) = (old.as_ref().is_some_and(|o| o.contains(b)), new.contains(b));
                if was && !now {
                    self.opt.clear_slot(slot).map_err(|e| anyhow!("{e}"))?;
                } else if now && !was {
                    self.opt.restart_slot(slot).map_err(|e| anyhow!("{e}"))?;
                }
            }
        }
        self.model.set_active_blocks(Some(&new));
        let until = (interval + 1) * l.settings.interval;
        self.pending.push(format!("LISA: blocks {new:?} train for steps {} to {until}", interval * l.settings.interval + 1));
        l.current = Some((interval, new));
        Ok(())
    }

    /// Drishti: the input rows of `tokens` (the conversations `examples`, end to end): the embeddings, each
    /// image-pad row replaced by the projector's row of its picture. A pass without pictures is its embeddings.
    fn vision_rows(&self, tokens: &[u32], examples: &[Example]) -> Result<Tensor> {
        let v = self.vision.as_ref().expect("a run with pictures");
        let h = self.model.embed_tokens(tokens)?;
        let images: Vec<&PathBuf> = examples.iter().flat_map(|e| e.images.iter()).collect();
        if images.is_empty() {
            if tokens.contains(&v.tokens.pad) {
                bail!("an image-pad token without a picture");
            }
            return Ok(h);
        }
        let x = v.features.pooled(&images, v.proj.pool, v.proj.w1.as_tensor().device())?;
        crate::drishti::splice_rows(&h, &v.proj.forward(&x)?, tokens, v.tokens.pad)
    }

    fn hidden(&mut self, ex: &Example) -> Result<Tensor> {
        if self.vision.is_some() {
            return self.vision_rows(&ex.tokens, std::slice::from_ref(ex));
        }
        if let Some(c) = self.cache.as_mut() {
            return c.get(&ex.tokens, self.model.device())?.ok_or_else(|| anyhow!("a hidden state is missing from the activation cache (was the folder changed during the run?)"));
        }
        self.model.lower(&ex.tokens)
    }

    /// The hidden state entering the first trained block for a pass: each conversation's cached state end to end, or
    /// the lower blocks run once over the whole pass (a block-diagonal mask: the same states).
    fn hidden_pass(&mut self, pass: &Pass) -> Result<Tensor> {
        if self.vision.is_some() {
            return self.vision_rows(&pass.tokens, &pass.examples);
        }
        if pass.examples.len() == 1 {
            return self.hidden(&pass.examples[0]);
        }
        if self.cache.is_some() {
            let parts = pass.examples.iter().map(|e| self.hidden(e)).collect::<Result<Vec<_>>>()?;
            return Ok(Tensor::cat(&parts, 0)?);
        }
        self.model.lower_packed(&pass.tokens, &pass.layout)
    }

    /// One pass through the blocks: units `m .. m + n` of the run (conversations, or packed sequences), all together.
    /// Its loss is the sum of each conversation's own, so the step divides by its conversations; the gradients are as
    /// the backward pass left them (the graph's store and the checkpoint replays' parts, no copies). Nothing of the
    /// run's state changes here, so a pass that fails can be run again.
    fn micro(&mut self, step: usize, m: usize, units: &[Vec<usize>], lr: f64) -> Result<PassOut> {
        let n = units.len();
        let pass = Pass::of(&self.data.train, units);
        let t0 = Instant::now();
        let h = self.hidden_pass(&pass)?;
        let mut dropout_seed = self.seed ^ (m as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let ctx = Ctx::train(splitmix(&mut dropout_seed));
        let loss = self.model.loss_packed(&h, &pass.layout, &pass.tokens, &pass.supervised, &ctx)?;
        let value = loss.to_scalar::<f32>()? as f64;
        let forward_s = t0.elapsed().as_secs_f64();
        if !value.is_finite() {
            bail!("the loss became {value} at step {} (rate {lr:.3e}): lower the learning rate", step + 1);
        }
        let t1 = Instant::now();
        let grads = loss.backward()?;
        self.model.wait()?;
        let backward_s = t1.elapsed().as_secs_f64();
        let hook = INJECT_OOM.load(std::sync::atomic::Ordering::Relaxed);
        if (m..m + n).contains(&hook) {
            if INJECT_OOM_TIMES.fetch_sub(1, std::sync::atomic::Ordering::Relaxed) <= 1 {
                INJECT_OOM.store(usize::MAX, std::sync::atomic::Ordering::Relaxed);
            }
            bail!("injected for a test: DriverError(CUDA_ERROR_OUT_OF_MEMORY, \"out of memory\")");
        }
        // with checkpointing, the adapters inside a recomputed block get their gradient there
        let extra = self.model.take_checkpoint_grads();
        drop((loss, h));
        Ok(PassOut { value, aux: ctx.aux_loss(), tokens: pass.tokens.len() as u64, conversations: pass.examples.len(), grads, extra, forward_s, backward_s })
    }

    /// Add a micro-step's gradient parts into the step's sums, one part at a time, as the trainer always has (the
    /// extra memory is one variable's new sum). `added` records each `(slot, part)` for [`Runner::uncommit`].
    fn commit(&self, m: usize, sum: &mut [Option<Tensor>], grads: &candle_core::backprop::GradStore, extra: &[(Var, Tensor)],
              added: &mut Vec<(usize, Tensor)>) -> Result<()> {
        for (slot, var) in self.vars.iter().enumerate() {
            let id = var.as_tensor().id();
            for g in grads.get(var).into_iter().chain(extra.iter().filter(|(v, _)| v.as_tensor().id() == id).map(|(_, g)| g)) {
                if INJECT_COMMIT_OOM.load(std::sync::atomic::Ordering::Relaxed) == m && added.len() == INJECT_COMMIT_AFTER.load(std::sync::atomic::Ordering::Relaxed) {
                    INJECT_COMMIT_OOM.store(usize::MAX, std::sync::atomic::Ordering::Relaxed);
                    bail!("injected for a test: DriverError(CUDA_ERROR_OUT_OF_MEMORY, \"out of memory\")");
                }
                // the step's sums live in host memory: nothing the step keeps is allocated on a card mid-step, where it
                // would pin the pool chunks a pass fragmented (the first packed 56B-A5B run's pools reserved 15.5 GB for
                // 8 GB in use, and ran out of memory on that)
                let g = if g.device().is_cpu() { g.clone() } else { g.to_device(&Device::Cpu)? };
                let next = match &sum[slot] {
                    Some(acc) => (acc + &g)?,
                    None => g.clone(),
                };
                sum[slot] = Some(next);
                added.push((slot, g));
            }
        }
        Ok(())
    }

    /// Take back the parts a [`Runner::commit`] that failed half-way added (after the pools are trimmed, so the
    /// subtraction has room): exact for a slot that was empty before, one rounding of `(s + g) − g` otherwise. Only
    /// needed when the device runs out of memory while the gradients are being added up, after the whole micro-step.
    fn uncommit(sum: &mut [Option<Tensor>], before_empty: &[bool], added: Vec<(usize, Tensor)>) -> Result<()> {
        let mut first_part: Vec<bool> = before_empty.to_vec();
        let mut plan: Vec<(usize, Tensor, bool)> = Vec::with_capacity(added.len());
        for (slot, g) in added {
            let first = std::mem::replace(&mut first_part[slot], false);
            plan.push((slot, g, first));
        }
        for (slot, g, first) in plan.into_iter().rev() {
            let Some(s) = sum[slot].take() else { continue };
            // the slot's first part into an empty sum is the sum: dropping it is exact
            sum[slot] = if first { None } else { Some((s - g)?) };
        }
        Ok(())
    }

    /// After a pass ran out of device memory: everything it held dropped (the checkpoint replays' gradient parts),
    /// the devices waited for, and the step's running gradient sums moved to the host while the pools give back all
    /// they hold unused, then put back (fresh, contiguous allocations: the sums no longer pin pool chunks the failed
    /// pass had fragmented).
    fn release_after_oom(&mut self, sum: &mut [Option<Tensor>]) -> Result<()> {
        drop(self.model.take_checkpoint_grads());
        self.model.synchronize()?;
        let devs: Vec<Option<Device>> = sum.iter().map(|g| g.as_ref().map(|t| t.device().clone())).collect();
        for g in sum.iter_mut() {
            if let Some(t) = g.take() {
                *g = Some(t.to_device(&Device::Cpu)?);
            }
        }
        self.model.synchronize()?;
        for (g, d) in sum.iter_mut().zip(devs) {
            if let (Some(t), Some(d)) = (g.take(), d) {
                *g = Some(model::move_to(&t, &d)?);
            }
        }
        Ok(())
    }

    /// One optimizer step at rate `lr` over units `step·accumulation ..`, as many as `count`, `seqs_per_pass` of them
    /// a pass. Returns the mean loss over the step's conversations before the update (and the gradient is the mean
    /// over them too: one conversation's tokens weigh what they weigh unpacked). A loss that is not a number stops
    /// the run without touching the adapters.
    fn step(&mut self, step: usize, count: usize, lr: f64) -> Result<f64> {
        self.lisa_select(step, true)?;
        let mut sum: Vec<Option<Tensor>> = vec![None; self.vars.len()];
        let mut loss_sum = 0.0;
        let mut aux_sum: Option<f64> = None;
        let mut conversations = 0usize;
        let mut k = 0;
        while k < count {
            let m = step * self.accumulation + k;
            // a pass that runs out of device memory (anywhere in its forward or backward pass, a checkpoint replay
            // included, or while its gradients are added up) is thrown away whole and run once more after the pools
            // are trimmed, with half the sequences when it had several (and so for the rest of the run). The step's
            // sums take its gradients only after its backward pass has finished, so nothing is counted twice, and they
            // are added in place as always: no second set of gradients is held.
            let mut attempt = 0;
            let n = self.seqs_per_pass.min(count - k).max(1);
            // the passes this chunk of units runs as, each with the retries it has had. After an out-of-memory error
            // (and the release) a pass of several sequences becomes two of half as many (and so does the rest of the
            // run), a single sequence two passes of half its conversations each, down to single conversations; a single
            // conversation is tried once more, and a second failure ends the run.
            let mut plan: Vec<(Vec<Vec<usize>>, u32)> = vec![((m..m + n).map(|j| self.sched.unit(j).to_vec()).collect(), 0)];
            let (mut value, mut aux, mut tokens, mut convs) = (0.0f64, None::<f64>, 0u64, 0usize);
            let mut commit_s = 0.0f64;
            let mut phase_s = (0.0f64, 0.0f64);
            let mut p = 0;
            while p < plan.len() {
                let before_empty: Vec<bool> = sum.iter().map(Option::is_none).collect();
                let mut added = Vec::new();
                let (units, tries) = plan[p].clone();
                let tried = self.micro(step, m, &units, lr).and_then(|o| {
                    let t0 = Instant::now();
                    self.commit(m, &mut sum, &o.grads, &o.extra, &mut added)?;
                    commit_s += t0.elapsed().as_secs_f64();
                    phase_s.0 += o.forward_s;
                    phase_s.1 += o.backward_s;
                    Ok((o.value, o.aux, o.tokens, o.conversations))
                });
                match tried {
                    Ok((v, a, t, c)) => {
                        value += v;
                        if let Some(a) = a {
                            aux = Some(aux.unwrap_or(0.0) + a * c as f64);
                        }
                        tokens += t;
                        convs += c;
                        p += 1;
                        if p < plan.len() {
                            self.model.synchronize()?;
                        }
                    }
                    Err(e) if is_out_of_memory(&e) && (tries == 0 || units.len() > 1 || units[0].len() > 1) => {
                        let undone = added.len();
                        Self::uncommit(&mut sum, &before_empty, added)?;
                        let before = self.model.memory_now();
                        self.release_after_oom(&mut sum)?;
                        // auto: from the first out-of-memory error on, the checkpoints wait in host memory
                        let offloading = if self.offload_auto && !model::OFFLOAD_CHECKPOINTS.swap(true, std::sync::atomic::Ordering::Relaxed) {
                            "; the checkpointed inputs wait in host memory from now on"
                        } else {
                            ""
                        };
                        let what = if units.len() > 1 {
                            let half = units.len() / 2;
                            self.seqs_per_pass = self.seqs_per_pass.min(half).max(1);
                            plan.splice(p..p + 1, [(units[..half].to_vec(), 0), (units[half..].to_vec(), 0)]);
                            format!(" with {} sequences per pass instead of {} (for the rest of the run)", half, units.len())
                        } else if units[0].len() > 1 {
                            let c = &units[0];
                            let half = c.len() / 2;
                            plan.splice(p..p + 1, [(vec![c[..half].to_vec()], 0), (vec![c[half..].to_vec()], 0)]);
                            format!(" as two passes of {} and {} conversations (the sequence split between conversations)", half, c.len() - half)
                        } else {
                            plan[p].1 += 1;
                            String::new()
                        };
                        // what the cards hold now (not the high-water marks): after the release the reserve should be
                        // back near the use, which is the run's fixed state (adapters, moments, stream buffers)
                        let now = self.model.memory_now();
                        let pools = |v: &[(u64, u64)]| v.iter().enumerate().map(|(d, (u, r))| format!("dev{d} {} MiB reserved, {} MiB in use", r >> 20, u >> 20)).collect::<Vec<_>>().join("; ");
                        let again = if attempt == 0 { "trying it once more" } else { "trying again" };
                        attempt += 1;
                        let what = format!("{what}{offloading}");
                        let line = format!("step {} micro-step {m}{}: out of device memory ({}); its tensors dropped{}, the pools released{}, {again}{what}",
                            step + 1, if units.len() > 1 { format!(" (a pass of {})", units.len()) } else { String::new() }, first_line(&e),
                            if undone > 0 { format!(", {undone} gradient parts taken back") } else { String::new() },
                            if now.is_empty() { String::new() } else {
                                format!(" (now {}; before the release {})", pools(&now),
                                        before.iter().enumerate().map(|(d, (u, r))| format!("card {d}: {}/{} MiB reserved/in use", r >> 20, u >> 20)).collect::<Vec<_>>().join(", ")) });
                        // (train() says it even when the retry fails too and the step ends the run)
                        self.pending.push(line);
                    }
                    Err(e) => return Err(e),
                }
            }
            loss_sum += value;
            if let Some(a) = aux {
                aux_sum = Some(aux_sum.unwrap_or(0.0) + a);
            }
            conversations += convs;
            self.tokens_seen += tokens;
            // the backward pass's buffers are free now, and its gradients summed in host memory: wait for the devices
            // and let their pools give back everything unused (only the run's fixed state is alive between passes)
            let t_release = Instant::now();
            self.model.synchronize()?;
            let release_s = t_release.elapsed().as_secs_f64();
            let marks = self.model.memory_marks(true);
            let after = self.model.memory_now();
            if let Some(path) = self.mem_trace.as_ref().filter(|_| !marks.is_empty()) {
                let mib = |b: u64| b >> 20;
                let which = if n > 1 { format!("{m}-{}", m + n - 1) } else { m.to_string() };
                let line = format!("step {} micro {which} tokens {tokens} | {} ; forward {:.2} s, backward {:.2} s, gradients to the host {:.0} ms, release {:.0} ms, after it {}\n", step + 1,
                    marks.iter().enumerate().map(|(i, (u, r))| format!("dev{i} used-high {} MiB reserved-high {} MiB", mib(*u), mib(*r))).collect::<Vec<_>>().join(" | "),
                    phase_s.0, phase_s.1, commit_s * 1e3, release_s * 1e3,
                    after.iter().enumerate().map(|(i, (u, r))| format!("dev{i} {}/{} MiB reserved/in use", mib(*r), mib(*u))).collect::<Vec<_>>().join(", "));
                use std::io::Write as _;
                if let Some(d) = path.parent() { let _ = std::fs::create_dir_all(d); }
                if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(path) {
                    let _ = f.write_all(line.as_bytes());
                }
            }
            k += n;
        }
        let conversations = conversations.max(1);
        // the mean gradient over the step's conversations, clipped by its norm over all adapters
        let mut norm_sq = 0.0f64;
        for g in sum.iter_mut().flatten() {
            *g = (&*g / conversations as f64)?;
            norm_sq += g.sqr()?.sum_all()?.to_scalar::<f32>()? as f64;
        }
        let norm = norm_sq.sqrt();
        if self.max_grad_norm > 0.0 && norm > self.max_grad_norm {
            for g in sum.iter_mut().flatten() {
                *g = (&*g * (self.max_grad_norm / norm))?;
            }
        }
        self.opt.params.lr = lr;
        // the mean gradient to each variable's device, for the update only
        for (g, v) in sum.iter_mut().zip(&self.vars) {
            if let Some(t) = g.take() {
                *g = Some(model::move_to(&t, v.as_tensor().device())?);
            }
        }
        self.opt.step_grads(&sum).map_err(|e| anyhow!("{e}"))?;
        drop(sum);
        self.model.synchronize()?;
        self.last_aux = aux_sum.map(|a| a / conversations as f64);
        Ok(loss_sum / conversations as f64)
    }

    /// The mean loss over the held-out conversations (each its own mean); packed and several sequences a pass when the
    /// training is, which gives the same mean in fewer passes.
    fn eval_loss(&mut self) -> Result<Option<f64>> {
        if self.data.eval.is_empty() {
            return Ok(None);
        }
        let n = self.data.eval.len();
        let mut sum = 0.0;
        if !self.pack_eval {
            for i in 0..n {
                let ex = self.data.eval[i].clone();
                let h = self.hidden(&ex)?;
                sum += self.model.loss_from_hidden(&h, &ex.tokens, &ex.supervised, &Ctx::inference())?.to_scalar::<f32>()? as f64;
            }
            return Ok(Some(sum / n as f64));
        }
        let order: Vec<usize> = (0..n).collect();
        let units = if self.sched.packed {
            let lens: Vec<usize> = self.data.eval.iter().map(|e| e.tokens.len()).collect();
            crate::packing::pack(&lens, &order, self.max_len)
        } else {
            order.into_iter().map(|i| vec![i]).collect()
        };
        for chunk in units.chunks(self.seqs_per_pass.max(1)) {
            let pass = Pass::of(&self.data.eval, chunk);
            let h = self.hidden_pass(&pass)?;
            sum += self.model.loss_packed(&h, &pass.layout, &pass.tokens, &pass.supervised, &Ctx::inference())?.to_scalar::<f32>()? as f64;
        }
        Ok(Some(sum / n as f64))
    }

    fn save_adapter(&self, dir: &Path, base: &Path, spec: &LoraSpec) -> Result<()> {
        std::fs::create_dir_all(dir)?;
        // Drishti: the projector in its folder; the adapter only when a LoRA trains
        let spec = match &self.vision {
            Some(v) => {
                let mut meta = v.meta.clone();
                if self.private {
                    meta["prastara_private"] = json!(true);
                }
                v.proj.save(&dir.join(crate::drishti::PROJECTOR_DIR), &meta)?;
                match &v.lora {
                    Some(l) => l,
                    None => return Ok(()),
                }
            }
            None => spec,
        };
        let tensors: HashMap<String, Tensor> = model::adapter_tensors(&self.model).into_iter().collect();
        candle_core::safetensors::save(&tensors, dir.join(ADAPTER_FILE))?;
        let mut config = model::adapter_config(spec, &self.model.cfg, &base.display().to_string());
        if let (Some(c), Some(extra)) = (config.as_object_mut(), self.extra_config.as_object()) {
            for (k, v) in extra {
                c.insert(k.clone(), v.clone());
            }
        }
        std::fs::write(dir.join(CONFIG_FILE), serde_json::to_string_pretty(&config)?)?;
        if self.private {
            crate::private_data::mark_config_private(&dir.join(CONFIG_FILE))?;
        }
        Ok(())
    }

    fn save_checkpoint(&self, dir: &Path, s: &TrainSettings, step: usize, fingerprint: &Value, losses: &[f64]) -> Result<()> {
        self.save_adapter(dir, &s.model, &s.lora)?;
        let mut moments: HashMap<String, Tensor> = HashMap::new();
        for (name, (_, m, v)) in self.names.iter().zip(&self.opt.slots) {
            moments.insert(format!("{name}.exp_avg"), m.as_tensor().detach());
            moments.insert(format!("{name}.exp_avg_sq"), v.as_tensor().detach());
        }
        candle_core::safetensors::save(&moments, dir.join(OPTIMIZER_FILE))?;
        let mut state = json!({"global_step": step, "adam_step": self.opt.step_t, "settings": fingerprint, "losses": losses});
        if self.lisa.is_some() {
            state["slot_reset"] = json!(self.opt.slot_reset);
        }
        std::fs::write(dir.join(STATE_FILE), serde_json::to_string_pretty(&state)?)?;
        Ok(())
    }

    /// Restore adapters, moments and the step from a checkpoint made with the same settings; returns the step and
    /// the losses so far. Everything is checked before anything is changed.
    fn load_checkpoint(&mut self, dir: &Path, fingerprint: &Value) -> Result<(usize, Vec<f64>)> {
        let state: Value = serde_json::from_str(&std::fs::read_to_string(dir.join(STATE_FILE)).with_context(|| format!("{}: not a checkpoint (no {STATE_FILE})", dir.display()))?)?;
        if &state["settings"] != fingerprint {
            let differ: Vec<String> = fingerprint.as_object().into_iter().flatten()
                .filter(|(k, v)| &&state["settings"][k.as_str()] != v)
                .map(|(k, v)| format!("{k}: checkpoint {}, now {v}", state["settings"][k.as_str()])).collect();
            bail!("{} was made with other settings ({}); a resumed run must repeat them", dir.display(), differ.join("; "));
        }
        // on the host, then to each variable's device: a variable on the second card never gets a GPU-to-GPU copy
        // (candle's dtod between two cards' contexts does not wait for its source; see `model::move_to`)
        let mut adapter = if self.vision.as_ref().is_some_and(|v| v.lora.is_none()) {
            HashMap::new()
        } else {
            candle_core::safetensors::load(dir.join(ADAPTER_FILE), &Device::Cpu)?
        };
        if self.vision.is_some() {
            let p = dir.join(crate::drishti::PROJECTOR_DIR).join(crate::drishti::PROJECTOR_FILE);
            for (k, t) in candle_core::safetensors::load(&p, &Device::Cpu).with_context(|| format!("{}", p.display()))? {
                adapter.insert(format!("projector.{k}"), t);
            }
        }
        let moments = candle_core::safetensors::load(dir.join(OPTIMIZER_FILE), &Device::Cpu)?;
        for (name, var) in self.names.iter().zip(&self.vars) {
            for (key, map) in [(name.clone(), &adapter), (format!("{name}.exp_avg"), &moments), (format!("{name}.exp_avg_sq"), &moments)] {
                let t = map.get(&key).ok_or_else(|| anyhow!("{}: no tensor {key}", dir.display()))?;
                if t.dims() != var.as_tensor().dims() {
                    bail!("{key}: shape {:?} in the checkpoint, {:?} in the model", t.dims(), var.as_tensor().dims());
                }
            }
        }
        let step = state["global_step"].as_u64().ok_or_else(|| anyhow!("{STATE_FILE}: no global_step"))? as usize;
        let adam = state["adam_step"].as_u64().ok_or_else(|| anyhow!("{STATE_FILE}: no adam_step"))? as usize;
        for (name, (theta, m, v)) in self.names.iter().zip(&self.opt.slots) {
            theta.set(&model::move_to(&adapter[name], theta.device())?)?;
            m.set(&model::move_to(&moments[&format!("{name}.exp_avg")], m.device())?)?;
            v.set(&model::move_to(&moments[&format!("{name}.exp_avg_sq")], v.device())?)?;
        }
        self.opt.step_t = adam;
        if let Some(r) = state["slot_reset"].as_array() {
            if r.len() != self.opt.slot_reset.len() {
                bail!("{STATE_FILE}: slot_reset has {} entries for {} variables", r.len(), self.opt.slot_reset.len());
            }
            self.opt.slot_reset = r.iter().map(|v| v.as_u64().unwrap_or(0) as usize).collect();
        }
        // LISA takes up the interval the checkpoint's last step was in, its moments as restored
        if step > 0 {
            self.lisa_select(step - 1, false)?;
            self.pending.clear();
        }
        let losses = state["losses"].as_array().map(|a| a.iter().filter_map(Value::as_f64).collect()).unwrap_or_default();
        Ok((step, losses))
    }
}

/// The newest `checkpoint-<step>` folder of an output folder.
pub fn latest_checkpoint(out: &Path) -> Option<PathBuf> {
    std::fs::read_dir(out).ok()?.flatten()
        .filter_map(|e| {
            let step: usize = e.file_name().to_str()?.strip_prefix("checkpoint-")?.parse().ok()?;
            e.path().join(STATE_FILE).exists().then_some((step, e.path()))
        })
        .max_by_key(|(step, _)| *step).map(|(_, p)| p)
}

/// Train a LoRA adapter. `on_event` hears the progress; `should_stop` is asked after every step, and a yes writes a
/// checkpoint and ends the run (`stopped` in the report).
pub fn train(s: &TrainSettings, on_event: &mut dyn FnMut(Event), should_stop: &dyn Fn() -> bool) -> Result<TrainReport> {
    let mut owned;
    let s = if s.freeze_bottom.is_some() {
        owned = s.clone();
        owned.apply_freeze_bottom(ModelConfig::load(&s.model)?.num_hidden_layers)?;
        &owned
    } else {
        s
    };
    s.validate()?;
    let t0 = Instant::now();
    let trims_at_start = model::TRIMS.load(std::sync::atomic::Ordering::Relaxed);
    let data = prepare_data(s)?;
    for n in &data.notes {
        on_event(Event::Log(n.clone()));
    }
    let (n_train, n_eval) = (data.train.len(), data.eval.len());
    let train_tokens: usize = data.train.iter().map(|e| e.tokens.len()).sum();
    for l in model::attention_settings_from_env() {
        on_event(Event::Log(l));
    }
    if s.seqs_per_pass == 0 {
        on_event(Event::Log("--seqs-per-pass auto is resolved by the command from the cards' free memory; 1 here".into()));
    }
    let mut run = Runner::new(s, data, on_event)?;
    if let Some(f) = s.native {
        run.extra_config["prastara_native"] = json!({"format": f.as_str(), "base_dtype": s.base_dtype.as_str()});
    }
    if let Some(b) = &s.branch {
        run.extra_config["prastara_branch"] = json!({"name": b, "root": s.model.display().to_string(), "data": s.data.display().to_string(),
                                                     "native": s.native.map(|f| f.as_str())});
    }
    let resume_dir = match &s.resume {
        Some(Resume::Dir(d)) => Some(d.clone()),
        Some(Resume::Auto) => latest_checkpoint(&s.out),
        None => None,
    };
    let suite = s.gate.as_deref().map(crate::regress::Suite::load).transpose()?;
    // the units (conversations, or packed sequences) the run takes, and its steps
    let units = run.sched.total();
    let mut total = total_units_steps(units, s.accumulation, s.max_steps);
    let deadline = s.hours.map(|h| t0 + std::time::Duration::from_secs_f64(h * 3600.0));
    let mut gate_seconds = 0.0;
    let fresh = resume_dir.is_none();
    if fresh && (s.native.is_some() || s.branch.is_some() || suite.is_some()) {
        on_event(Event::Log(run.step0_check()?));
    }
    // the gate's first measurement: the root (every B is zero before the first step)
    let mut gate_log: Value = json!({"suite": s.gate.as_ref().map(|g| g.display().to_string()), "checks": []});
    let mut gate_root: Vec<crate::regress::TestResult> = Vec::new();
    if let Some(suite) = &suite {
        let saved = s.out.join(GATE_FILE);
        if !fresh && saved.exists() {
            gate_log = serde_json::from_str(&std::fs::read_to_string(&saved)?)?;
            gate_root = gate_log["root"].as_array().into_iter().flatten().filter_map(crate::regress::TestResult::from_json).collect();
            on_event(Event::Log(format!("gate: the root's results from {}", saved.display())));
        } else {
            on_event(Event::Log(format!("gate: measuring the root on {} ({} tests)", suite.name, suite.tests.iter().filter(|t| t.kind != "judge").count())));
            let tg = Instant::now();
            gate_root = run.gate_run(s, suite, on_event, should_stop)?;
            gate_seconds = tg.elapsed().as_secs_f64();
            gate_log["root"] = json!(gate_root.iter().map(|r| r.to_json()).collect::<Vec<_>>());
            std::fs::create_dir_all(&s.out)?;
            std::fs::write(&saved, serde_json::to_string_pretty(&gate_log)?)?;
        }
    }
    if let Some(h) = s.hours {
        match resume_dir.as_ref().map(|d| -> Result<Value> { Ok(serde_json::from_str(&std::fs::read_to_string(d.join(STATE_FILE))?)?) }) {
            // a resumed run keeps the steps its checkpoint was sized to (they are part of its settings)
            Some(state) => {
                if let Some(t) = state?["settings"]["total_steps"].as_u64() {
                    total = (t as usize).min(total).max(1);
                }
            }
            None => {
                let per_step = run.probe_step_seconds()?;
                // what is left of the budget after loading, the probe and the gates (the root's, then two more), with a
                // tenth kept back for the evaluation, the checkpoints and the adapter's save
                let left = h * 3600.0 - t0.elapsed().as_secs_f64() - 2.0 * gate_seconds;
                let fit = ((0.9 * left) / per_step.max(1e-9)).floor().max(1.0) as usize;
                on_event(Event::Log(format!("--hours {h}: a step takes about {per_step:.2} s; {} steps fit in what is left ({:.0} s){}", fit.min(total), left.max(0.0),
                                            if fit < total { format!(" of the {total} the epochs give") } else { String::new() })));
                total = total.min(fit);
            }
        }
    }
    let gate_step = (suite.is_some() && total > 2).then(|| ((s.gate_at * total as f64).ceil() as usize).clamp(1, total - 1));
    let total_micro = units.min(total * s.accumulation);
    let warmup = (s.warmup_ratio * total as f64).ceil() as usize;
    let fingerprint = s.fingerprint(n_train, total, units);
    if s.pack {
        let per = run.sched.per_epoch();
        on_event(Event::Log(format!("packing: {n_train} conversations ({train_tokens} tokens) into {per} sequences of up to {} tokens an epoch ({:.1} conversations and {:.0} % of the cap a sequence); a step is {} sequences",
                                    s.max_len, n_train as f64 / per.max(1) as f64, 100.0 * train_tokens as f64 / (per.max(1) * s.max_len) as f64, s.accumulation)));
    }
    if run.seqs_per_pass > 1 || s.pack {
        on_event(Event::Log(format!("{} {} per pass through the blocks (each streamed block copied once for all of them, forward and in the replay)",
                                    run.seqs_per_pass, if s.pack { "sequences" } else { "conversations" })));
    }
    // trained on a private dataset: the adapter (and what is merged, converted and installed from it) is private too
    run.private = crate::private_data::is_private_dataset(&s.data) || s.eval_data.as_deref().is_some_and(crate::private_data::is_private_dataset);
    if run.private {
        on_event(Event::Log("the data is private: the adapter is marked private (prastara_private), and so is what is made from it".into()));
    }
    let trainable: u64 = run.vars.iter().map(|v| v.as_tensor().elem_count() as u64).sum();
    on_event(Event::Log(format!(
        "{} conversations to train on, {} held out; {} steps of {} {} ({} warm-up); {} adapter parameters in blocks {} to {} of a {} base",
        n_train, n_eval, total, s.accumulation, if s.pack { "sequences" } else { "conversations" }, warmup, trainable, run.model.first_trained(), run.model.cfg.num_hidden_layers - 1, s.base_dtype.as_str())));

    let (mut step, mut losses) = (0usize, Vec::new());
    if let Some(dir) = resume_dir {
        (step, losses) = run.load_checkpoint(&dir, &fingerprint)?;
        on_event(Event::Log(format!("resumed from {} at step {step}", dir.display())));
    }
    let start_step = step;
    let mut stopped = false;
    let mut budget_stopped = false;
    let mut eval = None;
    // one gate measurement: the results against the root's, logged, kept in gate.json; a failure ends the run
    let gate_check = |run: &Runner, step: usize, on_event: &mut dyn FnMut(Event), gate_log: &mut Value| -> Result<()> {
        let Some(suite) = &suite else { return Ok(()) };
        on_event(Event::Log(format!("gate at step {step} of {total}")));
        let now = run.gate_run(s, suite, on_event, should_stop)?;
        let failed = crate::regress::gate_failures(&gate_root, &now);
        let entry = json!({"step": step, "results": now.iter().map(|r| r.to_json()).collect::<Vec<_>>(), "passed": failed.is_empty(),
                           "failed": failed.iter().map(|(t, c)| json!({"test": t, "root": c.before, "now": c.after, "delta": c.delta, "ci": [c.ci.0, c.ci.1]})).collect::<Vec<_>>()});
        if let Some(a) = gate_log["checks"].as_array_mut() {
            a.push(entry);
        }
        std::fs::create_dir_all(&s.out)?;
        std::fs::write(s.out.join(GATE_FILE), serde_json::to_string_pretty(gate_log)?)?;
        if !failed.is_empty() {
            let what: Vec<String> = failed.iter().map(|(t, c)| format!("{t}: root {:.4}, now {:.4} (95 % interval of the change {:.4} to {:.4})", c.before, c.after, c.ci.0, c.ci.1)).collect();
            bail!("gate failed at step {step}: worse than the root beyond the 95 % interval on {} ({}); see {}", failed.len(), what.join("; "), s.out.join(GATE_FILE).display());
        }
        on_event(Event::Log(format!("gate passed at step {step}: no test is worse than the root beyond its 95 % interval")));
        Ok(())
    };
    let t_steps = Instant::now();
    while step < total {
        let count = s.accumulation.min(total_micro - step * s.accumulation).max(1);
        let lr = hf_cosine_lr(s.lr, step, warmup, total);
        let stepped = run.step(step, count, lr);
        for l in std::mem::take(&mut run.pending) {
            on_event(Event::Log(l));
        }
        let loss = stepped?;
        losses.push(loss);
        step += 1;
        let done = (step - start_step) as f64;
        let eta = t_steps.elapsed().as_secs_f64() / done * (total - step) as f64;
        // a short run (up to SHORT_RUN_STEPS) reports every step: its few losses are the whole story
        if s.logging_steps <= 1 || total <= SHORT_RUN_STEPS || step % s.logging_steps == 0 || step == total || step == start_step + 1 {
            on_event(Event::Step { step, total, loss, lr, eta_seconds: eta, aux: run.last_aux });
        }
        if s.eval_steps > 0 && step % s.eval_steps == 0 && step < total {
            if let Some(l) = run.eval_loss()? {
                on_event(Event::Eval { step, loss: l });
            }
        }
        let stop_now = step < total && should_stop();
        if stop_now || (s.save_steps > 0 && step % s.save_steps == 0 && step < total) {
            let dir = s.out.join(format!("checkpoint-{step}"));
            run.save_checkpoint(&dir, s, step, &fingerprint, &losses)?;
            on_event(Event::Checkpoint { step, dir });
        }
        if stop_now {
            stopped = true;
            break;
        }
        if gate_step == Some(step) {
            gate_check(&run, step, on_event, &mut gate_log)?;
        }
        if step < total && deadline.is_some_and(|d| Instant::now() >= d) {
            on_event(Event::Log(format!("--hours: the budget ends at step {step} of {total}; the adapter is saved as it is")));
            budget_stopped = true;
            break;
        }
    }
    if !stopped {
        eval = run.eval_loss()?;
        if let Some(l) = eval {
            on_event(Event::Eval { step, loss: l });
        }
        if let Err(e) = gate_check(&run, step, on_event, &mut gate_log) {
            // the failed adapter is kept aside for a look, never where merge-branches would take it
            run.save_adapter(&s.out.join("gate-failed"), &s.model, &s.lora)?;
            return Err(e);
        }
        // the finished adapter, in PEFT's format, at the top of the output folder
        run.save_adapter(&s.out, &s.model, &s.lora)?;
    }
    let (hits, misses, bytes) = run.cache.as_ref().map_or((0, 0, 0), |c| (c.hits, c.misses, c.bytes_written));
    let stream = run.model.stream().map(|st| st.stats());
    if let (Some(st), Some(ls)) = (&stream, run.model.stream()) {
        on_event(Event::Log(format!("layer streaming: {} block copies ({:.2} GB), {} of the runs found their block prefetched, {} waited for it ({} tier)",
                                    st.loads, st.bytes as f64 / 1e9, st.prefetch_hits, st.demand_loads, ls.tier.as_str())));
        if let Some(note) = crate::layer_stream::host_memory_note() {
            on_event(Event::Log(format!("host memory at the end: {note}")));
        }
    }
    let trims = model::TRIMS.load(std::sync::atomic::Ordering::Relaxed) - trims_at_start;
    if trims > 0 {
        on_event(Event::Log(format!("{trims} block-boundary trims of the devices' memory pools (reserve more than {} MiB above use)",
                                    model::trim_gap_bytes() >> 20)));
    }
    let report = TrainReport {
        out: s.out.clone(), steps_done: step, total_steps: total, stopped, losses: losses.clone(), eval_loss: eval, train_examples: n_train,
        eval_examples: n_eval, trainable_params: trainable, seconds: t0.elapsed().as_secs_f64(), tokens_seen: run.tokens_seen, cache_hits: hits,
        cache_misses: misses, cache_bytes: bytes, lower_in_memory: run.lower_in_memory, peak_rss_bytes: peak_rss_bytes(), stream: stream.clone(),
        budget_stopped, gate: suite.as_ref().map(|_| gate_log.clone()),
    };
    std::fs::create_dir_all(&s.out)?;
    std::fs::write(s.out.join(REPORT_FILE), serde_json::to_string_pretty(&json!({
        "steps_done": step, "total_steps": total, "stopped": stopped, "losses": losses, "eval_loss": eval, "train_examples": n_train,
        "eval_examples": n_eval, "trainable_params": trainable, "seconds": report.seconds, "tokens_seen": report.tokens_seen,
        "peak_rss_bytes": report.peak_rss_bytes,
        // page-locked memory the kernel counts twice in VmRSS / VmHWM (see layer_stream::driver_mapped_bytes)
        "rss_counted_twice_bytes": crate::layer_stream::driver_mapped_bytes(), "private": run.private, "settings": fingerprint, "base_model": s.model.display().to_string(),
        "activation_cache": {"hits": hits, "written": misses, "bytes_written": bytes, "lower_blocks_in_memory": report.lower_in_memory},
        "layer_stream": stream.map(|st| json!({"tier": run.model.stream().map(|l| l.tier.as_str()), "buffers": s.stream_buffers, "block_copies": st.loads,
                                               "bytes_copied": st.bytes, "prefetch_hits": st.prefetch_hits, "demand_loads": st.demand_loads})),
        "lisa": s.lisa.map(|l| json!({"layers": l.layers, "interval": l.interval, "seed": l.seed})),
        "packing": {"packed": s.pack, "units": units, "units_per_epoch": run.sched.per_epoch(), "seqs_per_pass": run.seqs_per_pass},
        "native": s.native.map(|f| f.as_str()), "hours": s.hours, "budget_stopped": budget_stopped, "branch": s.branch,
        "gate": suite.as_ref().map(|_| json!({"file": GATE_FILE, "passed": gate_log["checks"].as_array().is_some_and(|c| c.iter().all(|x| x["passed"] == json!(true)))})),
        "vision": run.vision.as_ref().map(|v| json!({"projector_params": v.proj.params(), "pool": v.proj.pool, "pictures_encoded": v.features.computed,
                                                     "feature_cache": v.features.dir.display().to_string(), "feature_layout": v.features.layout.ext(), "lora_trained": v.lora.is_some()})),
    }))?)?;
    Ok(report)
}

// ---------------------------------------------------------------------------------------------------------------------
// the learning-rate range test
// ---------------------------------------------------------------------------------------------------------------------

/// The range test's settings: the rate rises geometrically from `start` to `end` over `steps` optimizer steps.
#[derive(Debug, Clone, Copy)]
pub struct FindLr {
    pub start: f64,
    pub end: f64,
    pub steps: usize,
}

impl Default for FindLr {
    fn default() -> Self {
        Self { start: 1e-7, end: 1.0, steps: 40 }
    }
}

/// What the curve says.
#[derive(Debug, Clone, PartialEq)]
pub struct LrSuggestion {
    /// the rate where the smoothed loss was falling fastest; `None` when it never fell
    pub suggested: Option<f64>,
    /// the rate at the lowest smoothed loss (too high to train at: the loss turns there)
    pub min_loss_lr: f64,
    /// the first rate after the minimum whose smoothed loss is over 4× the minimum
    pub diverged_at: Option<f64>,
    pub smoothed: Vec<f64>,
}

/// The outcome of [`find_lr`].
#[derive(Debug, Clone)]
pub struct LrReport {
    pub lrs: Vec<f64>,
    pub losses: Vec<f64>,
    pub suggestion: LrSuggestion,
    /// the run ended early because the loss blew up (which is what a range test is for)
    pub diverged: bool,
}

/// Read a suggestion off a range test's (rate, loss) curve: smooth the losses (an exponential average, bias
/// corrected), find the minimum, and before it the place where the loss falls fastest per unit of log-rate. The rate
/// at the start of that fall is the suggestion (a step back from the steepest point, as Soup and fastai advise).
pub fn suggest_lr(lrs: &[f64], losses: &[f64]) -> Result<LrSuggestion> {
    if lrs.len() != losses.len() {
        bail!("{} rates for {} losses", lrs.len(), losses.len());
    }
    if lrs.len() < 4 {
        bail!("a range test needs at least 4 steps, this one has {}", lrs.len());
    }
    const BETA: f64 = 0.7;
    let mut avg = 0.0;
    let smoothed: Vec<f64> = losses.iter().enumerate().map(|(i, l)| {
        avg = BETA * avg + (1.0 - BETA) * l;
        avg / (1.0 - BETA.powi(i as i32 + 1))
    }).collect();
    let min_idx = (0..smoothed.len()).min_by(|a, b| smoothed[*a].total_cmp(&smoothed[*b])).unwrap_or(0);
    let diverged_at = (min_idx + 1..smoothed.len()).find(|i| smoothed[*i].abs() > 4.0 * smoothed[min_idx].abs()).map(|i| lrs[i]);
    let mut best = (0.0f64, 0usize);
    for i in 1..=min_idx {
        let d_lr = lrs[i].ln() - lrs[i - 1].ln();
        if d_lr > 0.0 {
            let slope = (smoothed[i] - smoothed[i - 1]) / d_lr;
            if slope < best.0 {
                best = (slope, i);
            }
        }
    }
    Ok(LrSuggestion { suggested: (best.0 < 0.0).then(|| lrs[best.1 - 1]), min_loss_lr: lrs[min_idx], diverged_at, smoothed })
}

/// The learning-rate range test: a short run whose rate rises geometrically, recording each step's loss. Nothing is
/// written; the adapters trained here are thrown away.
pub fn find_lr(s: &TrainSettings, opts: FindLr, on_event: &mut dyn FnMut(Event)) -> Result<LrReport> {
    let mut owned;
    let s = if s.freeze_bottom.is_some() {
        owned = s.clone();
        owned.apply_freeze_bottom(ModelConfig::load(&s.model)?.num_hidden_layers)?;
        &owned
    } else {
        s
    };
    s.validate()?;
    if !(opts.start > 0.0 && opts.end > opts.start) || opts.steps < 4 {
        bail!("a range test needs 0 < start < end and at least 4 steps");
    }
    let data = prepare_data(s)?;
    for n in &data.notes {
        on_event(Event::Log(n.clone()));
    }
    let mut run = Runner::new(s, data, on_event)?;
    let (mut lrs, mut losses) = (Vec::new(), Vec::new());
    let mut best = f64::INFINITY;
    let mut diverged = false;
    for step in 0..opts.steps {
        let lr = opts.start * (opts.end / opts.start).powf(step as f64 / (opts.steps - 1) as f64);
        let loss = match run.step(step, s.accumulation, lr) {
            Ok(l) => l,
            // a loss that is not a number is the end of the curve, not a failure
            Err(e) if e.to_string().contains("the loss became") => {
                diverged = true;
                break;
            }
            Err(e) => return Err(e),
        };
        lrs.push(lr);
        losses.push(loss);
        on_event(Event::Step { step: step + 1, total: opts.steps, loss, lr, eta_seconds: 0.0, aux: run.last_aux });
        best = best.min(loss);
        if step >= 4 && loss > 4.0 * best {
            diverged = true;
            break;
        }
    }
    let suggestion = suggest_lr(&lrs, &losses)?;
    Ok(LrReport { lrs, losses, suggestion, diverged })
}
