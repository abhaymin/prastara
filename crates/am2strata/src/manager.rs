//! The installed models (every `strata-*.json` run config in the models directory) and the one in memory.
//! A switch stops the loaded engine and image encoder first, so two models are never in memory together, then starts
//! the new one with launch settings adapted to the GPU (see `adapt`). On failure the earlier model is started again.

use anyhow::{anyhow, bail, Context, Result};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;
use strata_engine::hardware::{arch_supported, engine_archs, Hardware, VISION_GPU_MIN_GB};
use strata_engine::{child_env, Engine, RunConfig, Vision};
use strata_frontend::{PromptBuilder, ToolOrders};
use strata_template::ChatTemplate;
use strata_tokenizer::Tokenizer;
use tokio::sync::RwLock;

#[derive(Clone)]
pub struct ModelEntry {
    pub id: String,
    pub path: PathBuf,
    pub cfg: RunConfig,
}

impl ModelEntry {
    pub fn display_name(&self) -> String {
        self.cfg.display_name.clone().unwrap_or_else(|| self.cfg.model_name.clone())
    }
}

pub struct Loaded {
    pub entry: ModelEntry,
    pub tok: Arc<Tokenizer>,
    pub prompts: PromptBuilder,
    pub engine: Engine,
    pub vision: Option<Vision>,
    pub turn_ids: Vec<u32>,
    /// how the model writes tool calls (by its tokenizer's pre-tokenizer)
    pub call_format: strata_frontend::formats::CallFormat,
    /// the tokens that end the reply (serve/server.py stop_ids)
    pub stop_ids: std::collections::HashSet<u32>,
    /// Gemma's own opening of its reasoning: a prompt that ends on it starts the reply inside the reasoning
    pub think_open_ids: Vec<u32>,
    pub max_context: usize,
    pub family: Option<String>,
    /// image placeholder token, the marker before it, and the placeholder's text ids
    pub pad: Option<u32>,
    pub vision_start: Option<u32>,
    pub pad_literal: Vec<u32>,
    pub tool_orders: ToolOrders,
    /// what the launch adapted to this machine (shown in /health and the log)
    pub adapted: Vec<String>,
    /// the Chat settings shared with other apps (POST /settings), kept next to the run config
    pub shared: std::sync::RwLock<crate::settings::Defaults>,
    /// the run config's `sampling` block
    pub sampling_defaults: crate::settings::Defaults,
    /// #25: answers' thinking by their text, for clients that send an answer back without it (the last 512)
    pub reasoning_memory: std::sync::Mutex<std::collections::VecDeque<(String, String)>>,
    /// the tokens the engine holds after the last request (its prompt and reply), for the prompt snapshots
    pub held: std::sync::Mutex<Vec<u32>>,
}

impl Loaded {
    /// The sampling defaults of a request: the model card's for this thinking state, the config's block, then the
    /// shared Chat settings (the request's own fields win over all of them).
    pub fn defaults(&self, thinking: bool) -> crate::settings::Defaults {
        let mut d = crate::run::model_card_defaults(self.family.as_deref(), thinking);
        d.extend(self.sampling_defaults.clone());
        d.extend(self.shared.read().unwrap().clone());
        d
    }

    fn flag(&self, key: &str) -> bool {
        self.entry.cfg.rest.get(key) == Some(&serde_json::Value::Bool(true))
    }

    /// #25 (opt-in "preserve_thinking"): earlier turns keep their thinking in the prompt.
    pub fn preserve_thinking(&self) -> bool {
        self.flag("preserve_thinking")
    }

    /// #1053 (opt-in "reasoning_close_retry"): a reply that ends inside its thinking is continued once, closed.
    pub fn reasoning_close_retry(&self) -> bool {
        self.flag("reasoning_close_retry")
    }

    /// #728 "reasoning_loop_recovery": None (off), Some(false) = "stop", Some(true) = "recover" (or true).
    pub fn loop_recovery(&self) -> Option<bool> {
        match self.entry.cfg.rest.get("reasoning_loop_recovery") {
            Some(serde_json::Value::Bool(true)) => Some(true),
            Some(serde_json::Value::String(s)) if s == "recover" => Some(true),
            Some(serde_json::Value::String(s)) if s == "stop" => Some(false),
            _ => None,
        }
    }

    /// #25: remember an answer's thinking by its text.
    pub fn remember_reasoning(&self, text: &str, reasoning: &str) {
        let (key, reasoning) = (text.trim(), reasoning.trim());
        if key.is_empty() || reasoning.is_empty() {
            return;
        }
        let mut m = self.reasoning_memory.lock().unwrap();
        m.retain(|(k, _)| k != key);
        m.push_back((key.to_string(), reasoning.to_string()));
        while m.len() > 512 {
            m.pop_front();
        }
    }

    /// #25: earlier answers get back the thinking this server wrote for them, where the client left it out.
    pub fn restore_reasoning(&self, messages: &mut [serde_json::Value]) {
        let m = self.reasoning_memory.lock().unwrap();
        for msg in messages.iter_mut() {
            if msg.get("role").and_then(serde_json::Value::as_str) != Some("assistant") {
                continue;
            }
            let Some(text) = msg.get("content").and_then(serde_json::Value::as_str) else { continue };
            let has = msg.get("reasoning_content").is_some_and(|r| r.as_str().is_some_and(|s| !s.is_empty()));
            if has || text.contains("</think>") {
                continue;
            }
            if let Some((_, r)) = m.iter().find(|(k, _)| k == text.trim()) {
                msg["reasoning_content"] = serde_json::json!(r);
            }
        }
    }

    /// The thinking level of a request that names none: the shared Chat settings first, then the config's.
    pub fn config_effort(&self) -> Option<String> {
        self.entry.cfg.rest.get("reasoning_effort").and_then(serde_json::Value::as_str).map(str::to_owned)
    }
}

pub struct Manager {
    /// the installed models, scanned again when they are listed or one is loaded (a model pulled meanwhile shows up)
    models: std::sync::RwLock<Vec<ModelEntry>>,
    models_dir: PathBuf,
    pub hw: Hardware,
    pub default_id: String,
    /// the model last chosen (a switch from the web app or the API) or last loaded: a request that names no model
    /// while none is loaded (mid-switch, after a media job or an unload) loads this one, not the default
    chosen: std::sync::RwLock<Option<String>>,
    current: RwLock<Option<Arc<Loaded>>>,
    /// one job at a time on the GPU - chat requests, model switches, media jobs - in the queue's order (queue.rs)
    pub queue: Arc<crate::queue::Queue>,
    pub ready_timeout: Duration,
    /// "switch_on_request" of the config the server starts with: /v1/models lists every installed model and a request
    /// naming one loads it
    pub switch_on_request: std::sync::atomic::AtomicBool,
    pub monitor: Arc<crate::monitor::Monitor>,
    /// facts and conversation archives (memory.rs), under <data>/memory
    pub memory: Arc<crate::memory::Memory>,
    /// prompt snapshots on the SSD (snapshots.rs), under <data>/cache/kv
    pub snapshots: Arc<crate::snapshots::Snapshots>,
    /// media jobs a chat's tools queue (media_jobs.rs; set once the server is built)
    pub media_jobs: std::sync::OnceLock<Arc<crate::media_jobs::Jobs>>,
    /// web_search / fetch_url (web_tools.rs; set from the run config at start)
    pub web: std::sync::OnceLock<Arc<crate::web_tools::WebTools>>,
    /// the skills and their tools (skill_tools.rs; set from the run config at start)
    pub skills: std::sync::OnceLock<Arc<crate::skill_tools::SkillServer>>,
    /// ask_expert / the specialist models (experts.rs; set from the run config at start)
    pub experts: std::sync::OnceLock<Arc<crate::experts::Experts>>,
    /// the client profiles, for their limits inside a turn (set at start)
    pub clients: std::sync::OnceLock<Arc<crate::clients::Clients>>,
    /// browser computer use (browser.rs; set from the run config at start)
    pub browser: std::sync::OnceLock<Arc<crate::browser::Browsers>>,
    /// desktop computer use (computer::engine; set from the run config at start)
    pub computer: std::sync::OnceLock<Arc<crate::computer::Computers>>,
    /// the sandbox for run_python (code_run.rs; set at start)
    pub code: std::sync::OnceLock<Arc<crate::code_run::CodeRun>>,
    /// check_media, the media quality checks chat tool (media_check.rs; set at start)
    pub media_check: std::sync::OnceLock<Arc<crate::media_check::Checker>>,
    /// dub_narration, the dub a narration into another language tool (media_dub.rs; set at start)
    pub media_dub: std::sync::OnceLock<Arc<crate::media_dub::Dubbing>>,
    /// what each model took from free memory when it loaded (mem.rs), under <data>/model-memory.json
    pub needs: crate::mem::Needs,
    /// how long each model takes to load (seconds), under <data>/model-load-s.json: the queue's switch costs
    pub load_s: crate::mem::Needs,
    /// the run config's "model_preferences": the models to try, in order, when the one asked for cannot load
    pub preferences: std::sync::RwLock<Vec<String>>,
    /// models whose files were warmed up, and when (so each is read at most once in WARM_EVERY)
    warmed: std::sync::Mutex<std::collections::HashMap<String, std::time::Instant>>,
}

/// Free memory a media job needs beside the system's margin (its weights stream to the GPU; buffers, the encoders
/// and the frames or audio in RAM).
const MEDIA_JOB_GB: f64 = 2.0;
/// A video job's RAM: Wan's UMT5-XXL encoder (11.4 GB in FP16) goes to the CPU when the card is short of room, where
/// candle computes in F32: about 22.7 GB. Measured 2026-11-11: a Wan 2.2 job beside other programs reached 34.9 GB in
/// the service and the kernel's OOM killer ran.
pub const VIDEO_JOB_GB: f64 = 24.0;

/// A model's files are warmed up at most this often.
const WARM_EVERY: Duration = Duration::from_secs(600);

/// Every run config in `dir` that names an engine (strata-*.json), sorted by id.
/// A model `pull` marked unavailable (no engine on this machine) is listed but never started: loading it is refused with
/// the reason, instead of starting an engine that does not exist.
pub fn runnable(e: &ModelEntry) -> Result<()> {
    if e.cfg.engine_available == Some(false) {
        return Err(anyhow!("{} cannot run on this machine: {}", e.id,
            e.cfg.engine_unavailable_reason.as_deref().unwrap_or("no engine runs this model here")));
    }
    Ok(())
}

pub fn scan(dir: &Path) -> Vec<ModelEntry> {
    let mut out = Vec::new();
    let Ok(rd) = std::fs::read_dir(dir) else { return out };
    for e in rd.flatten() {
        let p = e.path();
        let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
        if !(name.starts_with("strata-") && name.ends_with(".json")) {
            continue;
        }
        match RunConfig::load(&p) {
            // a config `pull` marked unavailable (no engine on this machine) is listed even though its exe is missing, so
            // the server shows it as unavailable with a reason instead of failing at load "no installed model" (item 3)
            Ok(cfg) if cfg.exe.exists() || cfg.exe.is_relative() || cfg.engine_available == Some(false) =>
                out.push(ModelEntry { id: cfg.model_name.clone(), path: p, cfg }),
            Ok(_) | Err(_) => tracing::debug!(path = %p.display(), "not a usable run config"),
        }
    }
    out.sort_by(|a, b| a.id.cmp(&b.id));
    out
}

/// The config's "layer_split" as the engine's --layer-split value: "auto" (the default), or the first layer of each
/// later GPU's share, one rising number per GPU after the first, as a string or a list (serve/server.py
/// layer_split_value).
pub fn layer_split_value(v: Option<&Value>, n_gpus: usize) -> Result<String, String> {
    let items: Vec<String> = match v {
        None | Some(Value::Null) => return Ok("auto".into()),
        Some(Value::String(t)) if t.trim().is_empty() || t.trim().eq_ignore_ascii_case("auto") => return Ok("auto".into()),
        Some(Value::String(t)) => t.split(',').map(|x| x.trim().to_string()).collect(),
        Some(Value::Number(n)) => vec![n.to_string()],
        Some(Value::Array(a)) => a.iter().map(|x| x.to_string()).collect(),
        Some(other) => return Err(format!("\"layer_split\" must be \"auto\" or rising first layers, not {other}")),
    };
    let want = n_gpus.saturating_sub(1).max(1);
    let hint = format!("\"layer_split\" is the first layer of each later GPU, one rising number per GPU after the first ({want} for \
                        {n_gpus} GPUs), not a count of layers per card, or \"auto\"");
    let vals: Vec<u64> = items.iter().map(|x| x.parse::<u64>()).collect::<Result<_, _>>().map_err(|_| format!("{hint}; got {items:?}"))?;
    if vals.is_empty() || (n_gpus > 1 && vals.len() != want) {
        return Err(format!("{hint}; got {} number(s)", vals.len()));
    }
    if vals[0] < 2 || vals.windows(2).any(|w| w[1] <= w[0]) {
        return Err(format!("{hint}; {vals:?} does not rise from 2 or more"));
    }
    Ok(vals.iter().map(u64::to_string).collect::<Vec<_>>().join(","))
}

/// Launch settings for this machine. The engine sizes its expert cache to the free VRAM by itself; here: the
/// engine binary must be built for this GPU, and the image encoder goes to the CPU below 15.5 GB of VRAM so a
/// 12 GB card keeps its VRAM for experts (PolyStrata setup's rule).
pub fn adapt(cfg: &RunConfig, hw: &Hardware) -> Result<(RunConfig, bool, Vec<String>)> {
    let mut cfg = cfg.clone();
    let mut notes = Vec::new();
    // a GPU of the config that is not here now (an external card that failed to come up): run on the others
    let listed = cfg.gpus();
    if !hw.gpus.is_empty() && listed.len() > 1 {
        let here: Vec<u64> = listed.iter().copied().filter(|i| hw.gpu(Some(*i as u32)).is_some()).collect();
        if here.is_empty() {
            bail!("none of the GPUs in this config ({listed:?}) is available");
        }
        if here.len() < listed.len() {
            notes.push(format!("GPU(s) {:?} of this config are not available: running on {here:?}",
                               listed.iter().filter(|i| !here.contains(i)).collect::<Vec<_>>()));
            cfg.gpu = Some(serde_json::json!(here));
        }
    }
    // several GPUs are a layer split, unless --peer-device gives the later card another use (serve/server.py engine_args)
    let split = cfg.gpus().len() > 1 && !cfg.args.iter().any(|a| a == "--peer-device");
    if split && !cfg.args.iter().any(|a| a == "--layer-split") {
        let value = layer_split_value(cfg.rest.get("layer_split"), cfg.gpus().len()).map_err(|e| anyhow!(e))?;
        notes.push(format!("layer split across GPUs {:?}: {value}", cfg.gpus()));
        cfg.args.extend(["--layer-split".to_string(), value]);
    }
    if split && cfg.rest.get("split_skip_if_fits") == Some(&Value::Bool(true)) && !cfg.args.iter().any(|a| a == "--split-skip-if-fits") {
        cfg.args.push("--split-skip-if-fits".to_string());
    }
    let gpu = hw.gpu(cfg.first_gpu());
    if let Some(g) = gpu {
        let archs = engine_archs(&cfg.exe);
        if !arch_supported(&archs, g.arch) {
            bail!(
                "{} is compiled for sm_{} but this GPU ({}) is sm_{}: rebuild the engine with CUDA architecture {} \
                 included (e.g. CMAKE_CUDA_ARCHITECTURES=\"86;120\" for both an RTX 3060 and an RTX 5060 Ti)",
                cfg.exe.display(),
                archs.iter().map(u32::to_string).collect::<Vec<_>>().join("/sm_"),
                g.name, g.arch, g.arch
            );
        }
        notes.push(format!("GPU {}: {} MiB, sm_{}", g.name, g.vram_mib, g.arch));
    }
    let vram_gb = gpu.map(|g| g.vram_mib as f64 / 1024.0);
    let mut vision_gpu = cfg.vision.as_ref().is_some_and(|v| v.gpu);
    if vision_gpu && vram_gb.is_some_and(|v| v < VISION_GPU_MIN_GB) {
        vision_gpu = false;
        notes.push(format!("image encoder on the CPU: {:.1} GB of VRAM is under {VISION_GPU_MIN_GB} GB, so it stays with the experts",
                           vram_gb.unwrap()));
    }
    let poly = cfg.exe.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.contains("strata-poly"));
    // the Rust engine takes picture rows without a flag (GENI); `strata` needs --vision
    let hybrid = cfg.exe.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.contains("am2strata-hybrid"));
    if !poly && !hybrid && cfg.vision.is_some() && !cfg.args.iter().any(|a| a == "--vision") {
        cfg.args.push("--vision".into());
        if vision_gpu && !cfg.args.iter().any(|a| a == "--vram-reserve-mib") {
            cfg.args.extend(["--vram-reserve-mib".into(), "700".into()]);
        }
        notes.push("added --vision (the config has a vision section)".into());
    }
    Ok((cfg, vision_gpu, notes))
}

impl Manager {
    pub fn new(models: Vec<ModelEntry>, models_dir: PathBuf, default_id: String, ready_timeout: Duration, memory_dir: PathBuf,
               queue_max_wait: Option<Duration>) -> Self {
        Self {
            models: std::sync::RwLock::new(models),
            models_dir,
            // RAM from mem.rs on every OS (Hardware::detect reads only Linux's /proc/meminfo: 0 on macOS/Windows)
            hw: { let mut h = Hardware::detect(); let m = crate::mem::total_mib(); if m > 0 { h.ram_mib = m; } h },
            default_id,
            chosen: std::sync::RwLock::new(None),
            current: RwLock::new(None),
            queue: crate::queue::Queue::new(queue_max_wait),
            ready_timeout,
            switch_on_request: std::sync::atomic::AtomicBool::new(false),
            monitor: crate::monitor::Monitor::new(Some(memory_dir.join("monitor"))),
            memory: Arc::new(crate::memory::Memory::open(&memory_dir)),
            snapshots: Arc::new(crate::snapshots::Snapshots::open(&memory_dir)),
             media_jobs: std::sync::OnceLock::new(),
             web: std::sync::OnceLock::new(),
             skills: std::sync::OnceLock::new(),
             experts: std::sync::OnceLock::new(),
             clients: std::sync::OnceLock::new(),
            browser: std::sync::OnceLock::new(),
            computer: std::sync::OnceLock::new(),
            code: std::sync::OnceLock::new(),
            media_check: std::sync::OnceLock::new(),
            media_dub: std::sync::OnceLock::new(),
            needs: crate::mem::Needs::open(&memory_dir),
            load_s: crate::mem::Needs::open_file(memory_dir.join("model-load-s.json")),
            warmed: Default::default(),
            preferences: Default::default(),
        }
    }

    /// The queue starts with the switch costs learnt before (model-load-s.json).
    pub fn seed_switch_costs(&self) {
        for (m, secs) in self.load_s.all() {
            self.queue.set_switch_cost(&m, secs);
        }
    }

    /// Quick switching: while a job waits for a model that is not loaded, its files are read into the file cache
    /// (when this PC has the memory for them beside what runs), so the switch loads from RAM. Called every few seconds.
    pub fn warm_wanted(&self) {
        for m in self.queue.wanted_models() {
            let Some(e) = self.entry(&m) else { continue };
            let Some(first) = e.cfg.model_file() else { continue };
            {
                let mut w = self.warmed.lock().unwrap();
                if w.get(&m).is_some_and(|t| t.elapsed() < WARM_EVERY) {
                    continue;
                }
                let (files, gb) = crate::mem::model_files(&first);
                if files.is_empty() || crate::mem::available_gb() < gb + crate::mem::MARGIN_GB + 2.0 {
                    continue;
                }
                w.insert(m.clone(), std::time::Instant::now());
                tracing::info!(model = %m, "warming up its files ({gb:.1} GB) for a quicker switch: a job is waiting for it");
                std::thread::spawn(move || {
                    let t0 = std::time::Instant::now();
                    match crate::mem::warm(&files) {
                        Ok(n) => tracing::info!(model = %m, "its files are warm ({:.1} GB in {:.0} s)", n as f64 / 1073741824.0, t0.elapsed().as_secs_f64()),
                        Err(e) => tracing::warn!(model = %m, "warming its files failed: {e}"),
                    }
                });
            }
        }
    }

    /// Start `entry`'s engine when this PC has the memory it took last time (waiting a little for memory a model
    /// just stopped is still giving back), and note what it takes now. Short of memory: a plain error, no load.
    async fn start_checked(&self, entry: &ModelEntry) -> Result<Loaded> {
        if let Some(need) = self.needs.get(&entry.id) {
            if let Err(free) = crate::mem::wait_for(need, crate::mem::LOAD_WAIT).await {
                let msg = format!("not enough free memory to load {}: it needs about {need:.0} GB, {free:.1} GB is free \
                                   (with {:.0} GB kept for the system). Close other programs, wait for a media job to end, \
                                   or choose a smaller model", entry.id, crate::mem::MARGIN_GB);
                self.monitor.notice(&format!("{} was not loaded: not enough free memory", entry.id));
                return Err(anyhow!(msg));
            }
        }
        // the optimizer's tuned profile, when it is on and was tuned on this hardware (OPTIMIZER-PLAN step 3)
        let mut tuned = entry.clone();
        let dir = entry.path.parent().map(Path::to_path_buf).unwrap_or_default();
        let fp = crate::machine::fingerprint(&crate::machine::facts(&dir));
        let use_tuned = crate::optimizer::tuned_args(&entry.path, &fp).inspect(|a| tuned.cfg.args = a.clone()).is_some();
        let entry = &tuned;
        let before = crate::mem::available_gb();
        let t0 = std::time::Instant::now();
        let mut l = start(entry, &self.hw, self.ready_timeout).await?;
        if use_tuned {
            l.adapted.push(format!("the tuned settings are used ({})", crate::optimizer::profile_path(&entry.path).display()));
        }
        let secs = t0.elapsed().as_secs_f64();
        self.load_s.record_mean(&entry.id, secs);
        self.queue.set_switch_cost(&entry.id, secs);
        let after = crate::mem::available_gb();
        if before > 0.0 && after > 0.0 {
            self.needs.record(&entry.id, before - after);
        }
        Ok(l)
    }

    /// The installed models, scanned again (a config pulled or edited meanwhile is seen without a restart).
    /// The folder of the run configs (PolyStrata's).
    pub fn models_dir(&self) -> PathBuf {
        self.models_dir.clone()
    }

    pub fn models(&self) -> Vec<ModelEntry> {
        let fresh = scan(&self.models_dir);
        if !fresh.is_empty() {
            *self.models.write().unwrap() = fresh;
        }
        self.models.read().unwrap().clone()
    }

    /// Whether a request for `model` (None: the loaded text model) is for a private, uncensored or abliterated model
    /// (the marks [`crate::minor_safety::applies`] reads): such a chat is answered on this machine only, never by a
    /// cluster worker and never by a remote model, not even as overflow.
    pub fn local_only_model(&self, model: Option<&str>) -> bool {
        let id = match model {
            Some(m) => m.to_string(),
            None => match self.queue.resident() {
                crate::queue::Resident::Text(id) => id,
                // nothing resident: the request runs on the model it will load, so judge that one
                _ => self.wanted_id(),
            },
        };
        self.entry(&id).is_some_and(|e| crate::minor_safety::applies(&e.id, &e.cfg))
    }

    /// The model a request that names none runs on: the loaded one, else the one last chosen or loaded (while it
    /// still is installed), else the default.
    pub fn wanted_id(&self) -> String {
        // the list as last scanned, not a new scan: /health asks every 2 s and must never wait on a disk
        let chosen = self.chosen.read().unwrap().clone();
        chosen.filter(|id| self.models.read().unwrap().iter().any(|m| &m.id == id)).unwrap_or_else(|| self.default_id.clone())
    }

    fn choose(&self, id: &str) {
        *self.chosen.write().unwrap() = Some(id.to_string());
    }

    pub fn entry(&self, id: &str) -> Option<ModelEntry> {
        let models = self.models();
        models.iter().find(|m| m.id == id).cloned().or_else(|| {
            // a part of a name is enough when only one name has it
            let hits: Vec<&ModelEntry> = models.iter().filter(|m| m.id.contains(id)).collect();
            (hits.len() == 1).then(|| hits[0].clone())
        })
    }

    /// The loaded model. One whose engine has died (killed for memory, a crash) or went out of step is dropped here,
    /// so the request that asks loads it again instead of failing on it, and every later one too.
    pub async fn current(&self) -> Option<Arc<Loaded>> {
        let l = self.current.read().await.clone()?;
        if l.engine.usable() {
            return Some(l);
        }
        let mut w = self.current.write().await;
        if w.as_ref().is_some_and(|x| Arc::ptr_eq(x, &l)) {
            *w = None;
            self.queue.set_resident(crate::queue::Resident::None);
            tracing::warn!(model = %l.entry.id, "the model's engine stopped (out of memory, or a crash): it is loaded again for the next request");
            self.monitor.notice(&format!("{}: its engine stopped unexpectedly (out of memory, or a crash) and is loaded again for the next request", l.entry.id));
        }
        None
    }

    /// The loaded model, loading the chosen (else default) one when none is (a request after an unload starts it again).
    pub async fn ensure(&self) -> Result<Arc<Loaded>> {
        self.ensure_with_turn().await.map(|(l, _)| l)
    }

    /// The model a request runs on. When none is loaded (stopped for a media job, or never started) the request
    /// waits its place in the queue, the model loads in its turn, and the turn comes back with it - so the request
    /// does not queue a second time to run.
    pub async fn ensure_with_turn(&self) -> Result<(Arc<Loaded>, Option<crate::queue::Pass>)> {
        self.ensure_with_turn_told(|_| {}).await
    }

    /// ensure_with_turn, telling `on_position` the request's place while it waits.
    pub async fn ensure_with_turn_told(&self, on_position: impl FnMut(usize)) -> Result<(Arc<Loaded>, Option<crate::queue::Pass>)> {
        if let Some(l) = self.current().await {
            return Ok((l, None));
        }
        let id = self.wanted_id();
        self.load_in_turn(id, on_position).await
    }

    /// #38 ("switch_on_request"): the other installed model a request names, by its whole name or config file. A
    /// client's own name for a model stays with the loaded one, so Claude Code's model names never stop it.
    fn requested(&self, name: Option<&str>) -> Option<ModelEntry> {
        let name = name.filter(|_| self.switch_on_request.load(std::sync::atomic::Ordering::Relaxed))?;
        self.models().into_iter().find(|m| m.id == name || m.path.file_name().and_then(|f| f.to_str()) == Some(name))
    }

    /// True when a request naming `name` has a model to load before it runs.
    pub async fn must_load(&self, name: Option<&str>) -> bool {
        match (self.current().await, self.requested(name)) {
            (None, _) => true,
            (Some(l), Some(e)) => l.entry.id != e.id,
            _ => false,
        }
    }

    /// ensure_with_turn for a request naming `name`.
    pub async fn ensure_for(&self, name: Option<&str>) -> Result<(Arc<Loaded>, Option<crate::queue::Pass>)> {
        self.ensure_for_told(name, |_| {}).await
    }

    /// ensure_for, telling `on_position` the request's place while it waits.
    pub async fn ensure_for_told(&self, name: Option<&str>, on_position: impl FnMut(usize)) -> Result<(Arc<Loaded>, Option<crate::queue::Pass>)> {
        let Some(e) = self.requested(name) else { return self.ensure_with_turn_told(on_position).await };
        if let Some(l) = self.current().await.filter(|l| l.entry.id == e.id) {
            return Ok((l, None));
        }
        self.load_in_turn(e.id, on_position).await
    }

    async fn load_in_turn(&self, id: String, on_position: impl FnMut(usize)) -> Result<(Arc<Loaded>, Option<crate::queue::Pass>)> {
        let w = self.monitor.waiting();
        let p = self.queue.enter(crate::queue::Need::Text(id.clone()), "chat", &format!("{id} (loads it)"), on_position).await
            .map_err(|t| anyhow!("{t}"))?;
        drop(w);
        let l = self.load_with_preferences(&id).await?;
        Ok((l, Some(p)))
    }

    /// Load `id`, or, when it cannot load (missing, does not fit, failed), the first of the model preferences that
    /// does; the alerts say which answered.
    async fn load_with_preferences(&self, id: &str) -> Result<Arc<Loaded>> {
        let first = match self.load_locked(id).await {
            Ok(l) => return Ok(l),
            Err(e) => e,
        };
        let prefs: Vec<String> = self.preferences.read().unwrap().iter().filter(|m| *m != id).cloned().collect();
        for m in prefs {
            if self.entry(&m).is_none() {
                continue;
            }
            if let Ok(l) = self.load_locked(&m).await {
                tracing::warn!("{id} could not be loaded ({first:#}); {m} answers instead (model_preferences)");
                self.monitor.notice(&format!("{id} could not be loaded: {m} answered instead (model_preferences)"));
                return Ok(l);
            }
        }
        Err(first)
    }

    /// The GPU's turn for one request with `model` loaded; held until the request ends. It waits its place in the
    /// queue (no time limit unless queue_max_wait_s), and the caller makes sure the model is loaded once it has it.
    pub async fn take_turn(&self, model: &str, label: &str, on_position: impl FnMut(usize))
                           -> std::result::Result<crate::queue::Pass, crate::queue::TooLong> {
        let w = self.monitor.waiting();
        let p = self.queue.enter(crate::queue::Need::Text(model.to_string()), "chat", label, on_position).await;
        drop(w);
        p
    }

    /// The whole GPU for a media job: it waits its place in the queue; with `unload_text` the text model is stopped
    /// first (it loads again with the next chat), freeing its VRAM.
    pub async fn gpu_exclusive(&self, unload_text: bool) -> Result<crate::queue::Pass> {
        self.gpu_exclusive_as(unload_text, "media", "").await
    }

    pub async fn gpu_exclusive_as(&self, unload_text: bool, kind: &str, label: &str) -> Result<crate::queue::Pass> {
        self.gpu_exclusive_needing(unload_text, kind, label, MEDIA_JOB_GB).await
    }

    /// As gpu_exclusive_as, for a job that needs `gb` of free RAM beside the media engine.
    pub async fn gpu_exclusive_needing(&self, unload_text: bool, kind: &str, label: &str, gb: f64) -> Result<crate::queue::Pass> {
        let w = self.monitor.waiting();
        let need = if unload_text { crate::queue::Need::Gpu } else { crate::queue::Need::Any };
        let p = self.queue.enter(need, kind, label, |_| {}).await
            .map_err(|t| anyhow!("{t}"))?;
        drop(w);
        if unload_text {
            // taken out first: the lock is not held while the model stops (up to 30 s)
            let old = self.current.write().await.take();
            if let Some(l) = old {
                tracing::info!(model = %l.entry.id, "stopping the text model for a media job (it loads again with the next request)");
                self.choose(&l.entry.id);
                self.snapshots.save(&l, "before the model stops").await;
                stop(&l).await;
            }
            self.queue.set_resident(crate::queue::Resident::Gpu);
        }
        // the job needs some memory beside the media engine: waited for a little (a model that just stopped is still
        // giving its memory back), then refused plainly instead of a job the system kills
        if let Err(free) = crate::mem::wait_for(gb, crate::mem::LOAD_WAIT).await {
            self.monitor.notice("a media job was refused: this PC is short of free memory");
            return Err(anyhow!("not enough free memory for the {kind} job: {free:.1} GB is free, about {:.0} GB is needed \
                                (with {:.0} GB kept for the system). Close other programs, or try again shortly",
                               gb + crate::mem::MARGIN_GB, crate::mem::MARGIN_GB));
        }
        Ok(p)
    }

    pub async fn unload(&self) {
        // an unload always waits its turn, even behind a full queue
        let _p = loop {
            match self.queue.enter(crate::queue::Need::Any, "unload", "", |_| {}).await {
                Ok(p) => break p,
                Err(_) => tokio::time::sleep(Duration::from_secs(1)).await,
            }
        };
        if let Some(l) = self.current.write().await.take() {
            self.snapshots.save(&l, "before the model stops").await;
            stop(&l).await;
        }
        self.queue.set_resident(crate::queue::Resident::None);
    }

    /// Loads a model (a switch from the web app or the API): in its place in the queue, after the jobs before it.
    pub async fn load(&self, id: &str) -> Result<Arc<Loaded>> {
        let entry = self.entry(id).ok_or_else(|| anyhow!("no installed model is named {id:?}"))?;
        runnable(&entry)?;
        if let Some(l) = self.current().await {
            if l.entry.id == entry.id {
                return Ok(l);
            }
        }
        // chosen at once: a chat sent while the switch waits or loads runs on this model, not the default
        let before = self.chosen.read().unwrap().clone();
        self.choose(&entry.id);
        let r = match self.queue.enter(crate::queue::Need::Text(entry.id.clone()), "switch", &entry.id, |_| {}).await {
            Ok(_p) => self.load_locked(&entry.id).await,
            Err(t) => Err(anyhow!("{t}")),
        };
        if r.is_err() {
            *self.chosen.write().unwrap() = self.current.read().await.as_ref().map(|l| l.entry.id.clone()).or(before);
        }
        r
    }

    /// Loads `id` (stopping the model in memory first) for the job that holds the turn.
    pub async fn load_locked(&self, id: &str) -> Result<Arc<Loaded>> {
        let entry = self.entry(id).ok_or_else(|| anyhow!("no installed model is named {id:?}"))?;
        runnable(&entry)?;
        if let Some(l) = self.current().await {
            if l.entry.id == entry.id {
                self.queue.set_resident(crate::queue::Resident::Text(entry.id.clone()));
                return Ok(l);
            }
        }
        // a model that cannot fit even with the one in memory stopped is refused before that one is stopped
        if let Some(need) = self.needs.get(&entry.id) {
            let freed = match self.current().await { Some(l) => self.needs.get(&l.entry.id).unwrap_or(0.0), None => 0.0 };
            let free = crate::mem::available_gb();
            if free > 0.0 && free + freed < need + crate::mem::MARGIN_GB {
                self.monitor.notice(&format!("{} was not loaded: not enough free memory", entry.id));
                return Err(anyhow!("not enough free memory to load {}: it needs about {need:.0} GB, {free:.1} GB is free and \
                                    the model in memory would give back about {freed:.0} GB (with {:.0} GB kept for the system). \
                                    Close other programs, or choose a smaller model; the model in memory keeps answering",
                                   entry.id, crate::mem::MARGIN_GB));
            }
        }
        let before = self.current.write().await.take();
        let before_id = before.as_ref().map(|l| l.entry.id.clone());
        if let Some(l) = before {
            self.snapshots.save(&l, "before the model stops").await;
            stop(&l).await;
        }
        match self.start_checked(&entry).await {
            Ok(l) => {
                let l = Arc::new(l);
                *self.current.write().await = Some(l.clone());
                self.choose(&entry.id);
                self.queue.set_resident(crate::queue::Resident::Text(entry.id.clone()));
                Ok(l)
            }
            Err(e) => {
                if let Some(prev) = before_id.and_then(|id| self.entry(&id)) {
                    tracing::warn!("loading {} failed ({e:#}); starting {} again", entry.id, prev.id);
                    if let Ok(l) = self.start_checked(&prev).await {
                        *self.current.write().await = Some(Arc::new(l));
                        self.queue.set_resident(crate::queue::Resident::Text(prev.id.clone()));
                    }
                } else {
                    self.queue.set_resident(crate::queue::Resident::None);
                }
                Err(e)
            }
        }
    }

    /// The optimizer's trial (OPTIMIZER-PLAN step 2): `id` started with `args` in place of its run config's, each
    /// prompt (text, tokens to make) answered greedily, then stopped. The caller holds the turn; the model in memory
    /// is stopped first and is not started again here. -> each answer's tokens and the engine's DONE.
    pub async fn trial(&self, id: &str, args: Vec<String>, prompts: &[(String, u32)])
                       -> Result<Vec<(Vec<u32>, strata_protocol::Done)>> {
        let mut entry = self.entry(id).ok_or_else(|| anyhow!("no installed model is named {id:?}"))?;
        runnable(&entry)?;
        entry.cfg.args = args;
        if let Some(l) = self.current.write().await.take() {
            self.snapshots.save(&l, "before the optimizer").await;
            stop(&l).await;
        }
        self.queue.set_resident(crate::queue::Resident::None);
        let l = start(&entry, &self.hw, self.ready_timeout).await?;
        let mut out = Vec::new();
        let mut run = async || -> Result<()> {
            for (text, max_new) in prompts {
                let ids = l.tok.encode(text, false).map_err(|e| anyhow!("{e}"))?;
                let mut rx = l.engine.generate(*max_new, strata_protocol::Sampling { temperature: Some(0.0), ..Default::default() },
                                               None, ids, None).await;
                let (mut toks, mut done) = (Vec::new(), None);
                while let Some(ev) = rx.recv().await {
                    match ev.map_err(|e| anyhow!("{e}"))? {
                        strata_engine::GenEvent::Token(t) => toks.push(t),
                        strata_engine::GenEvent::Done(d) => {
                            done = Some(d);
                            break;
                        }
                        _ => {}
                    }
                }
                out.push((toks, done.ok_or_else(|| anyhow!("the engine stopped before it finished"))?));
            }
            Ok(())
        };
        let r = run().await;
        stop(&l).await;
        r.map(|_| out)
    }

    /// The models as GET /api/models lists them.
    pub async fn list(&self) -> Value {
        let cur = self.current().await.map(|l| l.entry.id.clone());
        let models: Vec<Value> = self
            .models()
            .iter()
            .map(|m| {
                json!({
                    "id": m.id, "display_name": m.display_name(), "config": m.path.display().to_string(),
                    "context": m.cfg.max_context(), "multimodal": m.cfg.vision.is_some(),
                    // pictures: whether an encoder is there (a vision section, kept off, or an mmproj beside the model)
                    // and whether it is on - Settings › Models switches it (POST /api/models/{id}/vision)
                    "vision_available": std::fs::read_to_string(&m.path).ok().and_then(|t| serde_json::from_str::<Value>(&t).ok())
                        .is_some_and(|c| strata_hub::config::vision_available(&c)),
                    "vision_on": m.cfg.vision.is_some(),
                    "current": cur.as_deref() == Some(m.id.as_str()),
                    // the model a request loads when none is (after a media job, or before the first chat)
                    "default": m.id == self.default_id,
                    "status": if cur.as_deref() == Some(m.id.as_str()) { "loaded" } else { "available" },
                    "tuned": crate::optimizer::view(&m.path),
                    // the Workshop's marks (an abliterated model): it stays on this PC, and the minor-safety check
                    // reads every chat with it (crate::minor_safety)
                    "private": m.cfg.rest.get("private") == Some(&Value::Bool(true)),
                    // the run config's own marks, as a private-data job needs them (docs/internal/PRIVATE-DATA.md)
                    "marks": (["private", "uncensored", "abliterated"].iter().filter(|k| m.cfg.rest.get(**k) == Some(&Value::Bool(true))).collect::<Vec<_>>()),
                    "uncensored": crate::minor_safety::applies(&m.id, &m.cfg),
                    // a config `pull` marked unavailable shows its reason here (findings item 3); an empty model list is
                    // not one the server missed, so it stays null and this stays distinguishable from a real problem
                    "engine_available": m.cfg.engine_available.unwrap_or(true),
                    "problem": if m.cfg.engine_available == Some(false) {
                        json!(m.cfg.engine_unavailable_reason.clone().unwrap_or_else(|| "no engine runs this model on this machine".into()))
                    } else { Value::Null },
                })
            })
            .collect();
        json!({"models": models})
    }
}

async fn stop(l: &Loaded) {
    tracing::info!(model = %l.entry.id, "stopping");
    l.engine.shutdown().await;
    if let Some(v) = &l.vision {
        v.shutdown().await;
    }
}

async fn start(entry: &ModelEntry, hw: &Hardware, ready_timeout: Duration) -> Result<Loaded> {
    // a config with several GPUs looks again: an external card may have come up after this server started
    let fresh = (entry.cfg.gpus().len() > 1).then(Hardware::detect);
    let (cfg, vision_gpu, adapted) = adapt(&entry.cfg, fresh.as_ref().unwrap_or(hw))?;
    for n in &adapted {
        tracing::info!(model = %entry.id, "{n}");
    }
    ensure_pack(&cfg, &entry.id).await?;
    if !cfg.tokenizer.join("vocab.json").exists() {
        ensure_tokenizer(&cfg).with_context(|| format!("tokenizer of {}", entry.id))?;
    }
    let tok = Arc::new(Tokenizer::from_dir(&cfg.tokenizer).with_context(|| format!("tokenizer of {}", entry.id))?);
    let template = Arc::new(
        ChatTemplate::from_file(cfg.tokenizer.join("chat_template.jinja")).with_context(|| format!("chat template of {}", entry.id))?,
    );
    let one = |t: &str| tok.encode(t, true).ok().filter(|v| v.len() == 1).map(|v| v[0]);
    let mut call_format = if strata_frontend::formats::is_inkling_template(template.source()) {
        // Inkling's parts are marked by special tokens, so this is the template to detect by content; the GGUF's
        // pre-tokenizer can also name it ("inkling2"), but detection holds even when it names nothing.
        strata_frontend::formats::CallFormat::Inkling
    } else {
        strata_frontend::formats::CallFormat::from_pre(tok.pre())
    };
    // a config may name its format directly (an architecture no detector matches, or a test forcing one); it wins over
    // the inference above.
    if let Some(strata_frontend::formats::CallFormat::Inkling) = cfg.rest.get("call_format").and_then(|v| v.as_str().map(strata_frontend::formats::CallFormat::from_name)) {
        call_format = strata_frontend::formats::CallFormat::Inkling;
    }
    // the token standing for a picture in the template's output, and the marker before it: Qwen-VL style
    // <|vision_start|><|image_pad|>; Inkling's template writes <|content_image|><|unused_200054|> (llama.cpp's
    // mtmd puts the picture right after <|content_image|>, so 200054 is the picture's place, step I5)
    let (pad_text, start_text) = if call_format == strata_frontend::formats::CallFormat::Inkling {
        ("<|unused_200054|>", "<|content_image|>")
    } else {
        ("<|image_pad|>", "<|vision_start|>")
    };
    let pad = one(pad_text);
    let vision_start = template.source().contains(start_text).then(|| one(start_text)).flatten();
    let pad_literal = tok.encode(pad_text, false).unwrap_or_default();
    let turn_ids: Vec<u32> = call_format.turn_openers().iter().filter_map(|t| one(t)).collect();
    let mut stop_ids: std::collections::HashSet<u32> = match one("<|im_end|>") {
        Some(im_end) => [Some(im_end), one("<|endoftext|>")].into_iter().flatten().collect(),
        // not a ChatML model (GLM): the ids its GGUF names for the end of the text, the turn and the message
        None => ["tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id", "tokenizer.ggml.eom_token_id"]
            .iter()
            .filter_map(|k| tok.special_id(k))
            .collect(),
    };
    let mut think_open_ids = Vec::new();
    if call_format == strata_frontend::formats::CallFormat::Gemma {
        // after its calls Gemma opens the tools' answer, which is the client's to give; and a finetune's GGUF can
        // name only <eos>, so the end of its turn is a stop by its text too
        stop_ids.extend(one("<|tool_response>"));
        stop_ids.extend(one("<turn|>"));
        think_open_ids = tok.encode(strata_frontend::formats::GEMMA_THOUGHT, true).unwrap_or_default();
    }
    if call_format == strata_frontend::formats::CallFormat::Glm {
        // #70 (PolyStrata a8d9d6b0): GLM ends its turn with <|user|> and a tool call with <|observation|>, which
        // llama.cpp's converter names eot and eom; a GGUF can name neither (REAP50: eos only) and the reply then ran
        // on. Flint, which writes GLM's calls, also opens a developer turn.
        for end in ["<|user|>", "<|observation|>", "<|developer|>"] {
            stop_ids.extend(one(end));
        }
        think_open_ids = tok.encode("<think>", true).unwrap_or_default();
    }
    if call_format == strata_frontend::formats::CallFormat::Inkling {
        // the reply ends at content_model_end_sampling (a GGUF naming only eos would otherwise run on); the
        // model also opens each block with <|message_model|>, already the turn opener above.
        stop_ids.extend(one("<|content_model_end_sampling|>"));
    }
    let family = cfg.family();
    // the image encoder first: the engine sizes its expert cache to the VRAM it finds free, so an encoder started
    // after it finds none (PolyStrata starts them in this order too)
    let vision = match &cfg.vision {
        Some(v) => {
            let env = child_env(&cfg);
            match Vision::start(v, vision_gpu, &env, cfg.log.as_deref()).await {
                Ok(vis) => Some(vis),
                Err(e) => {
                    tracing::warn!(model = %entry.id, "image encoder did not start ({e}); images are off for this model");
                    None
                }
            }
        }
        None => None,
    };
    let stuck = strata_engine::end_leftover_engines(&cfg.exe, Duration::from_secs(120)).await;
    if !stuck.is_empty() {
        tracing::warn!("the engine from an earlier run (process {stuck:?}) was told to stop but still holds its memory after 120 s; \
                        starting beside it can leave this PC short of RAM");
    }
    tracing::info!(model = %entry.id, family = ?family, "starting the engine");
    let engine = match Engine::start(&cfg, ready_timeout).await {
        Ok(e) => e,
        Err(e) => {
            if let Some(v) = &vision {
                v.shutdown().await;
            }
            return Err(anyhow::Error::new(e).context(format!("engine of {}", entry.id)));
        }
    };
    let sampling_defaults = crate::settings::config_sampling(&cfg.rest).map_err(anyhow::Error::msg)?;
    let max_context = cfg.max_context();
    let prompts = PromptBuilder::new(template, tok.clone()).with_format(call_format);
    Ok(Loaded {
        entry: ModelEntry { cfg, ..entry.clone() },
        tok,
        prompts,
        engine,
        vision,
        turn_ids,
        call_format,
        stop_ids,
        think_open_ids,
        max_context,
        family,
        pad,
        vision_start,
        pad_literal,
        tool_orders: ToolOrders::default(),
        adapted,
        shared: std::sync::RwLock::new(crate::settings::read_shared(&entry.path)),
        sampling_defaults,
        reasoning_memory: Default::default(),
        held: Default::default(),
    })
}

/// A config that names a pack (`--pack DIR`) not built yet - a model just downloaded, or one whose files were updated -
/// gets it built here from the config's model file, as `am2strata-run iq-pack` builds it, before its engine starts.
async fn ensure_pack(cfg: &strata_engine::RunConfig, id: &str) -> Result<()> {
    let Some(dir) = cfg.args.windows(2).find(|w| w[0] == "--pack").map(|w| std::path::PathBuf::from(&w[1])) else { return Ok(()) };
    if dir.join("index.txt").exists() {
        return Ok(());
    }
    let gguf = cfg.args.windows(2).find(|w| w[0] == "--model" || w[0] == "--native").map(|w| std::path::PathBuf::from(&w[1]))
        .with_context(|| format!("{id}: the config names a pack ({}) but no model file to build it from", dir.display()))?;
    tracing::info!(model = %id, "building the pack {} from {} (first load, or the model files changed)", dir.display(), gguf.display());
    let t0 = std::time::Instant::now();
    // as stored first; a file whose small tensors the engine needs in BF16 (a Q5_K_M's Q8_0 hyper-connection
    // projections) is built again with --compat-bf16, as Strata's setup does for those quantizations
    let built = tokio::task::spawn_blocking(move || {
        let mut o = strata_pack::iq_pack::Options { gguf, out: dir, base: None, skip_experts: false, compat_bf16: false, experts_bin: false };
        match strata_pack::iq_pack::run(&o) {
            Err(e) if e.contains("--compat-bf16") => {
                tracing::info!("the pack needs --compat-bf16 (some small tensors are quantized): building it with that");
                o.compat_bf16 = true;
                strata_pack::iq_pack::run(&o)
            }
            r => r,
        }
    }).await?;
    built.map_err(|e| anyhow!("building the pack for {id}: {e}"))?;
    tracing::info!(model = %id, "pack built in {:.1} s", t0.elapsed().as_secs_f64());
    Ok(())
}

/// A config whose tokenizer folder is missing (a shared config beside freshly downloaded files): write it from the
/// model's GGUF, as `am2strata-run pull` does. The folder must be named `tokenizer`, as packs lay it out.
fn ensure_tokenizer(cfg: &strata_engine::RunConfig) -> Result<()> {
    let dir = &cfg.tokenizer;
    anyhow::ensure!(dir.file_name().is_some_and(|n| n == "tokenizer"),
                    "{} does not exist (only a folder named tokenizer can be made from the model)", dir.display());
    let gguf = cfg.args.windows(2).find(|w| w[0] == "--model" || w[0] == "--native").map(|w| std::path::PathBuf::from(&w[1]))
        .or_else(|| cfg.vision.as_ref().map(|v| v.model.clone()))
        .with_context(|| format!("{} does not exist, and the config names no model file to make it from", dir.display()))?;
    let pack = dir.parent().unwrap_or(std::path::Path::new("."));
    tracing::info!("writing the tokenizer from {} into {}", gguf.display(), dir.display());
    let g = if gguf.extension().is_some_and(|e| e == "kosha" || e == "am2aipac") { pack_header(&gguf)? } else { strata_gguf::Gguf::open(&gguf).with_context(|| format!("reading {}", gguf.display()))? };
    strata_gguf::extract_tokenizer(&g, pack).map_err(|e| anyhow::anyhow!("{e}"))?;
    Ok(())
}

/// The model's GGUF header as a model pack (`.kosha`, or the older `.am2aipac`) keeps it: the vocabulary and chat template come from there.
#[cfg(feature = "pack")]
fn pack_header(path: &Path) -> Result<strata_gguf::Gguf> {
    let pk = am2pack::Pack::open(path).map_err(|e| anyhow!("{e}"))?;
    let header = pk.source("model").and_then(|s| pk.gguf_header(s)).with_context(|| format!("{} holds no model header", path.display()))?;
    strata_gguf::Gguf::from_bytes(path, header).with_context(|| format!("reading the model header in {}", path.display()))
}

#[cfg(not(feature = "pack"))]
fn pack_header(path: &Path) -> Result<strata_gguf::Gguf> {
    Err(anyhow!("{}: this build reads no model packs (built without the pack feature)", path.display()))
}

#[cfg(test)]
mod split_tests {
    use super::layer_split_value as v;
    use serde_json::json;

    #[test]
    fn layer_split_values() {
        assert_eq!(v(None, 2).unwrap(), "auto");
        assert_eq!(v(Some(&json!("Auto")), 2).unwrap(), "auto");
        assert_eq!(v(Some(&json!("24")), 2).unwrap(), "24");
        assert_eq!(v(Some(&json!(24)), 2).unwrap(), "24");
        assert_eq!(v(Some(&json!([24, 36, 42])), 4).unwrap(), "24,36,42");
        assert!(v(Some(&json!("24,16,12,12")), 4).is_err(), "counts per card are refused");
        assert!(v(Some(&json!("24,36")), 2).is_err(), "too many numbers");
        assert!(v(Some(&json!("1")), 2).is_err(), "from 2 up");
    }
}

#[cfg(all(test, feature = "pack"))]
mod pack_tokenizer_tests {
    /// AM2_TEST_PACK=<file>.kosha AM2_TEST_TOKENIZER=<the tokenizer folder written from that model's GGUF>: the
    /// folder written from the pack's header holds the same files.
    #[test]
    #[ignore]
    fn the_tokenizer_from_a_pack_is_the_ggufs() {
        let (pack, want) = (std::env::var("AM2_TEST_PACK").unwrap(), std::env::var("AM2_TEST_TOKENIZER").unwrap());
        let out = std::env::temp_dir().join(format!("am2-pack-tok-{}", std::process::id()));
        std::fs::create_dir_all(&out).unwrap();
        let g = super::pack_header(std::path::Path::new(&pack)).unwrap();
        strata_gguf::extract_tokenizer(&g, &out).unwrap();
        let mut n = 0;
        for f in std::fs::read_dir(&want).unwrap().flatten() {
            let got = std::fs::read(out.join("tokenizer").join(f.file_name())).unwrap_or_else(|e| panic!("{:?}: {e}", f.file_name()));
            assert!(got == std::fs::read(f.path()).unwrap(), "{:?} differs", f.file_name());
            n += 1;
        }
        assert!(n >= 4, "only {n} files compared");
        std::fs::remove_dir_all(&out).ok();
    }
}

#[cfg(test)]
mod chosen_tests {
    use super::*;

    fn dir_with(models: &[&str]) -> PathBuf {
        let d = std::env::temp_dir().join(format!("am2-chosen-{}-{}", std::process::id(), models.join("-")));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        for m in models {
            std::fs::write(d.join(format!("strata-{m}.json")), format!(r#"{{"model_name":"{m}","exe":"engine","tokenizer":"tok.json","args":[]}}"#)).unwrap();
        }
        d
    }

    #[tokio::test]
    async fn a_request_naming_no_model_follows_the_last_choice_not_the_default() {
        let d = dir_with(&["tiel", "qwen4"]);
        let m = Manager::new(scan(&d), d.clone(), "tiel".into(), Duration::from_secs(1), d.join("mem"), None);
        assert_eq!(m.wanted_id(), "tiel", "nothing chosen yet: the default");
        m.choose("qwen4");
        assert_eq!(m.wanted_id(), "qwen4", "chosen (mid-switch, after a media job or an unload): that one");
        std::fs::remove_file(d.join("strata-qwen4.json")).unwrap();
        m.models(); // the next scan (the models list, a load) sees it gone
        assert_eq!(m.wanted_id(), "tiel", "the chosen model was removed: the default again");
        let _ = std::fs::remove_dir_all(&d);
    }
}
