//! The run config for a downloaded model (strata-<id>.json, beside the PolyStrata ones so both servers list it), with
//! its tokenizer folder extracted from the GGUF, written as PolyStrata's setup writes a strata-poly model's.

use serde_json::{json, Map, Value};
use std::path::{Path, PathBuf};
use strata_gguf::{extract_tokenizer, Gguf};

/// GGUF architectures strata-poly runs (src/poly/engine.cpp Engine::open), with their display family.
pub const POLY_ARCHS: [(&str, &str); 9] = [("qwen35moe", "Qwen3.5/3.6 MoE"), ("clover_moe", "Clover-35B-A3B"), ("glm5next", "GLM-5 Next"), ("glm5-next", "GLM-5 Next"),
                                           ("gemma4", "Gemma 4"), ("deepseek4", "DeepSeek V4"), ("lfm2moe", "LFM2 MoE"),
                                           ("flint", "Flint 40B-A2.5B"), ("kolibri1", "Kolibri 1")];

/// GGUF architectures am2strata-hybrid runs (crates/strata-hybrid, checked against llama.cpp), with their family.
pub const HYBRID_ARCHS: [(&str, &str); 9] = [("nemotron_h_moe", "Nemotron-H MoE"), ("nemotron_h", "Nemotron-H"), ("deepseek2", "GLM-4.7-Flash / DeepSeek"),
                                             ("llama", "Llama / Mistral / Mixtral"), ("mistral3", "Mistral 3"), ("qwen3", "Qwen3"), ("qwen3moe", "Qwen3 MoE"),
                                             ("inkling2", "Inkling 2"), ("inkling2_loop", "Inkling 2 (looped)")];

/// Architectures whose pictures the Rust engine reads, with am2strata-vision (crates/strata-hybrid/src/vision.rs):
/// Inkling's inkling2v encoder, and the Qwen3-VL encoder (qwen3vl_merger) of the Qwen3.8 Flash Next family.
pub const VISION_ARCHS: [&str; 3] = ["inkling2", "inkling2_loop", "qwen4exp"];

/// Architectures the Rust engine also runs, which it runs only when strata-poly and strata are not here: a release without them.
pub const RUST_FALLBACK_ARCHS: [(&str, &str); 2] = [("qwen35moe", "Qwen3.5/3.6 MoE"), ("qwen4exp", "Qwen3.8 Flash Next")];


/// The NVIDIA cards here (0 without nvidia-smi).
fn nvidia_count() -> usize {
    std::process::Command::new("nvidia-smi").arg("-L").output().ok()
        .map(|o| String::from_utf8_lossy(&o.stdout).lines().filter(|l| l.starts_with("GPU ")).count()).unwrap_or(0)
}

/// The Rust engine beside this program, as a release lays them out.
fn bundled_engine() -> Option<PathBuf> {
    let exe = std::env::current_exe().ok()?.with_file_name(format!("am2strata-hybrid{}", std::env::consts::EXE_SUFFIX));
    exe.exists().then_some(exe)
}

/// The strata engine (C++, the fast one for the Qwen3.8 Flash Next family) in the PolyStrata folder.
fn strata_engine(models_dir: &Path) -> Option<PathBuf> {
    let exe = models_dir.join("engine").join(format!("strata{}", std::env::consts::EXE_SUFFIX));
    exe.exists().then_some(exe)
}

/// Whether the strata engine runs this qwen4exp file: its kernels are built for Qwen3.8 Flash Next's geometry
/// (width 2560, 512 experts; src/kernels/cuda/ple.cu asserts the width), so another size of the family - AtomicChat's
/// Qwen4-35B-A3B is 2048 wide with 256 experts - goes to the Rust engine, which reads the sizes from the file.
pub fn strata_runs(g: &Gguf, models_dir: &Path) -> bool {
    g.architecture() == Some("qwen4exp") && strata_engine(models_dir).is_some()
        && g.arch_u64("embedding_length") == Some(2560) && g.arch_u64("expert_count") == Some(512)
}

/// The friendly name of this machine's operating system, for the "no engine on this ..." message (findings item 3).
pub fn friendly_os() -> &'static str {
    match std::env::consts::OS { "macos" => "Mac", _ => std::env::consts::OS }
}

/// When no engine here can run `arch`, the plain reason. None means an engine runs it: the Rust engine covers
/// HYBRID_ARCHS (and, on a release without strata-poly, RUST_FALLBACK_ARCHS); otherwise strata-poly does when it is
/// installed. This is what makes a pulled architecture show as unavailable with a reason instead of failing at load.
pub fn no_engine(arch: &str, models_dir: &Path) -> Option<String> {
    let rust_runs = HYBRID_ARCHS.iter().any(|(a, _)| *a == arch) || arch == "qwen4exp"
        || (bundled_engine().is_some() && RUST_FALLBACK_ARCHS.iter().any(|(a, _)| *a == arch));
    if rust_runs { return None; }
    let poly_installed = models_dir.join("engine-poly").join(format!("strata-poly{}", std::env::consts::EXE_SUFFIX)).exists();
    (!poly_installed).then(|| format!("{arch} has no engine on this {} yet", friendly_os()))
}

pub struct Plan {
    pub id: String,
    pub display: String,
    pub arch: String,
    pub native_context: Option<u64>,
}

/// What a model file is and whether an engine here runs it.
pub fn inspect(first_shard: &Path) -> Result<Gguf, String> {
    Gguf::open(first_shard).map_err(|e| e.to_string())
}

pub fn supported(arch: &str) -> Result<&'static str, String> {
    if bundled_engine().is_some() {
        if let Some((_, fam)) = RUST_FALLBACK_ARCHS.iter().find(|(a, _)| *a == arch) {
            return Ok(fam);
        }
    }
    if let Some((_, fam)) = POLY_ARCHS.iter().find(|(a, _)| *a == arch) {
        return Ok(fam);
    }
    if let Some((_, fam)) = HYBRID_ARCHS.iter().find(|(a, _)| *a == arch) {
        return Ok(fam);
    }
    if arch == "qwen4exp" {
        // the strata engine when the model has Qwen3.8 Flash Next's geometry, else the Rust engine; either way the
        // pack is built on the first load (see `write`)
        return Ok("Qwen3.8 Flash Next family");
    }
    let list: Vec<&str> = POLY_ARCHS.iter().chain(HYBRID_ARCHS.iter()).map(|(a, _)| *a).collect();
    Err(format!("its architecture is '{arch}', which no engine here runs yet (the engines run: {})", list.join(", ")))
}

/// The first layer whose routed experts' gate and up are stored with different types ("blk.16: IQ2_S and IQ3_XXS"),
/// which strata-poly's Engine::load() refuses (it computes the two as one); None for none or a file it cannot read.
/// PolyStrata setup.py mixed_gate_up (c54f0eaf), over every shard of a split file.
pub fn mixed_gate_up(first_shard: &Path) -> Option<String> {
    let mut types = std::collections::HashMap::new();
    for p in strata_gguf::shards(first_shard) {
        let g = Gguf::open(&p).ok()?;
        for t in &g.tensors {
            types.insert(t.name.clone(), t.type_name());
        }
    }
    let mut names: Vec<&String> = types.keys().filter(|n| n.contains(".ffn_gate_exps.")).collect();
    names.sort_by_key(|n| n.split('.').nth(1).and_then(|l| l.parse::<usize>().ok()).unwrap_or(0));
    for n in names {
        let up = types.get(&n.replace(".ffn_gate_exps.", ".ffn_up_exps."));
        if let Some(up) = up.filter(|u| **u != types[n]) {
            return Some(format!("{}: {} and {up}", n.split(".ffn_").next().unwrap_or(n), types[n]));
        }
    }
    None
}

/// A config id from a file name: lower case, the shard suffix and extension dropped.
pub fn id_of(file: &str) -> String {
    let stem = file.trim_end_matches(".gguf");
    let stem = match stem.rsplit_once("-of-") {
        Some((head, _)) => head.rsplit_once('-').map(|(b, _)| b).unwrap_or(stem),
        None => stem,
    };
    stem.to_lowercase().chars().map(|c| if c.is_ascii_alphanumeric() || c == '.' || c == '-' || c == '_' { c } else { '-' }).collect()
}

/// The keys a new config copies from an existing one, so it serves the same way (port, address, key, ...).
const SHARED_KEYS: [&str; 7] = ["port", "host", "api_key", "lib_dirs", "trusted_origins", "cors_origins", "fit_max_tokens"];

pub struct Written {
    pub config: PathBuf,
    pub tokenizer: PathBuf,
}

/// Write the tokenizer folder and strata-<id>.json. `models_dir`: the PolyStrata folder (configs, engines);
/// `packs`: where the model's tokenizer and expert profile go; `mmproj`: the picture encoder file, if fetched.
pub fn write(models_dir: &Path, packs: &Path, model: &Path, g: &Gguf, mmproj: Option<&Path>, context: Option<u64>,
             id: &str, display: &str) -> Result<Written, String> {
    let arch = g.architecture().unwrap_or("").to_string();
    supported(&arch)?;
    let pack = packs.join(id);
    extract_tokenizer(g, &pack).map_err(|e| e.to_string())?;
    // findings item 3: no engine here runs this architecture. Still write the config `pull` was asked to (the files are
    // already downloaded), marked unavailable with the reason, so the server lists the model as unavailable rather than
    // loading it and failing "no installed model". The exe points where strata-poly would be; nothing about it runs here.
    if let Some(reason) = no_engine(&arch, models_dir) {
        let cfg = json!({
            "exe": models_dir.join("engine-poly").join("strata-poly"),
            "args": vec![json!("--model"), json!(model), json!("--max-context"), json!(context.unwrap_or(32768).to_string())],
            "cwd": models_dir, "tokenizer": pack.join("tokenizer"),
            "model_name": id, "display_name": display,
            "log": models_dir.join(format!("strata-{id}.log")), "pulled_by": "am2strata",
            "engine_available": false, "engine_unavailable_reason": reason,
        });
        let path = models_dir.join(format!("strata-{id}.json"));
        std::fs::write(&path, pretty1(&cfg)).map_err(|e| format!("{}: {e}", path.display()))?;
        return Ok(Written { config: path, tokenizer: pack.join("tokenizer") });
    }
    if strata_runs(g, models_dir) {
        let path = write_strata(models_dir, &pack, model, g, mmproj, context, id, display)?;
        return Ok(Written { config: path, tokenizer: pack.join("tokenizer") });
    }
    let poly = models_dir.join("engine-poly");
    if POLY_ARCHS.iter().any(|(a, _)| *a == arch) {
        if let Some(m) = mixed_gate_up(model) {
            return Err(format!("{} stores its experts' gate and up with different types ({m}), which the strata-poly engine \
                                does not run: it computes the two as one. Use a quantization that keeps them alike", model.display()));
        }
    }
    let native = g.arch_u64("context_length");
    let ctx = context.or(native).unwrap_or(32768).min(native.unwrap_or(u64::MAX));
    let bundled = bundled_engine();
    let no_poly = !poly.join(format!("strata-poly{}", std::env::consts::EXE_SUFFIX)).exists();
    if HYBRID_ARCHS.iter().any(|(a, _)| *a == arch) || arch == "qwen4exp"
        || (no_poly && bundled.is_some() && RUST_FALLBACK_ARCHS.iter().any(|(a, _)| *a == arch)) {
        // the Rust engine: its pack is built on the first load (Prastara runs iq-pack before starting the engine), the
        // expert profile is learned while it runs, and the hottest experts stay in RAM
        let ctx = context.unwrap_or(ctx.min(32768));
        let mut args = vec![json!("--model"), json!(model), json!("--max-context"), json!(ctx.to_string()), json!("--pack"), json!(pack)];
        if g.arch_u64("expert_count").is_some_and(|n| n > 0) {
            let prof = pack.join("expert-profile.bin");
            args.extend([json!("--expert-profile"), json!(prof), json!("--expert-profile-save"), json!(prof), json!("--resident-experts")]);
        }
        // weights on the NVIDIA card when there is one: its memory less 2 GiB (the attention cache, the runtime);
        // what does not fit stays on the CPU (docs/GPU-PLAN.md). Other GPUs are added by hand ("hip:0=6").
        // A release's engine has no CUDA: it starts on the CPU, and --devices vulkan:discrete=8 puts weights on any GPU.
        // every NVIDIA card takes weights (cuda:0=14,cuda:1=14 on two 16 GB cards): one card alone left half the
        // experts on the CPU for a 35B MoE (7 tok/s on Qwen4-35B-A3B)
        let cards: Vec<String> = nvidia_gibs().into_iter().enumerate().filter(|(_, g)| *g > 4.0)
            .map(|(i, g)| format!("cuda:{i}={:.0}", g - 2.0)).collect();
        if !cards.is_empty() && bundled.is_none() {
            args.extend([json!("--devices"), json!(cards.join(","))]);
        }
        let (exe, cwd) = match &bundled {
            Some(e) => (json!(e), json!(models_dir)),
            None => (json!("${AM2STRATA_HOME}/crates/strata-hybrid/target/release/am2strata-hybrid"), json!("${AM2STRATA_HOME}")),
        };
        let mut cfg = json!({
            "exe": exe, "args": args, "cwd": cwd,
            "tokenizer": pack.join("tokenizer"), "model_name": id, "display_name": display,
            "log": models_dir.join(format!("strata-{id}.log")), "pulled_by": "am2strata",
        });
        // pictures (and a video's frames) for Inkling: its image encoder in Rust, am2strata-vision (I6v), on the CPU,
        // beside the engine; the engine takes its rows with GENI
        if let Some(mm) = mmproj.filter(|_| VISION_ARCHS.contains(&arch.as_str())) {
            let vision_exe = match &bundled {
                Some(e) => json!(e.with_file_name(format!("am2strata-vision{}", std::env::consts::EXE_SUFFIX))),
                None => json!("${AM2STRATA_HOME}/crates/strata-hybrid/target/release/am2strata-vision"),
            };
            cfg["vision"] = json!({"exe": vision_exe, "mmproj": mm, "model": model, "gpu": false, "max_tokens": 1024});
        }
        let path = models_dir.join(format!("strata-{id}.json"));
        std::fs::write(&path, pretty1(&cfg)).map_err(|e| format!("{}: {e}", path.display()))?;
        return Ok(Written { config: path, tokenizer: pack.join("tokenizer") });
    }
    let mut args = vec![json!("--model"), json!(model), json!("--max-context"), json!(ctx.to_string()),
                        json!("--expert-profile"), json!(pack.join("expert-profile.txt")),
                        // strata-poly sizes it from the free RAM (PolyStrata b3f34db6)
                        json!("--conversation-cache-mib"), json!("auto")];
    if arch == "qwen35moe" {
        args.extend([json!("--kv"), json!("q8_0")]);
    }
    let mut cfg = json!({
        "exe": poly.join("strata-poly"), "args": args, "cwd": models_dir, "tokenizer": pack.join("tokenizer"),
        "model_name": id, "display_name": display, "log": models_dir.join(format!("strata-{id}.log")), "gpu": 0,
        "pulled_by": "am2strata",
    });
    // its tool calls are JSON inside the wrapper: read with the recovery (PolyStrata setup.py "tool_call_recovery")
    if arch == "kolibri1" {
        cfg["tool_call_recovery"] = json!(true);
    }
    // serve like the installed models: copy the shared keys from an existing config (the first one found)
    if let Some(existing) = first_config(models_dir) {
        if let Some(o) = existing.as_object() {
            for k in SHARED_KEYS {
                if let Some(v) = o.get(k) {
                    cfg[k] = v.clone();
                }
            }
        }
    }
    if cfg.get("lib_dirs").is_none() {
        cfg["lib_dirs"] = json!(["/usr/local/cuda/bin", "/usr/local/cuda/lib64"]);
    }
    if let Some(mm) = mmproj {
        cfg["vision"] = json!({"exe": poly.join("strata-vision"), "mmproj": mm, "model": model, "gpu": true, "max_tokens": 1024});
    }
    let path = models_dir.join(format!("strata-{id}.json"));
    std::fs::write(&path, pretty1(&cfg)).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(Written { config: path, tokenizer: pack.join("tokenizer") })
}

/// Mark a written run config private (it stays on this PC) and, when `uncensored`, uncensored too.
pub fn mark_private(path: &Path, uncensored: bool) -> Result<(), String> {
    let mut cfg: Value = std::fs::read_to_string(path).ok().and_then(|t| serde_json::from_str(&t).ok())
        .ok_or_else(|| format!("{}: the run config just written cannot be read", path.display()))?;
    cfg["private"] = json!(true);
    if uncensored {
        cfg["uncensored"] = json!(true);
    }
    std::fs::write(path, pretty1(&cfg)).map_err(|e| format!("{}: {e}", path.display()))
}

/// The model file a run config runs (`--model`, or `--native` for the strata engine).
pub fn config_model(cfg: &Value) -> Option<PathBuf> {
    let a = cfg["args"].as_array()?;
    a.windows(2).find(|w| w[0] == "--model" || w[0] == "--native").and_then(|w| w[1].as_str()).map(PathBuf::from)
}

/// The picture encoder (mmproj*.gguf) beside a model file, the BF16 or F16 one first.
pub fn find_mmproj(model: &Path) -> Option<PathBuf> {
    let mut c: Vec<PathBuf> = std::fs::read_dir(model.parent()?).ok()?.flatten().map(|e| e.path()).filter(|p| {
        p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.to_lowercase().starts_with("mmproj") && n.ends_with(".gguf"))
    }).collect();
    let rank = |p: &PathBuf| { let n = p.to_string_lossy().to_uppercase(); if n.contains("BF16") { 0 } else if n.contains("F16") { 1 } else { 2 } };
    c.sort_by_key(|p| (rank(p), p.clone()));
    c.into_iter().next()
}

/// The vision section a run config gets for `mmproj`, by the engine it runs: the strata engine's strata-vision (on
/// the GPU, with --vision), strata-poly's, or the Rust engine's am2strata-vision (on the CPU) for the architectures it
/// encodes (VISION_ARCHS). None when no encoder here reads this model's pictures.
pub fn vision_section(models_dir: &Path, cfg: &Value, arch: &str, mmproj: &Path) -> Option<Value> {
    let model = config_model(cfg)?;
    let exe = cfg["exe"].as_str().unwrap_or("");
    let stem = Path::new(exe).file_stem().and_then(|s| s.to_str()).unwrap_or("");
    match stem {
        "strata" => Some(json!({"exe": Path::new(exe).with_file_name(format!("strata-vision{}", std::env::consts::EXE_SUFFIX)),
                                "mmproj": mmproj, "model": model, "gpu": true, "max_tokens": 1024})),
        "strata-poly" => Some(json!({"exe": models_dir.join("engine-poly").join("strata-vision"), "mmproj": mmproj, "model": model,
                                     "gpu": true, "max_tokens": 1024})),
        "am2strata-hybrid" if VISION_ARCHS.contains(&arch) => {
            let vexe = if exe.contains("${") {
                json!(exe.replace("am2strata-hybrid", "am2strata-vision"))
            } else {
                json!(Path::new(exe).with_file_name(format!("am2strata-vision{}", std::env::consts::EXE_SUFFIX)))
            };
            Some(json!({"exe": vexe, "mmproj": mmproj, "model": model, "gpu": false, "max_tokens": 1024}))
        }
        _ => None,
    }
}

/// Switch a run config's pictures on or off. Off keeps the section as "vision_off" (and drops the strata engine's
/// --vision), so on puts the same one back; on without one builds it from the mmproj beside the model. Returns
/// whether pictures are on now.
pub fn set_vision(models_dir: &Path, path: &Path, on: bool) -> Result<bool, String> {
    let mut cfg: Value = std::fs::read_to_string(path).ok().and_then(|t| serde_json::from_str(&t).ok())
        .ok_or_else(|| format!("{}: the run config cannot be read", path.display()))?;
    let o = cfg.as_object_mut().ok_or("the run config is not an object")?;
    if on {
        if o.contains_key("vision") {
            return Ok(true);
        }
        let section = match o.remove("vision_off") {
            Some(v) => v,
            None => {
                let snapshot = Value::Object(o.clone());
                let model = config_model(&snapshot).ok_or("the run config names no model file")?;
                let mm = find_mmproj(&model).ok_or("no picture encoder (mmproj*.gguf) is beside the model file")?;
                let arch = Gguf::open(&model).ok().and_then(|g| g.architecture().map(String::from)).unwrap_or_default();
                vision_section(models_dir, &snapshot, &arch, &mm)
                    .ok_or_else(|| format!("no picture encoder here reads {arch} models yet"))?
            }
        };
        o.insert("vision".into(), section);
        if Path::new(o.get("exe").and_then(|e| e.as_str()).unwrap_or("")).file_stem().is_some_and(|s| s == "strata") {
            if let Some(a) = o.get_mut("args").and_then(|a| a.as_array_mut()) {
                if !a.iter().any(|x| x == "--vision") {
                    a.push(json!("--vision"));
                }
            }
        }
    } else {
        if let Some(v) = o.remove("vision") {
            o.insert("vision_off".into(), v);
        }
        if let Some(a) = o.get_mut("args").and_then(|a| a.as_array_mut()) {
            a.retain(|x| x != "--vision");
        }
    }
    std::fs::write(path, pretty1(&cfg)).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(on)
}

/// Whether a run config could read pictures: it has a vision section (on or kept off) or an mmproj beside its model.
pub fn vision_available(cfg: &Value) -> bool {
    cfg.get("vision").is_some_and(|v| !v.is_null()) || cfg.get("vision_off").is_some()
        || config_model(cfg).and_then(|m| find_mmproj(&m)).is_some()
}

/// Flags of an existing strata-engine config that name its own model's files: not copied to another model.
const STRATA_MODEL_FLAGS: [&str; 7] = ["--pack", "--native", "--native-dense-gguf", "--ple-gguf", "--embd-gguf", "--max-context", "--vision"];

/// The run config of a Qwen3.8 Flash Next family model on the strata engine ([`strata_runs`]). The engine's tuning
/// (expert cache, KV form and streaming, the MTP draft layer, which comes from the original Qwen checkpoint and so fits
/// every model of this geometry, the expert profile) is copied from an installed strata config when there is one;
/// the model's own files are this download's: `--native` shard 1 (the engine finds the PLE shard itself), and the pack
/// Prastara builds on the first load (iq-pack, with --compat-bf16 when the file needs it).
fn write_strata(models_dir: &Path, pack: &Path, model: &Path, g: &Gguf, mmproj: Option<&Path>, context: Option<u64>,
                id: &str, display: &str) -> Result<PathBuf, String> {
    let native = g.arch_u64("context_length");
    let template = strata_template(models_dir);
    let tpl_args: Vec<String> = template.as_ref().and_then(|t| t["args"].as_array())
        .map(|a| a.iter().filter_map(|v| v.as_str().map(String::from)).collect()).unwrap_or_default();
    let tpl_ctx = tpl_args.windows(2).find(|w| w[0] == "--max-context").and_then(|w| w[1].parse::<u64>().ok());
    let ctx = context.or(tpl_ctx).unwrap_or(32768).min(native.unwrap_or(u64::MAX));
    let mut args = vec![json!("--pack"), json!(pack), json!("--native"), json!(model)];
    if template.is_some() {
        let mut i = 0;
        while i < tpl_args.len() {
            let flag = &tpl_args[i];
            let takes_value = tpl_args.get(i + 1).is_some_and(|v| !v.starts_with("--"));
            if flag.starts_with("--") && !STRATA_MODEL_FLAGS.contains(&flag.as_str()) {
                args.push(json!(flag));
                if takes_value {
                    args.push(json!(tpl_args[i + 1]));
                }
            }
            i += if takes_value { 2 } else { 1 };
        }
    } else {
        args.extend([json!("--expert-cache"), json!("auto"), json!("--prefill"), json!("auto")]);
        if ctx > 8192 {
            args.extend([json!("--kv"), json!("k8v4")]);
        }
    }
    args.extend([json!("--max-context"), json!(ctx.to_string())]);
    if mmproj.is_some() {
        args.push(json!("--vision"));
    }
    let mut cfg = json!({
        "exe": strata_engine(models_dir).ok_or("the strata engine is not installed")?, "args": args, "cwd": models_dir,
        "tokenizer": pack.join("tokenizer"), "model_name": id, "display_name": display,
        "log": models_dir.join(format!("strata-{id}.log")), "pulled_by": "am2strata",
    });
    if let Some(o) = template.as_ref().and_then(|t| t.as_object()) {
        for k in SHARED_KEYS.iter().copied().chain(["gpu", "layer_split", "env"]) {
            if let Some(v) = o.get(k) {
                cfg[k] = v.clone();
            }
        }
    } else if let Some(o) = first_config(models_dir).as_ref().and_then(|e| e.as_object()) {
        for k in SHARED_KEYS {
            if let Some(v) = o.get(k) {
                cfg[k] = v.clone();
            }
        }
    }
    if cfg.get("lib_dirs").is_none() {
        cfg["lib_dirs"] = json!(["/usr/local/cuda/bin", "/usr/local/cuda/lib64"]);
    }
    if let Some(mm) = mmproj {
        let exe = models_dir.join("engine").join(format!("strata-vision{}", std::env::consts::EXE_SUFFIX));
        cfg["vision"] = json!({"exe": exe, "mmproj": mm, "model": model, "gpu": true, "max_tokens": 1024});
    }
    let path = models_dir.join(format!("strata-{id}.json"));
    std::fs::write(&path, pretty1(&cfg)).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(path)
}

/// An installed config that runs the strata engine with a pack (the hand-made Orca one), to copy its tuning from.
fn strata_template(models_dir: &Path) -> Option<Value> {
    let mut paths: Vec<PathBuf> = std::fs::read_dir(models_dir).ok()?.flatten().map(|e| e.path())
        .filter(|p| p.file_name().and_then(|n| n.to_str()).is_some_and(|n| {
            n.starts_with("strata-") && n.ends_with(".json") && !n.ends_with(".tuned.json") && !n.ends_with(".shared-settings.json")
        })).collect();
    paths.sort();
    paths.into_iter().filter_map(|p| serde_json::from_str::<Value>(&std::fs::read_to_string(p).ok()?).ok()).find(|v| {
        let exe_is_strata = v["exe"].as_str().and_then(|e| Path::new(e).file_stem()?.to_str().map(|s| s == "strata")).unwrap_or(false);
        let has_pack = v["args"].as_array().is_some_and(|a| a.iter().any(|x| x == "--pack"));
        exe_is_strata && has_pack && v["pulled_by"].is_null()
    })
}

/// Whether the Rust engine (am2strata-hybrid) is the one [`write`] picks for `arch` here: the only engine that runs a
/// Kosha pack (.kosha, docs/PACK-FORMAT.md).
pub fn rust_engine_runs(arch: &str, models_dir: &Path) -> bool {
    let no_poly = !models_dir.join("engine-poly").join(format!("strata-poly{}", std::env::consts::EXE_SUFFIX)).exists();
    HYBRID_ARCHS.iter().any(|(a, _)| *a == arch) || (no_poly && bundled_engine().is_some() && RUST_FALLBACK_ARCHS.iter().any(|(a, _)| *a == arch))
}

/// The run config of a Kosha pack built from `gguf` (`g` its header, which the pack keeps verbatim): the same config
/// [`write`] gives the GGUF on the Rust engine (exe, context, devices, expert profile, tokenizer folder), with
/// `--model` naming the pack and no `--pack` folder (the engine refuses one with a Kosha pack). `id` is the entry's
/// name, `<model>-pack` by convention, beside the GGUF's own entry. Refused for an architecture the Rust engine does
/// not run here.
#[allow(clippy::too_many_arguments)]
pub fn write_pack(models_dir: &Path, packs: &Path, pack_file: &Path, gguf: &Path, g: &Gguf, mmproj: Option<&Path>,
                  id: &str, display: &str) -> Result<Written, String> {
    let arch = g.architecture().unwrap_or("").to_string();
    if !rust_engine_runs(&arch, models_dir) {
        return Err(format!("a Kosha pack runs on the Rust engine, which does not run '{arch}' here (it runs: {})",
                           HYBRID_ARCHS.iter().map(|(a, _)| *a).collect::<Vec<_>>().join(", ")));
    }
    let w = write(models_dir, packs, pack_file, g, mmproj, None, id, display)?;
    let mut cfg: Value = std::fs::read_to_string(&w.config).ok().and_then(|t| serde_json::from_str(&t).ok())
        .ok_or_else(|| format!("{}: the run config just written cannot be read", w.config.display()))?;
    if let Some(args) = cfg["args"].as_array_mut() {
        if let Some(i) = args.iter().position(|a| a == "--pack") {
            args.drain(i..(i + 2).min(args.len()));
        }
    }
    // the picture encoder reads the GGUF's own header beside its projector
    if cfg["vision"].is_object() {
        cfg["vision"]["model"] = json!(gguf);
    }
    cfg["kosha"] = json!({"pack": pack_file, "source": gguf});
    std::fs::write(&w.config, pretty1(&cfg)).map_err(|e| format!("{}: {e}", w.config.display()))?;
    Ok(w)
}

/// JSON indented by one space, as PolyStrata's configs are (json.dumps(indent=1)).
fn pretty1(v: &Value) -> String {
    use serde::Serialize;
    let mut buf = Vec::new();
    let mut ser = serde_json::Serializer::with_formatter(&mut buf, serde_json::ser::PrettyFormatter::with_indent(b" "));
    v.serialize(&mut ser).unwrap();
    String::from_utf8(buf).unwrap()
}

fn first_config(dir: &Path) -> Option<Value> {
    let mut names: Vec<PathBuf> = std::fs::read_dir(dir).ok()?.flatten().map(|e| e.path())
        .filter(|p| p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with("strata-") && n.ends_with(".json")))
        .collect();
    names.sort();
    names.into_iter().find_map(|p| {
        let v: Value = serde_json::from_str(&std::fs::read_to_string(&p).ok()?).ok()?;
        (v.get("pulled_by").is_none() && v.get("exe").is_some()).then_some(v)
    })
}

#[allow(dead_code)]
fn _unused(_: Map<String, Value>) {}

#[cfg(test)]
mod tests {
    use super::*;

    /// A GGUF v3 holding only the named F32/F16 tensors (shape [4], zero data) and general.architecture.
    fn tiny_gguf(path: &Path, tensors: &[(&str, u32)]) {
        let mut b = Vec::new();
        b.extend(b"GGUF");
        b.extend(3u32.to_le_bytes());
        b.extend((tensors.len() as u64).to_le_bytes());
        b.extend(1u64.to_le_bytes());
        let s = |b: &mut Vec<u8>, t: &str| { b.extend((t.len() as u64).to_le_bytes()); b.extend(t.as_bytes()); };
        s(&mut b, "general.architecture");
        b.extend(8u32.to_le_bytes());
        s(&mut b, "qwen35moe");
        let mut off = 0u64;
        for (n, ty) in tensors {
            s(&mut b, n);
            b.extend(1u32.to_le_bytes());
            b.extend(4u64.to_le_bytes());
            b.extend(ty.to_le_bytes());
            b.extend(off.to_le_bytes());
            off += 32;
        }
        while b.len() % 32 != 0 {
            b.push(0);
        }
        b.extend(vec![0u8; off as usize]);
        std::fs::write(path, b).unwrap();
    }

    /// A tiny GGUF whose architecture is `lfm2moe` (no engine here runs it, so `pull` marks the config unavailable) and
    /// which carries a SentencePiece (llama) tokenizer: the string "general.architecture", the token model and a tokens
    /// array. Value types are the GGUF codes strata-gguf reads (string 8, array of string 9).
    fn tiny_lfm2moe_gguf(path: &Path) {
        tiny_tokenized_gguf(path, "lfm2moe")
    }

    /// The same tiny GGUF with another architecture.
    fn tiny_tokenized_gguf(path: &Path, arch: &str) {
        let mut b = Vec::new();
        b.extend(b"GGUF");
        b.extend(3u32.to_le_bytes());
        b.extend(1u64.to_le_bytes());       // num tensors
        b.extend(4u64.to_le_bytes());       // num metadata entries
        let s = |b: &mut Vec<u8>, t: &str| { b.extend((t.len() as u64).to_le_bytes()); b.extend(t.as_bytes()) };
        s(&mut b, "general.architecture");
        b.extend(8u32.to_le_bytes());
        s(&mut b, arch);
        s(&mut b, "tokenizer.ggml.model");
        b.extend(8u32.to_le_bytes());
        s(&mut b, "llama");
        // tokenizer tokens (array of string, element type 8) and their scores (array of F32, element type 6): the latter is
        // required for a SentencePiece/spm tokenizer (strata-gguf::extract_tokenizer), one score per token. GGUF arrays put
        // the element type (u32) before the count (u64).
        s(&mut b, "tokenizer.ggml.tokens");
        b.extend(9u32.to_le_bytes());
        let toks = ["<s>", "</s>", "unk"];
        b.extend(8u32.to_le_bytes());
        b.extend((toks.len() as u64).to_le_bytes());
        for t in &toks { s(&mut b, t); }
        s(&mut b, "tokenizer.ggml.scores");
        b.extend(9u32.to_le_bytes());
        b.extend(6u32.to_le_bytes());
        b.extend((toks.len() as u64).to_le_bytes());
        for _ in &toks { b.extend([0u8, 0, 0, 0]); }
        let mut off = 0u64;
        s(&mut b, "token_embd.weight");
        b.extend(1u32.to_le_bytes());
        b.extend(4u64.to_le_bytes());
        b.extend(4u64.to_le_bytes());
        b.extend(off.to_le_bytes());
        off += 32;
        while b.len() % 32 != 0 { b.push(0); }
        b.extend(vec![0u8; off as usize]);
        std::fs::write(path, b).unwrap();
    }

    #[test]
    fn experts_with_mixed_gate_and_up_types_are_found() {
        let d = std::env::temp_dir().join(format!("am2-mixed-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let alike = d.join("alike.gguf");
        tiny_gguf(&alike, &[("blk.0.ffn_gate_exps.weight", 0), ("blk.0.ffn_up_exps.weight", 0)]);
        assert_eq!(mixed_gate_up(&alike), None);
        let mixed = d.join("mixed.gguf");
        tiny_gguf(&mixed, &[("blk.0.ffn_gate_exps.weight", 0), ("blk.0.ffn_up_exps.weight", 0),
                            ("blk.1.ffn_gate_exps.weight", 0), ("blk.1.ffn_up_exps.weight", 1)]);
        assert_eq!(mixed_gate_up(&mixed).as_deref(), Some("blk.1: F32 and F16"));
        let _ = std::fs::remove_dir_all(&d);
    }

    /// An empty models folder has neither the Rust engine beside this program nor strata-poly installed here, so the
    /// Rust engine's architectures are available but a poly-only one is not (findings item 3).
    #[test]
    fn no_engine_reports_the_reason_when_none_is_here() {
        let dir = std::env::temp_dir().join(format!("am2-no-engine-{}", std::process::id()));
        assert!(no_engine("llama", &dir).is_none(), "the Rust engine runs llama directly");
        let why = no_engine("lfm2moe", &dir).expect("lfm2moe needs strata-poly, not installed in an empty folder");
        assert!(why.contains("lfm2moe"), "reason names the architecture: {why}");
        assert!(why.contains("has no engine"), "reason is plain: {why}");
    }

    #[test]
    fn write_marks_a_config_unavailable_when_no_engine_is_here() {
        let d = std::env::temp_dir().join(format!("am2-write-unavail-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(d.join("packs")).unwrap();
        let models_dir = d.join("models");
        std::fs::create_dir_all(&models_dir).unwrap();
        let tiny = d.join("lfm.gguf");
        // general.architecture lfm2moe (no engine here runs it), plus a SentencePiece tokenizer so `write` can extract a pack:
        // llama needs no merges. Without the tokens array extract_tokenizer fails before the unavailable branch is reached.
        tiny_lfm2moe_gguf(&tiny);
        let g = inspect(&tiny).unwrap();
        let written = write(&models_dir, &d.join("packs"), &tiny, &g, None, Some(8192), "mock-lfm2moe", "Mock LFM2").unwrap();
        let cfg: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(written.config.clone()).unwrap()).unwrap();
        assert_eq!(cfg["engine_available"], json!(false), "the config is marked unavailable");
        assert!(cfg["engine_unavailable_reason"].as_str().unwrap().contains("lfm2moe"), "reason shown: {:?}", cfg["engine_unavailable_reason"]);
        assert!(written.config.exists());
        let _ = std::fs::remove_dir_all(&d);
    }

    /// Inkling's pictures go to its Rust image encoder, am2strata-vision (I6v), on the CPU; no llama.cpp encoder. A
    /// Rust-engine model of another architecture gets no vision section.
    #[test]
    fn inkling_pictures_use_the_rust_encoder() {
        let d = std::env::temp_dir().join(format!("am2-write-inkling-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(d.join("packs")).unwrap();
        let models_dir = d.join("models");
        std::fs::create_dir_all(&models_dir).unwrap();
        let mm = d.join("mmproj-F16.gguf");
        for arch in ["inkling2", "inkling2_loop", "llama"] {
            let tiny = d.join(format!("{arch}.gguf"));
            tiny_tokenized_gguf(&tiny, arch);
            let g = inspect(&tiny).unwrap();
            let w = write(&models_dir, &d.join("packs"), &tiny, &g, Some(&mm), Some(8192), arch, arch).unwrap();
            let cfg: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&w.config).unwrap()).unwrap();
            assert!(cfg["exe"].as_str().unwrap().ends_with("am2strata-hybrid"), "{cfg}");
            if arch == "llama" {
                assert!(cfg.get("vision").is_none(), "{cfg}");
                continue;
            }
            let v = &cfg["vision"];
            assert!(v["exe"].as_str().unwrap().ends_with("am2strata-vision"), "{v}");
            assert_eq!((v["mmproj"].as_str(), v["gpu"].as_bool()), (mm.to_str(), Some(false)), "{v}");
            assert!(!cfg.to_string().contains("llama-vision") && !cfg.to_string().contains("engine-poly"), "{cfg}");
        }
        let _ = std::fs::remove_dir_all(&d);
    }

    /// A Kosha pack's config: the Rust engine's, `--model` the pack, no `--pack` folder; refused where only
    /// strata-poly runs the architecture.
    #[test]
    fn a_pack_config_names_the_pack_on_the_rust_engine() {
        let d = std::env::temp_dir().join(format!("am2-write-pack-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        let models_dir = d.join("models");
        std::fs::create_dir_all(&models_dir).unwrap();
        let tiny = d.join("llama.gguf");
        tiny_tokenized_gguf(&tiny, "llama");
        let g = inspect(&tiny).unwrap();
        let kosha = d.join("llama.kosha");
        let w = write_pack(&models_dir, &d.join("packs"), &kosha, &tiny, &g, None, "llama-pack", "Llama (pack)").unwrap();
        let cfg: Value = serde_json::from_str(&std::fs::read_to_string(&w.config).unwrap()).unwrap();
        assert!(w.config.ends_with("strata-llama-pack.json"), "{}", w.config.display());
        let args: Vec<&str> = cfg["args"].as_array().unwrap().iter().filter_map(|a| a.as_str()).collect();
        assert_eq!(args[..2], ["--model", kosha.to_str().unwrap()], "{cfg}");
        assert!(!args.contains(&"--pack"), "{cfg}");
        assert!(cfg["exe"].as_str().unwrap().ends_with("am2strata-hybrid"), "{cfg}");
        assert_eq!(cfg["kosha"]["source"].as_str(), tiny.to_str());
        let lfm = d.join("lfm.gguf");
        tiny_lfm2moe_gguf(&lfm);
        let e = write_pack(&models_dir, &d.join("packs"), &d.join("lfm.kosha"), &lfm, &inspect(&lfm).unwrap(), None, "lfm-pack", "x").err().unwrap();
        assert!(e.contains("Rust engine") && e.contains("lfm2moe"), "{e}");
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn vision_switches_off_and_back_on() {
        let d = std::env::temp_dir().join(format!("am2-vision-switch-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(d.join("m")).unwrap();
        let model = d.join("m").join("x.gguf");
        std::fs::write(&model, b"").unwrap();
        std::fs::write(d.join("m").join("mmproj-x-F16.gguf"), b"").unwrap();
        std::fs::write(d.join("m").join("mmproj-x-BF16.gguf"), b"").unwrap();
        assert_eq!(find_mmproj(&model).unwrap().file_name().unwrap(), "mmproj-x-BF16.gguf");
        let path = d.join("strata-x.json");
        let cfg = json!({"exe": "/e/engine/strata", "args": ["--pack", "/p", "--native", model, "--vision"],
                         "vision": {"exe": "/e/engine/strata-vision", "mmproj": "/m/a.gguf", "model": model, "gpu": true}});
        std::fs::write(&path, pretty1(&cfg)).unwrap();
        assert!(vision_available(&cfg));
        assert!(!set_vision(&d, &path, false).unwrap());
        let off: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert!(off.get("vision").is_none() && off["vision_off"]["mmproj"] == "/m/a.gguf");
        assert!(!off["args"].as_array().unwrap().iter().any(|a| a == "--vision"));
        assert!(vision_available(&off));
        assert!(set_vision(&d, &path, true).unwrap());
        let on: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(on["vision"]["mmproj"], "/m/a.gguf");
        assert!(on.get("vision_off").is_none() && on["args"].as_array().unwrap().iter().any(|a| a == "--vision"));
        // a Rust-engine config without a section gets am2strata-vision for a qwen4exp-style arch
        let rust = json!({"exe": "${AM2STRATA_HOME}/crates/strata-hybrid/target/release/am2strata-hybrid", "args": ["--model", model]});
        let v = vision_section(&d, &rust, "qwen4exp", &d.join("m").join("mmproj-x-BF16.gguf")).unwrap();
        assert!(v["exe"].as_str().unwrap().ends_with("am2strata-vision") && v["gpu"] == false);
        assert!(vision_section(&d, &rust, "deepseek2", &d.join("m").join("mmproj-x-BF16.gguf")).is_none());
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn ids_and_support() {
        assert_eq!(id_of("Qwen3.6-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"), "qwen3.6-35b-a3b-ud-q4_k_xl");
        assert!(supported("qwen35moe").is_ok());
        assert!(supported("qwen4exp").is_ok());
        assert!(supported("llama").is_ok());
        assert!(supported("gpt2").unwrap_err().contains("'gpt2'"));
    }
}

/// Each NVIDIA GPU's memory in GiB (nvidia-smi), in index order; empty without one.
fn nvidia_gibs() -> Vec<f64> {
    std::process::Command::new("nvidia-smi").args(["--query-gpu=memory.total", "--format=csv,noheader,nounits"]).output().ok()
        .map(|o| String::from_utf8_lossy(&o.stdout).lines().filter_map(|l| l.trim().parse::<f64>().ok()).map(|mib| mib / 1024.0).collect())
        .unwrap_or_default()
}

