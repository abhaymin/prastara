//! Native MXFP4 training of the feed-forward (Growing Mula): the forward pass sees exactly the rounding the merged
//! model ships with, the adapters still learn (straight-through gradient), and before any training the model gives
//! the root's own (rounded) logits bit for bit.

mod common;

use candle_core::{Device, Tensor};
use strata_workshop::model::{BaseDtype, Ctx, LlamaModel, LoraSpec, NativeFormat, Target};

fn ffn_spec() -> LoraSpec {
    LoraSpec { r: 4, alpha: 8.0, targets: vec![Target::Gate, Target::Up, Target::Down], ..LoraSpec::default() }
}

fn bits(t: &Tensor) -> Vec<u32> {
    t.flatten_all().unwrap().to_dtype(candle_core::DType::F32).unwrap().to_vec1::<f32>().unwrap().into_iter().map(f32::to_bits).collect()
}

const TOKENS: [u32; 9] = [1, 40, 41, 77, 3, 120, 9, 200, 2];

#[test]
fn before_training_the_native_model_gives_the_rounded_roots_logits_exactly() {
    let dir = common::temp_dir("native-step0");
    common::chat_model(&dir);
    for dtype in [BaseDtype::F32, BaseDtype::BF16] {
        let mut m = LlamaModel::load(&dir, dtype, &Device::Cpu).unwrap();
        m.add_lora(&ffn_spec()).unwrap();
        m.set_native(NativeFormat::Mxfp4).unwrap();
        let with = m.forward(&TOKENS, &Ctx::inference()).unwrap();
        let root = m.forward(&TOKENS, &Ctx::root()).unwrap();
        assert_eq!(bits(&with), bits(&root), "{dtype:?}: B = 0 must change nothing");
        // and the rounding is real: the plain model differs
        let plain = LlamaModel::load(&dir, dtype, &Device::Cpu).unwrap().forward(&TOKENS, &Ctx::inference()).unwrap();
        assert_ne!(bits(&with), bits(&plain), "{dtype:?}: the feed-forward should be rounded");
    }
}

#[test]
fn a_rounded_root_is_a_fixed_point_and_the_adapters_get_gradients() {
    let dir = common::temp_dir("native-ste");
    common::chat_model(&dir);
    let mut m = LlamaModel::load(&dir, BaseDtype::F32, &Device::Cpu).unwrap();
    m.add_lora(&ffn_spec()).unwrap();
    m.set_native(NativeFormat::Mxfp4).unwrap();
    // B away from zero, so the adapter changes the rounded weight
    for (name, v) in m.lora_vars() {
        if name.contains("lora_B") {
            let t = (Tensor::randn(0f32, 0.05, v.shape(), &Device::Cpu).unwrap()).to_dtype(v.dtype()).unwrap();
            v.set(&t).unwrap();
        }
    }
    let ctx = Ctx::default();
    let logits = m.forward(&TOKENS, &ctx).unwrap();
    let inference = m.forward(&TOKENS, &Ctx::inference()).unwrap();
    assert_eq!(bits(&logits), bits(&inference), "the straight-through term must add exactly zero");
    assert_ne!(bits(&logits), bits(&m.forward(&TOKENS, &Ctx::root()).unwrap()), "a trained adapter moves the rounded weight");
    let loss = logits.sqr().unwrap().mean_all().unwrap();
    let grads = loss.backward().unwrap();
    let mut seen = 0;
    for (name, v) in m.lora_vars() {
        let g = grads.get(v.as_tensor()).unwrap_or_else(|| panic!("{name}: no gradient"));
        let n = g.sqr().unwrap().sum_all().unwrap().to_scalar::<f32>().unwrap();
        assert!(n.is_finite() && n > 0.0, "{name}: gradient {n}");
        seen += 1;
    }
    assert_eq!(seen, 3 * 3 * 2, "three blocks, three projections, A and B");
}

#[test]
fn native_refuses_an_f16_base() {
    let dir = common::temp_dir("native-f16");
    common::chat_model(&dir);
    let mut m = LlamaModel::load(&dir, BaseDtype::F16, &Device::Cpu).unwrap();
    m.add_lora(&ffn_spec()).unwrap();
    let e = m.set_native(NativeFormat::Mxfp4).unwrap_err().to_string();
    assert!(e.contains("bf16"), "{e}");
    assert_eq!(NativeFormat::from_s("MXFP4").unwrap(), Some(NativeFormat::Mxfp4));
    assert_eq!(NativeFormat::from_s("none").unwrap(), None);
    assert!(NativeFormat::from_s("nvfp4").is_err());
}

// ------------------------------------------------------------------------------------------------- training runs

use strata_workshop::finetune::{self, TrainSettings};

fn branch_settings(model: &std::path::Path, data: &std::path::Path, out: &std::path::Path) -> TrainSettings {
    let mut s = TrainSettings::new(model, data, out);
    s.lora = LoraSpec { r: 8, alpha: 16.0, dropout: 0.0, use_rslora: false, targets: vec![Target::Gate, Target::Up, Target::Down], train_layers: None, seed: 7 };
    s.lr = 2e-2;
    s.epochs = 4.0;
    s.accumulation = 2;
    s.max_len = 64;
    s.val_split = 0.125;
    s.warmup_ratio = 0.1;
    s.save_steps = 0;
    s.logging_steps = 1;
    s.seed = 11;
    s.branch = Some("colours".into());
    s
}

fn quiet(_: finetune::Event) {}

#[test]
fn a_native_branch_learns_and_records_what_merge_branches_needs() {
    let (root, model, data) = common::model_and_data("native-train");
    let out = root.join("out");
    let mut s = branch_settings(&model, &data, &out);
    s.native = Some(NativeFormat::Mxfp4);
    let mut logs = Vec::new();
    let r = finetune::train(&s, &mut |e| if let finetune::Event::Log(l) = e { logs.push(l) }, &|| false).unwrap();
    assert!(logs.iter().any(|l| l.starts_with("step-0 check: the model before training gives the root's logits exactly")), "{logs:#?}");
    let (first, last) = (r.losses[0], *r.losses.last().unwrap());
    assert!(last < 0.7 * first, "native training lowers the loss: {first} -> {last}");
    let cfg: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(out.join(finetune::CONFIG_FILE)).unwrap()).unwrap();
    assert_eq!(cfg["prastara_native"]["format"], "mxfp4");
    assert_eq!(cfg["prastara_branch"]["name"], "colours");
    assert_eq!(cfg["prastara_branch"]["native"], "mxfp4");
    // dropout is refused natively
    s.lora.dropout = 0.1;
    assert!(finetune::train(&s, &mut quiet, &|| false).unwrap_err().to_string().contains("dropout"));
}

#[test]
fn hours_size_the_run_from_a_measured_step() {
    let (root, model, data) = common::model_and_data("native-hours");
    let full = finetune::total_steps(21, 4.0, 2, None);
    let mut s = branch_settings(&model, &data, &root.join("tiny-budget"));
    s.hours = Some(1e-7);
    let mut logs = Vec::new();
    let r = finetune::train(&s, &mut |e| if let finetune::Event::Log(l) = e { logs.push(l) }, &|| false).unwrap();
    assert_eq!(r.total_steps, 1, "a budget smaller than a step still takes one: {logs:#?}");
    assert!(logs.iter().any(|l| l.starts_with("--hours")), "{logs:#?}");
    assert!(root.join("tiny-budget").join(finetune::ADAPTER_FILE).exists(), "the adapter is saved");
    let mut s = branch_settings(&model, &data, &root.join("big-budget"));
    s.hours = Some(100.0);
    let r = finetune::train(&s, &mut quiet, &|| false).unwrap();
    assert_eq!(r.total_steps, full, "a big budget never takes more than the epochs give");
    assert!(!r.budget_stopped);
}

fn loss_suite(dir: &std::path::Path, rows: &[serde_json::Value]) -> std::path::PathBuf {
    common::write_jsonl(&dir.join("gate.jsonl"), rows);
    let suite = dir.join("gate-suite.json");
    std::fs::write(&suite, serde_json::json!({"name": "gate", "tests": [{"name": "domain", "kind": "loss", "data": "gate.jsonl"}]}).to_string()).unwrap();
    suite
}

#[test]
fn the_gate_passes_a_branch_that_learns_and_fails_one_that_forgets() {
    let (root, model, data) = common::model_and_data("native-gate");
    // the domain the branch trains on: its loss falls, the gate passes at ~5 % and at the end
    let good = root.join("good");
    std::fs::create_dir_all(&good).unwrap();
    let mut s = branch_settings(&model, &data, &good.join("out"));
    s.gate = Some(loss_suite(&good, &common::chat_rows(12)));
    let r = finetune::train(&s, &mut quiet, &|| false).unwrap();
    let g = r.gate.unwrap();
    assert_eq!(g["checks"].as_array().unwrap().len(), 2, "the early gate and the end's: {g:#}");
    assert!(g["checks"].as_array().unwrap().iter().all(|c| c["passed"] == true));
    assert!(good.join("out").join(finetune::GATE_FILE).exists());
    // the same questions with other answers: training on the data makes them worse, the gate stops the run
    let bad = root.join("bad");
    std::fs::create_dir_all(&bad).unwrap();
    let wrong: Vec<serde_json::Value> = common::chat_rows(12).into_iter().map(|mut r| {
        r["messages"][1]["content"] = serde_json::json!("QZXJ KWVY QZXJ KWVY");
        r
    }).collect();
    let mut s = branch_settings(&model, &data, &bad.join("out"));
    s.gate = Some(loss_suite(&bad, &wrong));
    let e = finetune::train(&s, &mut quiet, &|| false).unwrap_err().to_string();
    assert!(e.starts_with("gate failed at step"), "{e}");
    assert!(!bad.join("out").join(finetune::ADAPTER_FILE).exists(), "a failed branch is not left where merge-branches takes adapters");
}

/// A looped root (Avarta): a branch leaves the loop's gates as the root's, the shared loop merge-branches ships;
/// the same run without a branch name (heal, train) trains them.
#[test]
fn a_branch_keeps_the_roots_loop_gates_and_heal_trains_them() {
    let (root, model, data) = common::model_and_data("native-loop");
    let cfg_path = model.join("config.json");
    let mut cfg: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&cfg_path).unwrap()).unwrap();
    cfg["prastara_loop"] = serde_json::json!({"start": 0, "end": 1, "passes": 2});
    std::fs::write(&cfg_path, cfg.to_string()).unwrap();
    let gate_names = |out: &std::path::Path| -> Vec<String> {
        candle_core::safetensors::load(out.join("adapter_model.safetensors"), &candle_core::Device::Cpu).unwrap()
            .into_keys().filter(|k| k.contains(".loop.gate.")).collect()
    };
    let out = root.join("branch");
    let mut s = branch_settings(&model, &data, &out);
    s.epochs = 1.0;
    let mut logs = Vec::new();
    finetune::train(&s, &mut |e| if let finetune::Event::Log(l) = e { logs.push(l) }, &|| false).unwrap();
    assert!(logs.iter().any(|l| l.contains("the loop's gates stay the root's")), "{logs:#?}");
    assert!(gate_names(&out).is_empty(), "a branch writes no loop gates");
    let out = root.join("heal");
    let mut s = branch_settings(&model, &data, &out);
    s.epochs = 1.0;
    s.branch = None;
    finetune::train(&s, &mut quiet, &|| false).unwrap();
    assert_eq!(gate_names(&out), vec!["base_model.model.model.loop.gate.1".to_string()], "heal trains the gate");
}
