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
