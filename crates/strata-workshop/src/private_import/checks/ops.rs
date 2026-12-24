//! The small pieces the newer check models share (CLIP, DeBERTa, BERT token classification): a model folder's
//! tensors read as f32 on the CPU, linear layers, layer norms, multi-head attention with an optional additive bias.
//! Kept beside [`super::super::nets`] rather than in it, so the older ViT and BERT classifiers stay as they are.

use std::collections::HashMap;
use std::path::Path;

use anyhow::{anyhow, bail, Context, Result};
use candle_core::{DType, Device, Tensor};

/// The tensors of a model folder (`model.safetensors` or its shards), every one as f32 on the CPU.
pub struct Tensors(HashMap<String, Tensor>);

impl Tensors {
    /// Every tensor of the folder whose name passes `keep` (CLIP's runtime skips its text tower once it is cached).
    pub fn load_filtered(dir: &Path, keep: &dyn Fn(&str) -> bool) -> Result<Tensors> {
        let files = super::super::nets::safetensors_files(dir);
        if files.is_empty() {
            bail!("{}: no model.safetensors", dir.display());
        }
        let mut all = HashMap::new();
        for f in files {
            let t = candle_core::safetensors::load(&f, &Device::Cpu).with_context(|| format!("{}", f.display()))?;
            for (k, v) in t {
                if keep(&k) {
                    all.insert(k, v.to_dtype(DType::F32)?);
                }
            }
        }
        Ok(Tensors(all))
    }

    pub fn load(dir: &Path) -> Result<Tensors> {
        Self::load_filtered(dir, &|k| !k.ends_with("position_ids"))
    }

    pub fn from_map(m: HashMap<String, Tensor>) -> Tensors {
        Tensors(m)
    }

    pub fn get(&self, name: &str) -> Result<Tensor> {
        self.0.get(name).cloned().ok_or_else(|| anyhow!("the weights have no {name}"))
    }

    pub fn has(&self, name: &str) -> bool {
        self.0.contains_key(name)
    }

    /// `<p>.weight` and `<p>.bias`.
    pub fn wb(&self, p: &str) -> Result<(Tensor, Tensor)> {
        Ok((self.get(&format!("{p}.weight"))?, self.get(&format!("{p}.bias"))?))
    }
}

/// `x [.., in] · wᵀ + b`, as one 2-D product (candle's CPU `broadcast_matmul` of a 3-D `x` by a 2-D weight runs
/// some 40 times slower than the same product flattened).
pub fn linear(x: &Tensor, w: &Tensor, b: Option<&Tensor>) -> Result<Tensor> {
    let dims = x.dims().to_vec();
    let k = *dims.last().ok_or_else(|| anyhow!("a scalar is not a row"))?;
    let rows: usize = dims[..dims.len() - 1].iter().product();
    let y = x.reshape((rows, k))?.matmul(&w.t()?)?;
    let mut out = dims.clone();
    *out.last_mut().unwrap() = w.dim(0)?;
    let y = y.reshape(out)?;
    Ok(match b { Some(b) => y.broadcast_add(b)?, None => y })
}

pub fn linear_wb(x: &Tensor, wb: &(Tensor, Tensor)) -> Result<Tensor> {
    linear(x, &wb.0, Some(&wb.1))
}

/// Layer norm over the last dimension, computed in f32 (the epsilon inside the square root, as torch and DeBERTa do).
pub fn layer_norm(x: &Tensor, wb: &(Tensor, Tensor), eps: f64) -> Result<Tensor> {
    let mean = x.mean_keepdim(candle_core::D::Minus1)?;
    let xc = x.broadcast_sub(&mean)?;
    let var = xc.sqr()?.mean_keepdim(candle_core::D::Minus1)?;
    let y = xc.broadcast_div(&(var + eps)?.sqrt()?)?;
    Ok(y.broadcast_mul(&wb.0)?.broadcast_add(&wb.1)?)
}

/// `x · sigmoid(1.702 x)` (CLIP's activation).
pub fn quick_gelu(x: &Tensor) -> Result<Tensor> {
    Ok((x * candle_nn::ops::sigmoid(&(x * 1.702)?)?)?)
}

pub fn act(x: &Tensor, name: &str) -> Result<Tensor> {
    Ok(match name {
        "quick_gelu" => quick_gelu(x)?,
        "relu" => x.relu()?,
        "gelu_new" | "gelu_pytorch_tanh" | "gelu_fast" => x.gelu()?,
        "gelu" => x.gelu_erf()?,
        other => bail!("activation {other:?} is not implemented"),
    })
}

/// `[b, n, h]` → `[b, heads, n, h / heads]`.
pub fn split_heads(t: &Tensor, heads: usize) -> Result<Tensor> {
    let (b, n, h) = t.dims3()?;
    if heads == 0 || h % heads != 0 {
        bail!("{h} is not a whole number of {heads} heads");
    }
    Ok(t.reshape((b, n, heads, h / heads))?.transpose(1, 2)?.contiguous()?)
}

/// `[b, heads, n, d]` → `[b, n, heads · d]`.
pub fn merge_heads(t: &Tensor) -> Result<Tensor> {
    let (b, heads, n, d) = t.dims4()?;
    Ok(t.transpose(1, 2)?.contiguous()?.reshape((b, n, heads * d))?)
}

/// Softmax attention of split heads: `softmax(q kᵀ · scale + bias) v`; `bias` broadcasts onto `[b, heads, n, n]`
/// (a causal or padding mask, or DeBERTa's position terms).
pub fn attend(q: &Tensor, k: &Tensor, v: &Tensor, scale: f64, bias: Option<&Tensor>) -> Result<Tensor> {
    let mut s = (q.matmul(&k.t()?)? * scale)?;
    if let Some(b) = bias {
        s = s.broadcast_add(b)?;
    }
    let p = candle_nn::ops::softmax_last_dim(&s)?;
    Ok(p.matmul(v)?)
}

/// A causal mask `[n, n]`: 0 on and below the diagonal, a large negative number above it.
pub fn causal_mask(n: usize) -> Result<Tensor> {
    let v: Vec<f32> = (0..n * n).map(|i| if i % n > i / n { -1e9 } else { 0.0 }).collect();
    Ok(Tensor::from_vec(v, (n, n), &Device::Cpu)?)
}

/// Softmax of a vector of logits (f32), refusing what is not a number.
pub fn softmax(v: &[f32]) -> Result<Vec<f32>> {
    if v.is_empty() || v.iter().any(|x| !x.is_finite()) {
        bail!("logits that are not numbers");
    }
    let m = v.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let e: Vec<f32> = v.iter().map(|x| (x - m).exp()).collect();
    let s: f32 = e.iter().sum();
    Ok(e.into_iter().map(|x| x / s).collect())
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    #[test]
    fn layer_norm_and_softmax_are_the_textbook_ones() {
        let x = Tensor::from_vec(vec![1f32, 2.0, 3.0, 4.0], (1, 4), &Device::Cpu).unwrap();
        let wb = (Tensor::ones(4, DType::F32, &Device::Cpu).unwrap(), Tensor::zeros(4, DType::F32, &Device::Cpu).unwrap());
        let y: Vec<f32> = layer_norm(&x, &wb, 0.0).unwrap().flatten_all().unwrap().to_vec1().unwrap();
        let sd = 1.25f32.sqrt();
        for (a, b) in y.iter().zip([-1.5 / sd, -0.5 / sd, 0.5 / sd, 1.5 / sd]) {
            assert!((a - b).abs() < 1e-5);
        }
        let p = softmax(&[0.0, 0.0]).unwrap();
        assert_eq!(p, vec![0.5, 0.5]);
        assert!(softmax(&[f32::NAN]).is_err());
        let m: Vec<Vec<f32>> = causal_mask(3).unwrap().to_vec2().unwrap();
        assert_eq!(m[0][1], -1e9);
        assert_eq!(m[1][0], 0.0);
    }
}

#[cfg(test)]
mod bench {
    use super::*;

    #[test]
    #[ignore]
    fn linear_layouts_speed() {
        let x = crate::private_import::nets::tests::t(&[64, 12, 768], 1);
        let w = crate::private_import::nets::tests::t(&[3072, 768], 2);
        let wt = w.t().unwrap().contiguous().unwrap();
        let flops = 2.0 * 64.0 * 12.0 * 768.0 * 3072.0;
        let time = |name: &str, f: &dyn Fn() -> Tensor| {
            f();
            let t0 = std::time::Instant::now();
            for _ in 0..5 { f(); }
            let s = t0.elapsed().as_secs_f64() / 5.0;
            println!("{name}: {:.1} GFLOP/s", flops / s / 1e9);
        };
        time("broadcast_matmul(w.t())", &|| x.broadcast_matmul(&w.t().unwrap()).unwrap());
        time("broadcast_matmul(wt contiguous)", &|| x.broadcast_matmul(&wt).unwrap());
        time("2d matmul(w.t())", &|| x.reshape((768, 768)).unwrap().matmul(&w.t().unwrap()).unwrap());
        time("2d matmul(wt contiguous)", &|| x.reshape((768, 768)).unwrap().matmul(&wt).unwrap());
    }
}
