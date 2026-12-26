//! Demucs v4 "htdemucs" (Hybrid Transformer Demucs, facebookresearch/demucs, MIT) in Rust with candle: music source
//! separation into drums, bass, other and vocals, at 44.1 kHz stereo. Vani uses it for vocal isolation before
//! dubbing (the voice taken out, the music and background kept under the new voice).
//!
//! Ported from the MIT reference (demucs/htdemucs.py, hdemucs.py, demucs.py, transformer.py, spec.py and apply.py,
//! commit e976d93): a spectrogram branch (the STFT of n_fft 4096, hop 1024, as complex-as-channels) and a waveform
//! branch, each an encoder of four layers (convolutions with stride 4, a residual DConv branch with dilations 1 and 2,
//! a 1x1 rewrite with GLU), a frequency embedding after the first spectral layer, a cross-domain transformer at the
//! bottom (five layers alternating self- and cross-attention between the branches, with sinusoidal positions), and
//! two decoders mirroring the encoders with skip connections; the spectral output is turned back to audio by the
//! inverse STFT and added to the waveform branch's. Long audio is cut into 7.8 s segments with 25 % overlap, each
//! padded from its neighbours, and blended with triangular weights, as `apply_model` does.

use anyhow::{anyhow, Context, Result};
use candle_core::{DType, Device, Tensor, D};
use rustfft::{num_complex::Complex, FftPlanner};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

pub const RATE: u32 = 44_100;
pub const SOURCES: [&str; 4] = ["drums", "bass", "other", "vocals"];
const NFFT: usize = 4096;
const HOP: usize = 1024;
const SEGMENT: usize = 343_980; // int(44100 · 7.8)
const DEPTH: usize = 4;

type W = HashMap<String, Tensor>;

fn get(w: &W, n: &str) -> Result<Tensor> {
    w.get(n).cloned().ok_or_else(|| anyhow!("demucs: no weight {n}"))
}

/// GroupNorm with one group over `[N, C, T]`: each item normalised over its channels and time, then per-channel scale
/// and shift.
fn gn1(x: &Tensor, w: &Tensor, b: &Tensor) -> Result<Tensor> {
    let (n, c, t) = x.dims3()?;
    let f = x.reshape((n, c * t))?;
    let m = f.mean_keepdim(1)?;
    let xc = f.broadcast_sub(&m)?;
    let v = xc.sqr()?.mean_keepdim(1)?;
    let y = xc.broadcast_div(&(v + 1e-5)?.sqrt()?)?.reshape((n, c, t))?;
    Ok(y.broadcast_mul(&w.reshape((1, c, 1))?)?.broadcast_add(&b.reshape((1, c, 1))?)?)
}

fn ln(x: &Tensor, w: &Tensor, b: &Tensor) -> Result<Tensor> {
    let m = x.mean_keepdim(D::Minus1)?;
    let xc = x.broadcast_sub(&m)?;
    let v = xc.sqr()?.mean_keepdim(D::Minus1)?;
    Ok(xc.broadcast_div(&(v + 1e-5)?.sqrt()?)?.broadcast_mul(w)?.broadcast_add(b)?)
}

fn glu(x: &Tensor, dim: usize) -> Result<Tensor> {
    let n = x.dim(dim)? / 2;
    Ok((x.narrow(dim, 0, n)? * candle_nn::ops::sigmoid(&x.narrow(dim, n, n)?)?)?)
}

fn conv1d(x: &Tensor, w: &Tensor, b: Option<&Tensor>, pad: usize, stride: usize, dil: usize) -> Result<Tensor> {
    let y = x.conv1d(w, pad, stride, dil, 1)?;
    Ok(match b { Some(b) => y.broadcast_add(&b.reshape((1, (), 1))?)?, None => y })
}

fn linear(x: &Tensor, w: &Tensor, b: &Tensor) -> Result<Tensor> {
    Ok(x.broadcast_matmul(&w.t()?)?.broadcast_add(b)?)
}

/// DConv: two residual layers (dilated conv k3 -> GroupNorm -> GELU -> 1x1 -> GroupNorm -> GLU -> LayerScale) over
/// `[N, C, T]`.
fn dconv(w: &W, p: &str, x: &Tensor) -> Result<Tensor> {
    let mut x = x.clone();
    for d in 0..2 {
        let l = format!("{p}.dconv.layers.{d}");
        let dil = 1 << d;
        let mut y = conv1d(&x, &get(w, &format!("{l}.0.weight"))?, Some(&get(w, &format!("{l}.0.bias"))?), dil, 1, dil)?;
        y = gn1(&y, &get(w, &format!("{l}.1.weight"))?, &get(w, &format!("{l}.1.bias"))?)?.gelu_erf()?;
        y = conv1d(&y, &get(w, &format!("{l}.3.weight"))?, Some(&get(w, &format!("{l}.3.bias"))?), 0, 1, 1)?;
        y = glu(&gn1(&y, &get(w, &format!("{l}.4.weight"))?, &get(w, &format!("{l}.4.bias"))?)?, 1)?;
        let s = get(w, &format!("{l}.6.scale"))?;
        x = (x + y.broadcast_mul(&s.reshape((1, (), 1))?)?)?;
    }
    Ok(x)
}

/// A frequency-axis convolution (kernel `[k, 1]`) of `[C, F, T]`: time folded into the batch.
fn fconv(x: &Tensor, w4: &Tensor, b: &Tensor, pad: usize, stride: usize) -> Result<Tensor> {
    let (co, ci, k, _) = w4.dims4()?;
    let w = w4.reshape((co, ci, k))?;
    let xt = x.permute((2, 0, 1))?.contiguous()?; // [T, C, F]
    let y = conv1d(&xt, &w, Some(b), pad, stride, 1)?; // [T, Co, F']
    Ok(y.permute((1, 2, 0))?.contiguous()?) // [Co, F', T]
}

/// A frequency-axis transposed convolution (kernel `[8, 1]`, stride `[4, 1]`) of `[Ci, F, T]` -> `[Co, 4F + 4, T]`, as
/// matrix products: each kernel tap writes rows 4f + k; the taps 0-3 and 4-7 each tile the rows once, the second
/// block four rows later.
fn ftrans(x: &Tensor, w4: &Tensor, b: &Tensor) -> Result<Tensor> {
    let (ci, co, k, _) = w4.dims4()?;
    let (_, f, t) = x.dims3()?;
    let xf = x.reshape((ci, f * t))?;
    let taps: Vec<Tensor> = (0..k).map(|j| -> Result<Tensor> {
        let wj = w4.narrow(2, j, 1)?.reshape((ci, co))?; // [Ci, Co]
        Ok(wj.t()?.matmul(&xf)?.reshape((co, f, 1, t))?)
    }).collect::<Result<_>>()?;
    let a = Tensor::cat(&taps[0..4], 2)?.reshape((co, 4 * f, t))?;
    let bb = Tensor::cat(&taps[4..8], 2)?.reshape((co, 4 * f, t))?;
    let y = (a.pad_with_zeros(1, 0, 4)? + bb.pad_with_zeros(1, 4, 0)?)?;
    Ok(y.broadcast_add(&b.reshape((co, 1, 1))?)?)
}

/// A 1x1 convolution over channels of `[C, F, T]` (or `[C, T]`).
fn pointwise(x: &Tensor, w: &Tensor, b: &Tensor) -> Result<Tensor> {
    let co = w.dim(0)?;
    let ci = w.dim(1)?;
    let w2 = w.reshape((co, ci))?;
    let shape = x.dims().to_vec();
    let flat = x.reshape((ci, ()))?;
    let y = w2.matmul(&flat)?.broadcast_add(&b.reshape((co, 1))?)?;
    let mut s = shape;
    s[0] = co;
    Ok(y.reshape(s)?)
}

/// The frequency-branch layers' DConv: per frequency row, `[C, F, T]` as `[F, C, T]`.
fn dconv_freq(w: &W, p: &str, x: &Tensor) -> Result<Tensor> {
    let y = dconv(w, p, &x.permute((1, 0, 2))?.contiguous()?)?;
    Ok(y.permute((1, 0, 2))?.contiguous()?)
}

pub struct Demucs {
    w: W,
    dev: Device,
}

fn gelu(x: &Tensor) -> Result<Tensor> {
    Ok(x.gelu_erf()?)
}

impl Demucs {
    /// The model from its folder (htdemucs.th, a PyTorch package whose "state" holds the half-precision weights).
    pub fn load(dir: &Path, dev: &Device) -> Result<Demucs> {
        let path = dir.join("htdemucs.th");
        let p = candle_core::pickle::PthTensors::new(&path, Some("state")).with_context(|| format!("demucs: {}", path.display()))?;
        let mut w = HashMap::new();
        for name in p.tensor_infos().keys().cloned().collect::<Vec<_>>() {
            let t = p.get(&name)?.ok_or_else(|| anyhow!("demucs: {name}"))?.to_dtype(DType::F32)?.to_device(dev)?;
            w.insert(name, t);
        }
        if w.len() < 500 {
            anyhow::bail!("demucs: {} weights read from {} (expected 533)", w.len(), path.display());
        }
        Ok(Demucs { w, dev: dev.clone() })
    }

    fn mha(&self, p: &str, q: &Tensor, kv: &Tensor) -> Result<Tensor> {
        let w = get(&self.w, &format!("{p}.in_proj_weight"))?;
        let b = get(&self.w, &format!("{p}.in_proj_bias"))?;
        let c = q.dim(1)?;
        let (tq, tk) = (q.dim(0)?, kv.dim(0)?);
        let h = 8;
        let hd = c / h;
        let qq = linear(q, &w.narrow(0, 0, c)?, &b.narrow(0, 0, c)?)?;
        let kk = linear(kv, &w.narrow(0, c, c)?, &b.narrow(0, c, c)?)?;
        let vv = linear(kv, &w.narrow(0, 2 * c, c)?, &b.narrow(0, 2 * c, c)?)?;
        let qh = (qq.reshape((tq, h, hd))?.transpose(0, 1)?.contiguous()? / (hd as f64).sqrt())?;
        let kh = kk.reshape((tk, h, hd))?.transpose(0, 1)?.contiguous()?;
        let vh = vv.reshape((tk, h, hd))?.transpose(0, 1)?.contiguous()?;
        let a = candle_nn::ops::softmax_last_dim(&qh.matmul(&kh.t()?)?)?;
        let o = a.matmul(&vh)?.transpose(0, 1)?.reshape((tq, c))?;
        linear(&o, &get(&self.w, &format!("{p}.out_proj.weight"))?, &get(&self.w, &format!("{p}.out_proj.bias"))?)
    }

    fn tlayer(&self, p: &str, x: &Tensor, other: Option<&Tensor>) -> Result<Tensor> {
        let g = |n: &str| get(&self.w, &format!("{p}.{n}"));
        let ff = |y: &Tensor| -> Result<Tensor> {
            linear(&gelu(&linear(y, &g("linear1.weight")?, &g("linear1.bias")?)?)?, &g("linear2.weight")?, &g("linear2.bias")?)
        };
        let x = match other {
            None => {
                let a = self.mha(&format!("{p}.self_attn"), &ln(x, &g("norm1.weight")?, &g("norm1.bias")?)?,
                                 &ln(x, &g("norm1.weight")?, &g("norm1.bias")?)?)?;
                let x = (x + a.broadcast_mul(&g("gamma_1.scale")?)?)?;
                let f = ff(&ln(&x, &g("norm2.weight")?, &g("norm2.bias")?)?)?;
                (x + f.broadcast_mul(&g("gamma_2.scale")?)?)?
            }
            Some(k) => {
                let a = self.mha(&format!("{p}.cross_attn"), &ln(x, &g("norm1.weight")?, &g("norm1.bias")?)?,
                                 &ln(k, &g("norm2.weight")?, &g("norm2.bias")?)?)?;
                let x = (x + a.broadcast_mul(&g("gamma_1.scale")?)?)?;
                let f = ff(&ln(&x, &g("norm3.weight")?, &g("norm3.bias")?)?)?;
                (x + f.broadcast_mul(&g("gamma_2.scale")?)?)?
            }
        };
        // norm_out: GroupNorm with one group over all channels and steps
        let xt = x.t()?.unsqueeze(0)?.contiguous()?;
        Ok(gn1(&xt, &g("norm_out.weight")?, &g("norm_out.bias")?)?.squeeze(0)?.t()?.contiguous()?)
    }

    /// One segment of `SEGMENT` samples, `[2][SEGMENT]` -> `[4 sources][2][SEGMENT]`.
    pub fn forward(&self, mix: &[Vec<f32>; 2]) -> Result<Vec<[Vec<f32>; 2]>> {
        let w = &self.w;
        let l = mix[0].len();
        // the spectrogram (complex as channels), normalised
        let (z, t) = spec(mix);
        let fq = NFFT / 2;
        let mut mag = Vec::with_capacity(4 * fq * t);
        for ch in 0..2 {
            for part in 0..2 {
                for f in 0..fq {
                    for k in 0..t {
                        let c = z[ch][f * t + k];
                        mag.push(if part == 0 { c.re } else { c.im });
                    }
                }
            }
        }
        let (mean, std) = mean_std(&mag);
        let x0: Vec<f32> = mag.iter().map(|v| (v - mean) / (1e-5 + std)).collect();
        let mut x = Tensor::from_vec(x0, (4, fq, t), &self.dev)?;
        dump("mag", &x);
        let flat: Vec<f32> = mix[0].iter().chain(mix[1].iter()).copied().collect();
        let (meant, stdt) = mean_std(&flat);
        let xt0: Vec<f32> = flat.iter().map(|v| (v - meant) / (1e-5 + stdt)).collect();
        let mut xt = Tensor::from_vec(xt0, (1, 2, l), &self.dev)?;
        // the encoders
        let mut saved = Vec::new();
        let mut saved_t = Vec::new();
        let mut lengths_t = Vec::new();
        for i in 0..DEPTH {
            let p = format!("tencoder.{i}");
            lengths_t.push(xt.dim(2)?);
            let le = xt.dim(2)?;
            if le % 4 != 0 {
                xt = xt.pad_with_zeros(2, 0, 4 - le % 4)?;
            }
            let mut y = gelu(&conv1d(&xt, &get(w, &format!("{p}.conv.weight"))?, Some(&get(w, &format!("{p}.conv.bias"))?), 2, 4, 1)?)?;
            y = dconv(w, &p, &y)?;
            y = glu(&conv1d(&y, &get(w, &format!("{p}.rewrite.weight"))?, Some(&get(w, &format!("{p}.rewrite.bias"))?), 0, 1, 1)?, 1)?;
            xt = y;
            saved_t.push(xt.clone());
            let p = format!("encoder.{i}");
            let mut y = gelu(&fconv(&x, &get(w, &format!("{p}.conv.weight"))?, &get(w, &format!("{p}.conv.bias"))?, 2, 4)?)?;
            y = dconv_freq(w, &p, &y)?;
            y = glu(&pointwise(&y, &get(w, &format!("{p}.rewrite.weight"))?, &get(w, &format!("{p}.rewrite.bias"))?)?, 0)?;
            if i == 0 {
                // the frequency embedding (ScaledEmbedding, scale 10), weighted 0.2
                let e = (get(w, "freq_emb.embedding.weight")? * 10.0)?.t()?; // [48, 512]
                y = y.broadcast_add(&(e * 0.2)?.unsqueeze(2)?)?;
            }
            x = y;
            saved.push(x.clone());
            dump(&format!("enc{i}"), &x);
            dump(&format!("tenc{i}"), &xt);
        }
        // the cross-domain transformer at 512 channels
        let (c, fr, t1) = x.dims3()?;
        let up = |n: &str, v: &Tensor| pointwise(v, &get(w, &format!("{n}.weight")).unwrap(), &get(w, &format!("{n}.bias")).unwrap());
        let xu = up("channel_upsampler", &x)?; // [512, Fr, T1]
        let xtu = up("channel_upsampler_t", &xt.squeeze(0)?)?; // [512, T2]
        let d = xu.dim(0)?;
        let mut xs = xu.permute((2, 1, 0))?.reshape((t1 * fr, d))?; // tokens (t1, fr)
        xs = ln(&xs, &get(w, "crosstransformer.norm_in.weight")?, &get(w, "crosstransformer.norm_in.bias")?)?;
        xs = (xs + Tensor::from_vec(pos_2d(d, fr, t1), (t1 * fr, d), &self.dev)?)?;
        let t2 = xtu.dim(1)?;
        let mut ts = ln(&xtu.t()?.contiguous()?, &get(w, "crosstransformer.norm_in_t.weight")?, &get(w, "crosstransformer.norm_in_t.bias")?)?;
        ts = (ts + Tensor::from_vec(pos_1d(t2, d), (t2, d), &self.dev)?)?;
        for i in 0..5 {
            if i % 2 == 0 {
                xs = self.tlayer(&format!("crosstransformer.layers.{i}"), &xs, None)?;
                ts = self.tlayer(&format!("crosstransformer.layers_t.{i}"), &ts, None)?;
            } else {
                let old = xs.clone();
                xs = self.tlayer(&format!("crosstransformer.layers.{i}"), &xs, Some(&ts))?;
                ts = self.tlayer(&format!("crosstransformer.layers_t.{i}"), &ts, Some(&old))?;
            }
        }
        let xb = xs.reshape((t1, fr, d))?.permute((2, 1, 0))?.contiguous()?;
        dump("tr_x", &xb);
        dump("tr_xt", &ts.t()?.contiguous()?);
        x = up("channel_downsampler", &xb)?;
        xt = up("channel_downsampler_t", &ts.t()?.contiguous()?)?.unsqueeze(0)?;
        debug_assert_eq!(x.dim(0)?, c);
        // the decoders, innermost first
        for k in 0..DEPTH {
            let i = DEPTH - 1 - k;
            let last = i == 0;
            // frequency branch
            let p = format!("decoder.{k}");
            let y = (x + saved.pop().unwrap())?;
            let rw = get(w, &format!("{p}.rewrite.weight"))?;
            dump(&format!("din{k}"), &y);
            let r = y.unsqueeze(0)?.conv2d(&rw, 1, 1, 1, 1)?.broadcast_add(&get(w, &format!("{p}.rewrite.bias"))?.reshape((1, (), 1, 1))?)?.squeeze(0)?;
            dump(&format!("rw{k}"), &r);
            let y = glu(&r, 0)?;
            let y = dconv_freq(w, &p, &y)?;
            let wt = get(w, &format!("{p}.conv_tr.weight"))?; // [Ci, Co, 8, 1]
            let z = ftrans(&y, &wt, &get(w, &format!("{p}.conv_tr.bias"))?)?;
            let fz = z.dim(1)?;
            let z = z.narrow(1, 2, fz - 4)?.contiguous()?;
            x = if last { z } else { gelu(&z)? };
            // time branch
            let p = format!("tdecoder.{k}");
            let length = lengths_t.pop().unwrap();
            let y = (xt + saved_t.pop().unwrap())?;
            let y = glu(&conv1d(&y, &get(w, &format!("{p}.rewrite.weight"))?, Some(&get(w, &format!("{p}.rewrite.bias"))?), 1, 1, 1)?, 1)?;
            let y = dconv(w, &p, &y)?;
            let z = y.conv_transpose1d(&get(w, &format!("{p}.conv_tr.weight"))?, 0, 0, 4, 1, 1)?
                .broadcast_add(&get(w, &format!("{p}.conv_tr.bias"))?.reshape((1, (), 1))?)?;
            let z = z.narrow(2, 2, length)?;
            xt = if last { z } else { gelu(&z)? };
            dump(&format!("dec{k}"), &x);
            dump(&format!("tdec{k}"), &xt);
        }
        // back to audio: the spectral masks through the inverse STFT, plus the waveform branch
        let xs = x.flatten_all()?.to_vec1::<f32>()?; // [16, Fq, T]: (source, channel, re/im)
        let xtv = xt.flatten_all()?.to_vec1::<f32>()?; // [8, L]
        let mut out = Vec::with_capacity(4);
        for s in 0..4 {
            let mut st: [Vec<f32>; 2] = [Vec::new(), Vec::new()];
            for ch in 0..2 {
                let base_re = ((s * 2 + ch) * 2) * fq * t;
                let base_im = base_re + fq * t;
                let mut zz = vec![Complex::new(0f32, 0f32); fq * t];
                for i in 0..fq * t {
                    zz[i] = Complex::new(xs[base_re + i] * std + mean, xs[base_im + i] * std + mean);
                }
                let wav = ispec(&zz, fq, t, l);
                let tb = (s * 2 + ch) * l;
                st[ch] = (0..l).map(|i| wav[i] + xtv[tb + i] * stdt + meant).collect();
            }
            out.push(st);
        }
        Ok(out)
    }

    /// Whole audio (44.1 kHz stereo) separated: segments of 7.8 s with 25 % overlap, each centred in its neighbours'
    /// audio and blended with triangular weights. `[4 sources][2][len]`.
    pub fn separate(&self, mix: &[Vec<f32>; 2], on_part: &mut dyn FnMut(usize, usize)) -> Result<Vec<[Vec<f32>; 2]>> {
        let len = mix[0].len();
        // normalised as the demucs command does (by the mono mix)
        let mono: Vec<f32> = (0..len).map(|i| (mix[0][i] + mix[1][i]) / 2.0).collect();
        let (m, sd) = mean_std(&mono);
        let sd = sd.max(1e-8);
        let norm: [Vec<f32>; 2] = [mix[0].iter().map(|v| (v - m) / sd).collect(), mix[1].iter().map(|v| (v - m) / sd).collect()];
        let stride = (0.75 * SEGMENT as f64) as usize;
        let half = SEGMENT / 2;
        let weight: Vec<f32> = (1..=half).chain((1..=SEGMENT - half).rev()).map(|v| v as f32).collect();
        let wmax = weight.iter().fold(0f32, |a, b| a.max(*b));
        let weight: Vec<f32> = weight.iter().map(|v| v / wmax).collect();
        let mut out = vec![[vec![0f32; len], vec![0f32; len]]; 4];
        let mut sum = vec![0f32; len];
        let offsets: Vec<usize> = (0..len).step_by(stride).collect();
        for (n, off) in offsets.iter().enumerate() {
            on_part(n + 1, offsets.len());
            let chunk_len = SEGMENT.min(len - off);
            let delta = SEGMENT - chunk_len;
            let start = *off as isize - (delta / 2) as isize;
            let seg: [Vec<f32>; 2] = [0, 1].map(|ch| (0..SEGMENT).map(|i| {
                let j = start + i as isize;
                if j >= 0 && (j as usize) < len { norm[ch][j as usize] } else { 0.0 }
            }).collect());
            let y = self.forward(&seg)?;
            let trim = delta / 2;
            for s in 0..4 {
                for ch in 0..2 {
                    for i in 0..chunk_len {
                        out[s][ch][off + i] += weight[i] * y[s][ch][trim + i];
                    }
                }
            }
            for i in 0..chunk_len {
                sum[off + i] += weight[i];
            }
        }
        for s in out.iter_mut() {
            for ch in s.iter_mut() {
                for (i, v) in ch.iter_mut().enumerate() {
                    *v = *v / sum[i] * sd + m;
                }
            }
        }
        Ok(out)
    }
}

fn dump(name: &str, t: &Tensor) {
    if let Some(d) = std::env::var_os("DEMUCS_DUMP") {
        if let Ok(v) = t.flatten_all().and_then(|f| f.to_vec1::<f32>()) {
            let b: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
            let _ = std::fs::write(Path::new(&d).join(format!("{name}.f32")), b);
        }
    }
}

/// Mean and unbiased standard deviation (as torch.std).
fn mean_std(x: &[f32]) -> (f32, f32) {
    let n = x.len() as f64;
    let m = x.iter().map(|v| *v as f64).sum::<f64>() / n;
    let v = x.iter().map(|v| (*v as f64 - m).powi(2)).sum::<f64>() / (n - 1.0).max(1.0);
    (m as f32, v.sqrt() as f32)
}

fn hann() -> Vec<f32> {
    (0..NFFT).map(|i| (0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / NFFT as f64).cos()) as f32).collect()
}

/// `_spec`: reflect padding, a normalised STFT (n_fft 4096, hop 1024, centred), the last bin and the edge frames
/// dropped. Per channel `[2048 × T]` complex values (row major, frequency then time), and T.
fn spec(mix: &[Vec<f32>; 2]) -> ([Vec<Complex<f32>>; 2], usize) {
    let l = mix[0].len();
    let le = l.div_ceil(HOP);
    let pad = HOP / 2 * 3;
    let fft = FftPlanner::<f32>::new().plan_fft_forward(NFFT);
    let w = hann();
    let norm = 1.0 / (NFFT as f32).sqrt();
    let out = [0, 1].map(|ch| {
        // reflect padding (pad, pad + le·hop - l), then stft's own centre padding of n_fft/2 (reflect)
        let x = reflect(&mix[ch], pad, pad + le * HOP - l);
        let x = reflect(&x, NFFT / 2, NFFT / 2);
        let frames = (x.len() - NFFT) / HOP + 1;
        let mut z = vec![Complex::new(0f32, 0f32); (NFFT / 2) * le];
        let mut buf = vec![Complex::new(0f32, 0f32); NFFT];
        for (k, f) in (2..2 + le).enumerate() {
            debug_assert!(f < frames);
            for i in 0..NFFT {
                buf[i] = Complex::new(x[f * HOP + i] * w[i], 0.0);
            }
            fft.process(&mut buf);
            for b in 0..NFFT / 2 {
                z[b * le + k] = buf[b] * norm;
            }
        }
        z
    });
    (out, le)
}

fn reflect(x: &[f32], left: usize, right: usize) -> Vec<f32> {
    let n = x.len() as isize;
    (-(left as isize)..n + right as isize).map(|i| {
        let mut j = i;
        while j < 0 || j >= n {
            if j < 0 { j = -j; }
            if j >= n { j = 2 * (n - 1) - j; }
        }
        x[j as usize]
    }).collect()
}

/// `_ispec` for one channel: the Nyquist bin and two frames each side added back (zeros), a normalised inverse STFT,
/// the padding cut off: `length` samples.
fn ispec(z: &[Complex<f32>], fq: usize, t: usize, length: usize) -> Vec<f32> {
    let pad = HOP / 2 * 3;
    let le = HOP * length.div_ceil(HOP) + 2 * pad;
    let frames = t + 4;
    let ifft = FftPlanner::<f32>::new().plan_fft_inverse(NFFT);
    let w = hann();
    let total = NFFT + HOP * (frames - 1);
    let mut y = vec![0f32; total];
    let mut env = vec![0f32; total];
    let scale = (NFFT as f32).sqrt() / NFFT as f32; // normalised, and irfft's 1/N
    let mut buf = vec![Complex::new(0f32, 0f32); NFFT];
    for f in 0..frames {
        for v in buf.iter_mut() {
            *v = Complex::new(0.0, 0.0);
        }
        if f >= 2 && f < 2 + t {
            let k = f - 2;
            for b in 0..fq {
                buf[b] = z[b * t + k];
            }
            // Hermitian symmetry (the DC bin's imaginary part dropped, as irfft does)
            buf[0].im = 0.0;
            for b in 1..NFFT / 2 {
                buf[NFFT - b] = buf[b].conj();
            }
        }
        ifft.process(&mut buf);
        for i in 0..NFFT {
            y[f * HOP + i] += buf[i].re * scale * w[i];
            env[f * HOP + i] += w[i] * w[i];
        }
    }
    let start = NFFT / 2;
    let full: Vec<f32> = (0..le).map(|i| {
        let j = start + i;
        if j < total && env[j] > 1e-11 { y[j] / env[j] } else { 0.0 }
    }).collect();
    full[pad..pad + length].to_vec()
}

/// create_2d_sin_embedding, as `[(t1, fr) tokens][d]`.
fn pos_2d(d: usize, fr: usize, t1: usize) -> Vec<f32> {
    let half = d / 2;
    let div: Vec<f64> = (0..half).step_by(2).map(|i| (i as f64 * -(10000f64.ln() / half as f64)).exp()).collect();
    let mut pe = vec![0f32; t1 * fr * d];
    for t in 0..t1 {
        for h in 0..fr {
            let row = &mut pe[(t * fr + h) * d..(t * fr + h + 1) * d];
            for (j, dv) in div.iter().enumerate() {
                row[2 * j] = (t as f64 * dv).sin() as f32;
                row[2 * j + 1] = (t as f64 * dv).cos() as f32;
                row[half + 2 * j] = (h as f64 * dv).sin() as f32;
                row[half + 2 * j + 1] = (h as f64 * dv).cos() as f32;
            }
        }
    }
    pe
}

/// create_sin_embedding: `[t][d]`, cos then sin.
fn pos_1d(t: usize, d: usize) -> Vec<f32> {
    let half = d / 2;
    let mut pe = vec![0f32; t * d];
    for p in 0..t {
        for a in 0..half {
            let phase = p as f64 / 10000f64.powf(a as f64 / (half as f64 - 1.0));
            pe[p * d + a] = phase.cos() as f32;
            pe[p * d + half + a] = phase.sin() as f32;
        }
    }
    pe
}

/// Where the model's file is: `AM2STRATA_DEMUCS_DIR`, `$AM2STRATA_MODELS_DIR/demucs`, or `models/demucs` beside the
/// media engine's folder.
pub fn find_dir(media_home: Option<&Path>) -> Option<PathBuf> {
    let mut c: Vec<PathBuf> = Vec::new();
    if let Some(d) = std::env::var_os("AM2STRATA_DEMUCS_DIR") {
        c.push(PathBuf::from(d));
    }
    if let Some(m) = std::env::var_os("AM2STRATA_MODELS_DIR") {
        c.push(PathBuf::from(m).join("demucs"));
    }
    if let Some(h) = media_home {
        c.push(h.join("models").join("demucs"));
        if let Some(p) = h.parent() {
            c.push(p.join("models").join("demucs"));
        }
    }
    c.into_iter().find(|d| d.join("htdemucs.th").is_file())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_spectrogram_round_trips() {
        let l: usize = 50_000;
        let x: [Vec<f32>; 2] = [(0..l).map(|i| (i as f32 * 0.01).sin() * 0.3).collect(), (0..l).map(|i| (i as f32 * 0.003).cos() * 0.2).collect()];
        let (z, t) = spec(&x);
        assert_eq!(t, l.div_ceil(HOP));
        // the last bin is dropped, so the round trip is close but not exact for broadband audio; these tones are low
        let y = ispec(&z[0], NFFT / 2, t, l);
        // away from the ends (the edge frames are dropped by _spec and zero in _ispec, as in the reference)
        let err = x[0][5000..l - 5000].iter().zip(&y[5000..l - 5000]).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(err < 1e-3, "{err}");
    }

    #[test]
    fn positions_follow_the_reference_shapes() {
        let p = pos_1d(3, 8);
        assert_eq!(p[0..4], [1.0, 1.0, 1.0, 1.0]); // cos(0)
        assert_eq!(p[4..8], [0.0, 0.0, 0.0, 0.0]); // sin(0)
        let q = pos_2d(8, 2, 3);
        assert_eq!(q.len(), 2 * 3 * 8);
        assert_eq!(q[1], 1.0); // cos(0 · div) for t = 0
    }
}
