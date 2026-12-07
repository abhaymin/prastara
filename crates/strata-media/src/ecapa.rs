//! SpeechBrain's ECAPA-TDNN speaker encoder (speechbrain/spkrec-ecapa-voxceleb, Apache-2.0) in Rust with candle: a
//! 192-dimensional embedding of who is speaking, which Maya 2 Native (maya2.rs) uses to clone a voice.
//!
//! Ported from SpeechBrain 1.x (speechbrain/lobes/models/ECAPA_TDNN.py, lobes/features.py, processing/features.py and
//! nnet/CNN.py, Apache-2.0) and the recipe Maya 2's reference uses (maya3/api.py `Ecapa`): 24 kHz audio resampled to
//! 16 kHz with scipy's `resample_poly(x, 2, 3)`, an 80-band log-mel filterbank (25 ms Hamming windows every 10 ms, the
//! dB floor 80 dB under the clip's peak), each band's mean over time removed, then the TDNN (1024 channels; three
//! SE-Res2Net blocks with dilations 2, 3 and 4; attentive statistics pooling) and the L2 norm.
//!
//! The weights are the `embedding_model.ckpt` of the SpeechBrain release (a PyTorch file, read by candle's pickle
//! reader); only the embedding model is used, not the classifier.

use anyhow::{anyhow, Context, Result};
use candle_core::{DType, Device, Tensor, D};
use std::path::Path;

pub const RATE: u32 = 16000;
const N_FFT: usize = 400;
const HOP: usize = 160;
const N_MELS: usize = 80;
const BN_EPS: f64 = 1e-5;

// ------------------------------------------------------------------------------------------------- resampling

fn bessel_i0(x: f64) -> f64 {
    let mut s = 1.0;
    let mut t = 1.0;
    let y = x * x / 4.0;
    for k in 1..200 {
        t *= y / (k as f64 * k as f64);
        s += t;
        if t < 1e-17 * s {
            break;
        }
    }
    s
}

/// scipy.signal.firwin(n, cutoff, window=("kaiser", beta)), scaled to unit gain at DC.
fn firwin_kaiser(n: usize, cutoff: f64, beta: f64) -> Vec<f64> {
    let alpha = 0.5 * (n as f64 - 1.0);
    let mut h: Vec<f64> = (0..n).map(|i| {
        let m = i as f64 - alpha;
        let x = cutoff * m;
        let sinc = if x == 0.0 { 1.0 } else { (std::f64::consts::PI * x).sin() / (std::f64::consts::PI * x) };
        let r = 2.0 * i as f64 / (n as f64 - 1.0) - 1.0;
        let w = bessel_i0(beta * (1.0 - r * r).max(0.0).sqrt()) / bessel_i0(beta);
        cutoff * sinc * w
    }).collect();
    let s: f64 = h.iter().sum();
    h.iter_mut().for_each(|v| *v /= s);
    h
}

fn gcd(a: usize, b: usize) -> usize {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// scipy.signal.resample_poly(x, up, down) with its default Kaiser(5.0) filter, for `from` -> `to` Hz.
pub fn resample_poly(x: &[f32], from: u32, to: u32) -> Vec<f32> {
    if from == to {
        return x.to_vec();
    }
    let g = gcd(from as usize, to as usize);
    let (up, down) = (to as usize / g, from as usize / g);
    let max_rate = up.max(down);
    let half_len = 10 * max_rate;
    let mut h = firwin_kaiser(2 * half_len + 1, 1.0 / max_rate as f64, 5.0);
    h.iter_mut().for_each(|v| *v *= up as f64);
    let n_in = x.len();
    let n_out = (n_in * up).div_ceil(down);
    let n_pre_pad = down - half_len % down;
    let n_pre_remove = (half_len + n_pre_pad) / down;
    // (upfirdn's trailing zero padding never changes the kept samples, so only the leading pad matters)
    let mut hp = vec![0f64; n_pre_pad];
    hp.extend(h);
    // upfirdn: y[i] = Σ_k hp[k] · xu[i·down − k], xu = x upsampled by `up` with zeros
    (n_pre_remove..n_pre_remove + n_out).map(|i| {
        let t = i * down;
        // k ≡ t (mod up) so that (t − k) / up is an input index
        let mut acc = 0f64;
        let mut k = t % up;
        while k < hp.len() && k <= t {
            let j = (t - k) / up;
            if j < n_in {
                acc += hp[k] * x[j] as f64;
            }
            k += up;
        }
        acc as f32
    }).collect()
}

// ------------------------------------------------------------------------------------------------- features

/// The 80-band log-mel filterbank (speechbrain Fbank(n_mels=80) at 16 kHz): `[frames][80]`.
pub fn fbank(x: &[f32]) -> Vec<Vec<f32>> {
    use rustfft::num_complex::Complex;
    let pad = N_FFT / 2;
    let n = x.len();
    let frames = 1 + n / HOP;
    // torch.hamming_window(400), periodic
    let win: Vec<f32> = (0..N_FFT).map(|i| 0.54 - 0.46 * (2.0 * std::f32::consts::PI * i as f32 / N_FFT as f32).cos()).collect();
    let mut planner = rustfft::FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(N_FFT);
    let n_stft = N_FFT / 2 + 1;
    // the triangular filters, built as speechbrain builds them (f32)
    let to_mel = |hz: f32| 2595.0 * (1.0 + hz / 700.0).log10();
    let to_hz = |mel: f32| 700.0 * (10f32.powf(mel / 2595.0) - 1.0);
    let (m0, m1) = (to_mel(0.0), to_mel(8000.0));
    let hz: Vec<f32> = (0..N_MELS + 2).map(|i| to_hz(m0 + (m1 - m0) * i as f32 / (N_MELS + 1) as f32)).collect();
    let freqs: Vec<f32> = (0..n_stft).map(|i| 8000.0 * i as f32 / (n_stft - 1) as f32).collect();
    let mut fb = vec![0f32; n_stft * N_MELS];
    for m in 0..N_MELS {
        let (c, band) = (hz[m + 1], hz[m + 1] - hz[m]);
        for (f, fr) in freqs.iter().enumerate() {
            let slope = (fr - c) / band;
            fb[f * N_MELS + m] = 0f32.max((slope + 1.0).min(-slope + 1.0));
        }
    }
    let mut out = vec![vec![0f32; N_MELS]; frames];
    let mut buf = vec![Complex::new(0f32, 0f32); N_FFT];
    for (t, row) in out.iter_mut().enumerate() {
        for i in 0..N_FFT {
            let j = (t * HOP + i) as isize - pad as isize;
            let v = if j >= 0 && (j as usize) < n { x[j as usize] } else { 0.0 };
            buf[i] = Complex::new(v * win[i], 0.0);
        }
        fft.process(&mut buf);
        for (f, c) in buf.iter().take(n_stft).enumerate() {
            let p = c.re * c.re + c.im * c.im;
            for m in 0..N_MELS {
                row[m] += p * fb[f * N_MELS + m];
            }
        }
    }
    // 10·log10, floored 80 dB below the whole clip's peak
    let mut mx = f32::NEG_INFINITY;
    for row in out.iter_mut() {
        for v in row.iter_mut() {
            *v = 10.0 * v.max(1e-10).log10();
            mx = mx.max(*v);
        }
    }
    for row in out.iter_mut() {
        for v in row.iter_mut() {
            *v = v.max(mx - 80.0);
        }
    }
    out
}

// ------------------------------------------------------------------------------------------------- the network

struct Conv {
    w: Tensor,
    b: Tensor,
    dil: usize,
}

impl Conv {
    /// speechbrain's Conv1d: "same" length with reflect padding.
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let k = self.w.dim(2)?;
        let p = self.dil * (k - 1) / 2;
        let x = if p > 0 { reflect_pad(x, p)? } else { x.clone() };
        Ok(x.conv1d(&self.w, 0, 1, self.dil, 1)?.broadcast_add(&self.b.reshape((1, (), 1))?)?)
    }
}

fn reflect_pad(x: &Tensor, p: usize) -> Result<Tensor> {
    let l = x.dim(D::Minus1)?;
    let left: Vec<Tensor> = (1..=p).rev().map(|i| x.narrow(D::Minus1, i, 1)).collect::<candle_core::Result<_>>()?;
    let right: Vec<Tensor> = (1..=p).map(|i| x.narrow(D::Minus1, l - 1 - i, 1)).collect::<candle_core::Result<_>>()?;
    let mut parts: Vec<&Tensor> = left.iter().collect();
    parts.push(x);
    parts.extend(right.iter());
    Ok(Tensor::cat(&parts, D::Minus1)?)
}

struct Bn {
    scale: Tensor,
    shift: Tensor,
}

impl Bn {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        Ok(x.broadcast_mul(&self.scale)?.broadcast_add(&self.shift)?)
    }
}

/// conv -> ReLU -> batch norm
struct Tdnn {
    conv: Conv,
    bn: Bn,
}

impl Tdnn {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.bn.forward(&self.conv.forward(x)?.relu()?)
    }
}

struct SeRes2 {
    tdnn1: Tdnn,
    res2: Vec<Tdnn>,
    tdnn2: Tdnn,
    se1: Conv,
    se2: Conv,
    shortcut: Option<Conv>,
}

impl SeRes2 {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let residual = match &self.shortcut {
            Some(s) => s.forward(x)?,
            None => x.clone(),
        };
        let h = self.tdnn1.forward(x)?;
        let scale = self.res2.len() + 1;
        let c = h.dim(1)? / scale;
        let mut ys: Vec<Tensor> = Vec::with_capacity(scale);
        for i in 0..scale {
            let xi = h.narrow(1, i * c, c)?;
            let y = match i {
                0 => xi,
                1 => self.res2[0].forward(&xi)?,
                _ => self.res2[i - 1].forward(&(xi + &ys[i - 1])?)?,
            };
            ys.push(y);
        }
        let h = self.tdnn2.forward(&Tensor::cat(&ys, 1)?)?;
        let s = h.mean_keepdim(2)?;
        let s = self.se1.forward(&s)?.relu()?;
        let s = candle_nn::ops::sigmoid(&self.se2.forward(&s)?)?;
        Ok((h.broadcast_mul(&s)? + residual)?)
    }
}

pub struct Ecapa {
    block0: Tdnn,
    blocks: Vec<SeRes2>,
    mfa: Tdnn,
    asp_tdnn: Tdnn,
    asp_conv: Conv,
    asp_bn: Bn,
    fc: Conv,
}

impl Ecapa {
    /// From the SpeechBrain folder (embedding_model.ckpt).
    pub fn load(dir: &Path) -> Result<Ecapa> {
        let p = dir.join("embedding_model.ckpt");
        let pth = candle_core::pickle::PthTensors::new(&p, None).with_context(|| format!("reading {}", p.display()))?;
        let get = |n: &str| -> Result<Tensor> {
            pth.get(n)?.ok_or_else(|| anyhow!("ECAPA weight {n} is missing"))?.to_dtype(DType::F32).map_err(Into::into)
        };
        let conv = |p: &str, dil: usize| -> Result<Conv> { Ok(Conv { w: get(&format!("{p}.conv.weight"))?, b: get(&format!("{p}.conv.bias"))?, dil }) };
        let bn = |p: &str| -> Result<Bn> {
            let (w, b) = (get(&format!("{p}.norm.weight"))?, get(&format!("{p}.norm.bias"))?);
            let (m, v) = (get(&format!("{p}.norm.running_mean"))?, get(&format!("{p}.norm.running_var"))?);
            let scale = w.div(&(v + BN_EPS)?.sqrt()?)?;
            let shift = (b - m.mul(&scale)?)?;
            let c = scale.dim(0)?;
            Ok(Bn { scale: scale.reshape((1, c, 1))?, shift: shift.reshape((1, c, 1))? })
        };
        let tdnn = |p: &str, dil: usize| -> Result<Tdnn> { Ok(Tdnn { conv: conv(&format!("{p}.conv"), dil)?, bn: bn(&format!("{p}.norm"))? }) };
        let mut blocks = Vec::new();
        for (i, dil) in [(1usize, 2usize), (2, 3), (3, 4)] {
            let p = format!("blocks.{i}");
            blocks.push(SeRes2 {
                tdnn1: tdnn(&format!("{p}.tdnn1"), 1)?,
                res2: (0..7).map(|j| tdnn(&format!("{p}.res2net_block.blocks.{j}"), dil)).collect::<Result<_>>()?,
                tdnn2: tdnn(&format!("{p}.tdnn2"), 1)?,
                se1: conv(&format!("{p}.se_block.conv1"), 1)?,
                se2: conv(&format!("{p}.se_block.conv2"), 1)?,
                shortcut: pth.get(&format!("{p}.shortcut.conv.weight"))?.map(|_| conv(&format!("{p}.shortcut"), 1)).transpose()?,
            });
        }
        Ok(Ecapa { block0: tdnn("blocks.0", 1)?, blocks, mfa: tdnn("mfa", 1)?, asp_tdnn: tdnn("asp.tdnn", 1)?, asp_conv: conv("asp.conv", 1)?,
                   asp_bn: bn("asp_bn")?, fc: conv("fc", 1)? })
    }

    /// The embedding (not normalised) of features `[frames][80]` (already mean-normalised).
    pub fn forward(&self, feats: &[Vec<f32>]) -> Result<Vec<f32>> {
        let t = feats.len();
        let flat: Vec<f32> = feats.iter().flat_map(|r| r.iter().copied()).collect();
        let x = Tensor::from_vec(flat, (1, t, N_MELS), &Device::Cpu)?.transpose(1, 2)?.contiguous()?;
        let mut x = self.block0.forward(&x)?;
        let mut xl = Vec::new();
        for b in &self.blocks {
            x = b.forward(&x)?;
            xl.push(x.clone());
        }
        let x = self.mfa.forward(&Tensor::cat(&xl, 1)?)?;
        // attentive statistics pooling with the global context (mean and std over time appended)
        let l = x.dim(2)?;
        let stats = |x: &Tensor, w: &Tensor| -> Result<(Tensor, Tensor)> {
            let mean = x.broadcast_mul(w)?.sum(2)?;
            let var = x.broadcast_sub(&mean.unsqueeze(2)?)?.sqr()?.broadcast_mul(w)?.sum(2)?;
            Ok((mean.clone(), var.clamp(1e-12, f64::MAX)?.sqrt()?))
        };
        let uniform = Tensor::full(1.0f32 / l as f32, (1, 1, l), &Device::Cpu)?;
        let (mean, std) = stats(&x, &uniform)?;
        let attn = Tensor::cat(&[x.clone(), mean.unsqueeze(2)?.repeat((1, 1, l))?, std.unsqueeze(2)?.repeat((1, 1, l))?], 1)?;
        let attn = self.asp_conv.forward(&self.asp_tdnn.forward(&attn)?.tanh()?)?;
        let attn = candle_nn::ops::softmax(&attn, 2)?;
        let (mean, std) = stats(&x, &attn)?;
        let pooled = Tensor::cat(&[mean, std], 1)?.unsqueeze(2)?;
        let e = self.fc.forward(&self.asp_bn.forward(&pooled)?)?;
        Ok(e.flatten_all()?.to_vec1()?)
    }

    /// The L2-normalised embedding of a 24 kHz clip (Maya 2's recipe).
    pub fn embed24(&self, pcm24: &[f32]) -> Result<Vec<f32>> {
        if pcm24.len() < 2400 {
            anyhow::bail!("reference audio is too short (need >= 0.1 s; 3-10 s recommended)");
        }
        let x16 = resample_poly(pcm24, 24000, RATE);
        let mut f = fbank(&x16);
        // sentence mean normalisation (no variance normalisation)
        let t = f.len() as f32;
        for m in 0..N_MELS {
            let mean = f.iter().map(|r| r[m]).sum::<f32>() / t;
            f.iter_mut().for_each(|r| r[m] -= mean);
        }
        let e = self.forward(&f)?;
        let n = e.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-12);
        Ok(e.iter().map(|v| v / n).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resampling_keeps_length_and_a_low_tone() {
        let x: Vec<f32> = (0..2400).map(|i| (2.0 * std::f32::consts::PI * 300.0 * i as f32 / 24000.0).sin()).collect();
        let y = resample_poly(&x, 24000, 16000);
        assert_eq!(y.len(), 1600);
        // the same tone at 16 kHz, away from the edges
        for i in 200..1400 {
            let e = (2.0 * std::f32::consts::PI * 300.0 * i as f32 / 16000.0).sin();
            assert!((y[i] - e).abs() < 2e-3, "{i}: {} vs {e}", y[i]);
        }
    }

    #[test]
    fn the_filterbank_has_eighty_bands_every_ten_ms() {
        let x: Vec<f32> = (0..16000).map(|i| (2.0 * std::f32::consts::PI * 1000.0 * i as f32 / 16000.0).sin() * 0.3).collect();
        let f = fbank(&x);
        assert_eq!(f.len(), 101);
        assert_eq!(f[0].len(), 80);
        // a 1 kHz tone is loudest in the band around 1 kHz (band ~27 of 80 on the mel scale to 8 kHz)
        let row = &f[50];
        let best = (0..80).max_by(|a, b| row[*a].total_cmp(&row[*b])).unwrap();
        assert!((25..=30).contains(&best), "{best}");
        let mx = f.iter().flatten().cloned().fold(f32::MIN, f32::max);
        assert!(f.iter().flatten().all(|v| *v >= mx - 80.0 - 1e-3));
    }
}
