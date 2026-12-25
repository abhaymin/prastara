//! Kokoro-82M (hexgrad/Kokoro-82M, Apache-2.0) in Rust with candle: a small, fast text-to-speech model (StyleTTS 2
//! with an iSTFTNet decoder) that reads phonemes and speaks at 24 kHz in one of its voice packs. Vani's default
//! engine for live talk: fast on the CPU.
//!
//! Ported from the Apache-2.0 reference (github.com/hexgrad/kokoro, kokoro/model.py, modules.py and istftnet.py, commit
//! dfb907a): an ALBERT encoder over the phonemes, a duration encoder of bidirectional LSTMs with style-conditioned
//! layer norms, durations from a sigmoid-summed projection, the aligned features to F0 and energy curves, a text
//! encoder, and a decoder of AdaIN residual blocks into an iSTFTNet generator (a harmonic sine source from F0, two
//! transposed-convolution upsamplers, Snake-activated AdaIN residual blocks, an inverse STFT of n_fft 20, hop 5).
//! The voice packs hold a style vector per phoneme count (510 × 256): the first 128 for the decoder, the rest for the
//! prosody.

use anyhow::{anyhow, bail, Context, Result};
use candle_core::{DType, Device, Tensor, D};
use std::collections::HashMap;
use std::io::Read;
use std::path::{Path, PathBuf};

pub const RATE: u32 = 24_000;
const HOP: usize = 600; // samples per predicted frame pair (10 · 6 · 5 · 2 ... the F0 curve's step is 300)

type W = HashMap<String, Tensor>;

fn load_part(path: &Path, key: &str) -> Result<W> {
    let p = candle_core::pickle::PthTensors::new(path, Some(key)).with_context(|| format!("kokoro: {key}"))?;
    let mut m = HashMap::new();
    for name in p.tensor_infos().keys().cloned().collect::<Vec<_>>() {
        let t = p.get(&name)?.ok_or_else(|| anyhow!("kokoro: {name}"))?.to_dtype(DType::F32)?;
        m.insert(name.strip_prefix("module.").unwrap_or(&name).to_string(), t);
    }
    Ok(m)
}

fn get(w: &W, n: &str) -> Result<Tensor> {
    w.get(n).cloned().ok_or_else(|| anyhow!("kokoro: no weight {n}"))
}

/// A weight-normalised weight: g · v / ‖v‖ (norm over every dimension but the first).
fn wn(w: &W, n: &str) -> Result<Tensor> {
    let v = get(w, &format!("{n}.weight_v"))?;
    let g = get(w, &format!("{n}.weight_g"))?;
    let norm = v.sqr()?.sum_keepdim(2)?.sum_keepdim(1)?.sqrt()?;
    Ok(v.broadcast_div(&norm)?.broadcast_mul(&g)?)
}

struct Conv {
    w: Tensor,
    b: Option<Tensor>,
    pad: usize,
    stride: usize,
    dil: usize,
    groups: usize,
}

impl Conv {
    fn fwd(&self, x: &Tensor) -> Result<Tensor> {
        let y = x.conv1d(&self.w, self.pad, self.stride, self.dil, self.groups)?;
        Ok(match &self.b { Some(b) => y.broadcast_add(&b.reshape((1, (), 1))?)?, None => y })
    }
}

fn conv_wn(w: &W, n: &str, pad: usize, stride: usize, dil: usize, bias: bool) -> Result<Conv> {
    Ok(Conv { w: wn(w, n)?, b: if bias { Some(get(w, &format!("{n}.bias"))?) } else { None }, pad, stride, dil, groups: 1 })
}

fn conv_plain(w: &W, n: &str, pad: usize, stride: usize) -> Result<Conv> {
    Ok(Conv { w: get(w, &format!("{n}.weight"))?, b: Some(get(w, &format!("{n}.bias"))?), pad, stride, dil: 1, groups: 1 })
}

fn linear(x: &Tensor, w: &Tensor, b: &Tensor) -> Result<Tensor> {
    Ok(x.broadcast_matmul(&w.t()?)?.broadcast_add(b)?)
}

fn lrelu(x: &Tensor, slope: f64) -> Result<Tensor> {
    Ok(x.maximum(&(x * slope)?)?)
}

/// Layer norm over the last dimension (with or without scale and shift).
fn ln(x: &Tensor, wb: Option<(&Tensor, &Tensor)>, eps: f64) -> Result<Tensor> {
    let m = x.mean_keepdim(D::Minus1)?;
    let c = x.broadcast_sub(&m)?;
    let v = c.sqr()?.mean_keepdim(D::Minus1)?;
    let y = c.broadcast_div(&(v + eps)?.sqrt()?)?;
    Ok(match wb { Some((w, b)) => y.broadcast_mul(w)?.broadcast_add(b)?, None => y })
}

// --------------------------------------------------------------------------------------------------------- LSTM

/// A bidirectional one-layer LSTM (PyTorch's gate order i, f, g, o), its recurrence in plain f32.
struct Lstm {
    dirs: [(Tensor, Vec<f32>, Vec<f32>); 2], // (W_ih [4H, in], W_hh row-major [4H, H], b_ih + b_hh)
    h: usize,
}

impl Lstm {
    fn load(w: &W, n: &str) -> Result<Lstm> {
        let one = |sfx: &str| -> Result<(Tensor, Vec<f32>, Vec<f32>)> {
            let wih = get(w, &format!("{n}.weight_ih_l0{sfx}"))?;
            let whh = get(w, &format!("{n}.weight_hh_l0{sfx}"))?.flatten_all()?.to_vec1::<f32>()?;
            let b = (get(w, &format!("{n}.bias_ih_l0{sfx}"))? + get(w, &format!("{n}.bias_hh_l0{sfx}"))?)?.to_vec1::<f32>()?;
            Ok((wih, whh, b))
        };
        let f = one("")?;
        let h = f.2.len() / 4;
        Ok(Lstm { dirs: [f, one("_reverse")?], h })
    }

    /// `x: [T, in]` -> `[T, 2H]`.
    fn fwd(&self, x: &Tensor) -> Result<Tensor> {
        let t = x.dim(0)?;
        let h = self.h;
        let mut out = vec![0f32; t * 2 * h];
        for (d, (wih, whh, b)) in self.dirs.iter().enumerate() {
            let xi = x.matmul(&wih.t()?)?.to_vec2::<f32>()?; // [T, 4H]
            let mut hs = vec![0f32; h];
            let mut cs = vec![0f32; h];
            let mut g = vec![0f32; 4 * h];
            for step in 0..t {
                let ti = if d == 0 { step } else { t - 1 - step };
                for r in 0..4 * h {
                    let row = &whh[r * h..(r + 1) * h];
                    let mut s = xi[ti][r] + b[r];
                    for k in 0..h {
                        s += row[k] * hs[k];
                    }
                    g[r] = s;
                }
                for k in 0..h {
                    let i = sigmoid(g[k]);
                    let f = sigmoid(g[h + k]);
                    let gg = g[2 * h + k].tanh();
                    let o = sigmoid(g[3 * h + k]);
                    cs[k] = f * cs[k] + i * gg;
                    hs[k] = o * cs[k].tanh();
                    out[ti * 2 * h + d * h + k] = hs[k];
                }
            }
        }
        Ok(Tensor::from_vec(out, (t, 2 * h), x.device())?)
    }
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

// --------------------------------------------------------------------------------------------------- AdaIN blocks

/// AdaIN: instance norm over time, then (1 + gamma)·x + beta from the style. `x: [1, C, T]`, `s: [1, 128]`.
fn adain(x: &Tensor, s: &Tensor, fc: &(Tensor, Tensor)) -> Result<Tensor> {
    let c = x.dim(1)?;
    let h = linear(s, &fc.0, &fc.1)?; // [1, 2C]
    let gamma = h.narrow(1, 0, c)?.reshape((1, c, 1))?;
    let beta = h.narrow(1, c, c)?.reshape((1, c, 1))?;
    let m = x.mean_keepdim(D::Minus1)?;
    let xc = x.broadcast_sub(&m)?;
    let v = xc.sqr()?.mean_keepdim(D::Minus1)?;
    let n = xc.broadcast_div(&(v + 1e-5)?.sqrt()?)?;
    Ok(n.broadcast_mul(&(gamma + 1.0)?)?.broadcast_add(&beta)?)
}

fn fc(w: &W, n: &str) -> Result<(Tensor, Tensor)> {
    Ok((get(w, &format!("{n}.fc.weight"))?, get(w, &format!("{n}.fc.bias"))?))
}

/// StyleTTS 2's AdainResBlk1d (optionally upsampling time by 2).
struct AdainResBlk {
    n1: (Tensor, Tensor),
    n2: (Tensor, Tensor),
    c1: Conv,
    c2: Conv,
    sc: Option<Conv>,
    pool: Option<(Tensor, Tensor)>,
}

impl AdainResBlk {
    fn load(w: &W, n: &str, upsample: bool) -> Result<AdainResBlk> {
        let sc = if w.contains_key(&format!("{n}.conv1x1.weight_v")) { Some(conv_wn(w, &format!("{n}.conv1x1"), 0, 1, 1, false)?) } else { None };
        let pool = if upsample { Some((wn(w, &format!("{n}.pool"))?, get(w, &format!("{n}.pool.bias"))?)) } else { None };
        Ok(AdainResBlk { n1: fc(w, &format!("{n}.norm1"))?, n2: fc(w, &format!("{n}.norm2"))?, c1: conv_wn(w, &format!("{n}.conv1"), 1, 1, 1, true)?,
                         c2: conv_wn(w, &format!("{n}.conv2"), 1, 1, 1, true)?, sc, pool })
    }
    fn fwd(&self, x: &Tensor, s: &Tensor) -> Result<Tensor> {
        let mut r = lrelu(&adain(x, s, &self.n1)?, 0.2)?;
        if let Some((pw, pb)) = &self.pool {
            r = depthwise_up2(&r, pw)?.broadcast_add(&pb.reshape((1, (), 1))?)?;
        }
        let r = self.c2.fwd(&lrelu(&adain(&self.c1.fwd(&r)?, s, &self.n2)?, 0.2)?)?;
        let mut sc = x.clone();
        if self.pool.is_some() {
            sc = upsample_nearest(&sc, 2)?;
        }
        if let Some(c) = &self.sc {
            sc = c.fwd(&sc)?;
        }
        Ok(((r + sc)? / std::f64::consts::SQRT_2)?)
    }
}

/// A depthwise transposed convolution (kernel 3, stride 2, padding 1, output padding 1): `[1, C, T]` -> `[1, C, 2T]`.
fn depthwise_up2(x: &Tensor, w: &Tensor) -> Result<Tensor> {
    let (_, c, t) = x.dims3()?;
    let xv = x.squeeze(0)?.to_vec2::<f32>()?;
    let wv = w.reshape((c, 3))?.to_vec2::<f32>()?;
    let mut y = vec![0f32; c * 2 * t];
    for ch in 0..c {
        for o in 0..2 * t {
            let mut s = 0f32;
            for k in 0..3 {
                let n = o as isize + 1 - k as isize;
                if n >= 0 && n % 2 == 0 && ((n / 2) as usize) < t {
                    s += xv[ch][(n / 2) as usize] * wv[ch][k];
                }
            }
            y[ch * 2 * t + o] = s;
        }
    }
    Ok(Tensor::from_vec(y, (1, c, 2 * t), x.device())?)
}

fn upsample_nearest(x: &Tensor, k: usize) -> Result<Tensor> {
    let (b, c, t) = x.dims3()?;
    Ok(x.unsqueeze(3)?.broadcast_as((b, c, t, k))?.reshape((b, c, t * k))?)
}

/// HiFi-GAN's AdaINResBlock1: three Snake-activated pairs of dilated convolutions with AdaIN.
struct AdaInRes1 {
    pairs: Vec<((Tensor, Tensor), Tensor, Conv, (Tensor, Tensor), Tensor, Conv)>,
}

impl AdaInRes1 {
    fn load(w: &W, n: &str, k: usize, dil: [usize; 3]) -> Result<AdaInRes1> {
        let mut pairs = Vec::new();
        for i in 0..3 {
            pairs.push((fc(w, &format!("{n}.adain1.{i}"))?, get(w, &format!("{n}.alpha1.{i}"))?,
                        conv_wn(w, &format!("{n}.convs1.{i}"), (k * dil[i] - dil[i]) / 2, 1, dil[i], true)?,
                        fc(w, &format!("{n}.adain2.{i}"))?, get(w, &format!("{n}.alpha2.{i}"))?,
                        conv_wn(w, &format!("{n}.convs2.{i}"), (k - 1) / 2, 1, 1, true)?));
        }
        Ok(AdaInRes1 { pairs })
    }
    fn fwd(&self, x: &Tensor, s: &Tensor) -> Result<Tensor> {
        let mut x = x.clone();
        for (n1, a1, c1, n2, a2, c2) in &self.pairs {
            let xt = snake(&adain(&x, s, n1)?, a1)?;
            let xt = snake(&adain(&c1.fwd(&xt)?, s, n2)?, a2)?;
            x = (c2.fwd(&xt)? + x)?;
        }
        Ok(x)
    }
}

fn snake(x: &Tensor, a: &Tensor) -> Result<Tensor> {
    Ok((x + x.broadcast_mul(a)?.sin()?.sqr()?.broadcast_div(a)?)?)
}

// ------------------------------------------------------------------------------------------------- STFT (n_fft 20)

const NFFT: usize = 20;
const SHOP: usize = 5;

fn hann() -> [f32; NFFT] {
    let mut w = [0f32; NFFT];
    for (i, v) in w.iter_mut().enumerate() {
        *v = (0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / NFFT as f64).cos()) as f32;
    }
    w
}

/// torch.stft(center=True, reflect padding, periodic Hann): magnitudes and phases `[11][frames]`.
fn stft(x: &[f32]) -> (Vec<Vec<f32>>, Vec<Vec<f32>>) {
    let p = NFFT / 2;
    let n = x.len();
    let refl = |i: isize| -> f32 {
        let mut j = i;
        if j < 0 { j = -j; }
        if j >= n as isize { j = 2 * (n as isize - 1) - j; }
        x[j.clamp(0, n as isize - 1) as usize]
    };
    let frames = n / SHOP + 1;
    let w = hann();
    let bins = NFFT / 2 + 1;
    let (mut mag, mut ph) = (vec![vec![0f32; frames]; bins], vec![vec![0f32; frames]; bins]);
    for f in 0..frames {
        let seg: Vec<f64> = (0..NFFT).map(|k| (refl((f * SHOP + k) as isize - p as isize) * w[k]) as f64).collect();
        for b in 0..bins {
            let (mut re, mut im) = (0f64, 0f64);
            for (k, v) in seg.iter().enumerate() {
                let a = -2.0 * std::f64::consts::PI * (b * k) as f64 / NFFT as f64;
                re += v * a.cos();
                im += v * a.sin();
            }
            // the DC and Nyquist bins of a real signal are real: +0 imaginary, as an FFT gives (angle π, not -π)
            if b == 0 || b == NFFT / 2 {
                im = 0.0;
            }
            mag[b][f] = (re * re + im * im).sqrt() as f32;
            ph[b][f] = im.atan2(re) as f32;
        }
    }
    (mag, ph)
}

/// torch.istft(center=True) of magnitudes and phases `[11][frames]`: (frames - 1) · 5 samples.
fn istft(mag: &[Vec<f32>], ph: &[Vec<f32>]) -> Vec<f32> {
    let frames = mag[0].len();
    let w = hann();
    let total = NFFT + SHOP * (frames - 1);
    let mut y = vec![0f64; total];
    let mut env = vec![0f64; total];
    for f in 0..frames {
        for k in 0..NFFT {
            // inverse real DFT of the one-sided spectrum
            let mut s = 0f64;
            for b in 0..=NFFT / 2 {
                let (re, im) = (mag[b][f] as f64 * (ph[b][f] as f64).cos(), mag[b][f] as f64 * (ph[b][f] as f64).sin());
                let a = 2.0 * std::f64::consts::PI * (b * k) as f64 / NFFT as f64;
                let c = if b == 0 || b == NFFT / 2 { 1.0 } else { 2.0 };
                // the imaginary parts of the DC and Nyquist bins are ignored, as irfft does
                let v = if b == 0 || b == NFFT / 2 { re * a.cos() } else { re * a.cos() - im * a.sin() };
                s += c * v;
            }
            s /= NFFT as f64;
            y[f * SHOP + k] += s * w[k] as f64;
            env[f * SHOP + k] += (w[k] * w[k]) as f64;
        }
    }
    let p = NFFT / 2;
    let len = SHOP * (frames - 1);
    (0..len).map(|i| { let e = env[i + p]; (if e > 1e-11 { y[i + p] / e } else { 0.0 }) as f32 }).collect()
}

/// F.interpolate(mode="linear", align_corners=False) with a scale factor: `floor(len·scale)` samples.
fn interp_linear(x: &[f32], scale: f64) -> Vec<f32> {
    let n = x.len();
    let m = (n as f64 * scale).floor() as usize;
    let inv = (1.0 / scale) as f32;
    (0..m).map(|i| {
        let src = ((i as f32 + 0.5) * inv - 0.5).max(0.0);
        let i0 = (src as usize).min(n - 1);
        let i1 = if i0 < n - 1 { i0 + 1 } else { i0 };
        let l1 = src - i0 as f32;
        let l0 = 1.0 - l1;
        l0 * x[i0] + l1 * x[i1]
    }).collect()
}

// ------------------------------------------------------------------------------------------------------- the model

struct Generator {
    lin: (Tensor, Tensor),
    noise_convs: [Conv; 2],
    noise_res: [AdaInRes1; 2],
    ups: [(Tensor, Tensor, usize, usize); 2], // weight, bias, stride, padding
    resblocks: Vec<AdaInRes1>,
    post: Conv,
}

pub struct Kokoro {
    dev: Device,
    vocab: HashMap<char, u32>,
    // ALBERT
    b: W,
    bert_enc: (Tensor, Tensor),
    // the prosody predictor
    dur_lstms: [Lstm; 3],
    dur_norms: [(Tensor, Tensor); 3],
    p_lstm: Lstm,
    dur_proj: (Tensor, Tensor),
    shared: Lstm,
    f0: [AdainResBlk; 3],
    n: [AdainResBlk; 3],
    f0_proj: Conv,
    n_proj: Conv,
    // the text encoder
    t_embed: Tensor,
    t_cnn: Vec<(Conv, Tensor, Tensor)>,
    t_lstm: Lstm,
    // the decoder
    d_f0: Conv,
    d_n: Conv,
    d_asr: Conv,
    d_encode: AdainResBlk,
    d_decode: [AdainResBlk; 4],
    gen: Generator,
    dir: PathBuf,
    voices: HashMap<String, Vec<f32>>,
}

/// Noise in the harmonic source: random (seeded) for speech, or none (the parity checks).
#[derive(Clone, Copy)]
pub enum Noise {
    Off,
    Seed(u64),
}

impl Kokoro {
    /// The model from its folder (kokoro-v1_0.pth, config.json, voices/).
    pub fn load(dir: &Path, dev: &Device) -> Result<Kokoro> {
        let cfg: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("config.json")).context("kokoro config.json")?)?;
        let vocab = cfg["vocab"].as_object().ok_or_else(|| anyhow!("kokoro: no vocab"))?.iter()
            .filter_map(|(k, v)| Some((k.chars().next()?, v.as_u64()? as u32))).collect();
        let pth = dir.join("kokoro-v1_0.pth");
        let b = load_part(&pth, "bert")?;
        let be = load_part(&pth, "bert_encoder")?;
        let p = load_part(&pth, "predictor")?;
        let t = load_part(&pth, "text_encoder")?;
        let d = load_part(&pth, "decoder")?;
        let g = |n: &str| format!("generator.{n}");
        let gen = Generator {
            lin: (get(&d, &g("m_source.l_linear.weight"))?, get(&d, &g("m_source.l_linear.bias"))?),
            noise_convs: [conv_plain(&d, &g("noise_convs.0"), 3, 6)?, conv_plain(&d, &g("noise_convs.1"), 0, 1)?],
            noise_res: [AdaInRes1::load(&d, &g("noise_res.0"), 7, [1, 3, 5])?, AdaInRes1::load(&d, &g("noise_res.1"), 11, [1, 3, 5])?],
            ups: [(wn(&d, &g("ups.0"))?, get(&d, &g("ups.0.bias"))?, 10, 5), (wn(&d, &g("ups.1"))?, get(&d, &g("ups.1.bias"))?, 6, 3)],
            resblocks: (0..6).map(|i| AdaInRes1::load(&d, &g(&format!("resblocks.{i}")), [3, 7, 11][i % 3], [1, 3, 5])).collect::<Result<_>>()?,
            post: conv_wn(&d, &g("conv_post"), 3, 1, 1, true)?,
        };
        let lstm3 = |i: usize| Lstm::load(&p, &format!("text_encoder.lstms.{}", 2 * i));
        let norm3 = |i: usize| -> Result<(Tensor, Tensor)> {
            Ok((get(&p, &format!("text_encoder.lstms.{}.fc.weight", 2 * i + 1))?, get(&p, &format!("text_encoder.lstms.{}.fc.bias", 2 * i + 1))?))
        };
        Ok(Kokoro {
            dev: dev.clone(), vocab,
            bert_enc: (get(&be, "weight")?, get(&be, "bias")?), b,
            dur_lstms: [lstm3(0)?, lstm3(1)?, lstm3(2)?], dur_norms: [norm3(0)?, norm3(1)?, norm3(2)?],
            p_lstm: Lstm::load(&p, "lstm")?,
            dur_proj: (get(&p, "duration_proj.linear_layer.weight")?, get(&p, "duration_proj.linear_layer.bias")?),
            shared: Lstm::load(&p, "shared")?,
            f0: [AdainResBlk::load(&p, "F0.0", false)?, AdainResBlk::load(&p, "F0.1", true)?, AdainResBlk::load(&p, "F0.2", false)?],
            n: [AdainResBlk::load(&p, "N.0", false)?, AdainResBlk::load(&p, "N.1", true)?, AdainResBlk::load(&p, "N.2", false)?],
            f0_proj: conv_plain(&p, "F0_proj", 0, 1)?, n_proj: conv_plain(&p, "N_proj", 0, 1)?,
            t_embed: get(&t, "embedding.weight")?,
            t_cnn: (0..3).map(|i| Ok((conv_wn(&t, &format!("cnn.{i}.0"), 2, 1, 1, true)?, get(&t, &format!("cnn.{i}.1.gamma"))?,
                                       get(&t, &format!("cnn.{i}.1.beta"))?))).collect::<Result<_>>()?,
            t_lstm: Lstm::load(&t, "lstm")?,
            d_f0: conv_wn(&d, "F0_conv", 1, 2, 1, true)?, d_n: conv_wn(&d, "N_conv", 1, 2, 1, true)?,
            d_asr: conv_wn(&d, "asr_res.0", 0, 1, 1, true)?,
            d_encode: AdainResBlk::load(&d, "encode", false)?,
            d_decode: [AdainResBlk::load(&d, "decode.0", false)?, AdainResBlk::load(&d, "decode.1", false)?,
                       AdainResBlk::load(&d, "decode.2", false)?, AdainResBlk::load(&d, "decode.3", true)?],
            gen, dir: dir.to_path_buf(), voices: HashMap::new(),
        })
    }

    /// The voice packs in the model's voices/ folder.
    pub fn voice_names(dir: &Path) -> Vec<String> {
        let mut v: Vec<String> = std::fs::read_dir(dir.join("voices")).into_iter().flatten().flatten()
            .filter_map(|e| e.path().file_stem().and_then(|s| s.to_str()).map(str::to_string))
            .filter(|n| e_ok(n)).collect();
        v.sort();
        v
    }

    /// A voice pack's style table (510 × 256), read from its PyTorch file (a zip holding one float32 storage).
    fn voice(&mut self, name: &str) -> Result<&Vec<f32>> {
        if !self.voices.contains_key(name) {
            if !e_ok(name) {
                bail!("kokoro: no voice {name:?}");
            }
            let f = std::fs::File::open(self.dir.join("voices").join(format!("{name}.pt"))).with_context(|| format!("kokoro voice {name}"))?;
            let mut z = zip::ZipArchive::new(std::io::BufReader::new(f))?;
            let entry = (0..z.len()).find(|i| z.by_index(*i).map(|e| e.name().ends_with("/data/0")).unwrap_or(false))
                .ok_or_else(|| anyhow!("kokoro voice {name}: no data"))?;
            let mut raw = Vec::new();
            z.by_index(entry)?.read_to_end(&mut raw)?;
            let v: Vec<f32> = raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            if v.len() % 256 != 0 {
                bail!("kokoro voice {name}: {} values", v.len());
            }
            self.voices.insert(name.to_string(), v);
        }
        Ok(&self.voices[name])
    }

    /// The token ids of a phoneme string (unknown symbols dropped), at most 510.
    pub fn tokens(&self, phonemes: &str) -> Vec<u32> {
        phonemes.chars().filter_map(|c| self.vocab.get(&c).copied()).take(510).collect()
    }

    fn albert(&self, ids: &[u32]) -> Result<Tensor> {
        let b = &self.b;
        let t = ids.len();
        let idt = Tensor::from_slice(ids, t, &self.dev)?;
        let pos: Vec<u32> = (0..t as u32).collect();
        let e = (get(b, "embeddings.word_embeddings.weight")?.index_select(&idt, 0)?
            + get(b, "embeddings.position_embeddings.weight")?.index_select(&Tensor::from_slice(&pos, t, &self.dev)?, 0)?)?
            .broadcast_add(&get(b, "embeddings.token_type_embeddings.weight")?.narrow(0, 0, 1)?)?;
        let e = ln(&e, Some((&get(b, "embeddings.LayerNorm.weight")?, &get(b, "embeddings.LayerNorm.bias")?)), 1e-12)?;
        let mut h = linear(&e, &get(b, "encoder.embedding_hidden_mapping_in.weight")?, &get(b, "encoder.embedding_hidden_mapping_in.bias")?)?;
        let l = "encoder.albert_layer_groups.0.albert_layers.0";
        let w = |n: &str| get(b, &format!("{l}.{n}"));
        let (qw, qb, kw, kb, vw, vb) = (w("attention.query.weight")?, w("attention.query.bias")?, w("attention.key.weight")?,
                                        w("attention.key.bias")?, w("attention.value.weight")?, w("attention.value.bias")?);
        let (dw, db, l1w, l1b) = (w("attention.dense.weight")?, w("attention.dense.bias")?, w("attention.LayerNorm.weight")?, w("attention.LayerNorm.bias")?);
        let (fw, fb, ow, ob, l2w, l2b) = (w("ffn.weight")?, w("ffn.bias")?, w("ffn_output.weight")?, w("ffn_output.bias")?,
                                          w("full_layer_layer_norm.weight")?, w("full_layer_layer_norm.bias")?);
        for _ in 0..12 {
            let heads = |x: Tensor| -> Result<Tensor> { Ok(x.reshape((t, 12, 64))?.transpose(0, 1)?.contiguous()?) };
            let q = heads((linear(&h, &qw, &qb)? / 8.0)?)?;
            let k = heads(linear(&h, &kw, &kb)?)?;
            let v = heads(linear(&h, &vw, &vb)?)?;
            let a = candle_nn::ops::softmax_last_dim(&q.matmul(&k.t()?)?)?.matmul(&v)?.transpose(0, 1)?.reshape((t, 768))?;
            let att = ln(&(linear(&a, &dw, &db)? + &h)?, Some((&l1w, &l1b)), 1e-12)?;
            let f = linear(&gelu_new(&linear(&att, &fw, &fb)?)?, &ow, &ob)?;
            h = ln(&(f + att)?, Some((&l2w, &l2b)), 1e-12)?;
        }
        Ok(h)
    }

    /// Speech for a phoneme string in a voice: 24 kHz samples, and each token's frames.
    pub fn speak_phonemes(&mut self, phonemes: &str, voice: &str, speed: f32, noise: Noise) -> Result<(Vec<f32>, Vec<u32>)> {
        let toks = self.tokens(phonemes);
        if toks.is_empty() {
            bail!("kokoro: nothing to say in {phonemes:?}");
        }
        let n = toks.len();
        let table = self.voice(voice)?.clone();
        let row = (n - 1).min(table.len() / 256 - 1);
        let ref_s = Tensor::from_slice(&table[row * 256..(row + 1) * 256], (1, 256), &self.dev)?;
        let s_dec = ref_s.narrow(1, 0, 128)?;
        let s = ref_s.narrow(1, 128, 128)?;
        let mut ids = vec![0u32];
        ids.extend(&toks);
        ids.push(0);
        let t = ids.len();
        // durations
        let d_en = linear(&self.albert(&ids)?, &self.bert_enc.0, &self.bert_enc.1)?; // [T, 512]
        let sb = s.broadcast_as((t, 128))?;
        let mut x = Tensor::cat(&[&d_en, &sb], 1)?; // [T, 640]
        for (l, nfc) in self.dur_lstms.iter().zip(&self.dur_norms) {
            let y = l.fwd(&x)?; // [T, 512]
            let h = linear(&s, &nfc.0, &nfc.1)?; // [1, 1024]
            let y = ln(&y, None, 1e-5)?.broadcast_mul(&(h.narrow(1, 0, 512)? + 1.0)?)?.broadcast_add(&h.narrow(1, 512, 512)?)?;
            x = Tensor::cat(&[&y, &sb], 1)?;
        }
        let d = x; // [T, 640]
        let dur = linear(&self.p_lstm.fwd(&d)?, &self.dur_proj.0, &self.dur_proj.1)?;
        let dur = candle_nn::ops::sigmoid(&dur)?.sum(1)?.to_vec1::<f32>()?;
        let frames: Vec<u32> = dur.iter().map(|v| ((v / speed).round() as i64).max(1) as u32).collect();
        let f: usize = frames.iter().map(|v| *v as usize).sum();
        let mut idx = Vec::with_capacity(f);
        for (i, k) in frames.iter().enumerate() {
            idx.extend(std::iter::repeat(i as u32).take(*k as usize));
        }
        let idx = Tensor::from_slice(&idx, f, &self.dev)?;
        let en = d.index_select(&idx, 0)?; // [F, 640]
        // F0 and energy
        let sh = self.shared.fwd(&en)?.t()?.unsqueeze(0)?.contiguous()?; // [1, 512, F]
        let (mut f0, mut nn) = (sh.clone(), sh);
        for b in &self.f0 {
            f0 = b.fwd(&f0, &s)?;
        }
        for b in &self.n {
            nn = b.fwd(&nn, &s)?;
        }
        let f0 = self.f0_proj.fwd(&f0)?; // [1, 1, 2F]
        let nn = self.n_proj.fwd(&nn)?;
        // the text encoder
        let idt = Tensor::from_slice(&ids, t, &self.dev)?;
        let mut te = self.t_embed.index_select(&idt, 0)?.t()?.unsqueeze(0)?.contiguous()?; // [1, 512, T]
        for (c, g, bb) in &self.t_cnn {
            let y = c.fwd(&te)?.squeeze(0)?.t()?;
            te = lrelu(&ln(&y, Some((g, bb)), 1e-5)?, 0.2)?.t()?.unsqueeze(0)?.contiguous()?;
        }
        let te = self.t_lstm.fwd(&te.squeeze(0)?.t()?.contiguous()?)?; // [T, 512]
        let asr = te.index_select(&idx, 0)?.t()?.unsqueeze(0)?.contiguous()?; // [1, 512, F]
        // the decoder
        let f0d = self.d_f0.fwd(&f0)?;
        let nd = self.d_n.fwd(&nn)?;
        let mut x = self.d_encode.fwd(&Tensor::cat(&[&asr, &f0d, &nd], 1)?, &s_dec)?;
        let asr_res = self.d_asr.fwd(&asr)?;
        for b in &self.d_decode {
            x = b.fwd(&Tensor::cat(&[&x, &asr_res, &f0d, &nd], 1)?, &s_dec)?;
        }
        dump("f0", &f0.flatten_all()?.to_vec1::<f32>()?);
        dump("gen_x", &x.flatten_all()?.to_vec1::<f32>()?);
        let audio = self.generate(&x, &s_dec, &f0.flatten_all()?.to_vec1::<f32>()?, noise)?;
        Ok((audio, frames))
    }

    fn generate(&self, x: &Tensor, s: &Tensor, f0: &[f32], noise: Noise) -> Result<Vec<f32>> {
        let g = &self.gen;
        // the harmonic source: F0 up to the sample rate, nine harmonics, their phases integrated at the frame rate
        let up = 300usize;
        let l = f0.len() * up;
        let mut rng = match noise { Noise::Seed(sd) => Some(crate::omnivoice::Rng::new(sd)), Noise::Off => None };
        // in f32 as PyTorch computes it (its CPU cumsum accumulates in f64), so the phases match the reference's
        let mut sines = vec![vec![0f32; l]; 9];
        let two_pi = std::f32::consts::PI;
        for h in 0..9 {
            let mut rad: Vec<f32> = (0..l).map(|i| ((f0[i / up] * (h + 1) as f32) / RATE as f32).rem_euclid(1.0)).collect();
            if h > 0 {
                if let Some(r) = rng.as_mut() {
                    rad[0] += r.next_f32();
                }
            }
            let down = interp_linear(&rad, 1.0 / up as f64);
            let mut acc = 0f64;
            let phase: Vec<f32> = down.iter().map(|v| { acc += *v as f64; ((acc as f32) * 2.0 * two_pi) * up as f32 }).collect();
            let ph = interp_linear(&phase, up as f64);
            for i in 0..l.min(ph.len()) {
                sines[h][i] = ph[i].sin() * 0.1;
            }
        }
        let mut har = vec![0f32; l];
        let bias = g.lin.1.to_vec1::<f32>()?[0];
        let w = g.lin.0.flatten_all()?.to_vec1::<f32>()?;
        for i in 0..l {
            let uv = if f0[i / up] > 10.0 { 1.0 } else { 0.0 };
            let mut acc = bias;
            for h in 0..9 {
                let nz = match rng.as_mut() { Some(r) => gauss(r) * (uv * 0.003 + (1.0 - uv) * 0.1 / 3.0), None => 0.0 };
                acc += w[h] * (sines[h][i] * uv + nz);
            }
            har[i] = acc.tanh();
        }
        dump("har", &har);
        let (mag, ph) = stft(&har);
        let frames = mag[0].len();
        let mut hv: Vec<f32> = Vec::with_capacity(22 * frames);
        for row in mag.iter().chain(ph.iter()) {
            hv.extend_from_slice(row);
        }
        dump("har_spec", &hv);
        // the parity checks: the reference's own source spectrum, to compare the network alone (the phases of the
        // near-silent bins are numerical noise in any FFT, and the network is sensitive to them)
        if let Some(f) = std::env::var_os("KOKORO_HAR_SPEC") {
            let b = std::fs::read(f)?;
            let v: Vec<f32> = b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            if v.len() == hv.len() {
                hv = v;
            }
        }
        let har = Tensor::from_vec(hv, (1, 22, frames), &self.dev)?;
        let mut x = x.clone();
        for i in 0..2 {
            x = lrelu(&x, 0.1)?;
            let xs = g.noise_res[i].fwd(&g.noise_convs[i].fwd(&har)?, s)?;
            let (w, b, st, p) = &g.ups[i];
            x = x.conv_transpose1d(w, *p, 0, *st, 1, 1)?.broadcast_add(&b.reshape((1, (), 1))?)?;
            if i == 1 {
                // reflection pad of one sample on the left
                let first = x.narrow(2, 1, 1)?;
                x = Tensor::cat(&[&first, &x], 2)?;
            }
            dump(&format!("xs{i}"), &xs.flatten_all()?.to_vec1::<f32>()?);
            dump(&format!("up{i}"), &x.flatten_all()?.to_vec1::<f32>()?);
            x = (x + xs)?;
            let mut acc: Option<Tensor> = None;
            for j in 0..3 {
                let y = g.resblocks[i * 3 + j].fwd(&x, s)?;
                acc = Some(match acc { Some(a) => (a + y)?, None => y });
            }
            x = (acc.unwrap() / 3.0)?;
        }
        let x = g.post.fwd(&lrelu(&x, 0.01)?)?.squeeze(0)?; // [22, frames]
        dump("post", &x.flatten_all()?.to_vec1::<f32>()?);
        let spec = x.narrow(0, 0, 11)?.exp()?.to_vec2::<f32>()?;
        let phase = x.narrow(0, 11, 11)?.sin()?.to_vec2::<f32>()?;
        Ok(istft(&spec, &phase))
    }
}

/// The parity checks' intermediate values (KOKORO_DUMP=<folder>), as little-endian f32 files.
fn dump(name: &str, v: &[f32]) {
    if let Some(d) = std::env::var_os("KOKORO_DUMP") {
        let b: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        let _ = std::fs::write(Path::new(&d).join(format!("{name}.f32")), b);
    }
}

fn e_ok(n: &str) -> bool {
    !n.is_empty() && n.len() <= 40 && n.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
}

/// A standard normal number (Box–Muller) from the seeded generator.
fn gauss(r: &mut crate::omnivoice::Rng) -> f32 {
    let u1 = r.next_f32().max(1e-7);
    let u2 = r.next_f32();
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos()
}

/// GELU, tanh form ("gelu_new", ALBERT's activation).
fn gelu_new(x: &Tensor) -> Result<Tensor> {
    Ok(x.gelu()?)
}

/// Where the model's files are: `AM2STRATA_KOKORO_DIR`, `$AM2STRATA_MODELS_DIR/kokoro`, or `models/kokoro` beside the
/// media engine's folder.
pub fn find_dir(media_home: Option<&Path>) -> Option<PathBuf> {
    let mut c: Vec<PathBuf> = Vec::new();
    if let Some(d) = std::env::var_os("AM2STRATA_KOKORO_DIR") {
        c.push(PathBuf::from(d));
    }
    if let Some(m) = std::env::var_os("AM2STRATA_MODELS_DIR") {
        c.push(PathBuf::from(m).join("kokoro"));
    }
    if let Some(h) = media_home {
        c.push(h.join("models").join("kokoro"));
        if let Some(p) = h.parent() {
            c.push(p.join("models").join("kokoro"));
        }
    }
    c.into_iter().find(|d| d.join("kokoro-v1_0.pth").is_file() && d.join("config.json").is_file() && d.join("voices").is_dir())
}

#[allow(dead_code)]
pub const FRAME_SAMPLES: usize = HOP;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stft_and_istft_round_trip() {
        let x: Vec<f32> = (0..2000).map(|i| (i as f32 * 0.07).sin() * 0.5 + (i as f32 * 0.31).cos() * 0.2).collect();
        let (m, p) = stft(&x);
        assert_eq!(m[0].len(), 2000 / 5 + 1);
        let y = istft(&m, &p);
        assert_eq!(y.len(), 2000);
        let err = x.iter().zip(&y).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(err < 1e-4, "{err}");
    }

    #[test]
    fn linear_interpolation_matches_torch() {
        // torch: F.interpolate([0, 1, 2, 3], scale_factor=2, mode="linear") = [0, .25, .75, 1.25, 1.75, 2.25, 2.75, 3]
        assert_eq!(interp_linear(&[0.0, 1.0, 2.0, 3.0], 2.0), vec![0.0, 0.25, 0.75, 1.25, 1.75, 2.25, 2.75, 3.0]);
        // down by 2: [0.5, 2.5]
        assert_eq!(interp_linear(&[0.0, 1.0, 2.0, 3.0], 0.5), vec![0.5, 2.5]);
    }
}
