//! Maya 2 Native (maya-research/maya2-native) in Rust: Indic and English text to speech in a cloned voice, a stored
//! speaker or one of its twenty trained named voices. Weights and code are Apache-2.0, so Prastara offers it for
//! commercial (monetised) work. Its codec is Kyutai's Mimi (CC-BY-4.0, attribution in NOTICE and Credits) and its speaker
//! encoder SpeechBrain's ECAPA-TDNN (Apache-2.0, ecapa.rs).
//!
//! Ported from the Apache-2.0 reference code (github.com/MayaResearch/maya2-native, commit c6b3768: tts/model/
//! tts_model_v2.py, depth_v2.py, audio_io.py, anchors.py, tts/data/packing_v2.py, scripts/s2_serve_controls.py,
//! maya3/prompt.py, maya3/engine.py and maya3/guards.py).
//!
//! How it speaks: a Qwen3-1.7B backbone reads, causally, `<|lang:xx|>` + the reference clip's transcript + `<|audio|>`,
//! the clip's Mimi frames (each the RMS-normed sum of its 32 codebooks' embeddings) and an end-of-audio vector, then the
//! target text and `<|audio|>`. A speaker anchor (a small MLP of the clip's ECAPA embedding) is added at every
//! `<|audio|>`. At each 80 ms step the backbone's codebook-0 head picks the first code (or ends the speech); a depth
//! decoder of eleven 4-layer weight groups then picks codebooks 1..31, with a cross-attention to the speaker memory.
//! The frame's 32 codes go back into the backbone, and the codes are decoded by Mimi at 24 kHz.
//!
//! The arithmetic: weights stay bf16 in memory (about 5 GB) and every product is computed in f32 (custom kernels for a
//! few rows at a time, candle's gemm for prompts). The audio input path rounds to bf16 as the bf16 reference does.

use anyhow::{anyhow, bail, Context, Result};
use candle_core::{DType, Device, Tensor};
use rayon::prelude::*;
use std::path::{Path, PathBuf};

pub const RATE: u32 = 24000;
pub const FPS: f64 = 12.5;
/// The languages it was trained on (maya3_config.json); Assamese has no trained native voice.
pub const LANGUAGES: &[&str] = &["as", "bn", "en", "gu", "hi", "kn", "ml", "mr", "or", "pa", "ta", "te"];
const NQ: usize = 32;
const NC: usize = 2048;
pub const AEOS: usize = 2048;
// the backbone (Qwen3-1.7B shape)
const HID: usize = 2048;
const LAYERS: usize = 28;
const HEADS: usize = 16;
const KVH: usize = 8;
const HD: usize = 128;
const FF: usize = 6144;
const EPS: f32 = 1e-6;
const THETA: f32 = 1_000_000.0;
// the depth decoder
const DD: usize = 1024;
const DHEADS: usize = 16;
const DHD: usize = 64;
const DLAYERS: usize = 4;
const GROUPS: usize = 11;
const RANK: usize = 128;
const LN_EPS: f32 = 1e-5;

/// The depth weight group of a level: levels 1-8 have their own, 9-16, 17-24 and 25-31 share one each.
pub fn group_of(level: usize) -> usize {
    match level {
        1..=8 => level - 1,
        9..=16 => 8,
        17..=24 => 9,
        _ => 10,
    }
}

// ================================================================================================= kernels

/// f32 arithmetic over bf16 weights.
pub mod kern {
    use rayon::prelude::*;

    /// A weight matrix `[n][k]` (y = x·Wᵀ), kept as bf16 bits.
    pub struct Mat {
        pub w: Vec<u16>,
        pub n: usize,
        pub k: usize,
    }

    #[inline(always)]
    pub fn bf(x: u16) -> f32 {
        f32::from_bits((x as u32) << 16)
    }

    /// Rounded to the nearest bf16 (ties to even), as torch rounds.
    pub fn round_bf16(x: f32) -> f32 {
        half::bf16::from_f32(x).to_f32()
    }

    #[inline(always)]
    fn dot_bf_body(x: &[f32], w: &[u16]) -> f32 {
        let mut acc = [0f32; 16];
        let xc = x.chunks_exact(16);
        let wc = w.chunks_exact(16);
        let (xr, wr) = (xc.remainder(), wc.remainder());
        for (a, b) in xc.zip(wc) {
            for j in 0..16 {
                acc[j] += a[j] * bf(b[j]);
            }
        }
        let mut s = 0f32;
        for a in acc {
            s += a;
        }
        for (a, b) in xr.iter().zip(wr) {
            s += a * bf(*b);
        }
        s
    }

    #[inline(always)]
    fn dot_f_body(x: &[f32], w: &[f32]) -> f32 {
        let mut acc = [0f32; 16];
        let xc = x.chunks_exact(16);
        let wc = w.chunks_exact(16);
        let (xr, wr) = (xc.remainder(), wc.remainder());
        for (a, b) in xc.zip(wc) {
            for j in 0..16 {
                acc[j] += a[j] * b[j];
            }
        }
        let mut s = 0f32;
        for a in acc {
            s += a;
        }
        for (a, b) in xr.iter().zip(wr) {
            s += a * b;
        }
        s
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn dot_bf_avx2(x: &[f32], w: &[u16]) -> f32 {
        dot_bf_body(x, w)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn dot_f_avx2(x: &[f32], w: &[f32]) -> f32 {
        dot_f_body(x, w)
    }

    fn avx2() -> bool {
        #[cfg(target_arch = "x86_64")]
        {
            std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    }

    pub fn dot_bf(x: &[f32], w: &[u16]) -> f32 {
        #[cfg(target_arch = "x86_64")]
        if avx2() {
            return unsafe { dot_bf_avx2(x, w) };
        }
        dot_bf_body(x, w)
    }

    pub fn dot(x: &[f32], w: &[f32]) -> f32 {
        #[cfg(target_arch = "x86_64")]
        if avx2() {
            return unsafe { dot_f_avx2(x, w) };
        }
        dot_f_body(x, w)
    }

    /// `out[r][n] = x[r][k] · W[n][k]`: a few rows with the bf16 kernels, many through candle's gemm on a widened copy.
    pub fn mm(x: &[f32], rows: usize, m: &Mat) -> Vec<f32> {
        let (n, k) = (m.n, m.k);
        debug_assert_eq!(x.len(), rows * k);
        if rows > 12 {
            return mm_gemm(x, rows, m);
        }
        const B: usize = 32;
        let blocks: Vec<Vec<f32>> = (0..n.div_ceil(B)).into_par_iter().map(|bi| {
            let (j0, j1) = (bi * B, ((bi + 1) * B).min(n));
            let w = j1 - j0;
            let mut o = vec![0f32; rows * w];
            if rows == 1 {
                for j in j0..j1 {
                    o[j - j0] = dot_bf(x, &m.w[j * k..(j + 1) * k]);
                }
            } else {
                let mut buf = vec![0f32; k];
                for j in j0..j1 {
                    for (d, s) in buf.iter_mut().zip(&m.w[j * k..(j + 1) * k]) {
                        *d = bf(*s);
                    }
                    for r in 0..rows {
                        o[r * w + j - j0] = dot(&x[r * k..(r + 1) * k], &buf);
                    }
                }
            }
            o
        }).collect();
        let mut out = vec![0f32; rows * n];
        for (bi, o) in blocks.iter().enumerate() {
            let j0 = bi * B;
            let w = o.len() / rows;
            for r in 0..rows {
                out[r * n + j0..r * n + j0 + w].copy_from_slice(&o[r * w..(r + 1) * w]);
            }
        }
        out
    }

    fn mm_gemm(x: &[f32], rows: usize, m: &Mat) -> Vec<f32> {
        let (n, k) = (m.n, m.k);
        let mut wf = vec![0f32; n * k];
        wf.par_chunks_mut(k).zip(m.w.par_chunks(k)).for_each(|(d, s)| {
            for (a, b) in d.iter_mut().zip(s) {
                *a = bf(*b);
            }
        });
        let dev = candle_core::Device::Cpu;
        let r = (|| -> candle_core::Result<Vec<f32>> {
            let xt = candle_core::Tensor::from_slice(x, (rows, k), &dev)?;
            let wt = candle_core::Tensor::from_vec(wf, (n, k), &dev)?;
            xt.matmul(&wt.t()?)?.flatten_all()?.to_vec1::<f32>()
        })();
        r.expect("matmul")
    }

    /// RMSNorm of each row (f32, Qwen3's form).
    pub fn rms_rows(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
        let k = w.len();
        let mut out = vec![0f32; x.len()];
        for (o, r) in out.chunks_mut(k).zip(x.chunks(k)) {
            let v = r.iter().map(|a| a * a).sum::<f32>() / k as f32;
            let s = 1.0 / (v + eps).sqrt();
            for i in 0..k {
                o[i] = w[i] * (r[i] * s);
            }
        }
        out
    }

    /// LayerNorm of each row.
    pub fn ln_rows(x: &[f32], w: &[f32], b: &[f32], eps: f32) -> Vec<f32> {
        let k = w.len();
        let mut out = vec![0f32; x.len()];
        for (o, r) in out.chunks_mut(k).zip(x.chunks(k)) {
            let mean = r.iter().sum::<f32>() / k as f32;
            let var = r.iter().map(|a| (a - mean) * (a - mean)).sum::<f32>() / k as f32;
            let s = 1.0 / (var + eps).sqrt();
            for i in 0..k {
                o[i] = (r[i] - mean) * s * w[i] + b[i];
            }
        }
        out
    }

    pub fn gelu(x: f32) -> f32 {
        0.5 * x * (1.0 + candle_core::cpu::erf::erf_f32(x / std::f32::consts::SQRT_2))
    }

    pub fn silu(x: f32) -> f32 {
        x / (1.0 + (-x).exp())
    }

    pub fn add(a: &mut [f32], b: &[f32]) {
        for (x, y) in a.iter_mut().zip(b) {
            *x += y;
        }
    }

    pub fn softmax(x: &mut [f32]) {
        let m = x.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mut s = 0f32;
        for v in x.iter_mut() {
            *v = (*v - m).exp();
            s += *v;
        }
        for v in x.iter_mut() {
            *v /= s;
        }
    }
}

use kern::Mat;

// ================================================================================================= weights

struct Weights {
    tensors: Vec<(PathBuf, Vec<String>)>,
}

impl Weights {
    fn open(dir: &Path) -> Result<Weights> {
        let mut files: Vec<PathBuf> = std::fs::read_dir(dir)?.filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|e| e == "safetensors")).collect();
        files.sort();
        if files.is_empty() {
            bail!("no safetensors in {}", dir.display());
        }
        let mut tensors = Vec::new();
        for f in files {
            let t = unsafe { candle_core::safetensors::MmapedSafetensors::new(&f)? };
            let names = t.tensors().into_iter().map(|(n, _)| n).collect();
            tensors.push((f, names));
        }
        Ok(Weights { tensors })
    }

    fn get(&self, name: &str) -> Result<Tensor> {
        for (f, names) in &self.tensors {
            for n in names {
                if n == name || n.strip_prefix("model.") == Some(name) {
                    let t = unsafe { candle_core::safetensors::MmapedSafetensors::new(f)? };
                    return Ok(t.load(n, &Device::Cpu)?);
                }
            }
        }
        bail!("Maya 2 weight {name} is missing")
    }

    fn bits(&self, name: &str) -> Result<(Vec<u16>, Vec<usize>)> {
        let t = self.get(name)?;
        let dims = t.dims().to_vec();
        let t = if t.dtype() == DType::BF16 { t } else { t.to_dtype(DType::BF16)? };
        let v: Vec<half::bf16> = t.flatten_all()?.to_vec1()?;
        Ok((v.into_iter().map(|b| b.to_bits()).collect(), dims))
    }

    fn mat(&self, name: &str) -> Result<Mat> {
        let (w, d) = self.bits(name).with_context(|| name.to_string())?;
        if d.len() != 2 {
            bail!("{name}: expected a matrix, found {d:?}");
        }
        Ok(Mat { w, n: d[0], k: d[1] })
    }

    /// Several matrices with the same width stacked by rows (q|k|v, gate|up).
    fn stack(&self, names: &[String]) -> Result<Mat> {
        let mut w = Vec::new();
        let (mut n, mut k) = (0, 0);
        for nm in names {
            let m = self.mat(nm)?;
            k = m.k;
            n += m.n;
            w.extend(m.w);
        }
        Ok(Mat { w, n, k })
    }

    fn vec(&self, name: &str) -> Result<Vec<f32>> {
        Ok(self.get(name)?.to_dtype(DType::F32)?.flatten_all()?.to_vec1()?)
    }
}

// ================================================================================================= backbone

struct BLayer {
    ln1: Vec<f32>,
    qkv: Mat,
    qn: Vec<f32>,
    kn: Vec<f32>,
    o: Mat,
    ln2: Vec<f32>,
    gu: Mat,
    down: Mat,
}

/// The backbone's key/value cache: per layer, `[position][kv head][128]`.
#[derive(Clone, Default)]
pub struct Cache {
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    pub len: usize,
}

impl Cache {
    pub fn new() -> Cache {
        Cache { k: vec![Vec::new(); LAYERS], v: vec![Vec::new(); LAYERS], len: 0 }
    }
}

struct Backbone {
    embed: Vec<u16>,
    layers: Vec<BLayer>,
    norm: Vec<f32>,
    cb0: Mat,
    inv_freq: Vec<f32>,
}

impl Backbone {
    fn load(w: &Weights) -> Result<Backbone> {
        let mut layers = Vec::with_capacity(LAYERS);
        for i in 0..LAYERS {
            let p = format!("backbone.lm.model.layers.{i}");
            layers.push(BLayer {
                ln1: w.vec(&format!("{p}.input_layernorm.weight"))?,
                qkv: w.stack(&[format!("{p}.self_attn.q_proj.weight"), format!("{p}.self_attn.k_proj.weight"),
                               format!("{p}.self_attn.v_proj.weight")])?,
                qn: w.vec(&format!("{p}.self_attn.q_norm.weight"))?,
                kn: w.vec(&format!("{p}.self_attn.k_norm.weight"))?,
                o: w.mat(&format!("{p}.self_attn.o_proj.weight"))?,
                ln2: w.vec(&format!("{p}.post_attention_layernorm.weight"))?,
                gu: w.stack(&[format!("{p}.mlp.gate_proj.weight"), format!("{p}.mlp.up_proj.weight")])?,
                down: w.mat(&format!("{p}.mlp.down_proj.weight"))?,
            });
        }
        // torch: 1 / theta ** (arange(0, 128, 2) / 128) in f32
        let inv_freq = (0..HD / 2).map(|i| 1.0 / THETA.powf((2 * i) as f32 / HD as f32)).collect();
        Ok(Backbone { embed: w.bits("backbone.lm.model.embed_tokens.weight")?.0, layers, norm: w.vec("backbone.lm.model.norm.weight")?,
                      cb0: w.mat("backbone.cb0_head.weight")?, inv_freq })
    }

    fn embed_token(&self, id: u32) -> Vec<f32> {
        let r = &self.embed[id as usize * HID..(id as usize + 1) * HID];
        r.iter().map(|b| kern::bf(*b)).collect()
    }

    /// `x: [t][2048]` at positions `cache.len..`: the last position's normed hidden state.
    fn forward(&self, x: Vec<f32>, cache: &mut Cache) -> Vec<f32> {
        self.forward_n(x, cache, LAYERS)
    }

    /// The first `n` layers (n < 28: the raw residual stream of the last position, for the parity checks).
    fn forward_n(&self, mut x: Vec<f32>, cache: &mut Cache, n: usize) -> Vec<f32> {
        let t = x.len() / HID;
        let p0 = cache.len;
        let half = HD / 2;
        // cos/sin per new position: [t][64]
        let mut cos = vec![0f32; t * half];
        let mut sin = vec![0f32; t * half];
        for i in 0..t {
            for j in 0..half {
                let a = (p0 + i) as f32 * self.inv_freq[j];
                cos[i * half + j] = a.cos();
                sin[i * half + j] = a.sin();
            }
        }
        let rope = |v: &mut [f32], i: usize| {
            for j in 0..half {
                let (c, s) = (cos[i * half + j], sin[i * half + j]);
                let (a, b) = (v[j], v[j + half]);
                v[j] = a * c - b * s;
                v[j + half] = b * c + a * s;
            }
        };
        let head_rms = |v: &mut [f32], w: &[f32]| {
            let m = v.iter().map(|a| a * a).sum::<f32>() / HD as f32;
            let s = 1.0 / (m + EPS).sqrt();
            for (a, g) in v.iter_mut().zip(w) {
                *a = g * (*a * s);
            }
        };
        let scale = 1.0 / (HD as f32).sqrt();
        for (li, ly) in self.layers.iter().enumerate().take(n) {
            let h = kern::rms_rows(&x, &ly.ln1, EPS);
            let qkv = kern::mm(&h, t, &ly.qkv);
            let w = ly.qkv.n; // 4096
            let mut q = vec![0f32; t * HEADS * HD];
            for i in 0..t {
                for hh in 0..HEADS {
                    let d = &mut q[(i * HEADS + hh) * HD..(i * HEADS + hh + 1) * HD];
                    d.copy_from_slice(&qkv[i * w + hh * HD..i * w + (hh + 1) * HD]);
                    head_rms(d, &ly.qn);
                    rope(d, i);
                }
                for hh in 0..KVH {
                    let mut kk = qkv[i * w + HEADS * HD + hh * HD..i * w + HEADS * HD + (hh + 1) * HD].to_vec();
                    head_rms(&mut kk, &ly.kn);
                    rope(&mut kk, i);
                    cache.k[li].extend_from_slice(&kk);
                    cache.v[li].extend_from_slice(&qkv[i * w + (HEADS + KVH) * HD + hh * HD..i * w + (HEADS + KVH) * HD + (hh + 1) * HD]);
                }
            }
            let (kc, vc) = (&cache.k[li], &cache.v[li]);
            let att: Vec<Vec<f32>> = (0..t * HEADS).into_par_iter().map(|ih| {
                let (i, hh) = (ih / HEADS, ih % HEADS);
                let kv = hh / (HEADS / KVH);
                let qv = &q[ih * HD..(ih + 1) * HD];
                let n = p0 + i + 1;
                let mut s: Vec<f32> = (0..n).map(|j| kern::dot(qv, &kc[(j * KVH + kv) * HD..(j * KVH + kv + 1) * HD]) * scale).collect();
                kern::softmax(&mut s);
                let mut o = vec![0f32; HD];
                for (j, p) in s.iter().enumerate() {
                    let vv = &vc[(j * KVH + kv) * HD..(j * KVH + kv + 1) * HD];
                    for d in 0..HD {
                        o[d] += p * vv[d];
                    }
                }
                o
            }).collect();
            let att: Vec<f32> = att.concat();
            kern::add(&mut x, &kern::mm(&att, t, &ly.o));
            let h = kern::rms_rows(&x, &ly.ln2, EPS);
            let gu = kern::mm(&h, t, &ly.gu);
            let mut act = vec![0f32; t * FF];
            for i in 0..t {
                for j in 0..FF {
                    act[i * FF + j] = kern::silu(gu[i * 2 * FF + j]) * gu[i * 2 * FF + FF + j];
                }
            }
            kern::add(&mut x, &kern::mm(&act, t, &ly.down));
        }
        cache.len += t;
        if n < LAYERS {
            return x[(t - 1) * HID..].to_vec();
        }
        kern::rms_rows(&x[(t - 1) * HID..], &self.norm, EPS)
    }

    fn cb0_logits(&self, h: &[f32]) -> Vec<f32> {
        kern::mm(h, 1, &self.cb0)
    }
}

// ================================================================================================= audio input + anchor

struct AudioIn {
    table: Vec<u16>,
    aeos_in: Vec<f32>,
    norm: Vec<f32>,
}

impl AudioIn {
    /// nn.RMSNorm(eps=None) over a bf16 input, as torch computes it: f32 math (with f32's epsilon), the result
    /// rounded once to bf16.
    fn norm_bf16(&self, x: &[f32]) -> Vec<f32> {
        let m = x.iter().map(|a| a * a).sum::<f32>() / x.len() as f32;
        let s = 1.0 / (m + f32::EPSILON).sqrt();
        x.iter().zip(&self.norm).map(|(a, w)| kern::round_bf16(a * s * w)).collect()
    }

    /// One frame's input: the RMS-normed sum of its 32 codebooks' embeddings / √32 (in bf16, as served).
    fn frame(&self, codes: &[u32]) -> Vec<f32> {
        let mut s = vec![0f32; HID];
        for (l, c) in codes.iter().enumerate().take(NQ) {
            let r = &self.table[(l * NC + *c as usize) * HID..(l * NC + *c as usize + 1) * HID];
            for (a, b) in s.iter_mut().zip(r) {
                *a += kern::bf(*b);
            }
        }
        let sq = (NQ as f32).sqrt();
        let s: Vec<f32> = s.iter().map(|v| kern::round_bf16(kern::round_bf16(*v) / sq)).collect();
        self.norm_bf16(&s)
    }

    fn aeos(&self) -> Vec<f32> {
        self.norm_bf16(&self.aeos_in)
    }
}

struct Anchor {
    fc1: Mat,
    b1: Vec<f32>,
    fc2: Mat,
    b2: Vec<f32>,
    null_vec: Vec<f32>,
}

impl Anchor {
    /// The vector added at each `<|audio|>`: MLP(ECAPA), or MLP(the learned null) without a speaker.
    fn vector(&self, ecapa: Option<&[f32]>) -> Vec<f32> {
        // the input is cast to the weights' dtype (bf16) before fc1, as in the bf16 model
        let x: Vec<f32> = ecapa.unwrap_or(&self.null_vec).iter().map(|v| kern::round_bf16(*v)).collect();
        let mut h = kern::mm(&x, 1, &self.fc1);
        for (a, b) in h.iter_mut().zip(&self.b1) {
            *a = kern::gelu(*a + b);
        }
        let mut o = kern::mm(&h, 1, &self.fc2);
        kern::add(&mut o, &self.b2);
        o
    }
}

// ================================================================================================= depth decoder

struct DLayer {
    n1w: Vec<f32>,
    n1b: Vec<f32>,
    qkv: Mat,
    o: Mat,
    n2w: Vec<f32>,
    n2b: Vec<f32>,
    f1: Mat,
    f2: Mat,
}

struct Depth {
    in_proj: Mat,
    code_lo: Vec<u16>,
    code_up: Mat,
    level_emb: Vec<f32>,
    groups: Vec<Vec<DLayer>>,
    cross_v: Vec<Mat>,
    cross_o: Vec<Mat>,
    norm_w: Vec<f32>,
    norm_b: Vec<f32>,
    heads: Vec<Mat>,
    spk_proj: Mat,
    null_mem: Vec<f32>,
}

impl Depth {
    fn load(w: &Weights) -> Result<Depth> {
        let mut groups = Vec::with_capacity(GROUPS);
        for g in 0..GROUPS {
            let mut ls = Vec::with_capacity(DLAYERS);
            for l in 0..DLAYERS {
                let p = format!("depth.groups.{g}.{l}");
                ls.push(DLayer { n1w: w.vec(&format!("{p}.n1.weight"))?, n1b: w.vec(&format!("{p}.n1.bias"))?, qkv: w.mat(&format!("{p}.qkv.weight"))?,
                                 o: w.mat(&format!("{p}.o.weight"))?, n2w: w.vec(&format!("{p}.n2.weight"))?, n2b: w.vec(&format!("{p}.n2.bias"))?,
                                 f1: w.mat(&format!("{p}.f1.weight"))?, f2: w.mat(&format!("{p}.f2.weight"))? });
            }
            groups.push(ls);
        }
        let mut cross_v = Vec::new();
        let mut cross_o = Vec::new();
        for l in 0..DLAYERS {
            // kv is [2048][1024]: the keys are the first 1024 rows, the values the last
            let kv = w.mat(&format!("depth.cross.{l}.kv.weight"))?;
            cross_v.push(Mat { w: kv.w[DD * DD..].to_vec(), n: DD, k: DD });
            cross_o.push(w.mat(&format!("depth.cross.{l}.o.weight"))?);
        }
        let heads = (0..NQ - 1).map(|i| w.mat(&format!("depth.heads.{i}.weight"))).collect::<Result<Vec<_>>>()?;
        Ok(Depth { in_proj: w.mat("depth.in_proj.weight")?, code_lo: w.bits("depth.code_lo.weight")?.0, code_up: w.mat("depth.code_up.weight")?,
                   level_emb: w.vec("depth.level_emb.weight")?, groups, cross_v, cross_o, norm_w: w.vec("depth.norm.weight")?,
                   norm_b: w.vec("depth.norm.bias")?, heads, spk_proj: w.mat("depth.spk_proj_ecapa.weight")?, null_mem: w.vec("depth.null_mem")? })
    }

    /// The speaker memory: the projected ECAPA embedding, or the learned null token.
    fn memory(&self, ecapa: Option<&[f32]>) -> Vec<f32> {
        match ecapa {
            Some(e) => kern::mm(e, 1, &self.spk_proj),
            None => self.null_mem.clone(),
        }
    }

    /// The cross-attention's output per layer: with one memory token the softmax is exactly 1, so it is o(v(memory))
    /// whatever the query (the reference's fast path makes the same observation).
    fn cross_consts(&self, mem: &[f32]) -> Vec<Vec<f32>> {
        (0..DLAYERS).map(|l| kern::mm(&kern::mm(mem, 1, &self.cross_v[l]), 1, &self.cross_o[l])).collect()
    }

    /// Prefix position k+1: the code of codebook k embedded (rank-128 factorised) plus its level embedding.
    fn code_embed(&self, slot: usize, code: usize) -> Vec<f32> {
        let r = (slot * NC + code) * RANK;
        let lo: Vec<f32> = self.code_lo[r..r + RANK].iter().map(|b| kern::bf(*b)).collect();
        let mut e = kern::mm(&lo, 1, &self.code_up);
        kern::add(&mut e, &self.level_emb[(slot + 1) * DD..(slot + 2) * DD]);
        e
    }

    /// One frame's codes 1..31 after `cb0`: `pick(level, logits)` chooses each code. Within a shared group the trunk's
    /// keys and values are kept, so each later level adds one position.
    fn frame(&self, h: &[f32], cb0: usize, cross: &[Vec<f32>], pick: &mut dyn FnMut(usize, &[f32]) -> usize) -> Vec<u32> {
        let mut prefix = vec![0f32; NQ * DD];
        let p0 = kern::mm(h, 1, &self.in_proj);
        for i in 0..DD {
            prefix[i] = p0[i] + self.level_emb[i];
        }
        prefix[DD..2 * DD].copy_from_slice(&self.code_embed(0, cb0));
        let mut kc = vec![vec![0f32; NQ * DD]; DLAYERS];
        let mut vc = vec![vec![0f32; NQ * DD]; DLAYERS];
        let mut codes = vec![cb0 as u32];
        let mut prev: Option<usize> = None;
        let scale = 1.0 / (DHD as f32).sqrt();
        for level in 1..NQ {
            let g = group_of(level);
            let n = level + 1;
            let inc = prev == Some(g);
            let start = if inc { level } else { 0 };
            let mut x = prefix[start * DD..n * DD].to_vec();
            for (li, ly) in self.groups[g].iter().enumerate() {
                let t = x.len() / DD;
                let y = kern::ln_rows(&x, &ly.n1w, &ly.n1b, LN_EPS);
                let qkv = kern::mm(&y, t, &ly.qkv);
                for r in 0..t {
                    let pos = start + r;
                    kc[li][pos * DD..(pos + 1) * DD].copy_from_slice(&qkv[r * 3 * DD + DD..r * 3 * DD + 2 * DD]);
                    vc[li][pos * DD..(pos + 1) * DD].copy_from_slice(&qkv[r * 3 * DD + 2 * DD..r * 3 * DD + 3 * DD]);
                }
                // the last layer of a full pass only needs its final position
                let first_row = if !inc && li == DLAYERS - 1 { t - 1 } else { 0 };
                let rows = t - first_row;
                let mut att = vec![0f32; rows * DD];
                for r in first_row..t {
                    let pos = start + r;
                    for hh in 0..DHEADS {
                        let qv = &qkv[r * 3 * DD + hh * DHD..r * 3 * DD + (hh + 1) * DHD];
                        let mut s: Vec<f32> = (0..=pos).map(|j| kern::dot(qv, &kc[li][j * DD + hh * DHD..j * DD + (hh + 1) * DHD]) * scale).collect();
                        kern::softmax(&mut s);
                        let o = &mut att[(r - first_row) * DD + hh * DHD..(r - first_row) * DD + (hh + 1) * DHD];
                        for (j, p) in s.iter().enumerate() {
                            let vv = &vc[li][j * DD + hh * DHD..j * DD + (hh + 1) * DHD];
                            for d in 0..DHD {
                                o[d] += p * vv[d];
                            }
                        }
                    }
                }
                if first_row > 0 {
                    x = x[first_row * DD..].to_vec();
                }
                kern::add(&mut x, &kern::mm(&att, rows, &ly.o));
                let y2 = kern::ln_rows(&x, &ly.n2w, &ly.n2b, LN_EPS);
                let mut f = kern::mm(&y2, rows, &ly.f1);
                f.iter_mut().for_each(|v| *v = kern::gelu(*v));
                kern::add(&mut x, &kern::mm(&f, rows, &ly.f2));
                for r in 0..rows {
                    kern::add(&mut x[r * DD..(r + 1) * DD], &cross[li]);
                }
            }
            let last = &x[x.len() - DD..];
            let y = kern::ln_rows(last, &self.norm_w, &self.norm_b, LN_EPS);
            let logits = kern::mm(&y, 1, &self.heads[level - 1]);
            let code = pick(level, &logits);
            codes.push(code as u32);
            if n < NQ {
                prefix[n * DD..(n + 1) * DD].copy_from_slice(&self.code_embed(level, code));
            }
            prev = Some(g);
        }
        codes
    }
}

// ================================================================================================= sampling

/// Decoding settings (the serving engine's defaults).
#[derive(Clone, Debug)]
pub struct Settings {
    /// argmax everywhere (the parity checks)
    pub greedy: bool,
    pub seed: u64,
    pub temp: f32,
    pub top_k: usize,
    pub cb0_temp: f32,
    pub cb0_top_k: usize,
    pub cb0_top_p: f32,
    /// presence penalty on the codebook-0 logits of codes seen in the last `cb0_rep_win` frames
    pub cb0_rep: f32,
    pub cb0_rep_win: usize,
    /// the stop rule: after the minimum length, p(end) >= tau, the cumulative hazard >= hazard, or end as the argmax
    pub tau: f32,
    pub hazard: f32,
    /// the duration cap and the loop guard
    pub guards: bool,
    pub chunk_s: f64,
    pub gap_s: f64,
    pub hard_cap: usize,
    /// a fixed number of frames (parity): no stop rule, no cap
    pub frames: Option<usize>,
}

impl Default for Settings {
    fn default() -> Self {
        Settings { greedy: false, seed: 20261024, temp: 0.7, top_k: 64, cb0_temp: 0.9, cb0_top_k: 64, cb0_top_p: 1.0, cb0_rep: 0.8,
                   cb0_rep_win: 12, tau: 0.35, hazard: 0.6, guards: true, chunk_s: 20.0, gap_s: 0.15, hard_cap: 1500, frames: None }
    }
}

/// SplitMix64.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng(seed ^ 0x9E37_79B9_7F4A_7C15)
    }
    pub fn next_f64(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        (z >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// Softmax over the top-k logits divided by `temp` (others zero).
fn top_k_probs(logits: &[f32], temp: f32, k: usize) -> Vec<f32> {
    let mut l: Vec<f32> = logits.iter().map(|v| v / temp.max(1e-6)).collect();
    if k > 0 && k < l.len() {
        let mut s = l.clone();
        s.select_nth_unstable_by(k - 1, |a, b| b.total_cmp(a));
        let kth = s[k - 1];
        l.iter_mut().for_each(|v| if *v < kth { *v = f32::NEG_INFINITY });
    }
    kern::softmax(&mut l);
    l
}

fn argmax(x: &[f32]) -> usize {
    let mut b = 0;
    for i in 1..x.len() {
        if x[i] > x[b] {
            b = i;
        }
    }
    b
}

fn draw(p: &[f32], rng: &mut Rng) -> usize {
    let s: f64 = p.iter().map(|v| *v as f64).sum();
    let mut u = rng.next_f64() * s;
    for (i, v) in p.iter().enumerate() {
        u -= *v as f64;
        if u <= 0.0 && *v > 0.0 {
            return i;
        }
    }
    argmax(p)
}

// ================================================================================================= text

/// The per-language text -> frames prior (frames = a + b·chars; the p99 residual) and the duration prior's coefficients
/// (seconds = c0 + c1·Indic letters + c2·Latin letters + c3·pauses + c4·digits), from configs/text_frames_prior.json and
/// maya3/assets/duration_prior.json.
const PRIORS: &[(&str, f64, f64, f64, [f64; 5])] = &[
    ("as", -1.36, 0.7786, 91.6, [0.0, 0.07962, 0.17764, 0.53121, 0.62254]),
    ("bn", 3.16, 0.7887, 76.2, [0.71369, 0.06604, 0.04537, 0.49869, 0.23288]),
    ("en", 0.6, 0.7416, 75.0, [2.87006, 0.01, 0.04601, 0.40336, 0.06541]),
    ("gu", 1.74, 0.8834, 83.1, [0.54378, 0.07044, 0.01, 0.50786, 0.24873]),
    ("hi", 5.65, 0.7644, 79.8, [2.44169, 0.05329, 0.02187, 0.43341, 0.37052]),
    ("kn", 1.91, 0.7675, 69.5, [1.71201, 0.06651, 0.01, 0.45228, 0.5053]),
    ("ml", 1.25, 0.6788, 105.6, [0.92428, 0.05706, 0.11842, 0.52651, 0.41106]),
    ("mr", 1.12, 0.8235, 60.1, [1.44052, 0.0719, 0.03206, 0.30526, 0.28705]),
    ("or", 1.06, 0.7936, 68.4, [0.0, 0.08134, 0.12578, 0.43209, 0.23588]),
    ("pa", 1.86, 0.8079, 73.5, [0.57673, 0.07431, 0.01, 0.39355, 0.37283]),
    ("ta", 2.24, 0.6425, 70.8, [2.05273, 0.05244, 0.01, 0.47524, 0.45486]),
    ("te", 1.2, 0.7927, 89.6, [0.45026, 0.07269, 0.0576, 0.46093, 0.39692]),
];

/// Expected frames for `nchar` characters and the p99 residual (scripts/s2_serve_controls.expected_frames).
pub fn expected_frames(lang: &str, nchar: usize) -> (f64, f64) {
    match PRIORS.iter().find(|p| p.0 == lang) {
        Some(p) => (p.1 + p.2 * nchar as f64, p.3),
        None => (2.0 + 0.72 * nchar as f64, 90.0),
    }
}

/// The duration prior's expected seconds (maya3/guards.DurationPrior).
pub fn expected_seconds(text: &str, lang: &str) -> f64 {
    let coef = match PRIORS.iter().find(|p| p.0 == lang) {
        Some(p) => p.4,
        None => {
            let mut m = [0f64; 5];
            for p in PRIORS {
                for i in 0..5 {
                    m[i] += p.4[i] / PRIORS.len() as f64;
                }
            }
            m
        }
    };
    let letters = text.chars().filter(|c| is_alpha_py(*c) || (0x900..=0xDFF).contains(&(*c as u32))).count() as f64;
    let latin = text.chars().filter(|c| c.is_ascii_alphabetic()).count() as f64;
    let pauses = text.chars().filter(|c| ",;:.!?।॥…-".contains(*c)).count() as f64;
    let digits = text.chars().filter(|c| c.is_numeric() && c.to_digit(10).is_some() || is_digit_py(*c)).count() as f64;
    let f = [1.0, letters - latin, latin, pauses, digits];
    (0..5).map(|i| f[i] * coef[i]).sum::<f64>().max(0.35)
}

fn is_alpha_py(c: char) -> bool {
    // Python's str.isalpha: letters (L*), which excludes the combining vowel signs Rust's is_alphabetic accepts
    c.is_alphabetic() && !unicode_categories::UnicodeCategories::is_mark(c)
}

fn is_digit_py(c: char) -> bool {
    use unicode_categories::UnicodeCategories;
    c.is_number_decimal_digit()
}

/// The frame cap and the minimum length for one piece of text (maya3/engine.Engine._plan).
pub fn frame_limits(text: &str, lang: &str, s: &Settings) -> (usize, usize) {
    let n = text.chars().count();
    let (ef, er) = expected_frames(lang, n);
    let loose = (s.hard_cap as f64).min(2.0 * (ef + er) + 40.0) as usize;
    let mut cap = loose;
    if s.guards {
        let dur = ((2.2 * expected_seconds(text, lang) + 1.2) / 0.08) as usize;
        cap = cap.min(((ef * 0.5) as usize + 8).max(dur));
    }
    let minimum = 4usize.max((0.5 * ef) as usize);
    (cap.max(1), minimum)
}

const TERMINALS: &[char] = &['।', '.', '!', '?', ';', '॥'];

/// The text split at sentence ends into pieces of about `chunk_s` seconds, then at commas or spaces for a run-on
/// sentence (scripts/s2_serve_controls.split_text).
pub fn split_text(text: &str, lang: &str, chunk_s: f64) -> Vec<String> {
    let text = text.trim();
    if chunk_s <= 0.0 || text.is_empty() {
        return vec![text.to_string()];
    }
    let target = chunk_s * FPS;
    let frames = |s: &str| expected_frames(lang, s.chars().count()).0;
    // sentences keep their end punctuation; a split needs whitespace after the terminal
    let mut pieces: Vec<String> = Vec::new();
    let mut cur = String::new();
    let cs: Vec<char> = text.chars().collect();
    let mut i = 0;
    while i < cs.len() {
        cur.push(cs[i]);
        if TERMINALS.contains(&cs[i]) && i + 1 < cs.len() && cs[i + 1].is_whitespace() {
            while i + 1 < cs.len() && cs[i + 1].is_whitespace() {
                i += 1;
            }
            if !cur.trim().is_empty() {
                pieces.push(cur.trim().to_string());
            }
            cur.clear();
        }
        i += 1;
    }
    if !cur.trim().is_empty() {
        pieces.push(cur.trim().to_string());
    }
    let mut out: Vec<String> = Vec::new();
    let mut cur = String::new();
    for p in pieces {
        let cand = if cur.is_empty() { p.clone() } else { format!("{cur} {p}") };
        if !cur.is_empty() && frames(&cand) > target {
            out.push(std::mem::replace(&mut cur, p));
        } else {
            cur = cand;
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    let mut fin = Vec::new();
    for piece in out {
        if frames(&piece) <= target * 1.3 {
            fin.push(piece);
            continue;
        }
        // words: split after commas, or at spaces
        let words: Vec<&str> = piece.split_whitespace().collect();
        let mut cur = String::new();
        for w in words {
            let cand = if cur.is_empty() { w.to_string() } else { format!("{cur} {w}") };
            if !cur.is_empty() && frames(&cand) > target {
                fin.push(std::mem::replace(&mut cur, w.to_string()));
            } else {
                cur = cand;
            }
        }
        if !cur.is_empty() {
            fin.push(cur);
        }
    }
    fin
}

/// The loop guard's verdict on the codebook-0 history (maya3/guards.loop_detect_batch): a 32-frame stall or a period
/// of 2..16 frames repeating on at least 70% of the last 64.
pub fn loop_hit(hist: &[i64], frames: usize) -> Option<String> {
    let (stall, pw) = (32usize, 64usize);
    if frames < stall.max(12) || hist.len() < stall {
        return None;
    }
    let tail = &hist[hist.len() - stall..];
    if tail.iter().all(|c| *c == tail[0]) {
        return Some("stall".into());
    }
    if frames >= pw && hist.len() >= pw {
        let win = &hist[hist.len() - pw..];
        for p in 2..=16 {
            let same = (p..pw).filter(|&i| win[i] == win[i - p]).count();
            if same as f64 / (pw - p) as f64 >= 0.7 {
                return Some(format!("period:{p}"));
            }
        }
    }
    None
}

// ================================================================================================= the model

/// How a voice conditions the speech.
#[derive(Clone, Debug)]
pub struct Voice {
    /// the clip's codes `[32][frames]`, its transcript and language (cloning: in-context reference)
    pub clip: Option<(Vec<Vec<u32>>, String, String)>,
    /// the clip's ECAPA embedding (L2-normalised): the speaker anchor and the depth memory
    pub ecapa: Option<Vec<f32>>,
    /// a trained named voice ("{Name}: text")
    pub name: Option<String>,
}

impl Voice {
    pub fn plain() -> Voice {
        Voice { clip: None, ecapa: None, name: None }
    }
    pub fn named(name: &str) -> Voice {
        Voice { clip: None, ecapa: None, name: Some(name.to_string()) }
    }
}

/// A prompt: the input rows the backbone reads (token ids or audio frames) and where the anchor goes.
#[derive(Clone, Debug, PartialEq)]
pub enum Item {
    Token(u32),
    Frame(Vec<u32>),
    Aeos,
}

pub struct Maya2 {
    tok: tokenizers::Tokenizer,
    backbone: Backbone,
    audio_in: AudioIn,
    anchor: Anchor,
    depth: Depth,
    audio_id: u32,
    mimi: Option<candle_transformers::models::mimi::Model>,
    mimi_path: PathBuf,
    pub ecapa_dir: Option<PathBuf>,
    ecapa: Option<crate::ecapa::Ecapa>,
    /// the backbone's cache after the last clone voice's reference span (constant per voice): its items, ECAPA, cache
    prefix: std::sync::Mutex<Option<(Vec<Item>, Option<Vec<f32>>, Cache)>>,
}

pub struct Spoken {
    pub pcm: Vec<f32>,
    pub codes: Vec<Vec<u32>>,
    pub stops: Vec<String>,
}

impl Maya2 {
    /// The model from its folder (the two safetensors shards, backbone/tokenizer.json, voices/voices.json) and Mimi's
    /// model.safetensors; ECAPA's folder (embedding_model.ckpt) is needed to clone.
    pub fn load(dir: &Path, mimi: &Path, ecapa: Option<&Path>) -> Result<Maya2> {
        let tok = tokenizers::Tokenizer::from_file(dir.join("backbone/tokenizer.json")).map_err(|e| anyhow!("Maya 2's tokenizer: {e}"))?;
        let audio_id = tok.token_to_id("<|audio|>").ok_or_else(|| anyhow!("the tokenizer has no <|audio|>"))?;
        let w = Weights::open(dir)?;
        let backbone = Backbone::load(&w)?;
        let audio_in = AudioIn { table: w.bits("audio_in.table.weight")?.0, aeos_in: w.vec("audio_in.aeos_in")?, norm: w.vec("audio_in.norm.weight")? };
        let anchor = Anchor { fc1: w.mat("speaker_anchor.fc1.weight")?, b1: w.vec("speaker_anchor.fc1.bias")?, fc2: w.mat("speaker_anchor.fc2.weight")?,
                              b2: w.vec("speaker_anchor.fc2.bias")?, null_vec: w.vec("speaker_anchor.null_vec")? };
        let depth = Depth::load(&w)?;
        let mimi_path = if mimi.is_dir() { mimi.join("model.safetensors") } else { mimi.to_path_buf() };
        Ok(Maya2 { tok, backbone, audio_in, anchor, depth, audio_id, mimi: None, mimi_path, ecapa_dir: ecapa.map(Path::to_path_buf), ecapa: None,
                   prefix: std::sync::Mutex::new(None) })
    }

    fn mimi(&mut self) -> Result<&mut candle_transformers::models::mimi::Model> {
        if self.mimi.is_none() {
            self.mimi = Some(load_mimi(&self.mimi_path)?);
        }
        Ok(self.mimi.as_mut().unwrap())
    }

    /// 24 kHz audio -> codes `[32][frames]` (Mimi's encoder).
    pub fn encode(&mut self, pcm: &[f32]) -> Result<Vec<Vec<u32>>> {
        let m = self.mimi()?;
        m.reset_state();
        let x = Tensor::from_slice(pcm, (1, 1, pcm.len()), &Device::Cpu)?;
        let c = m.encode(&x)?;
        Ok(c.squeeze(0)?.to_dtype(DType::U32)?.to_vec2()?)
    }

    /// Codes `[32][frames]` -> 24 kHz audio (Mimi's decoder).
    pub fn decode(&mut self, codes: &[Vec<u32>]) -> Result<Vec<f32>> {
        if codes.is_empty() || codes[0].is_empty() {
            return Ok(Vec::new());
        }
        let f = codes[0].len();
        let flat: Vec<u32> = codes.iter().flat_map(|r| r.iter().copied()).collect();
        let m = self.mimi()?;
        m.reset_state();
        let t = Tensor::from_vec(flat, (1, codes.len(), f), &Device::Cpu)?;
        Ok(m.decode(&t)?.flatten_all()?.to_vec1()?)
    }

    /// The ECAPA-TDNN speaker embedding of a 24 kHz clip (L2-normalised).
    pub fn embed_speaker(&mut self, pcm24: &[f32]) -> Result<Vec<f32>> {
        if self.ecapa.is_none() {
            let d = self.ecapa_dir.clone().ok_or_else(|| anyhow!("cloning needs the ECAPA speaker encoder (models/ecapa)"))?;
            self.ecapa = Some(crate::ecapa::Ecapa::load(&d)?);
        }
        self.ecapa.as_ref().unwrap().embed24(pcm24)
    }

    /// A clone voice from a clip (any rate, mono) and what it says, in `lang`.
    pub fn clone_voice(&mut self, pcm: &[f32], rate: u32, text: &str, lang: &str) -> Result<Voice> {
        let x = if rate == RATE { pcm.to_vec() } else { crate::ecapa::resample_poly(pcm, rate, RATE) };
        if x.len() < 2400 {
            bail!("the voice's clip is too short (need at least 0.1 s; 3-10 s works best)");
        }
        let x = if x.len() > 30 * RATE as usize { x[..30 * RATE as usize].to_vec() } else { x };
        let ecapa = self.embed_speaker(&x)?;
        let codes = self.encode(&x)?;
        Ok(Voice { clip: Some((codes, text.trim().to_string(), lang.to_string())), ecapa: Some(ecapa), name: None })
    }

    fn ids(&self, text: &str) -> Result<Vec<u32>> {
        Ok(self.tok.encode(text, false).map_err(|e| anyhow!("tokenizing: {e}"))?.get_ids().to_vec())
    }

    fn lang_id(&self, lang: &str) -> Result<u32> {
        self.tok.token_to_id(&format!("<|lang:{lang}|>")).ok_or_else(|| anyhow!("Maya 2 does not speak {lang:?} (it speaks {})", LANGUAGES.join(", ")))
    }

    /// The prompt for one piece of text (maya3/prompt.V5Builder + PackerV2._span, cut after the target's `<|audio|>`):
    ///   clone : `<|lang:A|>` ref `<|audio|>` frames AEOS [`<|lang:B|>` if A != B] text `<|audio|>`
    ///   else  : `<|lang:B|>` text `<|audio|>`   (a named voice's text is "{Name}: text")
    pub fn prompt(&self, voice: &Voice, text: &str, lang: &str) -> Result<Vec<Item>> {
        let mut items = Vec::new();
        let text = text.trim();
        if text.is_empty() {
            bail!("no text to speak");
        }
        let text = match &voice.name {
            Some(n) => format!("{{{n}}}: {text}"),
            None => text.to_string(),
        };
        let mut first = true;
        if let Some((codes, rtext, rlang)) = &voice.clip {
            if rtext.trim().is_empty() {
                bail!("cloning needs the clip's transcript");
            }
            items.push(Item::Token(self.lang_id(rlang)?));
            items.extend(self.ids(rtext)?.into_iter().map(Item::Token));
            items.push(Item::Token(self.audio_id));
            for f in 0..codes[0].len() {
                items.push(Item::Frame(codes.iter().map(|r| r[f]).collect()));
            }
            items.push(Item::Aeos);
            first = rlang != lang;
        }
        if first {
            items.push(Item::Token(self.lang_id(lang)?));
        }
        items.extend(self.ids(&text)?.into_iter().map(Item::Token));
        items.push(Item::Token(self.audio_id));
        Ok(items)
    }

    /// The backbone's input rows for a prompt, with the speaker anchor added at every `<|audio|>`.
    pub fn embed_prompt(&self, items: &[Item], voice: &Voice) -> Vec<f32> {
        let anchor = self.anchor.vector(voice.ecapa.as_deref());
        let mut x = Vec::with_capacity(items.len() * HID);
        for it in items {
            let mut r = match it {
                Item::Token(t) => self.backbone.embed_token(*t),
                Item::Frame(c) => self.audio_in.frame(c),
                Item::Aeos => self.audio_in.aeos(),
            };
            if *it == Item::Token(self.audio_id) {
                kern::add(&mut r, &anchor);
            }
            x.extend(r);
        }
        x
    }

    /// The backbone over a prompt: the cache and the last hidden state.
    pub fn prefill(&self, items: &[Item], voice: &Voice) -> (Cache, Vec<f32>) {
        let mut cache = Cache::new();
        let h = self.backbone.forward(self.embed_prompt(items, voice), &mut cache);
        (cache, h)
    }

    /// As `prefill`, reusing the reference span's cache when the voice is the last one cloned (the span ends at the
    /// clip's end-of-audio; everything after it is the target text).
    pub fn prefill_cached(&self, items: &[Item], voice: &Voice) -> (Cache, Vec<f32>) {
        let Some(split) = items.iter().position(|i| *i == Item::Aeos).map(|p| p + 1) else { return self.prefill(items, voice) };
        let (head, tail) = items.split_at(split);
        let mut guard = self.prefix.lock().unwrap_or_else(|e| e.into_inner());
        let mut cache = match guard.as_ref() {
            Some((h, e, c)) if h.as_slice() == head && *e == voice.ecapa => c.clone(),
            _ => {
                let mut c = Cache::new();
                self.backbone.forward(self.embed_prompt(head, voice), &mut c);
                *guard = Some((head.to_vec(), voice.ecapa.clone(), c.clone()));
                c
            }
        };
        drop(guard);
        let h = self.backbone.forward(self.embed_prompt(tail, voice), &mut cache);
        (cache, h)
    }

    /// The last position's residual stream after the first `layers` layers (parity checks).
    pub fn prefix_layers(&self, items: &[Item], voice: &Voice, layers: usize) -> Vec<f32> {
        self.backbone.forward_n(self.embed_prompt(items, voice), &mut Cache::new(), layers)
    }

    pub fn cb0_logits(&self, h: &[f32]) -> Vec<f32> {
        self.backbone.cb0_logits(h)
    }

    /// One frame's depth codes after `cb0`, chosen by `pick(level, logits)`.
    pub fn depth_frame(&self, h: &[f32], cb0: usize, cross: &[Vec<f32>], pick: &mut dyn FnMut(usize, &[f32]) -> usize) -> Vec<u32> {
        self.depth.frame(h, cb0, cross, pick)
    }

    pub fn speaker_cross(&self, voice: &Voice) -> Vec<Vec<f32>> {
        self.depth.cross_consts(&self.depth.memory(voice.ecapa.as_deref()))
    }

    /// Feeds one frame back: the next hidden state.
    pub fn step(&self, codes: &[u32], cache: &mut Cache) -> Vec<f32> {
        self.backbone.forward(self.audio_in.frame(codes), cache)
    }

    /// The codes `[frames][32]` of one piece of text and why it stopped.
    pub fn generate_piece(&self, voice: &Voice, text: &str, lang: &str, s: &Settings, rng: &mut Rng,
                          on_frame: &mut dyn FnMut(usize, usize)) -> Result<(Vec<Vec<u32>>, String)> {
        let items = self.prompt(voice, text, lang)?;
        let (mut cache, mut h) = self.prefill_cached(&items, voice);
        let cross = self.speaker_cross(voice);
        let (cap, minimum) = match s.frames {
            Some(n) => (n, usize::MAX),
            None => frame_limits(text, lang, s),
        };
        let mut out: Vec<Vec<u32>> = Vec::new();
        let mut hist: Vec<i64> = Vec::new();
        let mut hazard = 0f32;
        let mut boost: Option<usize> = None;
        let mut reason = "cap".to_string();
        for t in 0..cap {
            on_frame(t, cap);
            let mut logits = self.cb0_logits(&h);
            if s.greedy {
                if t >= minimum && argmax(&logits) == AEOS {
                    reason = "aeos_argmax".into();
                    break;
                }
            }
            let cb0 = if s.greedy {
                argmax(&logits[..NC])
            } else {
                if boost.is_some() {
                    logits[AEOS] += 4.0 * s.cb0_temp; // +4 after the temperature
                }
                if s.cb0_rep > 0.0 && s.cb0_rep_win > 0 {
                    let seen: std::collections::HashSet<i64> = hist.iter().rev().take(s.cb0_rep_win).copied().collect();
                    for c in seen {
                        if c >= 0 && (c as usize) < NC {
                            logits[c as usize] -= s.cb0_rep * s.cb0_temp;
                        }
                    }
                }
                let mut p = top_k_probs(&logits, s.cb0_temp, s.cb0_top_k);
                if s.cb0_top_p < 1.0 {
                    let mut idx: Vec<usize> = (0..p.len()).collect();
                    idx.sort_by(|a, b| p[*b].total_cmp(&p[*a]));
                    let mut cum = 0f32;
                    let mut keep = vec![false; p.len()];
                    for i in idx {
                        if cum <= s.cb0_top_p {
                            keep[i] = true;
                        }
                        cum += p[i];
                    }
                    for (v, k) in p.iter_mut().zip(keep) {
                        if !k {
                            *v = 0.0;
                        }
                    }
                    let z: f32 = p.iter().sum();
                    p.iter_mut().for_each(|v| *v /= z.max(1e-12));
                }
                let pa = p[AEOS];
                if t >= minimum {
                    hazard = 1.0 - (1.0 - hazard) * (1.0 - pa);
                    if argmax(&p) == AEOS {
                        reason = "aeos_argmax".into();
                        break;
                    }
                    if pa >= s.tau {
                        reason = "aeos_tau".into();
                        break;
                    }
                    if hazard >= s.hazard {
                        reason = "aeos_hazard".into();
                        break;
                    }
                }
                p[AEOS] = 0.0;
                draw(&p[..NC], rng)
            };
            let frame = if s.greedy {
                self.depth.frame(&h, cb0, &cross, &mut |_, l| argmax(l))
            } else {
                let (temp, k) = (s.temp, s.top_k);
                self.depth.frame(&h, cb0, &cross, &mut |_, l| draw(&top_k_probs(l, temp, k), rng))
            };
            hist.push(cb0 as i64);
            out.push(frame.clone());
            if s.guards && s.frames.is_none() && !s.greedy {
                let n = out.len();
                if n >= 32 && n % 2 == 0 {
                    let tail = &hist[hist.len().saturating_sub(96)..];
                    match loop_hit(tail, n) {
                        Some(_) => {
                            if boost.is_none() {
                                boost = Some(n);
                            }
                            if n - boost.unwrap() >= 24 {
                                reason = "loop_backstop".into();
                                break;
                            }
                        }
                        None => boost = None,
                    }
                }
            }
            if t + 1 < cap {
                h = self.step(&frame, &mut cache);
            }
        }
        Ok((out, reason))
    }

    /// Speech for `text`: split into pieces of about `chunk_s` seconds (each a fresh prompt in the same voice), joined
    /// with short gaps. `on_part(done, total)` reports progress in frames.
    pub fn speak(&mut self, text: &str, lang: &str, voice: &Voice, s: &Settings, on_part: &mut dyn FnMut(usize, usize)) -> Result<Spoken> {
        if !LANGUAGES.contains(&lang) {
            bail!("Maya 2 does not speak {lang:?} (it speaks {})", LANGUAGES.join(", "));
        }
        let pieces = split_text(text, lang, s.chunk_s);
        if pieces.is_empty() || pieces.iter().all(|p| p.trim().is_empty()) {
            bail!("no text to speak");
        }
        let mut rng = Rng::new(s.seed);
        let mut pcm = Vec::new();
        let mut all: Vec<Vec<u32>> = vec![Vec::new(); NQ];
        let mut stops = Vec::new();
        let n = pieces.len();
        for (i, p) in pieces.iter().enumerate() {
            let (frames, why) = self.generate_piece(voice, p, lang, s, &mut rng, &mut |t, cap| on_part(i * 1000 + t * 1000 / cap.max(1), n * 1000))?;
            stops.push(why);
            if frames.is_empty() {
                continue;
            }
            let codes: Vec<Vec<u32>> = (0..NQ).map(|q| frames.iter().map(|f| f[q]).collect()).collect();
            let a = self.decode(&codes)?;
            if !pcm.is_empty() {
                pcm.extend(std::iter::repeat(0f32).take((s.gap_s * RATE as f64) as usize));
            }
            pcm.extend(a);
            for q in 0..NQ {
                all[q].extend(&codes[q]);
            }
        }
        on_part(n * 1000, n * 1000);
        Ok(Spoken { pcm, codes: all, stops })
    }
}

/// Kyutai's Mimi from the Hugging Face transformers checkpoint (kyutai/mimi model.safetensors), all 32 codebooks.
///
/// transformers' Mimi rotates query/key pairs (i, i + 32) of each 64-wide head (`rotate_half`), candle's port pairs
/// (2i, 2i + 1); the projections' output rows are reordered here so candle's rotation computes transformers' function
/// (the attention scores are unchanged by reordering queries and keys alike).
pub fn load_mimi(path: &Path) -> Result<candle_transformers::models::mimi::Model> {
    use candle_transformers::models::mimi;
    let st = unsafe { candle_core::safetensors::MmapedSafetensors::new(path)? };
    let mut map = std::collections::HashMap::new();
    let head_dim = 64;
    for (name, _) in st.tensors() {
        let mut t = st.load(&name, &Device::Cpu)?.to_dtype(DType::F32)?;
        if name.contains("_transformer.") && (name.ends_with("q_proj.weight") || name.ends_with("k_proj.weight")) {
            let (out, inp) = t.dims2()?;
            let half = head_dim / 2;
            let idx: Vec<u32> = (0..out).map(|r| {
                let (h, j) = (r / head_dim, r % head_dim);
                (h * head_dim + if j % 2 == 0 { j / 2 } else { half + j / 2 }) as u32
            }).collect();
            t = t.index_select(&Tensor::from_vec(idx, out, &Device::Cpu)?, 0)?;
            debug_assert_eq!(t.dims2()?, (out, inp));
        }
        map.insert(name, t);
    }
    let vb = candle_nn::VarBuilder::from_tensors(map, DType::F32, &Device::Cpu);
    Ok(mimi::Model::new(mimi::Config::v0_1(Some(NQ)), vb)?)
}

/// Where the model's files are: `AM2STRATA_MAYA2_DIR`, else `models/maya2-native` beside the media engine's folder, else
/// `$AM2STRATA_MODELS_DIR/maya2-native`. Mimi and ECAPA are its sibling folders `mimi` and `ecapa`.
pub fn find_dir(media_home: Option<&Path>) -> Option<PathBuf> {
    let mut c: Vec<PathBuf> = Vec::new();
    if let Some(d) = std::env::var_os("AM2STRATA_MAYA2_DIR") {
        c.push(PathBuf::from(d));
    }
    if let Some(h) = media_home {
        c.push(h.join("models").join("maya2-native"));
        if let Some(p) = h.parent() {
            c.push(p.join("models").join("maya2-native"));
        }
    }
    if let Some(m) = std::env::var_os("AM2STRATA_MODELS_DIR") {
        c.push(PathBuf::from(m).join("maya2-native"));
    }
    c.into_iter().find(|d| d.join("model.safetensors.index.json").is_file() && d.join("backbone/tokenizer.json").is_file()
        && sibling(d, "mimi").is_some_and(|m| m.join("model.safetensors").is_file()))
}

/// A folder beside the model's (`mimi`, `ecapa`), or named by `AM2STRATA_MIMI_DIR` / `AM2STRATA_ECAPA_DIR`.
pub fn sibling(dir: &Path, name: &str) -> Option<PathBuf> {
    if let Some(d) = std::env::var_os(format!("AM2STRATA_{}_DIR", name.to_ascii_uppercase())) {
        return Some(PathBuf::from(d));
    }
    dir.parent().map(|p| p.join(name)).filter(|p| p.is_dir())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn levels_map_to_their_weight_groups() {
        assert_eq!((1..=8).map(group_of).collect::<Vec<_>>(), (0..8).collect::<Vec<_>>());
        assert!((9..=16).all(|l| group_of(l) == 8));
        assert!((17..=24).all(|l| group_of(l) == 9));
        assert!((25..=31).all(|l| group_of(l) == 10));
    }

    #[test]
    fn the_bf16_kernels_match_plain_arithmetic() {
        let k = 70;
        let w: Vec<u16> = (0..3 * k).map(|i| half::bf16::from_f32(((i * 7 % 13) as f32 - 6.0) / 8.0).to_bits()).collect();
        let m = Mat { w: w.clone(), n: 3, k };
        let x: Vec<f32> = (0..2 * k).map(|i| (i % 5) as f32 - 2.0).collect();
        let y = kern::mm(&x, 2, &m);
        for r in 0..2 {
            for j in 0..3 {
                let e: f32 = (0..k).map(|i| x[r * k + i] * kern::bf(w[j * k + i])).sum();
                assert!((y[r * 3 + j] - e).abs() < 1e-4, "{r} {j}");
            }
        }
        let y1 = kern::mm(&x[..k], 1, &m);
        assert!((y1[2] - y[2]).abs() < 1e-5);
        // many rows go through the gemm path
        let xs: Vec<f32> = (0..20 * k).map(|i| ((i % 9) as f32 - 4.0) / 3.0).collect();
        let big = kern::mm(&xs, 20, &m);
        let e: f32 = (0..k).map(|i| xs[19 * k + i] * kern::bf(w[k + i])).sum();
        assert!((big[19 * 3 + 1] - e).abs() < 1e-4);
        assert_eq!(kern::round_bf16(1.0 + 1.0 / 512.0), 1.0);
    }

    #[test]
    fn text_is_split_at_sentences_into_twenty_second_pieces() {
        let s = "एक दो तीन। चार पाँच छह! सात आठ?";
        assert_eq!(split_text(s, "hi", 20.0), vec![s.to_string()]);
        let long = "This is one sentence of a fair length. ".repeat(20);
        let p = split_text(&long, "en", 20.0);
        assert!(p.len() > 1 && p.iter().all(|x| expected_frames("en", x.chars().count()).0 <= 250.0 * 1.3), "{p:?}");
        assert_eq!(p.join(" "), long.trim());
        // a run-on sentence splits at words
        let run = "word ".repeat(400);
        assert!(split_text(&run, "en", 20.0).len() > 2);
    }

    #[test]
    fn the_cap_and_minimum_follow_the_priors() {
        let s = Settings::default();
        let (cap, min) = frame_limits("नमस्ते, आप कैसे हैं?", "hi", &s);
        let (ef, _) = expected_frames("hi", 19);
        assert_eq!(min, 4usize.max((0.5 * ef) as usize));
        assert!(cap > min && cap < 200, "{cap}");
        assert!(expected_seconds("12345", "en") > expected_seconds("abcde", "en"));
    }

    #[test]
    fn loops_are_caught() {
        let stall = vec![5i64; 40];
        assert_eq!(loop_hit(&stall, 40).as_deref(), Some("stall"));
        let per: Vec<i64> = (0..80).map(|i| [1, 2, 3][i % 3]).collect();
        assert_eq!(loop_hit(&per, 80).as_deref(), Some("period:3"));
        let ok: Vec<i64> = (0..80).map(|i| (i * 37 % 101) as i64).collect();
        assert_eq!(loop_hit(&ok, 80), None);
    }

    #[test]
    fn sampling_respects_top_k() {
        let l: Vec<f32> = (0..100).map(|i| i as f32 / 10.0).collect();
        let p = top_k_probs(&l, 0.7, 5);
        assert_eq!(p.iter().filter(|v| **v > 0.0).count(), 5);
        let mut r = Rng::new(3);
        for _ in 0..50 {
            assert!(draw(&p, &mut r) >= 95);
        }
    }
}
