//! The reference forward pass on the CPU, from the quantized GGUF weights (memory-mapped, decoded row by row), for the
//! architectures this engine runs:
//!   - `nemotron_h_moe` / `nemotron_h` (NVIDIA Nemotron-H: Mamba-2, attention without positions, latent MoE or relu^2
//!     feed-forwards; one block per layer, its kind read as llama.cpp's nemotron-h.cpp reads it),
//!   - `llama` (Mistral, Devstral, Mixtral: GQA with RoPE, a SiLU-gated feed-forward or a softmax-routed MoE),
//!   - `mistral3` (Ministral 3, Mistral Small / Medium 3.x: `llama` plus YaRN and the attention temperature),
//!   - `qwen3` / `qwen3moe` (Qwen3 dense and MoE: per-head q/k RMS norms, NEOX RoPE; the MoE is Mixtral's softmax
//!     routing, so these models also test that path),
//!   - `deepseek2` (GLM-4.7-Flash, DeepSeek V2/V3 and their family: MLA attention with the absorbed K/V
//!     projections, leading dense layers, then sigmoid- or softmax-routed experts with a shared expert),
//!   - `qwen35moe` (Qwen3.5/3.6, Ornith, Tiel, Sage: one layer in four is attention with a gate on its heads, the others
//!     are recurrent gated delta nets; softmax-routed experts with a sigmoid-gated shared expert; text only),
//!   - `qwen4exp` (Qwen3.8 Flash Next, Orca: the same layers over hyper-connections, which keep parallel residual streams;
//!     the n-gram embedding of one layer (PLE), and attention over the top blocks an indexer scores (QSA); text only).
//! Each layer is a list of (norm, block) pairs applied as x += block(rms_norm(x)); every formula follows llama.cpp,
//! which the parity tests compare against (tools/reference-llamacpp).

use rayon::prelude::*;
use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use strata_gguf::Gguf;
use crate::kvcache::{KvStore, KvType};

pub(crate) mod inkling;
#[cfg(test)]
pub(crate) mod loop_tests;
#[cfg(test)]
mod drishti_tests;
#[cfg(test)]
mod qwen4exp_rows_tests;
pub(crate) use inkling::InkSlot;

/// One weight matrix in the GGUF: `rows` output features of `cols` inputs, in its stored encoding.
#[derive(Clone)]
pub struct QMat {
    pub data: &'static [u8],
    ty: String,
    vdt: Vdt,
    pub rows: usize,
    pub cols: usize,
    row_bytes: usize,
    /// a copy on a GPU (gpu.rs places it): the products are computed there
    #[cfg(feature = "gpu")]
    pub gpu: Option<crate::gpu::OnDevice>,
}

impl QMat {
    fn row_bytes(ty: &str, cols: usize) -> usize {
        let (be, bb) = strata_gguf::block_geometry(ty).unwrap_or((1, 4));
        cols / be as usize * bb as usize
    }

    /// Rows `start..start + n` as a matrix of their own (a fused tensor's parts: llama.cpp's merged qwen4exp weights).
    pub fn rows_range(&self, start: usize, n: usize) -> Result<QMat, String> {
        if start + n > self.rows {
            return Err(format!("rows {start}..{} of a {}-row tensor", start + n, self.rows));
        }
        Ok(QMat { data: &self.data[start * self.row_bytes..(start + n) * self.row_bytes], ty: self.ty.clone(), vdt: self.vdt, rows: n,
                  cols: self.cols, row_bytes: self.row_bytes, #[cfg(feature = "gpu")] gpu: None })
    }

    /// Slice `index` (an expert, or a head) of a 3-D tensor stored as `rows`-row matrices, as a matrix of its own.
    pub fn slice(&self, index: usize, rows: usize) -> QMat {
        let start = index * rows * self.row_bytes;
        QMat { data: &self.data[start..start + rows * self.row_bytes], ty: self.ty.clone(), vdt: self.vdt, rows, cols: self.cols, row_bytes: self.row_bytes,
               #[cfg(feature = "gpu")] gpu: None }
    }

    /// Whether the integer kernels (cpu_q8.rs) multiply this matrix: the weight type has one, and the activations are
    /// rounded the way that kernel's are (Q8_K for the K-quants, Q8_0 for Q8_0).
    fn int8(&self, fast: crate::cpu_dot::Fast) -> bool {
        use crate::cpu_dot::Fast;
        crate::cpu_q8::handles(fast) && match fast {
            Fast::Q8_0 => self.vdt == Vdt::Q8_0,
            _ => self.vdt == Vdt::Q8K,
        }
    }

    /// The kernel that multiplies rows as they are read (cpu_dot.rs).
    fn fast(&self) -> Option<crate::cpu_dot::Fast> {
        crate::cpu_dot::Fast::of(&self.ty)
    }

    /// y = W x, rows in parallel.
    pub fn matvec(&self, x: &[f32], y: &mut [f32]) {
        debug_assert_eq!(x.len(), self.cols);
        debug_assert_eq!(y.len(), self.rows);
        let x_in = x;
        let xq = self.vdt.round_trip(x);
        #[cfg(feature = "gpu")]
        if let Some(g) = &self.gpu {
            // the same rounded activations, the same dequantized weights: on the device
            y.copy_from_slice(&g.matvec(&xq));
            return;
        }
        let x = &xq[..];
        let chunk = (self.rows / (rayon::current_num_threads() * 4)).max(16);
        // Q4_K / Q6_K with Q8_K activations: integer products (cpu_q8.rs), the same values as the f32 path below
        if let Some(fast) = crate::cpu_dot::Fast::of(&self.ty).filter(|f| self.int8(*f)) {
            if let Some(xq8) = crate::cpu_q8::Q8K::quantize_for(fast, x_in) {
                y.par_chunks_mut(chunk).enumerate().for_each(|(ci, ys)| {
                    for (k, out) in ys.iter_mut().enumerate() {
                        let r = ci * chunk + k;
                        *out = crate::cpu_q8::row_dot(fast, &self.data[r * self.row_bytes..(r + 1) * self.row_bytes], &xq8);
                    }
                });
                return;
            }
        }
        // the common encodings: multiplied as they are read (cpu_dot.rs)
        if let Some(fast) = self.fast() {
            y.par_chunks_mut(chunk).enumerate().for_each(|(ci, ys)| {
                for (k, out) in ys.iter_mut().enumerate() {
                    let r = ci * chunk + k;
                    *out = crate::cpu_dot::row_dot(fast, &self.data[r * self.row_bytes..(r + 1) * self.row_bytes], x);
                }
            });
            return;
        }
        y.par_chunks_mut(chunk).enumerate().for_each(|(ci, ys)| {
            let mut row = vec![0f32; self.cols];
            for (k, out) in ys.iter_mut().enumerate() {
                let r = ci * chunk + k;
                let bytes = &self.data[r * self.row_bytes..(r + 1) * self.row_bytes];
                strata_pack::quants::dequantize_into(&self.ty, bytes, &mut row).expect("weight row");
                *out = dot(&row, x);
            }
        });
    }

    /// Y = W X for several inputs (a prompt chunk): each weight row is read once for all of them. Every product is
    /// the same function of the same row and the same rounded input as `matvec`'s, so the values are identical.
    pub fn matmul(&self, xs: &[Vec<f32>]) -> Vec<Vec<f32>> {
        let n = xs.len();
        if n == 0 {
            return Vec::new();
        }
        // on a device: every token's rounded input in one product (one upload, one wait), not one round trip per token;
        // each token's row is computed as matvec computes it alone, so the values are the same
        #[cfg(feature = "gpu")]
        if let Some(g) = &self.gpu {
            let flat: Vec<f32> = xs.iter().flat_map(|x| self.vdt.round_trip(x)).collect();
            return g.matvec(&flat).chunks_exact(self.rows).map(|c| c.to_vec()).collect();
        }
        let Some(fast) = self.fast() else {
            return self.matmul_dequant(xs);
        };
        let int8 = self.int8(fast);
        let q8: Vec<crate::cpu_q8::Q8K> = if int8 { xs.iter().filter_map(|x| crate::cpu_q8::Q8K::quantize_for(fast, x)).collect() } else { Vec::new() };
        if int8 && q8.len() != n {
            return xs.iter().map(|x| self.mul(x)).collect();
        }
        let rounded: Vec<Vec<f32>> = if int8 { Vec::new() } else { xs.iter().map(|x| self.vdt.round_trip(x)).collect() };
        let chunk = (self.rows / (rayon::current_num_threads() * 4)).max(16);
        let mut flat = vec![0f32; self.rows * n];
        flat.par_chunks_mut(chunk * n).enumerate().for_each(|(ci, ys)| {
            for (k, yr) in ys.chunks_mut(n).enumerate() {
                let r = ci * chunk + k;
                let row = &self.data[r * self.row_bytes..(r + 1) * self.row_bytes];
                if int8 {
                    // the row unpacked once for the whole chunk (cpu_q8::row_dot_many): the same values as row_dot
                    crate::cpu_q8::row_dot_many(fast, row, &q8, yr);
                } else {
                    for t in 0..n {
                        yr[t] = crate::cpu_dot::row_dot(fast, row, &rounded[t]);
                    }
                }
            }
        });
        (0..n).map(|t| (0..self.rows).map(|r| flat[r * n + t]).collect()).collect()
    }

    /// `matmul` for encodings with no row kernel here (the IQ types): each row is unpacked once for every input,
    /// instead of once per input. The same values as `matvec`'s fallback (the same row, the same rounded input).
    fn matmul_dequant(&self, xs: &[Vec<f32>]) -> Vec<Vec<f32>> {
        let n = xs.len();
        let rounded: Vec<Vec<f32>> = xs.iter().map(|x| self.vdt.round_trip(x)).collect();
        let chunk = (self.rows / (rayon::current_num_threads() * 4)).max(16);
        let mut flat = vec![0f32; self.rows * n];
        flat.par_chunks_mut(chunk * n).enumerate().for_each(|(ci, ys)| {
            let mut row = vec![0f32; self.cols];
            for (k, yr) in ys.chunks_mut(n).enumerate() {
                let r = ci * chunk + k;
                strata_pack::quants::dequantize_into(&self.ty, &self.data[r * self.row_bytes..(r + 1) * self.row_bytes], &mut row)
                    .expect("weight row");
                for t in 0..n {
                    yr[t] = dot(&row, &rounded[t]);
                }
            }
        });
        (0..n).map(|t| (0..self.rows).map(|r| flat[r * n + t]).collect()).collect()
    }

    /// The same matrix stored differently (a pack's copy of a float tensor).
    /// The GGUF type name of the stored encoding.
    pub fn ty(&self) -> &str {
        &self.ty
    }

    pub fn with_data(&self, data: &'static [u8], ty: &str) -> Result<QMat, String> {
        let row_bytes = QMat::row_bytes(ty, self.cols);
        if data.len() != row_bytes * self.rows {
            return Err(format!("{} bytes of {ty} for a {}x{} tensor", data.len(), self.rows, self.cols));
        }
        Ok(QMat { data, ty: ty.to_string(), vdt: Vdt::of(ty), rows: self.rows, cols: self.cols, row_bytes, #[cfg(feature = "gpu")] gpu: None })
    }

    /// Several products at once, y_i = W_i x_i, in one parallel pass over all their rows: one join instead of one per
    /// matrix (a MoE layer's chosen experts, as ggml's mul_mat_id). Every value is the one `matvec` gives: the same row
    /// function on the same rounded input. None when a matrix is on a GPU (the caller then multiplies one by one).
    pub fn mul_set(jobs: &[(&QMat, &[f32])]) -> Option<Vec<Vec<f32>>> {
        use crate::cpu_dot::Fast;
        enum In {
            Int(Fast, crate::cpu_q8::Q8K),
            F(Fast, Vec<f32>),
            // no row kernel (the IQ types): unpacked, then a dot product, as matvec's fallback
            D(Vec<f32>),
        }
        let mut ins = Vec::with_capacity(jobs.len());
        for (q, x) in jobs {
            #[cfg(feature = "gpu")]
            if q.gpu.is_some() {
                return None;
            }
            debug_assert_eq!(x.len(), q.cols);
            let Some(fast) = Fast::of(&q.ty) else {
                ins.push(In::D(q.vdt.round_trip(x)));
                continue;
            };
            match q.int8(fast).then(|| crate::cpu_q8::Q8K::quantize_for(fast, x)).flatten() {
                Some(xq) => ins.push(In::Int(fast, xq)),
                None => ins.push(In::F(fast, q.vdt.round_trip(x))),
            }
        }
        const ROWS: usize = 32;
        let mut outs: Vec<Vec<f32>> = jobs.iter().map(|(q, _)| vec![0f32; q.rows]).collect();
        let tasks: Vec<(usize, usize, &mut [f32])> = outs.iter_mut().enumerate()
            .flat_map(|(j, o)| o.chunks_mut(ROWS).enumerate().map(move |(ci, c)| (j, ci * ROWS, c)))
            .collect();
        tasks.into_par_iter().for_each(|(j, r0, ys)| {
            let q = jobs[j].0;
            let mut buf = if matches!(ins[j], In::D(_)) { vec![0f32; q.cols] } else { Vec::new() };
            for (k, y) in ys.iter_mut().enumerate() {
                let r = r0 + k;
                let row = &q.data[r * q.row_bytes..(r + 1) * q.row_bytes];
                *y = match &ins[j] {
                    In::Int(f, xq) => crate::cpu_q8::row_dot(*f, row, xq),
                    In::F(f, x) => crate::cpu_dot::row_dot(*f, row, x),
                    In::D(x) => {
                        strata_pack::quants::dequantize_into(&q.ty, row, &mut buf).expect("weight row");
                        dot(&buf, x)
                    }
                };
            }
        });
        Some(outs)
    }

    /// Several matmuls in one parallel pass, Y_i = W_i X_i where each X_i is several inputs (a prompt chunk's experts, each
    /// with the tokens that chose it). One join instead of one per matrix; every value is the one `matmul` gives (the same
    /// row functions on the same rounded inputs). None when a matrix is on a GPU.
    pub fn matmul_set(jobs: &[(&QMat, &[Vec<f32>])]) -> Option<Vec<Vec<Vec<f32>>>> {
        use crate::cpu_dot::Fast;
        enum In {
            Int(Fast, Vec<crate::cpu_q8::Q8K>),
            F(Fast, Vec<Vec<f32>>),
            D(Vec<Vec<f32>>),
        }
        let mut ins = Vec::with_capacity(jobs.len());
        for (q, xs) in jobs {
            #[cfg(feature = "gpu")]
            if q.gpu.is_some() {
                return None;
            }
            let Some(fast) = Fast::of(&q.ty) else {
                ins.push(In::D(xs.iter().map(|x| q.vdt.round_trip(x)).collect()));
                continue;
            };
            let q8: Vec<crate::cpu_q8::Q8K> = if q.int8(fast) { xs.iter().filter_map(|x| crate::cpu_q8::Q8K::quantize_for(fast, x)).collect() } else { Vec::new() };
            ins.push(if q.int8(fast) && q8.len() == xs.len() { In::Int(fast, q8) } else { In::F(fast, xs.iter().map(|x| q.vdt.round_trip(x)).collect()) });
        }
        const ROWS: usize = 16;
        let mut flats: Vec<Vec<f32>> = jobs.iter().map(|(q, xs)| vec![0f32; q.rows * xs.len()]).collect();
        let tasks: Vec<(usize, usize, &mut [f32])> = flats.iter_mut().enumerate()
            .flat_map(|(j, f)| { let n = jobs[j].1.len().max(1); f.chunks_mut(ROWS * n).enumerate().map(move |(ci, c)| (j, ci * ROWS, c)) })
            .collect();
        tasks.into_par_iter().for_each(|(j, r0, ys)| {
            let q = jobs[j].0;
            let n = jobs[j].1.len();
            let mut buf = if matches!(ins[j], In::D(_)) { vec![0f32; q.cols] } else { Vec::new() };
            for (k, yr) in ys.chunks_mut(n).enumerate() {
                let r = r0 + k;
                let row = &q.data[r * q.row_bytes..(r + 1) * q.row_bytes];
                match &ins[j] {
                    In::Int(f, q8) => crate::cpu_q8::row_dot_many(*f, row, q8, yr),
                    In::F(f, xs) => for t in 0..n { yr[t] = crate::cpu_dot::row_dot(*f, row, &xs[t]); },
                    In::D(xs) => {
                        strata_pack::quants::dequantize_into(&q.ty, row, &mut buf).expect("weight row");
                        for t in 0..n { yr[t] = dot(&buf, &xs[t]); }
                    }
                }
            }
        });
        Some(flats.into_iter().zip(jobs).map(|(f, (q, xs))| { let n = xs.len(); (0..n).map(|t| (0..q.rows).map(|r| f[r * n + t]).collect()).collect() }).collect())
    }

    /// The products of several matrices with the same input: in one GPU submission when they are all on one device
    /// and round the input the same way, else one by one.
    pub fn mul_many(qs: &[&QMat], x: &[f32]) -> Vec<Vec<f32>> {
        #[cfg(feature = "gpu")]
        {
            let on: Vec<&crate::gpu::OnDevice> = qs.iter().filter_map(|q| q.gpu.as_ref()).collect();
            if qs.len() > 1 && on.len() == qs.len() && on.iter().all(|g| g.device() == on[0].device())
                && qs.iter().all(|q| q.vdt == qs[0].vdt && q.cols == qs[0].cols) {
                return crate::gpu::OnDevice::matvec_many(&on, &qs[0].vdt.round_trip(x));
            }
        }
        qs.iter().map(|q| q.mul(x)).collect()
    }

    fn mul(&self, x: &[f32]) -> Vec<f32> {
        let mut y = vec![0f32; self.rows];
        self.matvec(x, &mut y);
        y
    }

    /// One row as f32 (an embedding).
    pub fn row(&self, r: usize) -> Vec<f32> {
        let mut out = vec![0f32; self.cols];
        strata_pack::quants::dequantize_into(&self.ty, &self.data[r * self.row_bytes..(r + 1) * self.row_bytes], &mut out).expect("row");
        out
    }

    fn all_f32(&self) -> Vec<f32> {
        let mut out = vec![0f32; self.rows * self.cols];
        strata_pack::quants::dequantize_into(&self.ty, self.data, &mut out).expect("tensor");
        out
    }
}

/// The encoding ggml's CPU backend converts the activations to before a dot product with a weight of a given type
/// (type_traits_cpu[..].vec_dot_type). Doing the same - quantize, then compute with the values that survive - keeps
/// this engine's logits within float rounding of llama.cpp's, which is what the parity tests compare.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Vdt {
    F32,
    F16,
    Bf16,
    /// blocks of 32, a scale stored as f16, round half away from zero (quantize_row_q8_0_ref / q8_1)
    Q8_0,
    /// blocks of 256, an f32 scale from the signed maximum, round half to even (quantize_row_q8_K_ref)
    Q8K,
}

impl Vdt {
    pub fn of(ty: &str) -> Vdt {
        match ty {
            "F32" => Vdt::F32,
            "F16" => Vdt::F16,
            "BF16" => Vdt::Bf16,
            "Q4_0" | "Q4_1" | "Q5_0" | "Q5_1" | "Q8_0" | "Q8_1" | "IQ4_NL" | "MXFP4" | "NVFP4" => Vdt::Q8_0,
            _ => Vdt::Q8K,
        }
    }

    pub fn round_trip(self, x: &[f32]) -> Vec<f32> {
        use strata_pack::num::{bf16_to_f32, f16_to_f32, f32_to_bf16, f32_to_f16};
        match self {
            Vdt::F32 => x.to_vec(),
            Vdt::F16 => x.iter().map(|v| f16_to_f32(f32_to_f16(*v))).collect(),
            Vdt::Bf16 => x.iter().map(|v| bf16_to_f32(f32_to_bf16(*v))).collect(),
            Vdt::Q8_0 if x.len() % 32 == 0 => {
                let mut out = Vec::with_capacity(x.len());
                for b in x.chunks(32) {
                    let amax = b.iter().fold(0f32, |m, v| m.max(v.abs()));
                    let d = amax / 127.0;
                    let id = if d != 0.0 { 1.0 / d } else { 0.0 };
                    let d16 = f16_to_f32(f32_to_f16(d));
                    out.extend(b.iter().map(|v| (v * id).round() * d16));
                }
                out
            }
            Vdt::Q8K if x.len() % 256 == 0 => {
                let mut out = Vec::with_capacity(x.len());
                for b in x.chunks(256) {
                    let (mut amax, mut max) = (0f32, 0f32);
                    for v in b {
                        if v.abs() > amax {
                            amax = v.abs();
                            max = *v;
                        }
                    }
                    if amax == 0.0 {
                        out.extend(std::iter::repeat(0.0).take(256));
                        continue;
                    }
                    let iscale = -127.0 / max;
                    let d = 1.0 / iscale;
                    out.extend(b.iter().map(|v| ((iscale * v).round_ties_even()).min(127.0) * d));
                }
                out
            }
            _ => x.to_vec(),
        }
    }
}

fn f16_round(v: &mut [f32]) {
    v.iter_mut().for_each(|x| *x = strata_pack::num::f16_to_f32(strata_pack::num::f32_to_f16(*x)));
}

pub(crate) fn dot(a: &[f32], b: &[f32]) -> f32 {
    // eight accumulators: vectorizes, and does not lose much to one long serial sum
    let mut acc = [0f32; 8];
    let n = a.len() / 8 * 8;
    for i in (0..n).step_by(8) {
        for j in 0..8 {
            acc[j] += a[i + j] * b[i + j];
        }
    }
    let mut s = acc.iter().sum::<f32>();
    for i in n..a.len() {
        s += a[i] * b[i];
    }
    s
}

fn rms_norm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let k = 1.0 / (ms + eps).sqrt();
    x.iter().zip(w).map(|(v, g)| v * k * g).collect()
}

/// e^x with the same bits on every machine. `f32::exp` is the platform's libm (glibc, Apple's, Microsoft's), accurate to
/// about an ulp but not identical across them, so an expert computed on a Mac and on a PC could differ in the last bit
/// and flip a near-tie (the remote tier's B3 run on the Mac). This uses only IEEE-exact operations (+, *, rounding) in
/// f64: x = k ln2 + r with |r| <= ln2 / 2, e^r by a degree-11 polynomial (relative error under 1e-14), times 2^k. The f32
/// result is within an ulp of the true value, and the same everywhere.
/// The other transcendental functions the model uses, through f64 and rounded to f32: libm's f64 results are
/// within an ulp of the true value on every platform, so after rounding to f32 they agree bit for bit (the f32
/// versions differ between glibc and Apple's libm, which changed tokens across machines).
pub(crate) fn ln_f32(x: f32) -> f32 {
    (x as f64).ln() as f32
}
fn ln_1p_f32(x: f32) -> f32 {
    (x as f64).ln_1p() as f32
}
fn powf_f32(x: f32, y: f32) -> f32 {
    (x as f64).powf(y as f64) as f32
}
fn sin_f32(x: f32) -> f32 {
    (x as f64).sin() as f32
}
fn cos_f32(x: f32) -> f32 {
    (x as f64).cos() as f32
}

pub(crate) fn exp_f32(x: f32) -> f32 {
    if x.is_nan() {
        return x;
    }
    if x > 88.722_84 {
        return f32::INFINITY;
    }
    if x < -103.972_08 {
        return 0.0;
    }
    const LN2_HI: f64 = 6.931_471_803_691_238_164_90e-01;
    const LN2_LO: f64 = 1.908_214_929_270_587_700_02e-10;
    let x = x as f64;
    let k = (x * std::f64::consts::LOG2_E).round_ties_even();
    let r = (x - k * LN2_HI) - k * LN2_LO;
    // 1/n! for n = 11 down to 0, Horner's rule
    const C: [f64; 12] = [2.505_210_838_544_172e-8, 2.755_731_922_398_589e-7, 2.755_731_922_398_589_3e-6, 2.480_158_730_158_730_2e-5,
                          1.984_126_984_126_984_1e-4, 1.388_888_888_888_888_9e-3, 8.333_333_333_333_333e-3, 4.166_666_666_666_666_4e-2,
                          1.666_666_666_666_666_6e-1, 0.5, 1.0, 1.0];
    let mut p = C[0];
    for c in &C[1..] {
        p = p * r + c;
    }
    let scale = f64::from_bits(((k as i64 + 1023) as u64) << 52);
    (p * scale) as f32
}

fn silu(x: f32) -> f32 {
    x / (1.0 + exp_f32(-x))
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + exp_f32(-x))
}

fn softplus(x: f32) -> f32 {
    if x > 20.0 { x } else { ln_1p_f32(exp_f32(x)) }
}

fn relu_sqr(x: f32) -> f32 {
    let r = x.max(0.0);
    r * r
}

fn add_bias(v: &mut [f32], b: &Option<Vec<f32>>) {
    if let Some(b) = b {
        v.iter_mut().zip(b).for_each(|(a, c)| *a += c);
    }
}

/// Rotary position embedding as ggml computes it, with YaRN and llama3-style frequency factors.
pub struct Rope {
    pub(crate) n_dims: usize,
    base: f32,
    freq_scale: f32,
    ext_factor: f32,
    attn_factor: f32,
    corr: [f32; 2],
    pub(crate) neox: bool,
    factors: Option<Vec<f32>>,
    /// interleaved M-RoPE (llama.cpp's IMROPE, qwen4exp's rope.dimension_sections): pairs take their position from
    /// time, height or width; None for the 1-D rope
    pub(crate) sections: Option<[usize; 4]>,
}

impl Rope {
    fn from_gguf(g: &Gguf, arch: &str, n_dims: usize, neox: bool, factors: Option<Vec<f32>>) -> Rope {
        let f = |n: &str| g.metadata.get(&format!("{arch}.{n}")).and_then(|v| v.as_f64()).map(|v| v as f32);
        let base = f("rope.freq_base").unwrap_or(10000.0);
        let kind = g.metadata.get(&format!("{arch}.rope.scaling.type")).and_then(|v| v.as_str()).unwrap_or("none").to_string();
        let factor = f("rope.scaling.factor").filter(|v| *v > 0.0).unwrap_or(1.0);
        let freq_scale = if kind == "linear" || kind == "yarn" { 1.0 / factor } else { 1.0 };
        let n_ctx_orig = f("rope.scaling.original_context_length").or_else(|| f("context_length")).unwrap_or(4096.0);
        let (beta_fast, beta_slow) = (f("rope.scaling.yarn_beta_fast").unwrap_or(32.0), f("rope.scaling.yarn_beta_slow").unwrap_or(1.0));
        let log_mul = f("rope.scaling.yarn_log_multiplier").unwrap_or(0.0);
        // llama_context's defaults (llama-context.cpp): YaRN extrapolates fully, and its magnitude correction is
        // folded into attn_factor so that ggml's own (1 + 0.1 ln s) cancels out
        let ext_factor = if kind == "yarn" { 1.0 } else { 0.0 };
        let mut attn_factor = 1.0f32;
        if ext_factor != 0.0 {
            let gm = |s: f32, m: f32| if s <= 1.0 { 1.0 } else { 0.1 * m * ln_f32(s) + 1.0 };
            let fac = 1.0 / freq_scale;
            attn_factor = if log_mul != 0.0 {
                let m = if arch == "deepseek2" && log_mul != 1.0 { log_mul } else { 1.0 };
                gm(fac, m) / gm(fac, log_mul)
            } else {
                gm(fac, 1.0)
            };
            attn_factor *= 1.0 / (1.0 + 0.1 * ln_f32(fac));
        }
        attn_factor *= f("rope.scaling.attn_factor").unwrap_or(1.0);
        let corr_dim = |rot: f32| n_dims as f32 * ln_f32(n_ctx_orig / (rot * 2.0 * std::f32::consts::PI)) / (2.0 * ln_f32(base));
        let corr = [corr_dim(beta_fast).floor().max(0.0), corr_dim(beta_slow).ceil().min(n_dims as f32 - 1.0)];
        Rope { n_dims, base, freq_scale, ext_factor, attn_factor, corr, neox, factors, sections: None }
    }

    /// The (cos, sin) pairs of position `pos` (the device rotates with these).
    pub(crate) fn table(&self, pos: usize) -> Vec<f32> {
        self.table_multi([pos; 3])
    }

    /// The (cos, sin) pairs of a (t, h, w) position: ggml's rope_multi with is_imrope, each axis' angle advanced pair by
    /// pair and pair i taking the axis of its sector (sector = i % sum(sections): % 3 == 1 -> h, == 2 -> w, == 0 -> t,
    /// each while under 3x its section, else the fourth axis at 0). Equal axes (and the 1-D rope) are `table(t)`.
    fn table_multi(&self, p: [usize; 3]) -> Vec<f32> {
        let theta_scale = powf_f32(self.base, -2.0 / self.n_dims as f32);
        let multi = self.sections.filter(|_| !(p[0] == p[1] && p[1] == p[2]));
        let mut axes = [p[0] as f32, p[1] as f32, p[2] as f32, 0f32];
        let mut out = Vec::with_capacity(self.n_dims);
        for i0 in (0..self.n_dims).step_by(2) {
            let theta = match multi {
                None => axes[0],
                Some(s) => {
                    let sector = (i0 / 2) % s.iter().sum::<usize>().max(1);
                    if sector % 3 == 1 && sector < 3 * s[1] {
                        axes[1]
                    } else if sector % 3 == 2 && sector < 3 * s[2] {
                        axes[2]
                    } else if sector % 3 == 0 && sector < 3 * s[0] {
                        axes[0]
                    } else {
                        axes[3]
                    }
                }
            };
            let ff = self.factors.as_ref().map(|f| f[i0 / 2]).unwrap_or(1.0);
            let extrap = theta / ff;
            let interp = self.freq_scale * extrap;
            let (mut th, mut mscale) = (interp, self.attn_factor);
            if self.ext_factor != 0.0 {
                let y = ((i0 / 2) as f32 - self.corr[0]) / (self.corr[1] - self.corr[0]).max(0.001);
                let ramp = (1.0 - y.clamp(0.0, 1.0)) * self.ext_factor;
                th = interp * (1.0 - ramp) + extrap * ramp;
                mscale *= 1.0 + 0.1 * ln_f32(1.0 / self.freq_scale);
            }
            out.push(cos_f32(th) * mscale);
            out.push(sin_f32(th) * mscale);
            axes.iter_mut().for_each(|a| *a *= theta_scale);
        }
        out
    }

    /// Rotates the first n_dims values of one head's vector for position `pos`.
    fn apply(&self, x: &mut [f32], pos: usize) {
        self.apply_at(x, [pos; 3]);
    }

    /// Rotates for a (t, h, w) position (M-RoPE; the three equal for text).
    fn apply_at(&self, x: &mut [f32], p: [usize; 3]) {
        let half = self.n_dims / 2;
        for (p, cs) in self.table_multi(p).chunks_exact(2).enumerate() {
            let (a, b) = if self.neox { (p, p + half) } else { (p * 2, p * 2 + 1) };
            let (x0, x1) = (x[a], x[b]);
            x[a] = x0 * cs[0] - x1 * cs[1];
            x[b] = x0 * cs[1] + x1 * cs[0];
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
pub enum Act {
    Silu,
    ReluSqr,
}

#[derive(Clone, Copy, PartialEq)]
pub enum Gating {
    Softmax,
    Sigmoid,
}

/// A feed-forward: down(act(gate x) * up x), or down(act(up x)) without a gate.
pub struct Dense {
    pub(crate) gate: Option<QMat>,
    pub(crate) up: QMat,
    pub(crate) down: QMat,
    pub(crate) act: Act,
}

impl Dense {
    /// `forward` for several inputs, each matrix applied to all of them at once.
    fn forward_batch(&self, hs: &[Vec<f32>]) -> Vec<Vec<f32>> {
        let mut mid = self.up.matmul(hs);
        match &self.gate {
            Some(g) => {
                let gv = g.matmul(hs);
                for (m, g) in mid.iter_mut().zip(&gv) {
                    m.iter_mut().zip(g).for_each(|(u, g)| *u *= act(self.act, *g));
                }
            }
            None => mid.iter_mut().for_each(|m| m.iter_mut().for_each(|v| *v = act(self.act, *v))),
        }
        self.down.matmul(&mid)
    }

    fn forward(&self, h: &[f32]) -> Vec<f32> {
        let (mut mid, gate) = match &self.gate {
            Some(g) => {
                let mut v = QMat::mul_many(&[&self.up, g], h);
                let gv = v.pop().unwrap();
                (v.pop().unwrap(), Some(gv))
            }
            None => (self.up.mul(h), None),
        };
        match gate {
            Some(gv) => {
                mid.iter_mut().zip(&gv).for_each(|(u, g)| *u *= act(self.act, *g));
            }
            None => mid.iter_mut().for_each(|v| *v = act(self.act, *v)),
        }
        self.down.mul(&mid)
    }
}

fn act(a: Act, x: f32) -> f32 {
    match a {
        Act::Silu => silu(x),
        Act::ReluSqr => relu_sqr(x),
    }
}

pub struct Moe {
    /// the layer's index in the expert profile
    pub layer: usize,
    pub(crate) router: Vec<f32>,
    pub(crate) bias: Option<Vec<f32>>,
    pub(crate) gating: Gating,
    pub n_expert: usize,
    pub(crate) top_k: usize,
    pub(crate) w_norm: bool,
    pub(crate) w_scale: f32,
    /// Nemotron's latent MoE: experts work in a smaller space between these two projections
    pub(crate) latent: Option<(QMat, QMat)>,
    pub gate_exps: Option<Experts>,
    pub up_exps: Experts,
    pub down_exps: Experts,
    pub(crate) act: Act,
    pub(crate) shared: Option<Dense>,
    /// the shared expert's output is multiplied by the sigmoid of this row's product with the input (Qwen3.5)
    pub(crate) shared_gate: Option<Vec<f32>>,
}

impl Moe {
    /// One expert on several inputs: up (and gate), the activation, down. The batched prompt path and the remote expert
    /// host (remote.rs) both run exactly this, so an expert's outputs are the same bits wherever it is computed.
    pub(crate) fn expert_forward(&self, up: &QMat, gate: Option<&QMat>, down: &QMat, xs: &[Vec<f32>]) -> Vec<Vec<f32>> {
        let mut mid = up.matmul(xs);
        match gate {
            Some(g) => {
                let gv = g.matmul(xs);
                for (u, g) in mid.iter_mut().zip(&gv) {
                    u.iter_mut().zip(g).for_each(|(u, g)| *u *= act(self.act, *g));
                }
            }
            None => mid.iter_mut().for_each(|u| u.iter_mut().for_each(|v| *v = act(self.act, *v))),
        }
        down.matmul(&mid)
    }

    fn expert_local(&self, e: usize, xs: &[Vec<f32>]) -> Vec<Vec<f32>> {
        self.expert_forward(&self.up_exps.0[e], self.gate_exps.as_ref().map(|g| &g.0[e]), &self.down_exps.0[e], xs)
    }

    /// Experts computed here, each on its own inputs (`jobs`: an expert and the inputs of the tokens that chose it):
    /// in two parallel passes (`QMat::matmul_set`: every expert's up and gate, then every down) when all their matrices
    /// are in RAM, else one expert at a time. -> each job's outputs. The prompt path (`moe_batch`) and the device graph
    /// (the experts not on its device) both run this, so an expert's outputs are the same bits on either path.
    pub(crate) fn experts_here(&self, jobs: &[(usize, &[Vec<f32>])]) -> Vec<Vec<Vec<f32>>> {
        let fused = (|| {
            let mut first_jobs: Vec<(&QMat, &[Vec<f32>])> = Vec::new();
            for &(e, x) in jobs {
                first_jobs.push((&self.up_exps.0[e], x));
                if let Some(g) = &self.gate_exps {
                    first_jobs.push((&g.0[e], x));
                }
            }
            let mut first = QMat::matmul_set(&first_jobs)?.into_iter();
            let mids: Vec<Vec<Vec<f32>>> = jobs.iter().map(|_| {
                let mut up = first.next().unwrap();
                match self.gate_exps.as_ref().map(|_| first.next().unwrap()) {
                    Some(gv) => for (u, g) in up.iter_mut().zip(&gv) { u.iter_mut().zip(g).for_each(|(u, g)| *u *= act(self.act, *g)); },
                    None => up.iter_mut().for_each(|u| u.iter_mut().for_each(|v| *v = act(self.act, *v))),
                }
                up
            }).collect();
            let second: Vec<(&QMat, &[Vec<f32>])> = jobs.iter().zip(&mids).map(|(&(e, _), mid)| (&self.down_exps.0[e], &mid[..])).collect();
            QMat::matmul_set(&second)
        })();
        fused.unwrap_or_else(|| jobs.iter().map(|&(e, x)| self.expert_local(e, x)).collect())
    }
}

/// One projection of every expert in a layer, a matrix per expert: sliced from the stacked tensor
/// (`blk.N.ffn_up_exps.weight`), or the per-expert tensors of GGUFs converted before April 2024 (`blk.N.ffn_up.E.weight`,
/// e.g. most Mixtral 8x7B files), which llama.cpp still loads.
pub struct Experts(pub Vec<QMat>);

impl Experts {
    pub(crate) fn stacked(q: QMat, n_expert: usize) -> Experts {
        let rows = q.rows / n_expert;
        Experts((0..n_expert).map(|e| q.slice(e, rows)).collect())
    }

    /// A layer's stacked tensor `name` as a matrix per expert: sliced from the one tensor of a GGUF, or put together
    /// from a model pack's per-expert slices (`name#0`, `name#1`, ...). None when the model has neither.
    pub(crate) fn named(tensors: &HashMap<String, QMat>, name: &str, n_expert: usize) -> Option<Experts> {
        if let Some(q) = tensors.get(name) {
            return Some(Experts::stacked(q.clone(), n_expert));
        }
        (0..n_expert).map(|e| tensors.get(&format!("{name}#{e}")).cloned()).collect::<Option<Vec<_>>>().filter(|v| !v.is_empty()).map(Experts)
    }

    pub fn bytes(&self) -> u64 {
        self.0.iter().map(|q| q.data.len() as u64).sum()
    }
}

pub struct Attn {
    pub(crate) q: QMat,
    pub(crate) k: QMat,
    pub(crate) v: QMat,
    pub(crate) o: QMat,
    pub(crate) q_b: Option<Vec<f32>>,
    pub(crate) k_b: Option<Vec<f32>>,
    pub(crate) v_b: Option<Vec<f32>>,
    pub(crate) o_b: Option<Vec<f32>>,
    /// per-head RMS norms of q and k before RoPE (Qwen3)
    pub(crate) q_norm: Option<Vec<f32>>,
    pub(crate) k_norm: Option<Vec<f32>>,
    pub(crate) n_head: usize,
    pub(crate) n_kv: usize,
    pub(crate) head_dim: usize,
    /// no positions at all (Nemotron-H)
    pub(crate) rope: bool,
    /// q carries a gate per head after its query: the attention's output is multiplied by its sigmoid (Qwen3.5)
    pub(crate) gated: bool,
    pub(crate) qsa: Option<Qsa>,
    /// a sliding-window layer: query i sees keys i - window < j <= i (`attention.sliding_window_pattern`)
    pub(crate) window: Option<usize>,
}

/// QSA: past `top` cells, attention reads the blocks of `r` tokens that an indexer scores best, and the unfinished tail.
pub struct Qsa {
    q: QMat,
    k: QMat,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    r: usize,
    dim: usize,
    top: usize,
}

/// One hyper-connection mixer: the grouped norm, a low-rank gate over the streams, and the weights of the block's output
/// per stream (`inject`; the head's mixer has none).
pub struct HcMix {
    norm: Vec<f32>,
    down: QMat,
    up: QMat,
    inject: Option<QMat>,
}

/// The n-gram embedding: hashes of the last tokens pick rows of one big table, and a gated value plus a dilated causal
/// conv of it add to the residual streams.
pub struct Ple {
    table: QMat,
    key: QMat,
    value: QMat,
    norm_key: Vec<f32>,
    norm_query: Vec<f32>,
    norm_conv: Vec<f32>,
    conv: Vec<f32>,
    kern: usize,
    gram: usize,
    per_gram: usize,
    eos: u64,
    /// the token a picture's cell hashes as (ple.image_token_id; EOS for files without the key, as llama.cpp)
    image: u64,
    /// whether the file names ple.image_token_id
    has_image: bool,
    mult: Vec<u64>,
    offsets: Vec<u64>,
    vocabs: Vec<u64>,
}

/// DeepSeek's multi-head latent attention, with the K and V up-projections absorbed (as llama.cpp's is_mla path):
/// the cache holds the normalized latent (kv_lora values) and the shared rotary key per position.
pub struct Mla {
    q_a: Option<(QMat, Vec<f32>)>,
    q_b: QMat,
    kv_a: QMat,
    kv_norm: Vec<f32>,
    k_b: QMat,
    v_b: QMat,
    o: QMat,
    n_head: usize,
    nope: usize,
    rope_dim: usize,
    kv_lora: usize,
    v_dim: usize,
    kq_scale: f32,
}

pub struct Mamba {
    ssm_in: QMat,
    conv_w: Vec<f32>,
    conv_b: Vec<f32>,
    dt_b: Vec<f32>,
    a: Vec<f32>,
    d: Vec<f32>,
    ssm_norm: Vec<f32>,
    ssm_out: QMat,
}

/// The gated delta net of Qwen3.5 (llama.cpp's build_layer_attn_linear): per value head, a matrix state that decays,
/// takes a delta rule step toward the value for the key, and is read by the query.
pub struct Gdn {
    qkv: QMat,
    z: QMat,
    alpha: QMat,
    beta: QMat,
    conv_w: Vec<f32>,
    dt_b: Vec<f32>,
    a: Vec<f32>,
    ssm_norm: Vec<f32>,
    ssm_out: QMat,
    /// the output gate: sigmoid in Qwen3.8, silu in Qwen3.5
    z_sigmoid: bool,
}

pub enum Block {
    Mamba(Mamba),
    Gdn(Gdn),
    Attn(Attn),
    Mla(Mla),
    Dense(Dense),
    Moe(Moe),
}

pub struct Layer {
    pub parts: Vec<(Vec<f32>, Block)>,
    /// hyper-connections' mixers before the two blocks: `parts`' norms are then empty
    pub(crate) hc: Option<[HcMix; 2]>,
    pub(crate) ple: Option<Ple>,
}

pub struct Model {
    pub arch: String,
    pub n_embd: usize,
    d_inner: usize,
    d_state: usize,
    n_ssm_head: usize,
    n_group: usize,
    d_conv: usize,
    pub(crate) eps: f32,
    pub(crate) rope: Option<Rope>,
    /// Llama 4 / Mistral 3 attention temperature: (scale, floor) - q *= 1 + scale * ln(floor(pos / floor) + 1)
    pub(crate) attn_temp: Option<(f32, f32)>,
    pub stops: Vec<u32>,
    pub(crate) embd: QMat,
    pub(crate) out_norm: Vec<f32>,
    pub(crate) output: QMat,
    /// streams of the hyper-connections (0: none) and the mixer that ends them
    hc: usize,
    hc_head: Option<HcMix>,
    pub layers: Vec<Layer>,
    /// the expert profile's shape: one row per layer, `profile_experts` columns
    pub profile_experts: usize,
    /// how often each (layer, expert) was routed to, for the expert profile
    pub heat: Vec<AtomicU32>,
    /// Ask the OS for every chosen expert's pages at once, before multiplying (`--resident-experts` turns it on): the
    /// experts not in RAM are then read from disk in parallel instead of one page fault at a time.
    pub prefetch: AtomicBool,
    /// Another machine's memory as an expert tier (remote.rs): set by --remote-experts.
    pub remote: Option<crate::remote::Remote>,
    /// Inkling 2 (model/inkling.rs): its layers are not `layers`' blocks
    pub(crate) ink: Option<Box<inkling::Inkling>>,
    /// From a model pack: its expert records' (layer, expert) in file order, so the device and RAM tiers are each one
    /// run of the file. Empty from a GGUF.
    pub file_order: Vec<(usize, usize)>,
    /// From a model pack: the whole mapped file, for read-ahead over a tier's run.
    pub file_map: Option<&'static [u8]>,
    /// The loop (Avarta, the Workshop's `LoopSpec`): blocks start..end run again with the same weights
    pub(crate) loop_: Option<Loop>,
    /// How many passes the loop runs (`--loop-passes`): 0 is the model's own count, 1 the base alone
    pub loop_passes: std::sync::atomic::AtomicUsize,
    /// How the attention caches store keys and values (`--kv`; kvcache.rs), set before any state is made
    pub kv_type: KvType,
}

/// A loop over the core blocks, as the Workshop trains it (crates/strata-workshop/src/model.rs `LoopSpec`): pass 1 is
/// the base's own; every later pass p takes the core's output x, runs blocks start..end again to y (with its own
/// attention cache), and keeps `x + g_p * (y - x)`, g_p one value per hidden channel (`loop.gate.<p>`).
pub(crate) struct Loop {
    pub start: usize,
    pub end: usize,
    pub passes: usize,
    pub gates: Vec<Vec<f32>>,
}

/// One step of a forward pass: a layer in a pass of the loop (0 is the base's pass), or the mixing after an extra pass.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Step {
    Layer(usize, usize),
    /// before an extra pass: keep the hidden state it starts from
    Save,
    /// after extra pass p: x = saved + g_p * (x - saved)
    Mix(usize),
}

/// Per-conversation state: per layer the attention cache (K, V - or MLA's latent and rotary key), and the Mamba
/// layers' conv window and SSM state.
pub struct State {
    pub pos: usize,
    kv: HashMap<usize, (Vec<f32>, Vec<f32>)>,
    /// per attention slot: keys and values (kvcache.rs)
    kvs: HashMap<usize, (KvStore, KvStore)>,
    conv: HashMap<usize, Vec<f32>>,
    ssm: HashMap<usize, Vec<f32>>,
    /// per QSA layer: the unfinished block's raw keys, and the finished blocks' keys
    idx: HashMap<usize, (Vec<f32>, Vec<f32>)>,
    ple_win: Vec<f32>,
    prev: Vec<u32>,
    /// the cells' rotary positions when a request carries pictures (qwen4exp's M-RoPE, mrope.rs); None: the identity
    pub mrope: Option<crate::mrope::MPos>,
    /// Inkling's cache slots
    ink: Vec<InkSlot>,
}

/// What `State::rollback` returns to: the recurrent parts copied (conv windows, SSM / delta-net states, the QSA index,
/// the per-layer embedding's window and history), and the position, to which the attention caches are cut back.
pub struct Checkpoint {
    pos: usize,
    conv: HashMap<usize, Vec<f32>>,
    ssm: HashMap<usize, Vec<f32>>,
    idx: HashMap<usize, (Vec<f32>, Vec<f32>)>,
    ple_win: Vec<f32>,
    prev: Vec<u32>,
    ink_hist: Vec<Vec<f32>>,
}

impl State {
    pub fn checkpoint(&self) -> Checkpoint {
        Checkpoint { pos: self.pos, conv: self.conv.clone(), ssm: self.ssm.clone(), idx: self.idx.clone(),
                     ple_win: self.ple_win.clone(), prev: self.prev.clone(),
                     ink_hist: self.ink.iter().map(|s| s.hist.clone()).collect() }
    }

    /// Back to the checkpoint: the tokens after it are forgotten. Each attention cache holds the same number of values
    /// per token, so it is cut at the checkpoint's share of its length.
    pub fn rollback(&mut self, ck: Checkpoint) {
        if self.pos > 0 && ck.pos < self.pos {
            for (k, v) in self.kv.values_mut() {
                k.truncate(k.len() / self.pos * ck.pos);
                v.truncate(v.len() / self.pos * ck.pos);
            }
            for (k, v) in self.kvs.values_mut() {
                k.cut(ck.pos);
                v.cut(ck.pos);
            }
            for s in self.ink.iter_mut() {
                s.cut(self.pos, ck.pos);
            }
        }
        self.pos = ck.pos;
        self.conv = ck.conv;
        self.ssm = ck.ssm;
        self.idx = ck.idx;
        self.ple_win = ck.ple_win;
        self.prev = ck.prev;
        for (s, h) in self.ink.iter_mut().zip(ck.ink_hist) {
            s.hist = h;
        }
    }
}

fn arr_u64(g: &Gguf, key: &str, i: usize) -> u64 {
    match g.metadata.get(key) {
        Some(serde_json::Value::Array(a)) => a.get(i).and_then(|v| v.as_u64()).unwrap_or(0),
        Some(v) => v.as_u64().unwrap_or(0),
        None => 0,
    }
}

/// Newer qwen4exp GGUFs (llama.cpp 72a780e6, AtomicChat's Qwen4-35B-A3B) store pairs of matrices that read the same
/// input as one tensor, rows of the first then rows of the second: `attn_qkv_gate` = attn_qkv | attn_gate (z, the last
/// d_state x dt_rank rows), `ssm_beta_alpha` = ssm_beta | ssm_alpha (n_v_heads rows each), `hc_{attn,ffn}_down_inject`
/// = hc_*_down | hc_*_inject (the last hyper_connection.count rows). Both forms scale alike (1/hc on down and inject),
/// so the parts are the separate tensors exactly: they are put back under the separate names.
fn unfuse_qwen4exp(g: &Gguf, tensors: &mut HashMap<String, QMat>) -> Result<(), String> {
    let key = |n: &str| g.u64(&format!("qwen4exp.{n}")).map(|v| v as usize);
    let hc = key("hyper_connection.count");
    let n_z = key("ssm.state_size").zip(key("ssm.time_step_rank")).map(|(a, b)| a * b);
    let fused: Vec<String> = tensors.keys().filter(|n| {
        n.ends_with(".attn_qkv_gate.weight") || n.ends_with(".ssm_beta_alpha.weight") || n.ends_with("_down_inject.weight")
    }).cloned().collect();
    for name in fused {
        let t = tensors[&name].clone();
        let (a, b, n_b) = if let Some(p) = name.strip_suffix(".attn_qkv_gate.weight") {
            (format!("{p}.attn_qkv.weight"), format!("{p}.attn_gate.weight"), n_z.ok_or("ssm.state_size or ssm.time_step_rank is missing")?)
        } else if let Some(p) = name.strip_suffix(".ssm_beta_alpha.weight") {
            (format!("{p}.ssm_beta.weight"), format!("{p}.ssm_alpha.weight"), t.rows / 2)
        } else if let Some(p) = name.strip_suffix(".hc_attn_down_inject.weight") {
            (format!("{p}.hc_attn_down.weight"), format!("{p}.hc_attn_inject.weight"), hc.ok_or("hyper_connection.count is missing")?)
        } else if let Some(p) = name.strip_suffix(".hc_ffn_down_inject.weight") {
            (format!("{p}.hc_ffn_down.weight"), format!("{p}.hc_ffn_inject.weight"), hc.ok_or("hyper_connection.count is missing")?)
        } else {
            continue;
        };
        if n_b >= t.rows {
            return Err(format!("{name}: {} rows cannot hold a {n_b}-row second part", t.rows));
        }
        let n_a = t.rows - n_b;
        tensors.insert(a, t.rows_range(0, n_a).map_err(|e| format!("{name}: {e}"))?);
        tensors.insert(b, t.rows_range(n_a, n_b).map_err(|e| format!("{name}: {e}"))?);
        tensors.remove(&name);
    }
    Ok(())
}

pub const ARCHS: &[&str] = &["nemotron_h_moe", "nemotron_h", "llama", "mistral3", "qwen3", "qwen3moe", "deepseek2", "qwen35moe", "qwen4exp", "inkling2", "inkling2_loop"];

impl Model {
    /// Loads the GGUF (memory-mapped); with a pack, its float tensors replace the GGUF's. Also returns how many
    /// tensors came from the pack.
    pub fn load(first: &Path, pack: Option<&crate::pack::Pack>) -> Result<(Model, usize), String> {
        let aipac = matches!(first.extension().and_then(|e| e.to_str()), Some("kosha" | "am2aipac"));
        if aipac && pack.is_some() {
            return Err("--pack (a strata pack folder) goes with a GGUF, not with a Kosha model pack".into());
        }
        let (g, mut tensors, offsets, file_order, file_map) = if aipac { open_aipac(first)? } else { open_gguf(first)? };
        if g.metadata.contains_key("prism.hadamard.version") {
            return Err("this GGUF holds Hadamard-folded experts (PRISM, Strata 0.2): they compute only on Strata 0.2's engine".into());
        }
        let from_pack = match pack {
            Some(p) => p.apply(&mut tensors, &offsets)?,
            None => 0,
        };
        let arch = g.architecture().unwrap_or("").to_string();
        if arch == "qwen4exp" {
            unfuse_qwen4exp(&g, &mut tensors)?;
        }
        if !ARCHS.contains(&arch.as_str()) {
            return Err(format!("this engine runs {} models, not {arch}", ARCHS.join(", ")));
        }
        if arch.starts_with("inkling2") {
            let ink = inkling::Inkling::load(&g, &arch, &tensors)?;
            let take = |name: &str| tensors.get(name).cloned().ok_or_else(|| format!("tensor {name} is missing"));
            let n_embd = g.u64(&format!("{arch}.embedding_length")).ok_or("embedding_length is missing")? as usize;
            let eps = g.metadata.get(&format!("{arch}.attention.layer_norm_rms_epsilon")).and_then(|v| v.as_f64()).ok_or("layer_norm_rms_epsilon is missing")? as f32;
            let mut stops = vec![];
            for key in ["tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id", "tokenizer.ggml.eom_token_id"] {
                if let Some(v) = g.u64(key) {
                    if !stops.contains(&(v as u32)) {
                        stops.push(v as u32);
                    }
                }
            }
            let profile_experts = ink.n_expert();
            let n_layer = g.u64(&format!("{arch}.block_count")).unwrap_or(0) as usize;
            return Ok((Model {
                n_embd, d_inner: 0, d_state: 0, n_ssm_head: 0, n_group: 1, d_conv: 0, eps, rope: None, attn_temp: None, stops,
                embd: take("token_embd.weight")?, out_norm: take("output_norm.weight")?.all_f32(), output: take("output.weight")?,
                hc: 0, hc_head: None, layers: vec![],
                heat: (0..n_layer * profile_experts).map(|_| AtomicU32::new(0)).collect(),
                prefetch: AtomicBool::new(false), remote: None, profile_experts, ink: Some(Box::new(ink)), arch, file_order, file_map,
                loop_: None, loop_passes: Default::default(), kv_type: KvType::default(),
            }, from_pack));
        }
        let k = |n: &str| format!("{arch}.{n}");
        let u = |n: &str| g.u64(&k(n)).ok_or_else(|| format!("{} is missing", k(n)));
        let fl = |n: &str| g.metadata.get(&k(n)).and_then(|v| v.as_f64()).map(|v| v as f32);
        let take = |name: &str| tensors.get(name).cloned().ok_or_else(|| format!("tensor {name} is missing"));
        let opt = |name: &str| tensors.get(name).cloned();
        let vecf = |name: &str| take(name).map(|t| t.all_f32());
        let optf = |name: &str| opt(name).map(|t| t.all_f32());
        // an MTP file's draft block counts in block_count, and the forward pass does not run it
        let n_layer = (u("block_count")? - u("nextn_predict_layers").unwrap_or(0)) as usize;
        let n_embd = u("embedding_length")? as usize;
        let eps = fl("attention.layer_norm_rms_epsilon").unwrap_or(1e-5);
        let w_scale = fl("expert_weights_scale").unwrap_or(0.0);
        let w_norm_meta = g.metadata.get(&k("expert_weights_norm")).and_then(|v| v.as_bool());
        let gating = match u("expert_gating_func").unwrap_or(1) {
            2 => Gating::Sigmoid,
            _ => Gating::Softmax,
        };
        let nemotron = arch.starts_with("nemotron_h");
        let qwen4 = arch == "qwen4exp";
        let qwen35 = arch == "qwen35moe" || qwen4;
        let hc = if qwen4 { u("hyper_connection.count")? as usize } else { 0 };
        let mixer = |n: &str, d: &str, up: &str, inj: Option<String>| -> Result<HcMix, String> {
            Ok(HcMix { norm: vecf(n)?, down: take(d)?, up: take(up)?, inject: inj.map(|i| take(&i)).transpose()? })
        };
        let ple_layer = if qwen4 { Some(arr_u64(&g, &k("ple.layers"), 0) as usize) } else { None };
        let full_attn = u("full_attention_interval").unwrap_or(4).max(1) as usize;
        // sliding-window layers (qwen3 from the Workshop's `context` copy; llama.cpp's keys): a window per layer
        let swa: Vec<bool> = match g.metadata.get(&k("attention.sliding_window_pattern")) {
            Some(serde_json::Value::Array(a)) if arch == "qwen3" || arch == "qwen3moe" =>
                a.iter().map(|v| v.as_bool().unwrap_or_else(|| v.as_u64().unwrap_or(0) != 0)).collect(),
            _ => vec![],
        };
        let swa_window = if swa.iter().any(|s| *s) {
            if swa.len() != n_layer {
                return Err(format!("{arch}: the sliding-window pattern has {} entries for {n_layer} layers", swa.len()));
            }
            match u("attention.sliding_window")? as usize {
                0 => return Err(format!("{arch}: attention.sliding_window is 0")),
                w => Some(w),
            }
        } else {
            None
        };
        let mut layers = Vec::with_capacity(n_layer);
        let mut max_expert = 0usize;
        let dense_lead = u("leading_dense_block_count").unwrap_or(0) as usize;
        for l in 0..n_layer {
            let p = |n: &str| format!("blk.{l}.{n}");
            let n_head = arr_u64(&g, &k("attention.head_count"), l) as usize;
            let n_kv = arr_u64(&g, &k("attention.head_count_kv"), l) as usize;
            let head_dim = u("attention.key_length").map(|v| v as usize).unwrap_or(if n_head > 0 { n_embd / n_head } else { 0 });
            let attn = |rope: bool| -> Result<Block, String> {
                Ok(Block::Attn(Attn {
                    q: take(&p("attn_q.weight"))?, k: take(&p("attn_k.weight"))?, v: take(&p("attn_v.weight"))?,
                    o: take(&p("attn_output.weight"))?, q_b: optf(&p("attn_q.bias")), k_b: optf(&p("attn_k.bias")),
                    v_b: optf(&p("attn_v.bias")), o_b: optf(&p("attn_output.bias")), q_norm: optf(&p("attn_q_norm.weight")),
                    k_norm: optf(&p("attn_k_norm.weight")), n_head, n_kv, head_dim, rope, gated: qwen35,
                    window: if swa.get(l) == Some(&true) { swa_window } else { None },
                    qsa: match arr_u64(&g, &k("attention.compress_ratios"), l) as usize {
                        0 => None,
                        r => Some(Qsa {
                            q: take(&p("indexer.q_proj.weight"))?, k: take(&p("indexer.k_proj.weight"))?,
                            q_norm: vecf(&p("indexer.q_norm.weight"))?, k_norm: vecf(&p("indexer.k_norm.weight"))?, r,
                            dim: u("attention.indexer.key_length")? as usize, top: u("attention.indexer.top_k")? as usize,
                        }),
                    },
                }))
            };
            // the feed-forward of a layer that has one: experts when there is a router, else dense
            let ffn = |act_: Act, max_expert: &mut usize| -> Result<Block, String> {
                let Some(router) = opt(&p("ffn_gate_inp.weight")) else {
                    return Ok(Block::Dense(Dense { gate: opt(&p("ffn_gate.weight")), up: take(&p("ffn_up.weight"))?, down: take(&p("ffn_down.weight"))?, act: act_ }));
                };
                let n_expert = router.rows;
                *max_expert = (*max_expert).max(n_expert);
                // the experts' projections, stacked or one tensor per expert
                let role = |r: &str| -> Result<Option<Experts>, String> {
                    if let Some(x) = Experts::named(&tensors, &p(&format!("ffn_{r}_exps.weight")), n_expert) {
                        return Ok(Some(x));
                    }
                    if opt(&p(&format!("ffn_{r}.0.weight"))).is_none() {
                        return Ok(None);
                    }
                    (0..n_expert).map(|e| take(&p(&format!("ffn_{r}.{e}.weight")))).collect::<Result<Vec<_>, _>>().map(|v| Some(Experts(v)))
                };
                let up_exps = role("up")?.ok_or_else(|| format!("layer {l}: no up projection for its experts"))?;
                let down_exps = role("down")?.ok_or_else(|| format!("layer {l}: no down projection for its experts"))?;
                let gate_exps = role("gate")?;
                let shared = match opt(&p("ffn_up_shexp.weight")) {
                    Some(up) => Some(Dense { gate: opt(&p("ffn_gate_shexp.weight")), up, down: take(&p("ffn_down_shexp.weight"))?, act: act_ }),
                    None => None,
                };
                let latent = match (opt(&p("ffn_latent_down.weight")), opt(&p("ffn_latent_up.weight"))) {
                    (Some(a), Some(b)) => Some((a, b)),
                    _ => None,
                };
                if opt(&p("ffn_gate_up_exps.weight")).is_some() {
                    return Err(format!("layer {l}: merged gate_up experts are not supported yet"));
                }
                Ok(Block::Moe(Moe {
                    layer: l, router: router.all_f32(), bias: optf(&p("exp_probs_b.bias")),
                    gating: if nemotron { Gating::Sigmoid } else if arch == "deepseek2" { gating } else { Gating::Softmax },
                    n_expert, top_k: arr_u64(&g, &k("expert_used_count"), l) as usize,
                    // llama.cpp: the llama family always renormalizes the chosen experts' weights
                    w_norm: if matches!(arch.as_str(), "llama" | "mistral3" | "qwen3moe" | "qwen35moe" | "qwen4exp") { true } else { w_norm_meta.unwrap_or(false) },
                    w_scale, latent, gate_exps, up_exps, down_exps, act: act_, shared,
                    shared_gate: optf(&p("ffn_gate_inp_shexp.weight")),
                }))
            };
            let mut parts = Vec::new();
            if nemotron {
                // one block per layer: recurrent with neither heads nor a feed-forward, attention with KV heads
                let norm = vecf(&p("attn_norm.weight"))?;
                let ff = arr_u64(&g, &k("feed_forward_length"), l) as usize;
                let block = if n_kv == 0 && ff == 0 {
                    Block::Mamba(Mamba {
                        ssm_in: take(&p("ssm_in.weight"))?, conv_w: vecf(&p("ssm_conv1d.weight"))?, conv_b: vecf(&p("ssm_conv1d.bias"))?,
                        dt_b: vecf(&p("ssm_dt.bias"))?, a: vecf(&p("ssm_a"))?, d: vecf(&p("ssm_d"))?,
                        ssm_norm: vecf(&p("ssm_norm.weight"))?, ssm_out: take(&p("ssm_out.weight"))?,
                    })
                } else if ff == 0 {
                    attn(false)?
                } else {
                    ffn(Act::ReluSqr, &mut max_expert)?
                };
                parts.push((norm, block));
            } else if arch == "deepseek2" {
                let rope_dim = u("rope.dimension_count")? as usize;
                let k_mla = u("attention.key_length_mla").or_else(|_| u("attention.key_length"))? as usize;
                let v_dim = u("attention.value_length_mla").or_else(|_| u("attention.value_length"))? as usize;
                let kv_lora = u("attention.kv_lora_rank")? as usize;
                let q_a = match opt(&p("attn_q_a.weight")) {
                    Some(a) => Some((a, vecf(&p("attn_q_a_norm.weight"))?)),
                    None => None,
                };
                let q_b = if q_a.is_some() { take(&p("attn_q_b.weight"))? } else { take(&p("attn_q.weight"))? };
                if opt(&p("attn_k_b.weight")).is_none() {
                    return Err("this deepseek2 GGUF has the old attn_kv_b tensor; re-convert it with a llama.cpp from 2025 or later".into());
                }
                // llama.cpp's deepseek2 graph pre-scales kq by YaRN's magnitude, as DeepSeek's reference does
                let fs = 1.0 / fl("rope.scaling.factor").filter(|v| *v > 0.0).unwrap_or(1.0);
                let rope_tmp = Rope::from_gguf(&g, &arch, rope_dim, false, None);
                let af_org = rope_tmp.attn_factor * (1.0 + 0.1 * ln_f32(1.0 / fs));
                let mscale = af_org * (1.0 + 0.1 * fl("rope.scaling.yarn_log_multiplier").unwrap_or(0.0) * ln_f32(1.0 / fs));
                parts.push((vecf(&p("attn_norm.weight"))?, Block::Mla(Mla {
                    q_a, q_b, kv_a: take(&p("attn_kv_a_mqa.weight"))?, kv_norm: vecf(&p("attn_kv_a_norm.weight"))?,
                    k_b: take(&p("attn_k_b.weight"))?, v_b: take(&p("attn_v_b.weight"))?, o: take(&p("attn_output.weight"))?,
                    n_head, nope: k_mla - rope_dim, rope_dim, kv_lora, v_dim, kq_scale: mscale * mscale / (k_mla as f32).sqrt(),
                })));
                let f = if l < dense_lead {
                    Block::Dense(Dense { gate: opt(&p("ffn_gate.weight")), up: take(&p("ffn_up.weight"))?, down: take(&p("ffn_down.weight"))?, act: Act::Silu })
                } else {
                    ffn(Act::Silu, &mut max_expert)?
                };
                parts.push((vecf(&p("ffn_norm.weight"))?, f));
            } else if qwen35 {
                let block = if (l + 1) % full_attn == 0 {
                    attn(true)?
                } else {
                    Block::Gdn(Gdn {
                        qkv: take(&p("attn_qkv.weight"))?, z: take(&p("attn_gate.weight"))?, alpha: take(&p("ssm_alpha.weight"))?,
                        beta: take(&p("ssm_beta.weight"))?, conv_w: vecf(&p("ssm_conv1d.weight"))?, dt_b: vecf(&p("ssm_dt.bias"))?,
                        a: vecf(&p("ssm_a"))?, ssm_norm: vecf(&p("ssm_norm.weight"))?, ssm_out: take(&p("ssm_out.weight"))?, z_sigmoid: qwen4,
                    })
                };
                let norm = |n: &str| if qwen4 { Ok(vec![]) } else { vecf(&p(n)) };
                parts.push((norm("attn_norm.weight")?, block));
                parts.push((norm("post_attention_norm.weight")?, ffn(Act::Silu, &mut max_expert)?));
            } else {
                parts.push((vecf(&p("attn_norm.weight"))?, attn(true)?));
                parts.push((vecf(&p("ffn_norm.weight"))?, ffn(Act::Silu, &mut max_expert)?));
            }
            let hc_layer = if qwen4 {
                Some([
                    mixer(&p("hc_attn_norm.weight"), &p("hc_attn_down.weight"), &p("hc_attn_up.weight"), Some(p("hc_attn_inject.weight")))?,
                    mixer(&p("hc_ffn_norm.weight"), &p("hc_ffn_down.weight"), &p("hc_ffn_up.weight"), Some(p("hc_ffn_inject.weight")))?,
                ])
            } else {
                None
            };
            let ple = if ple_layer == Some(l) {
                let list = |n: &str, c: usize| (0..c).map(|i| arr_u64(&g, &k(n), i)).collect::<Vec<u64>>();
                let (gram, per_gram) = (u("ple.ngram_size")? as usize, u("ple.heads_per_ngram")? as usize);
                let n_heads = (gram - 1) * per_gram;
                Some(Ple {
                    table: take("per_layer_token_embd.weight")?, key: take(&p("ple_key.weight"))?, value: take(&p("ple_value.weight"))?,
                    norm_key: vecf(&p("ple_norm_key.weight"))?, norm_query: vecf(&p("ple_norm_query.weight"))?,
                    norm_conv: vecf(&p("ple_norm_conv.weight"))?, conv: vecf(&p("ple_conv1d.weight"))?,
                    kern: u("ple.conv_kernel")? as usize, gram, per_gram, eos: u("ple.eos_token_id")?,
                    image: u("ple.image_token_id").ok().filter(|&v| v != 0).map_or_else(|| u("ple.eos_token_id"), Ok)?,
                    has_image: u("ple.image_token_id").ok().is_some_and(|v| v != 0),
                    mult: list("ple.layer_multipliers", gram), offsets: list("ple.head_offsets", n_heads),
                    vocabs: list("ple.head_vocab_sizes", n_heads),
                })
            } else {
                None
            };
            layers.push(Layer { parts, hc: hc_layer, ple });
        }
        let rope = if nemotron {
            None
        } else {
            // llama.cpp's default n_rot is the head size (attention.key_length when given), not n_embd / n_head
            let n_head0 = arr_u64(&g, &k("attention.head_count"), 0).max(1) as usize;
            let head_k = u("attention.key_length").map(|v| v as usize).unwrap_or(n_embd / n_head0);
            let n_rot = u("rope.dimension_count").map(|v| v as usize).unwrap_or(head_k);
            // llama.cpp's rope types: NORM (adjacent pairs) for the llama family and deepseek2, NEOX (halves) for Qwen
            let neox = arch.starts_with("qwen");
            let mut r = Rope::from_gguf(&g, &arch, n_rot, neox, optf("rope_freqs.weight"));
            // qwen4exp's interleaved M-RoPE (llama.cpp LLAMA_ROPE_TYPE_IMROPE): text keeps t = h = w, so it rotates as the
            // 1-D rope; a picture's cells differ in h and w (GENI, mrope.rs)
            if qwen4 && g.metadata.contains_key(&k("rope.dimension_sections")) {
                r.sections = Some(std::array::from_fn(|i| arr_u64(&g, &k("rope.dimension_sections"), i) as usize));
            }
            Some(r)
        };
        let attn_temp = match fl("attention.temperature_scale") {
            Some(s) if s != 0.0 && (arch == "mistral3" || arch == "deepseek2") => {
                let floor = fl("rope.scaling.original_context_length").ok_or("attention.temperature_scale needs rope.scaling.original_context_length")?;
                Some((s, floor))
            }
            _ => None,
        };
        let mut stops = vec![];
        for key in ["tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id", "tokenizer.ggml.eom_token_id"] {
            if let Some(v) = g.u64(key) {
                if !stops.contains(&(v as u32)) {
                    stops.push(v as u32);
                }
            }
        }
        let embd = take("token_embd.weight")?;
        let output = opt("output.weight").unwrap_or_else(|| embd.clone());
        let loop_ = match u("loop.count") {
            Ok(passes) => {
                let (start, end, passes) = (u("loop.start")? as usize, u("loop.end")? as usize, passes as usize);
                if !matches!(arch.as_str(), "qwen3" | "qwen3moe" | "llama") {
                    return Err(format!("{arch}: a loop runs on qwen3, qwen3moe and llama models here"));
                }
                if start >= end || end > n_layer || !(2..=16).contains(&passes) {
                    return Err(format!("{arch}: invalid loop: blocks {start}..{end} of {n_layer}, {passes} passes"));
                }
                let gates = (1..passes).map(|p| vecf(&format!("loop.gate.{p}"))).collect::<Result<Vec<_>, _>>()?;
                if let Some(g) = gates.iter().find(|g| g.len() != n_embd) {
                    return Err(format!("{arch}: a loop gate has {} values, the hidden size is {n_embd}", g.len()));
                }
                Some(Loop { start, end, passes, gates })
            }
            Err(_) => None,
        };
        let profile_experts = (u("expert_count").unwrap_or(0) as usize).max(max_expert);
        let hc_head = if qwen4 { Some(mixer("output_hc_norm.weight", "output_hc_down.weight", "output_hc_up.weight", None)?) } else { None };
        Ok((Model {
            n_embd,
            d_inner: u("ssm.inner_size").unwrap_or(0) as usize, d_state: u("ssm.state_size").unwrap_or(0) as usize,
            n_ssm_head: u("ssm.time_step_rank").unwrap_or(0) as usize, n_group: u("ssm.group_count").unwrap_or(1) as usize,
            d_conv: u("ssm.conv_kernel").unwrap_or(0) as usize, eps, rope, attn_temp, stops,
            embd, out_norm: optf("output_norm.weight").unwrap_or_default(), output, hc, hc_head,
            heat: (0..n_layer * profile_experts).map(|_| AtomicU32::new(0)).collect(),
            prefetch: AtomicBool::new(false),
            remote: None, ink: None, file_order, file_map,
            profile_experts, layers, arch, loop_, loop_passes: Default::default(), kv_type: KvType::default(),
        }, from_pack))
    }

    pub fn new_state(&self) -> State {
        State { pos: 0, kv: HashMap::new(), kvs: HashMap::new(), conv: HashMap::new(), ssm: HashMap::new(), idx: HashMap::new(), ple_win: vec![], prev: vec![], mrope: None,
                ink: self.ink.as_ref().map_or(vec![], |i| vec![InkSlot::default(); i.n_slots()]) }
    }

    /// The loop's passes this request runs (1: the base alone), within the model's own count.
    pub fn passes(&self) -> usize {
        self.loop_.as_ref().map_or(1, |l| match self.loop_passes.load(std::sync::atomic::Ordering::Relaxed) {
            0 => l.passes,
            n => n.min(l.passes),
        })
    }

    /// The order a token goes through the layers: every layer once, and after the loop's last block the core again
    /// for each extra pass, between a save and a mix.
    pub(crate) fn schedule(&self) -> Vec<Step> {
        let mut s = Vec::with_capacity(self.layers.len());
        for l in 0..self.layers.len() {
            s.push(Step::Layer(l, 0));
            if let Some(lp) = self.loop_.as_ref().filter(|lp| lp.end == l + 1) {
                for p in 1..self.passes() {
                    s.push(Step::Save);
                    s.extend((lp.start..lp.end).map(|j| Step::Layer(j, p)));
                    s.push(Step::Mix(p));
                }
            }
        }
        s
    }

    /// `x = saved + g_p * (x - saved)`
    fn mix(&self, p: usize, saved: &[f32], x: &mut [f32]) {
        let g = &self.loop_.as_ref().expect("a loop").gates[p - 1];
        for ((x, s), g) in x.iter_mut().zip(saved).zip(g) {
            *x = s + g * (*x - s);
        }
    }

    /// Whether `forward_embd` takes input rows (GENI's pictures): Inkling 2, and Drishti's qwen3 / qwen3moe (Mula,
    /// the loop included), whose embedding rows enter the blocks as they are (no scale, no token norm).
    pub fn takes_rows(&self) -> bool {
        self.ink.is_some() || self.hc == 0 && matches!(self.arch.as_str(), "qwen3" | "qwen3moe") || self.arch == "qwen4exp"
    }

    /// The token a qwen4exp picture's cells carry in the prompt and hash as in the per-layer embedding
    /// (ple.image_token_id), when the file names it.
    pub fn image_token(&self) -> Option<u32> {
        self.layers.iter().find_map(|l| l.ple.as_ref()).filter(|p| p.has_image).map(|p| p.image as u32)
    }

    /// The per-layer embedding's stand-in token for a picture's cell (EOS without ple.image_token_id, as llama.cpp).
    fn ple_image(&self) -> u32 {
        self.layers.iter().find_map(|l| l.ple.as_ref()).map_or(0, |p| p.image as u32)
    }

    /// Several input rows (a picture's run of cells) through a qwen4exp at once, as `forward_embd` row by row computes
    /// them: -> the logits after the last.
    pub fn forward_embd_batch(&self, st: &mut State, rows: Vec<Vec<f32>>) -> Vec<f32> {
        if self.hc == 0 {
            let mut logits = vec![];
            for r in rows {
                logits = self.forward_embd(st, r);
            }
            return logits;
        }
        let toks = vec![self.ple_image(); rows.len()];
        self.forward_hc_batch(st, rows, &toks, false).pop().expect("a row")
    }

    /// One input row (an image row from the encoder, `n_embd` wide) through the model in place of a token: Inkling's
    /// skips the token norm, as llama.cpp's inkling2 graph does for embeddings (`if (ubatch.token)`); a qwen3's goes
    /// where the token's embedding row would, at the next position (Drishti's projector rows).
    pub fn forward_embd(&self, st: &mut State, row: Vec<f32>) -> Vec<f32> {
        assert!(self.takes_rows(), "forward_embd: a model that takes rows");
        assert_eq!(row.len(), self.n_embd, "an input row is n_embd wide");
        if self.hc > 0 {
            // qwen4exp: the row starts the hyper-connection streams where the token's embedding would, and the
            // per-layer embedding hashes the cell as ple.image_token_id (llama.cpp's qwen4exp PLE input, Strata's ids)
            return self.forward_hc(st, row, self.ple_image());
        }
        let Some(ink) = self.ink.as_ref() else { return self.forward_x(st, row) };
        let logits = ink.forward(self, &mut st.ink, st.pos, row);
        st.pos += 1;
        logits
    }

    /// One token through the model: the logits of the next one.
    pub fn forward(&self, st: &mut State, token: u32) -> Vec<f32> {
        if let Some(ink) = &self.ink {
            let logits = ink.forward(self, &mut st.ink, st.pos, ink.embed(self, token));
            st.pos += 1;
            return logits;
        }
        if self.hc > 0 {
            return self.forward_hc(st, self.embd.row(token as usize), token);
        }
        self.forward_x(st, self.embd.row(token as usize))
    }

    /// An input row (a token's embedding, or a picture's row) through the blocks at the next position.
    fn forward_x(&self, st: &mut State, x: Vec<f32>) -> Vec<f32> {
        let mut x = x;
        // AM2_DEBUG_LAYERS=1: a checksum of the hidden state after each block, to compare devices (CPU vs a GPU)
        let dbg = std::env::var_os("AM2_DEBUG_LAYERS").is_some();
        let n_layers = self.layers.len();
        let mut saved: Vec<f32> = vec![];
        for step in self.schedule() {
            let (l, pass) = match step {
                Step::Layer(l, p) => (l, p),
                Step::Save => { saved = x.clone(); continue; }
                Step::Mix(p) => { self.mix(p, &saved, &mut x); continue; }
            };
            let layer = &self.layers[l];
            // each pass of the loop has its own attention cache
            let sl = pass * n_layers + l;
            for (pi, (norm, block)) in layer.parts.iter().enumerate() {
                let h = rms_norm(&x, norm, self.eps);
                let kind = if dbg { match block { Block::Attn(_) => "attn", Block::Dense(_) => "ffn", Block::Moe(_) => "moe", _ => "other" } } else { "" };
                let t0 = times::on().then(std::time::Instant::now);
                let out = match block {
                    Block::Mamba(b) => self.mamba(l, b, &h, st),
                    Block::Gdn(b) => self.gdn(l, b, &h, st),
                    Block::Attn(b) => self.attention(sl * 2 + pi, b, &h, st),
                    Block::Mla(b) => self.mla(sl * 2 + pi, b, &h, st),
                    Block::Dense(b) => b.forward(&h),
                    Block::Moe(b) => self.moe(b, &h),
                };
                if let Some(t0) = t0 {
                    times::add(times::kind(block), t0);
                }
                x.iter_mut().zip(&out).for_each(|(a, b)| *a += b);
                if dbg {
                    let (sum, abs) = out.iter().fold((0f64, 0f64), |(s, a), v| (s + *v as f64, a + v.abs() as f64));
                    eprintln!("layer pos={} L{l:02} {kind:<5} out_sum={sum:+.6e} out_abs={abs:.6e} x0={:+.6e}", st.pos, x[0]);
                }
            }
        }
        st.pos += 1;
        let t0 = times::on().then(std::time::Instant::now);
        let h = rms_norm(&x, &self.out_norm, self.eps);
        let logits = self.output.mul(&h);
        if let Some(t0) = t0 {
            times::add(times::OUTPUT, t0);
        }
        if dbg {
            let (sum, abs) = logits.iter().fold((0f64, 0f64), |(s, a), v| (s + *v as f64, a + v.abs() as f64));
            let best = logits.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i).unwrap_or(0);
            eprintln!("logits pos={} sum={sum:+.6e} abs={abs:.6e} argmax={best}", st.pos - 1);
        }
        logits
    }

    /// Whether a prompt can go through `forward_batch`: every model (with hyper-connections through `forward_hc_batch`).
    /// Attention, dense and MoE feed-forwards are batched; the other blocks run token by token inside it.
    pub fn batchable(&self) -> bool {
        true
    }

    /// Several prompt tokens at once (a chunk): each matrix is applied to all of them together (`QMat::matmul`), the
    /// attention runs token by token in order with each token's own position, so every value is the one `forward`
    /// computes. -> the logits after the last token. Only for `batchable` models.
    pub fn forward_batch(&self, st: &mut State, tokens: &[u32]) -> Vec<f32> {
        self.forward_chunk(st, tokens, false).pop().expect("a token")
    }

    /// `forward_batch` with the logits after every token of the chunk, not only the last: what checking drafted tokens
    /// needs (one pass over k guesses gives the model's own choice at each of them). Each equals `forward`'s exactly.
    pub fn forward_batch_all(&self, st: &mut State, tokens: &[u32]) -> Vec<Vec<f32>> {
        self.forward_chunk(st, tokens, true)
    }

    fn forward_chunk(&self, st: &mut State, tokens: &[u32], all: bool) -> Vec<Vec<f32>> {
        debug_assert!(self.batchable());
        if self.ink.is_some() {
            // token by token for now: each value is `forward`'s
            let mut outs: Vec<Vec<f32>> = Vec::new();
            for (i, &t) in tokens.iter().enumerate() {
                let l = self.forward(st, t);
                if all || i + 1 == tokens.len() {
                    outs.push(l);
                }
            }
            return outs;
        }
        if self.hc > 0 {
            let xs = tokens.iter().map(|&t| self.embd.row(t as usize)).collect();
            return self.forward_hc_batch(st, xs, tokens, all);
        }
        let base = st.pos;
        let mut xs: Vec<Vec<f32>> = tokens.iter().map(|&t| self.embd.row(t as usize)).collect();
        let n_layers = self.layers.len();
        let mut saved: Vec<Vec<f32>> = vec![];
        for step in self.schedule() {
            let (l, pass) = match step {
                Step::Layer(l, p) => (l, p),
                Step::Save => { saved = xs.clone(); continue; }
                Step::Mix(p) => {
                    for (x, s0) in xs.iter_mut().zip(&saved) { self.mix(p, s0, x); }
                    continue;
                }
            };
            let layer = &self.layers[l];
            let sl = pass * n_layers + l;
            for (pi, (norm, block)) in layer.parts.iter().enumerate() {
                let hs: Vec<Vec<f32>> = xs.iter().map(|x| rms_norm(x, norm, self.eps)).collect();
                let t0 = times::on().then(std::time::Instant::now);
                let outs: Vec<Vec<f32>> = match block {
                    Block::Attn(a) if a.qsa.is_none() => {
                        let (q, k, v) = (a.q.matmul(&hs), a.k.matmul(&hs), a.v.matmul(&hs));
                        let mut atts = Vec::with_capacity(tokens.len());
                        for (i, ((qv, kv), vv)) in q.into_iter().zip(k).zip(v).enumerate() {
                            st.pos = base + i;
                            atts.push(self.attend(sl * 2 + pi, a, qv, kv, vv, None, st));
                        }
                        let mut o = a.o.matmul(&atts);
                        o.iter_mut().for_each(|y| add_bias(y, &a.o_b));
                        o
                    }
                    Block::Dense(b) => b.forward_batch(&hs),
                    Block::Moe(b) => self.moe_batch(b, &hs),
                    Block::Mla(b) => self.mla_batch(sl * 2 + pi, b, &hs, st, base),
                    Block::Gdn(b) => {
                        st.pos = base;
                        self.gdn_batch(l, b, &hs, st)
                    }
                    // the rest token by token, in order, each at its own position: what `forward` computes
                    _ => hs.iter().enumerate().map(|(i, h)| {
                        st.pos = base + i;
                        match block {
                            Block::Mamba(b) => self.mamba(l, b, h, st),
                            Block::Gdn(b) => self.gdn(l, b, h, st),
                            Block::Attn(b) => self.attention(sl * 2 + pi, b, h, st),
                            Block::Mla(b) => self.mla(sl * 2 + pi, b, h, st),
                            _ => unreachable!("batched above"),
                        }
                    }).collect(),
                };
                if let Some(t0) = t0 {
                    times::add(times::kind(block), t0);
                }
                for (x, out) in xs.iter_mut().zip(&outs) {
                    x.iter_mut().zip(out).for_each(|(a, b)| *a += b);
                }
            }
        }
        st.pos = base + tokens.len();
        if all {
            let hs: Vec<Vec<f32>> = xs.iter().map(|x| rms_norm(x, &self.out_norm, self.eps)).collect();
            return self.output.matmul(&hs);
        }
        let h = rms_norm(xs.last().expect("a token"), &self.out_norm, self.eps);
        vec![self.output.mul(&h)]
    }

    /// The same with hyper-connections: the residual is `hc` streams, mixed down for each block and given its output
    /// by per-stream weights. `x` is the input row (the token's embedding, or a picture's row), `token` what the
    /// per-layer embedding hashes the cell as.
    fn forward_hc(&self, st: &mut State, x: Vec<f32>, token: u32) -> Vec<f32> {
        let mut res = x.repeat(self.hc);
        for (l, layer) in self.layers.iter().enumerate() {
            let [before_attn, before_ffn] = layer.hc.as_ref().expect("hc layer");
            if let Some(p) = &layer.ple {
                self.ple(p, token, &mut res, st);
            }
            let (cur, inject) = self.hc_mix(&res, before_attn);
            let out = match &layer.parts[0].1 {
                Block::Gdn(b) => self.gdn(l, b, &cur, st),
                Block::Attn(b) => self.attention(l * 2, b, &cur, st),
                _ => unreachable!("a mixer"),
            };
            self.hc_combine(&mut res, &out, &inject);
            let (cur, inject) = self.hc_mix(&res, before_ffn);
            let Block::Moe(m) = &layer.parts[1].1 else { unreachable!("a feed-forward") };
            let out = self.moe(m, &cur);
            self.hc_combine(&mut res, &out, &inject);
        }
        st.pos += 1;
        st.prev.push(token);
        let (h, _) = self.hc_mix(&res, self.hc_head.as_ref().expect("hc head"));
        self.output.mul(&h)
    }

    /// A prompt chunk with hyper-connections: what `forward_hc` computes token by token, with the mixer's projections
    /// (GDN or attention) and the MoE batched across the chunk. The stream mixers and the per-layer embedding stay per
    /// token; the embedding reads the tokens before it, so `st.prev` grows token by token there and is reset after.
    /// `xs` are the input rows, `tokens` what the per-layer embedding hashes each cell as.
    fn forward_hc_batch(&self, st: &mut State, xs: Vec<Vec<f32>>, tokens: &[u32], all: bool) -> Vec<Vec<f32>> {
        debug_assert_eq!(xs.len(), tokens.len());
        let base = st.pos;
        let n0 = st.prev.len();
        let mut res: Vec<Vec<f32>> = xs.iter().map(|x| x.repeat(self.hc)).collect();
        for (l, layer) in self.layers.iter().enumerate() {
            let [before_attn, before_ffn] = layer.hc.as_ref().expect("hc layer");
            if let Some(p) = &layer.ple {
                for (i, (&t, r)) in tokens.iter().zip(res.iter_mut()).enumerate() {
                    st.pos = base + i;
                    self.ple(p, t, r, st);
                    st.prev.push(t);
                }
                st.prev.truncate(n0);
            }
            let (curs, injs): (Vec<Vec<f32>>, Vec<Vec<f32>>) = res.iter().map(|r| self.hc_mix(r, before_attn)).unzip();
            let block = &layer.parts[0].1;
            let t0 = times::on().then(std::time::Instant::now);
            let outs: Vec<Vec<f32>> = match block {
                Block::Gdn(b) => {
                    st.pos = base;
                    self.gdn_batch(l, b, &curs, st)
                }
                Block::Attn(a) if a.qsa.is_none() => {
                    let (q, k, v) = (a.q.matmul(&curs), a.k.matmul(&curs), a.v.matmul(&curs));
                    let mut atts = Vec::with_capacity(tokens.len());
                    for (i, ((qv, kv), vv)) in q.into_iter().zip(k).zip(v).enumerate() {
                        st.pos = base + i;
                        atts.push(self.attend(l * 2, a, qv, kv, vv, None, st));
                    }
                    let mut o = a.o.matmul(&atts);
                    o.iter_mut().for_each(|y| add_bias(y, &a.o_b));
                    o
                }
                Block::Attn(a) => curs.iter().enumerate().map(|(i, h)| {
                    st.pos = base + i;
                    self.attention(l * 2, a, h, st)
                }).collect(),
                _ => unreachable!("a mixer"),
            };
            if let Some(t0) = t0 {
                times::add(times::kind(block), t0);
            }
            for ((r, out), inj) in res.iter_mut().zip(&outs).zip(&injs) {
                self.hc_combine(r, out, inj);
            }
            let (curs, injs): (Vec<Vec<f32>>, Vec<Vec<f32>>) = res.iter().map(|r| self.hc_mix(r, before_ffn)).unzip();
            let Block::Moe(m) = &layer.parts[1].1 else { unreachable!("a feed-forward") };
            let t0 = times::on().then(std::time::Instant::now);
            let outs = self.moe_batch(m, &curs);
            if let Some(t0) = t0 {
                times::add(times::kind(&layer.parts[1].1), t0);
            }
            for ((r, out), inj) in res.iter_mut().zip(&outs).zip(&injs) {
                self.hc_combine(r, out, inj);
            }
        }
        st.pos = base + tokens.len();
        st.prev.extend_from_slice(tokens);
        let head = self.hc_head.as_ref().expect("hc head");
        if all {
            let hs: Vec<Vec<f32>> = res.iter().map(|r| self.hc_mix(r, head).0).collect();
            return self.output.matmul(&hs);
        }
        let (h, _) = self.hc_mix(res.last().expect("a token"), head);
        vec![self.output.mul(&h)]
    }

    fn grouped_norm(&self, x: &[f32], w: &[f32]) -> Vec<f32> {
        x.chunks(self.n_embd).zip(w.chunks(self.n_embd)).flat_map(|(s, g)| rms_norm(s, g, self.eps)).collect()
    }

    fn hc_mix(&self, x: &[f32], m: &HcMix) -> (Vec<f32>, Vec<f32>) {
        let (d, hc) = (self.n_embd, self.hc as f32);
        let xn = self.grouped_norm(x, &m.norm);
        let mut lo = m.down.mul(&xn);
        lo.iter_mut().for_each(|v| *v = silu(*v / hc));
        let gate = m.up.mul(&lo);
        let mut mixed = vec![0f32; d];
        for (s, g) in xn.chunks(d).zip(gate.chunks(d)) {
            for (i, o) in mixed.iter_mut().enumerate() {
                *o += s[i] * sigmoid(g[i]);
            }
        }
        mixed.iter_mut().for_each(|v| *v /= hc);
        (mixed, m.inject.as_ref().map(|q| q.mul(&xn)).unwrap_or_default())
    }

    /// 2 sigmoid(inject / hc) is centred on 1: an injection of zero is a plain residual addition.
    fn hc_combine(&self, res: &mut [f32], out: &[f32], inject: &[f32]) {
        for (s, inj) in res.chunks_mut(self.n_embd).zip(inject) {
            let w = 2.0 * sigmoid(*inj / self.hc as f32);
            s.iter_mut().zip(out).for_each(|(r, o)| *r += o * w);
        }
    }

    fn ple(&self, p: &Ple, token: u32, res: &mut [f32], st: &mut State) {
        let (d, hc_dim) = (self.n_embd, self.hc * self.n_embd);
        // an EOS or the start of the conversation in the window reads as EOS from there back
        let mut ctx = vec![token as u64];
        let mut cut = false;
        for s in 1..p.gram {
            let t = st.prev.len().checked_sub(s).map(|i| st.prev[i] as u64);
            cut = cut || t.is_none() || t == Some(p.eos);
            ctx.push(if cut { p.eos } else { t.unwrap() });
        }
        let mut emb = Vec::with_capacity(p.offsets.len() * p.table.cols);
        for n in 2..=p.gram {
            let mixed = (1..n).fold(ctx[0].wrapping_mul(p.mult[0]), |h, j| h ^ ctx[j].wrapping_mul(p.mult[j]));
            for g in 0..p.per_gram {
                let h = (n - 2) * p.per_gram + g;
                emb.extend(p.table.row((mixed % p.vocabs[h] + p.offsets[h]) as usize));
            }
        }
        let key = self.grouped_norm(&p.key.mul(&emb), &p.norm_key);
        let value = p.value.mul(&emb);
        let query = self.grouped_norm(res, &p.norm_query);
        // per stream, a dot product through a signed square root
        let gates: Vec<f32> = key.chunks(d).zip(query.chunks(d)).map(|(k, q)| {
            let s = k.iter().zip(q).map(|(a, b)| a * b).sum::<f32>() / (d as f32).sqrt();
            let sgn = if s > 0.0 { 1.0 } else if s < 0.0 { -1.0 } else { 0.0 };
            sigmoid(sgn * s.abs().max(1e-6).sqrt())
        }).collect();
        let gated: Vec<f32> = gates.iter().flat_map(|g| value.iter().map(move |v| v * g)).collect();
        let normalized = self.grouped_norm(&gated, &p.norm_conv);
        // depthwise, causal, dilated by the n-gram size: the window holds the last (kern - 1) * gram rows, oldest first
        let hist = (p.kern - 1) * p.gram;
        if st.ple_win.is_empty() {
            st.ple_win = vec![0f32; hist * hc_dim];
        }
        let mut conv = vec![0f32; hc_dim];
        for k in 0..p.kern {
            let back = (p.kern - 1 - k) * p.gram;
            for (c, o) in conv.iter_mut().enumerate() {
                let x = if back == 0 { normalized[c] } else { st.ple_win[(hist - back) * hc_dim + c] };
                *o += x * p.conv[c * p.kern + k];
            }
        }
        st.ple_win.copy_within(hc_dim.., 0);
        st.ple_win[(hist - 1) * hc_dim..].copy_from_slice(&normalized);
        for i in 0..hc_dim {
            res[i] += gated[i] + silu(conv[i]);
        }
    }

    /// The cells attention reads for this token, in order: None while the budget still covers them all.
    fn qsa_cells(&self, slot: usize, q: &Qsa, h: &[f32], st: &mut State) -> Option<Vec<usize>> {
        let rope = self.rope.as_ref().expect("rope");
        let (pos, r, dim) = (st.pos, q.r, q.dim);
        // the blocks count cells; the rotations take the cells' rotary positions (a block at its first member's, as
        // llama.cpp's new_pool_pos)
        let (q_rp, k_rp) = (crate::mrope::pos_of(&st.mrope, pos), crate::mrope::pos_of(&st.mrope, (pos + 1).saturating_sub(r)));
        let mut raw = q.k.mul(h);
        f16_round(&mut raw);
        let (open, done) = st.idx.entry(slot).or_default();
        open.extend_from_slice(&raw);
        if open.len() == r * dim {
            // a finished block: its mean key, normalized and turned to the block's first position
            let mut mean = vec![0f32; dim];
            open.chunks(dim).for_each(|k| mean.iter_mut().zip(k).for_each(|(m, v)| *m += v));
            mean.iter_mut().for_each(|v| *v /= r as f32);
            let mut key = rms_norm(&mean, &q.k_norm, self.eps);
            rope.apply_at(&mut key, k_rp);
            done.extend_from_slice(&key);
            open.clear();
        }
        let width = q.top + r - 1;
        if pos < width {
            return None;
        }
        let mut qv = q.q.mul(h);
        qv.chunks_mut(dim).for_each(|c| {
            let n = rms_norm(c, &q.q_norm, self.eps);
            c.copy_from_slice(&n);
            rope.apply_at(c, q_rp);
        });
        let blocks = done.len() / dim;
        let scores: Vec<f32> = done.par_chunks(dim).map(|k| qv.chunks(dim).map(|qh| dot(k, qh).max(0.0)).sum()).collect();
        let mut order: Vec<usize> = (0..blocks).collect();
        order.sort_unstable_by(|a, b| scores[*b].total_cmp(&scores[*a]).then(a.cmp(b)));
        // the tail is always read; the rest of the budget is the best blocks, the last one possibly in part
        let tail = blocks * r;
        let mut cells: Vec<usize> = order.iter().flat_map(|b| (b * r)..(b * r + r)).take(width - (pos + 1 - tail)).collect();
        cells.extend(tail..=pos);
        cells.sort_unstable();
        Some(cells)
    }

    pub(crate) fn temp_scale_at(&self, pos: usize) -> f32 {
        self.temp_scale(pos)
    }

    fn temp_scale(&self, pos: usize) -> f32 {
        match self.attn_temp {
            Some((s, floor)) => ln_f32((pos as f32 / floor).floor() + 1.0) * s + 1.0,
            None => 1.0,
        }
    }

    fn mamba(&self, l: usize, m: &Mamba, h: &[f32], st: &mut State) -> Vec<f32> {
        let Mamba { ssm_in, conv_w, conv_b, dt_b, a, d, ssm_norm, ssm_out } = m;
        let (di, ds, nh, ng, dc) = (self.d_inner, self.d_state, self.n_ssm_head, self.n_group, self.d_conv);
        let n_conv = di + 2 * ng * ds;
        let head_dim = di / nh;
        let zx = ssm_in.mul(h);
        let (z, rest) = zx.split_at(di);
        let (xbc, dt) = rest.split_at(n_conv);
        // causal conv1d over the last d_conv positions (the window keeps d_conv - 1 earlier ones, oldest first)
        let win = st.conv.entry(l).or_insert_with(|| vec![0f32; (dc - 1) * n_conv]);
        let mut conv = vec![0f32; n_conv];
        for c in 0..n_conv {
            let mut s = 0f32;
            for t in 0..dc - 1 {
                s += win[t * n_conv + c] * conv_w[c * dc + t];
            }
            s += xbc[c] * conv_w[c * dc + dc - 1];
            conv[c] = silu(s + conv_b[c]);
        }
        win.copy_within(n_conv.., 0);
        let last = (dc - 2) * n_conv;
        win[last..last + n_conv].copy_from_slice(xbc);
        let (xs, bc) = conv.split_at(di);
        let (bm, cm) = bc.split_at(ng * ds);
        // the selective scan: one scalar decay per head, B and C shared by the heads of a group
        let state = st.ssm.entry(l).or_insert_with(|| vec![0f32; nh * head_dim * ds]);
        let mut y = vec![0f32; di];
        for hh in 0..nh {
            let dts = softplus(dt[hh] + dt_b[hh]);
            let da = exp_f32(dts * a[hh]);
            let g = hh / (nh / ng);
            let bg = &bm[g * ds..(g + 1) * ds];
            let cg = &cm[g * ds..(g + 1) * ds];
            for dd in 0..head_dim {
                let i = hh * head_dim + dd;
                let x_dt = xs[i] * dts;
                let s = &mut state[i * ds..(i + 1) * ds];
                let mut acc = 0f32;
                for n in 0..ds {
                    let v = s[n] * da + bg[n] * x_dt;
                    s[n] = v;
                    acc += v * cg[n];
                }
                y[i] = acc + xs[i] * d[hh];
            }
        }
        // gate with silu(z), then the grouped RMS norm
        for (v, zz) in y.iter_mut().zip(z) {
            *v *= silu(*zz);
        }
        let gs = di / ng;
        for g in 0..ng {
            let seg = &mut y[g * gs..(g + 1) * gs];
            let ms = seg.iter().map(|v| v * v).sum::<f32>() / gs as f32;
            let k = 1.0 / (ms + self.eps).sqrt();
            for (j, v) in seg.iter_mut().enumerate() {
                *v = *v * k * ssm_norm[g * gs + j];
            }
        }
        ssm_out.mul(&y)
    }

    fn gdn(&self, l: usize, b: &Gdn, h: &[f32], st: &mut State) -> Vec<f32> {
        let (mix, z) = {
            let mut v = QMat::mul_many(&[&b.qkv, &b.z], h);
            let z = v.pop().unwrap();
            (v.pop().unwrap(), z)
        };
        let (al, be) = (b.alpha.mul(h), b.beta.mul(h));
        let y = self.gdn_core(l, b, &mix, &z, &al, &be, st);
        b.ssm_out.mul(&y)
    }

    /// `gdn` for a prompt chunk: the four input projections and the output projection take the whole chunk (each weight
    /// read once), and the recurrence runs token by token in order, the same core as `gdn`. The same values.
    fn gdn_batch(&self, l: usize, b: &Gdn, hs: &[Vec<f32>], st: &mut State) -> Vec<Vec<f32>> {
        let (mixes, zs) = (b.qkv.matmul(hs), b.z.matmul(hs));
        let (als, bes) = (b.alpha.matmul(hs), b.beta.matmul(hs));
        let ys: Vec<Vec<f32>> = (0..hs.len()).map(|t| self.gdn_core(l, b, &mixes[t], &zs[t], &als[t], &bes[t], st)).collect();
        b.ssm_out.matmul(&ys)
    }

    /// One token's gated delta net after its projections: the causal conv, q/k normalization, the delta-rule state update
    /// and the gated norm; the result before the output projection.
    #[allow(clippy::too_many_arguments)]
    fn gdn_core(&self, l: usize, b: &Gdn, mix: &[f32], z: &[f32], al: &[f32], be: &[f32], st: &mut State) -> Vec<f32> {
        let Gdn { conv_w, dt_b, a, ssm_norm, z_sigmoid, .. } = b;
        let (nk, sk, nv, dc) = (self.n_group, self.d_state, self.n_ssm_head, self.d_conv);
        let sv = self.d_inner / nv;
        let key = nk * sk;
        let n_conv = 2 * key + nv * sv;
        // the same causal conv1d as Mamba's, without a bias
        let win = st.conv.entry(l).or_insert_with(|| vec![0f32; (dc - 1) * n_conv]);
        let mut conv = vec![0f32; n_conv];
        for c in 0..n_conv {
            let mut s = 0f32;
            for t in 0..dc - 1 {
                s += win[t * n_conv + c] * conv_w[c * dc + t];
            }
            s += mix[c] * conv_w[c * dc + dc - 1];
            conv[c] = silu(s);
        }
        win.copy_within(n_conv.., 0);
        let last = (dc - 2) * n_conv;
        win[last..last + n_conv].copy_from_slice(mix);
        // q and k per key head, L2 normalized as build_gdn_l2_norm: an RMS norm with eps / n, over sqrt(n)
        let l2 = |x: &mut [f32]| {
            x.chunks_mut(sk).for_each(|hd| {
                let ms = hd.iter().map(|v| v * v).sum::<f32>() / sk as f32;
                let f = 1.0 / (ms + self.eps / sk as f32).sqrt() / (sk as f32).sqrt();
                hd.iter_mut().for_each(|v| *v *= f);
            });
        };
        let (q, rest) = conv.split_at_mut(key);
        let (k, v) = rest.split_at_mut(key);
        l2(q);
        l2(k);
        let (q, k, v) = (&*q, &*k, &*v);
        let scale = 1.0 / (sv as f32).sqrt();
        let state = st.ssm.entry(l).or_insert_with(|| vec![0f32; nv * sv * sv]);
        let mut y = vec![0f32; nv * sv];
        // a value head reads key head (head % key heads), as ggml_gated_delta_net does
        y.par_chunks_mut(sv).zip(state.par_chunks_mut(sv * sv)).enumerate().for_each(|(hh, (out, s))| {
            let (qh, kh) = (&q[(hh % nk) * sk..(hh % nk + 1) * sk], &k[(hh % nk) * sk..(hh % nk + 1) * sk]);
            let vh = &v[hh * sv..(hh + 1) * sv];
            let decay = exp_f32(softplus(al[hh] + dt_b[hh]) * a[hh]);
            delta_step(s, kh, vh, qh, decay, sigmoid(be[hh]), scale, out);
        });
        for ((yh, nw), zh) in y.chunks_mut(sv).zip(std::iter::repeat(ssm_norm)).zip(z.chunks(sv)) {
            let n = rms_norm(yh, nw, self.eps);
            yh.iter_mut().zip(n.iter().zip(zh)).for_each(|(o, (n, g))| *o = n * if *z_sigmoid { sigmoid(*g) } else { silu(*g) });
        }
        y
    }

    fn attention(&self, slot: usize, a: &Attn, h: &[f32], st: &mut State) -> Vec<f32> {
        let top = a.qsa.as_ref().and_then(|q| self.qsa_cells(slot, q, h, st));
        let (qv, kv, vv) = {
            let mut v = QMat::mul_many(&[&a.q, &a.k, &a.v], h);
            let vv = v.pop().unwrap();
            let kv = v.pop().unwrap();
            (v.pop().unwrap(), kv, vv)
        };
        let att = self.attend(slot, a, qv, kv, vv, top, st);
        let mut out = a.o.mul(&att);
        add_bias(&mut out, &a.o_b);
        out
    }

    /// The attention after the q/k/v projections, at position st.pos: biases, norms, RoPE, the cache, the heads; the
    /// result before the output projection. Shared by the one-token and the prompt-chunk paths.
    fn attend(&self, slot: usize, a: &Attn, mut qv: Vec<f32>, mut kv: Vec<f32>, mut vv: Vec<f32>, top: Option<Vec<usize>>,
              st: &mut State) -> Vec<f32> {
        let hd = a.head_dim;
        let pos = st.pos;
        // [query | gate] per head
        let gate: Option<Vec<f32>> = a.gated.then(|| {
            let g = qv.chunks_exact(hd * 2).flat_map(|c| c[hd..].iter().copied()).collect();
            qv = qv.chunks_exact(hd * 2).flat_map(|c| c[..hd].iter().copied()).collect();
            g
        });
        add_bias(&mut qv, &a.q_b);
        add_bias(&mut kv, &a.k_b);
        add_bias(&mut vv, &a.v_b);
        let eps = self.eps;
        if let Some(w) = &a.q_norm {
            qv.chunks_mut(hd).for_each(|q| q.copy_from_slice(&rms_norm(q, w, eps)));
        }
        if let Some(w) = &a.k_norm {
            kv.chunks_mut(hd).for_each(|k| k.copy_from_slice(&rms_norm(k, w, eps)));
        }
        if a.rope {
            // the cell's rotary position: the cell index, or a picture request's M-RoPE (t, h, w)
            let rope = self.rope.as_ref().expect("rope");
            let rp = crate::mrope::pos_of(&st.mrope, pos);
            qv.chunks_mut(hd).for_each(|q| rope.apply_at(q, rp));
            kv.chunks_mut(hd).for_each(|k| rope.apply_at(k, rp));
        }
        let ts = self.temp_scale(pos);
        if ts != 1.0 {
            qv.iter_mut().for_each(|v| *v *= ts);
        }
        // the cache (kvcache.rs): f16 by default, llama.cpp's cache type; a sliding layer keeps its window
        let n_kv = a.n_kv;
        let (ty, window) = (self.kv_type, a.window);
        let cache = st.kvs.entry(slot).or_insert_with(|| (KvStore::new(ty, hd, n_kv, window), KvStore::new(ty, hd, n_kv, window)));
        cache.0.push(&kv);
        cache.1.push(&vv);
        let (kc, vc) = (&cache.0, &cache.1);
        let (lo, n) = (kc.first_visible(), kc.end());
        let scale = 1.0 / (hd as f32).sqrt();
        let group = a.n_head / n_kv;
        let mut att = vec![0f32; a.n_head * hd];
        att.par_chunks_mut(hd).enumerate().for_each(|(hh, oh)| {
            let kh = hh / group;
            let qh = &qv[hh * hd..(hh + 1) * hd];
            let score = |t: usize| kc.dot(t, kh, qh) * scale;
            let mut scores: Vec<f32> = match &top {
                Some(cells) => cells.iter().map(|&t| score(t)).collect(),
                None => (lo..n).map(score).collect(),
            };
            softmax(&mut scores);
            for (i, p) in scores.iter().enumerate() {
                let t = top.as_ref().map_or(lo + i, |c| c[i]);
                vc.axpy(t, kh, *p, oh);
            }
        });
        if let Some(g) = &gate {
            att.iter_mut().zip(g).for_each(|(o, g)| *o *= sigmoid(*g));
        }
        att
    }

    fn mla(&self, slot: usize, m: &Mla, h: &[f32], st: &mut State) -> Vec<f32> {
        let pos = st.pos;
        let rope = self.rope.as_ref().expect("rope");
        // q_a and kv_a read the same input: one pass for both where the CPU kernels take them
        let (qa_out, kvr) = match &m.q_a {
            Some((qa, _)) => match QMat::mul_set(&[(qa, h), (&m.kv_a, h)]) {
                Some(mut v) => {
                    let kvr = v.pop().unwrap();
                    (Some(v.pop().unwrap()), kvr)
                }
                None => (Some(qa.mul(h)), m.kv_a.mul(h)),
            },
            None => (None, m.kv_a.mul(h)),
        };
        let q = match (&m.q_a, qa_out) {
            (Some((_, norm)), Some(a)) => m.q_b.mul(&rms_norm(&a, norm, self.eps)),
            _ => m.q_b.mul(h),
        };
        let mut k_pe = kvr[m.kv_lora..m.kv_lora + m.rope_dim].to_vec();
        rope.apply(&mut k_pe, pos);
        let mut kv = rms_norm(&kvr[..m.kv_lora], &m.kv_norm, self.eps);
        f16_round(&mut kv);
        f16_round(&mut k_pe);
        let cache = st.kv.entry(slot).or_default();
        cache.0.extend_from_slice(&kv);
        cache.1.extend_from_slice(&k_pe);
        let (lat, pe) = (&cache.0, &cache.1);
        let n = lat.len() / m.kv_lora;
        let ts = self.temp_scale(pos);
        let qk = m.nope + m.rope_dim;
        // the heads' absorbed products in one pass each (k_b before the scores, v_b after), when the CPU kernels take them
        let k_bs: Vec<QMat> = (0..m.n_head).map(|hh| m.k_b.slice(hh, m.kv_lora)).collect();
        let jobs: Vec<(&QMat, &[f32])> = k_bs.iter().enumerate().map(|(hh, k)| (k, &q[hh * qk..hh * qk + m.nope])).collect();
        if let Some(q_lats) = QMat::mul_set(&jobs) {
            let accs: Vec<Vec<f32>> = q_lats.into_par_iter().enumerate().map(|(hh, mut q_lat)| {
                let qh = &q[hh * qk..(hh + 1) * qk];
                let mut q_pe = qh[m.nope..].to_vec();
                rope.apply(&mut q_pe, pos);
                if ts != 1.0 {
                    q_lat.iter_mut().chain(q_pe.iter_mut()).for_each(|v| *v *= ts);
                }
                let mut scores: Vec<f32> = (0..n)
                    .map(|t| (dot(&q_lat, &lat[t * m.kv_lora..(t + 1) * m.kv_lora]) + dot(&q_pe, &pe[t * m.rope_dim..(t + 1) * m.rope_dim])) * m.kq_scale)
                    .collect();
                softmax(&mut scores);
                let mut acc = vec![0f32; m.kv_lora];
                for (t, p) in scores.iter().enumerate() {
                    acc.iter_mut().zip(&lat[t * m.kv_lora..(t + 1) * m.kv_lora]).for_each(|(a, v)| *a += p * v);
                }
                acc
            }).collect();
            let v_bs: Vec<QMat> = (0..m.n_head).map(|hh| m.v_b.slice(hh, m.v_dim)).collect();
            let jobs: Vec<(&QMat, &[f32])> = v_bs.iter().zip(&accs).map(|(v, a)| (v, &a[..])).collect();
            if let Some(heads) = QMat::mul_set(&jobs) {
                return m.o.mul(&heads.concat());
            }
        }
        let mut out_heads = vec![0f32; m.n_head * m.v_dim];
        out_heads.par_chunks_mut(m.v_dim).enumerate().for_each(|(hh, oh)| {
            let qh = &q[hh * qk..(hh + 1) * qk];
            // the absorbed query: K_b(head) maps the no-position part into the latent space
            let mut q_lat = m.k_b.slice(hh, m.kv_lora).mul(&qh[..m.nope]);
            let mut q_pe = qh[m.nope..].to_vec();
            rope.apply(&mut q_pe, pos);
            if ts != 1.0 {
                q_lat.iter_mut().chain(q_pe.iter_mut()).for_each(|v| *v *= ts);
            }
            let mut scores: Vec<f32> = (0..n)
                .map(|t| (dot(&q_lat, &lat[t * m.kv_lora..(t + 1) * m.kv_lora]) + dot(&q_pe, &pe[t * m.rope_dim..(t + 1) * m.rope_dim])) * m.kq_scale)
                .collect();
            softmax(&mut scores);
            let mut acc = vec![0f32; m.kv_lora];
            for (t, p) in scores.iter().enumerate() {
                acc.iter_mut().zip(&lat[t * m.kv_lora..(t + 1) * m.kv_lora]).for_each(|(a, v)| *a += p * v);
            }
            m.v_b.slice(hh, m.v_dim).matvec(&acc, oh);
        });
        m.o.mul(&out_heads)
    }

    /// `mla` for a prompt chunk at positions base..: every projection (q_a, q_b, kv_a, each head's absorbed k_b and
    /// v_b, o) is applied to the whole chunk, so each weight is read once; the attention itself runs token by token in
    /// order over the cache, each token seeing itself and what came before. The same values as `mla`.
    fn mla_batch(&self, slot: usize, m: &Mla, hs: &[Vec<f32>], st: &mut State, base: usize) -> Vec<Vec<f32>> {
        let rope = self.rope.as_ref().expect("rope");
        let n_tok = hs.len();
        let qs = match &m.q_a {
            Some((qa, norm)) => {
                let a: Vec<Vec<f32>> = qa.matmul(hs).iter().map(|v| rms_norm(v, norm, self.eps)).collect();
                m.q_b.matmul(&a)
            }
            None => m.q_b.matmul(hs),
        };
        let kvrs = m.kv_a.matmul(hs);
        let qk = m.nope + m.rope_dim;
        // the absorbed queries, per head for every token: q_lat[head][token]
        let q_lat: Vec<Vec<Vec<f32>>> = (0..m.n_head).into_par_iter().map(|hh| {
            let nopes: Vec<Vec<f32>> = qs.iter().map(|q| q[hh * qk..hh * qk + m.nope].to_vec()).collect();
            m.k_b.slice(hh, m.kv_lora).matmul(&nopes)
        }).collect();
        // the attention, token by token: accs[head][token] in the latent space
        let mut accs: Vec<Vec<Vec<f32>>> = vec![Vec::with_capacity(n_tok); m.n_head];
        for (t, kvr) in kvrs.iter().enumerate() {
            let pos = base + t;
            let mut k_pe = kvr[m.kv_lora..m.kv_lora + m.rope_dim].to_vec();
            rope.apply(&mut k_pe, pos);
            let mut kv = rms_norm(&kvr[..m.kv_lora], &m.kv_norm, self.eps);
            f16_round(&mut kv);
            f16_round(&mut k_pe);
            let cache = st.kv.entry(slot).or_default();
            cache.0.extend_from_slice(&kv);
            cache.1.extend_from_slice(&k_pe);
            let (lat, pe) = (&cache.0, &cache.1);
            let n = lat.len() / m.kv_lora;
            let ts = self.temp_scale(pos);
            let per_head: Vec<Vec<f32>> = (0..m.n_head).into_par_iter().map(|hh| {
                let qh = &qs[t][hh * qk..(hh + 1) * qk];
                let mut ql = q_lat[hh][t].clone();
                let mut q_pe = qh[m.nope..].to_vec();
                rope.apply(&mut q_pe, pos);
                if ts != 1.0 {
                    ql.iter_mut().chain(q_pe.iter_mut()).for_each(|v| *v *= ts);
                }
                let mut scores: Vec<f32> = (0..n)
                    .map(|j| (dot(&ql, &lat[j * m.kv_lora..(j + 1) * m.kv_lora]) + dot(&q_pe, &pe[j * m.rope_dim..(j + 1) * m.rope_dim])) * m.kq_scale)
                    .collect();
                softmax(&mut scores);
                let mut acc = vec![0f32; m.kv_lora];
                for (j, p) in scores.iter().enumerate() {
                    acc.iter_mut().zip(&lat[j * m.kv_lora..(j + 1) * m.kv_lora]).for_each(|(a, v)| *a += p * v);
                }
                acc
            }).collect();
            for (hh, acc) in per_head.into_iter().enumerate() {
                accs[hh].push(acc);
            }
        }
        st.pos = base + n_tok;
        // each head's v_b on all its tokens, then the output projection on the chunk
        let heads: Vec<Vec<Vec<f32>>> = (0..m.n_head).into_par_iter().map(|hh| m.v_b.slice(hh, m.v_dim).matmul(&accs[hh])).collect();
        let outs: Vec<Vec<f32>> = (0..n_tok).map(|t| {
            let mut oh = Vec::with_capacity(m.n_head * m.v_dim);
            heads.iter().for_each(|h| oh.extend_from_slice(&h[t]));
            oh
        }).collect();
        m.o.matmul(&outs)
    }

    /// The router's choice for one input: the experts, best first, and their weights. Counts them in the heat map.
    fn route(&self, m: &Moe, h: &[f32]) -> (Vec<usize>, Vec<f32>) {
        let d = self.n_embd;
        let logits: Vec<f32> = (0..m.n_expert).map(|e| dot(&m.router[e * d..(e + 1) * d], h)).collect();
        let probs: Vec<f32> = match m.gating {
            Gating::Sigmoid => logits.iter().map(|&v| sigmoid(v)).collect(),
            Gating::Softmax => {
                let mut p = logits.clone();
                softmax(&mut p);
                p
            }
        };
        // the bias only chooses; the weights are the unbiased probabilities
        let sel = |e: usize| probs[e] + m.bias.as_ref().map(|b| b[e]).unwrap_or(0.0);
        let mut order: Vec<usize> = (0..m.n_expert).collect();
        order.sort_by(|&a, &b| sel(b).total_cmp(&sel(a)));
        order.truncate(m.top_k);
        let mut w: Vec<f32> = order.iter().map(|&e| probs[e]).collect();
        if m.w_norm {
            let s = w.iter().sum::<f32>().max(6.103515625e-5);
            w.iter_mut().for_each(|v| *v /= s);
        }
        if m.w_scale != 0.0 && m.w_scale != 1.0 {
            w.iter_mut().for_each(|v| *v *= m.w_scale);
        }
        for &e in &order {
            self.heat[m.layer * self.profile_experts + e].fetch_add(1, Ordering::Relaxed);
        }
        (order, w)
    }

    /// Asks for these experts' pages all at once (when `prefetch` is on), so the ones on disk load in parallel.
    pub(crate) fn prefetch_experts(&self, m: &Moe, experts: impl Iterator<Item = usize>) {
        if self.prefetch.load(Ordering::Relaxed) {
            experts.for_each(|e| crate::pack::prefetch_expert(m, e));
        }
    }

    /// `moe` for a prompt chunk: tokens grouped by expert, so each chosen expert is read once (from RAM or from disk)
    /// for all the tokens that chose it. Each token's sum is added up in its own routing order, as `moe` does, so the
    /// values are identical.
    fn moe_batch(&self, m: &Moe, hs: &[Vec<f32>]) -> Vec<Vec<f32>> {
        let routes: Vec<(Vec<usize>, Vec<f32>)> = hs.iter().map(|h| self.route(m, h)).collect();
        let mut users: Vec<Vec<(usize, usize)>> = vec![Vec::new(); m.n_expert];
        for (t, (chosen, _)) in routes.iter().enumerate() {
            for (slot, &e) in chosen.iter().enumerate() {
                users[e].push((t, slot));
            }
        }
        // experts another machine holds (remote.rs): sent first in one request, computed there while the local ones run here
        let remote = self.remote.as_ref().filter(|r| (0..m.n_expert).any(|e| !users[e].is_empty() && r.holds(m.layer, e)));
        let far: Vec<usize> = remote.map(|r| (0..m.n_expert).filter(|&e| !users[e].is_empty() && r.holds(m.layer, e)).collect()).unwrap_or_default();
        self.prefetch_experts(m, (0..m.n_expert).filter(|&e| !users[e].is_empty() && !far.contains(&e)));
        // the experts' inputs: the latent projection when there is one, else the hidden states directly (no extra allocation)
        let projected;
        let xs: &[Vec<f32>] = match &m.latent {
            Some((down, _)) => {
                projected = down.matmul(hs);
                &projected
            }
            None => hs,
        };
        let mut outs: Vec<Vec<Vec<f32>>> = routes.iter().map(|(c, _)| vec![Vec::new(); c.len()]).collect();
        let rows = m.down_exps.0[0].rows;
        let pending = remote.and_then(|r| {
            let jobs: Vec<(usize, Vec<&[f32]>)> = far.iter().map(|&e| (e, users[e].iter().map(|&(t, _)| &xs[t][..]).collect())).collect();
            r.start(m.layer, &jobs)
        });
        // the local experts in two parallel passes (experts_here: matmul_set): every expert's up and gate on its tokens,
        // then every down; with many experts and few tokens each (Tiel: 256, 8 chosen) one pass per matrix would mostly
        // wait on joins
        let local: Vec<usize> = (0..m.n_expert).filter(|&e| !users[e].is_empty() && !(pending.is_some() && far.contains(&e))).collect();
        let ins: Vec<Vec<Vec<f32>>> = local.iter().map(|&e| users[e].iter().map(|&(t, _)| xs[t].clone()).collect()).collect();
        let jobs: Vec<(usize, &[Vec<f32>])> = local.iter().zip(&ins).map(|(&e, x)| (e, &x[..])).collect();
        for (&e, os) in local.iter().zip(m.experts_here(&jobs)) {
            for (o, &(t, slot)) in os.into_iter().zip(&users[e]) {
                outs[t][slot] = o;
            }
        }
        if let (Some(r), Some(p)) = (remote, pending) {
            match r.finish(p, rows) {
                Some(got) => for (&e, os) in far.iter().zip(got) {
                    for (o, &(t, slot)) in os.into_iter().zip(&users[e]) {
                        outs[t][slot] = o;
                    }
                },
                // the worker failed: the same experts, computed here from the file
                None => for &e in &far {
                    let ins: Vec<Vec<f32>> = users[e].iter().map(|&(t, _)| xs[t].clone()).collect();
                    for (o, &(t, slot)) in m.expert_local(e, &ins).into_iter().zip(&users[e]) {
                        outs[t][slot] = o;
                    }
                },
            }
        }
        let accs: Vec<Vec<f32>> = outs.iter().zip(&routes).map(|(os, (_, w))| {
            let mut acc = vec![0f32; rows];
            for (o, &we) in os.iter().zip(w) {
                acc.iter_mut().zip(o).for_each(|(a, v)| *a += we * v);
            }
            acc
        }).collect();
        let mut out = match &m.latent {
            Some((_, up)) => up.matmul(&accs),
            None => accs,
        };
        if let Some(sh) = &m.shared {
            for ((o, s), h) in out.iter_mut().zip(sh.forward_batch(hs)).zip(hs) {
                let gate = m.shared_gate.as_ref().map_or(1.0, |w| sigmoid(dot(w, h)));
                o.iter_mut().zip(&s).for_each(|(a, b)| *a += b * gate);
            }
        }
        out
    }

    /// `moe`'s experts in two parallel passes (`QMat::mul_set`): every chosen expert's up and gate with the shared
    /// expert's, then every down. The same values, summed in the same order, as the one-by-one path below.
    fn moe_fused(&self, m: &Moe, h: &[f32], x: &[f32], chosen: &[usize], w: &[f32]) -> Option<Vec<f32>> {
        let per = if m.gate_exps.is_some() { 2 } else { 1 };
        let mut jobs: Vec<(&QMat, &[f32])> = Vec::with_capacity(chosen.len() * per + 2);
        for &e in chosen {
            jobs.push((&m.up_exps.0[e], x));
            if let Some(g) = &m.gate_exps {
                jobs.push((&g.0[e], x));
            }
        }
        if let Some(sh) = &m.shared {
            jobs.push((&sh.up, h));
            if let Some(g) = &sh.gate {
                jobs.push((g, h));
            }
        }
        let mut first = QMat::mul_set(&jobs)?.into_iter();
        let gated = |mut up: Vec<f32>, gate: Option<Vec<f32>>, a: Act| {
            match gate {
                Some(gv) => up.iter_mut().zip(&gv).for_each(|(u, g)| *u *= act(a, *g)),
                None => up.iter_mut().for_each(|v| *v = act(a, *v)),
            }
            up
        };
        let mids: Vec<Vec<f32>> = chosen.iter().map(|_| {
            let up = first.next().unwrap();
            let gate = (per == 2).then(|| first.next().unwrap());
            gated(up, gate, m.act)
        }).collect();
        let sh_mid = m.shared.as_ref().map(|sh| {
            let up = first.next().unwrap();
            let gate = sh.gate.as_ref().map(|_| first.next().unwrap());
            gated(up, gate, sh.act)
        });
        let mut jobs: Vec<(&QMat, &[f32])> = chosen.iter().zip(&mids).map(|(&e, mid)| (&m.down_exps.0[e], &mid[..])).collect();
        if let (Some(sh), Some(mid)) = (&m.shared, &sh_mid) {
            jobs.push((&sh.down, &mid[..]));
        }
        let second = QMat::mul_set(&jobs)?;
        let mut acc = vec![0f32; m.down_exps.0[0].rows];
        for (o, &we) in second.iter().zip(w) {
            acc.iter_mut().zip(o).for_each(|(a, v)| *a += we * v);
        }
        let mut out = match &m.latent {
            Some((_, up)) => up.mul(&acc),
            None => acc,
        };
        if m.shared.is_some() {
            let gate = m.shared_gate.as_ref().map_or(1.0, |sw| sigmoid(dot(sw, h)));
            out.iter_mut().zip(&second[chosen.len()]).for_each(|(a, b)| *a += b * gate);
        }
        Some(out)
    }

    /// `moe` when some chosen experts are held by another machine: those go out first, the local ones are computed here
    /// meanwhile, and every expert's output is added in routing order, the same sum as the plain path.
    fn moe_remote(&self, m: &Moe, r: &crate::remote::Remote, h: &[f32], x: &[f32], chosen: &[usize], w: &[f32]) -> Vec<f32> {
        let rows = m.down_exps.0[0].rows;
        let far: Vec<usize> = chosen.iter().copied().filter(|&e| r.holds(m.layer, e)).collect();
        let jobs: Vec<(usize, Vec<&[f32]>)> = far.iter().map(|&e| (e, vec![x])).collect();
        let pending = r.start(m.layer, &jobs);
        let one = [x.to_vec()];
        let mut outs: Vec<Option<Vec<f32>>> = chosen.iter()
            .map(|&e| (pending.is_none() || !far.contains(&e)).then(|| m.expert_local(e, &one).pop().unwrap())).collect();
        if let Some(p) = pending {
            let got = r.finish(p, rows);
            for (k, &e) in far.iter().enumerate() {
                let o = match &got { Some(g) => g[k][0].clone(), None => m.expert_local(e, &one).pop().unwrap() };
                for (slot, &c) in chosen.iter().enumerate() {
                    if c == e && outs[slot].is_none() {
                        outs[slot] = Some(o.clone());
                    }
                }
            }
        }
        let mut acc = vec![0f32; rows];
        for (o, &we) in outs.iter().zip(w) {
            acc.iter_mut().zip(o.as_ref().expect("every slot computed")).for_each(|(a, v)| *a += we * v);
        }
        let mut out = match &m.latent {
            Some((_, up)) => up.mul(&acc),
            None => acc,
        };
        if let Some(sh) = &m.shared {
            let gate = m.shared_gate.as_ref().map_or(1.0, |sw| sigmoid(dot(sw, h)));
            out.iter_mut().zip(&sh.forward(h)).for_each(|(a, b)| *a += b * gate);
        }
        out
    }

    fn moe(&self, m: &Moe, h: &[f32]) -> Vec<f32> {
        let (chosen, w) = self.route(m, h);
        let chosen = &chosen[..];
        let remote = self.remote.as_ref().filter(|r| chosen.iter().any(|&e| r.holds(m.layer, e)));
        self.prefetch_experts(m, chosen.iter().copied().filter(|&e| remote.is_none_or(|r| !r.holds(m.layer, e))));
        let x = match &m.latent {
            Some((down, _)) => down.mul(h),
            None => h.to_vec(),
        };
        if let Some(r) = remote {
            return self.moe_remote(m, r, h, &x, chosen, &w);
        }
        static FUSED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *FUSED.get_or_init(|| std::env::var_os("AM2_NO_FUSED").is_none()) {
            if let Some(out) = self.moe_fused(m, h, &x, chosen, &w) {
                return out;
            }
        }
        let mut acc = vec![0f32; m.down_exps.0[0].rows];
        for (&e, &we) in chosen.iter().zip(&w) {
            let (mut mid, gate) = match &m.gate_exps {
                Some(g) => {
                    let mut v = QMat::mul_many(&[&m.up_exps.0[e], &g.0[e]], &x);
                    let gv = v.pop().unwrap();
                    (v.pop().unwrap(), Some(gv))
                }
                None => (m.up_exps.0[e].mul(&x), None),
            };
            match gate {
                Some(gv) => {
                    mid.iter_mut().zip(&gv).for_each(|(u, g)| *u *= act(m.act, *g));
                }
                None => mid.iter_mut().for_each(|v| *v = act(m.act, *v)),
            }
            let o = m.down_exps.0[e].mul(&mid);
            acc.iter_mut().zip(&o).for_each(|(a, v)| *a += we * v);
        }
        let mut out = match &m.latent {
            Some((_, up)) => up.mul(&acc),
            None => acc,
        };
        if let Some(sh) = &m.shared {
            let gate = m.shared_gate.as_ref().map_or(1.0, |w| sigmoid(dot(w, h)));
            out.iter_mut().zip(&sh.forward(h)).for_each(|(a, b)| *a += b * gate);
        }
        out
    }

    /// Whether all of this expert's matrices were placed on a GPU (the first tier), as gpu::place counts it: such an
    /// expert is never given to another machine. One split between a GPU and the CPU can still go to another machine.
    pub fn expert_on_device(&self, layer: usize, e: usize) -> bool {
        #[cfg(feature = "gpu")]
        {
            self.moes().find(|m| m.layer == layer).is_some_and(|m| {
                e < m.n_expert && m.up_exps.0[e].gpu.is_some() && m.down_exps.0[e].gpu.is_some()
                    && m.gate_exps.as_ref().is_none_or(|g| g.0[e].gpu.is_some())
            })
        }
        #[cfg(not(feature = "gpu"))]
        {
            let _ = (layer, e);
            false
        }
    }

    /// The MoE layers, in order.
    /// Every matrix the forward pass multiplies by, for placing on devices: the ones every token uses (the output
    /// projection first, then each layer's attention / SSM / dense / shared-expert / latent ones), and the routed
    /// experts' matrices by (layer, expert). The embedding (one row read per token) and MLA's per-head absorbed
    /// slices stay on the CPU.
    #[allow(clippy::type_complexity)]
    pub fn matrices_mut(&mut self) -> (Vec<&mut QMat>, HashMap<(usize, usize), Vec<&mut QMat>>) {
        let mut experts: HashMap<(usize, usize), Vec<&mut QMat>> = HashMap::new();
        fn dense<'a>(d: &'a mut Dense, out: &mut Vec<&'a mut QMat>) {
            let Dense { gate, up, down, .. } = d;
            if let Some(g) = gate.as_mut() {
                out.push(g);
            }
            out.push(up);
            out.push(down);
        }
        let Model { output, hc_head, layers, ink, .. } = self;
        let mut every: Vec<&mut QMat> = vec![output];
        if let Some(ink) = ink.as_mut() {
            let (dense, exps) = ink.matrices_mut();
            every.extend(dense);
            experts.extend(exps);
        }
        if let Some(HcMix { down, up, .. }) = hc_head.as_mut() {
            every.extend([down, up]);
        }
        for layer in layers.iter_mut() {
            let Layer { parts, hc, ple } = layer;
            for HcMix { down, up, inject, .. } in hc.iter_mut().flatten() {
                every.extend([down, up]);
                every.extend(inject.as_mut());
            }
            if let Some(Ple { key, value, .. }) = ple.as_mut() {
                every.extend([key, value]);
            }
            for (_, b) in parts.iter_mut() {
                match b {
                    Block::Mamba(m) => {
                        let Mamba { ssm_in, ssm_out, .. } = m;
                        every.push(ssm_in);
                        every.push(ssm_out);
                    }
                    Block::Gdn(g) => {
                        let Gdn { qkv, z, ssm_out, .. } = g;
                        every.extend([qkv, z, ssm_out]);
                    }
                    Block::Attn(a) => {
                        let Attn { q, k, v, o, .. } = a;
                        every.extend([q, k, v, o]);
                    }
                    Block::Mla(m) => {
                        let Mla { q_a, q_b, kv_a, o, .. } = m;
                        if let Some((qa, _)) = q_a.as_mut() {
                            every.push(qa);
                        }
                        every.extend([q_b, kv_a, o]);
                    }
                    Block::Dense(d) => dense(d, &mut every),
                    Block::Moe(m) => {
                        let Moe { layer: l, latent, shared, gate_exps, up_exps, down_exps, .. } = m;
                        if let Some((a, b)) = latent.as_mut() {
                            every.push(a);
                            every.push(b);
                        }
                        if let Some(d) = shared.as_mut() {
                            dense(d, &mut every);
                        }
                        let l = *l;
                        if let Some(g) = gate_exps.as_mut() {
                            for (e, q) in g.0.iter_mut().enumerate() {
                                experts.entry((l, e)).or_default().push(q);
                            }
                        }
                        for (e, q) in up_exps.0.iter_mut().enumerate() {
                            experts.entry((l, e)).or_default().push(q);
                        }
                        for (e, q) in down_exps.0.iter_mut().enumerate() {
                            experts.entry((l, e)).or_default().push(q);
                        }
                    }
                }
            }
        }
        (every, experts)
    }

    /// How many rows (layers) the expert profile has.
    pub fn profile_layers(&self) -> usize {
        self.heat.len().checked_div(self.profile_experts).unwrap_or(0)
    }

    /// (layer, experts) of every MoE layer, and how many layers the expert profile has rows for.
    pub fn expert_layers(&self) -> (Vec<(usize, usize)>, usize) {
        match &self.ink {
            Some(ink) => { let c = ink.expert_counts(); let n = c.len(); (c, n) }
            None => (self.moes().map(|x| (x.layer, x.n_expert)).collect(), self.layers.len()),
        }
    }

    pub fn moes(&self) -> impl Iterator<Item = &Moe> {
        self.layers.iter().flat_map(|l| l.parts.iter()).filter_map(|(_, b)| if let Block::Moe(m) = b { Some(m) } else { None })
    }

    /// A one-line summary of the layers, for INFO.
    pub fn summary(&self) -> String {
        let mut c: Vec<(&str, usize)> = vec![];
        for (_, b) in self.layers.iter().flat_map(|l| l.parts.iter()) {
            let name = match b {
                Block::Mamba(_) => "mamba",
                Block::Gdn(_) => "gdn",
                Block::Attn(_) => "attention",
                Block::Mla(_) => "mla",
                Block::Dense(_) => "dense_ffn",
                Block::Moe(_) => "moe",
            };
            match c.iter_mut().find(|(n, _)| *n == name) {
                Some(e) => e.1 += 1,
                None => c.push((name, 1)),
            }
        }
        let mut s = c.iter().map(|(n, k)| format!("{n}_layers={k}")).collect::<Vec<_>>().join(" ");
        if let Some(l) = &self.loop_ {
            s.push_str(&format!(" loop={}..{}x{}/{}", l.start, l.end, self.passes(), l.passes));
        }
        s
    }
}

/// One step of a gated delta net's head. `s` holds the state by columns, as ggml keeps it: it decays, moves toward
/// `v` for key `k` by the delta rule, and is read by query `q`.
#[allow(clippy::too_many_arguments)]
fn delta_step(s: &mut [f32], k: &[f32], v: &[f32], q: &[f32], decay: f32, beta: f32, scale: f32, out: &mut [f32]) {
    s.iter_mut().for_each(|x| *x *= decay);
    for (j, row) in s.chunks_exact_mut(v.len()).enumerate() {
        let delta = (v[j] - dot(row, k)) * beta;
        row.iter_mut().zip(k).for_each(|(r, ki)| *r += delta * ki);
        out[j] = dot(row, q) * scale;
    }
}

fn softmax(v: &mut [f32]) {
    let m = v.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0f32;
    for s in v.iter_mut() {
        *s = exp_f32(*s - m);
        sum += *s;
    }
    v.iter_mut().for_each(|s| *s /= sum);
}

type Opened = (Gguf, HashMap<String, QMat>, HashMap<String, u64>, Vec<(usize, usize)>, Option<&'static [u8]>);

/// A GGUF's header, its tensors mapped in place, and each tensor's file offset (for a strata pack's check).
fn open_gguf(first: &Path) -> Result<Opened, String> {
    let shards = strata_gguf::shards(first);
    let mut tensors: HashMap<String, QMat> = HashMap::new();
    let mut offsets: HashMap<String, u64> = HashMap::new();
    let mut meta: Option<Gguf> = None;
    for p in &shards {
        let g = Gguf::open(p).map_err(|e| e.to_string())?;
        let f = std::fs::File::open(p).map_err(|e| format!("{}: {e}", p.display()))?;
        let mm: &'static memmap2::Mmap = Box::leak(Box::new(unsafe { memmap2::Mmap::map(&f) }.map_err(|e| e.to_string())?));
        crate::pack::mapped_file(mm);
        for t in &g.tensors {
            let n = t.expected_bytes().ok_or_else(|| format!("{}: unsupported type {}", t.name, t.type_name()))? as usize;
            let start = (g.data_start + t.offset) as usize;
            let cols = t.dims[0] as usize;
            tensors.insert(t.name.clone(), qmat(&mm[start..start + n], t.type_name(), t.elements() as usize / cols, cols));
            offsets.insert(t.name.clone(), g.data_start + t.offset);
        }
        if meta.is_none() {
            meta = Some(g);
        }
    }
    Ok((meta.ok_or("no shards")?, tensors, offsets, vec![], None))
}

/// A Kosha model pack (.kosha or .am2aipac, docs/PACK-FORMAT.md): the header is the GGUF's, kept verbatim; the tensors are mapped in
/// place from the pack. A stacked expert tensor is not one run of bytes there: each expert's slice sits in that
/// expert's record, and is named `<tensor>#<expert>` here (Experts::named puts them together).
#[cfg(feature = "aipac")]
fn open_aipac(path: &Path) -> Result<Opened, String> {
    let pk: &'static am2pack::Pack = Box::leak(Box::new(am2pack::Pack::open(path)?));
    let bad = |what: &str| format!("{}: {what}", path.display());
    let src = pk.source("model").ok_or_else(|| bad("the pack holds no model"))?;
    let g = Gguf::from_bytes(path, pk.gguf_header(src).ok_or_else(|| bad("the pack's model has no header"))?).map_err(|e| e.to_string())?;
    let mut tensors: HashMap<String, QMat> = HashMap::new();
    for t in &g.tensors {
        let n = t.expected_bytes().ok_or_else(|| format!("{}: unsupported type {}", t.name, t.type_name()))?;
        let (pt, bytes) = pk.tensor(src, &t.name).ok_or_else(|| bad(&format!("tensor {} is not in the pack", t.name)))?;
        let cols = t.dims[0] as usize;
        match (bytes, pt.split) {
            (Some(b), _) if b.len() as u64 >= n => { tensors.insert(t.name.clone(), qmat(&b[..n as usize], t.type_name(), t.elements() as usize / cols, cols)); }
            (None, Some(count)) if pt.len == n => {
                let rows = t.elements() as usize / cols / count as usize;
                for e in 0..count {
                    let (_, parts) = pk.expert(layer_of(&t.name).ok_or_else(|| bad(&format!("{}: not a layer's tensor", t.name)))?, e)
                        .ok_or_else(|| bad(&format!("{}: expert {e} has no record", t.name)))?;
                    let b = parts.iter().find(|(x, _)| x.name == t.name).ok_or_else(|| bad(&format!("{}: expert {e}'s record lacks it", t.name)))?.1;
                    tensors.insert(format!("{}#{e}", t.name), qmat(b, t.type_name(), rows, cols));
                }
            }
            _ => return Err(bad(&format!("tensor {} is not the size its header gives", t.name))),
        }
    }
    crate::pack::mapped_file(pk.bytes(0, pk.len()));
    let order = pk.index.experts.iter().map(|r| (r.layer as usize, r.expert as usize)).collect();
    Ok((g, tensors, HashMap::new(), order, Some(pk.bytes(0, pk.len()))))
}

#[cfg(not(feature = "aipac"))]
fn open_aipac(path: &Path) -> Result<Opened, String> {
    Err(format!("{}: this build reads no model packs (built without the aipac feature)", path.display()))
}

#[cfg(feature = "aipac")]
fn layer_of(name: &str) -> Option<u32> {
    name.strip_prefix("blk.")?.split('.').next()?.parse().ok()
}

fn qmat(data: &'static [u8], ty: String, rows: usize, cols: usize) -> QMat {
    QMat { data, row_bytes: QMat::row_bytes(&ty, cols), vdt: Vdt::of(&ty), ty, rows, cols, #[cfg(feature = "gpu")] gpu: None }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A prompt chunk's products equal one-at-a-time's exactly (forward_batch's tokens depend on it), for the integer
    /// K-quant path, the f32 fast path and the dequantizing fallback.
    /// exp_f32 is within an ulp of the true value and gives the same bits on every machine: the hash of its bits over a
    /// sweep is a constant, so this test fails on any CPU or OS where a single bit differs (it runs on the Mac too).
    #[test]
    fn exp_is_accurate_and_the_same_everywhere() {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mut worst = 0f64;
        for i in 0..200_000 {
            let x = -103.0f32 + i as f32 * (191.7 / 200_000.0);
            let y = exp_f32(x);
            h = (h ^ y.to_bits() as u64).wrapping_mul(0x0100_0000_01b3);
            let t = (x as f64).exp();
            if t.is_finite() && t > 1e-37 && t < 1e38 {
                let ulp = (f32::from_bits((t as f32).to_bits() + 1) - (t as f32)) as f64;
                worst = worst.max((y as f64 - t).abs() / ulp);
            }
        }
        assert!(worst <= 1.0, "within an ulp: {worst}");
        assert_eq!(exp_f32(0.0), 1.0);
        assert_eq!(exp_f32(-200.0), 0.0);
        assert!(exp_f32(100.0).is_infinite() && exp_f32(f32::NAN).is_nan());
        assert_eq!(h, EXP_SWEEP_HASH, "exp_f32's bits changed on this machine: {h:#x}");
    }
    const EXP_SWEEP_HASH: u64 = 0xcf06_e9bd_8437_6dda; // measured on x86-64 Linux; must hold on every machine

    /// A prompt chunk of a MoE model (tokens grouped per expert, each chosen expert's matrices applied once to all the
    /// tokens that chose it) gives every token's logits exactly as token by token does, with and without the loop.
    #[test]
    fn moe_chunk_equals_token_by_token_exactly() {
        use crate::testgguf::{tmp, Spec};
        let toks: Vec<u32> = (0..23).map(|i| (i * 37 + 5) % 256).collect();
        for (name, spec) in [("tiny-qwen3moe", Spec::tiny_qwen3moe()),
                             ("tiny-qwen3moe-loop", Spec { loop_: Some((1, 3, 2)), seed: 0x5EED_0005, ..Spec::tiny_qwen3moe() })] {
            let (m, _) = Model::load(&tmp(name, &spec), None).unwrap();
            let mut st = m.new_state();
            let one: Vec<Vec<f32>> = toks.iter().map(|&t| m.forward(&mut st, t)).collect();
            let mut st = m.new_state();
            let mut chunk = m.forward_batch_all(&mut st, &toks[..16]);
            chunk.extend(m.forward_batch_all(&mut st, &toks[16..]));
            assert!(one == chunk, "{name}: a chunk's logits are token by token's, bit for bit");
        }
    }

    /// The 56B-A5B shape in miniature: 120 experts per layer, top-5, narrow experts (the Workshop's fine-grained
    /// export: expert_feed_forward_length below the dense width), with the loop. A chunk equals token by token bit for
    /// bit; with `--resident-experts` (the page prefetch) and Q4_K experts the same; the routing picks 5 experts.
    #[test]
    fn a_120_expert_top_5_moe_runs_with_and_without_the_loop() {
        use crate::testgguf::{tmp, Spec};
        let toks: Vec<u32> = (0..19).map(|i| (i * 37 + 5) % 256).collect();
        let fine = Spec { n_expert: 120, top_k: 5, expert_ffn: 32, n_layer: 3, seed: 0x5EED_0120, ..Spec::tiny_qwen3moe() };
        for (name, spec) in [("tiny-qwen3moe-120", fine.clone()), ("tiny-qwen3moe-120-loop", Spec { loop_: Some((1, 3, 2)), ..fine.clone() }),
                             ("tiny-qwen3moe-120-q4k", Spec { ty: "Q4_K", n_embd: 256, n_head: 8, expert_ffn: 256, ffn: 256, ..fine.clone() })] {
            let (m, _) = Model::load(&tmp(name, &spec), None).unwrap();
            let e = m.moes().next().unwrap();
            assert_eq!((e.n_expert, e.top_k), (120, 5));
            let (chosen, w) = m.route(e, &vec![0.1; e.router.len() / 120]);
            assert_eq!(chosen.len(), 5);
            assert!((w.iter().sum::<f32>() - 1.0).abs() < 1e-5, "{name}: the weights are renormalised");
            let mut st = m.new_state();
            let one: Vec<Vec<f32>> = toks.iter().map(|&t| m.forward(&mut st, t)).collect();
            assert!(one.iter().flatten().all(|x| x.is_finite()));
            let mut st = m.new_state();
            let mut chunk = m.forward_batch_all(&mut st, &toks[..11]);
            chunk.extend(m.forward_batch_all(&mut st, &toks[11..]));
            assert!(one == chunk, "{name}: a chunk's logits are token by token's, bit for bit");
            m.prefetch.store(true, Ordering::Relaxed);
            let mut st = m.new_state();
            let pre: Vec<Vec<f32>> = toks.iter().map(|&t| m.forward(&mut st, t)).collect();
            assert!(one == pre, "{name}: the resident-experts tier changes nothing but the pages");
        }
    }

    /// A rows x cols matrix of `ty` with random bytes and finite f16 scales where the type keeps them.
    fn random_qmat(ty: &str, rows: usize, cols: usize, next: &mut dyn FnMut() -> u64) -> QMat {
        let rb = QMat::row_bytes(ty, cols);
        let mut data: Vec<u8> = (0..rows * rb).map(|_| next() as u8).collect();
        let (_, bb) = strata_gguf::block_geometry(ty).unwrap_or((1, 4));
        if ty == "F32" {
            for c in data.chunks_exact_mut(4) { c.copy_from_slice(&((next() % 2001) as f32 / 1000.0 - 1.0).to_le_bytes()); }
        } else {
            let f = strata_pack::num::f32_to_f16(0.01).to_le_bytes();
            for b in data.chunks_exact_mut(bb as usize) {
                match ty { "Q4_K" | "Q5_K" => { b[0..2].copy_from_slice(&f); b[2..4].copy_from_slice(&f); }
                           "Q6_K" => b[208..210].copy_from_slice(&f),
                           _ => b[0..2].copy_from_slice(&f) }
            }
        }
        QMat { data: Box::leak(data.into_boxed_slice()), ty: ty.into(), vdt: Vdt::of(ty), rows, cols, row_bytes: rb,
               #[cfg(feature = "gpu")] gpu: None }
    }

    /// The fused pass (a MoE layer's experts, MLA's heads) gives exactly what one product at a time gives: mixed types,
    /// sizes and inputs in one `mul_set`.
    #[test]
    fn mul_set_equals_one_by_one_exactly() {
        let mut seed = 0x0F05_ED00_1234_5678u64;
        let mut next = || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; seed };
        let shapes = [("Q4_K", 70, 512), ("Q5_K", 33, 256), ("Q6_K", 41, 512), ("Q8_0", 64, 192), ("F32", 9, 96), ("IQ3_XXS", 21, 512), ("Q5_0", 12, 64)];
        let mats: Vec<QMat> = shapes.iter().map(|&(ty, r, c)| random_qmat(ty, r, c, &mut next)).collect();
        let xs: Vec<Vec<f32>> = mats.iter().map(|q| (0..q.cols).map(|_| (next() % 4001) as f32 / 1000.0 - 2.0).collect()).collect();
        let jobs: Vec<(&QMat, &[f32])> = mats.iter().zip(&xs).map(|(q, x)| (q, &x[..])).collect();
        let fused = QMat::mul_set(&jobs).expect("no matrix on a GPU");
        assert_eq!(fused.len(), mats.len());
        for ((q, x), y) in mats.iter().zip(&xs).zip(&fused) {
            assert_eq!(y, &q.mul(x), "{}", q.ty);
        }
        // the same matrix twice with different inputs (an expert's up and gate share x; here they do not)
        let jobs = [(&mats[0], &xs[0][..]), (&mats[0], &xs[0][..])];
        let twice = QMat::mul_set(&jobs).unwrap();
        assert_eq!(twice[0], twice[1]);
    }

    /// matmul_set (a prompt chunk's experts) gives exactly what one matmul per matrix gives: mixed types and token counts.
    #[test]
    fn matmul_set_equals_matmul_exactly() {
        let mut seed = 0x7E57_5E70_0000_0001u64;
        let mut next = || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; seed };
        let shapes = [("Q4_K", 70, 512, 3), ("Q5_K", 33, 256, 1), ("Q6_K", 41, 512, 5), ("Q8_0", 64, 192, 2), ("F32", 9, 96, 4), ("IQ3_XXS", 21, 512, 3), ("Q5_0", 12, 64, 2)];
        let mats: Vec<QMat> = shapes.iter().map(|&(ty, r, c, _)| random_qmat(ty, r, c, &mut next)).collect();
        let xss: Vec<Vec<Vec<f32>>> = mats.iter().zip(&shapes).map(|(q, s)| (0..s.3).map(|_| (0..q.cols).map(|_| (next() % 4001) as f32 / 1000.0 - 2.0).collect()).collect()).collect();
        let jobs: Vec<(&QMat, &[Vec<f32>])> = mats.iter().zip(&xss).map(|(q, x)| (q, &x[..])).collect();
        let set = QMat::matmul_set(&jobs).expect("no matrix on a GPU");
        for ((q, xs), ys) in mats.iter().zip(&xss).zip(&set) {
            let want: Vec<Vec<f32>> = q.matmul(xs);
            assert_eq!(ys, &want, "{}", q.ty);
        }
    }

    #[test]
    fn matmul_equals_matvec_exactly() {
        let mut seed = 0x51_7CC1_B727_220Au64;
        let mut next = || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; seed };
        for ty in ["Q4_K", "Q6_K", "Q8_0", "F32", "Q5_0", "IQ3_XXS"] {
            let (rows, cols) = (37, 512);
            let rb = QMat::row_bytes(ty, cols);
            let mut data: Vec<u8> = (0..rows * rb).map(|_| next() as u8).collect();
            // keep the scales finite: f16 0.01 where each type keeps them
            let (be, bb) = strata_gguf::block_geometry(ty).unwrap_or((1, 4));
            let (be, bb) = (be as usize, bb as usize);
            if ty == "F32" {
                for c in data.chunks_exact_mut(4) { c.copy_from_slice(&((next() % 2001) as f32 / 1000.0 - 1.0).to_le_bytes()); }
            } else {
                let f = strata_pack::num::f32_to_f16(0.01).to_le_bytes();
                for b in data.chunks_exact_mut(bb) {
                    match ty { "Q4_K" => { b[0..2].copy_from_slice(&f); b[2..4].copy_from_slice(&f); }
                               "Q6_K" => b[208..210].copy_from_slice(&f),
                               _ => b[0..2].copy_from_slice(&f) }
                }
            }
            let _ = be;
            let q = QMat { data: Box::leak(data.into_boxed_slice()), ty: ty.into(), vdt: Vdt::of(ty), rows, cols, row_bytes: rb,
                           #[cfg(feature = "gpu")] gpu: None };
            let xs: Vec<Vec<f32>> = (0..5).map(|_| (0..cols).map(|_| (next() % 4001) as f32 / 1000.0 - 2.0).collect()).collect();
            let batched = q.matmul(&xs);
            for (t, x) in xs.iter().enumerate() {
                assert_eq!(batched[t], q.mul(x), "{ty}: input {t}");
            }
            assert!(q.matmul(&[]).is_empty(), "{ty}: an empty chunk is an empty answer");
        }
    }

    #[test]
    fn activation_rounding_as_ggml() {
        // Q8_K: the signed maximum maps to -127 x d, everything else rounds half to even on that grid
        let mut x = vec![0f32; 256];
        x[0] = -2.0;
        x[1] = 1.0;
        x[2] = 0.5 * 2.0 / 127.0; // exactly half a step: rounds to 0 (even)
        let y = Vdt::Q8K.round_trip(&x);
        assert_eq!((y[0], y[2]), (-2.0, 0.0));
        assert!((y[1] - 1.0).abs() < 2.0 / 127.0);
        // Q8_0: the scale is stored as f16, and halves round away from zero
        let mut x = vec![0f32; 32];
        x[0] = 127.0;
        x[1] = 0.5;
        let y = Vdt::Q8_0.round_trip(&x);
        assert_eq!((y[0], y[1]), (127.0, 1.0));
        // a length that is not whole blocks passes through
        assert_eq!(Vdt::Q8K.round_trip(&[0.3, 0.7]), vec![0.3, 0.7]);
    }

    #[test]
    fn delta_rule_recalls_the_value_of_a_unit_key() {
        // with beta 1 and a unit key the state maps the key to the value at once, and later keys can be taken back
        let (k, v) = ([1.0f32, 0.0], [3.0f32, -2.0]);
        let mut s = vec![0f32; 4];
        let mut out = [0f32; 2];
        delta_step(&mut s, &k, &v, &k, 1.0, 1.0, 1.0, &mut out);
        assert_eq!(out, v);
        // half the state decays away, and beta 0.5 moves it halfway back
        delta_step(&mut s, &k, &v, &k, 0.5, 0.5, 1.0, &mut out);
        assert_eq!(out, [2.25, -1.5]);
        // a read does not depend on the scale of the state's other key
        let k2 = [0.0f32, 1.0];
        delta_step(&mut s, &k2, &[7.0, 9.0], &k, 1.0, 1.0, 2.0, &mut out);
        assert_eq!(out, [4.5, -3.0]);
    }

    #[test]
    fn rope_pairs() {
        let r = |neox| Rope { n_dims: 4, base: 10000.0, freq_scale: 1.0, ext_factor: 0.0, attn_factor: 1.0, corr: [0.0, 3.0], neox, factors: None, sections: None };
        let x = [1.0f32, 2.0, 3.0, 4.0];
        let mut a = x;
        r(false).apply(&mut a, 0);
        assert_eq!(a, x); // position 0 is the identity
        // NORM rotates (x0, x1) by pos * base^0; NEOX rotates (x0, x2)
        let (c, s) = (1f32.cos(), 1f32.sin());
        let mut a = x;
        r(false).apply(&mut a, 1);
        assert!((a[0] - (c - 2.0 * s)).abs() < 1e-6 && (a[1] - (s + 2.0 * c)).abs() < 1e-6);
        let mut a = x;
        r(true).apply(&mut a, 1);
        assert!((a[0] - (c - 3.0 * s)).abs() < 1e-6 && (a[2] - (s + 3.0 * c)).abs() < 1e-6);
    }

    /// qwen4exp's interleaved M-RoPE (64 rotated dims, sections 11/11/10/0): equal axes are the 1-D rope bit for bit;
    /// otherwise pair i takes axis i % 3 (t, h, w), with that axis' own angle chain.
    #[test]
    fn imrope_pairs() {
        let mut r = Rope { n_dims: 64, base: 10_000_000.0, freq_scale: 1.0, ext_factor: 0.0, attn_factor: 1.0, corr: [0.0, 63.0], neox: true,
                           factors: None, sections: Some([11, 11, 10, 0]) };
        for p in [0usize, 1, 7, 4093] {
            let a = r.table_multi([p; 3]);
            r.sections = None;
            assert_eq!(a, r.table(p));
            r.sections = Some([11, 11, 10, 0]);
        }
        let p = [5usize, 9, 13];
        let m = r.table_multi(p);
        let axes: Vec<Vec<f32>> = p.iter().map(|&v| r.table(v)).collect();
        for i in 0..32 {
            assert_eq!(&m[2 * i..2 * i + 2], &axes[i % 3][2 * i..2 * i + 2], "pair {i}");
        }
        // the rotation itself: NEOX halves with those pairs
        let x: Vec<f32> = (0..64).map(|v| v as f32 * 0.1 + 1.0).collect();
        let mut y = x.clone();
        r.apply_at(&mut y, p);
        for i in 0..32 {
            let (c, s) = (m[2 * i], m[2 * i + 1]);
            assert_eq!(y[i], x[i] * c - x[i + 32] * s);
            assert_eq!(y[i + 32], x[i] * s + x[i + 32] * c);
        }
    }
}

/// AM2_TIMES=1: where a request's time went, by block kind (printed by the server loop as INFO times_ms=...).
pub mod times {
    use super::Block;
    use std::sync::atomic::{AtomicU64, Ordering};
    pub const OUTPUT: usize = 6;
    /// time inside products on a device (part of the kinds above, not beside them) and how many there were
    pub const DEVICE: usize = 7;
    pub const DEVICE_CALLS: usize = 8;
    const NAMES: [&str; 9] = ["mamba", "gdn", "attn", "mla", "dense", "moe", "output", "device", "device_calls"];
    static NS: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    pub fn on() -> bool {
        *ON.get_or_init(|| std::env::var_os("AM2_TIMES").is_some())
    }
    pub fn kind(b: &Block) -> usize {
        match b { Block::Mamba(_) => 0, Block::Gdn(_) => 1, Block::Attn(_) => 2, Block::Mla(_) => 3, Block::Dense(_) => 4, Block::Moe(_) => 5 }
    }
    pub fn add(k: usize, t0: std::time::Instant) {
        NS[k].fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
    pub fn device(t0: std::time::Instant) {
        if on() {
            add(DEVICE, t0);
            NS[DEVICE_CALLS].fetch_add(1_000_000, Ordering::Relaxed);
        }
    }
    /// "moe=1234,mla=567,..." in ms since the last call, the non-zero ones; resets them.
    pub fn take() -> String {
        NAMES.iter().zip(&NS).filter_map(|(n, v)| {
            let ns = v.swap(0, Ordering::Relaxed);
            (ns > 0).then(|| format!("{n}={}", ns / 1_000_000))
        }).collect::<Vec<_>>().join(",")
    }
}
