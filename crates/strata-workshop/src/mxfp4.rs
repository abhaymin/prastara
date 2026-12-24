//! MXFP4 (OCP Microscaling, "MX" v1.0): blocks of 32 values, each an E2M1 4-bit float (±0, 0.5, 1, 1.5, 2, 3, 4, 6),
//! sharing one E8M0 scale (a power of two) per block. The bytes are ggml's `GGML_TYPE_MXFP4` (type 39) exactly:
//! a block is 17 bytes, the scale byte `e` first, then 16 bytes of nibbles; byte `j` holds element `j` in its low
//! nibble and element `j + 16` in its high nibble. A nibble indexes ggml's `kvalues_mxfp4` (the E2M1 values doubled:
//! 0, 1, 2, 3, 4, 6, 8, 12, then the same negated), and a value is `kvalues[nibble] · 2^(e − 128)`.
//!
//! **The scale.** `e = floor(log2(amax)) − 2 + 127` for the block's largest magnitude `amax` (OCP's rule: the largest
//! value lands in [4, 8) of E2M1's range, i.e. [8, 16) of the doubled grid). `floor(log2)` is taken exactly, from the
//! float's exponent. ggml's `quantize_row_mxfp4_ref` takes it from `log2f`, which rounds up for an `amax` within a
//! rounding step below a power of two; there (and only there) ggml would pick the next scale. Either scale is a valid
//! MXFP4 block that ggml decodes; this one is the same on every device. A block whose `amax` is below `2^-125`
//! (zeros included) gets `e = 0`, as ggml writes for zeros.
//!
//! **Rounding.** To the nearest grid value; a tie goes to the smaller magnitude (ggml's `best_index_mxfp4` keeps the
//! first of equal errors, and its table is in rising magnitude). Above 12 (doubled) everything is 12. A value that
//! rounds to zero is written +0 (nibble 0), whatever its sign.
//!
//! **Fake quantization** ([`fake_quant`], [`fake_quant_effective`]) is the same rounding written as candle tensor
//! operations (comparisons, an exact power-of-two table, divisions by powers of two), so it runs on any device and
//! gives exactly the values [`quantize_row`] then [`dequantize_row`] give. Training with `--native mxfp4` sees these
//! values in its forward pass ([`crate::model::LlamaModel::set_native`]); the merge writes the same bytes.

use candle_core::{DType, Device, Tensor};

/// Values per block.
pub const BLOCK: usize = 32;
/// Bytes per block: the scale, then 16 bytes of nibbles.
pub const BLOCK_BYTES: usize = 17;
/// ggml's type id for MXFP4.
pub const GGML_TYPE: u32 = 39;
/// llama.cpp's `LLAMA_FTYPE_MOSTLY_MXFP4_MOE`: the file type of a GGUF whose experts are MXFP4.
pub const FILE_TYPE_MOE: u32 = 38;
/// ggml's `kvalues_mxfp4`: the E2M1 values doubled, by nibble.
pub const KVALUES: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

/// The smallest exponent a block takes (its scale byte is then 0).
const MIN_EXP: i32 = -125;

/// `floor(log2(amax))`, exactly, clamped below at -125 (so the scale byte is 0 to 254).
pub fn block_exponent(amax: f32) -> i32 {
    if !(amax >= f32::from_bits(((MIN_EXP + 127) as u32) << 23)) {
        return MIN_EXP;
    }
    if !amax.is_finite() {
        return 127;
    }
    ((amax.to_bits() >> 23) & 0xff) as i32 - 127
}

/// `2^k` as an f32, exactly (subnormal below -126), for k in -149..=127.
pub fn pow2(k: i32) -> f32 {
    if k >= -126 {
        f32::from_bits(((k + 127) as u32) << 23)
    } else {
        f32::from_bits(1u32 << (k + 149))
    }
}

/// The scale byte of a block with exponent `e` ([`block_exponent`]).
pub fn scale_byte(e: i32) -> u8 {
    (e - 2 + 127) as u8
}

/// The step `2^(byte − 128)` a scale byte stands for (ggml's `GGML_E8M0_TO_FP32_HALF`).
pub fn scale_value(byte: u8) -> f32 {
    pow2(byte as i32 - 128)
}

/// The nibble for `x` in a block of step `d` (see the module documentation).
pub fn nibble(x: f32, d: f32) -> u8 {
    let m = (x / d).abs();
    let i = if m <= 0.5 {
        0
    } else if m <= 1.5 {
        1
    } else if m <= 2.5 {
        2
    } else if m <= 3.5 {
        3
    } else if m <= 5.0 {
        4
    } else if m <= 7.0 {
        5
    } else if m <= 10.0 {
        6
    } else {
        7
    };
    if i > 0 && x < 0.0 { i + 8 } else { i }
}

/// One block of 32 values as its 17 bytes.
pub fn quantize_block(x: &[f32], out: &mut [u8]) {
    debug_assert!(x.len() == BLOCK && out.len() == BLOCK_BYTES);
    let amax = x.iter().fold(0f32, |m, v| m.max(v.abs()));
    let e = block_exponent(amax);
    let byte = scale_byte(e);
    let d = scale_value(byte);
    out[0] = byte;
    for j in 0..BLOCK / 2 {
        out[1 + j] = nibble(x[j], d) | (nibble(x[j + BLOCK / 2], d) << 4);
    }
}

/// A row (its length a multiple of 32) as MXFP4 bytes.
pub fn quantize_row(x: &[f32]) -> Vec<u8> {
    assert!(x.len() % BLOCK == 0, "MXFP4 rows are whole blocks of {BLOCK} (got {} values)", x.len());
    let mut out = vec![0u8; x.len() / BLOCK * BLOCK_BYTES];
    for (b, o) in x.chunks_exact(BLOCK).zip(out.chunks_exact_mut(BLOCK_BYTES)) {
        quantize_block(b, o);
    }
    out
}

/// MXFP4 bytes (whole blocks) back to values.
pub fn dequantize_row(bytes: &[u8]) -> Vec<f32> {
    assert!(bytes.len() % BLOCK_BYTES == 0, "{} bytes are not whole MXFP4 blocks", bytes.len());
    let mut out = Vec::with_capacity(bytes.len() / BLOCK_BYTES * BLOCK);
    for b in bytes.chunks_exact(BLOCK_BYTES) {
        let d = scale_value(b[0]);
        let mut y = [0f32; BLOCK];
        for j in 0..BLOCK / 2 {
            y[j] = KVALUES[(b[1 + j] & 0x0f) as usize] as f32 * d;
            y[j + BLOCK / 2] = KVALUES[(b[1 + j] >> 4) as usize] as f32 * d;
        }
        out.extend_from_slice(&y);
    }
    out
}

/// `x` rounded to MXFP4 and back (on the CPU, value by value).
pub fn round_trip(x: &[f32]) -> Vec<f32> {
    dequantize_row(&quantize_row(x))
}

// ------------------------------------------------------------------------------------------------ on tensors

/// Offset of exponent 0 in the power-of-two table ([`pow2_table`]): it covers 2^-160 .. 2^139 (the ends are clamped).
const TABLE_ZERO: i32 = 160;
const TABLE_LEN: usize = 300;

/// `2^(i − 160)` for i in 0..300 (0 below 2^-149, f32::MAX-ish exponents capped at 2^127), exactly.
fn pow2_table(dev: &Device) -> candle_core::Result<Tensor> {
    let v: Vec<f32> = (0..TABLE_LEN as i32).map(|i| {
        let k = i - TABLE_ZERO;
        if k < -149 { 0.0 } else { pow2(k.min(127)) }
    }).collect();
    Tensor::from_vec(v, (TABLE_LEN,), dev)
}

/// Exponents (f32 holding whole numbers, `[n]`) to their powers of two, by the table.
fn lookup(table: &Tensor, k: &Tensor) -> candle_core::Result<Tensor> {
    let idx = (k + TABLE_ZERO as f64)?.clamp(0f32, (TABLE_LEN - 1) as f32)?.to_dtype(DType::U32)?;
    table.index_select(&idx, 0)
}

/// Rows of whole blocks at most this many values at once (bounds the temporaries; the result does not depend on it,
/// every block being independent).
const CHUNK_VALUES: usize = 1 << 22;

/// `w` (`[rows, cols]`, cols a multiple of 32, any float dtype) rounded to MXFP4 along its rows and back, as f32 on
/// its device: exactly [`round_trip`] of each row.
pub fn fake_quant(w: &Tensor) -> candle_core::Result<Tensor> {
    let (rows, cols) = w.dims2()?;
    if cols % BLOCK != 0 {
        candle_core::bail!("MXFP4 needs rows of whole {BLOCK}-value blocks; this matrix's rows are {cols} long");
    }
    let table = pow2_table(w.device())?;
    let step = (CHUNK_VALUES / cols.max(1)).max(1);
    let mut parts = Vec::new();
    for r0 in (0..rows).step_by(step) {
        let n = step.min(rows - r0);
        let x = w.narrow(0, r0, n)?.to_dtype(DType::F32)?;
        parts.push(fake_quant_f32(&x, &table)?);
    }
    if parts.len() == 1 { Ok(parts.pop().unwrap()) } else { Tensor::cat(&parts, 0) }
}

fn fake_quant_f32(x: &Tensor, table: &Tensor) -> candle_core::Result<Tensor> {
    let (rows, cols) = x.dims2()?;
    let nb = rows * cols / BLOCK;
    let blocks = x.contiguous()?.reshape((nb, BLOCK))?;
    let amax = blocks.abs()?.max_keepdim(1)?.maximum(pow2(MIN_EXP))?.reshape((nb,))?;
    // floor(log2 amax) from the logarithm, then made exact against the table: 2^e <= amax < 2^(e+1)
    let e0 = (amax.log()? * std::f64::consts::LOG2_E)?.floor()?;
    let p = lookup(table, &e0)?;
    let down = p.gt(&amax)?.to_dtype(DType::F32)?;
    let up = (p * 2.0)?.le(&amax)?.to_dtype(DType::F32)?;
    let e = ((e0 - down)? + up)?.maximum(MIN_EXP as f32)?;
    let d = lookup(table, &(e - 3.0)?)?.reshape((nb, 1))?;
    let y = blocks.broadcast_div(&d)?;
    let m = y.abs()?;
    let step = |t: f64, w: f64| -> candle_core::Result<Tensor> { m.gt(t)?.to_dtype(DType::F32)? * w };
    let q = (((((step(0.5, 1.0)? + step(1.5, 1.0)?)? + step(2.5, 1.0)?)? + step(3.5, 1.0)?)? + step(5.0, 2.0)?)? + step(7.0, 2.0)?)?;
    let q = (q + step(10.0, 4.0)?)?;
    // the sign of x; a value that rounds to zero is +0, as its nibble 0 decodes
    let sign = ((blocks.ge(0f32)?.to_dtype(DType::F32)? * 2.0)? - 1.0)?;
    let v = (&q * sign)?.broadcast_mul(&d)?;
    q.gt(0f32)?.where_cond(&v, &v.zeros_like()?)?.reshape((rows, cols))
}

/// The effective weight `W + s · B A` (`w` `[out, in]` in any float dtype, `a` `[r, in]`, `b` `[out, r]`, f32),
/// rounded to MXFP4 and back: what a native-MXFP4 run's forward pass multiplies by, and what the merge writes. One
/// function for both, so on one kind of device the two give the same bits.
pub fn fake_quant_effective(w: &Tensor, a: &Tensor, b: &Tensor, scaling: f64) -> candle_core::Result<Tensor> {
    let (rows, cols) = w.dims2()?;
    if cols % BLOCK != 0 {
        candle_core::bail!("MXFP4 needs rows of whole {BLOCK}-value blocks; this matrix's rows are {cols} long");
    }
    let table = pow2_table(w.device())?;
    let step = (CHUNK_VALUES / cols.max(1)).max(1);
    let mut parts = Vec::new();
    for r0 in (0..rows).step_by(step) {
        let n = step.min(rows - r0);
        let x = effective_slice(w, a, b, scaling, r0, n)?;
        parts.push(fake_quant_f32(&x, &table)?);
    }
    if parts.len() == 1 { Ok(parts.pop().unwrap()) } else { Tensor::cat(&parts, 0) }
}

/// Rows `r0 .. r0 + n` of `W + s · B A`, in f32 (unrounded).
fn effective_slice(w: &Tensor, a: &Tensor, b: &Tensor, scaling: f64, r0: usize, n: usize) -> candle_core::Result<Tensor> {
    let base = w.narrow(0, r0, n)?.to_dtype(DType::F32)?;
    let delta = (b.narrow(0, r0, n)?.contiguous()?.matmul(&a.contiguous()?)? * scaling)?;
    base + delta
}

/// `W + s · B A` in f32 without rounding (the merge's non-native path uses its own arithmetic; this is for tests).
pub fn effective(w: &Tensor, a: &Tensor, b: &Tensor, scaling: f64) -> candle_core::Result<Tensor> {
    let rows = w.dim(0)?;
    effective_slice(w, a, b, scaling, 0, rows)
}

/// The MXFP4 bytes of a matrix whose values are already on the grid (a [`fake_quant`] result): each row quantized
/// (which gives back the same values: the rounding is idempotent).
pub fn encode_matrix(values: &[f32], cols: usize) -> Vec<u8> {
    assert!(cols % BLOCK == 0 && values.len() % cols == 0);
    quantize_row(values)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noise(seed: u64, n: usize, scale: f32) -> Vec<f32> {
        let mut s = seed;
        (0..n).map(|_| {
            s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = s;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            (((z ^ (z >> 31)) >> 40) as f32 / 8_388_608.0 - 1.0) * scale
        }).collect()
    }

    #[test]
    fn a_block_is_17_bytes_scale_first_low_nibble_first() {
        // amax 6 -> floor(log2 6) = 2 -> byte 127, step 0.5: 6 is 12 (nibble 7), -1 is -2 (nibble 10), 0.25 ties to 0
        let mut x = vec![0f32; 32];
        x[0] = 6.0;
        x[16] = -1.0;
        x[1] = 0.25;
        x[17] = 0.75; // 1.5 steps: a tie between 1 and 2, the smaller wins
        let b = quantize_row(&x);
        assert_eq!(b.len(), 17);
        assert_eq!(b[0], 127);
        assert_eq!(b[1], 0x7 | (0xA << 4));
        assert_eq!(b[2], 0x0 | (0x1 << 4));
        let y = dequantize_row(&b);
        assert_eq!((y[0], y[16], y[1], y[17]), (6.0, -1.0, 0.0, 0.5));
    }

    #[test]
    fn zeros_and_tiny_blocks_take_scale_zero() {
        assert_eq!(quantize_row(&[0f32; 32]), [vec![0u8], vec![0u8; 16]].concat());
        assert_eq!(quantize_row(&[-0.0f32; 32])[1..], [0u8; 16]);
        let tiny = vec![1e-40f32; 32];
        assert_eq!(quantize_row(&tiny)[0], 0);
    }

    #[test]
    fn every_grid_value_round_trips_and_the_rounding_is_idempotent() {
        let x = noise(7, 32 * 64, 0.05);
        let once = round_trip(&x);
        assert_eq!(round_trip(&once), once);
        assert_eq!(quantize_row(&once), quantize_row(&x));
        // every E2M1 value times a scale is exact
        for (n, k) in KVALUES.iter().enumerate() {
            let mut b = vec![120u8];
            b.extend(vec![(n as u8) | ((n as u8) << 4); 16]);
            let v = dequantize_row(&b);
            assert!(v.iter().all(|y| *y == *k as f32 * scale_value(120)));
        }
    }

    #[test]
    fn the_error_is_within_half_a_step_and_large_values_clamp() {
        let x = noise(3, 32 * 32, 1.0);
        let y = round_trip(&x);
        for (bx, by) in x.chunks(32).zip(y.chunks(32)) {
            let amax = bx.iter().fold(0f32, |m, v| m.max(v.abs()));
            let d = pow2(block_exponent(amax) - 3);
            for (a, b) in bx.iter().zip(by) {
                if a.abs() > 12.0 * d {
                    // above the grid's top (as the OCP scale rule and ggml have it): the largest value, signed
                    assert_eq!(*b, 12.0 * d * a.signum(), "{a} clamps");
                } else {
                    // the grid's widest gap (8 to 12) is 4 steps: half of it is 2
                    assert!((a - b).abs() <= 2.0 * d + 1e-12, "{a} -> {b} (step {d})");
                }
            }
        }
        // just below a power of two: the exact floor(log2) keeps the lower scale, and 15.99 steps clamp to 12
        let mut v = vec![0f32; 32];
        v[0] = f32::from_bits(4.0f32.to_bits() - 1);
        let b = quantize_row(&v);
        assert_eq!(b[0], scale_byte(1));
        assert_eq!(dequantize_row(&b)[0], 3.0);
    }

    #[test]
    fn the_tensor_rounding_is_the_byte_rounding() {
        let mut x = noise(11, 64 * 96, 0.08);
        // edge cases: exact ties, powers of two, values just below them, zeros, a block of zeros
        let d = 0.125f32;
        for (i, m) in [0.5f32, 1.5, 2.5, 3.5, 5.0, 7.0, 10.0, 13.0, 16.0].iter().enumerate() {
            x[i] = m * d;
            x[40 + i] = -m * d;
        }
        x[20] = f32::from_bits(2.0f32.to_bits() - 1);
        x[21] = -0.0;
        for v in &mut x[96 * 3..96 * 3 + 32] {
            *v = 0.0;
        }
        x[96 * 5] = 1e-39;
        let t = Tensor::from_vec(x.clone(), (64, 96), &Device::Cpu).unwrap();
        let got: Vec<f32> = fake_quant(&t).unwrap().flatten_all().unwrap().to_vec1().unwrap();
        let want = round_trip(&x);
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            assert_eq!(g.to_bits(), w.to_bits(), "value {i}: {} gives {g} on tensors, {w} in bytes", x[i]);
        }
        // bf16 input: the same as rounding its f32 widening
        let tb = t.to_dtype(DType::BF16).unwrap();
        let wide: Vec<f32> = tb.to_dtype(DType::F32).unwrap().flatten_all().unwrap().to_vec1().unwrap();
        let got: Vec<f32> = fake_quant(&tb).unwrap().flatten_all().unwrap().to_vec1().unwrap();
        assert_eq!(got, round_trip(&wide));
        // MXFP4 values fit bf16 exactly
        let back: Vec<f32> = Tensor::from_vec(want.clone(), (64, 96), &Device::Cpu).unwrap().to_dtype(DType::BF16).unwrap()
            .to_dtype(DType::F32).unwrap().flatten_all().unwrap().to_vec1().unwrap();
        assert_eq!(back, want);
    }

    #[test]
    fn the_effective_weight_with_a_zero_b_is_the_weight() {
        let w = Tensor::from_vec(noise(5, 32 * 64, 0.1), (32, 64), &Device::Cpu).unwrap();
        let a = Tensor::from_vec(noise(6, 4 * 64, 0.1), (4, 64), &Device::Cpu).unwrap();
        let b = Tensor::zeros((32, 4), DType::F32, &Device::Cpu).unwrap();
        let x: Vec<f32> = fake_quant_effective(&w, &a, &b, 2.0).unwrap().flatten_all().unwrap().to_vec1().unwrap();
        let y: Vec<f32> = fake_quant(&w).unwrap().flatten_all().unwrap().to_vec1().unwrap();
        assert_eq!(x, y);
    }
}
