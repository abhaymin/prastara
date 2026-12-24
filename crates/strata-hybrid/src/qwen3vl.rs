//! The Qwen3-VL image encoder (mmproj `projector_type qwen3vl_merger`, no deepstack) on the CPU, in Rust: a ViT whose
//! patch embedding is the Conv3d's two temporal slices summed (a still picture is both frames), learned positions on a
//! square grid resized bilinearly with aligned corners to the picture's grid, 2D vision RoPE (y on the first quarter
//! pairs, x on the second), then 2x2 patches merged and a two-layer GELU merger to the text model's width.
//! The math follows llama.cpp's tools/mtmd/models/qwen3vl.cpp and the helpers it calls (the parity oracle, 72a780e6):
//! - preprocessing (mtmd-image.cpp, dyn_size): smart_resize to multiples of patch * merge = 32 within the token
//!   limits (8..4096 tokens unless --min-tokens / --max-tokens; Python's round-half-even), Pillow's bicubic resize
//!   (fixed point, a = -0.5), no padding, x / 255 then (x - mean) / std;
//! - the whole ViT runs in merge order: token i = ((ty * nx + tx) * 2 + dy) * 2 + dx, so the merger's input is each
//!   token's four rows side by side;
//! - every product with a BF16 weight takes its input rounded to bf16 (ggml's BF16 vec_dot_type), F16 weights round
//!   it to f16 as in vision.rs; the patch embedding is ggml_conv_2d, whose im2col is F16 unless the kernel is BF16:
//!   with an F32 (or F16) kernel both the pixels and the kernel are rounded to f16 (with BF16, all f32);
//! - attention is mtmd's default flash attention on the CPU: K and V cast to f16, Q in f32, softmax in f32;
//! - GELU is ggml_gelu: the tanh form looked up through f16 (GGML_GELU_FP16), x itself above 10 and 0 below -10.
//!   (AM2_VIS_F32_ACT=1 keeps every input in f32, for comparisons.)
//! The result is a strata-vision record's rows: n_tokens = nx * ny over the merged grid, row-major (y, then x).

use crate::vision::{attention, layer_norm, Linear};
use rayon::prelude::*;
use std::path::Path;
use strata_pack::num::{f16_to_f32, f32_to_f16};

pub const PROJECTOR_TYPE: &str = "qwen3vl_merger";

struct Block {
    ln1: (Vec<f32>, Vec<f32>),
    ln2: (Vec<f32>, Vec<f32>),
    qkv: Linear,
    out: Linear,
    up: Linear,
    down: Linear,
}

pub struct Qwen3vl {
    pub patch: usize,
    pub merge: usize,
    pub n_embd: usize,
    pub n_head: usize,
    pub out_dim: usize,
    eps: f32,
    mean: [f32; 3],
    std: [f32; 3],
    /// the image-token limits (mtmd's set_limit_image_tokens(8, 4096), or --min-tokens / --max-tokens)
    pub min_tokens: usize,
    pub max_tokens: usize,
    patch_embd: Linear,
    patch_bias: Vec<f32>,
    /// [side * side][n_embd]
    pos: Vec<f32>,
    side: usize,
    pre_ln: Option<(Vec<f32>, Vec<f32>)>,
    post_ln: Option<(Vec<f32>, Vec<f32>)>,
    blocks: Vec<Block>,
    mm0: Linear,
    mm2: Linear,
    /// ggml_gelu through f16: the result for each f16 input bit pattern
    gelu_table: Vec<f32>,
    f32_act: bool,
}

/// A preprocessed picture: [height][width][3] normalised floats, both sides multiples of patch * merge.
pub struct Picture {
    pub width: usize,
    pub height: usize,
    pub data: Vec<f32>,
}

/// One encoded picture: [nx * ny][out_dim] rows over the merged grid.
pub struct Encoded {
    pub rows: Vec<f32>,
    pub nx: usize,
    pub ny: usize,
}

fn gelu_tanh(x: f32) -> f32 {
    const GELU_COEF_A: f32 = 0.044715;
    const SQRT_2_OVER_PI: f32 = 0.797_884_6;
    0.5 * x * (1.0 + (SQRT_2_OVER_PI * x * (1.0 + GELU_COEF_A * x * x)).tanh())
}

/// img_tool::calc_size_preserved_ratio without longest_edge (transformers' smart_resize, in f32 as mtmd computes it).
pub fn smart_resize(width: usize, height: usize, align: usize, min_pixels: usize, max_pixels: usize, half_even: bool) -> (usize, usize) {
    let f = align as f32;
    let round_by = |x: f32| {
        let q = x / f;
        (if half_even { q.round_ties_even() } else { q.round() }) as i64 * align as i64
    };
    let ceil_by = |x: f32| (x / f).ceil() as i64 * align as i64;
    let floor_by = |x: f32| (x / f).floor() as i64 * align as i64;
    let a = align as i64;
    let mut w_bar = a.max(round_by(width as f32));
    let mut h_bar = a.max(round_by(height as f32));
    if max_pixels > 0 && h_bar * w_bar > max_pixels as i64 {
        let beta = (height as f32 * width as f32 / max_pixels as f32).sqrt();
        h_bar = a.max(floor_by(height as f32 / beta));
        w_bar = a.max(floor_by(width as f32 / beta));
    } else if min_pixels > 0 && h_bar * w_bar < min_pixels as i64 {
        let beta = (min_pixels as f32 / (height as f32 * width as f32)).sqrt();
        h_bar = ceil_by(height as f32 * beta);
        w_bar = ceil_by(width as f32 * beta);
    }
    (w_bar as usize, h_bar as usize)
}

/// Pillow's separable bicubic resample (a = -0.5, 22-bit fixed point), as mtmd's img_tool::resize_pillow: the
/// horizontal pass first, then the vertical one, each only when that side changes.
pub fn resize_bicubic(src: &[u8], sw: usize, sh: usize, tw: usize, th: usize) -> Vec<u8> {
    const PREC: u32 = 22;
    fn filter(x: f64) -> f64 {
        let x = x.abs();
        const A: f64 = -0.5;
        if x < 1.0 {
            ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
        } else if x < 2.0 {
            (((x - 5.0) * x + 8.0) * x - 4.0) * A
        } else {
            0.0
        }
    }
    // (ksize, bounds [xmin, xcnt] per output, fixed-point weights [out][ksize])
    fn weights(in_size: usize, out_size: usize) -> (usize, Vec<(usize, usize)>, Vec<i32>) {
        let scale = in_size as f64 / out_size as f64;
        let filterscale = scale.max(1.0);
        let support = 2.0 * filterscale;
        let ksize = support.ceil() as usize * 2 + 1;
        let mut pre = vec![0f64; out_size * ksize];
        let mut bounds = vec![(0usize, 0usize); out_size];
        for xx in 0..out_size {
            let center = (xx as f64 + 0.5) * scale;
            let ss = 1.0 / filterscale;
            let xmin = ((center - support + 0.5) as i64).max(0);
            let xmax = ((center + support + 0.5) as i64).min(in_size as i64) - xmin;
            let mut ww = 0.0;
            for x in 0..xmax {
                let w = filter((x as f64 + xmin as f64 - center + 0.5) * ss);
                pre[xx * ksize + x as usize] = w;
                ww += w;
            }
            if ww != 0.0 {
                for x in 0..xmax as usize {
                    pre[xx * ksize + x] /= ww;
                }
            }
            bounds[xx] = (xmin as usize, xmax.max(0) as usize);
        }
        let fxp = (1u64 << PREC) as f64;
        let w = pre.iter().map(|p| (p * fxp + if *p < 0.0 { -0.5 } else { 0.5 }) as i32).collect();
        (ksize, bounds, w)
    }
    let clip8 = |v: i64| -> u8 { (v >> PREC).clamp(0, 255) as u8 };
    let horiz = |src: &[u8], in_nx: usize, in_ny: usize, out_nx: usize| -> Vec<u8> {
        let (ks, b, w) = weights(in_nx, out_nx);
        let mut out = vec![0u8; out_nx * in_ny * 3];
        out.par_chunks_mut(out_nx * 3).enumerate().for_each(|(yy, row)| {
            let srow = &src[yy * in_nx * 3..(yy + 1) * in_nx * 3];
            for xx in 0..out_nx {
                let (xmin, xcnt) = b[xx];
                let k = &w[xx * ks..];
                let mut s = [1i64 << (PREC - 1); 3];
                for x in 0..xcnt {
                    for c in 0..3 {
                        s[c] += srow[(xmin + x) * 3 + c] as i64 * k[x] as i64;
                    }
                }
                for c in 0..3 {
                    row[xx * 3 + c] = clip8(s[c]);
                }
            }
        });
        out
    };
    let vert = |src: &[u8], in_nx: usize, out_ny: usize, in_ny: usize| -> Vec<u8> {
        let (ks, b, w) = weights(in_ny, out_ny);
        let re = in_nx * 3;
        let mut out = vec![0u8; re * out_ny];
        out.par_chunks_mut(re).enumerate().for_each(|(yy, row)| {
            let (ymin, ycnt) = b[yy];
            let k = &w[yy * ks..];
            for (i, o) in row.iter_mut().enumerate() {
                let mut s = 1i64 << (PREC - 1);
                for y in 0..ycnt {
                    s += src[(ymin + y) * re + i] as i64 * k[y] as i64;
                }
                *o = clip8(s);
            }
        });
        out
    };
    match (tw != sw, th != sh) {
        (true, true) => {
            let t = horiz(src, sw, sh, tw);
            vert(&t, tw, th, sh)
        }
        (true, false) => horiz(src, sw, sh, tw),
        (false, true) => vert(src, sw, th, sh),
        (false, false) => src.to_vec(),
    }
}

/// ggml_interpolate, GGML_SCALE_MODE_BILINEAR | GGML_SCALE_FLAG_ALIGN_CORNERS: the [side x side] grid of `d`-wide rows
/// (row index y * side + x) resized to [w x h] (row index y * w + x).
pub fn resize_bilinear_align_corners(pos: &[f32], d: usize, side: usize, w: usize, h: usize) -> Vec<f32> {
    let sf0 = if w > 1 && side > 1 { (w - 1) as f32 / (side - 1) as f32 } else { w as f32 / side as f32 };
    let sf1 = if h > 1 && side > 1 { (h - 1) as f32 / (side - 1) as f32 } else { h as f32 / side as f32 };
    let last = side as i64 - 1;
    let mut out = vec![0f32; w * h * d];
    out.par_chunks_mut(d).enumerate().for_each(|(i, o)| {
        let (i0, i1) = (i % w, i / w);
        let y = i1 as f32 / sf1;
        let y0f = y.floor() as i64;
        let (y0, y1) = (y0f.clamp(0, last), (y0f + 1).clamp(0, last));
        let dy = (y - y0 as f32).clamp(0.0, 1.0);
        let x = i0 as f32 / sf0;
        let x0f = x.floor() as i64;
        let (x0, x1) = (x0f.clamp(0, last), (x0f + 1).clamp(0, last));
        let dx = (x - x0 as f32).clamp(0.0, 1.0);
        let at = |xx: i64, yy: i64| &pos[(yy as usize * side + xx as usize) * d..][..d];
        let (a, b, c, e) = (at(x0, y0), at(x1, y0), at(x0, y1), at(x1, y1));
        for j in 0..d {
            o[j] = a[j] * (1.0 - dx) * (1.0 - dy) + b[j] * dx * (1.0 - dy) + c[j] * (1.0 - dx) * dy + e[j] * dx * dy;
        }
    });
    out
}

/// The patch (px, py) of merge-order token `t` on a grid `wp` patches wide (merge 2).
fn merge_order_patch(t: usize, wp: usize, s: usize) -> (usize, usize) {
    let (dx, dy) = (t % s, (t / s) % s);
    let m = t / (s * s);
    let nx = wp / s;
    let (tx, ty) = (m % nx, m / nx);
    (tx * s + dx, ty * s + dy)
}

/// ggml_rope_multi, GGML_ROPE_TYPE_VISION with sections [hd/4; 4]: the pair (k, k + hd/2) turns by
/// py * theta_scale^k for k < hd/4 and px * theta_scale^(k - hd/4) after; theta_scale = 10000^(-2 / (hd/2)).
fn rope_vision(head: &mut [f32], py: f32, px: f32, theta_scale: f32) {
    let half = head.len() / 2;
    let sect = half / 2;
    // ggml_mrope_cache_init with indep_sects: every theta scales each step, the h section restarts from its base
    let (mut tt, mut th) = (py, px);
    for k in 0..half {
        if k == sect {
            th = px;
        }
        let theta = if k < sect { tt } else { th };
        let (c, s) = (theta.cos(), theta.sin());
        let (x0, x1) = (head[k], head[k + half]);
        head[k] = x0 * c - x1 * s;
        head[k + half] = x0 * s + x1 * c;
        tt *= theta_scale;
        th *= theta_scale;
    }
}

impl Qwen3vl {
    pub fn load(path: &Path) -> Result<Qwen3vl, String> {
        let g = strata_gguf::Gguf::open(path).map_err(|e| e.to_string())?;
        if g.architecture() != Some("clip") {
            return Err(format!("{}: not an mmproj (architecture {:?})", path.display(), g.architecture()));
        }
        let pt = g.str("clip.projector_type").or(g.str("clip.vision.projector_type")).unwrap_or("");
        if pt != PROJECTOR_TYPE {
            return Err(format!("{}: projector type {pt:?}; this encoder reads {PROJECTOR_TYPE}", path.display()));
        }
        if let Some(a) = g.metadata.get("clip.vision.is_deepstack_layers").and_then(|v| v.as_array()) {
            if a.iter().any(|v| v.as_bool() == Some(true) || v.as_u64().is_some_and(|n| n != 0)) {
                return Err(format!("{}: deepstack layers are not supported", path.display()));
            }
        }
        let f = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let mm = unsafe { memmap2::Mmap::map(&f) }.map_err(|e| e.to_string())?;
        let u = |k: &str| g.u64(&format!("clip.vision.{k}")).map(|v| v as usize).ok_or_else(|| format!("clip.vision.{k} is missing"));
        let fl = |k: &str| g.metadata.get(&format!("clip.vision.{k}")).and_then(|v| v.as_f64()).map(|v| v as f32);
        let arr3 = |k: &str| -> [f32; 3] {
            match g.metadata.get(&format!("clip.vision.{k}")).and_then(|v| v.as_array()) {
                Some(a) if a.len() == 3 => [0, 1, 2].map(|i| a[i].as_f64().unwrap_or(0.5) as f32),
                _ => [0.5; 3],
            }
        };
        let has = |name: &str| g.tensors.iter().any(|t| t.name == name);
        let tensor = |name: &str| -> Result<(Vec<f32>, Vec<u64>, String), String> {
            let t = g.tensors.iter().find(|t| t.name == name).ok_or_else(|| format!("tensor {name} is missing"))?;
            let n = t.expected_bytes().ok_or_else(|| format!("{name}: unsupported type {}", t.type_name()))? as usize;
            let start = (g.data_start + t.offset) as usize;
            let mut out = vec![0f32; t.elements() as usize];
            strata_pack::quants::dequantize_into(&t.type_name(), &mm[start..start + n], &mut out)?;
            Ok((out, t.dims.clone(), t.type_name()))
        };
        let vecf = |name: &str| tensor(name).map(|t| t.0);
        let linear = |name: &str| -> Result<Linear, String> {
            let (w, dims, ty) = tensor(&format!("{name}.weight"))?;
            let n_in = dims[0] as usize;
            let n_out = w.len() / n_in;
            let b = if has(&format!("{name}.bias")) { Some(vecf(&format!("{name}.bias"))?) } else { None };
            let l = Linear::new(w, b, n_in, n_out, ty == "F16");
            Ok(if ty == "BF16" { l.with_bf16_input() } else { l })
        };
        let norm = |name: &str| -> Result<Option<(Vec<f32>, Vec<f32>)>, String> {
            if has(&format!("{name}.weight")) {
                Ok(Some((vecf(&format!("{name}.weight"))?, vecf(&format!("{name}.bias"))?)))
            } else {
                Ok(None)
            }
        };
        let n_embd = u("embedding_length")?;
        let n_layer = u("block_count")?;
        let patch = u("patch_size")?;
        let merge = u("spatial_merge_size").unwrap_or(2);
        if merge != 2 {
            return Err(format!("spatial_merge_size {merge}: the merger takes a 2x2 grid"));
        }
        let mut blocks = Vec::with_capacity(n_layer);
        for l in 0..n_layer {
            let p = |n: &str| format!("v.blk.{l}.{n}");
            let qkv = linear(&p("attn_qkv"))?;
            if qkv.n_in() != n_embd || qkv.n_out() != 3 * n_embd {
                return Err(format!("{}: {} x {}", p("attn_qkv.weight"), qkv.n_out(), qkv.n_in()));
            }
            blocks.push(Block {
                ln1: norm(&p("ln1"))?.ok_or_else(|| format!("{} is missing", p("ln1.weight")))?,
                ln2: norm(&p("ln2"))?.ok_or_else(|| format!("{} is missing", p("ln2.weight")))?,
                qkv,
                out: linear(&p("attn_out"))?,
                up: linear(&p("ffn_up"))?,
                down: linear(&p("ffn_down"))?,
            });
        }
        // the Conv3d's two temporal slices: a still picture is both frames, so the patch embedding is their sum
        // ([n_embd][3 * patch * patch], channel then row then column, ggml's im2col); its input stays f32
        let (w0, d0, t0) = tensor("v.patch_embd.weight")?;
        let (w1, d1, t1) = tensor("v.patch_embd.weight.1")?;
        if d0 != [patch as u64, patch as u64, 3, n_embd as u64] || d1 != d0 || t0 != t1 {
            return Err(format!("v.patch_embd.weight: shapes {d0:?} / {d1:?}, types {t0} / {t1}"));
        }
        // ggml_conv_2d makes its im2col F16 unless the kernel is BF16 (then F32), and the product runs in the im2col's
        // type: with an F32 or F16 kernel both the pixels and the kernel are rounded to f16, with BF16 nothing is.
        // ggml adds the two convolutions' outputs: they stay apart here (stacked rows), so the sums match theirs.
        let k = 3 * patch * patch;
        let conv_f16 = t0 != "BF16";
        let mut pw = Vec::with_capacity(2 * n_embd * k);
        pw.extend_from_slice(&w0);
        pw.extend_from_slice(&w1);
        if conv_f16 {
            pw.iter_mut().for_each(|v| *v = f16_to_f32(f32_to_f16(*v)));
        }
        let patch_embd = Linear::new(pw, None, k, 2 * n_embd, conv_f16);
        let patch_bias = vecf("v.patch_embd.bias")?;
        let pos = vecf("v.position_embd.weight")?;
        let side = ((pos.len() / n_embd) as f64).sqrt() as usize;
        if side * side * n_embd != pos.len() {
            return Err("v.position_embd.weight is not a square grid".into());
        }
        let mm0 = linear("mm.0")?;
        let mm2 = linear("mm.2")?;
        if mm0.n_in() != n_embd * merge * merge {
            return Err(format!("mm.0 takes {} values, the merged patches have {}", mm0.n_in(), n_embd * merge * merge));
        }
        let gelu_table = (0..=u16::MAX).map(|h| f16_to_f32(f32_to_f16(gelu_tanh(f16_to_f32(h))))).collect();
        Ok(Qwen3vl {
            patch, merge, n_embd, n_head: u("attention.head_count")?, out_dim: mm2.n_out(),
            eps: fl("attention.layer_norm_epsilon").unwrap_or(1e-6),
            mean: arr3("image_mean"), std: arr3("image_std"),
            min_tokens: 8, max_tokens: 4096,
            patch_embd, patch_bias, pos, side,
            pre_ln: norm("v.pre_ln")?, post_ln: norm("v.post_ln")?,
            blocks, mm0, mm2, gelu_table,
            f32_act: std::env::var("AM2_VIS_F32_ACT").ok().as_deref() == Some("1"),
        })
    }

    pub fn align(&self) -> usize {
        self.patch * self.merge
    }

    fn gelu(&self, v: &mut [f32]) {
        let t = &self.gelu_table;
        v.par_iter_mut().for_each(|x| {
            *x = if *x <= -10.0 {
                0.0
            } else if *x >= 10.0 {
                *x
            } else {
                t[f32_to_f16(*x) as usize]
            }
        });
    }

    /// RGB8 pixels -> the encoder's input: resized (bicubic) to the smart_resize size, normalised.
    pub fn preprocess(&self, rgb: &[u8], width: usize, height: usize) -> Picture {
        let area = self.align() * self.align();
        let (w, h) = smart_resize(width, height, self.align(), self.min_tokens * area, self.max_tokens * area, true);
        let px = resize_bicubic(rgb, width, height, w, h);
        let mut data = vec![0f32; w * h * 3];
        data.par_chunks_mut(3).zip(px.par_chunks(3)).for_each(|(o, p)| {
            for c in 0..3 {
                o[c] = (p[c] as f32 / 255.0 - self.mean[c]) / self.std[c];
            }
        });
        Picture { width: w, height: h, data }
    }

    /// The picture's rows for the text model: [nx * ny][out_dim] over the merged grid.
    pub fn encode(&self, pic: &Picture) -> Encoded {
        let (ps, d, s) = (self.patch, self.n_embd, self.merge);
        let (wp, hp) = (pic.width / ps, pic.height / ps);
        let n = wp * hp;
        let act = self.f32_act;
        // im2col in merge order: each patch's values, channel, then row, then column
        let k = 3 * ps * ps;
        let mut cols = vec![0f32; n * k];
        cols.par_chunks_mut(k).enumerate().for_each(|(t, o)| {
            let (px, py) = merge_order_patch(t, wp, s);
            for c in 0..3 {
                for ky in 0..ps {
                    for kx in 0..ps {
                        o[(c * ps + ky) * ps + kx] = pic.data[((py * ps + ky) * pic.width + px * ps + kx) * 3 + c];
                    }
                }
            }
        });
        let two = self.patch_embd.forward(&cols, n, act);
        let pos = if wp == self.side && hp == self.side {
            self.pos.clone()
        } else {
            resize_bilinear_align_corners(&self.pos, d, self.side, wp, hp)
        };
        let mut x = vec![0f32; n * d];
        x.par_chunks_mut(d).enumerate().for_each(|(t, row)| {
            let (px, py) = merge_order_patch(t, wp, s);
            let (a, b) = two[t * 2 * d..(t + 1) * 2 * d].split_at(d);
            let p = &pos[(py * wp + px) * d..][..d];
            for i in 0..d {
                row[i] = ((a[i] + b[i]) + self.patch_bias[i]) + p[i];
            }
        });
        if let Some((w, b)) = &self.pre_ln {
            x = layer_norm(&x, d, w, b, self.eps);
        }
        let hd = d / self.n_head;
        let theta_scale = 10000f32.powf(-2.0 / (hd / 2) as f32);
        let posxy: Vec<(f32, f32)> = (0..n).map(|t| {
            let (px, py) = merge_order_patch(t, wp, s);
            (px as f32, py as f32)
        }).collect();
        for blk in &self.blocks {
            let h = layer_norm(&x, d, &blk.ln1.0, &blk.ln1.1, self.eps);
            let qkv = blk.qkv.forward(&h, n, act);
            let mut q = vec![0f32; n * d];
            let mut kk = vec![0f32; n * d];
            let mut v = vec![0f32; n * d];
            q.par_chunks_mut(d).zip(kk.par_chunks_mut(d)).zip(v.par_chunks_mut(d)).enumerate().for_each(|(t, ((q, k), v))| {
                let r = &qkv[t * 3 * d..(t + 1) * 3 * d];
                q.copy_from_slice(&r[..d]);
                k.copy_from_slice(&r[d..2 * d]);
                v.copy_from_slice(&r[2 * d..]);
                let (px, py) = posxy[t];
                for head in q.chunks_mut(hd) {
                    rope_vision(head, py, px, theta_scale);
                }
                for head in k.chunks_mut(hd) {
                    rope_vision(head, py, px, theta_scale);
                }
                if !act {
                    // flash attention casts K and V to f16
                    for x in k.iter_mut().chain(v.iter_mut()) {
                        *x = f16_to_f32(f32_to_f16(*x));
                    }
                }
            });
            let att = attention(&q, &kk, &v, n, self.n_head, hd);
            let mut o = blk.out.forward(&att, n, act);
            o.par_chunks_mut(d).zip(x.par_chunks(d)).for_each(|(o, r)| {
                for i in 0..d {
                    o[i] += r[i];
                }
            });
            x = o;
            let h = layer_norm(&x, d, &blk.ln2.0, &blk.ln2.1, self.eps);
            let mut u = blk.up.forward(&h, n, act);
            self.gelu(&mut u);
            let f = blk.down.forward(&u, n, act);
            x.par_chunks_mut(d).zip(f.par_chunks(d)).for_each(|(r, f)| {
                for i in 0..d {
                    r[i] += f[i];
                }
            });
        }
        if let Some((w, b)) = &self.post_ln {
            x = layer_norm(&x, d, w, b, self.eps);
        }
        // merge order: each merged token's four rows are already side by side
        let n_tok = n / (s * s);
        let mut y = self.mm0.forward(&x, n_tok, act);
        self.gelu(&mut y);
        Encoded { rows: self.mm2.forward(&y, n_tok, act), nx: wp / s, ny: hp / s }
    }

    /// Decode an image file (PNG, JPEG, WebP, GIF's first frame, BMP) and encode it.
    pub fn encode_file(&self, path: &Path) -> Result<Encoded, String> {
        let img = image::ImageReader::open(path).map_err(|e| e.to_string())?.with_guessed_format().map_err(|e| e.to_string())?
            .decode().map_err(|e| format!("the image could not be decoded ({e})"))?;
        let rgb = img.to_rgb8();
        let pic = self.preprocess(rgb.as_raw(), rgb.width() as usize, rgb.height() as usize);
        Ok(self.encode(&pic))
    }
}

/// A strata-vision record: int32 LE {'SVE1', n_tokens, nx, ny, n_embd}, then n_tokens x n_embd f32.
pub fn sve1_record(e: &Encoded, n_embd: usize) -> Vec<u8> {
    let n = e.nx * e.ny;
    let mut out = Vec::with_capacity(20 + e.rows.len() * 4);
    for v in [0x3145_5653i32, n as i32, e.nx as i32, e.ny as i32, n_embd as i32] {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out.extend(e.rows.iter().flat_map(|v| v.to_le_bytes()));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// smart_resize rounds to multiples of 32 (half to even), shrinks over the limit and grows under it.
    #[test]
    fn smart_resize_rounds_and_fits() {
        let mx = 4096 * 1024;
        let mn = 8 * 1024;
        assert_eq!(smart_resize(640, 480, 32, mn, mx, true), (640, 480));
        assert_eq!(smart_resize(333, 217, 32, mn, mx, true), (320, 224));
        // 48 / 32 = 1.5 rounds to 2, 80 / 32 = 2.5 rounds to 2 (half to even)
        assert_eq!(smart_resize(48, 80, 32, 0, mx, true).0, 64);
        assert_eq!(smart_resize(80, 600, 32, 0, mx, true).0, 64);
        let (w, h) = smart_resize(4000, 3000, 32, mn, mx, true);
        assert!(w * h <= mx && w % 32 == 0 && h % 32 == 0);
        let (w, h) = smart_resize(20, 20, 32, mn, mx, true);
        assert!(w * h >= mn);
    }

    /// Merge order: four patches of each merged square in a row (dy outer, dx inner), squares row-major.
    #[test]
    fn merge_order_walks_squares() {
        let got: Vec<(usize, usize)> = (0..8).map(|t| merge_order_patch(t, 4, 2)).collect();
        assert_eq!(got, vec![(0, 0), (1, 0), (0, 1), (1, 1), (2, 0), (3, 0), (2, 1), (3, 1)]);
    }

    /// Bicubic at the same size is a copy; a flat picture stays flat.
    #[test]
    fn bicubic_keeps_flat_pictures() {
        let src = vec![77u8; 10 * 7 * 3];
        assert_eq!(resize_bicubic(&src, 10, 7, 10, 7), src);
        assert!(resize_bicubic(&src, 10, 7, 33, 5).iter().all(|v| *v == 77));
    }

    /// Aligned corners: the corners of the grid land on the corners of the result.
    #[test]
    fn bilinear_align_corners_keeps_corners() {
        let g = [0.0f32, 1.0, 2.0, 3.0];
        let r = resize_bilinear_align_corners(&g, 1, 2, 3, 3);
        assert_eq!(r, vec![0.0, 0.5, 1.0, 1.0, 1.5, 2.0, 2.0, 2.5, 3.0]);
    }

    /// The vision RoPE turns pair (k, k + hd/2) by y for the first quarter of pairs and by x for the second.
    #[test]
    fn rope_vision_sections() {
        let mut h = vec![0f32; 8];
        h[0] = 1.0; // pair (0, 4): theta = y
        h[2] = 1.0; // pair (2, 6): theta = x (k - sect = 0)
        rope_vision(&mut h, 0.5, 0.25, 0.1);
        assert!((h[0] - 0.5f32.cos()).abs() < 1e-6 && (h[4] - 0.5f32.sin()).abs() < 1e-6);
        assert!((h[2] - 0.25f32.cos()).abs() < 1e-6 && (h[6] - 0.25f32.sin()).abs() < 1e-6);
    }
}
