//! The Higgs Audio v2 audio tokenizer (the codec OmniVoice speaks in), in Rust with candle: 24 kHz mono audio <-> 8
//! codebooks of 1,024 codes at 25 frames a second.
//!
//! - decode: each codebook's code looked up and projected (64 -> 1,024), summed, `fc2` (1,024 -> 256), then DAC's
//!   decoder (snake activations, transposed convolutions 8·5·4·2·3 = 960x, residual units with dilations 1, 3, 9; its
//!   final tanh removed and each transposed convolution's output padding `stride % 2`, as the Higgs codec has them);
//! - encode (for cloning a voice): DAC's encoder on the 24 kHz audio beside HuBERT's semantic features (the audio
//!   resampled to 16 kHz exactly as torchaudio's sinc resampler does, the mean of HuBERT's 13 hidden states, every
//!   second frame), the semantic encoder, both concatenated, `fc`, then residual vector quantization (nearest code by
//!   Euclidean distance, 8 codebooks).
//!
//! Written from the model's published structure (transformers' `HiggsAudioV2TokenizerModel`, `DacEncoder`/`DacDecoder`
//! and `HubertModel`, Apache-2.0); the weights are Boson AI's (Boson Higgs Audio 2 Community License, see the model's
//! audio_tokenizer/LICENSE): Prastara uses them only through OmniVoice, which is flagged non-commercial.

use anyhow::{Context, Result};
use candle_core::{DType, Device, Tensor, D};
use candle_nn::VarBuilder;

pub const RATE: u32 = 24_000;
pub const HOP: usize = 960;
pub const CODEBOOKS: usize = 8;
const DOWN: [usize; 5] = [8, 5, 4, 2, 3];

fn snake(x: &Tensor, alpha: &Tensor) -> Result<Tensor> {
    // x + 1/(alpha + 1e-9) * sin(alpha * x)^2
    let ax = x.broadcast_mul(alpha)?;
    let s = ax.sin()?.sqr()?;
    let inv = (alpha + 1e-9)?.recip()?;
    Ok((x + s.broadcast_mul(&inv)?)?)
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
    fn load(vb: &VarBuilder, name: &str, pad: usize, stride: usize, dil: usize, bias: bool) -> Result<Conv> {
        let w = vb.get_unchecked(&format!("{name}.weight")).with_context(|| format!("{name}.weight"))?;
        let b = if bias { Some(vb.get_unchecked(&format!("{name}.bias"))?) } else { None };
        Ok(Conv { w, b, pad, stride, dil, groups: 1 })
    }
    fn fwd(&self, x: &Tensor) -> Result<Tensor> {
        let y = x.conv1d(&self.w, self.pad, self.stride, self.dil, self.groups)?;
        Ok(match &self.b { Some(b) => y.broadcast_add(&b.reshape((1, (), 1))?)?, None => y })
    }
}

struct ConvT {
    w: Tensor,
    b: Tensor,
    pad: usize,
    out_pad: usize,
    stride: usize,
}

impl ConvT {
    fn fwd(&self, x: &Tensor) -> Result<Tensor> {
        let y = x.conv_transpose1d(&self.w, self.pad, self.out_pad, self.stride, 1, 1)?;
        Ok(y.broadcast_add(&self.b.reshape((1, (), 1))?)?)
    }
}

/// DAC's residual unit: snake, conv k7 (dilated), snake, conv k1, plus the input (cropped to the output's length).
struct ResUnit {
    a1: Tensor,
    c1: Conv,
    a2: Tensor,
    c2: Conv,
}

impl ResUnit {
    fn load(vb: &VarBuilder, name: &str, dil: usize) -> Result<ResUnit> {
        Ok(ResUnit { a1: vb.get_unchecked(&format!("{name}.snake1.alpha"))?, c1: Conv::load(vb, &format!("{name}.conv1"), 3 * dil, 1, dil, true)?,
                     a2: vb.get_unchecked(&format!("{name}.snake2.alpha"))?, c2: Conv::load(vb, &format!("{name}.conv2"), 0, 1, 1, true)? })
    }
    fn fwd(&self, x: &Tensor) -> Result<Tensor> {
        let y = self.c2.fwd(&snake(&self.c1.fwd(&snake(x, &self.a1)?)?, &self.a2)?)?;
        let (lx, ly) = (x.dim(D::Minus1)?, y.dim(D::Minus1)?);
        let pad = (lx - ly) / 2;
        let x = if pad > 0 { x.narrow(D::Minus1, pad, ly)? } else { x.clone() };
        Ok((x + y)?)
    }
}

pub struct Decoder {
    embeds: Vec<Tensor>,
    proj_out: Vec<(Tensor, Tensor)>,
    fc2: (Tensor, Tensor),
    conv1: Conv,
    blocks: Vec<(Tensor, ConvT, [ResUnit; 3])>,
    snake: Tensor,
    conv2: Conv,
}

fn linear(x: &Tensor, (w, b): &(Tensor, Tensor)) -> Result<Tensor> {
    Ok(x.broadcast_matmul(&w.t()?)?.broadcast_add(b)?)
}

fn lin(vb: &VarBuilder, name: &str) -> Result<(Tensor, Tensor)> {
    Ok((vb.get_unchecked(&format!("{name}.weight"))?, vb.get_unchecked(&format!("{name}.bias"))?))
}

impl Decoder {
    pub fn load(vb: &VarBuilder) -> Result<Decoder> {
        let mut embeds = Vec::new();
        let mut proj_out = Vec::new();
        for i in 0..CODEBOOKS {
            embeds.push(vb.get_unchecked(&format!("quantizer.quantizers.{i}.codebook.embed"))?);
            proj_out.push(lin(vb, &format!("quantizer.quantizers.{i}.project_out"))?);
        }
        let d = "acoustic_decoder";
        let mut blocks = Vec::new();
        for (i, s) in DOWN.iter().enumerate() {
            let n = format!("{d}.block.{i}");
            let ct = ConvT { w: vb.get_unchecked(&format!("{n}.conv_t1.weight"))?, b: vb.get_unchecked(&format!("{n}.conv_t1.bias"))?,
                             pad: s.div_ceil(2), out_pad: s % 2, stride: *s };
            blocks.push((vb.get_unchecked(&format!("{n}.snake1.alpha"))?, ct,
                         [ResUnit::load(vb, &format!("{n}.res_unit1"), 1)?, ResUnit::load(vb, &format!("{n}.res_unit2"), 3)?,
                          ResUnit::load(vb, &format!("{n}.res_unit3"), 9)?]));
        }
        Ok(Decoder { embeds, proj_out, fc2: lin(vb, "fc2")?, conv1: Conv::load(vb, &format!("{d}.conv1"), 3, 1, 1, true)?, blocks,
                     snake: vb.get_unchecked(&format!("{d}.snake1.alpha"))?, conv2: Conv::load(vb, &format!("{d}.conv2"), 3, 1, 1, true)? })
    }

    /// Codes `[8][T]` (each 0..1024) to 24 kHz samples (T·960 of them).
    pub fn decode(&self, codes: &[Vec<u32>], dev: &Device) -> Result<Vec<f32>> {
        let t = codes.first().map(Vec::len).unwrap_or(0);
        if t == 0 {
            return Ok(Vec::new());
        }
        let mut sum: Option<Tensor> = None;
        for (i, c) in codes.iter().enumerate().take(CODEBOOKS) {
            let ids = Tensor::from_slice(c, t, dev)?;
            let q = linear(&self.embeds[i].index_select(&ids, 0)?, &self.proj_out[i])?;
            sum = Some(match sum { Some(s) => (s + q)?, None => q });
        }
        let x = linear(&sum.unwrap(), &self.fc2)?.t()?.unsqueeze(0)?.contiguous()?; // [1, 256, T]
        let mut h = self.conv1.fwd(&x)?;
        for (a, ct, units) in &self.blocks {
            h = ct.fwd(&snake(&h, a)?)?;
            for u in units {
                h = u.fwd(&h)?;
            }
        }
        let y = self.conv2.fwd(&snake(&h, &self.snake)?)?;
        Ok(y.flatten_all()?.to_vec1::<f32>()?)
    }
}

// ------------------------------------------------------------------------------------------------------------ encode

/// torchaudio's `functional.resample` (sinc interpolation, Hann window, lowpass width 6, rolloff 0.99), from `from` Hz
/// to `to` Hz: the same kernel, so features computed after it match the reference.
pub fn resample_sinc(x: &[f32], from: u32, to: u32) -> Vec<f32> {
    if from == to {
        return x.to_vec();
    }
    fn gcd(a: u32, b: u32) -> u32 { if b == 0 { a } else { gcd(b, a % b) } }
    let g = gcd(from, to);
    let (orig, new) = ((from / g) as usize, (to / g) as usize);
    let lw = 6.0f64;
    let base = orig.min(new) as f64 * 0.99;
    let width = (lw * orig as f64 / base).ceil() as usize;
    let klen = 2 * width + orig;
    let mut kernels = vec![0f32; new * klen];
    for j in 0..new {
        for i in 0..klen {
            let idx = (i as f64 - width as f64) / orig as f64;
            let mut t = (-(j as f64) / new as f64 + idx) * base;
            t = t.clamp(-lw, lw);
            let window = (t * std::f64::consts::PI / lw / 2.0).cos().powi(2);
            let t = t * std::f64::consts::PI;
            let k = if t == 0.0 { 1.0 } else { t.sin() / t };
            kernels[j * klen + i] = (k * window * base / orig as f64) as f32;
        }
    }
    let len = x.len();
    let mut padded = vec![0f32; width];
    padded.extend_from_slice(x);
    padded.extend(std::iter::repeat(0f32).take(width + orig));
    let frames = (padded.len() - klen) / orig + 1;
    let target = (new * len).div_ceil(orig);
    let mut out = Vec::with_capacity(frames * new);
    for f in 0..frames {
        let s = &padded[f * orig..f * orig + klen];
        for j in 0..new {
            let k = &kernels[j * klen..(j + 1) * klen];
            out.push(s.iter().zip(k).map(|(a, b)| a * b).sum::<f32>());
        }
    }
    out.truncate(target);
    out
}

fn layer_norm(x: &Tensor, w: &Tensor, b: &Tensor, eps: f64) -> Result<Tensor> {
    let mean = x.mean_keepdim(D::Minus1)?;
    let xc = x.broadcast_sub(&mean)?;
    let var = xc.sqr()?.mean_keepdim(D::Minus1)?;
    Ok(xc.broadcast_div(&(var + eps)?.sqrt()?)?.broadcast_mul(w)?.broadcast_add(b)?)
}

/// HuBERT base (the semantic model): conv feature extractor, projection, positional convolution, 12 post-norm layers.
struct Hubert {
    convs: Vec<(Tensor, usize)>,
    gn: (Tensor, Tensor),
    fp_ln: (Tensor, Tensor),
    fp: (Tensor, Tensor),
    pos_w: Tensor,
    pos_b: Tensor,
    enc_ln: (Tensor, Tensor),
    layers: Vec<HubertLayer>,
}

struct HubertLayer {
    q: (Tensor, Tensor),
    k: (Tensor, Tensor),
    v: (Tensor, Tensor),
    o: (Tensor, Tensor),
    ln: (Tensor, Tensor),
    ff1: (Tensor, Tensor),
    ff2: (Tensor, Tensor),
    ln2: (Tensor, Tensor),
}

fn ln_of(vb: &VarBuilder, n: &str) -> Result<(Tensor, Tensor)> {
    lin(vb, n)
}

impl Hubert {
    fn load(vb: &VarBuilder) -> Result<Hubert> {
        let p = "semantic_model";
        let strides = [5usize, 2, 2, 2, 2, 2, 2];
        let convs = (0..7).map(|i| Ok((vb.get_unchecked(&format!("{p}.feature_extractor.conv_layers.{i}.conv.weight"))?, strides[i])))
            .collect::<Result<Vec<_>>>()?;
        // the positional convolution's weight norm (dim 2): w = g * v / ||v|| over dims 0 and 1
        let g = vb.get_unchecked(&format!("{p}.encoder.pos_conv_embed.conv.parametrizations.weight.original0"))?;
        let v = vb.get_unchecked(&format!("{p}.encoder.pos_conv_embed.conv.parametrizations.weight.original1"))?;
        let norm = v.sqr()?.sum_keepdim(0)?.sum_keepdim(1)?.sqrt()?;
        let pos_w = v.broadcast_div(&norm)?.broadcast_mul(&g)?;
        let mut layers = Vec::new();
        for i in 0..12 {
            let n = format!("{p}.encoder.layers.{i}");
            layers.push(HubertLayer { q: lin(vb, &format!("{n}.attention.q_proj"))?, k: lin(vb, &format!("{n}.attention.k_proj"))?,
                                      v: lin(vb, &format!("{n}.attention.v_proj"))?, o: lin(vb, &format!("{n}.attention.out_proj"))?,
                                      ln: ln_of(vb, &format!("{n}.layer_norm"))?, ff1: lin(vb, &format!("{n}.feed_forward.intermediate_dense"))?,
                                      ff2: lin(vb, &format!("{n}.feed_forward.output_dense"))?, ln2: ln_of(vb, &format!("{n}.final_layer_norm"))? });
        }
        Ok(Hubert { convs, gn: ln_of(vb, &format!("{p}.feature_extractor.conv_layers.0.layer_norm"))?,
                    fp_ln: ln_of(vb, &format!("{p}.feature_projection.layer_norm"))?, fp: lin(vb, &format!("{p}.feature_projection.projection"))?,
                    pos_w, pos_b: vb.get_unchecked(&format!("{p}.encoder.pos_conv_embed.conv.bias"))?,
                    enc_ln: ln_of(vb, &format!("{p}.encoder.layer_norm"))?, layers })
    }

    /// The mean of the 13 hidden states, `[frames, 768]`, of 16 kHz audio.
    fn features(&self, x16: &[f32], dev: &Device) -> Result<Tensor> {
        let mut h = Tensor::from_slice(x16, (1, 1, x16.len()), dev)?;
        for (i, (w, s)) in self.convs.iter().enumerate() {
            h = h.conv1d(w, 0, *s, 1, 1)?;
            if i == 0 {
                // GroupNorm with a group per channel: normalised over time, then the channel's scale and shift
                let mean = h.mean_keepdim(D::Minus1)?;
                let c = h.broadcast_sub(&mean)?;
                let var = c.sqr()?.mean_keepdim(D::Minus1)?;
                h = c.broadcast_div(&(var + 1e-5)?.sqrt()?)?.broadcast_mul(&self.gn.0.reshape((1, (), 1))?)?
                    .broadcast_add(&self.gn.1.reshape((1, (), 1))?)?;
            }
            h = h.gelu_erf()?;
        }
        let h = h.squeeze(0)?.t()?.contiguous()?; // [T, 512]
        let h = linear(&layer_norm(&h, &self.fp_ln.0, &self.fp_ln.1, 1e-5)?, &self.fp)?; // [T, 768]
        let t = h.dim(0)?;
        let x = h.t()?.unsqueeze(0)?.contiguous()?;
        let pos = x.conv1d(&self.pos_w, 64, 1, 1, 16)?.broadcast_add(&self.pos_b.reshape((1, (), 1))?)?;
        let pos = pos.narrow(D::Minus1, 0, t)?.gelu_erf()?.squeeze(0)?.t()?; // the same-pad layer drops the last frame
        let mut h = layer_norm(&(h + pos)?, &self.enc_ln.0, &self.enc_ln.1, 1e-5)?;
        let mut sum = h.clone();
        let heads = 12;
        let hd = 64;
        for l in &self.layers {
            let q = (linear(&h, &l.q)? * (hd as f64).powf(-0.5))?.reshape((t, heads, hd))?.transpose(0, 1)?.contiguous()?;
            let k = linear(&h, &l.k)?.reshape((t, heads, hd))?.transpose(0, 1)?.contiguous()?;
            let v = linear(&h, &l.v)?.reshape((t, heads, hd))?.transpose(0, 1)?.contiguous()?;
            let a = candle_nn::ops::softmax_last_dim(&q.matmul(&k.t()?)?)?;
            let o = a.matmul(&v)?.transpose(0, 1)?.reshape((t, heads * hd))?;
            h = layer_norm(&(h + linear(&o, &l.o)?)?, &l.ln.0, &l.ln.1, 1e-5)?;
            let f = linear(&linear(&h, &l.ff1)?.gelu_erf()?, &l.ff2)?;
            h = layer_norm(&(h + f)?, &l.ln2.0, &l.ln2.1, 1e-5)?;
            sum = (sum + &h)?;
        }
        Ok((sum / 13.0)?)
    }
}

pub struct Encoder {
    a_conv1: Conv,
    a_blocks: Vec<([ResUnit; 3], Tensor, Conv)>,
    a_snake: Tensor,
    a_conv2: Conv,
    hubert: Hubert,
    s_conv: Conv,
    s_blocks: Vec<([(Conv, Conv); 2], Conv)>,
    fc: (Tensor, Tensor),
    proj_in: Vec<(Tensor, Tensor)>,
    embeds: Vec<Tensor>,
    proj_out: Vec<(Tensor, Tensor)>,
}

impl Encoder {
    pub fn load(vb: &VarBuilder) -> Result<Encoder> {
        let d = "acoustic_encoder";
        let mut a_blocks = Vec::new();
        for (i, s) in DOWN.iter().enumerate() {
            let n = format!("{d}.block.{i}");
            a_blocks.push(([ResUnit::load(vb, &format!("{n}.res_unit1"), 1)?, ResUnit::load(vb, &format!("{n}.res_unit2"), 3)?,
                            ResUnit::load(vb, &format!("{n}.res_unit3"), 9)?],
                           vb.get_unchecked(&format!("{n}.snake1.alpha"))?, Conv::load(vb, &format!("{n}.conv1"), s.div_ceil(2), *s, 1, true)?));
        }
        let mut s_blocks = Vec::new();
        for i in 0..2 {
            let n = format!("encoder_semantic.conv_blocks.{i}");
            let unit = |j: usize| -> Result<(Conv, Conv)> {
                Ok((Conv::load(vb, &format!("{n}.res_units.{j}.conv1"), 1, 1, 1, false)?, Conv::load(vb, &format!("{n}.res_units.{j}.conv2"), 0, 1, 1, false)?))
            };
            s_blocks.push(([unit(0)?, unit(1)?], Conv::load(vb, &format!("{n}.conv"), 1, 1, 1, true)?));
        }
        let mut proj_in = Vec::new();
        let mut embeds = Vec::new();
        let mut proj_out = Vec::new();
        for i in 0..CODEBOOKS {
            proj_in.push(lin(vb, &format!("quantizer.quantizers.{i}.project_in"))?);
            embeds.push(vb.get_unchecked(&format!("quantizer.quantizers.{i}.codebook.embed"))?);
            proj_out.push(lin(vb, &format!("quantizer.quantizers.{i}.project_out"))?);
        }
        Ok(Encoder { a_conv1: Conv::load(vb, &format!("{d}.conv1"), 3, 1, 1, true)?, a_blocks, a_snake: vb.get_unchecked(&format!("{d}.snake1.alpha"))?,
                     a_conv2: Conv::load(vb, &format!("{d}.conv2"), 1, 1, 1, true)?, hubert: Hubert::load(vb)?,
                     s_conv: Conv::load(vb, "encoder_semantic.conv", 1, 1, 1, false)?, s_blocks, fc: lin(vb, "fc")?, proj_in, embeds, proj_out })
    }

    fn acoustic(&self, x: &[f32], dev: &Device) -> Result<Tensor> {
        let mut h = self.a_conv1.fwd(&Tensor::from_slice(x, (1, 1, x.len()), dev)?)?;
        for (units, a, c) in &self.a_blocks {
            for u in units {
                h = u.fwd(&h)?;
            }
            h = c.fwd(&snake(&h, a)?)?;
        }
        self.a_conv2.fwd(&snake(&h, &self.a_snake)?)
    }

    /// The frames (25 a second) of acoustic output for `n` input samples, as the encoder's convolutions count them.
    fn acoustic_len(n: usize) -> usize {
        let mut l = n; // conv1: k7 p3 keeps it
        for s in DOWN {
            l = (l + 2 * s.div_ceil(2) - 2 * s) / s + 1;
        }
        l
    }

    /// 24 kHz mono samples (a whole number of 960-sample frames) to codes `[8][T]`.
    pub fn encode(&self, x24: &[f32], dev: &Device) -> Result<Vec<Vec<u32>>> {
        // semantic: 16 kHz, 160 samples of padding each side, HuBERT, every second frame
        let x16 = resample_sinc(x24, RATE, 16_000);
        let mut p = vec![0f32; 160];
        p.extend_from_slice(&x16);
        p.extend(std::iter::repeat(0f32).take(160));
        let feats = self.hubert.features(&p, dev)?; // [F, 768]
        let f = feats.dim(0)?;
        let idx: Vec<u32> = (0..f as u32).step_by(2).collect();
        let feats = feats.index_select(&Tensor::from_slice(&idx, idx.len(), dev)?, 0)?;
        let mut s = self.s_conv.fwd(&feats.t()?.unsqueeze(0)?.contiguous()?)?;
        for (units, c) in &self.s_blocks {
            for (c1, c2) in units {
                let y = c2.fwd(&c1.fwd(&s.elu(1.0)?)?.elu(1.0)?)?;
                s = (s + y)?;
            }
            s = c.fwd(&s)?;
        }
        let ts = s.dim(D::Minus1)?;
        // the acoustic frames must match the semantic ones: else the audio is padded by half a hop each side
        let a = if Self::acoustic_len(x24.len()) != ts {
            let mut p = vec![0f32; HOP / 2];
            p.extend_from_slice(x24);
            p.extend(std::iter::repeat(0f32).take(HOP / 2));
            self.acoustic(&p, dev)?
        } else {
            self.acoustic(x24, dev)?
        };
        let t = a.dim(D::Minus1)?.min(ts);
        let emb = Tensor::cat(&[a.narrow(D::Minus1, 0, t)?, s.narrow(D::Minus1, 0, t)?], 1)?.squeeze(0)?.t()?.contiguous()?; // [T, 1024]
        let mut residual = linear(&emb, &self.fc)?;
        let mut codes = Vec::new();
        for i in 0..CODEBOOKS {
            let x = linear(&residual, &self.proj_in[i])?; // [T, 64]
            let e = &self.embeds[i]; // [1024, 64]
            // nearest by Euclidean distance: argmax of -(|x|² - 2x·e + |e|²)
            let dist = x.sqr()?.sum_keepdim(1)?.broadcast_sub(&(x.matmul(&e.t()?)? * 2.0)?)?.broadcast_add(&e.sqr()?.sum_keepdim(1)?.t()?)?;
            let ind = dist.neg()?.argmax(1)?.to_dtype(DType::U32)?;
            let q = linear(&e.index_select(&ind, 0)?, &self.proj_out[i])?;
            residual = (residual - q)?;
            codes.push(ind.to_vec1::<u32>()?);
        }
        Ok(codes)
    }
}

/// The codec's weights (audio_tokenizer/model.safetensors), memory-mapped.
pub fn open(path: &std::path::Path, dev: &Device) -> Result<VarBuilder<'static>> {
    Ok(unsafe { VarBuilder::from_mmaped_safetensors(&[path], DType::F32, dev)? })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_sinc_resampler_keeps_a_tone_and_the_length() {
        let x: Vec<f32> = (0..24_000).map(|i| (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 24_000.0).sin()).collect();
        let y = resample_sinc(&x, 24_000, 16_000);
        assert_eq!(y.len(), 16_000);
        // the middle of it is the same 440 Hz tone at 16 kHz
        for i in 4000..4100 {
            let want = (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 16_000.0).sin();
            assert!((y[i] - want).abs() < 0.02, "{i}: {} vs {want}", y[i]);
        }
    }

    #[test]
    fn the_acoustic_encoder_makes_a_frame_per_hop() {
        assert_eq!(Encoder::acoustic_len(960 * 50), 50);
        assert_eq!(Encoder::acoustic_len(960 * 7), 7);
    }
}
