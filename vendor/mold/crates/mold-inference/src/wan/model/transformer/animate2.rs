//! Wan-Animate-2 (am2Strata addition, not upstream mold).
//!
//! `Wan-AI/Wan2.2-Animate-2-14B` animates a reference image with the motion of a
//! driving video. The network is the Wan 2.1/2.2 I2V-14B DiT (36 input channels,
//! dim 5120, 40 blocks) with two things added:
//!
//! - the Wan 2.1 CLIP-vision cross-attention branch (`cross_attn.k_img`,
//!   `v_img`, `norm_k_img`, and the `img_emb` projector), which mold's Wan port
//!   deliberately left out because Wan 2.2 dropped it;
//! - an in-context reference stream. The driving video runs through every block
//!   ONCE (at timestep 1) and each block's keys and values are cached. In every
//!   denoising step, query frame `f` of the clip being generated attends to all
//!   of the clip's own tokens plus the cached tokens of driving frame `f - 1`
//!   (frame 0 of the clip is the reference image and sees no driving frame).
//!
//! Upstream is `Wan-Video/Wan-Animate-2`, `wanxiang/models/wan_animate_2_model.py`
//! (`Incontext_AttentionBlock.forward_ref` / `forward_gen`, `create_mask`,
//! `_score_mod_impl`) and `pipelines/wan_animate_2_pipeline.py`
//! (`inference_core`). Apache-2.0. No code is copied; this is a port.
//!
//! The upstream flex-attention mask is reproduced exactly with one dense call
//! per generated frame: keys are the clip's tokens followed by that frame's
//! driving tokens. The score bias `log_scale` (−1.3 in the distilled release,
//! 0 in the base) is added to the scores of keys in the clip's latent frame 1;
//! it is folded into the dot product through one extra head channel (query 1,
//! key `log_scale / scale`) so the call stays a plain attention that the flash
//! kernel can take.
//!
//! Checkpoint names are the original layout with the upstream wrapper's
//! `.block.` infix removed (`blocks.N.self_attn.q.weight`), exactly what the
//! am2Strata quantizer writes.

use super::*;

/// The CLIP-vision tokens prepended to the text context (`context[:, :257]`).
pub(crate) const CLIP_TOKENS: usize = 257;
/// ViT-H/14 width.
pub(crate) const CLIP_DIM: usize = 1280;

/// Animate-2's additions to the Wan config (`wan_animate_2*.yaml`).
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Animate2Config {
    /// Score bias on keys of the clip's latent frame 1. 0.0 base, -1.3 distilled.
    pub log_scale: f64,
    /// RoPE offsets of the driving stream, `(t, h, w)`. A negative entry means
    /// "the generated grid's extent on that axis" (the release uses `(1, 0, -1)`).
    pub refer_offset: [i64; 3],
}

impl Animate2Config {
    pub fn base() -> Self {
        Self { log_scale: 0.0, refer_offset: [1, 0, -1] }
    }

    pub fn distilled() -> Self {
        Self { log_scale: -1.3, refer_offset: [1, 0, -1] }
    }

    fn offsets_for(&self, grid: (usize, usize, usize)) -> [usize; 3] {
        let extent = [grid.0, grid.1, grid.2];
        let mut out = [0usize; 3];
        for axis in 0..3 {
            let o = self.refer_offset[axis];
            out[axis] = if o < 0 { extent[axis] } else { o as usize };
        }
        out
    }
}

/// The per-block CLIP-vision branch of the cross-attention.
#[derive(Clone)]
struct ImgBranch {
    k_img: WanLinear,
    v_img: WanLinear,
    norm_k_img: WanRmsNorm,
}

impl ImgBranch {
    fn load(vb: &WanWeights<'_>, dim: usize, eps: f64) -> Result<Self> {
        Ok(Self {
            k_img: vb.pp("k_img").linear(dim, dim)?,
            v_img: vb.pp("v_img").linear(dim, dim)?,
            norm_k_img: WanRmsNorm::load(&vb.pp("norm_k_img"), dim, eps)?,
        })
    }
}

/// `MLPProj`: LayerNorm(1280) -> Linear -> GELU -> Linear(1280->dim) -> LayerNorm(dim).
/// `torch.nn.LayerNorm` defaults (eps 1e-5, affine) and exact-erf GELU.
#[derive(Clone)]
struct ImgProjector {
    norm_in: WanLayerNorm,
    fc1: WanLinear,
    fc2: WanLinear,
    norm_out: WanLayerNorm,
}

impl ImgProjector {
    fn load(vb: &WanWeights<'_>, dim: usize) -> Result<Self> {
        Ok(Self {
            norm_in: WanLayerNorm::affine(&vb.pp("0"), CLIP_DIM, 1e-5)?,
            fc1: vb.pp("1").linear(CLIP_DIM, CLIP_DIM)?,
            fc2: vb.pp("3").linear(CLIP_DIM, dim)?,
            norm_out: WanLayerNorm::affine(&vb.pp("4"), dim, 1e-5)?,
        })
    }

    fn forward(&self, clip: &Tensor, dtype: DType) -> Result<Tensor> {
        let x = self.norm_in.forward(clip)?.to_dtype(dtype)?;
        let x = self.fc1.forward(&x)?.gelu_erf()?;
        let x = self.fc2.forward(&x)?;
        self.norm_out.forward(&x)?.to_dtype(dtype)
    }
}

/// Text and image context, embedded once per request and reused every step.
#[derive(Clone)]
pub(crate) struct Animate2Context {
    /// `[1, text_len, dim]`.
    text: Tensor,
    /// `[1, 257, dim]`.
    image: Tensor,
}

/// Per-block keys (RoPE applied) and values of the driving stream.
pub(crate) struct Animate2RefCache {
    k: Vec<Tensor>,
    v: Vec<Tensor>,
    /// Latent frames of the driving stream.
    frames: usize,
    /// Tokens per latent frame.
    hw: usize,
}

impl Animate2RefCache {
    pub fn frames(&self) -> usize {
        self.frames
    }

    /// Bytes held, for logging.
    pub fn bytes(&self) -> usize {
        self.k
            .iter()
            .chain(self.v.iter())
            .map(|t| t.elem_count() * t.dtype().size_in_bytes())
            .sum()
    }
}

#[derive(Clone)]
pub(crate) struct Animate2Transformer {
    wan: WanTransformer,
    img: Vec<ImgBranch>,
    img_emb: ImgProjector,
    cfg: Animate2Config,
}

/// Width of the extra head channels the score bias rides in (kept a multiple
/// of 8 so the flash kernel's head-dim rules still hold).
/// Tokens per FFN slice (see `finish_block`).
const FFN_TOKEN_CHUNK: usize = 4096;
const BIAS_CHANNELS: usize = 8;

impl Animate2Transformer {
    pub fn from_weights(
        vb: &WanWeights<'_>,
        config: WanTransformerConfig,
        cfg: Animate2Config,
    ) -> Result<Self> {
        if config.in_dim != 36 {
            bail!("Wan-Animate-2: expected the 36-channel I2V layout, got in_dim {}", config.in_dim);
        }
        let dim = config.dim;
        let eps = config.eps;
        let layers = config.num_layers;
        let wan = WanTransformer::from_weights(vb, config)?;
        let img = (0..layers)
            .map(|i| ImgBranch::load(&vb.pp(format!("blocks.{i}")).pp("cross_attn"), dim, eps))
            .collect::<Result<Vec<_>>>()?;
        let img_emb = ImgProjector::load(&vb.pp("img_emb").pp("proj"), dim)?;
        Ok(Self { wan, img, img_emb, cfg })
    }

    pub fn from_var_builder(
        vb: VarBuilder,
        config: WanTransformerConfig,
        cfg: Animate2Config,
    ) -> Result<Self> {
        Self::from_weights(&WanWeights::plain(vb), config, cfg)
    }

    /// Load the am2Strata GGUF, parking trailing blocks in host RAM when the
    /// denoise would otherwise not fit (`activation_bytes`, as for plain Wan).
    pub fn from_gguf(
        path: &Path,
        config: WanTransformerConfig,
        cfg: Animate2Config,
        device: &Device,
        activation_bytes: Option<u64>,
    ) -> Result<Self> {
        let vb = mold_candle::quantized::VarBuilder::from_gguf(path, device)?;
        let tensors = vb.tensors().clone();
        let registry = Arc::new(crate::wan::lora::WanLoraRegistry::default());
        let mut model = Self::from_weights(
            &WanWeights::quantized_with_loras(vb, Arc::clone(&registry)),
            config,
            cfg,
        )?;
        model
            .wan
            .apply_offload_policy(device, registry, &tensors, activation_bytes, None)?;
        Ok(model)
    }

    pub fn config(&self) -> &WanTransformerConfig {
        self.wan.config()
    }

    pub fn animate_config(&self) -> &Animate2Config {
        &self.cfg
    }

    pub fn parked_block_count(&self) -> usize {
        self.wan.parked_block_count()
    }

    /// Embed the UMT5 output (`[1, L, 4096]`, zero-padded here to `text_len`)
    /// and the CLIP penultimate hidden state (`[1, 257, 1280]`).
    pub fn embed_context(&self, text: &Tensor, clip: &Tensor, text_len: usize) -> Result<Animate2Context> {
        let dtype = self.wan.dtype;
        let (b, l, c) = text.dims3()?;
        let text = if l < text_len {
            Tensor::cat(&[text.clone(), Tensor::zeros((b, text_len - l, c), text.dtype(), text.device())?], 1)?
        } else {
            text.narrow(1, 0, text_len)?
        };
        let text = self.wan.text_embedding_out.forward(
            &self.wan.text_embedding_in.forward(&text.to_dtype(dtype)?)?.gelu()?,
        )?;
        let (_, tokens, width) = clip.dims3()?;
        if tokens != CLIP_TOKENS || width != CLIP_DIM {
            bail!("Wan-Animate-2: CLIP features must be [1, {CLIP_TOKENS}, {CLIP_DIM}], got {:?}", clip.dims());
        }
        let image = self.img_emb.forward(&clip.to_device(text.device())?, dtype)?;
        Ok(Animate2Context { text, image })
    }

    /// Run the driving stream once and keep each block's keys and values.
    ///
    /// `x_ref` is `[1, 36, Fr, H, W]` (16 latent channels of the driving video,
    /// then the 4-channel all-ones mask and the same latents again, as the
    /// release builds it). `gen_grid` is the generated clip's patch grid, which
    /// fixes the negative RoPE offsets. The cache lives on `cache_device`
    /// (host RAM for a full-size clip: ~0.67 GB per block at 480p x 81 frames).
    pub fn forward_ref(
        &self,
        x_ref: &Tensor,
        gen_grid: (usize, usize, usize),
        context: &Animate2Context,
        cache_device: &Device,
    ) -> Result<Animate2RefCache> {
        let grid = self.wan.patch_grid(x_ref)?;
        let offsets = self.cfg.offsets_for(gen_grid);
        let (cos, sin) = self
            .wan
            .rope
            .freqs_offset(grid.0, grid.1, grid.2, offsets, x_ref.device())?;
        let mut hidden = self.wan.patchify(x_ref)?.to_dtype(self.wan.dtype)?;
        // `t*0+1`: the reference stream is always embedded at timestep 1.
        let one = Tensor::new(&[1f32], x_ref.device())?;
        let timestep = self.wan.embed_timestep(&one, 1)?;
        let mut ks = Vec::with_capacity(self.img.len());
        let mut vs = Vec::with_capacity(self.img.len());
        for index in 0..self.img.len() {
            let at = |what: &str| format!("driving pass, block {index}: {what}");
            let block = self.wan.materialize_block(index).map_err(|e| e.context(at("loading the block")))?;
            let m = block.modulation(&timestep)?;
            let normed = modulate(&block.norm1, &hidden, &m.scale_attn, &m.shift_attn).map_err(|e| e.context(at("norm1")))?;
            let (q, k, v) = qkv(&block.self_attn, &normed).map_err(|e| e.context(at("q/k/v")))?;
            drop(normed);
            let q = apply_rope(&q, &cos, &sin)?;
            let k = apply_rope(&k, &cos, &sin)?;
            let attn = dense(&q, &k, &v, block.self_attn.head_dim).map_err(|e| e.context(at("self-attention")))?;
            drop(q);
            ks.push(k.to_device(cache_device)?);
            vs.push(v.to_device(cache_device)?);
            hidden = self
                .finish_block(&block, index, &hidden, &attn, &m, context)
                .map_err(|e| e.context(at("output, cross-attention and FFN")))?;
            if std::env::var_os("AM2_ANIMATE_DEBUG").is_some() {
                eprintln!(
                    "[animate2] driving block {index} done, allocatable {:?} MB",
                    crate::device::usable_allocatable_vram_bytes(0).map(|b| b >> 20)
                );
            }
        }
        Ok(Animate2RefCache {
            k: ks,
            v: vs,
            frames: grid.0,
            hw: grid.1 * grid.2,
        })
    }

    /// Rotation tables for the generated clip's grid (hoist above the step loop).
    pub fn rope_freqs_for(&self, x: &Tensor) -> Result<(Tensor, Tensor)> {
        self.wan.rope_freqs_for(x)
    }

    /// One denoising forward of the generated clip, `x` `[1, 36, Fg, H, W]`.
    /// `skip_block` drops one block (upstream drops block 9 on the
    /// unconditional pass when guidance > 1).
    pub fn forward_gen(
        &self,
        x: &Tensor,
        timestep: &Tensor,
        context: &Animate2Context,
        cache: &Animate2RefCache,
        rope: &(Tensor, Tensor),
        skip_block: Option<usize>,
    ) -> Result<Tensor> {
        let grid = self.wan.patch_grid(x)?;
        let hw = grid.1 * grid.2;
        if hw != cache.hw {
            bail!("Wan-Animate-2: clip and driving video differ in size ({hw} vs {} tokens per frame)", cache.hw);
        }
        let (cos, sin) = (&rope.0, &rope.1);
        let mut hidden = self.wan.patchify(x)?.to_dtype(self.wan.dtype)?;
        let timestep = self.wan.embed_timestep(timestep, 1)?;
        let device = x.device().clone();
        for index in 0..self.img.len() {
            if skip_block == Some(index) {
                continue;
            }
            let at = |what: &str| format!("denoising, block {index}: {what}");
            let block = self.wan.materialize_block(index).map_err(|e| e.context(at("loading the block")))?;
            let m = block.modulation(&timestep)?;
            let normed = modulate(&block.norm1, &hidden, &m.scale_attn, &m.shift_attn).map_err(|e| e.context(at("norm1")))?;
            let (q, k, v) = qkv(&block.self_attn, &normed).map_err(|e| e.context(at("q/k/v")))?;
            drop(normed);
            let q = apply_rope(&q, cos, sin)?;
            let k = apply_rope(&k, cos, sin)?;
            let k_ref = cache.k[index].to_device(&device).map_err(|e| e.context(at("driving keys up")))?;
            let v_ref = cache.v[index].to_device(&device).map_err(|e| e.context(at("driving values up")))?;
            let attn = incontext_attention(
                &q,
                &k,
                &v,
                &k_ref,
                &v_ref,
                grid.0,
                hw,
                cache.frames,
                self.cfg.log_scale,
                block.self_attn.head_dim,
            )
            .map_err(|e| e.context(at("in-context attention")))?;
            drop((q, k, v, k_ref, v_ref));
            hidden = self
                .finish_block(&block, index, &hidden, &attn, &m, context)
                .map_err(|e| e.context(at("output, cross-attention and FFN")))?;
        }
        let table = self
            .wan
            .head_modulation
            .to_dtype(DType::F32)?
            .reshape((1, 1, 2, self.wan.config.dim))?
            .broadcast_add(&timestep.temb_tokens()?.unsqueeze(2)?)?;
        let shift = chunk_at(&table, 0)?;
        let scale = chunk_at(&table, 1)?;
        let normed = self
            .wan
            .head_norm
            .forward(&hidden)?
            .broadcast_mul(&scale.affine(1.0, 1.0)?)?
            .broadcast_add(&shift)?
            .to_dtype(self.wan.dtype)?;
        self.wan.unpatchify(&self.wan.head.forward(&normed)?, grid)
    }

    /// Output projection + gate, CLIP-augmented cross-attention, feed-forward.
    fn finish_block(
        &self,
        block: &WanBlock,
        index: usize,
        x: &Tensor,
        attn: &Tensor,
        m: &BlockModulation,
        context: &Animate2Context,
    ) -> Result<Tensor> {
        let dtype = x.dtype();
        let (batch, tokens, heads, head_dim) = attn.dims4()?;
        let merged = attn.reshape((batch, tokens, heads * head_dim))?;
        let y = block.self_attn.o.forward(&merged)?;
        let x = gated_residual(x, &y, &m.gate_attn, dtype).map_err(|e| e.context("attention output"))?;

        // Cross-attention: text and CLIP image attended separately with the
        // same query, outputs summed before the shared output projection.
        let normed = block.norm3.forward(&x)?.to_dtype(dtype)?;
        let ca = &block.cross_attn;
        let split = |t: Tensor, len: usize| t.reshape((batch, len, ca.heads, ca.head_dim));
        let q = split(ca.norm_q.forward(&ca.q.forward(&normed)?)?, tokens)?;
        let text_len = context.text.dim(1)?;
        let k = split(ca.norm_k.forward(&ca.k.forward(&context.text)?)?, text_len)?;
        let v = split(ca.v.forward(&context.text)?, text_len)?;
        let img = &self.img[index];
        let k_img = split(img.norm_k_img.forward(&img.k_img.forward(&context.image)?)?, CLIP_TOKENS)?;
        let v_img = split(img.v_img.forward(&context.image)?, CLIP_TOKENS)?;
        let text_out = dense(&q, &k, &v, ca.head_dim).map_err(|e| e.context("text cross-attention"))?;
        let img_out = dense(&q, &k_img, &v_img, ca.head_dim).map_err(|e| e.context("image cross-attention"))?;
        let sum = text_out.add(&img_out)?.reshape((batch, tokens, ca.heads * ca.head_dim))?;
        let x = x.add(&ca.o.forward(&sum)?)?;

        // In token slices: the FFN is per token, so slicing is exact, and its F32
        // transients (up to 1.7 GB each for a whole clip) stay bounded.
        let mut parts = Vec::with_capacity(tokens.div_ceil(FFN_TOKEN_CHUNK));
        let mut start = 0;
        while start < tokens {
            let len = FFN_TOKEN_CHUNK.min(tokens - start);
            let xs = x.narrow(1, start, len)?;
            let normed = modulate(&block.norm2, &xs, &m.scale_ffn, &m.shift_ffn).map_err(|e| e.context("norm2"))?;
            let ff = block.ffn.forward(&normed).map_err(|e| e.context("FFN"))?;
            parts.push(gated_residual(&xs, &ff, &m.gate_ffn, dtype).map_err(|e| e.context("FFN residual"))?);
            start += len;
        }
        Tensor::cat(&parts, 1)
    }
}

/// `norm(x) * (1 + scale) + shift`, in F32, back to `x`'s dtype.
fn modulate(norm: &WanLayerNorm, x: &Tensor, scale: &Tensor, shift: &Tensor) -> Result<Tensor> {
    norm.forward(x)?
        .broadcast_mul(&scale.affine(1.0, 1.0)?)?
        .broadcast_add(shift)?
        .to_dtype(x.dtype())
}

/// Self-attention projections with the across-heads RMS norms, `[b, s, h, d]`.
fn qkv(attn: &WanAttention, x: &Tensor) -> Result<(Tensor, Tensor, Tensor)> {
    let (batch, tokens, _) = x.dims3()?;
    let split = |t: Tensor| t.reshape((batch, tokens, attn.heads, attn.head_dim));
    let q = split(attn.norm_q.forward(&attn.q.forward(x)?)?)?;
    let k = split(attn.norm_k.forward(&attn.k.forward(x)?)?)?;
    let v = split(attn.v.forward(x)?)?;
    Ok((q, k, v))
}

/// Plain attention over `[b, s, h, d]` tensors; returns `[b, s, h, d]`.
fn dense(q: &Tensor, k: &Tensor, v: &Tensor, head_dim: usize) -> Result<Tensor> {
    let scale = 1.0 / (head_dim as f32).sqrt();
    let q = q.transpose(1, 2)?.contiguous()?;
    let k = k.transpose(1, 2)?.contiguous()?;
    let v = v.transpose(1, 2)?.contiguous()?;
    let out = crate::attention::attention_for(crate::attention::AttentionPolicy::Video, &q, &k, &v, scale)?;
    out.transpose(1, 2)?.contiguous()
}

/// The generated clip's self-attention with the driving stream in context.
///
/// Inputs are `[1, tokens, heads, head_dim]` with RoPE already applied. Query
/// frame `f` sees every clip token plus driving frame `f - 1` (when it
/// exists); keys of clip frame 1 get `log_scale` added to their scores.
#[allow(clippy::too_many_arguments)]
pub(crate) fn incontext_attention(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    k_ref: &Tensor,
    v_ref: &Tensor,
    frames: usize,
    hw: usize,
    ref_frames: usize,
    log_scale: f64,
    head_dim: usize,
) -> Result<Tensor> {
    let (batch, tokens, heads, d) = q.dims4()?;
    if tokens != frames * hw || d != head_dim {
        bail!("Wan-Animate-2: attention got {tokens} tokens for {frames} frames of {hw}");
    }
    let scale = 1.0 / (head_dim as f32).sqrt();
    let dtype = q.dtype();
    let device = q.device();
    let biased = log_scale != 0.0 && frames > 1;
    let pad = |t: &Tensor, extra: Option<&Tensor>| -> Result<Tensor> {
        if !biased {
            return Ok(t.clone());
        }
        let (b, s, h, _) = t.dims4()?;
        let tail = match extra {
            Some(first) => Tensor::cat(
                &[first.clone(), Tensor::zeros((b, s, h, BIAS_CHANNELS - 1), dtype, device)?],
                3,
            )?,
            None => Tensor::zeros((b, s, h, BIAS_CHANNELS), dtype, device)?,
        };
        Tensor::cat(&[t.clone(), tail], 3)
    };
    let (q, k, v, k_ref, v_ref) = if biased {
        let ones = Tensor::ones((batch, tokens, heads, 1), dtype, device)?;
        // Key bias channel: `log_scale / scale` on clip frame 1, zero elsewhere,
        // so `scale * (q.k + 1 * bias)` adds exactly `log_scale`.
        let mut column = vec![0f32; tokens];
        for value in column.iter_mut().skip(hw).take(hw) {
            *value = (log_scale / f64::from(scale)) as f32;
        }
        let column = Tensor::from_vec(column, (1, tokens, 1, 1), device)?
            .to_dtype(dtype)?
            .broadcast_as((batch, tokens, heads, 1))?
            .contiguous()?;
        (
            pad(q, Some(&ones))?,
            pad(k, Some(&column))?,
            pad(v, None)?,
            pad(k_ref, None)?,
            pad(v_ref, None)?,
        )
    } else {
        (q.clone(), k.clone(), v.clone(), k_ref.clone(), v_ref.clone())
    };
    let bhsd = |t: &Tensor| t.transpose(1, 2)?.contiguous();
    let (q, k, v, k_ref, v_ref) = (bhsd(&q)?, bhsd(&k)?, bhsd(&v)?, bhsd(&k_ref)?, bhsd(&v_ref)?);
    // The math path in 256-row query chunks: each chunk still softmaxes over every
    // key, so this is exact, and the score buffer stays ~0.7 GB at 480p instead of
    // ~1.4 GB (plus its F32 softmax) with the default 512. Flash builds keep flash.
    let flash = crate::device::wan_effective_attention_backend() == crate::attention::AttentionBackend::Flash;
    let attend = |q: &Tensor, k: &Tensor, v: &Tensor| -> Result<Tensor> {
        if flash {
            crate::attention::attention_for(crate::attention::AttentionPolicy::Video, q, k, v, scale)
        } else {
            crate::attention::math_attention_with_chunk(q, k, v, scale, 256)
        }
    };
    let mut outs = Vec::with_capacity(frames);
    for f in 0..frames {
        let qf = q.narrow(2, f * hw, hw)?.contiguous()?;
        let out = if f >= 1 && f - 1 < ref_frames {
            let kf = Tensor::cat(&[k.clone(), k_ref.narrow(2, (f - 1) * hw, hw)?], 2)?;
            let vf = Tensor::cat(&[v.clone(), v_ref.narrow(2, (f - 1) * hw, hw)?], 2)?;
            attend(&qf, &kf, &vf)?
        } else {
            attend(&qf, &k, &v)?
        };
        outs.push(out);
    }
    let out = Tensor::cat(&outs, 2)?;
    let out = if biased { out.narrow(3, 0, head_dim)? } else { out };
    out.transpose(1, 2)?.contiguous()
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::IndexOp;

    /// Reference: dense attention over all clip + driving tokens with an
    /// explicit mask and bias matrix, the way `create_mask` + `_score_mod_impl`
    /// define it.
    fn reference(
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        kr: &Tensor,
        vr: &Tensor,
        frames: usize,
        hw: usize,
        ref_frames: usize,
        log_scale: f64,
    ) -> Result<Tensor> {
        let (_, tokens, heads, d) = q.dims4()?;
        assert_eq!(tokens, frames * hw);
        let scale = 1.0 / (d as f64).sqrt();
        let keys = Tensor::cat(&[k, kr], 1)?;
        let vals = Tensor::cat(&[v, vr], 1)?;
        let total = keys.dim(1)?;
        let mut bias = vec![f32::NEG_INFINITY; tokens * total];
        for qi in 0..tokens {
            let qf = qi / hw;
            for ki in 0..total {
                let allowed = if ki < tokens {
                    true
                } else {
                    let rf = (ki - tokens) / hw;
                    rf + 1 == qf && rf < ref_frames
                };
                if allowed {
                    let b = if ki >= hw && ki < 2 * hw { log_scale as f32 } else { 0.0 };
                    bias[qi * total + ki] = b;
                }
            }
        }
        let bias = Tensor::from_vec(bias, (tokens, total), q.device())?;
        let mut outs = Vec::new();
        for h in 0..heads {
            let qh = q.i((0, .., h, ..))?;
            let kh = keys.i((0, .., h, ..))?;
            let vh = vals.i((0, .., h, ..))?;
            let s = (qh.matmul(&kh.t()?)? * scale)?.add(&bias)?;
            let p = candle_nn::ops::softmax_last_dim(&s)?;
            outs.push(p.matmul(&vh)?.unsqueeze(1)?);
        }
        Tensor::cat(&outs, 1)?.unsqueeze(0)
    }

    #[test]
    fn incontext_attention_matches_the_upstream_mask() -> Result<()> {
        let dev = Device::Cpu;
        let (frames, hw, ref_frames, heads, d) = (4, 3, 3, 2, 16);
        let tokens = frames * hw;
        let q = Tensor::randn(0f32, 1.0, (1, tokens, heads, d), &dev)?;
        let k = Tensor::randn(0f32, 1.0, (1, tokens, heads, d), &dev)?;
        let v = Tensor::randn(0f32, 1.0, (1, tokens, heads, d), &dev)?;
        let kr = Tensor::randn(0f32, 1.0, (1, ref_frames * hw, heads, d), &dev)?;
        let vr = Tensor::randn(0f32, 1.0, (1, ref_frames * hw, heads, d), &dev)?;
        for log_scale in [0.0, -1.3] {
            let got = incontext_attention(&q, &k, &v, &kr, &vr, frames, hw, ref_frames, log_scale, d)?;
            let want = reference(&q, &k, &v, &kr, &vr, frames, hw, ref_frames, log_scale)?;
            let diff = (got - want)?.abs()?.max_all()?.to_scalar::<f32>()?;
            assert!(diff < 1e-4, "log_scale {log_scale}: max diff {diff}");
        }
        Ok(())
    }

    #[test]
    fn offsets_resolve_negative_entries_to_the_grid() {
        let cfg = Animate2Config::distilled();
        assert_eq!(cfg.offsets_for((22, 30, 52)), [1, 0, 52]);
    }

    #[test]
    fn a_tiny_model_runs_ref_then_gen() -> Result<()> {
        let dev = Device::Cpu;
        let varmap = candle_nn::VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &dev);
        let mut config = WanTransformerConfig::tiny(32, 2, 2);
        config.in_dim = 36;
        let model = Animate2Transformer::from_var_builder(vb, config.clone(), Animate2Config::distilled())?;
        let text = Tensor::randn(0f32, 1.0, (1, 5, config.text_dim), &dev)?;
        let clip = Tensor::randn(0f32, 1.0, (1, CLIP_TOKENS, CLIP_DIM), &dev)?;
        let ctx = model.embed_context(&text, &clip, 8)?;
        let x_ref = Tensor::randn(0f32, 1.0, (1, 36, 2, 4, 4), &dev)?;
        let cache = model.forward_ref(&x_ref, (3, 2, 2), &ctx, &dev)?;
        assert_eq!(cache.frames(), 2);
        let x = Tensor::randn(0f32, 1.0, (1, 36, 3, 4, 4), &dev)?;
        let rope = model.rope_freqs_for(&x)?;
        let t = Tensor::new(&[500f32], &dev)?;
        let out = model.forward_gen(&x, &t, &ctx, &cache, &rope, None)?;
        assert_eq!(out.dims(), &[1, config.out_dim, 3, 4, 4]);
        Ok(())
    }
}
