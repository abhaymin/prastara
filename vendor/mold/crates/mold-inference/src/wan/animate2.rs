//! Wan-Animate-2 pipeline (am2Strata addition, not upstream mold): a reference
//! picture moved by a driving video.
//!
//! Port of `Wan-Video/Wan-Animate-2` `pipelines/wan_animate_2_pipeline.py`
//! `inference_core` (Apache-2.0), one clip per run (up to 81 frames, ~5 s at
//! 16 fps). Long driving videos are cut to one clip; chaining clips with a
//! carried frame is the next step.
//!
//! Order of work keeps one large model on the card at a time:
//! decode and letterbox -> CLIP-ViT-H (ref image, driving frame 0) -> UMT5
//! (prompt, driving prompt[, negative]) -> Wan 2.1 VAE encode -> DiT: one
//! reference pass whose per-block keys/values are cached in host RAM, then the
//! denoising steps -> VAE decode of the frames after the reference slot.

use anyhow::{anyhow, bail, Context, Result};
use candle_core::{DType, Device, IndexOp, Tensor};
use image::RgbImage;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use crate::engine::seeded_randn;
use crate::wan::model::transformer::animate2::{Animate2Config, Animate2Transformer};
use crate::wan::model::transformer::WanTransformerConfig;
use crate::wan::model::vae::{WanVaeConfig, WanVideoVae};
use crate::wan::sampler::{FlowDpmPp, FlowEuler, WanSchedule, WanScheduleConfig, WanSolver};
use crate::wan::text::umt5::WanTextEncoder;

/// Default driving-stream prompt (upstream: "the person in the video is moving,
/// the background is still").
pub const DEFAULT_PROMPT_REF: &str = "视频中的人在做动作， 背景静止";
/// Upstream's negative prompt (only read when guidance > 1).
pub const DEFAULT_NEGATIVE: &str = "过曝，静态，细节模糊不清，字幕，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，三条腿";

/// Files the pipeline reads.
#[derive(Clone, Debug)]
pub struct Animate2Paths {
    /// The am2Strata GGUF (`am2strata-wan-gguf`).
    pub transformer: PathBuf,
    /// UMT5-XXL weights (safetensors shards or one GGUF).
    pub umt5: Vec<PathBuf>,
    pub tokenizer: PathBuf,
    /// Wan 2.1 VAE (16 latent channels).
    pub vae: PathBuf,
    /// CLIP-ViT-H/14 vision tower, HF `CLIPVisionModel` layout.
    pub clip: PathBuf,
}

#[derive(Clone, Debug)]
pub struct Animate2Request {
    /// PNG/JPEG bytes of the character to animate.
    pub reference_image: Vec<u8>,
    /// MP4 of the motion to copy.
    pub driving_video: PathBuf,
    /// Describes the reference picture (appearance and background).
    pub prompt: String,
    pub prompt_ref: Option<String>,
    pub negative: Option<String>,
    /// Target pixel area (width * height); the output keeps the reference's aspect.
    pub area: u32,
    pub fps: u32,
    /// Frames to generate, 4n+1, at most 81.
    pub frames: usize,
    pub steps: usize,
    pub shift: f64,
    pub guidance: f64,
    pub seed: u64,
    /// The distilled release's score bias (-1.3) vs the base (0).
    pub distilled: bool,
}

impl Animate2Request {
    pub fn defaults(reference_image: Vec<u8>, driving_video: PathBuf, prompt: String) -> Self {
        Self {
            reference_image,
            driving_video,
            prompt,
            prompt_ref: None,
            negative: None,
            area: 832 * 480,
            fps: 16,
            frames: 81,
            steps: 10,
            shift: 5.0,
            guidance: 1.0,
            seed: 0,
            distilled: true,
        }
    }
}

pub struct Animate2Output {
    pub frames: Vec<RgbImage>,
    pub fps: u32,
    pub width: u32,
    pub height: u32,
    pub seconds: f64,
}

/// Output size for a reference of `w x h` at `area` pixels, multiples of 16,
/// aspect kept (upstream `resize_by_area`, whose search helper always falls
/// back to this closed form).
pub fn size_for(w: u32, h: u32, area: u32) -> (u32, u32) {
    let ar = w as f64 / h as f64;
    let nh = (area as f64 / ar).sqrt();
    let nw = area as f64 / nh;
    // The epsilon keeps an exact fit (480x832 at 480*832) from flooring a
    // grid step down on float error.
    let w16 = ((nw / 16.0 + 1e-6).floor() * 16.0).max(16.0) as u32;
    let h16 = ((nh / 16.0 + 1e-6).floor() * 16.0).max(16.0) as u32;
    (w16, h16)
}

/// Letterbox `img` into `width x height` (black bars, centered), the way
/// `padding_resize` does. Returns the image and the kept rectangle.
pub fn letterbox(img: &RgbImage, width: u32, height: u32) -> (RgbImage, (u32, u32, u32, u32)) {
    let (ow, oh) = img.dimensions();
    let mut canvas = RgbImage::new(width, height);
    let (nw, nh, x0, y0) = if (oh as f64 / ow as f64) > (height as f64 / width as f64) {
        let nw = ((height as f64 / oh as f64) * ow as f64) as u32;
        (nw.max(1), height, (width - nw.min(width)) / 2, 0)
    } else {
        let nh = ((width as f64 / ow as f64) * oh as f64) as u32;
        (width, nh.max(1), 0, (height - nh.min(height)) / 2)
    };
    let filter = if nw * nh < ow * oh {
        image::imageops::FilterType::Triangle
    } else {
        image::imageops::FilterType::Triangle
    };
    let resized = image::imageops::resize(img, nw, nh, filter);
    image::imageops::replace(&mut canvas, &resized, x0 as i64, y0 as i64);
    (canvas, (x0, y0, nw, nh))
}

/// Source frame indices sampled at `fps` (upstream `get_frame_indices`).
pub fn frame_indices(source_frames: usize, source_fps: f64, count: usize, fps: f64) -> Vec<usize> {
    (0..count)
        .map(|i| {
            let t = i as f64 / fps;
            ((t * source_fps).round() as usize).min(source_frames.saturating_sub(1))
        })
        .collect()
}

/// Largest 4n+1 not above `n` (at least 5).
pub fn four_n_plus_one(n: usize) -> usize {
    if n < 5 {
        return 5;
    }
    ((n - 1) / 4) * 4 + 1
}

/// Smallest 4n+1 not below `n` (at least 5).
pub fn pad_four_n_plus_one(n: usize) -> usize {
    if n <= 5 {
        return 5;
    }
    (n - 1).div_ceil(4) * 4 + 1
}

/// Upstream `zigzag_padding`: walk `items` forward, bounce at each end, until
/// `len` entries.
pub fn zigzag(items: &[usize], len: usize) -> Vec<usize> {
    let mut out = Vec::with_capacity(len);
    if items.len() == 1 {
        out.resize(len, items[0]);
        return out;
    }
    let (mut i, mut back) = (0usize, false);
    while out.len() < len {
        out.push(items[i]);
        if back { i -= 1 } else { i += 1 }
        if i == 0 || i == items.len() - 1 {
            back = !back;
        }
    }
    out
}

/// RGB frames to `[1, 3, F, H, W]` in [-1, 1].
fn frames_to_tensor(frames: &[RgbImage], device: &Device, dtype: DType) -> Result<Tensor> {
    let (w, h) = frames[0].dimensions();
    let mut data = Vec::with_capacity(frames.len() * (w * h * 3) as usize);
    for f in frames {
        data.extend_from_slice(f.as_raw());
    }
    let t = Tensor::from_vec(data, (frames.len(), h as usize, w as usize, 3), &Device::Cpu)?
        .permute((3, 0, 1, 2))?
        .to_dtype(DType::F32)?
        .affine(1.0 / 127.5, -1.0)?
        .unsqueeze(0)?;
    Ok(t.to_device(device)?.to_dtype(dtype)?)
}

/// Torch `F.interpolate(mode="bicubic", align_corners=False)` (a = -0.75, no
/// antialias) of one CHW f32 image to `size x size`, then CLIP's mean/std.
/// Input is in [-1, 1]; upstream maps it to [0, 1] before normalizing.
fn clip_pixels(img: &RgbImage, size: usize) -> Vec<f32> {
    const MEAN: [f32; 3] = [0.481_454_66, 0.457_827_5, 0.408_210_73];
    const STD: [f32; 3] = [0.268_629_54, 0.261_302_58, 0.275_777_1];
    let (w, h) = (img.width() as usize, img.height() as usize);
    let src: Vec<f32> = img.as_raw().iter().map(|v| *v as f32 / 127.5 - 1.0).collect();
    let cubic = |x: f32| -> f32 {
        let a = -0.75f32;
        let x = x.abs();
        if x <= 1.0 {
            ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0
        } else if x < 2.0 {
            ((a * x - 5.0 * a) * x + 8.0 * a) * x - 4.0 * a
        } else {
            0.0
        }
    };
    let taps = |out: usize, inp: usize| -> Vec<([usize; 4], [f32; 4])> {
        let scale = inp as f32 / out as f32;
        (0..out)
            .map(|o| {
                let s = (o as f32 + 0.5) * scale - 0.5;
                let i0 = s.floor();
                let t = s - i0;
                let mut idx = [0usize; 4];
                let mut wts = [0f32; 4];
                for k in 0..4 {
                    let i = i0 as i64 - 1 + k as i64;
                    idx[k] = i.clamp(0, inp as i64 - 1) as usize;
                    wts[k] = cubic(t - (k as f32 - 1.0));
                }
                (idx, wts)
            })
            .collect()
    };
    let tx = taps(size, w);
    let ty = taps(size, h);
    let mut out = vec![0f32; 3 * size * size];
    // Horizontal pass into a temporary [h][size][3].
    let mut tmp = vec![0f32; h * size * 3];
    for y in 0..h {
        for (ox, (idx, wts)) in tx.iter().enumerate() {
            for c in 0..3 {
                let mut acc = 0f32;
                for k in 0..4 {
                    acc += wts[k] * src[(y * w + idx[k]) * 3 + c];
                }
                tmp[(y * size + ox) * 3 + c] = acc;
            }
        }
    }
    for (oy, (idx, wts)) in ty.iter().enumerate() {
        for ox in 0..size {
            for c in 0..3 {
                let mut acc = 0f32;
                for k in 0..4 {
                    acc += wts[k] * tmp[(idx[k] * size + ox) * 3 + c];
                }
                let unit = acc * 0.5 + 0.5;
                out[c * size * size + oy * size + ox] = (unit - MEAN[c]) / STD[c];
            }
        }
    }
    out
}

/// `get_i2v_mask`: `[4, lat_t, lat_h, lat_w]`, pixel frames `< mask_len` set.
fn i2v_mask(lat_t: usize, lat_h: usize, lat_w: usize, mask_len: usize, device: &Device) -> Result<Tensor> {
    let pixel = (lat_t - 1) * 4 + 1;
    let mut flags = vec![0f32; pixel];
    for f in flags.iter_mut().take(mask_len.min(pixel)) {
        *f = 1.0;
    }
    // Frame 0 repeated 4 times, then grouped by 4: latent t, channel c reads
    // padded pixel index 4t + c.
    let mut padded = vec![flags[0]; 4];
    padded.extend_from_slice(&flags[1..]);
    let mut data = Vec::with_capacity(4 * lat_t * lat_h * lat_w);
    for c in 0..4 {
        for t in 0..lat_t {
            let v = padded[4 * t + c];
            data.extend(std::iter::repeat_n(v, lat_h * lat_w));
        }
    }
    Ok(Tensor::from_vec(data, (4, lat_t, lat_h, lat_w), device)?)
}

/// Run one clip. `progress` receives human-readable stage lines.
pub fn run(
    paths: &Animate2Paths,
    req: &Animate2Request,
    gpu: usize,
    progress: &mut dyn FnMut(&str),
) -> Result<Animate2Output> {
    let started = Instant::now();
    let reporter = crate::progress::ProgressReporter::default();
    let device = crate::device::create_device(gpu, &reporter)?;
    let dtype = super::backend::compute_dtype(&device);

    // ---- inputs -------------------------------------------------------------
    let reference = crate::img_utils::decode_oriented_srgb(&req.reference_image)
        .context("decoding the reference image")?;
    let (width, height) = size_for(reference.width(), reference.height(), req.area);
    let (reference, keep) = letterbox(&reference, width, height);
    let (meta, source) = crate::ltx2::media::decode_video_frames_from_path(&req.driving_video)
        .context("decoding the driving video")?;
    if source.is_empty() {
        bail!("the driving video has no frames");
    }
    let source_fps = f64::from(meta.fps.max(1));
    let available = ((source.len() as f64) / source_fps * req.fps as f64).floor() as usize;
    // Real frames to keep, then padded UP to 4n+1 by playing the tail back
    // (upstream `zigzag_padding`) instead of cutting it: the last gesture of a
    // clip is often the point of it. The padded frames are dropped after decode.
    let real = req.frames.min(81).min(available).max(1);
    let frames = pad_four_n_plus_one(real);
    let idx = zigzag(&frame_indices(source.len(), source_fps, real, req.fps as f64), frames);
    let driving: Vec<RgbImage> = idx.iter().map(|&i| letterbox(&source[i], width, height).0).collect();
    drop(source);
    progress(&format!(
        "Wan-Animate-2: {width}x{height}, {real} frames (run as {frames}) at {} fps, {} steps, guidance {}, seed {}",
        req.fps, req.steps, req.guidance, req.seed
    ));

    let lat_h = height as usize / 8;
    let lat_w = width as usize / 8;
    let ref_lat_t = (frames - 1) / 4 + 1;
    // Generated clip: the reference slot plus one latent per driving latent.
    let lat_t = ref_lat_t + 1;

    // ---- CLIP ---------------------------------------------------------------
    let t0 = Instant::now();
    let (clip_ref_img, clip_drive) = {
        let tower = crate::encoders::openclip_vision::OpenClipVisionTower::from_installed_vision_only(
            &[&paths.clip],
            if device.is_cuda() { DType::F16 } else { DType::F32 },
            &device,
        )?;
        let enc = |img: &RgbImage| -> Result<Tensor> {
            let px = Tensor::from_vec(clip_pixels(img, 224), (1, 3, 224, 224), &device)?;
            Ok(tower.penultimate(&px)?.to_dtype(DType::F32)?)
        };
        let pair = (enc(&reference)?, enc(&driving[0])?);
        drop(tower);
        device.synchronize()?;
        crate::device::trim_cuda_pool(gpu);
        pair
    };
    progress(&format!("CLIP-ViT-H encoded the two images ({:.1}s)", t0.elapsed().as_secs_f64()));

    // ---- UMT5 ---------------------------------------------------------------
    let t0 = Instant::now();
    let prompt_ref = req.prompt_ref.as_deref().unwrap_or(DEFAULT_PROMPT_REF);
    let negative = req.negative.as_deref().unwrap_or(DEFAULT_NEGATIVE);
    let needs_cfg = req.guidance > 1.0;
    let (text, text_ref, text_neg) = {
        let tokenizer = Arc::new(
            tokenizers::Tokenizer::from_file(&paths.tokenizer)
                .map_err(|e| anyhow!("loading the UMT5 tokenizer: {e}"))?,
        );
        let mut encoder = WanTextEncoder::load_with_tokenizer(&paths.umt5, &device, dtype, tokenizer)?;
        let a = encoder.encode(&[&req.prompt])?;
        let b = encoder.encode(&[prompt_ref])?;
        let c = if needs_cfg { Some(encoder.encode(&[negative])?) } else { None };
        // As mold's own pipeline does: a plain drop left the 11 GB of UMT5 weights on the card.
        encoder.drop_weights();
        drop(encoder);
        device.synchronize()?;
        crate::device::trim_cuda_pool(gpu);
        (a, b, c)
    };
    progress(&format!("UMT5 encoded the prompts ({:.1}s)", t0.elapsed().as_secs_f64()));

    // ---- VAE encode ---------------------------------------------------------
    let t0 = Instant::now();
    let vae = WanVideoVae::from_safetensors(&paths.vae, WanVaeConfig::v2_1(), &device, dtype)?;
    let ref_latent = vae.encode(&frames_to_tensor(std::slice::from_ref(&reference), &device, dtype)?)?;
    let zeros = Tensor::zeros((1, 3, frames, height as usize, width as usize), dtype, &device)?;
    let reft_latent = vae.encode(&zeros)?;
    drop(zeros);
    let drive_latent = vae.encode(&frames_to_tensor(&driving, &device, dtype)?)?;
    progress(&format!("VAE encoded the reference and {frames} driving frames ({:.1}s)", t0.elapsed().as_secs_f64()));

    // y: reference slot (mask 1) + the rest (mask 0, latents of a blank clip).
    let y_ref = Tensor::cat(
        &[i2v_mask(1, lat_h, lat_w, 1, &device)?.to_dtype(dtype)?, ref_latent.i(0)?.to_dtype(dtype)?],
        0,
    )?;
    let y_reft = Tensor::cat(
        &[i2v_mask(ref_lat_t, lat_h, lat_w, 0, &device)?.to_dtype(dtype)?, reft_latent.i(0)?.to_dtype(dtype)?],
        0,
    )?;
    let y = Tensor::cat(&[y_ref, y_reft], 1)?.unsqueeze(0)?;
    // Driving stream: latents, then mask (all 1) and the same latents.
    let drive = drive_latent.i(0)?.to_dtype(dtype)?;
    let x_ref = Tensor::cat(
        &[drive.clone(), i2v_mask(ref_lat_t, lat_h, lat_w, frames, &device)?.to_dtype(dtype)?, drive],
        0,
    )?
    .unsqueeze(0)?;

    // ---- DiT ----------------------------------------------------------------
    let t0 = Instant::now();
    let acfg = if req.distilled { Animate2Config::distilled() } else { Animate2Config::base() };
    let mut config = WanTransformerConfig::i2v_14b();
    config.rope_max_seq_len = 1024;
    // mold's calibrated Wan budget for this clip (the reference slot adds one latent frame, 4 pixel frames), plus a
    // tenth for the driving frame each generated frame also attends to and the bias channels.
    let geometry = crate::device::WanActivationGeometry {
        dim: config.dim as u64,
        ffn_dim: config.ffn_dim as u64,
        num_heads: config.num_heads as u64,
        num_layers: config.num_layers as u64,
        vae: crate::device::WanVaeGeneration::V21,
        patch_spatial: 2,
        per_token_timesteps: false,
        expert_pair: false,
    };
    let calibrated = crate::device::wan_calibrated_activation_bytes(
        width,
        height,
        (frames + 4) as u32,
        geometry,
        needs_cfg,
        req.steps as u32,
        req.distilled,
    );
    // One block's cached driving keys and values come up to the card at a time (BF16).
    let ref_block = (ref_lat_t * (lat_h / 2) * (lat_w / 2)) as u64 * 5120 * 2 * 2;
    let activation = calibrated + calibrated / 10 + ref_block;
    // The VAE leaves the card while the DiT runs; it comes back for the decode.
    drop(vae);
    device.synchronize()?;
    crate::device::trim_cuda_pool(gpu);
    let model = Animate2Transformer::from_gguf(&paths.transformer, config, acfg, &device, Some(activation))?;
    progress(&format!(
        "Loaded the DiT ({:.1}s, {} blocks parked in RAM, {:.1} GB kept for activations)",
        t0.elapsed().as_secs_f64(),
        model.parked_block_count(),
        activation as f64 / 1e9
    ));
    let ctx = model.embed_context(&text, &clip_ref_img, 512)?;
    let ctx_ref = model.embed_context(&text_ref, &clip_drive, 512)?;
    let ctx_neg = match &text_neg {
        Some(t) => Some(model.embed_context(t, &clip_ref_img, 512)?),
        None => None,
    };
    let t0 = Instant::now();
    let cache = model.forward_ref(&x_ref, (lat_t, lat_h / 2, lat_w / 2), &ctx_ref, &Device::Cpu)?;
    progress(&format!(
        "Driving pass done ({:.1}s, cache {:.1} GB in RAM)",
        t0.elapsed().as_secs_f64(),
        cache.bytes() as f64 / 1e9
    ));

    let schedule = WanSchedule::dpmpp(WanScheduleConfig::new(req.steps, req.shift))?;
    let timesteps = schedule.timesteps.clone();
    // The distilled release is sampled with flow Euler (its README:
    // `flow_solver="euler"`); the base model with DPM++ on the same grid.
    let mut solver = if req.distilled {
        WanSolver::Euler(FlowEuler::new(schedule))
    } else {
        WanSolver::DpmPp(FlowDpmPp::new(schedule))
    };
    let mut latents = seeded_randn(req.seed, &[1, 16, lat_t, lat_h, lat_w], &device, DType::F32)?;
    let probe = Tensor::cat(&[latents.to_dtype(dtype)?, y.clone()], 1)?;
    let rope = model.rope_freqs_for(&probe)?;
    drop(probe);
    for (step, t) in timesteps.iter().enumerate() {
        let ts = Instant::now();
        let input = Tensor::cat(&[latents.to_dtype(dtype)?, y.clone()], 1)?;
        let timestep = Tensor::new(&[*t as f32], &device)?;
        let cond = model.forward_gen(&input, &timestep, &ctx, &cache, &rope, None)?;
        let pred = match &ctx_neg {
            Some(neg) => {
                let uncond = model.forward_gen(&input, &timestep, neg, &cache, &rope, Some(9))?;
                let (c, u) = (cond.to_dtype(DType::F32)?, uncond.to_dtype(DType::F32)?);
                (&u + ((c - &u)? * req.guidance)?)?
            }
            None => cond.to_dtype(DType::F32)?,
        };
        latents = solver.step(&pred, step, &latents)?;
        progress(&format!("step {}/{} ({:.1}s)", step + 1, timesteps.len(), ts.elapsed().as_secs_f64()));
    }
    drop((model, cache));

    // ---- decode -------------------------------------------------------------
    let t0 = Instant::now();
    let clip = latents.narrow(2, 1, lat_t - 1)?.to_dtype(dtype)?;
    let vae = WanVideoVae::from_safetensors(&paths.vae, WanVaeConfig::v2_1(), &device, dtype)?;
    let video = vae.decode(&clip)?;
    let (x0, y0, kw, kh) = keep;
    let mut out = Vec::new();
    let bytes = ((video.to_dtype(DType::F32)?.clamp(-1f32, 1f32)? + 1.0)? * 127.5)?
        .to_dtype(DType::U8)?
        .i(0)?;
    for index in 0..bytes.dim(1)?.min(real) {
        let frame = bytes.i((.., index, .., ..))?.contiguous()?.permute((1, 2, 0))?;
        let data: Vec<u8> = frame.flatten_all()?.to_vec1()?;
        let rgb = RgbImage::from_raw(width, height, data).ok_or_else(|| anyhow!("frame {index}"))?;
        out.push(image::imageops::crop_imm(&rgb, x0, y0, kw, kh).to_image());
    }
    progress(&format!("VAE decoded {} frames ({:.1}s)", out.len(), t0.elapsed().as_secs_f64()));
    Ok(Animate2Output {
        frames: out,
        fps: req.fps,
        width: kw,
        height: kh,
        seconds: started.elapsed().as_secs_f64(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes_keep_the_aspect_on_a_16_grid() {
        assert_eq!(size_for(480, 832, 832 * 480), (480, 832));
        let (w, h) = size_for(1080, 1920, 832 * 480);
        assert!(w % 16 == 0 && h % 16 == 0 && w * h <= 832 * 480);
    }

    #[test]
    fn the_mask_matches_get_i2v_mask() -> Result<()> {
        let m = i2v_mask(3, 1, 1, 1, &Device::Cpu)?;
        // Pixel frame 0 repeated 4 times -> latent 0 all ones; others zero.
        let v: Vec<f32> = m.flatten_all()?.to_vec1()?;
        // layout [c][t]
        for c in 0..4 {
            assert_eq!(v[c * 3], 1.0);
            assert_eq!(v[c * 3 + 1], 0.0);
            assert_eq!(v[c * 3 + 2], 0.0);
        }
        let full = i2v_mask(3, 1, 1, 9, &Device::Cpu)?;
        assert!(full.flatten_all()?.to_vec1::<f32>()?.iter().all(|x| *x == 1.0));
        Ok(())
    }

    #[test]
    fn frame_counts_are_4n_plus_1() {
        assert_eq!(four_n_plus_one(81), 81);
        assert_eq!(four_n_plus_one(80), 77);
        assert_eq!(four_n_plus_one(3), 5);
        assert_eq!(pad_four_n_plus_one(80), 81);
        assert_eq!(pad_four_n_plus_one(77), 77);
        assert_eq!(zigzag(&[0, 1, 2, 3], 9), vec![0, 1, 2, 3, 2, 1, 0, 1, 2]);
        assert_eq!(frame_indices(60, 30.0, 4, 16.0), vec![0, 2, 4, 6]);
    }
}

/// Encode then decode real frames through the Wan 2.1 VAE (a diagnostic: does
/// the decoder itself add temporal stutter?). Frames must be 4k+1, sides /16.
pub fn vae_roundtrip(vae_path: &std::path::Path, frames: &[RgbImage], device: &Device, dtype: DType) -> Result<Vec<RgbImage>> {
    let (w, h) = frames[0].dimensions();
    let vae = WanVideoVae::from_safetensors(vae_path, WanVaeConfig::v2_1(), device, dtype)?;
    let lat = vae.encode(&frames_to_tensor(frames, device, dtype)?)?;
    let video = vae.decode(&lat)?;
    let bytes = ((video.to_dtype(DType::F32)?.clamp(-1f32, 1f32)? + 1.0)? * 127.5)?.to_dtype(DType::U8)?.i(0)?;
    let mut out = Vec::new();
    for i in 0..bytes.dim(1)? {
        let f = bytes.i((.., i, .., ..))?.contiguous()?.permute((1, 2, 0))?;
        let data: Vec<u8> = f.flatten_all()?.to_vec1()?;
        out.push(RgbImage::from_raw(w, h, data).ok_or_else(|| anyhow!("frame {i}"))?);
    }
    Ok(out)
}
