//! OmniVoice (k2-fsa/OmniVoice) in Rust with candle: multilingual text to speech (600+ languages) in a cloned voice,
//! a designed voice (gender, age, pitch, accent tags) or a voice of its own choosing.
//!
//! Ported from the Apache-2.0 reference code (github.com/k2-fsa/OmniVoice, omnivoice/models/omnivoice.py and
//! omnivoice/utils/duration.py, commit 4d5ed0f; Copyright 2026 Xiaomi Corp., see NOTICE). The model's weights are
//! CC-BY-NC-4.0 and its audio tokenizer is under the Boson Higgs Audio 2 Community License: Prastara marks it
//! non-commercial and private.
//!
//! How it speaks: a Qwen3-0.6B backbone with full (bidirectional) attention reads one sequence: style tokens
//! (`<|denoise|>`, `<|lang_start|>hi<|lang_end|>`, `<|instruct_start|>…<|instruct_end|>`), the text (the reference
//! clip's transcript first when cloning), the reference clip's codes, then the target: T frames of 8 codebooks, all
//! masked. Each audio position's input is the sum of its 8 codebooks' embeddings. Over 32 steps (masked-diffusion
//! style) the model predicts every masked code; the most confident ones (a classifier-free-guided log-probability, a
//! penalty for later codebooks, Gumbel noise on the choice of positions) are fixed, more each step on a shifted
//! schedule, until none is masked. The codes go through the Higgs codec's decoder (higgs_codec.rs) at 24 kHz.

use crate::higgs_codec;
use anyhow::{anyhow, bail, Context, Result};
use candle_core::{DType, Device, Tensor, D};
use candle_nn::VarBuilder;
use std::path::{Path, PathBuf};

pub const RATE: u32 = higgs_codec::RATE;
const C: usize = 8; // codebooks
const V: usize = 1025; // codes per codebook, the last is the mask
const MASK: u32 = 1024;
const HIDDEN: usize = 1024;
const HEADS: usize = 16;
const KV_HEADS: usize = 8;
const HEAD_DIM: usize = 128;
const LAYERS: usize = 28;
const EPS: f64 = 1e-6;
const THETA: f64 = 1_000_000.0;
pub const FRAME_RATE: usize = 25;

/// The generation settings (the reference's defaults).
#[derive(Clone, Debug)]
pub struct Settings {
    pub steps: usize,
    pub guidance: f32,
    pub t_shift: f64,
    pub layer_penalty: f32,
    /// Gumbel noise on which positions are fixed each step (0: deterministic, as the parity tests run)
    pub position_temperature: f32,
    pub seed: u64,
    pub denoise: bool,
    /// seconds of speech in one piece before the text is split
    pub chunk_threshold_s: f64,
    pub chunk_s: f64,
    pub speed: f64,
    pub postprocess: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Settings { steps: 32, guidance: 2.0, t_shift: 0.1, layer_penalty: 5.0, position_temperature: 5.0, seed: 0, denoise: true,
                   chunk_threshold_s: 30.0, chunk_s: 15.0, speed: 1.0, postprocess: true }
    }
}

/// A voice to clone: its codes, what it says, and its loudness.
#[derive(Clone, Debug)]
pub struct Reference {
    pub codes: Vec<Vec<u32>>,
    pub text: String,
    pub rms: Option<f32>,
}

// ------------------------------------------------------------------------------------------------ the text helpers

/// The duration estimator's weight of one character (omnivoice/utils/duration.py): how long it takes to say, relative to
/// a Latin letter.
fn char_weight(c: char) -> f64 {
    let code = c as u32;
    if c.is_ascii_alphabetic() {
        return 1.0;
    }
    if code == 32 {
        return 0.2;
    }
    if code == 0x0640 {
        return 0.0;
    }
    use unicode_categories::UnicodeCategories;
    if c.is_mark() {
        return 0.0;
    }
    if c.is_punctuation() || c.is_symbol() {
        return 0.5;
    }
    if c.is_separator() {
        return 0.2;
    }
    if c.is_number() {
        return 3.5;
    }
    const RANGES: &[(u32, f64)] = &[(0x02AF, 1.0), (0x03FF, 1.0), (0x052F, 1.0), (0x058F, 1.0), (0x05FF, 1.5), (0x077F, 1.5), (0x089F, 1.5),
        (0x08FF, 1.5), (0x0DFF, 1.8), (0x0EFF, 1.5), (0x0FFF, 1.8), (0x109F, 1.8), (0x10FF, 1.0), (0x11FF, 2.5), (0x139F, 3.0),
        (0x17FF, 1.0), (0x18FF, 1.0), (0x19DF, 1.8), (0x19FF, 1.8), (0x1C7F, 1.8), (0x1C8F, 1.0), (0x1CBF, 1.0), (0x1CFF, 1.8),
        (0x1DBF, 1.0), (0x1DFF, 1.0), (0x1EFF, 1.0), (0x30FF, 2.2), (0x312F, 3.0), (0x318F, 2.5), (0x9FFF, 3.0), (0xA4CF, 3.0),
        (0xA7FF, 1.0), (0xA82F, 1.8), (0xA87F, 1.0), (0xA97F, 1.8), (0xA9DF, 1.8), (0xA9FF, 1.8), (0xAA5F, 1.8), (0xAA7F, 1.8),
        (0xAAFF, 1.8), (0xAB2F, 3.0), (0xAB6F, 1.0), (0xABBF, 1.0), (0xABFF, 1.8), (0xD7AF, 2.5), (0xFAFF, 3.0), (0xFDFF, 1.5),
        (0xFE6F, 1.0), (0xFEFF, 1.5), (0xFFEF, 1.0)];
    // Khmer (0x1780-0x17FF) is 1.8 and the ranges between 0x13FF and 0x177F are "default" (1.0); the table above folds
    // the defaults, so Khmer is looked up first
    if (0x1780..=0x17FF).contains(&code) {
        return 1.8;
    }
    if let Some((_, w)) = RANGES.iter().find(|(end, _)| code <= *end) {
        return *w;
    }
    if code > 0x20000 { 3.0 } else { 1.0 }
}

pub fn text_weight(t: &str) -> f64 {
    t.chars().map(char_weight).sum()
}

/// Frames of speech for `text`, from the reference's speaking rate (or the reference's fallback, "Nice to meet you."
/// in 25 frames), boosted below 50 frames as the reference does.
pub fn estimate_frames(text: &str, reference: Option<(&str, usize)>, speed: f64) -> usize {
    let (rt, rn) = match reference {
        Some((t, n)) if !t.is_empty() && n > 0 => (t, n as f64),
        _ => ("Nice to meet you.", 25.0),
    };
    let rw = text_weight(rt);
    if rw == 0.0 {
        return 1;
    }
    let mut est = text_weight(text) / (rw / rn);
    if est < 50.0 {
        est = 50.0 * (est / 50.0).powf(1.0 / 3.0);
    }
    if speed > 0.0 && speed != 1.0 {
        est /= speed;
    }
    (est as usize).max(1)
}

/// The reference's `_combine_text`: the transcript then the text, newlines out, spaces collapsed, none beside CJK.
pub fn combine_text(text: &str, reference: Option<&str>) -> String {
    let full = match reference.filter(|r| !r.trim().is_empty()) {
        Some(r) => format!("{} {}", r.trim(), text.trim()),
        None => text.trim().to_string(),
    };
    let full: String = full.chars().filter(|c| *c != '\r' && *c != '\n').collect();
    let full = full.replace('\u{ff08}', "(").replace('\u{ff09}', ")");
    let mut out = String::new();
    let mut prev_space = false;
    for c in full.chars() {
        let sp = c == ' ' || c == '\t';
        if sp && prev_space {
            continue;
        }
        out.push(if sp { ' ' } else { c });
        prev_space = sp;
    }
    // no spaces next to a CJK character
    let cjk = |c: char| ('\u{4e00}'..='\u{9fff}').contains(&c);
    let v: Vec<char> = out.chars().collect();
    let mut r = String::new();
    for i in 0..v.len() {
        if v[i] == ' ' {
            let mut j = i;
            while j > 0 && v[j - 1] == ' ' { j -= 1; }
            let prev_cjk = j > 0 && cjk(v[j - 1]);
            let mut k = i;
            while k < v.len() && v[k] == ' ' { k += 1; }
            let next_cjk = k < v.len() && cjk(v[k]);
            if prev_cjk || next_cjk {
                continue;
            }
        }
        r.push(v[i]);
    }
    r
}

const END_PUNCT: &[char] = &[';', ':', ',', '.', '!', '?', '…', ')', ']', '}', '"', '\'', '”', '’', '。', '，', '！', '？', '；', '：', '、', '）', '」', '』', '》', '।', '॥'];

/// A full stop added when the transcript ends without punctuation (the reference's `add_punctuation`).
pub fn add_punctuation(t: &str) -> String {
    let t = t.trim();
    match t.chars().last() {
        None => String::new(),
        Some(c) if END_PUNCT.contains(&c) => t.to_string(),
        _ if t.chars().any(|c| ('\u{4e00}'..='\u{9fff}').contains(&c)) => format!("{t}。"),
        _ => format!("{t}."),
    }
}

/// The voice-design tags OmniVoice was trained with, found in a description in words ("a calm elderly man with a low
/// voice and an Indian accent" -> "male, elderly, low pitch, indian accent"). None: nothing it knows.
pub fn instruct_from(description: &str) -> Option<String> {
    let d = format!(" {} ", description.to_lowercase().replace([',', '.', ';', '!', '?', '(', ')'], " "));
    let has = |w: &str| d.contains(&format!(" {w} "));
    let mut tags: Vec<&str> = Vec::new();
    if ["female", "woman", "women", "girl", "lady", "she", "her"].iter().any(|w| has(w)) {
        tags.push("female");
    } else if ["male", "man", "men", "boy", "gentleman", "he", "his"].iter().any(|w| has(w)) {
        tags.push("male");
    }
    if ["child", "kid", "little"].iter().any(|w| has(w)) || has("girl") || has("boy") {
        tags.push("child");
    } else if ["teenager", "teen", "teenage"].iter().any(|w| has(w)) {
        tags.push("teenager");
    } else if ["elderly", "old", "aged", "grandmother", "grandfather", "senior"].iter().any(|w| has(w)) {
        tags.push("elderly");
    } else if d.contains("middle-aged") || d.contains("middle aged") {
        tags.push("middle-aged");
    } else if has("young") {
        tags.push("young adult");
    }
    if d.contains("very low") || d.contains("very deep") {
        tags.push("very low pitch");
    } else if d.contains("very high") {
        tags.push("very high pitch");
    } else if has("low") || has("deep") || d.contains("low-pitched") || d.contains("slightly low") {
        tags.push("low pitch");
    } else if has("high") || d.contains("high-pitched") || has("bright") {
        tags.push("high pitch");
    } else if has("moderate") || d.contains("natural pitch") {
        tags.push("moderate pitch");
    }
    if has("whisper") || has("whispering") || has("whispered") {
        tags.push("whisper");
    }
    for a in ["american", "british", "australian", "chinese", "canadian", "indian", "korean", "portuguese", "russian", "japanese"] {
        if has(a) && (d.contains("accent") || a == "indian" || a == "british" || a == "american") {
            tags.push(match a {
                "american" => "american accent", "british" => "british accent", "australian" => "australian accent",
                "chinese" => "chinese accent", "canadian" => "canadian accent", "indian" => "indian accent", "korean" => "korean accent",
                "portuguese" => "portuguese accent", "russian" => "russian accent", _ => "japanese accent",
            });
            break;
        }
    }
    (!tags.is_empty()).then(|| tags.join(", "))
}

/// The text split at sentence ends into pieces of about `max` characters (the reference's chunking by punctuation).
pub fn chunk_text(text: &str, max: usize) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut cur = String::new();
    for c in text.chars() {
        cur.push(c);
        if matches!(c, '.' | '!' | '?' | '।' | '。' | '！' | '？' | '\n' | ';' | '；') && cur.chars().count() >= max {
            out.push(std::mem::take(&mut cur).trim().to_string());
        }
    }
    if !cur.trim().is_empty() {
        if cur.trim().chars().count() < 3 && !out.is_empty() {
            let last = out.pop().unwrap();
            out.push(format!("{last} {}", cur.trim()));
        } else {
            out.push(cur.trim().to_string());
        }
    }
    out.into_iter().filter(|s| !s.is_empty()).collect()
}

// --------------------------------------------------------------------------------------------------- the backbone

struct Layer {
    ln1: Tensor,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    o: Tensor,
    qn: Tensor,
    kn: Tensor,
    ln2: Tensor,
    gate: Tensor,
    up: Tensor,
    down: Tensor,
}

fn rms(x: &Tensor, w: &Tensor) -> Result<Tensor> {
    let v = x.sqr()?.mean_keepdim(D::Minus1)?;
    Ok(x.broadcast_div(&(v + EPS)?.sqrt()?)?.broadcast_mul(w)?)
}

fn mm(x: &Tensor, w: &Tensor) -> Result<Tensor> {
    Ok(x.matmul(&w.t()?)?)
}

/// x rotated by half (the rotate_half form of RoPE), `x: [heads, L, 128]`.
fn rope(x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
    let h = HEAD_DIM / 2;
    let x1 = x.narrow(D::Minus1, 0, h)?;
    let x2 = x.narrow(D::Minus1, h, h)?;
    let rot = Tensor::cat(&[&x2.neg()?, &x1], D::Minus1)?;
    Ok((x.broadcast_mul(cos)? + rot.broadcast_mul(sin)?)?)
}

pub struct OmniVoice {
    dev: Device,
    tok: tokenizers::Tokenizer,
    embed: Tensor,
    audio_embed: Tensor,
    heads: Tensor,
    norm: Tensor,
    layers: Vec<Layer>,
    codec: higgs_codec::Decoder,
    encoder: Option<higgs_codec::Encoder>,
    codec_path: PathBuf,
    #[allow(dead_code)]
    pub name: String,
}

impl OmniVoice {
    /// The model from its folder (model.safetensors, tokenizer.json, audio_tokenizer/model.safetensors).
    pub fn load(dir: &Path, name: &str, dev: &Device) -> Result<OmniVoice> {
        let tok = tokenizers::Tokenizer::from_file(dir.join("tokenizer.json")).map_err(|e| anyhow!("OmniVoice's tokenizer: {e}"))?;
        let vb = unsafe { VarBuilder::from_mmaped_safetensors(&[dir.join("model.safetensors")], DType::F32, dev)? };
        let g = |n: &str| vb.get_unchecked(n).with_context(|| format!("OmniVoice weight {n}"));
        let mut layers = Vec::with_capacity(LAYERS);
        for i in 0..LAYERS {
            let p = format!("llm.layers.{i}");
            layers.push(Layer { ln1: g(&format!("{p}.input_layernorm.weight"))?, q: g(&format!("{p}.self_attn.q_proj.weight"))?,
                                k: g(&format!("{p}.self_attn.k_proj.weight"))?, v: g(&format!("{p}.self_attn.v_proj.weight"))?,
                                o: g(&format!("{p}.self_attn.o_proj.weight"))?, qn: g(&format!("{p}.self_attn.q_norm.weight"))?,
                                kn: g(&format!("{p}.self_attn.k_norm.weight"))?, ln2: g(&format!("{p}.post_attention_layernorm.weight"))?,
                                gate: g(&format!("{p}.mlp.gate_proj.weight"))?, up: g(&format!("{p}.mlp.up_proj.weight"))?,
                                down: g(&format!("{p}.mlp.down_proj.weight"))? });
        }
        let codec_path = dir.join("audio_tokenizer").join("model.safetensors");
        let cvb = higgs_codec::open(&codec_path, dev)?;
        Ok(OmniVoice { dev: dev.clone(), tok, embed: g("llm.embed_tokens.weight")?, audio_embed: g("audio_embeddings.weight")?,
                       heads: g("audio_heads.weight")?, norm: g("llm.norm.weight")?, layers, codec: higgs_codec::Decoder::load(&cvb)?,
                       encoder: None, codec_path, name: name.to_string() })
    }

    fn encoder(&mut self) -> Result<&higgs_codec::Encoder> {
        if self.encoder.is_none() {
            let cvb = higgs_codec::open(&self.codec_path, &self.dev)?;
            self.encoder = Some(higgs_codec::Encoder::load(&cvb)?);
        }
        Ok(self.encoder.as_ref().unwrap())
    }

    fn ids(&self, text: &str, special: bool) -> Result<Vec<u32>> {
        Ok(self.tok.encode(text, special).map_err(|e| anyhow!("tokenizing: {e}"))?.get_ids().to_vec())
    }

    /// The text's tokens with the non-verbal tags ([laughter], [sigh] …) tokenized on their own.
    fn text_ids(&self, wrapped: &str) -> Result<Vec<u32>> {
        const TAGS: &[&str] = &["laughter", "sigh", "confirmation-en", "question-en", "question-ah", "question-oh", "question-ei",
            "question-yi", "surprise-ah", "surprise-oh", "surprise-wa", "surprise-yo", "dissatisfaction-hnn"];
        let mut out = Vec::new();
        let mut rest = wrapped;
        loop {
            let next = TAGS.iter().filter_map(|t| rest.find(&format!("[{t}]")).map(|i| (i, t.len() + 2))).min_by_key(|x| x.0);
            match next {
                Some((i, n)) => {
                    if i > 0 {
                        out.extend(self.ids(&rest[..i], false)?);
                    }
                    out.extend(self.ids(&rest[i..i + n], false)?);
                    rest = &rest[i + n..];
                }
                None => {
                    if !rest.is_empty() {
                        out.extend(self.ids(rest, false)?);
                    }
                    break;
                }
            }
        }
        Ok(out)
    }

    /// The conditional sequence: `[8][L]` ids and which positions are audio; and where the target starts.
    pub fn prompt(&self, text: &str, frames: usize, reference: Option<&Reference>, lang: Option<&str>, instruct: Option<&str>,
                  denoise: bool) -> Result<(Vec<Vec<u32>>, Vec<bool>)> {
        let mut style = String::new();
        if denoise && reference.is_some() {
            style.push_str("<|denoise|>");
        }
        style.push_str(&format!("<|lang_start|>{}<|lang_end|>", lang.unwrap_or("None")));
        style.push_str(&format!("<|instruct_start|>{}<|instruct_end|>", instruct.unwrap_or("None")));
        let mut text_ids = self.ids(&style, true)?;
        let full = combine_text(text, reference.map(|r| r.text.as_str()));
        text_ids.extend(self.text_ids(&format!("<|text_start|>{full}<|text_end|>"))?);
        let n_text = text_ids.len();
        let n_ref = reference.map(|r| r.codes[0].len()).unwrap_or(0);
        let mut rows = vec![text_ids.clone(); C];
        for (c, row) in rows.iter_mut().enumerate() {
            if let Some(r) = reference {
                row.extend_from_slice(&r.codes[c]);
            }
            row.extend(std::iter::repeat(MASK).take(frames));
        }
        let mut audio = vec![false; n_text];
        audio.extend(std::iter::repeat(true).take(n_ref + frames));
        Ok((rows, audio))
    }

    fn embeds(&self, rows: &[Vec<u32>], audio: &[bool]) -> Result<Tensor> {
        let l = audio.len();
        let text: Vec<u32> = (0..l).map(|i| if audio[i] { 0 } else { rows[0][i] }).collect();
        let te = self.embed.index_select(&Tensor::from_slice(&text, l, &self.dev)?, 0)?;
        let mut ae: Option<Tensor> = None;
        for (c, row) in rows.iter().enumerate() {
            let ids: Vec<u32> = (0..l).map(|i| if audio[i] { row[i] } else { 0 } + (c * V) as u32).collect();
            let e = self.audio_embed.index_select(&Tensor::from_slice(&ids, l, &self.dev)?, 0)?;
            ae = Some(match ae { Some(a) => (a + e)?, None => e });
        }
        let mask: Vec<u8> = audio.iter().map(|a| *a as u8).collect();
        let m = Tensor::from_slice(&mask, (l, 1), &self.dev)?.broadcast_as((l, HIDDEN))?;
        Ok(m.where_cond(&ae.unwrap(), &te)?)
    }

    /// The backbone over `x: [L, 1024]` with full attention; the hidden states of the last `tail` positions.
    fn backbone(&self, x: Tensor, tail: usize) -> Result<Tensor> {
        let l = x.dim(0)?;
        let inv: Vec<f32> = (0..HEAD_DIM / 2).map(|i| 1.0 / THETA.powf(2.0 * i as f64 / HEAD_DIM as f64) as f32).collect();
        let pos: Vec<f32> = (0..l).map(|p| p as f32).collect();
        let freqs = Tensor::from_slice(&pos, (l, 1), &self.dev)?.matmul(&Tensor::from_slice(&inv, (1, HEAD_DIM / 2), &self.dev)?)?;
        let emb = Tensor::cat(&[&freqs, &freqs], D::Minus1)?; // [L, 128]
        let (cos, sin) = (emb.cos()?.unsqueeze(0)?, emb.sin()?.unsqueeze(0)?);
        let scale = 1.0 / (HEAD_DIM as f64).sqrt();
        let mut h = x;
        for ly in &self.layers {
            let x = rms(&h, &ly.ln1)?;
            let q = mm(&x, &ly.q)?.reshape((l, HEADS, HEAD_DIM))?;
            let k = mm(&x, &ly.k)?.reshape((l, KV_HEADS, HEAD_DIM))?;
            let v = mm(&x, &ly.v)?.reshape((l, KV_HEADS, HEAD_DIM))?;
            let q = rope(&rms(&q, &ly.qn)?.transpose(0, 1)?.contiguous()?, &cos, &sin)?; // [16, L, 128]
            let k = rope(&rms(&k, &ly.kn)?.transpose(0, 1)?.contiguous()?, &cos, &sin)?; // [8, L, 128]
            let v = v.transpose(0, 1)?.contiguous()?;
            // grouped-query attention: each pair of query heads reads one key/value head
            let q = q.reshape((KV_HEADS, HEADS / KV_HEADS * l, HEAD_DIM))?;
            let att = (q.matmul(&k.t()?)? * scale)?;
            let att = candle_nn::ops::softmax_last_dim(&att)?;
            let o = att.matmul(&v)?.reshape((HEADS, l, HEAD_DIM))?.transpose(0, 1)?.reshape((l, HEADS * HEAD_DIM))?;
            h = (h + mm(&o, &ly.o)?)?;
            let x = rms(&h, &ly.ln2)?;
            let f = mm(&(candle_nn::ops::silu(&mm(&x, &ly.gate)?)? * mm(&x, &ly.up)?)?, &ly.down)?;
            h = (h + f)?;
        }
        rms(&h.narrow(0, l - tail, tail)?, &self.norm)
    }

    /// Log-probabilities `[8, T, 1025]` of the target frames: the last `t` positions of the sequence.
    pub fn target_log_probs(&self, rows: &[Vec<u32>], audio: &[bool], t: usize) -> Result<Tensor> {
        let h = self.backbone(self.embeds(rows, audio)?, t)?;
        let logits = mm(&h, &self.heads)?.reshape((t, C, V))?.transpose(0, 1)?.contiguous()?; // [8, T, 1025]
        Ok(candle_nn::ops::log_softmax(&logits, D::Minus1)?)
    }

    /// The codes `[8][frames]` for one piece of text (the iterative unmasking).
    pub fn generate_codes(&self, text: &str, frames: usize, reference: Option<&Reference>, lang: Option<&str>, instruct: Option<&str>,
                          s: &Settings, on_step: &mut dyn FnMut(usize, usize)) -> Result<Vec<Vec<u32>>> {
        let (mut cond, cond_audio) = self.prompt(text, frames, reference, lang, instruct, s.denoise)?;
        let lc = cond_audio.len();
        let start = lc - frames;
        // the unconditional sequence is the target alone
        let mut tokens = vec![vec![MASK; frames]; C];
        let ts: Vec<f64> = (0..=s.steps).map(|i| {
            let t = i as f64 / s.steps as f64;
            s.t_shift * t / (1.0 + (s.t_shift - 1.0) * t)
        }).collect();
        let total = frames * C;
        let mut rem = total;
        let mut sched = Vec::with_capacity(s.steps);
        for step in 0..s.steps {
            let n = if step == s.steps - 1 { rem } else { ((total as f64 * (ts[step + 1] - ts[step])).ceil() as usize).min(rem) };
            sched.push(n);
            rem -= n;
        }
        let mut rng = Rng::new(s.seed);
        for (step, &k) in sched.iter().enumerate() {
            on_step(step + 1, s.steps);
            if k == 0 {
                continue;
            }
            let c_lp = self.target_log_probs(&cond, &cond_audio, frames)?;
            let lp = if s.guidance != 0.0 {
                let u_lp = self.target_log_probs(&tokens, &vec![true; frames], frames)?;
                let g = (&c_lp + ((&c_lp - &u_lp)? * s.guidance as f64)?)?;
                candle_nn::ops::log_softmax(&g, D::Minus1)?
            } else {
                c_lp
            };
            // the mask code is never predicted
            let lp = lp.narrow(D::Minus1, 0, V - 1)?;
            let pred = lp.argmax(D::Minus1)?.to_vec2::<u32>()?;
            let conf = lp.max(D::Minus1)?.to_vec2::<f32>()?;
            let mut scores: Vec<(f32, usize, usize)> = Vec::with_capacity(total);
            for c in 0..C {
                for t in 0..frames {
                    if tokens[c][t] != MASK {
                        continue;
                    }
                    let mut sc = conf[c][t] - c as f32 * s.layer_penalty;
                    if s.position_temperature > 0.0 {
                        sc = sc / s.position_temperature + rng.gumbel();
                    }
                    scores.push((sc, c, t));
                }
            }
            // the k best (ties to the earlier flat index, as torch.topk on CPU tends to)
            scores.sort_by(|a, b| b.0.total_cmp(&a.0).then((a.1 * frames + a.2).cmp(&(b.1 * frames + b.2))));
            for &(_, c, t) in scores.iter().take(k) {
                tokens[c][t] = pred[c][t];
                cond[c][start + t] = pred[c][t];
            }
        }
        Ok(tokens)
    }

    /// A reference made from a clip of the voice (any rate; mono): trimmed of silence, made loud enough, cut to whole
    /// frames and encoded.
    pub fn reference(&mut self, pcm: &[f32], rate: u32, text: &str) -> Result<Reference> {
        let mut x = if rate == RATE { pcm.to_vec() } else { higgs_codec::resample_sinc(pcm, rate, RATE) };
        let r = rms_of(&x);
        if r > 0.0 && r < 0.1 {
            let g = 0.1 / r;
            x.iter_mut().for_each(|v| *v *= g);
        }
        let x = remove_silence(&x, RATE, 200, 100, 200);
        if x.is_empty() {
            bail!("the voice's clip is silent");
        }
        let n = x.len() / higgs_codec::HOP * higgs_codec::HOP;
        if n == 0 {
            bail!("the voice's clip is too short (under 40 ms of sound)");
        }
        let dev = self.dev.clone();
        let codes = self.encoder()?.encode(&x[..n], &dev)?;
        Ok(Reference { codes, text: add_punctuation(text), rms: Some(r) })
    }

    pub fn decode(&self, codes: &[Vec<u32>]) -> Result<Vec<f32>> {
        self.codec.decode(codes, &self.dev)
    }

    /// Speech for `text`: split into pieces when long (the first piece then speaks for the rest when no voice was
    /// given, so the voice stays the same), each piece's codes decoded and cross-faded, then the reference's
    /// post-processing (long silences shortened, the loudness of the reference, faded and padded).
    pub fn speak(&mut self, text: &str, reference: Option<Reference>, lang: Option<&str>, instruct: Option<&str>, s: &Settings,
                 on_part: &mut dyn FnMut(usize, usize)) -> Result<Vec<f32>> {
        let text = text.trim();
        if text.is_empty() {
            bail!("no text to speak");
        }
        let rref = reference.as_ref().map(|r| (r.text.as_str(), r.codes[0].len()));
        let frames = estimate_frames(text, rref, s.speed);
        let pieces = if frames as f64 > s.chunk_threshold_s * FRAME_RATE as f64 {
            let per_char = frames as f64 / text.chars().count().max(1) as f64;
            chunk_text(text, ((s.chunk_s * FRAME_RATE as f64) / per_char) as usize)
        } else {
            vec![text.to_string()]
        };
        let total = pieces.len() * s.steps;
        let mut chunks: Vec<Vec<f32>> = Vec::new();
        let mut voice = reference.clone();
        for (i, p) in pieces.iter().enumerate() {
            let rref = voice.as_ref().map(|r| (r.text.as_str(), r.codes[0].len()));
            let f = estimate_frames(p, rref, s.speed);
            let mut ps = s.clone();
            ps.seed = s.seed.wrapping_add(i as u64);
            let codes = self.generate_codes(p, f, voice.as_ref(), lang, if voice.is_some() && reference.is_none() { None } else { instruct },
                                            &ps, &mut |st, _| on_part(i * s.steps + st, total))?;
            if voice.is_none() && pieces.len() > 1 {
                voice = Some(Reference { codes: codes.clone(), text: p.clone(), rms: None });
            }
            chunks.push(self.decode(&codes)?);
        }
        let mut pcm = cross_fade(chunks, RATE);
        if s.postprocess {
            pcm = remove_silence(&pcm, RATE, 500, 100, 100);
        }
        match reference.as_ref().and_then(|r| r.rms) {
            Some(r) if r < 0.1 => pcm.iter_mut().for_each(|v| *v *= r / 0.1),
            Some(_) => {}
            None => {
                let peak = pcm.iter().fold(0f32, |m, v| m.max(v.abs()));
                if peak > 1e-6 {
                    pcm.iter_mut().for_each(|v| *v = *v / peak * 0.5);
                }
            }
        }
        Ok(fade_and_pad(&pcm, RATE, 0.1, 0.1))
    }
}

// ---------------------------------------------------------------------------------------------- audio helpers

pub fn rms_of(x: &[f32]) -> f32 {
    if x.is_empty() { 0.0 } else { (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32).sqrt() }
}

/// Silences (under -50 dBFS over 10 ms steps) longer than `mid_ms` shortened to `mid_ms`, and the edges trimmed to
/// `lead_ms` / `trail_ms` (pydub's split_on_silence and edge trim, which the reference uses).
pub fn remove_silence(x: &[f32], rate: u32, mid_ms: usize, lead_ms: usize, trail_ms: usize) -> Vec<f32> {
    let step = rate as usize / 100;
    if x.len() < step {
        return x.to_vec();
    }
    let thresh = 10f32.powf(-50.0 / 20.0);
    let n = x.len() / step;
    let loud: Vec<bool> = (0..n).map(|i| rms_of(&x[i * step..(i + 1) * step]) > thresh).collect();
    let Some(first) = loud.iter().position(|l| *l) else { return Vec::new() };
    let last = loud.iter().rposition(|l| *l).unwrap();
    let lead = (lead_ms / 10).min(first);
    let trail = (trail_ms / 10).min(n - 1 - last);
    let mid = mid_ms / 10;
    let mut out = Vec::with_capacity(x.len());
    out.extend_from_slice(&x[(first - lead) * step..first * step]);
    let mut i = first;
    while i <= last {
        if loud[i] || mid == 0 {
            out.extend_from_slice(&x[i * step..(i + 1) * step]);
            i += 1;
            continue;
        }
        let j = (i..=last).find(|&j| loud[j]).unwrap_or(last + 1);
        let gap = j - i;
        let keep = if gap > mid { mid } else { gap };
        // keep half the allowed silence after the sound and half before the next
        let a = keep / 2;
        out.extend_from_slice(&x[i * step..(i + a) * step]);
        out.extend_from_slice(&x[(j - (keep - a)) * step..j * step]);
        i = j;
    }
    let end = ((last + 1 + trail) * step).min(x.len());
    out.extend_from_slice(&x[(last + 1) * step..end]);
    out
}

pub fn fade_and_pad(x: &[f32], rate: u32, pad_s: f64, fade_s: f64) -> Vec<f32> {
    if x.is_empty() {
        return Vec::new();
    }
    let mut y = x.to_vec();
    let k = ((fade_s * rate as f64) as usize).min(y.len() / 2);
    if k > 1 {
        for i in 0..k {
            let g = i as f32 / (k - 1) as f32;
            y[i] *= g;
            let n = y.len();
            y[n - 1 - i] *= g;
        }
    }
    let pad = (pad_s * rate as f64) as usize;
    let mut out = vec![0f32; pad];
    out.extend(y);
    out.extend(std::iter::repeat(0f32).take(pad));
    out
}

/// Pieces joined with a 50 ms crossfade.
pub fn cross_fade(chunks: Vec<Vec<f32>>, rate: u32) -> Vec<f32> {
    let f = rate as usize / 20;
    let mut out: Vec<f32> = Vec::new();
    for c in chunks {
        if out.is_empty() {
            out = c;
            continue;
        }
        let k = f.min(out.len()).min(c.len());
        let n = out.len();
        for i in 0..k {
            let g = i as f32 / k as f32;
            out[n - k + i] = out[n - k + i] * (1.0 - g) + c[i] * g;
        }
        out.extend_from_slice(&c[k..]);
    }
    out
}

/// A small seeded generator (SplitMix64) for the Gumbel noise.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng(seed ^ 0x9E37_79B9_7F4A_7C15)
    }
    pub fn next_f32(&mut self) -> f32 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        (z >> 40) as f32 / (1u64 << 24) as f32
    }
    pub fn gumbel(&mut self) -> f32 {
        let u = self.next_f32();
        -(-(u + 1e-10).ln() + 1e-10).ln()
    }
}

/// Where the model's files are: a folder named by `AM2STRATA_OMNIVOICE_DIR`, else `models/omnivoice` beside the media
/// engine's own folder (`$MOLD_HOME/../models/omnivoice`), else `$AM2STRATA_MODELS_DIR/omnivoice`.
pub fn find_dir(media_home: Option<&Path>) -> Option<PathBuf> {
    let mut c: Vec<PathBuf> = Vec::new();
    if let Some(d) = std::env::var_os("AM2STRATA_OMNIVOICE_DIR") {
        c.push(PathBuf::from(d));
    }
    if let Some(h) = media_home {
        c.push(h.join("models").join("omnivoice"));
        if let Some(p) = h.parent() {
            c.push(p.join("models").join("omnivoice"));
        }
    }
    if let Some(m) = std::env::var_os("AM2STRATA_MODELS_DIR") {
        c.push(PathBuf::from(m).join("omnivoice"));
    }
    c.into_iter().find(|d| d.join("model.safetensors").is_file() && d.join("audio_tokenizer/model.safetensors").is_file()
        && d.join("tokenizer.json").is_file())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn durations_follow_the_reference_rule() {
        // the reference's own fallback: "Nice to meet you." is 25 frames
        let w = text_weight("Nice to meet you.");
        assert!((w - (13.0 + 3.0 * 0.2 + 0.5)).abs() < 1e-9, "{w}");
        assert_eq!(estimate_frames("Nice to meet you.", None, 1.0), estimate_frames("Nice to meet you.", Some(("Nice to meet you.", 25)), 1.0));
        // short texts are boosted below 50 frames: 25 -> 50·(0.5)^(1/3) = 39.68
        assert_eq!(estimate_frames("Nice to meet you.", None, 1.0), 39);
        // Hindi: the vowel signs and the virama weigh nothing, the letters 1.8
        assert!((text_weight("नमस्ते") - 1.8 * 4.0).abs() < 1e-9, "{}", text_weight("नमस्ते"));
        assert!(estimate_frames(&"word ".repeat(100), None, 1.0) > estimate_frames(&"word ".repeat(100), None, 2.0));
    }

    #[test]
    fn texts_are_combined_as_the_reference_does() {
        assert_eq!(combine_text("  hello\n world ", Some("Ref text.")), "Ref text. hello world");
        assert_eq!(combine_text("你 好 world", None), "你好world");
        assert_eq!(add_punctuation("namaste"), "namaste.");
        assert_eq!(add_punctuation("नमस्ते।"), "नमस्ते।");
    }

    #[test]
    fn descriptions_become_design_tags() {
        assert_eq!(instruct_from("A calm elderly man with a deep voice and an Indian accent").as_deref(),
                   Some("male, elderly, low pitch, indian accent"));
        assert_eq!(instruct_from("A young woman, bright and fast, whispering").as_deref(), Some("female, young adult, high pitch, whisper"));
        assert_eq!(instruct_from("Something nice"), None);
    }

    #[test]
    fn long_texts_split_at_sentences() {
        let t = "One two three. Four five six! Seven eight nine? Ten.";
        let c = chunk_text(t, 12);
        assert_eq!(c, vec!["One two three.", "Four five six!", "Seven eight nine?", "Ten."]);
    }

    #[test]
    fn silences_are_shortened_and_edges_trimmed() {
        let rate = 1000;
        let mut x = vec![0f32; 1000];
        x.extend((0..500).map(|i| (i as f32 * 0.3).sin() * 0.5));
        x.extend(vec![0f32; 2000]);
        x.extend((0..500).map(|i| (i as f32 * 0.3).sin() * 0.5));
        x.extend(vec![0f32; 1000]);
        let y = remove_silence(&x, rate, 500, 100, 100);
        assert_eq!(y.len(), 100 + 500 + 500 + 500 + 100);
        let f = fade_and_pad(&y, rate, 0.1, 0.1);
        assert_eq!(f.len(), y.len() + 200);
        assert_eq!(f[100], 0.0);
    }

    #[test]
    fn the_gumbel_noise_is_seeded() {
        let a: Vec<f32> = { let mut r = Rng::new(7); (0..5).map(|_| r.gumbel()).collect() };
        let b: Vec<f32> = { let mut r = Rng::new(7); (0..5).map(|_| r.gumbel()).collect() };
        assert_eq!(a, b);
        assert!(a.iter().all(|g| g.is_finite()));
    }
}
