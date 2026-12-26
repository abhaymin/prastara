//! CLIP (Hugging Face `CLIPModel`, e.g. `openai/clip-vit-large-patch14`) on candle, CPU, f32: the vision tower
//! (a pre-norm ViT with a class token, `pre_layrnorm`, `post_layernorm` on the class token, `visual_projection`) and
//! the text tower (a causal pre-norm transformer over CLIP's BPE tokens from `tokenizer.json`, pooled at the end
//! token, `text_projection`). Both give unit-length embeddings, compared by cosine.
//!
//! [`ClipNames`] is the image real-person signal: the image's embedding against "a photo of {name}" for every name of
//! the public-figure list, and against a set of generic prompts ("a photo of a person", ...). It reports `named`:
//! the probability, under CLIP's own logit scale, that the image matches the best name rather than the best generic
//! prompt (`sigmoid(scale · (best name − best generic))`), and `margin`, that cosine difference itself. The names'
//! text embeddings are computed once and cached beside the model, keyed by the model's and the list's SHA-256.

use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use anyhow::{anyhow, bail, Context, Result};
use candle_core::{Device, Tensor, D};
use serde_json::Value;
use sha2::{Digest, Sha256};

use super::names::NameList;
use super::ops::{self, Tensors};

fn n_of(c: &Value, k: &str) -> Result<usize> {
    c[k].as_u64().map(|x| x as usize).ok_or_else(|| anyhow!("config.json has no {k}"))
}

/// One pre-norm transformer block's weights (CLIP's `encoder.layers.<i>`).
struct Block {
    ln1: (Tensor, Tensor),
    q: (Tensor, Tensor),
    k: (Tensor, Tensor),
    v: (Tensor, Tensor),
    o: (Tensor, Tensor),
    ln2: (Tensor, Tensor),
    fc1: (Tensor, Tensor),
    fc2: (Tensor, Tensor),
}

impl Block {
    fn of(t: &Tensors, p: &str) -> Result<Block> {
        Ok(Block {
            ln1: t.wb(&format!("{p}.layer_norm1"))?, q: t.wb(&format!("{p}.self_attn.q_proj"))?, k: t.wb(&format!("{p}.self_attn.k_proj"))?,
            v: t.wb(&format!("{p}.self_attn.v_proj"))?, o: t.wb(&format!("{p}.self_attn.out_proj"))?, ln2: t.wb(&format!("{p}.layer_norm2"))?,
            fc1: t.wb(&format!("{p}.mlp.fc1"))?, fc2: t.wb(&format!("{p}.mlp.fc2"))?,
        })
    }

    fn forward(&self, x: &Tensor, heads: usize, eps: f64, act: &str, mask: Option<&Tensor>) -> Result<Tensor> {
        let h = ops::layer_norm(x, &self.ln1, eps)?;
        let q = ops::split_heads(&ops::linear_wb(&h, &self.q)?, heads)?;
        let k = ops::split_heads(&ops::linear_wb(&h, &self.k)?, heads)?;
        let v = ops::split_heads(&ops::linear_wb(&h, &self.v)?, heads)?;
        let d = q.dim(3)?;
        let a = ops::merge_heads(&ops::attend(&q, &k, &v, 1.0 / (d as f64).sqrt(), mask)?)?;
        let x = (x + ops::linear_wb(&a, &self.o)?)?;
        let h = ops::layer_norm(&x, &self.ln2, eps)?;
        let f = ops::linear_wb(&ops::act(&ops::linear_wb(&h, &self.fc1)?, act)?, &self.fc2)?;
        Ok((x + f)?)
    }
}

/// Unit-length rows.
fn normalize_rows(x: &Tensor) -> Result<Tensor> {
    let n = x.sqr()?.sum_keepdim(D::Minus1)?.sqrt()?;
    Ok(x.broadcast_div(&n)?)
}

// ------------------------------------------------------------------------------------------------- vision

pub struct ClipVision {
    patch_w: Tensor,
    class: Tensor,
    pos: Tensor,
    pre: (Tensor, Tensor),
    post: (Tensor, Tensor),
    proj: Tensor,
    blocks: Vec<Block>,
    heads: usize,
    eps: f64,
    act: String,
    hidden: usize,
    patch: usize,
    pub image_size: usize,
    pub mean: [f32; 3],
    pub std: [f32; 3],
}

impl ClipVision {
    pub fn new(cfg: &Value, pre: &Value, t: &Tensors) -> Result<ClipVision> {
        let v = &cfg["vision_config"];
        let hidden = n_of(v, "hidden_size")?;
        let patch = n_of(v, "patch_size")?;
        let image_size = n_of(v, "image_size")?;
        if patch == 0 || image_size % patch != 0 {
            bail!("an image of {image_size} is not a whole number of {patch}-pixel patches");
        }
        let layers = n_of(v, "num_hidden_layers")?;
        let p = "vision_model";
        let trio = |k: &str, d: [f32; 3]| -> [f32; 3] {
            match pre[k].as_array() {
                Some(a) if a.len() == 3 => [0, 1, 2].map(|i| a[i].as_f64().map(|x| x as f32).unwrap_or(d[i])),
                _ => d,
            }
        };
        let blocks = (0..layers).map(|i| Block::of(t, &format!("{p}.encoder.layers.{i}"))).collect::<Result<Vec<_>>>()?;
        Ok(ClipVision {
            patch_w: t.get(&format!("{p}.embeddings.patch_embedding.weight"))?.reshape((hidden, 3 * patch * patch))?,
            class: t.get(&format!("{p}.embeddings.class_embedding"))?.reshape((1, 1, hidden))?,
            pos: t.get(&format!("{p}.embeddings.position_embedding.weight"))?,
            pre: t.wb(&format!("{p}.pre_layrnorm"))?,
            post: t.wb(&format!("{p}.post_layernorm"))?,
            proj: t.get("visual_projection.weight")?,
            blocks, heads: n_of(v, "num_attention_heads")?, eps: v["layer_norm_eps"].as_f64().unwrap_or(1e-5),
            act: v["hidden_act"].as_str().unwrap_or("quick_gelu").to_string(), hidden, patch, image_size,
            mean: trio("image_mean", [0.48145466, 0.4578275, 0.40821073]), std: trio("image_std", [0.26862954, 0.26130258, 0.27577711]),
        })
    }

    /// CLIP's preprocessing: the shorter side resized to the model's size (bicubic), the centre cropped square,
    /// scaled to 0..1 and normalised; channel-first `[3, s, s]`.
    pub fn pixels(&self, img: &image::RgbImage) -> Result<Vec<f32>> {
        let s = self.image_size as u32;
        let (w, h) = img.dimensions();
        if w == 0 || h == 0 {
            bail!("an empty image");
        }
        let (nw, nh) = if w <= h { (s, ((h as f64) * s as f64 / w as f64).round().max(s as f64) as u32) }
                       else { (((w as f64) * s as f64 / h as f64).round().max(s as f64) as u32, s) };
        let r = image::imageops::resize(img, nw, nh, image::imageops::FilterType::CatmullRom);
        let (x0, y0) = ((nw - s) / 2, (nh - s) / 2);
        let n = self.image_size;
        let mut out = vec![0f32; 3 * n * n];
        for y in 0..n {
            for x in 0..n {
                let p = r.get_pixel(x0 + x as u32, y0 + y as u32);
                for c in 0..3 {
                    out[c * n * n + y * n + x] = (p[c] as f32 / 255.0 - self.mean[c]) / self.std[c];
                }
            }
        }
        Ok(out)
    }

    /// The unit-length embedding of preprocessed pixels (`[3, s, s]`, as [`ClipVision::pixels`] gives).
    pub fn embed_pixels(&self, px: &[f32]) -> Result<Vec<f32>> {
        let (s, p) = (self.image_size, self.patch);
        if px.len() != 3 * s * s {
            bail!("{} values are not a {s}x{s} RGB image", px.len());
        }
        let side = s / p;
        let n = side * side;
        let mut rows = vec![0f32; n * 3 * p * p];
        for py in 0..side {
            for pxi in 0..side {
                let base = (py * side + pxi) * 3 * p * p;
                for c in 0..3 {
                    for y in 0..p {
                        for x in 0..p {
                            rows[base + c * p * p + y * p + x] = px[c * s * s + (py * p + y) * s + pxi * p + x];
                        }
                    }
                }
            }
        }
        let patches = Tensor::from_vec(rows, (1, n, 3 * p * p), &Device::Cpu)?;
        let x = ops::linear(&patches, &self.patch_w, None)?;
        let x = Tensor::cat(&[&self.class, &x], 1)?;
        if self.pos.dim(0)? != n + 1 {
            bail!("the position embeddings are for {} patches, the image gives {n}", self.pos.dim(0)? - 1);
        }
        let mut x = ops::layer_norm(&x.broadcast_add(&self.pos.unsqueeze(0)?)?, &self.pre, self.eps)?;
        for b in &self.blocks {
            x = b.forward(&x, self.heads, self.eps, &self.act, None)?;
        }
        let cls = ops::layer_norm(&x.narrow(1, 0, 1)?.reshape((1, self.hidden))?, &self.post, self.eps)?;
        let e = normalize_rows(&ops::linear(&cls, &self.proj, None)?)?;
        let v: Vec<f32> = e.flatten_all()?.to_vec1()?;
        if v.iter().any(|x| !x.is_finite()) {
            bail!("the image embedding is not a number");
        }
        Ok(v)
    }

    pub fn embed(&self, img: &image::RgbImage) -> Result<Vec<f32>> {
        self.embed_pixels(&self.pixels(img)?)
    }
}

// ------------------------------------------------------------------------------------------------- text

pub struct ClipText {
    tok: tokenizers::Tokenizer,
    embed: Tensor,
    pos: Tensor,
    blocks: Vec<Block>,
    final_ln: (Tensor, Tensor),
    proj: Tensor,
    heads: usize,
    eps: f64,
    act: String,
    max_len: usize,
}

impl ClipText {
    pub fn new(cfg: &Value, t: &Tensors, tok: tokenizers::Tokenizer) -> Result<ClipText> {
        let c = &cfg["text_config"];
        let p = "text_model";
        let layers = n_of(c, "num_hidden_layers")?;
        let blocks = (0..layers).map(|i| Block::of(t, &format!("{p}.encoder.layers.{i}"))).collect::<Result<Vec<_>>>()?;
        Ok(ClipText {
            tok, embed: t.get(&format!("{p}.embeddings.token_embedding.weight"))?, pos: t.get(&format!("{p}.embeddings.position_embedding.weight"))?,
            blocks, final_ln: t.wb(&format!("{p}.final_layer_norm"))?, proj: t.get("text_projection.weight")?,
            heads: n_of(c, "num_attention_heads")?, eps: c["layer_norm_eps"].as_f64().unwrap_or(1e-5),
            act: c["hidden_act"].as_str().unwrap_or("quick_gelu").to_string(), max_len: n_of(c, "max_position_embeddings")?,
        })
    }

    /// The token ids of a prompt, with the start and end tokens, cut to the model's 77 (the end token kept last).
    pub fn ids(&self, text: &str) -> Result<Vec<u32>> {
        let enc = self.tok.encode(text, true).map_err(|e| anyhow!("tokenizing: {e}"))?;
        let mut ids = enc.get_ids().to_vec();
        if ids.len() < 2 {
            bail!("the tokenizer gave no start and end tokens");
        }
        if ids.len() > self.max_len {
            let end = *ids.last().unwrap();
            ids.truncate(self.max_len - 1);
            ids.push(end);
        }
        Ok(ids)
    }

    /// Unit-length embeddings of a batch of token id lists (pooled at each list's last token, the end token).
    pub fn embed_ids(&self, batch: &[Vec<u32>]) -> Result<Vec<Vec<f32>>> {
        if batch.is_empty() {
            return Ok(vec![]);
        }
        let l = batch.iter().map(|b| b.len()).max().unwrap_or(0);
        if l == 0 || l > self.max_len {
            bail!("a prompt of {l} tokens (1 to {})", self.max_len);
        }
        let b = batch.len();
        // padded after the end token: the causal mask keeps the padding from every position that is read
        let flat: Vec<u32> = batch.iter().flat_map(|r| r.iter().cloned().chain(std::iter::repeat(*r.last().unwrap()).take(l - r.len()))).collect();
        let ids = Tensor::from_vec(flat, b * l, &Device::Cpu)?;
        let x = self.embed.index_select(&ids, 0)?.reshape((b, l, ()))?;
        let mut x = x.broadcast_add(&self.pos.narrow(0, 0, l)?.unsqueeze(0)?)?;
        let mask = ops::causal_mask(l)?;
        for blk in &self.blocks {
            x = blk.forward(&x, self.heads, self.eps, &self.act, Some(&mask))?;
        }
        let x = ops::layer_norm(&x, &self.final_ln, self.eps)?;
        let mut rows = vec![];
        for (i, r) in batch.iter().enumerate() {
            rows.push(x.get(i)?.get(r.len() - 1)?.unsqueeze(0)?);
        }
        let pooled = Tensor::cat(&rows, 0)?;
        let e = normalize_rows(&ops::linear(&pooled, &self.proj, None)?)?;
        let v: Vec<Vec<f32>> = e.to_vec2()?;
        if v.iter().flatten().any(|x| !x.is_finite()) {
            bail!("a text embedding is not a number");
        }
        Ok(v)
    }

    pub fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        let ids = texts.iter().map(|t| self.ids(t)).collect::<Result<Vec<_>>>()?;
        self.embed_ids(&ids)
    }
}

/// CLIP's `logit_scale`, exponentiated (100 for the released models).
pub fn logit_scale(t: &Tensors) -> Result<f32> {
    let s: Vec<f32> = t.get("logit_scale")?.flatten_all()?.to_vec1()?;
    let v = s.first().map(|x| x.exp()).filter(|x| x.is_finite() && *x > 0.0).ok_or_else(|| anyhow!("logit_scale is not a number"))?;
    Ok(v.min(100.0))
}

// ------------------------------------------------------------------------------------------------- the name signal

/// The prompts that describe a person without naming one (and a few that describe no person at all): the image
/// must match a name better than all of these for `named` to rise past one half.
pub const GENERIC_PROMPTS: [&str; 12] = [
    "a photo of a person", "a photo of a man", "a photo of a woman", "a photo of a face", "a close-up photo of a person's face",
    "a photo of an unknown person", "a photo of a stranger", "a portrait photo of a person", "a photo of people",
    "a photo", "a photo of an object", "a drawing of a person",
];

pub const TEMPLATE: &str = "a photo of {}";

/// The SHA-256 of a file, hex.
pub fn sha256_file(p: &Path) -> Result<String> {
    let mut f = std::fs::File::open(p).with_context(|| format!("{}", p.display()))?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(hex(&h.finalize()))
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

/// The names' text embeddings, `[n, d]`, cached in `<clip dir>/cache/names-<key>.f32`.
pub struct NameEmbeddings {
    pub key: String,
    pub n: usize,
    pub d: usize,
    pub data: Vec<f32>,
}

const MAGIC: &[u8; 8] = b"PRCLIPN1";

impl NameEmbeddings {
    /// The cache key: the model's weights, the list file, the template and the sitelink floor.
    pub fn key(model_sha: &str, list_sha: &str, min_sitelinks: u32) -> String {
        let mut h = Sha256::new();
        h.update(format!("clip-names v1\n{model_sha}\n{list_sha}\n{TEMPLATE}\n{min_sitelinks}\n").as_bytes());
        hex(&h.finalize())[..32].to_string()
    }

    pub fn path(dir: &Path, key: &str) -> PathBuf {
        dir.join("cache").join(format!("names-{key}.f32"))
    }

    pub fn read(p: &Path, key: &str) -> Result<NameEmbeddings> {
        let b = std::fs::read(p).with_context(|| format!("{}", p.display()))?;
        if b.len() < 48 || &b[..8] != MAGIC {
            bail!("{}: not a name-embedding cache", p.display());
        }
        let n = u32::from_le_bytes(b[8..12].try_into()?) as usize;
        let d = u32::from_le_bytes(b[12..16].try_into()?) as usize;
        if &b[16..48] != format!("{key:<32}").as_bytes() {
            bail!("{}: made for another model or list", p.display());
        }
        if b.len() != 48 + 4 * n * d {
            bail!("{}: {} bytes for {n} x {d}", p.display(), b.len());
        }
        let data: Vec<f32> = b[48..].chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        if data.iter().any(|x| !x.is_finite()) {
            bail!("{}: a value that is not a number", p.display());
        }
        Ok(NameEmbeddings { key: key.to_string(), n, d, data })
    }

    pub fn write(&self, p: &Path) -> Result<()> {
        #[cfg(unix)]
        use std::os::unix::fs::PermissionsExt;
        if let Some(d) = p.parent() {
            std::fs::create_dir_all(d)?;
            #[cfg(unix)]
            std::fs::set_permissions(d, std::fs::Permissions::from_mode(0o700))?;
        }
        let tmp = p.with_extension("part");
        {
            let mut f = std::fs::File::create(&tmp)?;
            f.write_all(MAGIC)?;
            f.write_all(&(self.n as u32).to_le_bytes())?;
            f.write_all(&(self.d as u32).to_le_bytes())?;
            let k = format!("{:<32}", self.key);
            if k.len() != 32 {
                bail!("a cache key of {} bytes", k.len());
            }
            f.write_all(k.as_bytes())?;
            let mut buf = Vec::with_capacity(self.data.len() * 4);
            for x in &self.data {
                buf.extend_from_slice(&x.to_le_bytes());
            }
            f.write_all(&buf)?;
            f.sync_all()?;
        }
        #[cfg(unix)]
        std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(0o600))?;
        std::fs::rename(&tmp, p)?;
        Ok(())
    }

    /// Embed every prompt (in batches; `progress(done, total)`).
    pub fn compute(text: &ClipText, prompts: &[String], key: &str, batch: usize, progress: &mut dyn FnMut(usize, usize)) -> Result<NameEmbeddings> {
        let mut data = vec![];
        let mut d = 0;
        for (i, chunk) in prompts.chunks(batch.max(1)).enumerate() {
            for e in text.embed(chunk)? {
                d = e.len();
                data.extend(e);
            }
            progress(((i + 1) * batch).min(prompts.len()), prompts.len());
        }
        Ok(NameEmbeddings { key: key.to_string(), n: prompts.len(), d, data })
    }
}

/// The prompts for a list: one per person with an English label at or past the sitelink floor, in list order.
pub fn prompts_for(list: &NameList, min_sitelinks: u32) -> (Vec<String>, Vec<usize>) {
    let mut out = vec![];
    let mut who = vec![];
    for (i, p) in list.people.iter().enumerate() {
        if p.sitelinks >= min_sitelinks && !p.en.is_empty() {
            out.push(TEMPLATE.replace("{}", &p.en));
            who.push(i);
        }
    }
    (out, who)
}

/// The image real-person signal: see the module documentation.
pub struct ClipNames {
    pub vision: ClipVision,
    names: Tensor,
    generic: Tensor,
    scale: f32,
}

impl ClipNames {
    pub fn new(vision: ClipVision, names: &NameEmbeddings, generic: Vec<Vec<f32>>, scale: f32) -> Result<ClipNames> {
        if names.n == 0 || generic.is_empty() {
            bail!("no names or no generic prompts to compare with");
        }
        let d = generic[0].len();
        if names.d != d {
            bail!("the cached name embeddings are {}-wide, the model's are {d}", names.d);
        }
        let g: Vec<f32> = generic.into_iter().flatten().collect();
        let gn = g.len() / d;
        Ok(ClipNames {
            vision, names: Tensor::from_vec(names.data.clone(), (names.n, d), &Device::Cpu)?,
            generic: Tensor::from_vec(g, (gn, d), &Device::Cpu)?, scale,
        })
    }

    /// `(best name index, best name cosine, best generic cosine)` of an image embedding.
    pub fn compare(&self, e: &[f32]) -> Result<(usize, f32, f32)> {
        let v = Tensor::from_vec(e.to_vec(), (e.len(), 1), &Device::Cpu)?;
        let s: Vec<f32> = self.names.matmul(&v)?.flatten_all()?.to_vec1()?;
        let g: Vec<f32> = self.generic.matmul(&v)?.flatten_all()?.to_vec1()?;
        let (bi, bs) = s.iter().cloned().enumerate().fold((0, f32::NEG_INFINITY), |a, (i, x)| if x > a.1 { (i, x) } else { a });
        let gs = g.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        if !bs.is_finite() || !gs.is_finite() {
            bail!("the similarities are not numbers");
        }
        Ok((bi, bs, gs))
    }

    /// `[("named", p), ("margin", best name − best generic)]`.
    pub fn scores(&self, e: &[f32]) -> Result<Vec<(String, f32)>> {
        let (_, bs, gs) = self.compare(e)?;
        let m = bs - gs;
        let p = 1.0 / (1.0 + (-self.scale * m).exp());
        Ok(vec![("named".into(), p), ("margin".into(), m)])
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use serde_json::json;
    use std::collections::HashMap;

    /// A tiny CLIP: vision hidden 8 (4 px patches of an 8 px image, one block), text hidden 8 (one block, 12 tokens,
    /// 8 positions), projections to 4.
    pub fn tiny() -> HashMap<String, Tensor> {
        let mut m = HashMap::new();
        let mut put = |k: &str, s: &[usize]| { let seed = m.len() as u32 + 3; m.insert(k.to_string(), crate::private_import::nets::tests::t(s, seed)); };
        let block = |put: &mut dyn FnMut(&str, &[usize]), p: &str| {
            for k in ["layer_norm1", "layer_norm2"] {
                put(&format!("{p}.{k}.weight"), &[8]);
                put(&format!("{p}.{k}.bias"), &[8]);
            }
            for k in ["q_proj", "k_proj", "v_proj", "out_proj"] {
                put(&format!("{p}.self_attn.{k}.weight"), &[8, 8]);
                put(&format!("{p}.self_attn.{k}.bias"), &[8]);
            }
            put(&format!("{p}.mlp.fc1.weight"), &[16, 8]);
            put(&format!("{p}.mlp.fc1.bias"), &[16]);
            put(&format!("{p}.mlp.fc2.weight"), &[8, 16]);
            put(&format!("{p}.mlp.fc2.bias"), &[8]);
        };
        put("vision_model.embeddings.patch_embedding.weight", &[8, 3, 4, 4]);
        put("vision_model.embeddings.class_embedding", &[8]);
        put("vision_model.embeddings.position_embedding.weight", &[5, 8]);
        for k in ["pre_layrnorm", "post_layernorm"] {
            put(&format!("vision_model.{k}.weight"), &[8]);
            put(&format!("vision_model.{k}.bias"), &[8]);
        }
        block(&mut put, "vision_model.encoder.layers.0");
        put("visual_projection.weight", &[4, 8]);
        put("text_model.embeddings.token_embedding.weight", &[12, 8]);
        put("text_model.embeddings.position_embedding.weight", &[8, 8]);
        block(&mut put, "text_model.encoder.layers.0");
        put("text_model.final_layer_norm.weight", &[8]);
        put("text_model.final_layer_norm.bias", &[8]);
        put("text_projection.weight", &[4, 8]);
        m.insert("logit_scale".into(), Tensor::new(&[4.6052f32], &Device::Cpu).unwrap());
        m
    }

    pub fn tiny_config() -> Value {
        json!({"architectures": ["CLIPModel"], "model_type": "clip",
               "vision_config": {"hidden_size": 8, "patch_size": 4, "image_size": 8, "num_hidden_layers": 1, "num_attention_heads": 2, "hidden_act": "quick_gelu"},
               "text_config": {"hidden_size": 8, "num_hidden_layers": 1, "num_attention_heads": 2, "max_position_embeddings": 8, "hidden_act": "quick_gelu", "eos_token_id": 2}})
    }

    /// A word-level stand-in for CLIP's tokenizer: lower case, words, the start (1) and end (2) tokens around them.
    pub fn tiny_tokenizer() -> Value {
        let vocab = json!({"<pad>": 0, "<start>": 1, "<end>": 2, "<unk>": 3, "a": 4, "photo": 5, "of": 6, "person": 7, "ada": 8, "bob": 9, "cyd": 10, "face": 11});
        json!({"version": "1.0", "truncation": {"direction": "Right", "max_length": 4, "strategy": "LongestFirst", "stride": 0}, "padding": null, "added_tokens": [],
               "normalizer": {"type": "Lowercase"}, "pre_tokenizer": {"type": "Whitespace"},
               "post_processor": {"type": "TemplateProcessing", "single": [{"SpecialToken": {"id": "<start>", "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}}, {"SpecialToken": {"id": "<end>", "type_id": 0}}],
                                  "pair": [{"Sequence": {"id": "A", "type_id": 0}}],
                                  "special_tokens": {"<start>": {"id": "<start>", "ids": [1], "tokens": ["<start>"]}, "<end>": {"id": "<end>", "ids": [2], "tokens": ["<end>"]}}},
               "decoder": null, "model": {"type": "WordLevel", "vocab": vocab, "unk_token": "<unk>"}})
    }

    #[test]
    fn a_tiny_clip_embeds_images_and_texts_on_the_unit_sphere() {
        let t = Tensors::from_map(tiny());
        let cfg = tiny_config();
        let v = ClipVision::new(&cfg, &Value::Null, &t).unwrap();
        let e = v.embed(&image::RgbImage::from_pixel(20, 10, image::Rgb([200, 30, 30]))).unwrap();
        assert_eq!(e.len(), 4);
        assert!((e.iter().map(|x| x * x).sum::<f32>() - 1.0).abs() < 1e-4);
        assert_ne!(v.embed(&image::RgbImage::from_pixel(8, 8, image::Rgb([0, 0, 255]))).unwrap(), e);
        let dir = std::env::temp_dir().join(format!("pi-clip-tok-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("tokenizer.json"), tiny_tokenizer().to_string()).unwrap();
        let tok = super::super::load_tokenizer(&dir).unwrap();
        let text = ClipText::new(&cfg, &t, tok).unwrap();
        // the tokenizer's own truncation (4) is switched off; the model's 8 positions cut, the end token kept
        assert_eq!(text.ids("a photo of ada").unwrap(), vec![1, 4, 5, 6, 8, 2]);
        assert_eq!(text.ids("a a a a a a a a a").unwrap(), vec![1, 4, 4, 4, 4, 4, 4, 2]);
        // a batch with padding gives what each prompt gives alone (the causal mask keeps the padding out)
        let both = text.embed(&["a photo of ada".into(), "a face".into()]).unwrap();
        assert_eq!(both[1], text.embed(&["a face".into()]).unwrap()[0]);
        assert!((both[0].iter().map(|x| x * x).sum::<f32>() - 1.0).abs() < 1e-4);
        assert!((logit_scale(&t).unwrap() - 100.0).abs() < 0.01);
        // the name signal: an image embedding equal to a name's scores named ≈ 1
        let names = NameEmbeddings { key: "k".into(), n: 2, d: 4, data: both.iter().flatten().cloned().collect() };
        let generic = text.embed(&["a photo of a person".into()]).unwrap();
        let c = ClipNames::new(v, &names, generic, 100.0).unwrap();
        let (i, s, _) = c.compare(&both[0]).unwrap();
        assert_eq!(i, 0);
        assert!((s - 1.0).abs() < 1e-4);
        let sc = c.scores(&both[0]).unwrap();
        assert_eq!(sc[0].0, "named");
        assert!(sc[1].1 > 0.0 || sc[0].1 <= 0.5);
        // the cache round-trips and refuses a short file
        let p = NameEmbeddings::path(&dir, "k");
        names.write(&p).unwrap();
        assert_eq!(NameEmbeddings::read(&p, "k").unwrap().data, names.data);
        assert!(NameEmbeddings::read(&p, "other").is_err(), "a cache under another key is refused");
        std::fs::write(&p, b"PRCLIPN1xxxx").unwrap();
        assert!(NameEmbeddings::read(&p, "k").is_err());
        assert_ne!(NameEmbeddings::key("m", "l", 30), NameEmbeddings::key("m", "l2", 30));
        std::fs::remove_dir_all(&dir).ok();
    }
}
