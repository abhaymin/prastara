//! DeBERTa (v1, Hugging Face `DebertaForSequenceClassification`, as `KoalaAI/Text-Moderation` is) on candle, CPU,
//! f32. Disentangled attention: the content-to-content scores `q kᵀ`, plus content-to-position `q · P_k[i − j]`
//! (`c2p`) and position-to-content `k_j · P_q[i − j]` (`p2c`), the relative-position embeddings shared by every layer
//! (`encoder.rel_embeddings`, `2 · max_relative_positions` rows), `q` scaled by `1 / sqrt(d · (1 + #position
//! terms))`. The query, key and value come from one `in_proj` whose rows are grouped per head (q, k, v of head 0,
//! then of head 1, ...), with `q_bias` and `v_bias` added after. Post-norm blocks; the first token's state through
//! `pooler.dense` and the pooler's activation, then the classifier.
//!
//! One window of token ids, no padding (so no attention mask). DeBERTa v2/v3 (log-bucketed positions, a shared
//! attention key, `norm_rel_ebd`) is not implemented and is refused by name.

use anyhow::{anyhow, bail, Result};
use candle_core::{DType, Device, Tensor};
use serde_json::Value;

use super::ops::{self, Tensors};

struct Layer {
    in_proj: Tensor,
    q_bias: Tensor,
    v_bias: Tensor,
    pos_proj: Option<Tensor>,
    pos_q_proj: Option<(Tensor, Tensor)>,
    out: (Tensor, Tensor),
    ln1: (Tensor, Tensor),
    inter: (Tensor, Tensor),
    out2: (Tensor, Tensor),
    ln2: (Tensor, Tensor),
}

pub struct DebertaNet {
    word: Tensor,
    abs_pos: Option<Tensor>,
    ln: (Tensor, Tensor),
    layers: Vec<Layer>,
    rel: Option<Tensor>,
    max_rel: usize,
    c2p: bool,
    p2c: bool,
    pooler: (Tensor, Tensor),
    classifier: (Tensor, Tensor),
    heads: usize,
    eps: f64,
    act: String,
    pool_act: String,
    pub max_len: usize,
    pub labels: Vec<String>,
}

impl DebertaNet {
    pub fn new(cfg: &Value, t: &Tensors) -> Result<DebertaNet> {
        let arch = cfg["architectures"][0].as_str().unwrap_or("");
        if arch != "DebertaForSequenceClassification" || cfg["model_type"].as_str().is_some_and(|m| m != "deberta") {
            bail!("{arch:?} (model_type {}): only DeBERTa v1 DebertaForSequenceClassification is implemented", cfg["model_type"]);
        }
        if cfg["talking_head"].as_bool() == Some(true) {
            bail!("talking-head attention is not implemented");
        }
        let n = |k: &str| cfg[k].as_u64().map(|x| x as usize).ok_or_else(|| anyhow!("config.json has no {k}"));
        let layers_n = n("num_hidden_layers")?;
        let max_pos = n("max_position_embeddings")?;
        let relative = cfg["relative_attention"].as_bool().unwrap_or(false);
        let types: Vec<String> = match &cfg["pos_att_type"] {
            Value::Array(a) => a.iter().filter_map(|x| x.as_str()).map(|s| s.to_ascii_lowercase()).collect(),
            Value::String(s) => s.split('|').map(|x| x.trim().to_ascii_lowercase()).collect(),
            _ => vec![],
        };
        let (c2p, p2c) = (relative && types.iter().any(|x| x == "c2p"), relative && types.iter().any(|x| x == "p2c"));
        let mr = cfg["max_relative_positions"].as_i64().unwrap_or(-1);
        let max_rel = if mr < 1 { max_pos } else { mr as usize };
        let p = "deberta";
        let layers = (0..layers_n).map(|i| {
            let l = |k: &str| format!("{p}.encoder.layer.{i}.{k}");
            Ok(Layer {
                in_proj: t.get(&l("attention.self.in_proj.weight"))?, q_bias: t.get(&l("attention.self.q_bias"))?, v_bias: t.get(&l("attention.self.v_bias"))?,
                pos_proj: if c2p { Some(t.get(&l("attention.self.pos_proj.weight"))?) } else { None },
                pos_q_proj: if p2c { Some(t.wb(&l("attention.self.pos_q_proj"))?) } else { None },
                out: t.wb(&l("attention.output.dense"))?, ln1: t.wb(&l("attention.output.LayerNorm"))?,
                inter: t.wb(&l("intermediate.dense"))?, out2: t.wb(&l("output.dense"))?, ln2: t.wb(&l("output.LayerNorm"))?,
            })
        }).collect::<Result<Vec<_>>>()?;
        let classifier = t.wb("classifier")?;
        let n_labels = classifier.0.dim(0)?;
        let position_biased = cfg["position_biased_input"].as_bool().unwrap_or(true);
        if cfg["type_vocab_size"].as_u64().unwrap_or(0) > 0 && t.has(&format!("{p}.embeddings.token_type_embeddings.weight")) {
            bail!("token type embeddings are not implemented");
        }
        if cfg["embedding_size"].as_u64().is_some_and(|e| Some(e) != cfg["hidden_size"].as_u64()) {
            bail!("an embedding size apart from the hidden size is not implemented");
        }
        Ok(DebertaNet {
            word: t.get(&format!("{p}.embeddings.word_embeddings.weight"))?,
            abs_pos: if position_biased { Some(t.get(&format!("{p}.embeddings.position_embeddings.weight"))?) } else { None },
            ln: t.wb(&format!("{p}.embeddings.LayerNorm"))?, layers,
            rel: if relative { Some(t.get(&format!("{p}.encoder.rel_embeddings.weight"))?) } else { None },
            max_rel, c2p, p2c, pooler: t.wb("pooler.dense")?, classifier, heads: n("num_attention_heads")?,
            eps: cfg["layer_norm_eps"].as_f64().unwrap_or(1e-7), act: cfg["hidden_act"].as_str().unwrap_or("gelu").to_string(),
            pool_act: cfg["pooler_hidden_act"].as_str().unwrap_or("gelu").to_string(), max_len: max_pos,
            labels: super::super::nets::labels(cfg, n_labels),
        })
    }

    /// `[1, heads, n, n]` of `clamp(sign · (a − b) + span, 0, 2 span − 1)`: with sign 1 the relative-embedding row
    /// query `a` reads against key `b` (c2p); with sign −1 the row key `a` reads, gathered before the transpose (p2c).
    fn rel_index(n: usize, span: usize, heads: usize, sign: i64) -> Result<Tensor> {
        let v: Vec<u32> = (0..n * n).map(|x| {
            let (a, b) = ((x / n) as i64, (x % n) as i64);
            (sign * (a - b) + span as i64).clamp(0, 2 * span as i64 - 1) as u32
        }).collect();
        Ok(Tensor::from_vec(v, (1, 1, n, n), &Device::Cpu)?.broadcast_as((1, heads, n, n))?.contiguous()?)
    }

    /// The label logits of one window of token ids (with the special tokens; at most `max_len`).
    pub fn logits(&self, ids: &[u32]) -> Result<Vec<f32>> {
        let n = ids.len();
        if n == 0 || n > self.max_len {
            bail!("{n} tokens: a window is 1 to {}", self.max_len);
        }
        let dev = Device::Cpu;
        let mut x = self.word.index_select(&Tensor::from_vec(ids.to_vec(), n, &dev)?, 0)?;
        if let Some(p) = &self.abs_pos {
            x = (x + p.narrow(0, 0, n)?)?;
        }
        let mut x = ops::layer_norm(&x.unsqueeze(0)?, &self.ln, self.eps)?;
        let hsz = x.dim(2)?;
        let (heads, d) = (self.heads, hsz / self.heads);
        let sf = 1 + self.c2p as usize + self.p2c as usize;
        let scale = ((d * sf) as f64).sqrt();
        let span = n.min(self.max_rel);
        let rel = match &self.rel { Some(r) => Some(r.narrow(0, self.max_rel - span, 2 * span)?.unsqueeze(0)?), None => None };
        let idx = if rel.is_some() { Some((Self::rel_index(n, span, heads, 1)?, Self::rel_index(n, span, heads, -1)?)) } else { None };
        for l in &self.layers {
            let qkv = ops::linear(&x, &l.in_proj, None)?.reshape((1, n, heads, 3 * d))?.transpose(1, 2)?.contiguous()?;
            let bias = |b: &Tensor| -> Result<Tensor> { Ok(b.reshape((1, heads, 1, d))?) };
            let q = qkv.narrow(3, 0, d)?.broadcast_add(&bias(&l.q_bias)?)?;
            let k = qkv.narrow(3, d, d)?.contiguous()?;
            let v = qkv.narrow(3, 2 * d, d)?.broadcast_add(&bias(&l.v_bias)?)?.contiguous()?;
            let q = (q / scale)?.contiguous()?;
            let mut s = q.matmul(&k.t()?)?;
            if let (Some(rel), Some((c2p_idx, p2c_idx))) = (&rel, &idx) {
                if let Some(pp) = &l.pos_proj {
                    let pk = ops::split_heads(&ops::linear(rel, pp, None)?, heads)?;
                    let full = q.matmul(&pk.t()?)?.contiguous()?;
                    s = (s + full.gather(c2p_idx, 3)?)?;
                }
                if let Some(pq) = &l.pos_q_proj {
                    let pqh = (ops::split_heads(&ops::linear_wb(rel, pq)?, heads)? / scale)?;
                    let full = k.matmul(&pqh.t()?)?.contiguous()?;
                    // full[j, r]: key j against position row r; the pair (i, j) reads row i − j + span
                    s = (s + full.gather(p2c_idx, 3)?.transpose(2, 3)?)?;
                }
            }
            let p = candle_nn::ops::softmax_last_dim(&s)?;
            let ctx = ops::merge_heads(&p.matmul(&v)?)?;
            let a = ops::layer_norm(&(ops::linear_wb(&ctx, &l.out)? + &x)?, &l.ln1, self.eps)?;
            let f = ops::linear_wb(&ops::act(&ops::linear_wb(&a, &l.inter)?, &self.act)?, &l.out2)?;
            x = ops::layer_norm(&(f + a)?, &l.ln2, self.eps)?;
        }
        let first = x.narrow(1, 0, 1)?;
        let pooled = ops::act(&ops::linear_wb(&first, &self.pooler)?, &self.pool_act)?;
        let logits = ops::linear_wb(&pooled, &self.classifier)?;
        Ok(logits.to_dtype(DType::F32)?.flatten_all()?.to_vec1()?)
    }

    /// Softmax scores per label.
    pub fn classify(&self, ids: &[u32]) -> Result<Vec<(String, f32)>> {
        let p = ops::softmax(&self.logits(ids)?)?;
        if p.len() != self.labels.len() {
            bail!("{} scores for {} labels", p.len(), self.labels.len());
        }
        Ok(self.labels.iter().cloned().zip(p).collect())
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use serde_json::json;
    use std::collections::HashMap;

    pub fn tiny_config(labels: &[&str]) -> Value {
        let id2label: serde_json::Map<String, Value> = labels.iter().enumerate().map(|(i, l)| (i.to_string(), json!(l))).collect();
        json!({"architectures": ["DebertaForSequenceClassification"], "model_type": "deberta", "hidden_size": 8, "num_hidden_layers": 1,
               "num_attention_heads": 2, "intermediate_size": 16, "max_position_embeddings": 16, "relative_attention": true,
               "pos_att_type": ["c2p", "p2c"], "position_biased_input": false, "type_vocab_size": 0, "vocab_size": 12, "id2label": id2label,
               "layer_norm_eps": 1e-7, "hidden_act": "gelu", "pooler_hidden_act": "gelu"})
    }

    pub fn tiny(labels: usize) -> HashMap<String, Tensor> {
        let (h, f, v) = (8, 16, 12);
        let mut m = HashMap::new();
        let mut put = |k: &str, s: &[usize]| { let seed = m.len() as u32; m.insert(k.to_string(), crate::private_import::nets::tests::t(s, seed)); };
        put("deberta.embeddings.word_embeddings.weight", &[v, h]);
        put("deberta.embeddings.LayerNorm.weight", &[h]);
        put("deberta.embeddings.LayerNorm.bias", &[h]);
        put("deberta.encoder.rel_embeddings.weight", &[32, h]);
        let l = "deberta.encoder.layer.0";
        put(&format!("{l}.attention.self.in_proj.weight"), &[3 * h, h]);
        put(&format!("{l}.attention.self.q_bias"), &[h]);
        put(&format!("{l}.attention.self.v_bias"), &[h]);
        put(&format!("{l}.attention.self.pos_proj.weight"), &[h, h]);
        put(&format!("{l}.attention.self.pos_q_proj.weight"), &[h, h]);
        put(&format!("{l}.attention.self.pos_q_proj.bias"), &[h]);
        for k in ["attention.output.dense", "output.dense", "intermediate.dense"] {
            let (o, i) = match k { "intermediate.dense" => (f, h), "output.dense" => (h, f), _ => (h, h) };
            put(&format!("{l}.{k}.weight"), &[o, i]);
            put(&format!("{l}.{k}.bias"), &[o]);
        }
        for k in ["attention.output.LayerNorm", "output.LayerNorm"] {
            put(&format!("{l}.{k}.weight"), &[h]);
            put(&format!("{l}.{k}.bias"), &[h]);
        }
        put("pooler.dense.weight", &[h, h]);
        put("pooler.dense.bias", &[h]);
        put("classifier.weight", &[labels, h]);
        put("classifier.bias", &[labels]);
        m
    }

    /// The disentangled scores written out by hand, pair by pair, for one head: what the gathers must give.
    #[test]
    fn the_relative_terms_read_the_rows_the_paper_says() {
        let (n, span) = (3usize, 3usize);
        let rows = |sign: i64| -> Vec<Vec<u32>> { DebertaNet::rel_index(n, span, 1, sign).unwrap().squeeze(0).unwrap().squeeze(0).unwrap().to_vec2().unwrap() };
        let c2p_ix = rows(1);
        for i in 0..n {
            for j in 0..n {
                assert_eq!(c2p_ix[i][j] as i64, i as i64 - j as i64 + span as i64);
            }
        }
        // c2p[i][j] = q_i · Pk[i − j + span], p2c[i][j] = k_j · Pq[i − j + span]: the gathers (and p2c's transpose) on numbers
        let full = Tensor::from_vec((0..(n * 2 * span) as u32).map(|x| x as f32).collect::<Vec<_>>(), (1, 1, n, 2 * span), &Device::Cpu).unwrap();
        let g = |sign: i64| full.gather(&DebertaNet::rel_index(n, span, 1, sign).unwrap(), 3).unwrap();
        let c2p: Vec<Vec<f32>> = g(1).squeeze(0).unwrap().squeeze(0).unwrap().to_vec2().unwrap();
        let p2c: Vec<Vec<f32>> = g(-1).transpose(2, 3).unwrap().squeeze(0).unwrap().squeeze(0).unwrap().to_vec2().unwrap();
        for i in 0..n {
            for j in 0..n {
                assert_eq!(c2p[i][j], (i * 2 * span) as f32 + (i + span - j) as f32);
                // row j of `full` (key j), column i − j + span
                assert_eq!(p2c[i][j], (j * 2 * span) as f32 + (i + span - j) as f32);
            }
        }
    }

    #[test]
    fn a_tiny_deberta_scores_a_window_and_refuses_other_versions() {
        let t = Tensors::from_map(tiny(3));
        let net = DebertaNet::new(&tiny_config(&["OK", "S", "S3"]), &t).unwrap();
        let s = net.classify(&[1, 5, 6, 7, 2]).unwrap();
        assert_eq!(s.len(), 3);
        assert!((s.iter().map(|x| x.1).sum::<f32>() - 1.0).abs() < 1e-4);
        assert_ne!(net.classify(&[1, 7, 6, 5, 2]).unwrap(), s, "the order of the words matters (relative positions)");
        assert!(net.classify(&[1; 17]).is_err());
        let mut v2 = tiny_config(&["a", "b", "c"]);
        v2["model_type"] = json!("deberta-v2");
        v2["architectures"] = json!(["DebertaV2ForSequenceClassification"]);
        assert!(DebertaNet::new(&v2, &t).is_err());
    }
}
