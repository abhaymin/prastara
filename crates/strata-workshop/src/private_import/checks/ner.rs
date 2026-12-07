//! Named-entity recognition with a Hugging Face `BertForTokenClassification` (e.g. `dslim/bert-base-NER`, CoNLL-2003
//! tags `O`, `B-PER`, `I-PER`, `B-ORG`, ...) on candle, CPU, f32, and the text real-person signal built on it: the
//! person spans it finds, looked up in the public-figure list ([`super::names`]).
//!
//! A span is a run of tokens tagged `B-PER` / `I-PER` (a new `B-PER` starts another; word pieces of a word continue
//! the word's span); its text is cut from the window by the tokenizer's offsets; its confidence is the mean, over
//! its tokens, of the probability of the token's PER tag.

use anyhow::{anyhow, bail, Result};
use candle_core::{Device, Tensor};
use serde_json::Value;

use super::ops::{self, Tensors};

struct Layer {
    q: (Tensor, Tensor),
    k: (Tensor, Tensor),
    v: (Tensor, Tensor),
    o: (Tensor, Tensor),
    ln1: (Tensor, Tensor),
    inter: (Tensor, Tensor),
    out: (Tensor, Tensor),
    ln2: (Tensor, Tensor),
}

/// BERT with a per-token classifier.
pub struct BertTokens {
    word: Tensor,
    pos: Tensor,
    token_type: Option<Tensor>,
    ln: (Tensor, Tensor),
    layers: Vec<Layer>,
    classifier: (Tensor, Tensor),
    heads: usize,
    eps: f64,
    act: String,
    pub max_len: usize,
    pub labels: Vec<String>,
}

impl BertTokens {
    pub fn new(cfg: &Value, t: &Tensors) -> Result<BertTokens> {
        let arch = cfg["architectures"][0].as_str().unwrap_or("");
        if arch != "BertForTokenClassification" {
            bail!("{arch:?}: the NER model is a BertForTokenClassification");
        }
        let n = |k: &str| cfg[k].as_u64().map(|x| x as usize).ok_or_else(|| anyhow!("config.json has no {k}"));
        let layers = (0..n("num_hidden_layers")?).map(|i| {
            let l = |k: &str| format!("bert.encoder.layer.{i}.{k}");
            Ok(Layer {
                q: t.wb(&l("attention.self.query"))?, k: t.wb(&l("attention.self.key"))?, v: t.wb(&l("attention.self.value"))?,
                o: t.wb(&l("attention.output.dense"))?, ln1: t.wb(&l("attention.output.LayerNorm"))?,
                inter: t.wb(&l("intermediate.dense"))?, out: t.wb(&l("output.dense"))?, ln2: t.wb(&l("output.LayerNorm"))?,
            })
        }).collect::<Result<Vec<_>>>()?;
        let classifier = t.wb("classifier")?;
        let labels = super::super::nets::labels(cfg, classifier.0.dim(0)?);
        Ok(BertTokens {
            word: t.get("bert.embeddings.word_embeddings.weight")?, pos: t.get("bert.embeddings.position_embeddings.weight")?,
            token_type: if t.has("bert.embeddings.token_type_embeddings.weight") { Some(t.get("bert.embeddings.token_type_embeddings.weight")?.narrow(0, 0, 1)?) } else { None },
            ln: t.wb("bert.embeddings.LayerNorm")?, layers, classifier, heads: n("num_attention_heads")?,
            eps: cfg["layer_norm_eps"].as_f64().unwrap_or(1e-12), act: cfg["hidden_act"].as_str().unwrap_or("gelu").to_string(),
            max_len: n("max_position_embeddings")?, labels,
        })
    }

    /// Per token, the probability of each label (softmax), for one window of ids with the special tokens.
    pub fn probs(&self, ids: &[u32]) -> Result<Vec<Vec<f32>>> {
        let n = ids.len();
        if n == 0 || n > self.max_len {
            bail!("{n} tokens: a window is 1 to {}", self.max_len);
        }
        let dev = Device::Cpu;
        let mut x = (self.word.index_select(&Tensor::from_vec(ids.to_vec(), n, &dev)?, 0)? + self.pos.narrow(0, 0, n)?)?;
        if let Some(tt) = &self.token_type {
            x = x.broadcast_add(tt)?;
        }
        let mut x = ops::layer_norm(&x.unsqueeze(0)?, &self.ln, self.eps)?;
        for l in &self.layers {
            let q = ops::split_heads(&ops::linear_wb(&x, &l.q)?, self.heads)?;
            let k = ops::split_heads(&ops::linear_wb(&x, &l.k)?, self.heads)?;
            let v = ops::split_heads(&ops::linear_wb(&x, &l.v)?, self.heads)?;
            let d = q.dim(3)?;
            let a = ops::merge_heads(&ops::attend(&q, &k, &v, 1.0 / (d as f64).sqrt(), None)?)?;
            let a = ops::layer_norm(&(ops::linear_wb(&a, &l.o)? + &x)?, &l.ln1, self.eps)?;
            let f = ops::linear_wb(&ops::act(&ops::linear_wb(&a, &l.inter)?, &self.act)?, &l.out)?;
            x = ops::layer_norm(&(f + a)?, &l.ln2, self.eps)?;
        }
        let logits = ops::linear_wb(&x, &self.classifier)?.squeeze(0)?;
        let p = candle_nn::ops::softmax_last_dim(&logits)?;
        let v: Vec<Vec<f32>> = p.to_vec2()?;
        if v.iter().flatten().any(|x| !x.is_finite()) {
            bail!("the NER scores are not numbers");
        }
        Ok(v)
    }
}

/// A person span: its text in the window and its confidence.
#[derive(Debug, Clone, PartialEq)]
pub struct Span {
    pub text: String,
    pub confidence: f32,
}

/// The person spans of one window: `probs` per token, `offsets` the tokens' byte ranges in `text` ((0, 0) for the
/// special tokens), `words` each token's word (None for the special tokens).
pub fn person_spans(text: &str, labels: &[String], probs: &[Vec<f32>], offsets: &[(usize, usize)], words: &[Option<u32>]) -> Vec<Span> {
    let lab = |n: &str| labels.iter().position(|l| l == n);
    let (b, i) = (lab("B-PER"), lab("I-PER"));
    let mut out = vec![];
    // (start byte, end byte, sum of confidences, tokens, word of the last token)
    let mut cur: Option<(usize, usize, f32, usize, Option<u32>)> = None;
    let close = |c: Option<(usize, usize, f32, usize, Option<u32>)>, out: &mut Vec<Span>| {
        if let Some((s, e, sum, k, _)) = c {
            if let Some(t) = text.get(s..e) {
                out.push(Span { text: t.to_string(), confidence: sum / k as f32 });
            }
        }
    };
    for (t, p) in probs.iter().enumerate() {
        let w = words.get(t).cloned().flatten();
        let arg = p.iter().cloned().enumerate().fold((0, f32::NEG_INFINITY), |a, (j, x)| if x > a.1 { (j, x) } else { a }).0;
        let (o0, o1) = offsets.get(t).cloned().unwrap_or((0, 0));
        let is_b = Some(arg) == b;
        let is_i = Some(arg) == i;
        let same_word = cur.as_ref().is_some_and(|c| c.4.is_some() && c.4 == w);
        if w.is_none() {
            close(cur.take(), &mut out);
            continue;
        }
        if same_word {
            // a word piece continues its word's span whatever it is tagged
            if let Some(c) = cur.as_mut() {
                c.1 = c.1.max(o1);
                let pp = [b, i].iter().flatten().map(|j| p[*j]).fold(0.0, f32::max);
                c.2 += pp;
                c.3 += 1;
            }
            continue;
        }
        if is_b || (is_i && cur.is_none()) {
            close(cur.take(), &mut out);
            cur = Some((o0, o1, p[arg], 1, w));
        } else if is_i {
            if let Some(c) = cur.as_mut() {
                c.1 = c.1.max(o1);
                c.2 += p[arg];
                c.3 += 1;
                c.4 = w;
            }
        } else {
            close(cur.take(), &mut out);
        }
    }
    close(cur.take(), &mut out);
    out
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    fn labs() -> Vec<String> {
        ["O", "B-PER", "I-PER", "B-ORG"].iter().map(|s| s.to_string()).collect()
    }

    fn one(j: usize, p: f32) -> Vec<f32> {
        let mut v = vec![(1.0 - p) / 3.0; 4];
        v[j] = p;
        v
    }

    #[test]
    fn person_spans_join_tags_and_word_pieces() {
        // "[CLS] met Ada Love ##lace and Bob at Acme [SEP]"
        let text = "met Ada Lovelace and Bob at Acme";
        let offs = [(0, 0), (0, 3), (4, 7), (8, 12), (12, 16), (17, 20), (21, 24), (25, 27), (28, 32), (0, 0)];
        let words = [None, Some(0), Some(1), Some(2), Some(2), Some(3), Some(4), Some(5), Some(6), None];
        let probs = vec![one(0, 0.9), one(0, 0.9), one(1, 0.9), one(2, 0.8), one(0, 0.6), one(0, 0.9), one(1, 0.7), one(0, 0.9), one(3, 0.9), one(0, 0.9)];
        let s = person_spans(text, &labs(), &probs, &offs, &words);
        assert_eq!(s.iter().map(|x| x.text.as_str()).collect::<Vec<_>>(), ["Ada Lovelace", "Bob"]);
        assert!((s[1].confidence - 0.7).abs() < 1e-6);
        // two B-PER in a row are two people; an I-PER after nothing starts one
        let probs = vec![one(0, 0.9), one(0, 0.9), one(1, 0.9), one(1, 0.8), one(2, 0.9), one(0, 0.9), one(2, 0.7), one(0, 0.9), one(0, 0.9), one(0, 0.9)];
        let s = person_spans(text, &labs(), &probs, &offs, &words);
        assert_eq!(s.iter().map(|x| x.text.as_str()).collect::<Vec<_>>(), ["Ada", "Lovelace", "Bob"]);
    }
}
