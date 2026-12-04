//! Drishti's picture rows on the Rust engine: a qwen3 and a qwen3moe with the loop (Mula's shape, tiny) take GENI
//! rows in place of tokens. A row equal to a token's embedding gives that token's logits at that position, whatever
//! comes before or after (single tokens or chunks), so a row enters exactly where its pad token stands; another row
//! changes what follows; a text prompt is unchanged.

use super::Model;
use crate::testgguf::{self, Spec};

fn models() -> Vec<(&'static str, Model)> {
    let q = testgguf::tmp("drishti-qwen3-loop", &Spec { loop_: Some((1, 3, 3)), seed: 0x5EED_0D01, ..Spec::tiny_qwen3() });
    let m = testgguf::tmp("drishti-qwen3moe-loop", &Spec { loop_: Some((1, 3, 2)), seed: 0x5EED_0D02, ..Spec::tiny_qwen3moe() });
    vec![("qwen3", Model::load(&q, None).unwrap().0), ("qwen3moe", Model::load(&m, None).unwrap().0)]
}

/// A prompt read as GENI does (main.rs): runs of tokens a chunk at a time, each pad's row by forward_embd.
fn geni(m: &Model, ids: &[u32], pad: u32, rows: &[Vec<f32>]) -> Vec<f32> {
    let mut st = m.new_state();
    let (mut i, mut r, mut logits) = (0, 0, vec![]);
    while i < ids.len() {
        if ids[i] == pad {
            logits = m.forward_embd(&mut st, rows[r].clone());
            r += 1;
            i += 1;
        } else {
            let run = ids[i..].iter().take_while(|&&t| t != pad).count().min(3);
            logits = if run > 1 { m.forward_batch(&mut st, &ids[i..i + run]) } else { m.forward(&mut st, ids[i]) };
            i += run;
        }
    }
    assert_eq!(r, rows.len());
    logits
}

fn plain(m: &Model, ids: &[u32]) -> Vec<f32> {
    let mut st = m.new_state();
    let mut l = vec![];
    for &t in ids {
        l = m.forward(&mut st, t);
    }
    l
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
}

#[test]
fn picture_rows_enter_at_their_positions() {
    for (name, m) in models() {
        assert!(m.takes_rows(), "{name} takes GENI rows");
        assert!(m.passes() > 1, "{name}: the loop is on");
        let pad = 255u32;
        let text: Vec<u32> = vec![1, 17, 42, 99, 7, 7, 130, 64, 3, 200, 11];
        // the pads stand where tokens 3..6 and 9 were; the rows are those tokens' own embeddings
        let mut ids = text.clone();
        let at = [3usize, 4, 5, 9];
        for &p in &at {
            ids[p] = pad;
        }
        let rows: Vec<Vec<f32>> = at.iter().map(|&p| m.embd.row(text[p] as usize)).collect();
        let want = plain(&m, &text);
        let got = geni(&m, &ids, pad, &rows);
        let d = max_diff(&got, &want);
        assert!(d < 1e-4, "{name}: a token's own row gives its logits: {d}");
        // one position later the same rows give other logits: the position is the pad's, not another
        let shifted = vec![1u32, 17, 42, 99, pad, pad, pad, 64, 3, 200, pad];
        let off = geni(&m, &shifted, pad, &rows);
        assert!(max_diff(&off, &want) > 1e-2, "{name}: rows one place later read differently");
        // a different row changes what comes after it
        let mut other = rows.clone();
        other[1].iter_mut().for_each(|v| *v = -*v * 3.0);
        let changed = geni(&m, &ids, pad, &other);
        assert!(max_diff(&changed, &want) > 1e-2, "{name}: the rows are read");
        // a prompt without pads is the plain forward pass (chunks read as tokens do)
        let d = max_diff(&geni(&m, &text, pad, &[]), &want);
        assert!(d < 1e-4, "{name}: text alone is unchanged: {d}");
    }
}
