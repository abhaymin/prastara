//! qwen4exp's picture rows (GENI) on a real model, CPU only: `AM2_QWEN4_GGUF=<first shard> [AM2_QWEN4_PACK=<dir>]
//! cargo test -- --ignored qwen4exp_rows`. There is no synthetic qwen4exp (hyper-connections, PLE, QSA) to test on.
//!
//! - a row equal to the pad token's embedding at identity positions is that token, bit for bit (the row enters where
//!   the token's embedding would, and the PLE hashes the cell as ple.image_token_id = the pad);
//! - a picture's cells in one chunk equal row by row, under M-RoPE positions;
//! - the M-RoPE positions change the logits (they reach the attention);
//! - AM2_SVE_OUT=<dir>: writes sve-1x1.bin (the pad's embedding row) and sve-2x2.bin for the engine's GENI smoke test.

use super::{Model, State};
use crate::mrope;

fn model() -> Option<Model> {
    let first = std::env::var("AM2_QWEN4_GGUF").ok()?;
    let pk = std::env::var("AM2_QWEN4_PACK").ok().map(|d| crate::pack::Pack::open(std::path::Path::new(&d)).unwrap());
    Some(Model::load(std::path::Path::new(&first), pk.as_ref()).unwrap().0)
}

fn bits(l: &[f32]) -> Vec<u32> {
    l.iter().map(|v| v.to_bits()).collect()
}

fn sve(nx: usize, ny: usize, rows: &[Vec<f32>]) -> Vec<u8> {
    let mut b = Vec::new();
    for v in [mrope::SVE1 as i32, (nx * ny) as i32, nx as i32, ny as i32, rows[0].len() as i32] {
        b.extend_from_slice(&v.to_le_bytes());
    }
    rows.iter().flatten().for_each(|v| b.extend_from_slice(&v.to_le_bytes()));
    b
}

#[test]
#[ignore]
fn qwen4exp_rows() {
    let Some(m) = model() else {
        eprintln!("AM2_QWEN4_GGUF is not set: skipped");
        return;
    };
    assert_eq!(m.arch, "qwen4exp");
    assert!(m.takes_rows());
    let pad = m.image_token().expect("ple.image_token_id");
    let row = m.embd.row(pad as usize);
    let text = [9707u32, 11, 1879, 0];
    let after = 358u32;

    // 1. the pad's embedding row at identity positions is the pad token
    let mut a = m.new_state();
    m.forward_batch(&mut a, &text);
    let la1 = m.forward(&mut a, pad);
    let la2 = m.forward(&mut a, after);
    let mut b = m.new_state();
    m.forward_batch(&mut b, &text);
    let lb1 = m.forward_embd(&mut b, row.clone());
    let lb2 = m.forward(&mut b, after);
    assert_eq!(bits(&la1), bits(&lb1), "the row's logits");
    assert_eq!(bits(&la2), bits(&lb2), "the next token's logits");
    eprintln!("row == token: bit-identical ({} logits)", la2.len());

    // 2. a 2x2 picture under M-RoPE: one chunk equals row by row; 3. the positions matter
    let ids: Vec<u32> = text.iter().copied().chain([pad; 4]).chain([after]).collect();
    let mp = mrope::positions(&ids, pad, &[(2, 2)]).unwrap();
    assert_eq!(mp.cells[4..8], [[4, 4, 4], [4, 4, 5], [4, 5, 4], [4, 5, 5]]);
    let rows: Vec<Vec<f32>> = (0..4).map(|k| m.embd.row([pad, 1879, 11, 0][k] as usize)).collect();
    let run = |st: &mut State, chunk: bool| -> Vec<f32> {
        m.forward_batch(st, &text);
        if chunk {
            m.forward_embd_batch(st, rows.clone());
        } else {
            rows.iter().for_each(|r| { m.forward_embd(st, r.clone()); });
        }
        m.forward(st, after)
    };
    let mut c = m.new_state();
    c.mrope = Some(mp.clone());
    let lc = run(&mut c, true);
    let mut d = m.new_state();
    d.mrope = Some(mp.clone());
    let ld = run(&mut d, false);
    assert_eq!(bits(&lc), bits(&ld), "a picture's chunk equals row by row");
    assert!(lc.iter().all(|v| v.is_finite()));
    // the decode after it continues at p = 4 + max(2, 2) = 6 for cell 8
    assert_eq!(mp.at(9), [7; 3]);
    let mut e = m.new_state();
    let le = run(&mut e, true);
    let diff = lc.iter().zip(&le).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
    assert!(diff > 0.0, "M-RoPE positions change the logits");
    let best = |l: &[f32]| l.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
    eprintln!("2x2 picture: chunk == rows bit-identical; M-RoPE vs identity max |dlogit| = {diff:.4} (argmax {} vs {})", best(&lc), best(&le));

    if let Ok(dir) = std::env::var("AM2_SVE_OUT") {
        let dir = std::path::Path::new(&dir);
        std::fs::write(dir.join("sve-1x1.bin"), sve(1, 1, &[row])).unwrap();
        std::fs::write(dir.join("sve-2x2.bin"), sve(2, 2, &rows)).unwrap();
        eprintln!("wrote {}/sve-1x1.bin and sve-2x2.bin", dir.display());
    }
}
