//! qwen4exp's pictures (GENI): the strata-vision embeddings file and the multimodal rotary positions, as the Strata C++
//! engine builds them (src/program/generate.cpp, the vision path; include/strata/kernels/mrope.hpp).
//!
//! The file is one or more records in prompt order: int32 LE `{'SVE1', n, nx, ny, n_embd}` then n x n_embd f32, with
//! n == nx * ny (the merged grid). Each record's rows go to its run of `<|image_pad|>` cells. Text cells rotate at
//! (p, p, p), p += 1; image cell j of a grid nx x ny starting at p rotates at (t, h, w) = (p, p + j / nx, p + j % nx),
//! and the text after it continues at p + max(nx, ny). The KV cache still stores by cell index: only RoPE reads these.

/// 'SVE1' little-endian.
pub const SVE1: u32 = 0x3145_5653;

/// One picture of an embeddings file.
#[derive(Debug, Clone, PartialEq)]
pub struct Sve {
    pub nx: usize,
    pub ny: usize,
    /// nx * ny rows, n_embd wide each
    pub rows: Vec<f32>,
}

/// The records of a strata-vision embeddings file, each `n_embd` wide (the model's).
pub fn parse_sve1(bytes: &[u8], n_embd: usize) -> Result<Vec<Sve>, String> {
    let bad = || format!("bad embeddings file (expected strata-vision records of width {n_embd})");
    let i32_at = |o: usize| i32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]]);
    let mut out = Vec::new();
    let mut o = 0usize;
    while o < bytes.len() {
        if bytes.len() - o < 20 {
            return Err(bad());
        }
        let h: Vec<i32> = (0..5).map(|k| i32_at(o + 4 * k)).collect();
        if h[0] as u32 != SVE1 || h[1] < 1 || h[2] < 1 || h[3] < 1 || h[2] as i64 * h[3] as i64 != h[1] as i64 || h[4] as usize != n_embd {
            return Err(bad());
        }
        o += 20;
        let cnt = h[1] as usize * n_embd;
        if bytes.len() - o < cnt * 4 {
            return Err("short embeddings file".into());
        }
        let rows = bytes[o..o + cnt * 4].chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        o += cnt * 4;
        out.push(Sve { nx: h[2] as usize, ny: h[3] as usize, rows });
    }
    if out.is_empty() {
        return Err(bad());
    }
    Ok(out)
}

/// The rotary positions of a request's cells: `cells[c]` for the prompt, and for any cell past it (generated tokens)
/// `after + (c - cells.len())` on all three axes.
#[derive(Debug, Clone, PartialEq)]
pub struct MPos {
    pub cells: Vec<[usize; 3]>,
    pub after: usize,
}

impl MPos {
    /// (t, h, w) of cell `c`.
    pub fn at(&self, c: usize) -> [usize; 3] {
        match self.cells.get(c) {
            Some(p) => *p,
            None => [self.after + (c - self.cells.len()); 3],
        }
    }
}

/// (t, h, w) of cell `c` under an optional table: the identity without one (text-only requests).
pub fn pos_of(m: &Option<MPos>, c: usize) -> [usize; 3] {
    match m {
        Some(t) => t.at(c),
        None => [c; 3],
    }
}

/// The positions of a prompt whose `pad` cells take the pictures `grids` ((nx, ny) each, n = nx * ny rows) in order,
/// with the Strata engine's errors.
pub fn positions(ids: &[u32], pad: u32, grids: &[(usize, usize)]) -> Result<MPos, String> {
    let mut cells = Vec::with_capacity(ids.len());
    let (mut p, mut i, mut k) = (0usize, 0usize, 0usize);
    while i < ids.len() {
        if ids[i] != pad {
            cells.push([p; 3]);
            p += 1;
            i += 1;
            continue;
        }
        let Some(&(nx, ny)) = grids.get(k) else { return Err("the prompt has more images than the embeddings file".into()) };
        k += 1;
        let n = nx * ny;
        if i + n > ids.len() || ids[i..i + n].iter().any(|&t| t != pad) {
            return Err(format!("image {k} has {n} rows but fewer <|image_pad|> tokens"));
        }
        for j in 0..n {
            cells.push([p, p + j / nx, p + j % nx]);
        }
        i += n;
        p += nx.max(ny);
    }
    if k != grids.len() {
        return Err("the embeddings file has more images than the prompt".into());
    }
    if ids.last() == Some(&pad) {
        return Err("the prompt cannot end in an image".into());
    }
    Ok(MPos { cells, after: p })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record(nx: usize, ny: usize, d: usize, base: f32) -> Vec<u8> {
        let mut b = Vec::new();
        for v in [SVE1 as i32, (nx * ny) as i32, nx as i32, ny as i32, d as i32] {
            b.extend_from_slice(&v.to_le_bytes());
        }
        for r in 0..nx * ny * d {
            b.extend_from_slice(&(base + r as f32).to_le_bytes());
        }
        b
    }

    #[test]
    fn sve1_records_in_order() {
        let mut b = record(2, 3, 4, 0.0);
        b.extend(record(1, 1, 4, 100.0));
        let v = parse_sve1(&b, 4).unwrap();
        assert_eq!(v.len(), 2);
        assert_eq!((v[0].nx, v[0].ny, v[0].rows.len()), (2, 3, 24));
        assert_eq!(v[0].rows[23], 23.0);
        assert_eq!((v[1].nx, v[1].ny, v[1].rows.clone()), (1, 1, vec![100.0, 101.0, 102.0, 103.0]));
    }

    #[test]
    fn sve1_rejects_bad_files() {
        let good = record(2, 2, 4, 0.0);
        assert!(parse_sve1(&good, 8).unwrap_err().contains("width 8"));
        assert!(parse_sve1(&good[..good.len() - 4], 4).unwrap_err().contains("short"));
        assert!(parse_sve1(&good[..12], 4).is_err());
        assert!(parse_sve1(&[], 4).is_err());
        let mut b = good.clone();
        b[0] = b'X';
        assert!(parse_sve1(&b, 4).is_err());
        // n != nx * ny
        let mut b = good.clone();
        b[4..8].copy_from_slice(&5i32.to_le_bytes());
        assert!(parse_sve1(&b, 4).is_err());
        // raw f32 rows (Inkling's) are not records
        assert!(parse_sve1(&vec![0u8; 64], 4).is_err());
    }

    #[test]
    fn positions_text_only_is_identity() {
        let m = positions(&[5, 6, 7], 9, &[]).unwrap();
        assert_eq!(m.cells, vec![[0; 3], [1; 3], [2; 3]]);
        assert_eq!(m.after, 3);
        assert_eq!(m.at(5), [5; 3]);
        assert_eq!(pos_of(&None, 7), [7; 3]);
    }

    #[test]
    fn positions_with_images() {
        const P: u32 = 248056;
        // text, a 3x2 image, text, a 1x2 image, text
        let ids = [1, 2, P, P, P, P, P, P, 3, P, P, 4];
        let m = positions(&ids, P, &[(3, 2), (1, 2)]).unwrap();
        assert_eq!(&m.cells[..2], &[[0; 3], [1; 3]]);
        // image at p = 2: (p, p + j / nx, p + j % nx)
        assert_eq!(&m.cells[2..8], &[[2, 2, 2], [2, 2, 3], [2, 2, 4], [2, 3, 2], [2, 3, 3], [2, 3, 4]]);
        // p += max(3, 2)
        assert_eq!(m.cells[8], [5; 3]);
        // nx = 1, ny = 2 at p = 6
        assert_eq!(&m.cells[9..11], &[[6, 6, 6], [6, 7, 6]]);
        assert_eq!(m.cells[11], [8; 3]);
        assert_eq!(m.after, 9);
        // generated tokens continue from there
        assert_eq!(m.at(12), [9; 3]);
        assert_eq!(pos_of(&Some(m.clone()), 13), [10; 3]);
    }

    #[test]
    fn positions_errors() {
        const P: u32 = 7;
        assert!(positions(&[1, P, 2], P, &[]).unwrap_err().contains("more images than the embeddings file"));
        assert!(positions(&[1, 2], P, &[(1, 1)]).unwrap_err().contains("more images than the prompt"));
        assert!(positions(&[1, P, 2], P, &[(2, 1)]).unwrap_err().contains("fewer <|image_pad|>"));
        assert!(positions(&[1, P], P, &[(1, 1)]).unwrap_err().contains("end in an image"));
        // two adjacent images of one pad run
        let m = positions(&[1, P, P, P, 2], P, &[(1, 1), (2, 1)]).unwrap();
        assert_eq!(m.cells, vec![[0; 3], [1; 3], [2, 2, 2], [2, 2, 3], [4; 3]]);
    }
}
