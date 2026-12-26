//! Drishti's pictures through the engine's protocol: GENI on a looped qwen3 (the Workshop's tiny-qwen3-loop
//! fixture, Mula's shape) takes picture rows in place of its image-pad tokens. Rows equal to the embeddings of the
//! tokens they stand for answer what GEN answers for those tokens; a row count that does
//! not match the pads is refused.

use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

fn fixture() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../strata-workshop/tests/fixtures/tiny-qwen3-loop/model.f32.gguf")
}

/// Token embedding rows of the fixture (an F32 `token_embd.weight`).
fn embedding(ids: &[u32]) -> (Vec<f32>, usize) {
    let g = strata_gguf::Gguf::open(&fixture()).unwrap();
    let t = g.tensors.iter().find(|t| t.name == "token_embd.weight").unwrap();
    assert_eq!(t.type_name(), "F32");
    let d = t.dims[0] as usize;
    let bytes = std::fs::read(fixture()).unwrap();
    let base = (g.data_start + t.offset) as usize;
    let mut out = Vec::new();
    for &i in ids {
        let r = &bytes[base + i as usize * d * 4..base + (i as usize + 1) * d * 4];
        out.extend(r.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])));
    }
    (out, d)
}

fn answer(out: &mut impl Iterator<Item = std::io::Result<String>>) -> Result<Vec<u32>, String> {
    let mut got = Vec::new();
    for l in out.by_ref() {
        let l = l.unwrap();
        if let Some(t) = l.strip_prefix("T ") {
            got.push(t.split_whitespace().next().unwrap().parse::<u32>().unwrap());
        } else if l.starts_with("DONE") {
            return Ok(got);
        } else if l.starts_with("ERR") {
            return Err(l);
        }
    }
    Err("the engine stopped".into())
}

#[test]
fn geni_reads_picture_rows_on_a_looped_qwen3() {
    let dir = std::env::temp_dir().join(format!("am2-drishti-geni-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let mut p = Command::new(env!("CARGO_BIN_EXE_am2strata-hybrid")).arg("--serve").arg("--model").arg(fixture()).arg("--max-context").arg("256")
        .env("CUDA_VISIBLE_DEVICES", "").stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::null()).spawn().unwrap();
    let mut out = BufReader::new(p.stdout.take().unwrap()).lines();
    let mut stdin = p.stdin.take().unwrap();
    for l in out.by_ref() {
        let l = l.unwrap();
        if l == "READY" {
            break;
        }
        assert!(!l.starts_with("ERR"), "{l}");
    }
    let text: Vec<u32> = vec![5, 9, 14, 3, 3, 21, 8, 30, 2, 17, 6, 11];
    let s = |v: &[u32]| v.iter().map(|i| i.to_string()).collect::<Vec<_>>().join(",");
    writeln!(stdin, "GEN 8 temperature=0 {}", s(&text)).unwrap();
    let want = answer(&mut out).unwrap();
    assert_eq!(want.len(), 8);
    // the pads stand where tokens 3..5 and 9 were, the rows are those tokens' embeddings
    let pad = 31u32;
    assert!(!text.contains(&pad));
    let at = [3usize, 4, 5, 9];
    let mut ids = text.clone();
    for &i in &at {
        ids[i] = pad;
    }
    let (rows, d) = embedding(&at.map(|i| text[i]));
    let file = dir.join("rows.f32");
    std::fs::write(&file, rows.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
    writeln!(stdin, "GENI 8 temperature=0 image_pad={pad} {} {}", file.display(), s(&ids)).unwrap();
    assert_eq!(answer(&mut out).unwrap(), want, "the tokens' own rows answer as the tokens do");
    // (that other rows change the logits is model::drishti_tests': this tiny model answers 61 greedily from most prompts)
    // a row short
    std::fs::write(dir.join("short.f32"), &std::fs::read(&file).unwrap()[4 * d..]).unwrap();
    writeln!(stdin, "GENI 4 image_pad={pad} {} {}", dir.join("short.f32").display(), s(&ids)).unwrap();
    let e = answer(&mut out).unwrap_err();
    assert!(e.starts_with("ERR GENI:"), "{e}");
    // and the text prompt again: as before
    writeln!(stdin, "GEN 8 temperature=0 {}", s(&text)).unwrap();
    assert_eq!(answer(&mut out).unwrap(), want);
    writeln!(stdin, "QUIT").unwrap();
    let _ = p.wait();
    let _ = std::fs::remove_dir_all(&dir);
}
