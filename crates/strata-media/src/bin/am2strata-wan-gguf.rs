//! am2strata-wan-gguf: quantize a Wan DiT safetensors checkpoint to GGUF in Rust.
//!
//! Written for Wan-Animate-2 (`wan_animate_2_bf16*.safetensors`), whose tensor
//! names carry the upstream wrapper's `.block.` infix
//! (`blocks.N.block.self_attn.q.weight`); that infix is dropped so the file
//! loads with mold's bare Wan layout (`blocks.N.self_attn.q.weight`).
//!
//! What gets quantized: the 2-D projection weights inside `blocks.*` whose rows
//! fit the block size (q/k/v/o, k_img/v_img, ffn). Other large 2-D weights
//! (text/time embeddings, head) are stored F16, everything else (norms, biases,
//! modulation, the 5-D patch embedding) F32 — the same split the QuantStack Wan
//! GGUFs use.
//!
//! usage: am2strata-wan-gguf <out.gguf> <q5k|q8_0|q4k|f16> <in.safetensors>... [--meta key=value]...

use anyhow::{bail, Context, Result};
use candle_core::quantized::{gguf_file, GgmlDType, QTensor};
use candle_core::{DType, Device, Tensor};
use std::collections::BTreeMap;
use std::sync::Mutex;

fn bare_name(name: &str) -> String {
    // blocks.N.block.rest -> blocks.N.rest
    let parts: Vec<&str> = name.split('.').collect();
    if parts.len() > 3 && parts[0] == "blocks" && parts[2] == "block" {
        let mut out = vec![parts[0], parts[1]];
        out.extend_from_slice(&parts[3..]);
        return out.join(".");
    }
    name.to_string()
}

fn target(name: &str, dims: &[usize], q: GgmlDType) -> GgmlDType {
    let block = q.block_size();
    if dims.len() == 2 && name.ends_with(".weight") {
        if name.starts_with("blocks.") && dims[1] % block == 0 {
            return q;
        }
        if dims[0] * dims[1] >= 1 << 20 {
            return GgmlDType::F16;
        }
    }
    GgmlDType::F32
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut positional = Vec::new();
    let mut meta: Vec<(String, String)> = Vec::new();
    let mut it = args.into_iter();
    while let Some(a) = it.next() {
        if a == "--meta" {
            let kv = it.next().context("--meta needs key=value")?;
            let (k, v) = kv.split_once('=').context("--meta needs key=value")?;
            meta.push((k.to_string(), v.to_string()));
        } else {
            positional.push(a);
        }
    }
    if positional.len() < 3 {
        bail!("usage: am2strata-wan-gguf <out.gguf> <q5k|q8_0|q4k|f16> <in.safetensors>... [--meta key=value]...");
    }
    let out = positional[0].clone();
    let q = match positional[1].as_str() {
        "q5k" => GgmlDType::Q5K,
        "q4k" => GgmlDType::Q4K,
        "q6k" => GgmlDType::Q6K,
        "q8_0" => GgmlDType::Q8_0,
        "f16" => GgmlDType::F16,
        other => bail!("unknown type {other}"),
    };
    let inputs = &positional[2..];
    let st = unsafe { candle_core::safetensors::MmapedSafetensors::multi(inputs)? };
    let mut names: Vec<String> = st.tensors().into_iter().map(|(n, _)| n).collect();
    names.sort();
    eprintln!("{} tensors, quantizing to {q:?}", names.len());

    let done: Mutex<BTreeMap<String, QTensor>> = Mutex::new(BTreeMap::new());
    let next = Mutex::new(0usize);
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(8);
    let started = std::time::Instant::now();
    std::thread::scope(|s| -> Result<()> {
        let mut handles = Vec::new();
        for _ in 0..threads {
            handles.push(s.spawn(|| -> Result<()> {
                loop {
                    let i = {
                        let mut n = next.lock().unwrap();
                        let i = *n;
                        *n += 1;
                        i
                    };
                    let Some(name) = names.get(i) else { return Ok(()) };
                    let t: Tensor = st.load(name, &Device::Cpu)?.to_dtype(DType::F32)?;
                    let bare = bare_name(name);
                    let dt = target(&bare, t.dims(), q);
                    let qt = QTensor::quantize(&t, dt).with_context(|| format!("quantizing {name}"))?;
                    let mut map = done.lock().unwrap();
                    if map.contains_key(&bare) {
                        bail!("two tensors map to {bare}");
                    }
                    map.insert(bare, qt);
                    if map.len() % 100 == 0 {
                        eprintln!("  {}/{} ({:.0}s)", map.len(), names.len(), started.elapsed().as_secs_f64());
                    }
                }
            }));
        }
        for h in handles {
            h.join().map_err(|_| anyhow::anyhow!("a worker panicked"))??;
        }
        Ok(())
    })?;
    let tensors = done.into_inner().unwrap();
    let mut values: Vec<(String, gguf_file::Value)> = vec![
        ("general.architecture".into(), gguf_file::Value::String("wan".into())),
        ("general.quantized_by".into(), gguf_file::Value::String("am2strata-wan-gguf".into())),
    ];
    for (k, v) in meta {
        values.push((k, gguf_file::Value::String(v)));
    }
    let md: Vec<(&str, &gguf_file::Value)> = values.iter().map(|(k, v)| (k.as_str(), v)).collect();
    let ts: Vec<(&str, &QTensor)> = tensors.iter().map(|(k, v)| (k.as_str(), v)).collect();
    let tmp = format!("{out}.part");
    let mut f = std::io::BufWriter::new(std::fs::File::create(&tmp)?);
    gguf_file::write(&mut f, &md, &ts)?;
    drop(f);
    std::fs::rename(&tmp, &out)?;
    let bytes = std::fs::metadata(&out)?.len();
    eprintln!("wrote {out}: {:.2} GB in {:.0}s", bytes as f64 / 1e9, started.elapsed().as_secs_f64());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_wrapper_infix_is_dropped() {
        assert_eq!(bare_name("blocks.12.block.self_attn.q.weight"), "blocks.12.self_attn.q.weight");
        assert_eq!(bare_name("img_emb.proj.0.weight"), "img_emb.proj.0.weight");
        assert_eq!(bare_name("blocks.3.self_attn.q.weight"), "blocks.3.self_attn.q.weight");
    }

    #[test]
    fn only_block_projections_are_quantized() {
        assert_eq!(target("blocks.0.ffn.0.weight", &[13824, 5120], GgmlDType::Q5K), GgmlDType::Q5K);
        assert_eq!(target("blocks.0.ffn.0.bias", &[13824], GgmlDType::Q5K), GgmlDType::F32);
        assert_eq!(target("time_projection.1.weight", &[30720, 5120], GgmlDType::Q5K), GgmlDType::F16);
        assert_eq!(target("img_emb.proj.1.weight", &[1280, 1280], GgmlDType::Q5K), GgmlDType::F16);
        assert_eq!(target("blocks.0.modulation", &[1, 6, 5120], GgmlDType::Q5K), GgmlDType::F32);
    }
}
