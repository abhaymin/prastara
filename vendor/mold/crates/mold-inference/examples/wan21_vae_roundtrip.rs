//! Diagnostic: Wan 2.1 VAE encode -> decode of PNG frames on the CPU.
//! Usage: wan21_vae_roundtrip <vae.safetensors> <in_dir> <out_dir>
fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let mut names: Vec<_> = std::fs::read_dir(&a[2])?.map(|e| e.unwrap().path()).collect();
    names.sort();
    let frames: Vec<_> = names.iter().map(|p| image::open(p).unwrap().to_rgb8()).collect();
    let out = mold_inference::wan::animate2::vae_roundtrip(std::path::Path::new(&a[1]), &frames, &candle_core::Device::Cpu, candle_core::DType::F32)?;
    for (i, f) in out.iter().enumerate() { f.save(format!("{}/f{i:03}.png", a[3]))?; }
    eprintln!("{} frames", out.len());
    Ok(())
}
