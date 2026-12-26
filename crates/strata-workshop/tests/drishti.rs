//! Drishti in the Workshop: a projector trained on pictures' features for a tiny frozen text model, through the
//! trainer's own paths (packed, streamed, checkpointed and resumed), and a text-only run that is the same bits with
//! the vision settings on.

mod common;

use std::path::{Path, PathBuf};

use candle_core::Device;
use serde_json::json;
use strata_workshop::chatdata::ChatTokenizer;
use strata_workshop::dataset::Record;
use strata_workshop::drishti::{self, EncoderInfo, FeatureCache, FeatureDtype, FeatureLayout, ImageTokens, Projector, ProjectorInit, VisionSettings};
use strata_workshop::finetune::{self, Event, Resume, TrainSettings};
use strata_workshop::layer_stream::StreamMode;
use strata_workshop::model::{LoraSpec, Target};
use strata_workshop::testmodel::{write_vision_chat_model, TinyLlama, CHAT_VOCAB};

/// A 2-block vision chat model (hidden 32), and a SigLIP-shaped encoder folder: 32 px, 8 px patches (a 4 x 4 grid),
/// features 8 wide. Only the encoder's config files matter here: the features are put in the cache by the test.
fn setup(tag: &str) -> (common::Tmp, PathBuf, PathBuf) {
    let root = common::temp_dir(tag);
    let model = root.join("model");
    let m = TinyLlama { seed: 0xD415, num_layers: 2, vocab_size: CHAT_VOCAB + 3, hidden: 32, intermediate: 64, num_attention_heads: 4, num_key_value_heads: 2, shard_count: 1 };
    write_vision_chat_model(&model, &m).unwrap();
    let enc = root.join("encoder");
    std::fs::create_dir_all(&enc).unwrap();
    std::fs::write(enc.join("config.json"), json!({"model_type": "siglip", "vision_config": {"hidden_size": 8, "image_size": 32, "patch_size": 8,
        "num_attention_heads": 2, "num_hidden_layers": 1, "intermediate_size": 16}}).to_string()).unwrap();
    std::fs::write(enc.join("preprocessor_config.json"), json!({"image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5], "size": {"height": 32, "width": 32}}).to_string()).unwrap();
    std::fs::write(enc.join("model.safetensors"), b"stand-in weights: the test puts the features in the cache").unwrap();
    (root, model, enc)
}

const COLOURS: [&str; 4] = ["red", "green", "blue", "black"];

/// `n` pictures, each of one of the four colours, as files (their bytes key the cache) and their features: the
/// colour's own pattern over the 16 x 8 values, a little noise per picture. Returns (path, colour) per picture.
fn pictures(root: &Path, enc: &Path, cache: &Path, n: usize) -> Vec<(PathBuf, usize)> {
    pictures_seen_as(root, enc, cache, n, "pics", |c| c)
}

/// [`pictures`] in `sub`, each picture's features those of colour `seen(colour)` (a control that hides the colour).
fn pictures_seen_as(root: &Path, enc: &Path, cache: &Path, n: usize, sub: &str, seen: impl Fn(usize) -> usize) -> Vec<(PathBuf, usize)> {
    pictures_into(root, enc, &[(cache, FeatureLayout::default())], n, sub, seen)
}

/// The pictures' raw features (16 rows of 8, f32, not f16-exact) put into each of `caches` in its layout.
fn pictures_into(root: &Path, enc: &Path, caches: &[(&Path, FeatureLayout)], n: usize, sub: &str, seen: impl Fn(usize) -> usize) -> Vec<(PathBuf, usize)> {
    let fcs: Vec<FeatureCache> = caches.iter().map(|(c, l)| FeatureCache::open_with(c, enc, *l).unwrap()).collect();
    let dir = root.join(sub);
    std::fs::create_dir_all(&dir).unwrap();
    let mut st = 99u64;
    (0..n).map(|i| {
        let c = i % COLOURS.len();
        let p = dir.join(format!("p{i}.png"));
        std::fs::write(&p, format!("{sub}: picture {i} of colour {c}")).unwrap();
        let f = raw_features(&mut st, seen(c));
        for fc in &fcs {
            fc.put(&p, &f).unwrap();
        }
        (p, c)
    }).collect()
}

/// One picture's raw features: the colour's own pattern over the 16 x 8 values, a little noise.
fn raw_features(st: &mut u64, colour: usize) -> Vec<f32> {
    (0..16 * 8).map(|k| {
        *st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let noise = ((*st >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 0.2;
        (if (k + 3 * colour) % 4 == 0 { 2.0 } else { -0.5 }) + noise
    }).collect()
}

/// The conversations: a picture and the question, the answer its colour (the text alone cannot tell).
fn picture_rows(pics: &[(PathBuf, usize)]) -> Vec<serde_json::Value> {
    pics.iter().enumerate().map(|(i, (p, c))| {
        let q = if i % 2 == 0 { "<image>\nWhich colour?" } else { "What colour is this picture?" };
        json!({"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": format!("It is {}.", COLOURS[*c])}],
               "images": [p.file_name().unwrap().to_str().unwrap()]})
    }).collect()
}

fn vision(enc: &Path, cache: &Path) -> VisionSettings {
    let mut v = VisionSettings::new(enc);
    v.feature_cache = Some(cache.to_path_buf());
    v.mid = Some(48);
    v
}

fn settings(model: &Path, data: &Path, out: &Path) -> TrainSettings {
    let mut s = TrainSettings::new(model, data, out);
    s.lora = LoraSpec { r: 4, alpha: 8.0, dropout: 0.0, use_rslora: false, targets: Target::ALL.to_vec(), train_layers: None, seed: 7 };
    s.lr = 3e-3;
    s.epochs = 1.0;
    s.accumulation = 2;
    s.max_len = 96;
    s.val_split = 0.0;
    s.warmup_ratio = 0.0;
    s.save_steps = 0;
    s.logging_steps = 1;
    s.seed = 5;
    s
}

fn run(s: &TrainSettings) -> finetune::TrainReport {
    finetune::train(s, &mut |e| if let Event::Log(l) = e { eprintln!("{l}") }, &|| false).unwrap()
}

fn tensors(p: &Path) -> std::collections::HashMap<String, candle_core::Tensor> {
    candle_core::safetensors::load(p, &Device::Cpu).unwrap()
}

/// A picture becomes vision_start, rows pads and vision_end at its marker (or at the start of the first user
/// message), none of them scored; a cut through a picture leaves it out whole.
#[test]
fn pictures_take_their_rows_in_the_tokens() {
    let (root, model, enc) = setup("tok");
    let tok = ChatTokenizer::load(&model, None).unwrap();
    let it = ImageTokens::of(&tok).unwrap();
    assert_eq!((it.start, it.pad, it.end), (Some(CHAT_VOCAB as u32), CHAT_VOCAB as u32 + 1, Some(CHAT_VOCAB as u32 + 2)));
    let info = EncoderInfo::from_dir(&enc).unwrap();
    assert_eq!((info.grid, info.width, info.rows(2), info.pooled_width(2)), (4, 8, 4, 32));
    let rec = Record { messages: vec![("user".into(), "Look: <image> and <image>?".into()), ("assistant".into(), "Two.".into())] };
    let imgs = vec![root.join("a.png"), root.join("b.png")];
    let ex = tok.encode_with_images(&rec, &imgs, &it, 4, 512, false).unwrap();
    let block = [it.start.unwrap(), it.pad, it.pad, it.pad, it.pad, it.end.unwrap()];
    let starts: Vec<usize> = (0..ex.tokens.len()).filter(|&i| ex.tokens[i] == it.start.unwrap()).collect();
    assert_eq!(starts.len(), 2);
    for &b in &starts {
        assert_eq!(&ex.tokens[b..b + 6], &block);
        assert!(ex.supervised[b..b + 6].iter().all(|s| !s), "a picture's tokens are never scored");
    }
    // the text around the pictures is the template's, as plain text would be
    let text: Vec<u32> = ex.tokens.iter().copied().filter(|t| *t < CHAT_VOCAB as u32).collect();
    assert_eq!(tok.decode(&text).unwrap(), "<|im_start|>user\nLook:  and ?<|im_end|>\n<|im_start|>assistant\nTwo.<|im_end|>\n");
    let scored: Vec<u32> = ex.tokens.iter().zip(&ex.supervised).filter(|(_, s)| **s).map(|(t, _)| *t).collect();
    assert_eq!(tok.decode(&scored).unwrap(), "Two.<|im_end|>");
    assert_eq!(ex.images, imgs);
    // no marker: the pictures go first in the first user message
    let plain = Record { messages: vec![("user".into(), "Which?".into()), ("assistant".into(), "That.".into())] };
    let ex1 = tok.encode_with_images(&plain, &imgs[..1], &it, 4, 512, false).unwrap();
    let text: Vec<u32> = ex1.tokens.iter().copied().filter(|t| *t < CHAT_VOCAB as u32).collect();
    assert_eq!(tok.decode(&text).unwrap(), "<|im_start|>user\n\nWhich?<|im_end|>\n<|im_start|>assistant\nThat.<|im_end|>\n");
    assert_eq!(ex1.tokens.iter().filter(|t| **t == it.pad).count(), 4);
    // a marker count that does not match the pictures is refused, and so is a marker in an answer
    assert!(tok.encode_with_images(&rec, &imgs[..1], &it, 4, 512, false).is_err());
    let bad = Record { messages: vec![("user".into(), "Hi".into()), ("assistant".into(), "<image>".into())] };
    assert!(tok.encode_with_images(&bad, &imgs[..1], &it, 4, 512, false).is_err());
    // score_everything scores the text but never a picture's tokens
    let all = tok.encode_with_images(&rec, &imgs, &it, 4, 512, true).unwrap();
    assert_eq!(all.supervised_count(), all.tokens.len() - 1 - 12);
    // a long answer cut at the cap keeps both pictures; a cap inside the second picture drops it and cuts there
    let long = Record { messages: vec![("user".into(), "<image> <image>".into()), ("assistant".into(), "word ".repeat(40))] };
    let ex = tok.encode_with_images(&long, &imgs, &it, 4, 60, false).unwrap();
    assert_eq!((ex.tokens.len(), ex.images.len()), (60, 2));
    let rec2 = Record { messages: vec![("user".into(), "<image>".into()), ("assistant".into(), "A.".into()), ("user".into(), "<image>".into()),
                                       ("assistant".into(), "B.".into())] };
    let full = tok.encode_with_images(&rec2, &imgs, &it, 4, 512, false).unwrap();
    let second = (0..full.tokens.len()).filter(|&i| full.tokens[i] == it.start.unwrap()).nth(1).unwrap();
    let cut = tok.encode_with_images(&rec2, &imgs, &it, 4, second + 3, false).unwrap();
    assert_eq!((cut.tokens.len(), cut.images.len()), (second, 1));
    assert_eq!(&cut.tokens[..], &full.tokens[..second]);
}

/// Projector-only: the text model frozen (no LoRA at all), every one of the projector's four tensors moves in one
/// step (the gradient comes back through every block to the input rows), and nothing else is written.
#[test]
fn the_projector_gets_gradients_through_a_frozen_model() {
    let (root, model, enc) = setup("grad");
    let cache = root.join("features");
    let pics = pictures(&root, &enc, &cache, 4);
    let data = root.join("pics").join("train.jsonl");
    common::write_jsonl(&data, &picture_rows(&pics));
    let out = root.join("out");
    let mut s = settings(&model, &data, &out);
    s.vision = Some(vision(&enc, &cache));
    s.max_steps = Some(1);
    let r = run(&s);
    assert_eq!(r.steps_done, 1);
    let fresh = Projector::new(32, 48, 32, 2, s.seed, &Device::Cpu).unwrap().tensors().unwrap();
    let got = tensors(&out.join("projector/projector.safetensors"));
    for name in ["mm.1.weight", "mm.1.bias", "mm.2.weight", "mm.2.bias"] {
        let d = (&got[name] - &fresh[name]).unwrap().abs().unwrap().max_all().unwrap().to_scalar::<f32>().unwrap();
        assert!(d > 0.0, "{name} did not move");
    }
    assert_eq!(r.trainable_params, (48 * 32 + 48 + 32 * 48 + 32) as u64, "only the projector trains");
    assert!(!out.join(finetune::ADAPTER_FILE).exists(), "no LoRA, no adapter");
    let meta = drishti::read_config(&out.join("projector")).unwrap();
    assert_eq!((meta["pool"].as_u64(), meta["rows_per_image"].as_u64(), meta["image_tokens"]["pad"].as_u64()), (Some(2), Some(4), Some(CHAT_VOCAB as u64 + 1)));
}

/// A text LoRA that answers the colour the user names ("red Which colour?" -> "It is red."), frozen; then a projector
/// trained alone on pictures in place of the word (packed sequences, streamed blocks, as the real run goes): the
/// loss falls epoch by epoch, and ends below a control whose pictures' features do not tell the colour. The trained
/// projector then continues from its folder where it ended.
#[test]
fn the_loss_falls_on_pictures() {
    let (root, model, enc) = setup("learn");
    let cache = root.join("features");
    let text = root.join("text.jsonl");
    let rows: Vec<serde_json::Value> = (0..48).map(|i| json!({"messages": [{"role": "user", "content": format!("{} Which colour?", COLOURS[i % 4])},
        {"role": "assistant", "content": format!("It is {}.", COLOURS[i % 4])}]})).collect();
    common::write_jsonl(&text, &rows);
    let mut s1 = settings(&model, &text, &root.join("lora"));
    s1.epochs = 6.0;
    s1.lr = 1e-2;
    s1.accumulation = 1;
    run(&s1);
    let epochs = 6;
    let train_on = |sub: &str, pics: &[(PathBuf, usize)]| -> (Vec<f64>, PathBuf) {
        let data = root.join(sub).join("train.jsonl");
        common::write_jsonl(&data, &picture_rows(pics));
        let out = root.join(format!("out-{sub}"));
        let mut s = settings(&model, &data, &out);
        let mut v = vision(&enc, &cache);
        v.adapter = Some(root.join("lora"));
        s.vision = Some(v);
        s.epochs = epochs as f64;
        s.lr = 1e-2;
        s.max_len = 128;
        s.accumulation = 1;
        s.pack = true;
        s.stream_layers = Some(StreamMode::Ram);
        s.gradient_checkpointing = true;
        let r = run(&s);
        let per = r.losses.len() / epochs;
        (r.losses.chunks(per).take(epochs).map(|c| c.iter().sum::<f64>() / c.len() as f64).collect(), out)
    };
    let (real, out) = train_on("pics", &pictures(&root, &enc, &cache, 24));
    // the control: every picture's features are those of the same colour, whatever its answer
    let (blind, _) = train_on("blind", &pictures_seen_as(&root, &enc, &cache, 24, "blind", |_| 0));
    eprintln!("epoch means: pictures {real:.4?}, control {blind:.4?}");
    assert!(real.windows(2).all(|w| w[1] < w[0]), "the loss falls every epoch: {real:?}");
    assert!(real[epochs - 1] < real[0] * 0.98, "{real:?}");
    assert!(real[epochs - 1] < blind[epochs - 1] - 0.01, "the pictures' features are used: {real:?} vs the control {blind:?}");
    // the trained projector continues from its folder, at its last epoch's loss
    let data = root.join("pics").join("train.jsonl");
    let mut again = settings(&model, &data, &root.join("again"));
    let mut v = vision(&enc, &cache);
    v.adapter = Some(root.join("lora"));
    v.projector = ProjectorInit::Dir(out.join("projector"));
    again.vision = Some(v);
    again.max_steps = Some(4);
    again.accumulation = 6;
    again.lr = 1e-9;
    let r2 = run(&again);
    let mean = r2.losses.iter().sum::<f64>() / r2.losses.len() as f64;
    assert!(mean < (real[0] + real[epochs - 1]) / 2.0, "a loaded projector starts where the run ended: {mean} vs {real:?}");
}

/// With no picture in the data, the vision settings change nothing: a fresh LoRA trained with `--vision
/// --train-lora` takes the same steps to the same bits as without, packed and not.
#[test]
fn text_only_is_the_same_bits() {
    let (root, model, enc) = setup("text");
    let cache = root.join("features");
    let data = root.join("train.jsonl");
    common::write_jsonl(&data, &common::chat_rows(12));
    for pack in [false, true] {
        let mut a = settings(&model, &data, &root.join(format!("plain-{pack}")));
        a.pack = pack;
        a.max_steps = Some(4);
        let mut b = a.clone();
        b.out = root.join(format!("vision-{pack}"));
        let mut v = vision(&enc, &cache);
        v.train_lora = true;
        b.vision = Some(v);
        let (ra, rb) = (run(&a), run(&b));
        assert_eq!(ra.losses, rb.losses, "pack {pack}: the losses");
        let (ta, tb) = (tensors(&a.out.join(finetune::ADAPTER_FILE)), tensors(&b.out.join(finetune::ADAPTER_FILE)));
        assert_eq!(ta.len(), tb.len());
        for (k, t) in &ta {
            assert_eq!(t.flatten_all().unwrap().to_vec1::<f32>().unwrap(), tb[k].flatten_all().unwrap().to_vec1::<f32>().unwrap(), "{k}");
        }
    }
}

/// A run stopped at a checkpoint and resumed ends with the projector (and moments) of an uninterrupted run.
#[test]
fn a_resumed_run_ends_where_an_uninterrupted_one_does() {
    let (root, model, enc) = setup("resume");
    let cache = root.join("features");
    let pics = pictures(&root, &enc, &cache, 8);
    let data = root.join("pics").join("train.jsonl");
    common::write_jsonl(&data, &picture_rows(&pics));
    let mut whole = settings(&model, &data, &root.join("whole"));
    let mut v = vision(&enc, &cache);
    v.train_lora = true;
    whole.vision = Some(v);
    whole.epochs = 2.0;
    whole.pack = true;
    let rw = run(&whole);
    let mut part = whole.clone();
    part.out = root.join("part");
    part.save_steps = 3;
    let stop_after = std::cell::Cell::new(0);
    finetune::train(&part, &mut |_| {}, &|| { stop_after.set(stop_after.get() + 1); stop_after.get() >= 3 }).unwrap();
    assert!(part.out.join("checkpoint-3/projector/projector.safetensors").exists());
    part.resume = Some(Resume::Auto);
    let rp = run(&part);
    assert_eq!(rp.steps_done, rw.steps_done);
    assert_eq!(rp.losses, rw.losses);
    for f in ["projector/projector.safetensors", finetune::ADAPTER_FILE] {
        let (a, b) = (tensors(&whole.out.join(f)), tensors(&part.out.join(f)));
        for (k, t) in &a {
            assert_eq!(t.flatten_all().unwrap().to_vec1::<f32>().unwrap(), b[k].flatten_all().unwrap().to_vec1::<f32>().unwrap(), "{f} {k}");
        }
    }
}

/// The cache after the pooling in f16 (the default) trains as the pre-pool f32 features pooled per pass (the first
/// cache's way, what an uncached run computes): the same steps within f16's rounding; the pooled f32 cache is the
/// same bits as the pre-pool one (the pooling is a fixed rearrangement before the projector's first layer).
#[test]
fn pooled_f16_cache_trains_as_the_uncached_features() {
    let (root, model, enc) = setup("f16");
    let layouts = [("raw-f32", FeatureLayout { pool: 1, dtype: FeatureDtype::F32 }), ("pooled-f32", FeatureLayout { pool: 2, dtype: FeatureDtype::F32 }),
                   ("pooled-f16", FeatureLayout { pool: 2, dtype: FeatureDtype::F16 })];
    let roots: Vec<PathBuf> = layouts.iter().map(|(n, _)| root.join(n)).collect();
    let caches: Vec<(&Path, FeatureLayout)> = roots.iter().zip(&layouts).map(|(r, (_, l))| (r.as_path(), *l)).collect();
    let pics = pictures_into(&root, &enc, &caches, 12, "pics", |c| c);
    let data = root.join("pics").join("train.jsonl");
    common::write_jsonl(&data, &picture_rows(&pics));
    let mut results = Vec::new();
    for ((name, l), r) in layouts.iter().zip(&roots) {
        let mut s = settings(&model, &data, &root.join(format!("out-{name}")));
        let mut v = vision(&enc, r);
        v.train_lora = true;
        v.feature_dtype = l.dtype;
        v.feature_prepool = l.pool == 1;
        s.vision = Some(v);
        s.epochs = 2.0;
        s.pack = true;
        let rep = run(&s);
        let proj = tensors(&s.out.join("projector/projector.safetensors"));
        results.push((rep.losses, proj));
    }
    let (raw, pooled32, half) = (&results[0], &results[1], &results[2]);
    assert_eq!(raw.0, pooled32.0, "pooled f32 entries are the pre-pool features' bits");
    let dl = raw.0.iter().zip(&half.0).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
    let mut dw = 0f32;
    for (k, t) in &raw.1 {
        assert_eq!(t.flatten_all().unwrap().to_vec1::<f32>().unwrap(), pooled32.1[k].flatten_all().unwrap().to_vec1::<f32>().unwrap(), "{k}");
        let d = (t - &half.1[k]).unwrap().abs().unwrap().max_all().unwrap().to_scalar::<f32>().unwrap();
        dw = dw.max(d);
    }
    eprintln!("{} steps: losses {:.5?} (f32) vs {:.5?} (f16); largest loss difference {dl:.2e}, largest projector weight difference {dw:.2e}",
              raw.0.len(), raw.0, half.0);
    assert!(raw.0.len() >= 6);
    assert!(dl < 1e-4, "the f16 cache's losses are within f16's rounding of the f32 ones: {dl}");
    assert!(dw < 5e-4, "the projector too: {dw}");
    assert!(raw.0 != half.0 || dw > 0.0, "the f16 rounding is there (the features are not f16-exact)");
}

#[cfg(unix)]
/// A stand-in encoder with am2strata-vision's protocol: for `ENC <picture> <out>` it copies `<picture>.raw` (the
/// test's raw f32 features) to `<out>`, or answers ERR when there is none.
fn fake_encoder(dir: &Path) -> PathBuf {
    let p = dir.join("fake-vision.sh");
    std::fs::write(&p, "#!/bin/sh\necho READY fake\nwhile read cmd img dst; do\n  case \"$cmd\" in\n    QUIT) exit 0;;\n    ENC) if [ -f \"$img.raw\" ]; then cp \"$img.raw\" \"$dst\" && echo OK 16; else echo \"ERR cannot decode $img\"; fi;;\n  esac\ndone\n").unwrap();
    use std::os::unix::fs::PermissionsExt;
    std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o755)).unwrap();
    p
}

/// Through the encoder program: an entry read back is what the encoder's output pooled and rounded to f16 gives (a
/// hit equals a recompute, byte for byte when recomputed); a second fill finds everything (it resumes); pictures
/// that cannot be read or encoded are skipped and counted; the first format's raw f32 entries are converted, not
/// encoded again; another layout never reads these entries. drishti-encode does the same from the command line.
#[cfg(unix)] // the stand-in encoder is a shell script
#[test]
fn a_cache_hit_equals_a_recompute() {
    let (root, _model, enc) = setup("hit");
    let exe = fake_encoder(&root);
    let cache = root.join("features");
    let dir = root.join("pics");
    std::fs::create_dir_all(&dir).unwrap();
    let mut st = 7u64;
    let mut raws = Vec::new();
    let mut images = Vec::new();
    for i in 0..4 {
        let p = dir.join(format!("p{i}.png"));
        std::fs::write(&p, format!("picture {i}")).unwrap();
        let f = raw_features(&mut st, i);
        std::fs::write(p.with_extension("png.raw"), f.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
        raws.push(f);
        images.push(p);
    }
    let undecodable = dir.join("broken.png");
    std::fs::write(&undecodable, "no features for this one").unwrap();
    let gone = dir.join("missing.png");
    let mut all = images.clone();
    all.extend([undecodable.clone(), gone.clone(), images[0].clone()]);
    let mut fc = FeatureCache::open(&cache, &enc).unwrap();
    assert_eq!(fc.layout, FeatureLayout { pool: 2, dtype: FeatureDtype::F16 });
    let mut log = Vec::new();
    let r = fc.fill(&all, Some(&exe), 0, &mut |l| log.push(l)).unwrap();
    assert_eq!((r.pictures, r.cached, r.computed, r.converted, r.skipped.len()), (5, 0, 4, 0, 2), "{r:?}");
    assert!(log.iter().any(|l| l.contains("pictures a second")), "{log:?}");
    let info = fc.info;
    for (p, raw) in images.iter().zip(&raws) {
        let want: Vec<f32> = drishti::pool_rows(raw, info.width, info.grid, 2).iter().map(|v| half::f16::from_f32(*v).to_f32()).collect();
        assert_eq!(fc.get(p).unwrap(), want, "a hit is the encoder's output pooled and rounded to f16");
        assert_eq!(std::fs::metadata(fc.path_of(p).unwrap()).unwrap().len() as usize, info.rows(2) * info.pooled_width(2) * 2);
    }
    // resumed: nothing to do; recomputed: the same bytes
    let r2 = fc.fill(&all, Some(&exe), 0, &mut |_| {}).unwrap();
    assert_eq!((r2.cached, r2.computed), (4, 0));
    let entry = fc.path_of(&images[1]).unwrap();
    let before = std::fs::read(&entry).unwrap();
    std::fs::remove_file(&entry).unwrap();
    let r3 = fc.fill(&all, Some(&exe), 0, &mut |_| {}).unwrap();
    assert_eq!((r3.cached, r3.computed), (3, 1));
    assert_eq!(std::fs::read(&entry).unwrap(), before, "a recompute writes the same entry");
    // the first format's raw f32 entry is converted (the encoder has no .raw for this picture)
    let old = dir.join("old.png");
    std::fs::write(&old, "a picture from the first cache").unwrap();
    let key = fc.key_of(&old).unwrap();
    let raw_old = raw_features(&mut st, 2);
    std::fs::write(fc.dir.join(format!("{key}.f32")), raw_old.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
    let r4 = fc.fill(std::slice::from_ref(&old), Some(&exe), 0, &mut |_| {}).unwrap();
    assert_eq!((r4.converted, r4.computed, r4.skipped.len()), (1, 0, 0));
    let want: Vec<f32> = drishti::pool_rows(&raw_old, info.width, info.grid, 2).iter().map(|v| half::f16::from_f32(*v).to_f32()).collect();
    assert_eq!(fc.get(&old).unwrap(), want);
    // other layouts keep their own entries
    let other = FeatureCache::open_with(&cache, &enc, FeatureLayout { pool: 1, dtype: FeatureDtype::F16 }).unwrap();
    assert_eq!(other.dir, fc.dir);
    assert_eq!(other.missing(&images).unwrap().len(), 4);
    let f32c = FeatureCache::open_with(&cache, &enc, FeatureLayout { pool: 2, dtype: FeatureDtype::F32 }).unwrap();
    assert_eq!(f32c.missing(&images).unwrap().len(), 4);
    // a pool 3 run cannot read pool 2 entries; a pre-pool cache serves any pool
    assert!(fc.pooled(&[&images[0]], 3, &Device::Cpu).is_err());
    // drishti-encode: the dataset's pictures, resumed, the unreadable ones counted
    let rows: Vec<serde_json::Value> = all.iter().map(|p| json!({"messages": [{"role": "user", "content": "<image>\nWhat?"}, {"role": "assistant", "content": "That."}],
                                                               "images": [p.file_name().unwrap().to_str().unwrap()]})).collect();
    let data = dir.join("rows.jsonl");
    common::write_jsonl(&data, &rows);
    let encode = |extra: &[&str]| -> Vec<serde_json::Value> {
        let o = std::process::Command::new(env!("CARGO_BIN_EXE_am2strata-workshop")).args(["--json", "drishti-encode", "--data"]).arg(&data).arg("--vision").arg(&enc)
            .arg("--feature-cache").arg(&cache).arg("--vision-exe").arg(&exe).args(extra).output().unwrap();
        assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
        String::from_utf8_lossy(&o.stdout).lines().map(|l| serde_json::from_str(l).unwrap()).collect()
    };
    let ev = encode(&["--feature-prepool"]);
    let done = ev.iter().find(|e| e["event"] == "done").unwrap_or_else(|| panic!("{ev:?}"));
    assert_eq!((done["computed"].as_u64(), done["skipped"].as_u64(), done["layout"].as_str()), (Some(4), Some(2), Some("p1.f16")), "{done}");
    let again = encode(&["--feature-prepool"]);
    let done = again.iter().find(|e| e["event"] == "done").unwrap();
    assert_eq!((done["cached"].as_u64(), done["computed"].as_u64()), (Some(4), Some(0)));
    let pre = FeatureCache::open_with(&cache, &enc, FeatureLayout { pool: 1, dtype: FeatureDtype::F16 }).unwrap();
    let a = pre.pooled(&[&images[0]], 2, &Device::Cpu).unwrap().flatten_all().unwrap().to_vec1::<f32>().unwrap();
    assert_eq!(a, fc.get(&images[0]).unwrap(), "pre-pool f16 pooled per pass = pooled f16 entries");
}

/// The whole path with the real encoder (ignored; AM2_SIGLIP_DIR and the engine's am2strata-vision, found as
/// `train` finds it): four pictures' features computed by the encoder program into the cache, then a projector
/// (4608 -> 32) trained for the tiny model, and a second run that finds every feature cached.
#[test]
#[ignore]
fn real_encoder_fills_the_cache_and_trains() {
    let Ok(enc) = std::env::var("AM2_SIGLIP_DIR") else { return };
    let (root, model, _) = setup("real");
    let dir = root.join("pics");
    std::fs::create_dir_all(&dir).unwrap();
    let mut rows = Vec::new();
    for (i, c) in [[220u8, 30, 30], [30, 200, 40], [30, 40, 220], [10, 10, 10]].iter().enumerate() {
        let p = dir.join(format!("c{i}.png"));
        image::RgbImage::from_pixel(64, 48, image::Rgb(*c)).save(&p).unwrap();
        rows.push(json!({"messages": [{"role": "user", "content": "<image>\nWhich colour?"}, {"role": "assistant", "content": format!("It is {}.", COLOURS[i])}],
                         "images": [format!("c{i}.png")]}));
    }
    let data = dir.join("train.jsonl");
    common::write_jsonl(&data, &rows);
    let mut s = settings(&model, &data, &root.join("out"));
    let mut v = vision(Path::new(&enc), &root.join("features"));
    v.mid = None;
    v.encoder_threads = 4;
    s.vision = Some(v.clone());
    s.max_steps = Some(2);
    s.max_len = 256;
    let t0 = std::time::Instant::now();
    let r = run(&s);
    eprintln!("first run: {:.1} s, losses {:?}", t0.elapsed().as_secs_f64(), r.losses);
    let fc = FeatureCache::open(&root.join("features"), Path::new(&enc)).unwrap();
    assert_eq!(fc.info.feature_len(), 729 * 1152);
    let f = fc.get(&dir.join("c0.png")).unwrap();
    assert!(f.iter().all(|x| x.is_finite()));
    let mut again = s.clone();
    again.out = root.join("out2");
    let t1 = std::time::Instant::now();
    run(&again);
    eprintln!("second run (features cached): {:.1} s", t1.elapsed().as_secs_f64());
    for l in drishti::estimate_lines(&v, Some(&data), 32, 4).unwrap() {
        eprintln!("{l}");
    }
}
