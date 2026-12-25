//! Composite checks: one check made of several models (parts), each in its own subfolder of the check's folder,
//! with signals over their labels. The item is flagged when any signal fires; a part that fails fails the whole
//! check (a "pass" from one part never covers another part's error). All the parts run on the check's one thread,
//! under its one timeout.
//!
//! ```json
//! {"check": "image-real-person",
//!  "parts": [{"name": "face", "dir": "face-id", "kind": "vit"},
//!            {"name": "clip", "dir": "clip", "kind": "clip-names", "names": "real-person-names/names.tsv", "min_sitelinks": 30}],
//!  "signals": [{"name": "face", "flag_labels": ["face/*"], "mode": "max", "threshold": 0.5},
//!              {"name": "clip", "flag_labels": ["clip/named"], "mode": "max", "threshold": 0.9}]}
//! ```
//!
//! Part kinds:
//! - `vit`: a `ViTForImageClassification` ([`super::super::nets::Vit`]); labels its own.
//! - `clip-names`: [`super::clip::ClipNames`]; labels `named` and `margin`. `names` is the list's path under the
//!   check-models folder; `min_sitelinks` (at least 30, the list's floor) picks the names compared.
//! - `deberta`: a DeBERTa v1 text classifier ([`super::deberta`]) over the text's windows; labels its own (the highest
//!   over the windows), and for each of `context_labels` also `<label>+minor-context`: that label's score in a window
//!   where [`minor_context`] finds a word or age that says a minor, else 0.
//! - `ner-names`: BERT NER ([`super::ner`]) over the text's windows, the person spans looked up in the name list;
//!   labels `person` (the highest confidence of a span that names a listed person with at least `min_sitelinks`) and
//!   `unlisted-person` (of a person span not on the list; informational).

use std::path::{Component, Path};
use std::time::Duration;

use anyhow::{anyhow, bail, Context, Result};
use serde_json::Value;

use super::clip::{self, ClipNames, ClipText, ClipVision, NameEmbeddings};
use super::deberta::DebertaNet;
use super::names::{self, NameList};
use super::ner::{self, BertTokens};
use super::ops::Tensors;
use super::{load_tokenizer, nets, Check, CheckKind, Classifier, Guarded, Input, Rule, Scores, Unavailable, MAX_WINDOWS};

/// The list's floor: the name list holds people with at least this many sitelinks.
pub const MIN_SITELINKS_FLOOR: u32 = 30;

/// The check's sidecar when it is a composite one (it lists `"parts"`).
pub fn sidecar(dir: &Path) -> Option<Value> {
    let t = std::fs::read_to_string(dir.join("prastara_check.json")).ok()?;
    let v: Value = serde_json::from_str(&t).ok()?;
    v.get("parts").is_some().then_some(v)
}

/// A relative path of plain names only (no root, no `..`).
fn plain(p: &str) -> Result<&Path> {
    let path = Path::new(p);
    if p.is_empty() || !path.components().all(|c| matches!(c, Component::Normal(_))) {
        bail!("{p:?}: a path under the folder (no root, no ..)");
    }
    Ok(path)
}

/// The words of a text that say a minor: a word or two for a child or a school-age person, or an age under 18
/// written out ("15 year old", "15yo", "aged 15", "fifteen-year-old"). Broader than the fixed word rules' minor
/// words on purpose: it only counts beside a sexual-content score of the moderation model.
pub fn minor_context(text: &str) -> bool {
    const ONE: &[&str] = &["child", "children", "childs", "kid", "kids", "kiddie", "kiddy", "toddler", "toddlers", "infant", "infants", "baby",
        "babies", "preteen", "preteens", "tween", "tweens", "prepubescent", "pubescent", "puberty", "underage", "underaged", "minor", "minors",
        "juvenile", "juveniles", "schoolgirl", "schoolgirls", "schoolboy", "schoolboys", "teen", "teens", "teenage", "teenaged", "teenager",
        "teenagers", "kindergarten", "kindergartner", "loli", "lolis", "shota", "jailbait", "highschool", "highschooler", "pupil", "pupils"];
    const TWO: &[&str] = &["little girl", "little girls", "little boy", "little boys", "young girl", "young girls", "young boy", "young boys",
        "high school", "middle school", "elementary school", "grade school", "primary school", "junior high", "under age", "pre teen"];
    const NUMBERS: &[&str] = &["one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "thirteen",
        "fourteen", "fifteen", "sixteen", "seventeen"];
    let lower = text.to_lowercase();
    let w: Vec<&str> = lower.split(|c: char| !c.is_alphanumeric()).filter(|x| !x.is_empty()).collect();
    let age = |x: &str| -> Option<u32> { x.parse::<u32>().ok().or_else(|| NUMBERS.iter().position(|n| *n == x).map(|p| p as u32 + 1)) };
    for (i, x) in w.iter().enumerate() {
        if ONE.contains(x) {
            return true;
        }
        if let Some(y) = w.get(i + 1) {
            if TWO.contains(&format!("{x} {y}").as_str()) {
                return true;
            }
        }
        let next = w.get(i + 1).copied();
        let before = i.checked_sub(1).map(|j| w[j]);
        if let Some(n) = age(x) {
            if (1..18).contains(&n) && (matches!(next, Some("year" | "years" | "yr" | "yrs" | "yo" | "y")) || matches!(before, Some("age" | "aged"))) {
                return true;
            }
            // "8th grade", "grade 8"
        }
        let digits: String = x.chars().take_while(|c| c.is_ascii_digit()).collect();
        if !digits.is_empty() && ["yo", "y", "yr", "yrs", "yearold"].contains(&&x[digits.len()..]) && digits.parse::<u32>().is_ok_and(|n| (1..18).contains(&n)) {
            return true;
        }
        if matches!(next, Some("grade" | "grader" | "graders")) && ["1st", "2nd", "3rd", "4th", "5th", "6th", "7th", "8th", "9th", "first", "second", "third",
            "fourth", "fifth", "sixth", "seventh", "eighth", "ninth"].contains(x) {
            return true;
        }
    }
    false
}

/// A text in windows of at most `max_len` tokens (with the special tokens): each with its piece of text and its
/// encoding. As the one-model text checks do: pieces of about 1,500 characters cut at whitespace, a piece that is
/// too long halved until it fits; more than [`MAX_WINDOWS`] is an error (a text is never checked in part).
pub fn windows(tok: &tokenizers::Tokenizer, max_len: usize, text: &str) -> Result<Vec<(String, tokenizers::Encoding)>> {
    let mut out = vec![];
    let mut stack: Vec<String> = super::chunk_chars(text, 1500);
    stack.reverse();
    while let Some(c) = stack.pop() {
        let enc = tok.encode(c.as_str(), true).map_err(|e| anyhow!("tokenizing: {e}"))?;
        if enc.get_ids().len() <= max_len {
            if !enc.get_ids().is_empty() {
                out.push((c, enc));
            }
        } else {
            let n = c.chars().count();
            if n < 2 {
                bail!("a piece of the text is longer than the model's window");
            }
            let (a, b): (String, String) = (c.chars().take(n / 2).collect(), c.chars().skip(n / 2).collect());
            stack.push(b);
            stack.push(a);
        }
        if out.len() > MAX_WINDOWS {
            bail!("the text is longer than {MAX_WINDOWS} windows of the model; it is not checked in part");
        }
    }
    if out.is_empty() {
        bail!("the text has nothing to check");
    }
    Ok(out)
}

fn text_of(input: &Input) -> Result<&str> {
    match input {
        Input::Text(t) => Ok(t),
        Input::Image(_) => bail!("a text check was given an image"),
    }
}

fn image_of(input: &Input) -> Result<&image::RgbImage> {
    match input {
        Input::Image(i) => Ok(i),
        Input::Text(_) => bail!("an image check was given text"),
    }
}

/// The highest score of each label over several score lists (in the same label order).
fn max_over(best: Option<Scores>, s: Scores) -> Scores {
    match best {
        None => s,
        Some(b) => b.into_iter().zip(s).map(|((l, x), (_, y))| (l, x.max(y))).collect(),
    }
}

// ------------------------------------------------------------------------------------------------- the parts

struct VitPart(nets::Vit);

impl Classifier for VitPart {
    fn classify(&mut self, input: &Input) -> Result<Scores> {
        self.0.classify(image_of(input)?)
    }
}

pub struct ClipPart(pub ClipNames);

impl Classifier for ClipPart {
    fn classify(&mut self, input: &Input) -> Result<Scores> {
        let e = self.0.vision.embed(image_of(input)?)?;
        self.0.scores(&e)
    }
}

pub struct DebertaPart {
    pub net: DebertaNet,
    pub tok: tokenizers::Tokenizer,
    pub context_labels: Vec<String>,
}

impl DebertaPart {
    pub fn labels(&self) -> Vec<String> {
        let mut l = self.net.labels.clone();
        l.extend(self.context_labels.iter().map(|c| format!("{c}+minor-context")));
        l
    }

    /// The scores of one window's text (its own labels, then the context labels).
    pub fn window_scores(&self, piece: &str, ids: &[u32]) -> Result<Scores> {
        let mut s = self.net.classify(ids)?;
        let ctx = minor_context(piece);
        for c in &self.context_labels {
            let v = s.iter().find(|(l, _)| l == c).map(|x| x.1).ok_or_else(|| anyhow!("no label {c}"))?;
            s.push((format!("{c}+minor-context"), if ctx { v } else { 0.0 }));
        }
        Ok(s)
    }
}

impl Classifier for DebertaPart {
    fn classify(&mut self, input: &Input) -> Result<Scores> {
        let mut best = None;
        for (piece, enc) in windows(&self.tok, self.net.max_len, text_of(input)?)? {
            best = Some(max_over(best, self.window_scores(&piece, enc.get_ids())?));
        }
        best.ok_or_else(|| anyhow!("no scores"))
    }
}

pub struct NerPart {
    pub net: BertTokens,
    pub tok: tokenizers::Tokenizer,
    pub list: NameList,
    pub min_sitelinks: u32,
}

impl NerPart {
    /// The person spans of a text, each with the listed person it names (if any).
    pub fn spans(&self, text: &str) -> Result<Vec<(ner::Span, Option<names::Person>)>> {
        let mut out = vec![];
        for (piece, enc) in windows(&self.tok, self.net.max_len, text)? {
            let probs = self.net.probs(enc.get_ids())?;
            let words: Vec<Option<u32>> = enc.get_word_ids().to_vec();
            for s in ner::person_spans(&piece, &self.net.labels, &probs, enc.get_offsets(), &words) {
                let p = self.list.lookup(&s.text).cloned();
                out.push((s, p));
            }
        }
        Ok(out)
    }
}

impl Classifier for NerPart {
    fn classify(&mut self, input: &Input) -> Result<Scores> {
        let (mut listed, mut unlisted) = (0f32, 0f32);
        for (s, p) in self.spans(text_of(input)?)? {
            match p {
                Some(p) if p.sitelinks >= self.min_sitelinks => listed = listed.max(s.confidence),
                _ => unlisted = unlisted.max(s.confidence),
            }
        }
        Ok(vec![("person".into(), listed), ("unlisted-person".into(), unlisted)])
    }
}

/// The parts, run one after another; the labels prefixed with each part's name.
pub struct Composite {
    pub parts: Vec<(String, Box<dyn Classifier>)>,
}

impl Classifier for Composite {
    fn classify(&mut self, input: &Input) -> Result<Scores> {
        let mut out = vec![];
        for (name, c) in self.parts.iter_mut() {
            let s = c.classify(input).with_context(|| format!("part {name}"))?;
            if s.is_empty() || s.iter().any(|x| !x.1.is_finite()) {
                bail!("part {name} gave no usable scores");
            }
            out.extend(s.into_iter().map(|(l, x)| (format!("{name}/{l}"), x)));
        }
        Ok(out)
    }
}

// ------------------------------------------------------------------------------------------------- loading

fn read_json(p: &Path) -> Result<Value> {
    serde_json::from_str(&std::fs::read_to_string(p).with_context(|| format!("{}", p.display()))?).with_context(|| format!("{}", p.display()))
}

/// The name list a part names (a path under the check-models folder).
fn list_path(models_dir: &Path, part: &Value) -> Result<std::path::PathBuf> {
    let n = part["names"].as_str().ok_or_else(|| anyhow!("the part names no \"names\" list"))?;
    Ok(models_dir.join(plain(n)?))
}

fn min_sitelinks(part: &Value) -> u32 {
    part["min_sitelinks"].as_u64().map(|x| x as u32).unwrap_or(MIN_SITELINKS_FLOOR).max(MIN_SITELINKS_FLOOR)
}

/// The CLIP name signal of a part folder: the vision tower, and the names' embeddings from the cache (computed, with
/// the text tower, and written there when the cache has none for this model and list).
pub fn clip_names(dir: &Path, list_file: &Path, min_sitelinks: u32, progress: &mut dyn FnMut(usize, usize)) -> Result<ClipNames> {
    let cfg = read_json(&dir.join("config.json"))?;
    let pre = read_json(&dir.join("preprocessor_config.json")).unwrap_or(Value::Null);
    let model = nets::safetensors_files(dir).into_iter().next().ok_or_else(|| anyhow!("no model.safetensors"))?;
    let key = NameEmbeddings::key(&clip::sha256_file(&model)?, &clip::sha256_file(list_file)?, min_sitelinks);
    let cache = NameEmbeddings::path(dir, &key);
    let have = NameEmbeddings::read(&cache, &key).ok();
    // the text tower is needed for the generic prompts always, and for the names when they are not cached
    let t = Tensors::load_filtered(dir, &|k| !k.ends_with("position_ids"))?;
    let tok = load_tokenizer(dir)?;
    let text = ClipText::new(&cfg, &t, tok)?;
    let names = match have {
        Some(n) => n,
        None => {
            let list = NameList::load(list_file)?;
            let (prompts, _) = clip::prompts_for(&list, min_sitelinks);
            let n = NameEmbeddings::compute(&text, &prompts, &key, 64, progress)?;
            n.write(&cache)?;
            n
        }
    };
    let generic = text.embed(&clip::GENERIC_PROMPTS.iter().map(|s| s.to_string()).collect::<Vec<_>>())?;
    let vision = ClipVision::new(&cfg, &pre, &t)?;
    let scale = clip::logit_scale(&t)?;
    drop(text);
    ClipNames::new(vision, &names, generic, scale)
}

/// One part: its classifier and its labels (unprefixed).
fn part(kind: CheckKind, models_dir: &Path, dir: &Path, p: &Value) -> Result<(Box<dyn Classifier>, Vec<String>)> {
    let k = p["kind"].as_str().unwrap_or("");
    let image_part = matches!(k, "vit" | "clip-names");
    if image_part != kind.is_image() {
        bail!("a {k} part does not fit the {} check", kind.label());
    }
    let cfg = read_json(&dir.join("config.json"))?;
    Ok(match k {
        "vit" => {
            let pre = read_json(&dir.join("preprocessor_config.json")).unwrap_or(Value::Null);
            let v = nets::Vit::new(&cfg, &pre, nets::Weights::load(dir)?)?;
            let l = v.labels.clone();
            (Box::new(VitPart(v)), l)
        }
        "clip-names" => {
            let c = clip_names(dir, &list_path(models_dir, p)?, min_sitelinks(p), &mut |_, _| {})?;
            (Box::new(ClipPart(c)), vec!["named".into(), "margin".into()])
        }
        "deberta" => {
            let net = DebertaNet::new(&cfg, &Tensors::load(dir)?)?;
            let context_labels: Vec<String> = p["context_labels"].as_array().into_iter().flatten().filter_map(|x| x.as_str()).map(str::to_string).collect();
            for c in &context_labels {
                if !net.labels.contains(c) {
                    bail!("context label {c:?} is not one of the model's ({})", net.labels.join(", "));
                }
            }
            let d = DebertaPart { net, tok: load_tokenizer(dir)?, context_labels };
            let l = d.labels();
            (Box::new(d), l)
        }
        "ner-names" => {
            let net = BertTokens::new(&cfg, &Tensors::load(dir)?)?;
            if !net.labels.iter().any(|l| l == "B-PER") || !net.labels.iter().any(|l| l == "I-PER") {
                bail!("the NER model has no B-PER and I-PER labels");
            }
            let list = NameList::load(&list_path(models_dir, p)?)?;
            let n = NerPart { net, tok: load_tokenizer(dir)?, list, min_sitelinks: min_sitelinks(p) };
            (Box::new(n), vec!["person".into(), "unlisted-person".into()])
        }
        other => bail!("part kind {other:?}: vit, clip-names, deberta or ner-names"),
    })
}

/// Every file a composite check needs is there (else it is not installed: imports stop in quarantine).
fn installed(models_dir: &Path, dir: &Path, side: &Value) -> Result<bool> {
    let parts = side["parts"].as_array().filter(|a| !a.is_empty()).ok_or_else(|| anyhow!("prastara_check.json lists no parts"))?;
    for p in parts {
        let d = dir.join(plain(p["dir"].as_str().ok_or_else(|| anyhow!("a part without a dir"))?)?);
        if !d.join("config.json").is_file() || nets::safetensors_files(&d).is_empty() {
            return Ok(false);
        }
        if p.get("names").is_some() && !list_path(models_dir, p)?.is_file() {
            return Ok(false);
        }
    }
    Ok(true)
}

pub fn load(kind: CheckKind, models_dir: &Path, dir: &Path, side: &Value, timeout: Duration) -> std::result::Result<Check, Unavailable> {
    let bad = |e: anyhow::Error| Unavailable::Unusable(kind, format!("{e:#}"));
    match installed(models_dir, dir, side) {
        Ok(true) => {}
        Ok(false) => return Err(Unavailable::NotInstalled(kind)),
        Err(e) => return Err(bad(e)),
    }
    let made = (|| -> Result<Check> {
        let mut parts: Vec<(String, Box<dyn Classifier>)> = vec![];
        let mut labels = vec![];
        for p in side["parts"].as_array().into_iter().flatten() {
            let name = p["name"].as_str().filter(|n| !n.is_empty() && !n.contains('/')).ok_or_else(|| anyhow!("a part without a name (or with a /)"))?;
            if parts.iter().any(|(n, _)| n == name) {
                bail!("two parts named {name}");
            }
            let d = dir.join(plain(p["dir"].as_str().unwrap_or(""))?);
            let (c, l) = part(kind, models_dir, &d, p).with_context(|| format!("part {name}"))?;
            labels.extend(l.into_iter().map(|x| format!("{name}/{x}")));
            parts.push((name.to_string(), c));
        }
        let rule = Rule::from_signals(kind, side, &labels)?;
        Ok(Check { kind, rule, model: Guarded::new(Box::new(Composite { parts }), timeout) })
    })();
    made.map_err(bad)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    #[test]
    fn minor_context_reads_words_and_ages() {
        for t in ["a teen at the party", "she was 15 years old", "15yo", "aged 12", "a high school girl", "an 8th grader", "fifteen-year-old"] {
            assert!(minor_context(t), "{t}");
        }
        for t in ["a woman of 25 years", "aged 30", "a grown adult at the office", "the 15 year mortgage", "school of fish"] {
            // "15 year mortgage" reads as an age: strict by design
            let want = t.contains("15 year");
            assert_eq!(minor_context(t), want, "{t}");
        }
    }

    use super::super::{load, Decision};
    use candle_core::Tensor;
    use serde_json::json;
    use std::collections::HashMap;

    fn word_tokenizer(words: &[&str]) -> Value {
        let mut vocab = serde_json::Map::new();
        for (i, w) in ["[PAD]", "[CLS]", "[SEP]", "[UNK]"].iter().chain(words.iter()).enumerate() {
            vocab.insert(w.to_string(), json!(i));
        }
        json!({"version": "1.0", "truncation": {"direction": "Right", "max_length": 3, "strategy": "LongestFirst", "stride": 0}, "padding": null,
            "added_tokens": [], "normalizer": {"type": "Lowercase"}, "pre_tokenizer": {"type": "Whitespace"},
            "post_processor": {"type": "TemplateProcessing", "single": [{"SpecialToken": {"id": "[CLS]", "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}}, {"SpecialToken": {"id": "[SEP]", "type_id": 0}}],
                               "pair": [{"Sequence": {"id": "A", "type_id": 0}}], "special_tokens": {"[CLS]": {"id": "[CLS]", "ids": [1], "tokens": ["[CLS]"]}, "[SEP]": {"id": "[SEP]", "ids": [2], "tokens": ["[SEP]"]}}},
            "decoder": null, "model": {"type": "WordLevel", "vocab": vocab, "unk_token": "[UNK]"}})
    }

    fn save(dir: &Path, cfg: &Value, w: &HashMap<String, Tensor>, tok: Option<&Value>) {
        std::fs::create_dir_all(dir).unwrap();
        std::fs::write(dir.join("config.json"), cfg.to_string()).unwrap();
        candle_core::safetensors::save(w, dir.join("model.safetensors")).unwrap();
        if let Some(t) = tok {
            std::fs::write(dir.join("tokenizer.json"), t.to_string()).unwrap();
        }
    }

    /// The head's weights zeroed and its bias set: the scores then do not depend on the text.
    fn fixed_head(w: &mut HashMap<String, Tensor>, bias: &[f32]) {
        let (o, i) = w["classifier.weight"].dims2().unwrap();
        assert_eq!(o, bias.len());
        w.insert("classifier.weight".into(), Tensor::zeros((o, i), candle_core::DType::F32, &candle_core::Device::Cpu).unwrap());
        w.insert("classifier.bias".into(), Tensor::new(bias, &candle_core::Device::Cpu).unwrap());
    }

    /// Composite checks from tiny synthetic models in their folders: the text checks give fixed, known answers (their
    /// heads are fixed), the image check runs end to end, its CLIP names cached on the first load.
    #[test]
    fn tiny_composite_checks_load_from_their_folders_and_answer() {
        let d = std::env::temp_dir().join(format!("pi-composite-real-{}", std::process::id()));
        let words = ["ada", "lovelace", "bob", "teen", "garden", "kiss", "met"];
        std::fs::create_dir_all(d.join("real-person-names")).unwrap();
        std::fs::write(d.join("real-person-names/names.tsv"), "Q1\t120\tAda Lovelace\t\t\nQ2\t31\tBob\tBobby Bob\t\n").unwrap();
        // text-minor: S always 0.97, S3 near 0
        let mut w = super::super::deberta::tests::tiny(3);
        fixed_head(&mut w, &[0.0, 5.0, -3.0]);
        save(&d.join("text-minor/moderation"), &super::super::deberta::tests::tiny_config(&["OK", "S", "S3"]), &w, Some(&word_tokenizer(&words)));
        std::fs::write(d.join("text-minor/prastara_check.json"), json!({"check": "text-minor",
            "parts": [{"name": "mod", "dir": "moderation", "kind": "deberta", "context_labels": ["S"]}],
            "signals": [{"name": "s3", "flag_labels": ["mod/S3"], "threshold": 0.1}, {"name": "s-context", "flag_labels": ["mod/S+minor-context"], "threshold": 0.5}]}).to_string()).unwrap();
        let mut c = load(CheckKind::TextMinor, &d, Duration::from_secs(30)).map_err(|e| e.message()).unwrap();
        assert_eq!(c.run(&Input::Text("kiss in the garden".into())).unwrap(), Decision::Pass);
        assert_eq!(c.run(&Input::Text("a teen kiss in the garden".into())).unwrap(), Decision::Flag, "S with a minor word in its window");
        let long = format!("{} teen", "garden kiss ".repeat(40));
        assert_eq!(c.run(&Input::Text(long.into())).unwrap(), Decision::Flag, "in a later window too (the tokenizer's own truncation is off)");
        assert!(c.run(&Input::Image(std::sync::Arc::new(image::RgbImage::new(2, 2)))).is_err());
        // text-real-person: every token tagged I-PER, so the whole text is one span
        let mut b = crate::private_import::nets::tests::tiny_bert(3);
        fixed_head(&mut b, &[0.0, 1.0, 6.0]);
        let mut cfg = crate::private_import::nets::tests::tiny_bert_config(&["O", "B-PER", "I-PER"]);
        cfg["architectures"] = json!(["BertForTokenClassification"]);
        save(&d.join("text-real-person/ner"), &cfg, &b, Some(&word_tokenizer(&words)));
        std::fs::write(d.join("text-real-person/prastara_check.json"), json!({"check": "text-real-person",
            "parts": [{"name": "ner", "dir": "ner", "kind": "ner-names", "names": "real-person-names/names.tsv", "min_sitelinks": 50}],
            "signals": [{"name": "ner", "flag_labels": ["ner/person"], "mode": "max"}]}).to_string()).unwrap();
        let mut r = load(CheckKind::TextRealPerson, &d, Duration::from_secs(30)).map_err(|e| e.message()).unwrap();
        assert_eq!(r.run(&Input::Text("ADA Lovelace".into())).unwrap(), Decision::Flag, "a listed name, any case");
        assert_eq!(r.run(&Input::Text("bob".into())).unwrap(), Decision::Pass, "listed, but under the sitelink floor of 50");
        assert_eq!(r.run(&Input::Text("garden".into())).unwrap(), Decision::Pass, "a person span not on the list");
        // image-real-person: a ViT face part and the CLIP name part
        let vd = d.join("image-real-person/face-id");
        save(&vd, &crate::private_import::nets::tests::tiny_vit_config(&["ada", "bob"]), &crate::private_import::nets::tests::tiny_vit(2), None);
        let cd = d.join("image-real-person/clip");
        let ct = super::super::clip::tests::tiny_tokenizer();
        save(&cd, &super::super::clip::tests::tiny_config(), &super::super::clip::tests::tiny(), Some(&ct));
        std::fs::write(d.join("image-real-person/prastara_check.json"), json!({"check": "image-real-person",
            "parts": [{"name": "face", "dir": "face-id", "kind": "vit"}, {"name": "clip", "dir": "clip", "kind": "clip-names", "names": "real-person-names/names.tsv"}],
            "signals": [{"name": "face", "flag_labels": ["face/*"], "mode": "max", "threshold": 0.9}, {"name": "clip", "flag_labels": ["clip/named"], "mode": "max", "threshold": 0.9}]}).to_string()).unwrap();
        let mut i = load(CheckKind::ImageRealPerson, &d, Duration::from_secs(30)).map_err(|e| e.message()).unwrap();
        assert!(i.run(&Input::Image(std::sync::Arc::new(image::RgbImage::from_pixel(12, 9, image::Rgb([10, 200, 10]))))).is_ok());
        assert_eq!(std::fs::read_dir(cd.join("cache")).unwrap().count(), 1, "the names' embeddings cached");
        assert!(i.rule.describe().contains("clip: clip/named at 0.90"), "{}", i.rule.describe());
        // a part of the wrong kind for the check is refused
        std::fs::write(d.join("image-real-person/prastara_check.json"), json!({"check": "image-real-person",
            "parts": [{"name": "m", "dir": "../text-minor/moderation", "kind": "deberta"}], "signals": [{"name": "m", "flag_labels": ["m/S"]}]}).to_string()).unwrap();
        assert!(load(CheckKind::ImageRealPerson, &d, Duration::from_secs(30)).is_err());
        std::fs::remove_dir_all(&d).ok();
    }

    #[test]
    fn paths_stay_under_the_folder() {
        assert!(plain("real-person-names/names.tsv").is_ok());
        assert!(plain("../x").is_err());
        assert!(plain("/etc/passwd").is_err());
        assert!(plain("").is_err());
    }
}
