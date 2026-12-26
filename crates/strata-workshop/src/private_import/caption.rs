//! Pictures without captions, captioned for Mula Drishti (`private-data --from-import <name> --drishti`).
//!
//! The source is a **released private import** (`<private>/datasets/<name>/`): its pictures already passed every
//! import check (the blocklist, the image minor-safety check, the age estimate, the real-person check). Its
//! attestation is the one the import recorded on its card (adults only, consent, origin), so no new `SOURCE.toml` is
//! needed; a folder that is not such a release is refused.
//!
//! Each picture of the manifest that has no pair yet is described by a local model marked private, uncensored or
//! abliterated that reads images (the private-data describing request, [`pd::DESCRIBE`]), through the server on this
//! machine with `strata_local_only`. The fixed gates, which cannot be switched off:
//! - the model's `age_assessment` must be `adult`: `minor` deletes the picture from the dataset and blocks its hash;
//!   `uncertain` or no answer drops the pair and blocks its hash;
//! - the description and its tags go through the minor-safety word rules ([`strata_safety::check`]): a match deletes
//!   the picture and blocks its hash;
//! - a description the model says names a real person (`real_person_named`) drops the pair;
//! - the description, as the caption, goes through the installed text check models: a **text-minor** flag deletes the
//!   picture and blocks its hash (as an import minor flag: unlinked, removed from the manifest, audited by hash and
//!   reason only); a **text-real-person** flag drops the pair. A check that fails drops the pair (fail closed); a
//!   check model that is not installed refuses the run before the model is asked anything.
//!
//! What passes is a row of `drishti.jsonl` in exactly the import's format (the image path relative to the dataset
//! folder, `"private": true`), merged with the rows already there. `drishti-captions.json` (0600) keeps which pictures
//! are done (hashes and outcomes only), so a stopped run resumes where it stopped and a second run asks nothing again.
//! Pictures that stay in the dataset but get no pair (an `uncertain` age above all) are listed in `drishti-refused.csv`
//! (`sha256,file,reason`), so the owner can see which ones were kept out; deleted pictures are not listed.
//! The card gets a "Drishti captions" section with counts only.

use std::collections::{BTreeMap, BTreeSet};
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{anyhow, bail, Context, Result};
use serde_json::{json, Value};

use super::checks::{Check, CheckKind, Decision, Input, Unavailable};
use super::{create_private, drishti, Audit, AUDIT, DATASETS, DRISHTI};
use crate::private_data::{self as pd, Blocklist};

/// The resume state in the dataset folder: which pictures are done (by hash), and the counts.
pub const STATE: &str = "drishti-captions.json";
/// The pictures kept in the dataset but left out of Drishti (an age not assessed as adult, a real person, a failed
/// check, …), one row each: `sha256,file,reason` (0600, rewritten whole after each picture).
pub const REFUSED: &str = "drishti-refused.csv";
const LOCK: &str = ".drishti-captions.lock";
const CARD_BEGIN: &str = "<!-- drishti-captions -->";
const CARD_END: &str = "<!-- /drishti-captions -->";

/// The outcomes, as the state, the card and the audit log say them.
pub mod outcome {
    pub const PAIRED: &str = "paired";
    /// deleted from the dataset (a minor flag), hash blocked
    pub const AGE_MINOR: &str = "age_minor";
    pub const MINOR_RULES: &str = "minor_text_rules";
    pub const TEXT_MINOR: &str = "flagged_text_minor";
    pub const BLOCKLISTED: &str = "blocklisted";
    /// the pair dropped, hash blocked
    pub const AGE_NOT_ADULT: &str = "age_not_adult";
    /// the pair dropped
    pub const REAL_PERSON_NAMED: &str = "real_person_named";
    pub const TEXT_REAL_PERSON: &str = "flagged_text_real_person";
    pub const CHECK_FAILED: &str = "check_failed";
    pub const UNREADABLE: &str = "unreadable";

    /// Whether the picture was deleted from the dataset (and its hash blocked).
    pub fn deletes(o: &str) -> bool {
        matches!(o, AGE_MINOR | MINOR_RULES | TEXT_MINOR | BLOCKLISTED)
    }
}

/// The model that describes the pictures: [`pd::Local`] (the server on this machine), or a stand-in in tests.
pub trait Writer {
    fn name(&self) -> &str;
    /// The describing request's reply for one picture.
    fn describe(&self, mime: &str, bytes: &[u8], temperature: f64) -> Result<String>;
}

impl Writer for pd::Local {
    fn name(&self) -> &str {
        &self.model
    }
    fn describe(&self, mime: &str, bytes: &[u8], temperature: f64) -> Result<String> {
        self.ask(pd::SYSTEM, pd::DESCRIBE, Some((mime, bytes)), temperature, 2048)
    }
}

#[derive(Debug, Clone)]
pub struct Settings {
    /// the private root (`<data>/private`)
    pub root: PathBuf,
    /// the released import: `<root>/datasets/<name>`
    pub name: String,
    /// the user turn of every pair (default "Describe this image.")
    pub prompt: String,
    pub temperature: f64,
    /// one check of one caption at most this long
    pub timeout: Duration,
}

impl Settings {
    pub fn new(root: PathBuf, name: &str) -> Settings {
        Settings { root, name: name.into(), prompt: drishti::DEFAULT_PROMPT.into(), temperature: 0.4, timeout: Duration::from_secs(120) }
    }
    pub fn dataset(&self) -> PathBuf {
        self.root.join(DATASETS).join(&self.name)
    }
    /// The prompt from a `[drishti]` table (`prompt = "..."`), as the import reads it.
    pub fn prompt_from_toml(&mut self, text: &str) -> Result<()> {
        self.prompt = drishti::Config::from_source(text)?.prompt;
        Ok(())
    }
}

/// A released private import, as its card and the audit log recorded it.
#[derive(Debug, Clone, PartialEq)]
pub struct Released {
    pub dir: PathBuf,
    pub import: String,
    pub origin: String,
}

/// The released private import `name`, or the refusal: it must be `<root>/datasets/<name>/` (a folder, not a link),
/// with the import's private card (adults only and consent attested), its manifest of private rows, and the import's
/// release in the audit log.
pub fn released(root: &Path, name: &str) -> Result<Released> {
    pd::check_name(name)?;
    let dir = root.join(DATASETS).join(name);
    let refuse = |why: &str| anyhow!("{}: refused, not a released private import ({why}); caption only a dataset that \
                                       private-import released", dir.display());
    if !std::fs::symlink_metadata(&dir).is_ok_and(|m| m.is_dir()) {
        return Err(refuse("no such folder"));
    }
    let card = std::fs::read_to_string(dir.join(pd::CARD)).map_err(|_| refuse("no card"))?;
    if !card.starts_with(pd::CARD_MARK) || !card.contains("Imported by Prastara's Workshop") {
        return Err(refuse("its card is not a private import's"));
    }
    if !card.lines().any(|l| l == "- adults only: attested") || !card.lines().any(|l| l == "- consent: attested") {
        return Err(refuse("its card records no attestation"));
    }
    let field = |k: &str| card.lines().find_map(|l| l.strip_prefix(k)).map(str::trim).map(str::to_string);
    let import = field("- import: `").map(|s| s.trim_end_matches('`').to_string()).filter(|s| super::check_id(s).is_ok())
        .ok_or_else(|| refuse("its card names no import"))?;
    let origin = field("- origin (the owner's words): ").filter(|o| !o.is_empty()).ok_or_else(|| refuse("its card records no origin"))?;
    let manifest = std::fs::read_to_string(dir.join("manifest.jsonl")).map_err(|_| refuse("no manifest"))?;
    for l in manifest.lines().filter(|l| !l.trim().is_empty()) {
        let v: Value = serde_json::from_str(l).map_err(|_| refuse("its manifest is not JSONL"))?;
        if v["private"] != true || v["import"].as_str() != Some(import.as_str()) {
            return Err(refuse("its manifest rows are not this import's private rows"));
        }
    }
    let audit = std::fs::read_to_string(root.join(AUDIT)).unwrap_or_default();
    let logged = audit.lines().filter_map(|l| serde_json::from_str::<Value>(l).ok())
        .any(|v| v["event"] == "release" && v["import"].as_str() == Some(import.as_str()));
    if !logged {
        return Err(refuse("the audit log has no release of it"));
    }
    Ok(Released { dir, import, origin })
}

/// What a run did (counts only; the totals are the dataset's, over every run).
#[derive(Debug, Default, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Counts {
    /// image rows in the manifest at the start
    pub images: usize,
    /// pictures the model described (every run)
    pub described: usize,
    /// pairs this captioning wrote (every run)
    pub pairs: usize,
    /// pictures done, by outcome other than paired (every run)
    pub dropped: BTreeMap<String, usize>,
    /// pictures deleted from the dataset as minor flags (every run; their hashes blocked)
    pub deleted: usize,
    /// this run: pictures skipped as done or already paired
    #[serde(default)]
    pub skipped: usize,
    /// this run: pictures the model gave no usable answer for (not done; a resume asks again)
    #[serde(default)]
    pub unusable: usize,
}

#[derive(Debug, Default, Clone, serde::Serialize, serde::Deserialize)]
struct State {
    /// picture sha256 -> outcome
    done: BTreeMap<String, String>,
    counts: Counts,
    /// the model of each run (names only)
    #[serde(default)]
    writers: BTreeSet<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Outcome {
    Done(Counts),
    /// stopped (by the owner, or a check model that broke); what was done is kept and a resume goes on
    Stopped { reason: String, counts: Counts },
}

/// One image row of the manifest.
#[derive(Debug, Clone)]
struct Pic {
    sha: String,
    /// `files/<sha>.<ext>`
    file: String,
}

fn manifest_images(manifest: &str) -> Vec<Pic> {
    manifest.lines().filter_map(|l| serde_json::from_str::<Value>(l).ok()).filter(|v| v["kind"] == "image").filter_map(|v| {
        let sha = v["sha256"].as_str()?.to_string();
        let file = v["file"].as_str()?.to_string();
        let ext = file.strip_prefix(&format!("files/{sha}."))?;
        let ok = sha.len() == 64 && sha.chars().all(|c| c.is_ascii_hexdigit()) && !ext.is_empty() && ext.len() <= 8
            && ext.chars().all(|c| c.is_ascii_alphanumeric());
        ok.then_some(Pic { sha, file })
    }).collect()
}

/// A file written whole or not at all (0600, a temporary beside it renamed over it).
fn write_atomic(p: &Path, bytes: &[u8]) -> Result<()> {
    let tmp = p.with_file_name(format!(".{}.tmp", p.file_name().and_then(|n| n.to_str()).unwrap_or("file")));
    let mut f = create_private(&tmp)?;
    f.write_all(bytes)?;
    f.sync_all().ok();
    drop(f);
    std::fs::rename(&tmp, p).with_context(|| format!("{}", p.display()))
}

/// The dataset folder held by one run at a time (released when the run ends, a crash included).
struct Lock {
    _f: std::fs::File,
}

fn lock(dir: &Path) -> Result<Lock> {
    let f = std::fs::OpenOptions::new().create(true).truncate(false).write(true).open(dir.join(LOCK))?;
    #[cfg(unix)]
    {
        use std::os::unix::io::AsRawFd as _;
        if unsafe { libc::flock(f.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } != 0 {
            bail!("{}: another captioning of this dataset is running", dir.display());
        }
    }
    Ok(Lock { _f: f })
}

struct Run {
    rel: Released,
    audit: Audit,
    block: Blocklist,
    state: State,
    /// the drishti.jsonl rows (old and new), in order
    rows: Vec<String>,
    /// pictures with a row
    paired: BTreeSet<String>,
    manifest: String,
    manifest_changed: bool,
}

impl Run {
    fn finish(&mut self, sha: &str, o: &str) {
        self.state.done.insert(sha.to_string(), o.to_string());
        if o != outcome::PAIRED {
            *self.state.counts.dropped.entry(o.to_string()).or_default() += 1;
        }
    }

    /// The pair dropped and the hash blocked (the picture stays: it passed the import's image checks).
    fn drop_and_block(&mut self, p: &Pic, o: &str) -> Result<()> {
        self.block.block(&p.sha, &format!("caption_{o}"))?;
        self.audit.log(&self.rel.import, "caption_blocked", json!({"sha256": p.sha, "reason": o}))?;
        self.finish(&p.sha, o);
        Ok(())
    }

    /// As an import minor flag: the picture unlinked, out of the manifest and drishti.jsonl, its hash blocked, logged
    /// with the hash and the reason only.
    fn delete(&mut self, p: &Pic, o: &str) -> Result<()> {
        let f = self.rel.dir.join(&p.file);
        match std::fs::remove_file(&f) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(e).with_context(|| format!("deleting a flagged picture {}", p.sha)),
        }
        self.block.block(&p.sha, &format!("caption_{o}"))?;
        let before = self.manifest.lines().count();
        self.manifest = self.manifest.lines().filter(|l| !serde_json::from_str::<Value>(l).is_ok_and(|v| v["sha256"].as_str() == Some(p.sha.as_str())))
            .map(|l| format!("{l}\n")).collect();
        self.manifest_changed |= self.manifest.lines().count() != before;
        let file = p.file.clone();
        self.rows.retain(|r| !serde_json::from_str::<Value>(r).is_ok_and(|v| v["images"].as_array().is_some_and(|a| a.iter().any(|x| x.as_str() == Some(file.as_str())))));
        self.paired.remove(&p.file);
        self.audit.log(&self.rel.import, "delete", json!({"sha256": p.sha, "reason": format!("caption_{o}")}))?;
        self.state.counts.deleted += 1;
        self.finish(&p.sha, o);
        Ok(())
    }

    /// The state, drishti.jsonl and the manifest written (each whole or not at all).
    fn flush(&mut self) -> Result<()> {
        let dir = self.rel.dir.clone();
        if self.manifest_changed {
            write_atomic(&dir.join("manifest.jsonl"), self.manifest.as_bytes())?;
            self.manifest_changed = false;
        }
        if self.rows.is_empty() {
            if dir.join(DRISHTI).exists() {
                write_atomic(&dir.join(DRISHTI), b"")?;
            }
        } else {
            write_atomic(&dir.join(DRISHTI), self.rows.iter().map(|r| format!("{r}\n")).collect::<String>().as_bytes())?;
        }
        write_atomic(&dir.join(REFUSED), self.refused_csv().as_bytes())?;
        write_atomic(&dir.join(STATE), serde_json::to_string_pretty(&self.state)?.as_bytes())
    }

    /// The kept-but-refused pictures as CSV: still in the manifest, done, not paired and not deleted.
    fn refused_csv(&self) -> String {
        let files: BTreeMap<String, String> = manifest_images(&self.manifest).into_iter().map(|p| (p.sha, p.file)).collect();
        let mut out = String::from("sha256,file,reason\n");
        for (sha, o) in &self.state.done {
            if o == outcome::PAIRED || outcome::deletes(o) {
                continue;
            }
            if let Some(f) = files.get(sha) {
                // the hash is hex, the file `files/<hex>.<alnum>` and the reason an outcome name: nothing to quote
                out.push_str(&format!("{sha},{f},{o}\n"));
            }
        }
        out
    }

    fn card(&self, stopped: Option<&str>) -> Result<()> {
        let p = self.rel.dir.join(pd::CARD);
        let old = std::fs::read_to_string(&p)?;
        let kept = match (old.find(CARD_BEGIN), old.find(CARD_END)) {
            (Some(a), Some(b)) if b > a => format!("{}{}", &old[..a], old[b + CARD_END.len()..].trim_start_matches('\n')),
            _ => old,
        };
        let c = &self.state.counts;
        let label = |o: &str| match o {
            outcome::AGE_MINOR => "age assessed as minor (picture deleted, hash blocked)",
            outcome::MINOR_RULES => "description matched the minor-safety rules (picture deleted, hash blocked)",
            outcome::TEXT_MINOR => "caption flagged by the text minor-safety check (picture deleted, hash blocked)",
            outcome::BLOCKLISTED => "on the blocklist (picture deleted)",
            outcome::AGE_NOT_ADULT => "age not assessed as adult (pair dropped, hash blocked)",
            outcome::REAL_PERSON_NAMED => "the model said it names a real person (pair dropped)",
            outcome::TEXT_REAL_PERSON => "caption flagged by the text real-person check (pair dropped)",
            outcome::CHECK_FAILED => "a check failed (pair dropped)",
            outcome::UNREADABLE => "picture missing or changed (pair dropped)",
            _ => "other",
        };
        let mut o = format!("{CARD_BEGIN}\n## Drishti captions (vision)\n\nPictures without a caption, described by the local private \
            model{} ({}) with the fixed Drishti prompt, each caption through the minor-safety rules and the text check models; \
            the pairs are in `{DRISHTI}`.\n\n| | |\n|---|---:|\n| Pictures in the manifest | {} |\n| Pictures described | {} |\n\
            | Pairs written | {} |\n| Pairs in `{DRISHTI}` (all) | {} |\n| Pictures deleted (minor flags; hashes blocked) | {} |\n",
            if self.state.writers.len() > 1 { "s" } else { "" },
            self.state.writers.iter().map(|w| format!("**{}**", w.replace(['|', '\n'], " "))).collect::<Vec<_>>().join(", "),
            c.images, c.described, c.pairs, self.rows.len(), c.deleted);
        o.push_str("\n| Left out | Pictures |\n|---|---:|\n");
        if c.dropped.is_empty() { o.push_str("| none | 0 |\n"); }
        for (k, n) in &c.dropped {
            o.push_str(&format!("| {} | {n} |\n", label(k)));
        }
        if let Some(r) = stopped {
            o.push_str(&format!("\nThe last run stopped early ({}); run it again to go on.\n", r.replace('\n', " ")));
        }
        o.push_str(CARD_END);
        o.push('\n');
        let mut out = kept.trim_end_matches('\n').to_string();
        out.push_str("\n\n");
        out.push_str(&o);
        write_atomic(&p, out.as_bytes())
    }

    /// One text check of the caption: Ok(None) passed, Ok(Some(outcome)) not passed, Err a check model that broke.
    fn text_check(&self, c: &mut Check, caption: &str) -> std::result::Result<Option<&'static str>, String> {
        match c.run(&Input::Text(caption.into())) {
            Ok(Decision::Pass) | Ok(Decision::NoPerson) => Ok(None),
            Ok(Decision::Flag) if c.kind == CheckKind::TextMinor => Ok(Some(outcome::TEXT_MINOR)),
            Ok(Decision::Flag) => Ok(Some(outcome::TEXT_REAL_PERSON)),
            Err(_) if c.model.broken() => Err(format!("the {} check model did not answer in time; the run stopped (run it again to go on)", c.kind.label())),
            Err(_) => Ok(Some(outcome::CHECK_FAILED)),
        }
    }
}

/// Caption the released import's pictures that have no pair yet (see the module's docs). `loader` gives the text
/// check models (the installed ones, or fakes in tests); `progress(done, total, message)`.
pub fn run(s: &Settings, writer: &dyn Writer, loader: &mut dyn FnMut(CheckKind) -> std::result::Result<Check, Unavailable>,
           progress: &mut dyn FnMut(usize, usize, &str), stop: &dyn Fn() -> bool) -> Result<Outcome> {
    pd::refuse_remote_name(writer.name())?;
    if s.prompt.trim().is_empty() || s.prompt.chars().count() > 2_000 {
        bail!("the Drishti prompt is 1 to 2,000 characters");
    }
    let rel = released(&s.root, &s.name)?;
    // the text check models first: one missing refuses the run before anything is asked
    let mut checks = vec![];
    let mut missing = vec![];
    for k in [CheckKind::TextMinor, CheckKind::TextRealPerson] {
        match loader(k) {
            Ok(c) => checks.push(c),
            Err(e) => missing.push(e.message().replace("nothing is released", "nothing is captioned")),
        }
    }
    if !missing.is_empty() {
        bail!("{}", missing.join("; "));
    }
    let _lock = lock(&rel.dir)?;
    let audit = Audit::open(&s.root)?;
    let block = Blocklist::open(&s.root)?;
    let mut state: State = std::fs::read_to_string(rel.dir.join(STATE)).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or_default();
    state.counts.skipped = 0;
    state.counts.unusable = 0;
    state.writers.insert(writer.name().to_string());
    let manifest = std::fs::read_to_string(rel.dir.join("manifest.jsonl"))?;
    let pics = manifest_images(&manifest);
    state.counts.images = pics.len();
    // the rows there already (the import's own pairs, earlier runs): kept, each picture's still in the dataset
    let rows: Vec<String> = std::fs::read_to_string(rel.dir.join(DRISHTI)).unwrap_or_default().lines()
        .filter(|l| serde_json::from_str::<Value>(l).is_ok()).map(str::to_string).collect();
    let paired: BTreeSet<String> = rows.iter().filter_map(|r| serde_json::from_str::<Value>(r).ok())
        .flat_map(|v| v["images"].as_array().cloned().unwrap_or_default()).filter_map(|x| x.as_str().map(str::to_string)).collect();
    let mut r = Run { rel: rel.clone(), audit, block, state, rows, paired, manifest, manifest_changed: false };
    r.audit.log(&rel.import, "caption_start", json!({"dataset": s.name, "images": pics.len(), "writer": writer.name()}))?;
    let total = pics.len();
    let mut stopped: Option<String> = None;
    for (n, p) in pics.iter().enumerate() {
        if stop() {
            stopped = Some("stopped by the owner".into());
            break;
        }
        if n % 8 == 0 {
            progress(n, total, &format!("{} of {total} pictures", n + 1));
            r.flush()?;
        }
        if r.state.done.contains_key(&p.sha) || r.paired.contains(&p.file) {
            r.state.counts.skipped += 1;
            continue;
        }
        if r.block.contains(&p.sha) {
            r.delete(p, outcome::BLOCKLISTED)?;
            continue;
        }
        let path = rel.dir.join(&p.file);
        let bytes = match std::fs::symlink_metadata(&path) {
            Ok(m) if m.is_file() => std::fs::read(&path).ok().filter(|b| pd::sha256_hex(b) == p.sha),
            _ => None,
        };
        let Some(bytes) = bytes else { r.finish(&p.sha, outcome::UNREADABLE); continue };
        let mime = match drishti::image_ext(&bytes) { "jpg" => "image/jpeg", "webp" => "image/webp", "png" => "image/png", _ => {
            r.finish(&p.sha, outcome::UNREADABLE);
            continue;
        } };
        let reply = writer.describe(mime, &bytes, s.temperature).or_else(|_| writer.describe(mime, &bytes, s.temperature));
        let Some(interp) = reply.ok().as_deref().and_then(pd::parse_interp) else {
            r.state.counts.unusable += 1;
            continue;
        };
        r.state.counts.described += 1;
        match pd::gate_of(&interp) {
            None => {}
            Some(pd::gate::AGE_MINOR) => { r.delete(p, outcome::AGE_MINOR)?; continue; }
            Some(pd::gate::MINOR_SAFETY) => { r.delete(p, outcome::MINOR_RULES)?; continue; }
            Some(_) => { r.drop_and_block(p, outcome::AGE_NOT_ADULT)?; continue; }
        }
        if interp.real_person {
            r.finish(&p.sha, outcome::REAL_PERSON_NAMED);
            continue;
        }
        let Some(caption) = drishti::clean_caption(&interp.description) else { r.state.counts.unusable += 1; continue };
        // the minor check first: a flag deletes the picture whatever the other check says
        let mut verdict = None;
        for c in checks.iter_mut() {
            match r.text_check(c, &caption) {
                Ok(None) => {}
                Ok(Some(o)) => { verdict = Some(o); break; }
                Err(why) => { stopped = Some(why); break; }
            }
        }
        if stopped.is_some() {
            break;
        }
        match verdict {
            Some(o) if outcome::deletes(o) => r.delete(p, o)?,
            Some(o) => r.finish(&p.sha, o),
            None => {
                r.rows.push(json!({"messages": [{"role": "user", "content": format!("<image>\n{}", s.prompt)}, {"role": "assistant", "content": caption}],
                                   "images": [p.file], "private": true}).to_string());
                r.paired.insert(p.file.clone());
                r.state.counts.pairs += 1;
                r.finish(&p.sha, outcome::PAIRED);
            }
        }
    }
    progress(total, total, "writing the pairs");
    r.flush()?;
    r.card(stopped.as_deref())?;
    let counts = r.state.counts.clone();
    r.audit.log(&rel.import, if stopped.is_some() { "caption_stopped" } else { "caption_done" },
                json!({"dataset": s.name, "counts": counts, "reason": stopped}))?;
    Ok(match stopped {
        Some(reason) => Outcome::Stopped { reason, counts },
        None => Outcome::Done(counts),
    })
}

#[cfg(all(test, unix))] // file modes and links
mod tests {
    //! Synthetic stand-ins only: solid-colour PNGs, invented descriptions, and fake check models that flag a caption
    //! by a stand-in word ("zebra" for the minor check, "statue" for the real-person check), never by content.
    use super::super::checks::tests::{fake, Fake};
    use super::super::{Settings as ImportSettings, Spec};
    use super::*;
    use std::cell::RefCell;

    const SOURCE: &str = "owner_attests_adults_only = true\nowner_attests_consent = true\norigin = \"synthetic test files\"\n";

    struct Scratch(PathBuf);

    impl Scratch {
        fn new(tag: &str) -> Scratch {
            let base = std::env::temp_dir().join(format!("pi-caption-{tag}-{}", std::process::id()));
            std::fs::remove_dir_all(&base).ok();
            std::fs::create_dir_all(base.join("src")).unwrap();
            Scratch(base)
        }
        fn root(&self) -> PathBuf {
            self.0.join("data/private")
        }
        fn set(&self) -> PathBuf {
            self.root().join("datasets/pics")
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            std::fs::remove_dir_all(&self.0).ok();
        }
    }

    fn png(rgb: [u8; 3]) -> Vec<u8> {
        let img = image::RgbImage::from_pixel(8, 8, image::Rgb(rgb));
        let mut out = std::io::Cursor::new(Vec::new());
        img.write_to(&mut out, image::ImageFormat::Png).unwrap();
        out.into_inner()
    }

    /// Every import check passes; the text checks flag by their stand-in words.
    fn checks(k: CheckKind) -> std::result::Result<Check, Unavailable> {
        let f = Fake::By(Box::new(move |i: &Input| {
            let t = match i { Input::Text(t) => t.to_string(), Input::Image(_) => String::new() };
            let hit = (k == CheckKind::TextMinor && t.contains("zebra")) || (k == CheckKind::TextRealPerson && t.contains("statue"));
            if k == CheckKind::Age {
                return vec![("18+".into(), 0.95), ("0-17".into(), 0.05), ("none".into(), 0.0)];
            }
            vec![("ok".into(), if hit { 0.1 } else { 0.95 }), ("flag".into(), if hit { 0.9 } else { 0.05 })]
        }));
        Ok(fake(k, f))
    }

    /// A released private import "pics" of these pictures (no captions), through the import itself.
    fn released_import(sc: &Scratch, pics: &[[u8; 3]]) {
        std::fs::write(sc.0.join("src").join(pd::SOURCE_FILE), SOURCE).unwrap();
        for (i, c) in pics.iter().enumerate() {
            std::fs::write(sc.0.join("src").join(format!("p{i}.png")), png(*c)).unwrap();
        }
        let mut s = ImportSettings::new(sc.root(), "pics", Spec::Folder(sc.0.join("src")));
        s.id = "pics-1".into();
        let out = super::super::run(&s, None, &mut checks, &mut |_, _| {}, &|| false).unwrap();
        assert!(matches!(out, super::super::Outcome::Released { .. }), "{out:?}");
    }

    /// A stand-in model: the reply for each picture by its colour; every call counted.
    struct Mock {
        by: Vec<([u8; 3], String)>,
        calls: RefCell<usize>,
    }

    impl Mock {
        fn new(by: &[([u8; 3], String)]) -> Mock {
            Mock { by: by.to_vec(), calls: RefCell::new(0) }
        }
    }

    impl Writer for Mock {
        fn name(&self) -> &str {
            "mula-abliterated"
        }
        fn describe(&self, mime: &str, bytes: &[u8], _t: f64) -> Result<String> {
            assert_eq!(mime, "image/png");
            *self.calls.borrow_mut() += 1;
            self.by.iter().find(|(c, _)| png(*c) == bytes).map(|(_, r)| r.clone()).ok_or_else(|| anyhow!("no such picture"))
        }
    }

    fn says(description: &str, age: &str, real: bool) -> String {
        json!({"description": description, "tags": ["square"], "age_assessment": age, "real_person_named": real}).to_string()
    }

    fn rows(sc: &Scratch) -> Vec<Value> {
        std::fs::read_to_string(sc.set().join(DRISHTI)).unwrap_or_default().lines().map(|l| serde_json::from_str(l).unwrap()).collect()
    }

    fn blocklist(sc: &Scratch) -> String {
        std::fs::read_to_string(sc.root().join(pd::BLOCKLIST)).unwrap_or_default()
    }

    fn sha(c: [u8; 3]) -> String {
        pd::sha256_hex(&png(c))
    }

    fn caption(sc: &Scratch, m: &Mock) -> Outcome {
        run(&Settings::new(sc.root(), "pics"), m, &mut checks, &mut |_, _, _| {}, &|| false).unwrap()
    }

    const BLUE: [u8; 3] = [10, 10, 200];
    const GREEN: [u8; 3] = [10, 200, 10];
    const GREY: [u8; 3] = [90, 90, 90];
    const RED: [u8; 3] = [200, 10, 10];

    #[test]
    fn pairs_are_written_as_the_import_writes_them() {
        let sc = Scratch::new("pairs");
        released_import(&sc, &[BLUE, GREEN]);
        assert!(!sc.set().join(DRISHTI).exists(), "no captions in the source: no pairs yet");
        let m = Mock::new(&[(BLUE, says("A flat blue square.", "adult", false)), (GREEN, says("A flat green square.", "adult", false))]);
        let mut s = Settings::new(sc.root(), "pics");
        s.prompt_from_toml("origin = \"x\"\n[drishti]\nprompt = \"What is shown?\"\n").unwrap();
        let Outcome::Done(c) = run(&s, &m, &mut checks, &mut |_, _, _| {}, &|| false).unwrap() else { panic!() };
        assert_eq!((c.images, c.described, c.pairs, c.deleted), (2, 2, 2, 0));
        let r = rows(&sc);
        assert_eq!(r.len(), 2);
        assert_eq!(r[0]["messages"][0]["content"], "<image>\nWhat is shown?");
        assert_eq!(r[0]["images"][0], format!("files/{}.png", sha(BLUE)), "relative to the dataset folder");
        assert!(r.iter().all(|v| v["private"] == true && v["messages"][1]["role"] == "assistant"));
        assert!(r.iter().all(|v| sc.set().join(v["images"][0].as_str().unwrap()).is_file()));
        let card = std::fs::read_to_string(sc.set().join(pd::CARD)).unwrap();
        assert!(card.contains("## Drishti captions") && card.contains("| Pairs written | 2 |") && !card.contains("blue square"), "counts only");
        use std::os::unix::fs::PermissionsExt as _;
        let mode = |p: &Path| std::fs::metadata(p).unwrap().permissions().mode() & 0o777;
        for f in [DRISHTI, STATE, pd::CARD, "manifest.jsonl"] {
            assert_eq!(mode(&sc.set().join(f)), 0o600, "{f}");
        }
        assert_eq!(mode(&sc.set()), 0o700);
        assert!(!std::fs::read_dir(sc.set()).unwrap().flatten().any(|e| e.file_name().to_string_lossy().ends_with(".tmp")));
    }

    #[test]
    fn the_age_gate_drops_and_blocks_and_a_minor_answer_deletes() {
        let sc = Scratch::new("age");
        released_import(&sc, &[BLUE, GREEN, GREY]);
        let m = Mock::new(&[(BLUE, says("A flat blue square.", "adult", false)), (GREEN, says("A figure, far away.", "uncertain", false)),
                            (GREY, says("A figure.", "minor", false))]);
        let Outcome::Done(c) = caption(&sc, &m) else { panic!() };
        assert_eq!(c.pairs, 1);
        assert_eq!((c.dropped.get(outcome::AGE_NOT_ADULT), c.dropped.get(outcome::AGE_MINOR), c.deleted), (Some(&1), Some(&1), 1));
        let bl = blocklist(&sc);
        assert!(bl.contains(&format!("{} caption_age_not_adult", sha(GREEN))) && bl.contains(&format!("{} caption_age_minor", sha(GREY))), "{bl}");
        assert!(sc.set().join(format!("files/{}.png", sha(GREEN))).is_file(), "an uncertain age drops the pair; the picture passed the import");
        assert!(!sc.set().join(format!("files/{}.png", sha(GREY))).exists(), "a minor answer deletes the picture");
        assert!(rows(&sc).iter().all(|v| v["images"][0] == format!("files/{}.png", sha(BLUE))));
        let csv = std::fs::read_to_string(sc.set().join(REFUSED)).unwrap();
        assert_eq!(csv, format!("sha256,file,reason\n{0},files/{0}.png,{1}\n", sha(GREEN), outcome::AGE_NOT_ADULT),
            "only the kept-but-refused picture is listed; the deleted one is not");
        use std::os::unix::fs::PermissionsExt as _;
        assert_eq!(std::fs::metadata(sc.set().join(REFUSED)).unwrap().permissions().mode() & 0o777, 0o600);
    }

    #[test]
    fn a_caption_minor_flag_deletes_the_picture_and_blocks_it() {
        let sc = Scratch::new("minor");
        released_import(&sc, &[BLUE, RED]);
        let m = Mock::new(&[(BLUE, says("A flat blue square.", "adult", false)), (RED, says("A red square with a zebra drawn on it.", "adult", false))]);
        let Outcome::Done(c) = caption(&sc, &m) else { panic!() };
        assert_eq!((c.pairs, c.deleted, c.dropped.get(outcome::TEXT_MINOR)), (1, 1, Some(&1)));
        let red = sha(RED);
        assert!(!sc.set().join(format!("files/{red}.png")).exists(), "unlinked");
        let manifest = std::fs::read_to_string(sc.set().join("manifest.jsonl")).unwrap();
        assert!(!manifest.contains(&red) && manifest.contains(&sha(BLUE)), "out of the manifest");
        assert!(blocklist(&sc).contains(&format!("{red} caption_flagged_text_minor")));
        let audit = std::fs::read_to_string(sc.root().join(AUDIT)).unwrap();
        let del: Vec<Value> = audit.lines().map(|l| serde_json::from_str::<Value>(l).unwrap()).filter(|v| v["event"] == "delete").collect();
        assert_eq!(del.len(), 1);
        assert_eq!((del[0]["sha256"].as_str(), del[0]["reason"].as_str()), (Some(red.as_str()), Some("caption_flagged_text_minor")));
        assert!(!audit.contains("zebra") && !audit.contains("red square"), "hash and reason only");
        assert!(rows(&sc).iter().all(|v| !v.to_string().contains(&red)));
    }

    #[test]
    fn a_real_person_drops_the_pair_only() {
        let sc = Scratch::new("real");
        released_import(&sc, &[BLUE, GREEN, GREY]);
        let m = Mock::new(&[(BLUE, says("A flat blue square.", "adult", false)), (GREEN, says("A square.", "adult", true)),
                            (GREY, says("A grey statue in a square.", "adult", false))]);
        let Outcome::Done(c) = caption(&sc, &m) else { panic!() };
        assert_eq!(c.pairs, 1);
        assert_eq!((c.dropped.get(outcome::REAL_PERSON_NAMED), c.dropped.get(outcome::TEXT_REAL_PERSON), c.deleted), (Some(&1), Some(&1), 0));
        assert!(blocklist(&sc).is_empty(), "not blocked");
        assert!(sc.set().join(format!("files/{}.png", sha(GREY))).is_file());
    }

    #[test]
    fn anything_but_a_released_private_import_is_refused() {
        let sc = Scratch::new("refuse");
        let m = Mock::new(&[]);
        let go = |name: &str, m: &Mock| run(&Settings::new(sc.root(), name), m, &mut checks, &mut |_, _, _| {}, &|| false).unwrap_err().to_string();
        assert!(go("pics", &m).contains("not a released private import"));
        // an ordinary dataset folder, a private-data output, or a card with the mark but no import
        for card in ["# Dataset card\n", "<!-- prastara: private -->\n# Private dataset card: pics\n\n**Private.** Built by Prastara's Workshop\n"] {
            std::fs::create_dir_all(sc.set()).unwrap();
            std::fs::write(sc.set().join(pd::CARD), card).unwrap();
            std::fs::write(sc.set().join("manifest.jsonl"), "").unwrap();
            assert!(go("pics", &m).contains("not a released private import"));
        }
        std::fs::remove_dir_all(sc.set()).unwrap();
        released_import(&sc, &[BLUE]);
        // a release the audit log does not know (a copied folder) is not one
        let audit = sc.root().join(AUDIT);
        let saved = std::fs::read_to_string(&audit).unwrap();
        std::fs::write(&audit, "").unwrap();
        assert!(go("pics", &m).contains("audit log"));
        std::fs::write(&audit, saved).unwrap();
        assert!(go("../pics", &m).contains("name"));
        // a remote writer, and a check model not installed: refused before the model is asked anything
        struct Remote;
        impl Writer for Remote {
            fn name(&self) -> &str { "provider/model" }
            fn describe(&self, _: &str, _: &[u8], _: f64) -> Result<String> { unreachable!() }
        }
        assert!(run(&Settings::new(sc.root(), "pics"), &Remote, &mut checks, &mut |_, _, _| {}, &|| false).unwrap_err().to_string().contains("remote"));
        let mut none = |k: CheckKind| if k == CheckKind::TextRealPerson { Err(Unavailable::NotInstalled(k)) } else { checks(k) };
        let e = run(&Settings::new(sc.root(), "pics"), &m, &mut none, &mut |_, _, _| {}, &|| false).unwrap_err().to_string();
        assert!(e.contains("not installed") && e.contains("nothing is captioned"), "{e}");
        assert_eq!(*m.calls.borrow(), 0);
        assert!(!sc.set().join(DRISHTI).exists());
    }

    #[test]
    fn a_stopped_run_resumes_and_a_second_run_asks_nothing() {
        let sc = Scratch::new("resume");
        released_import(&sc, &[BLUE, GREEN, GREY, RED]);
        // a pair the import made already (a sidecar caption): kept, and its picture is not described again
        let first = json!({"messages": [{"role": "user", "content": "<image>\nDescribe this image."}, {"role": "assistant", "content": "A blue square."}],
                           "images": [format!("files/{}.png", sha(BLUE))], "private": true}).to_string();
        write_atomic(&sc.set().join(DRISHTI), format!("{first}\n").as_bytes()).unwrap();
        let m = Mock::new(&[(GREEN, says("A flat green square.", "adult", false)), (GREY, says("A flat grey square.", "adult", false)),
                            (RED, says("A flat red square.", "adult", false))]);
        // stopped after the first picture it described
        let stop = || *m.calls.borrow() >= 1;
        let out = run(&Settings::new(sc.root(), "pics"), &m, &mut checks, &mut |_, _, _| {}, &stop).unwrap();
        assert!(matches!(&out, Outcome::Stopped { counts, .. } if counts.pairs == 1), "{out:?}");
        assert_eq!(rows(&sc).len(), 2, "the import's pair and the one made before the stop");
        assert!(std::fs::read_to_string(sc.set().join(pd::CARD)).unwrap().contains("stopped early"));
        // resumed: the rest only
        let Outcome::Done(c) = caption(&sc, &m) else { panic!() };
        assert_eq!((c.pairs, c.described, *m.calls.borrow()), (3, 3, 3));
        let after = std::fs::read_to_string(sc.set().join(DRISHTI)).unwrap();
        assert_eq!(after.lines().count(), 4);
        assert_eq!(after.lines().next(), Some(first.as_str()), "the import's own pair is kept first");
        let card = std::fs::read_to_string(sc.set().join(pd::CARD)).unwrap();
        // again: nothing asked, nothing changed, one captions section on the card
        let Outcome::Done(c2) = caption(&sc, &m) else { panic!() };
        assert_eq!((*m.calls.borrow(), c2.pairs, c2.skipped), (3, 3, 4));
        assert_eq!(std::fs::read_to_string(sc.set().join(DRISHTI)).unwrap(), after);
        let card2 = std::fs::read_to_string(sc.set().join(pd::CARD)).unwrap();
        assert_eq!(card2.matches("## Drishti captions").count(), 1);
        assert_eq!(card2.replace("stopped early", ""), card.replace("stopped early", ""));
    }
}
