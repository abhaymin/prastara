//! The owner's review of a private dataset (docs/internal/PRIVATE-DATA.md, "Viewer and review"): what a private-data
//! run kept (`vision.jsonl`), what it dropped and why (`dropped.csv`), and the owner's decision on each dropped file
//! (`reviews.csv`).
//!
//! **What review can change, and what it cannot.** A file dropped by the minor-safety rules or the age gate stays
//! dropped and its hash stays in `blocklist.sha256`: the owner can only confirm that (`keep_blocked`) or delete the
//! file from its folder (`delete_file`). Nothing here removes a hash from the blocklist, re-queues such a file or
//! skips a gate. A file that only failed for a technical reason (the model gave no answer or no usable JSON, a video
//! could not be decoded, the file could not be read) can be sent back once (`retry`): the next `private-data
//! --retry-of <name>` run reads it again with every gate on.
//!
//! **What is shown.** Kept items: their picture (through the server, owner only), description and tags. Dropped
//! files: their path, the reason and a fixed phrase, never a picture, a description or anything the model wrote.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use anyhow::{anyhow, bail, Context, Result};
use serde_json::{json, Value};

use crate::private_data::{check_name, private_dir, sha256_hex, Blocklist, CARD, CARD_MARK, SOURCE_FILE};

/// What a run dropped or could not use, one row per file (`sha256,file,reason,detail,source`), mode 0600.
pub const DROPPED: &str = "dropped.csv";
/// The owner's decisions (`sha256,action,unix_time`), appended, mode 0600.
pub const REVIEWS: &str = "reviews.csv";
/// Files sent back for one more try (`file<TAB>source`), read by `private-data --retry-of`.
pub const RETRY: &str = "retry.txt";

/// The reasons a file was dropped or left unused. The first five are the fixed gates.
pub mod reason {
    pub const MINOR_SAFETY: &str = "minor_safety";
    pub const AGE_MINOR: &str = "age_minor";
    pub const AGE_UNCERTAIN: &str = "age_uncertain";
    pub const AGE_NOT_ADULT: &str = "age_not_adult";
    pub const BLOCKED: &str = "blocked_before";
    /// kept, but left out of the generation prompts
    pub const REAL_PERSON: &str = "real_person";
    pub const MODEL_ERROR: &str = "model_error";
    pub const UNPARSABLE: &str = "unparsable";
    pub const DECODE_ERROR: &str = "decode_error";
    pub const READ_ERROR: &str = "read_error";
}

/// Reasons a file may be sent back for one more try: technical failures only, never a gate.
pub const RETRYABLE: [&str; 4] = [reason::MODEL_ERROR, reason::UNPARSABLE, reason::DECODE_ERROR, reason::READ_ERROR];

/// The fixed phrase shown for a reason (never the model's words).
pub fn detail_of(r: &str) -> &'static str {
    match r {
        reason::MINOR_SAFETY => "matched the minor-safety rules; dropped, hash blocked",
        reason::AGE_MINOR => "age assessed as minor; dropped, hash blocked",
        reason::AGE_UNCERTAIN => "age assessed as uncertain; dropped, hash blocked",
        reason::AGE_NOT_ADULT => "no age assessment, or not adult; dropped, hash blocked",
        reason::BLOCKED => "on the blocklist from an earlier run; skipped",
        reason::REAL_PERSON => "kept; left out of the generation prompts (names or shows a real person)",
        reason::MODEL_ERROR => "the model gave no answer; not kept, not blocked",
        reason::UNPARSABLE => "the model's answer had no usable JSON; not kept, not blocked",
        reason::DECODE_ERROR => "the video could not be decoded; not kept, not blocked",
        reason::READ_ERROR => "the file could not be read; not kept, not blocked",
        _ => "",
    }
}

/// The actions the owner may take on a dropped file with this reason.
pub fn actions_for(r: &str) -> Vec<&'static str> {
    let mut a = vec!["keep_blocked", "delete_file"];
    if RETRYABLE.contains(&r) {
        a.push("retry");
    }
    a
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DroppedRow {
    /// the file's SHA-256 (a video's own, not a frame's)
    pub sha256: String,
    /// the source file's full path
    pub file: String,
    pub reason: String,
    pub detail: String,
    /// the attested folder the file was read from (its SOURCE.toml)
    pub source: String,
}

impl DroppedRow {
    pub fn new(sha256: &str, file: &Path, reason: &str, source: &Path) -> DroppedRow {
        DroppedRow { sha256: sha256.into(), file: file.display().to_string(), reason: reason.into(), detail: detail_of(reason).into(),
                     source: source.display().to_string() }
    }
}

fn private_file(path: &Path, append: bool) -> Result<std::fs::File> {
    let mut o = std::fs::OpenOptions::new();
    o.create(true);
    if append { o.append(true); } else { o.write(true).truncate(true); }
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        o.mode(0o600);
    }
    o.open(path).with_context(|| format!("{}", path.display()))
}

/// Write a run's dropped rows (`append`: a retry run adds to the first run's).
pub fn write_dropped(dir: &Path, rows: &[DroppedRow], append: bool) -> Result<()> {
    let path = dir.join(DROPPED);
    let header = !append || !path.is_file();
    if rows.is_empty() && !header {
        return Ok(());
    }
    let mut w = csv::Writer::from_writer(private_file(&path, append)?);
    if header {
        w.write_record(["sha256", "file", "reason", "detail", "source"])?;
    }
    for r in rows {
        w.write_record([&r.sha256, &r.file, &r.reason, &r.detail, &r.source])?;
    }
    w.flush()?;
    Ok(())
}

pub fn read_dropped(dir: &Path) -> Result<Vec<DroppedRow>> {
    let path = dir.join(DROPPED);
    if !path.is_file() {
        return Ok(vec![]);
    }
    let mut r = csv::Reader::from_path(&path).with_context(|| format!("{}", path.display()))?;
    let mut out = vec![];
    for rec in r.records() {
        let rec = rec?;
        let f = |i: usize| rec.get(i).unwrap_or("").to_string();
        out.push(DroppedRow { sha256: f(0), file: f(1), reason: f(2), detail: f(3), source: f(4) });
    }
    Ok(out)
}

/// The owner's latest decision per hash.
pub fn read_reviews(dir: &Path) -> BTreeMap<String, String> {
    std::fs::read_to_string(dir.join(REVIEWS)).unwrap_or_default().lines().skip(1)
        .filter_map(|l| { let mut p = l.split(','); Some((p.next()?.to_string(), p.next()?.to_string())) })
        .collect()
}

fn record_review(dir: &Path, sha: &str, action: &str) -> Result<()> {
    use std::io::Write as _;
    let path = dir.join(REVIEWS);
    let new = !path.is_file();
    let mut f = private_file(&path, true)?;
    if new {
        writeln!(f, "sha256,action,unix_time")?;
    }
    let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    writeln!(f, "{sha},{action},{t}")?;
    Ok(())
}

/// A private dataset's folder (`<root>/<name>`), which must be one a private-data run wrote (its card is private).
pub fn dataset_dir(root: &Path, name: &str) -> Result<PathBuf> {
    check_name(name)?;
    let dir = root.join(name);
    let card = std::fs::read_to_string(dir.join(CARD)).map_err(|_| anyhow!("{name:?}: no private dataset of this name"))?;
    if !card.starts_with(CARD_MARK) {
        bail!("{name:?}: not a private dataset");
    }
    Ok(dir)
}

fn kept_rows(dir: &Path) -> Vec<Value> {
    std::fs::read_to_string(dir.join("vision.jsonl")).unwrap_or_default().lines()
        .filter_map(|l| serde_json::from_str::<Value>(l).ok()).collect()
}

/// The private datasets under the private root: name, kept items, dropped files by reason, open reviews.
pub fn list(root: &Path) -> Vec<Value> {
    let mut out: Vec<Value> = std::fs::read_dir(root).into_iter().flatten().flatten().filter_map(|e| {
        let name = e.file_name().to_string_lossy().to_string();
        let dir = dataset_dir(root, &name).ok()?;
        let dropped = read_dropped(&dir).unwrap_or_default();
        if !dir.join("vision.jsonl").is_file() && dropped.is_empty() {
            return None;
        }
        let reviews = read_reviews(&dir);
        let mut by: BTreeMap<String, usize> = BTreeMap::new();
        for r in &dropped {
            *by.entry(r.reason.clone()).or_default() += 1;
        }
        let unreviewed = dropped.iter().filter(|r| r.reason != reason::REAL_PERSON && !reviews.contains_key(&r.sha256)).count();
        Some(json!({"name": name, "kept": kept_rows(&dir).len(), "dropped": dropped.len(), "by_reason": by, "unreviewed": unreviewed,
                    "retry_queued": read_retry(&dir).len()}))
    }).collect();
    out.sort_by(|a, b| a["name"].as_str().cmp(&b["name"].as_str()));
    out
}

/// One dataset: kept items `offset..offset+limit` (id, file name, description, tags) and every dropped row with its
/// review and the actions it allows. Dropped rows carry no picture, description or tags.
pub fn show(root: &Path, name: &str, offset: usize, limit: usize) -> Result<Value> {
    let dir = dataset_dir(root, name)?;
    let kept = kept_rows(&dir);
    let items: Vec<Value> = kept.iter().enumerate().skip(offset).take(limit.clamp(1, 200)).map(|(i, v)| {
        let image = v["image"].as_str().unwrap_or("");
        let video = v["meta"]["video"].as_str();
        json!({"id": i, "file": video.unwrap_or(image), "name": Path::new(video.unwrap_or(image)).file_name().map(|n| n.to_string_lossy().to_string()),
               "frame_t": v["meta"]["t"], "description": v["description"], "tags": v["tags"]})
    }).collect();
    let reviews = read_reviews(&dir);
    let retry = read_retry(&dir);
    let dropped: Vec<Value> = read_dropped(&dir)?.into_iter().map(|r| {
        let name = Path::new(r.file.split("#t=").next().unwrap_or(&r.file)).file_name().map(|n| n.to_string_lossy().to_string());
        let retried = retry.iter().any(|(f, _)| *f == r.file);
        json!({"sha256": r.sha256, "file": r.file, "name": name, "reason": r.reason, "detail": r.detail,
               "review": reviews.get(&r.sha256), "retry_queued": retried, "actions": actions_for(&r.reason)})
    }).collect();
    Ok(json!({"name": name, "total": kept.len(), "offset": offset, "items": items, "dropped": dropped}))
}

fn read_retry(dir: &Path) -> Vec<(String, String)> {
    std::fs::read_to_string(dir.join(RETRY)).unwrap_or_default().lines()
        .filter_map(|l| l.split_once('\t').map(|(f, s)| (f.to_string(), s.to_string()))).collect()
}

/// The files queued for `--retry-of`, each with the attested folder it came from.
pub fn retry_queue(dir: &Path) -> Vec<(PathBuf, PathBuf)> {
    read_retry(dir).into_iter().map(|(f, s)| (PathBuf::from(f), PathBuf::from(s))).collect()
}

/// After a retry run: the queue is emptied (each file was tried once more; what it gave is in dropped.csv again).
pub fn clear_retry(dir: &Path) -> Result<()> {
    match std::fs::remove_file(dir.join(RETRY)) {
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(e.into()),
        _ => Ok(()),
    }
}

/// `file` (a regular file, not a link), inside the attested `source` folder, which still has its SOURCE.toml.
fn file_in_source(file: &Path, source: &Path) -> Result<PathBuf> {
    let meta = std::fs::symlink_metadata(file).with_context(|| format!("{}", file.display()))?;
    if !meta.is_file() {
        bail!("{}: not a plain file", file.display());
    }
    let (f, s) = (file.canonicalize()?, source.canonicalize()?);
    if !f.starts_with(&s) || !s.join(SOURCE_FILE).is_file() {
        bail!("{}: not inside its attested folder {}", file.display(), source.display());
    }
    Ok(f)
}

/// The owner's decision on a dropped file of dataset `name`: `keep_blocked`, `delete_file` or `retry` (see the module
/// doc). The blocklist is never changed here.
pub fn review(root: &Path, name: &str, sha: &str, action: &str) -> Result<Value> {
    let dir = dataset_dir(root, name)?;
    let sha = sha.trim().to_lowercase();
    if sha.len() != 64 || !sha.chars().all(|c| c.is_ascii_hexdigit()) {
        bail!("not a SHA-256");
    }
    let row = read_dropped(&dir)?.into_iter().find(|r| r.sha256 == sha).ok_or_else(|| anyhow!("{sha}: not a dropped file of {name:?}"))?;
    if !actions_for(&row.reason).contains(&action) {
        if action == "retry" {
            bail!("{}: refused, a file dropped for {} cannot be sent back; it can be kept blocked or deleted", row.file, row.reason);
        }
        bail!("{action:?}: not an action (keep_blocked, delete_file{})", if RETRYABLE.contains(&row.reason.as_str()) { ", retry" } else { "" });
    }
    let file = PathBuf::from(row.file.split("#t=").next().unwrap_or(&row.file));
    match action {
        "keep_blocked" => {}
        "delete_file" => {
            let f = file_in_source(&file, Path::new(&row.source))?;
            let bytes = std::fs::read(&f).with_context(|| format!("{}", f.display()))?;
            if sha256_hex(&bytes) != sha {
                bail!("{}: refused, the file changed since the run (its SHA-256 is not the one listed)", f.display());
            }
            std::fs::remove_file(&f).with_context(|| format!("deleting {}", f.display()))?;
        }
        "retry" => {
            if read_reviews(&dir).get(&sha).is_some_and(|a| a == "retry") {
                bail!("{}: refused, it was already sent back once", row.file);
            }
            if Blocklist::open(root)?.contains(&sha) {
                bail!("{}: refused, its hash is on the blocklist", row.file);
            }
            file_in_source(&file, Path::new(&row.source))?;
            use std::io::Write as _;
            writeln!(private_file(&dir.join(RETRY), true)?, "{}\t{}", file.display(), row.source)?;
        }
        _ => unreachable!(),
    }
    record_review(&dir, &sha, action)?;
    Ok(json!({"name": name, "sha256": sha, "action": action, "file": row.file}))
}

/// Make a dataset folder for tests and a first run (0700).
pub fn ensure_dir(dir: &Path) -> Result<()> {
    private_dir(dir)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn setup(tag: &str) -> (PathBuf, PathBuf, PathBuf) {
        let base = std::env::temp_dir().join(format!("pr-{tag}-{}", std::process::id()));
        std::fs::remove_dir_all(&base).ok();
        let root = base.join("private");
        let src = base.join("src");
        std::fs::create_dir_all(&src).unwrap();
        std::fs::write(src.join(SOURCE_FILE), "owner_attests_adults_only = true\nowner_attests_consent = true\norigin = \"test\"\n").unwrap();
        let dir = root.join("set");
        ensure_dir(&root).unwrap();
        ensure_dir(&dir).unwrap();
        std::fs::write(dir.join(CARD), format!("{CARD_MARK}\n# card\n")).unwrap();
        (base, root, src)
    }

    fn file(src: &Path, name: &str, body: &[u8]) -> (PathBuf, String) {
        let p = src.join(name);
        std::fs::write(&p, body).unwrap();
        (p, sha256_hex(body))
    }

    #[test]
    fn dropped_rows_round_trip_with_odd_paths() {
        let (base, root, src) = setup("rt");
        let dir = root.join("set");
        let (p, h) = file(&src, "a, \"quoted\" name.png", b"one");
        let rows = vec![DroppedRow::new(&h, &p, reason::MINOR_SAFETY, &src), DroppedRow::new(&h, &p, reason::MODEL_ERROR, &src)];
        write_dropped(&dir, &rows, false).unwrap();
        assert_eq!(read_dropped(&dir).unwrap(), rows);
        write_dropped(&dir, &rows[..1], true).unwrap();
        assert_eq!(read_dropped(&dir).unwrap().len(), 3);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            assert_eq!(std::fs::metadata(dir.join(DROPPED)).unwrap().permissions().mode() & 0o777, 0o600);
        }
        std::fs::remove_dir_all(&base).ok();
    }

    #[test]
    fn gate_drops_can_only_be_kept_blocked_or_deleted() {
        let (base, root, src) = setup("gate");
        let dir = root.join("set");
        let mut block = Blocklist::open(&root).unwrap();
        let mut rows = vec![];
        let mut hashes = vec![];
        for (i, r) in [reason::MINOR_SAFETY, reason::AGE_MINOR, reason::AGE_UNCERTAIN, reason::AGE_NOT_ADULT, reason::BLOCKED, reason::REAL_PERSON]
            .iter().enumerate() {
            let (p, h) = file(&src, &format!("g{i}.png"), format!("gate {i}").as_bytes());
            if *r != reason::REAL_PERSON { block.block(&h, r).unwrap(); }
            rows.push(DroppedRow::new(&h, &p, r, &src));
            hashes.push(h);
        }
        write_dropped(&dir, &rows, false).unwrap();
        let before = std::fs::read_to_string(root.join(crate::private_data::BLOCKLIST)).unwrap();
        for (h, r) in hashes.iter().zip(&rows) {
            let e = review(&root, "set", h, "retry").unwrap_err().to_string();
            assert!(e.contains("cannot be sent back"), "{}: {e}", r.reason);
            for bad in ["unblock", "approve", "not_real_person", ""] {
                assert!(review(&root, "set", h, bad).is_err(), "{bad}");
            }
            review(&root, "set", h, "keep_blocked").unwrap();
        }
        assert!(!dir.join(RETRY).exists());
        // deleting removes the file; the blocklist is the same, line for line
        review(&root, "set", &hashes[0], "delete_file").unwrap();
        assert!(!src.join("g0.png").exists());
        assert_eq!(std::fs::read_to_string(root.join(crate::private_data::BLOCKLIST)).unwrap(), before);
        assert_eq!(read_reviews(&dir).get(&hashes[0]).map(String::as_str), Some("delete_file"));
        std::fs::remove_dir_all(&base).ok();
    }

    #[test]
    fn technical_failures_go_back_once_and_deletes_check_the_hash() {
        let (base, root, src) = setup("retry");
        let dir = root.join("set");
        let (p, h) = file(&src, "slow.png", b"slow");
        let (q, k) = file(&src, "changed.png", b"before");
        write_dropped(&dir, &[DroppedRow::new(&h, &p, reason::MODEL_ERROR, &src), DroppedRow::new(&k, &q, reason::UNPARSABLE, &src)], false).unwrap();
        review(&root, "set", &h, "retry").unwrap();
        assert!(review(&root, "set", &h, "retry").unwrap_err().to_string().contains("already"));
        assert_eq!(retry_queue(&dir), vec![(p.clone(), src.clone())]);
        std::fs::write(&q, b"after").unwrap();
        assert!(review(&root, "set", &k, "delete_file").unwrap_err().to_string().contains("changed"));
        assert!(q.exists());
        // a file outside its attested folder, or a link, is never touched
        let outside = base.join("outside.png");
        std::fs::write(&outside, b"x").unwrap();
        let ho = sha256_hex(b"x");
        write_dropped(&dir, &[DroppedRow::new(&ho, &outside, reason::MODEL_ERROR, &src)], true).unwrap();
        assert!(review(&root, "set", &ho, "delete_file").is_err());
        assert!(outside.exists());
        let shown = show(&root, "set", 0, 10).unwrap();
        assert_eq!(shown["dropped"].as_array().unwrap().len(), 3);
        assert!(shown["dropped"][0]["retry_queued"] == true && shown["dropped"][0].get("description").is_none());
        assert!(review(&root, "../x", &h, "keep_blocked").is_err());
        assert!(review(&root, "set", "nothex", "keep_blocked").is_err());
        clear_retry(&dir).unwrap();
        assert!(retry_queue(&dir).is_empty());
        std::fs::remove_dir_all(&base).ok();
    }

    #[test]
    fn lists_and_shows_kept_items() {
        let (base, root, src) = setup("list");
        let dir = root.join("set");
        std::fs::write(dir.join("vision.jsonl"), "{\"image\": \"/s/a.png\", \"description\": \"a chair\", \"tags\": [\"chair\"], \"meta\": {\"sha256\": \"x\"}}\n\
            {\"image\": \"/d/frames/f.png\", \"description\": \"a lamp\", \"tags\": [], \"meta\": {\"video\": \"/s/v.mp4\", \"t\": 5.0}}\n").unwrap();
        let (p, h) = file(&src, "m.png", b"m");
        write_dropped(&dir, &[DroppedRow::new(&h, &p, reason::MODEL_ERROR, &src)], false).unwrap();
        let l = list(&root);
        assert_eq!((l.len(), l[0]["kept"].as_u64(), l[0]["unreviewed"].as_u64()), (1, Some(2), Some(1)));
        let s = show(&root, "set", 1, 5).unwrap();
        assert_eq!((s["total"].as_u64(), s["items"][0]["id"].as_u64(), s["items"][0]["name"].as_str()), (Some(2), Some(1), Some("v.mp4")));
        // a folder that is not a private dataset is not listed or shown
        std::fs::create_dir_all(root.join("other")).unwrap();
        assert!(show(&root, "other", 0, 5).is_err());
        assert_eq!(list(&root).len(), 1);
        std::fs::remove_dir_all(&base).ok();
    }
}
