//! Pictures paired with their captions for Mula Drishti's vision-projector training (`--drishti`; off by default).
//!
//! At release, `drishti.jsonl` beside `manifest.jsonl` holds one row per picture and caption that **both** passed every
//! check: `{"messages": [{"role": "user", "content": "<image>\n<prompt>"}, {"role": "assistant", "content": "<caption>"}],
//! "images": ["files/<sha>.<ext>"], "private": true}` (the image path relative to the dataset folder, where the JSONL is).
//!
//! The pairings:
//! - a sidecar caption of the same stem: `x.png` with `x.txt` or `x.caption` (or `x.png.txt`);
//! - a JSONL, CSV or TSV in the source with an image-file column and a caption column;
//! - Parquet rows (the Hugging Face layout) with an image column (bytes, `{bytes, path}` or a path) and a text column.
//!
//! The column names default to [`IMAGE_COLUMNS`] and [`CAPTION_COLUMNS`]; a `[drishti]` table in the source's
//! `SOURCE.toml` overrides them (`image = "file"`, `caption = "alt"`, `question = "q"` for a per-row prompt, `prompt =
//! "..."` for the fixed one).
//!
//! **Names.** Pairing needs the source's file names, and only inside quarantine processing: each name is kept as a
//! SHA-256 of the import id and the name (never the name itself), and those hashes go with the quarantine when it is
//! released or deleted. The released dataset, its card and the audit log hold only sha names and counts.
//!
//! **Captions from a table or a Parquet file** become caption items in quarantine (by their own SHA-256), each one
//! checked like any text item: the fixed word rules, the text minor-safety check (a flag deletes it at once and
//! blocks its hash, and counts toward the source's minor share) and the real-person check. They are not released as
//! files of their own and are not counted in the share's denominator, so they never dilute the 1 % rule.

use std::path::Path;

use anyhow::{bail, Result};
use serde_json::Value;

use crate::private_data as pd;

/// The image-file column, first one present.
pub const IMAGE_COLUMNS: [&str; 11] = ["image", "file_name", "filename", "file", "image_path", "path", "img", "jpg", "jpeg", "png", "webp"];
/// The caption column, first one present with text.
pub const CAPTION_COLUMNS: [&str; 7] = ["caption", "text", "txt", "description", "answer", "alt", "prompt"];
/// The user turn when no question column is named.
pub const DEFAULT_PROMPT: &str = "Describe this image.";
/// Sidecar caption extensions.
pub const SIDECAR_EXT: [&str; 2] = ["txt", "caption"];
/// A caption longer than this is not taken (a table cell that is a whole document is not a caption).
pub const MAX_CAPTION_CHARS: usize = 16_384;

/// The columns and the prompt.
#[derive(Debug, Clone, PartialEq)]
pub struct Config {
    pub image: Vec<String>,
    pub caption: Vec<String>,
    pub question: Option<String>,
    pub prompt: String,
}

impl Default for Config {
    fn default() -> Config {
        Config { image: IMAGE_COLUMNS.map(String::from).to_vec(), caption: CAPTION_COLUMNS.map(String::from).to_vec(), question: None,
                 prompt: DEFAULT_PROMPT.into() }
    }
}

/// The `key = value` lines of one `[table]` of a small TOML file (the rest of the file left out).
pub fn section(text: &str, table: &str) -> std::collections::BTreeMap<String, Value> {
    let mut inside = false;
    let mut lines = String::new();
    for l in text.lines() {
        let t = l.trim();
        if t.starts_with('[') {
            inside = t.trim_start_matches('[').trim_end_matches(']').trim() == table;
            continue;
        }
        if inside {
            lines.push_str(l);
            lines.push('\n');
        }
    }
    pd::toml_values(&lines)
}

impl Config {
    /// From a `SOURCE.toml`'s `[drishti]` table (none: the defaults). `image` and `caption` take one name or several,
    /// comma-separated.
    pub fn from_source(text: &str) -> Result<Config> {
        let v = section(text, "drishti");
        let mut c = Config::default();
        let list = |k: &str| -> Option<Vec<String>> {
            v.get(k).and_then(Value::as_str).map(|s| s.split(',').map(|x| x.trim().to_string()).filter(|x| !x.is_empty()).collect::<Vec<_>>())
                .filter(|l| !l.is_empty())
        };
        if let Some(l) = list("image") { c.image = l; }
        if let Some(l) = list("caption").or_else(|| list("text")) { c.caption = l; }
        c.question = v.get("question").and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty()).map(str::to_string);
        if let Some(p) = v.get("prompt").and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty()) {
            if p.chars().count() > 2_000 {
                bail!("[drishti] prompt is longer than 2,000 characters");
            }
            c.prompt = p.to_string();
        }
        Ok(c)
    }

    pub fn from_file(p: &Path) -> Result<Config> {
        Config::from_source(&std::fs::read_to_string(p).unwrap_or_default())
    }
}

/// A source name kept in quarantine: the SHA-256 of the import id and the name.
pub fn name_hash(import: &str, rel: &str) -> String {
    pd::sha256_hex(format!("{import}\0{rel}").as_bytes())
}

/// A relative name made plain (`/` separators, `.` and `..` resolved); None when it leaves the source or is absolute.
pub fn norm_rel(base: &str, r: &str) -> Option<String> {
    let r = r.replace('\\', "/");
    if r.is_empty() || r.starts_with('/') || r.contains('\0') || r.contains("://") || (r.len() > 1 && r.as_bytes()[1] == b':') {
        return None;
    }
    let mut parts: Vec<&str> = vec![];
    for p in base.split('/').chain(r.split('/')) {
        match p {
            "" | "." => {}
            ".." => { parts.pop()?; }
            x => parts.push(x),
        }
    }
    (!parts.is_empty()).then(|| parts.join("/"))
}

/// `a/b/x.png` → `a/b/x`.
pub fn stem(rel: &str) -> &str {
    let file_at = rel.rfind('/').map_or(0, |i| i + 1);
    match rel[file_at..].rfind('.') {
        Some(d) if d > 0 => &rel[..file_at + d],
        _ => rel,
    }
}

/// The folder of a relative name (`a/b/x.csv` → `a/b`).
pub fn dir_of(rel: &str) -> &str {
    rel.rfind('/').map_or("", |i| &rel[..i])
}

/// The extension for image bytes by their first bytes (`bin` when they are none of png, jpeg, webp).
pub fn image_ext(b: &[u8]) -> &'static str {
    if b.starts_with(b"\x89PNG\r\n\x1a\n") { "png" }
    else if b.starts_with(&[0xff, 0xd8, 0xff]) { "jpg" }
    else if b.len() >= 12 && &b[..4] == b"RIFF" && &b[8..12] == b"WEBP" { "webp" }
    else { "bin" }
}

/// A caption made plain (trimmed); None when empty or too long.
pub fn clean_caption(s: &str) -> Option<String> {
    let t = s.trim();
    (!t.is_empty() && t.chars().count() <= MAX_CAPTION_CHARS).then(|| t.to_string())
}

/// Where a row's picture is.
#[derive(Debug, Clone, PartialEq)]
pub enum Picture {
    /// a file of the source, by name
    Name(String),
    /// the bytes themselves (a Parquet cell)
    Bytes(Vec<u8>),
}

/// One row of a table or Parquet file: the picture, the caption, the per-row question.
#[derive(Debug, Clone, PartialEq)]
pub struct Row {
    pub picture: Picture,
    pub caption: String,
    pub question: Option<String>,
}

fn pick<'a>(o: &'a serde_json::Map<String, Value>, names: &[String]) -> Option<&'a Value> {
    names.iter().find_map(|n| o.get(n).or_else(|| o.iter().find(|(k, _)| k.eq_ignore_ascii_case(n)).map(|(_, v)| v)))
        .filter(|v| !v.is_null())
}

fn row_of(o: &serde_json::Map<String, Value>, cfg: &Config) -> Option<Row> {
    let pic = match pick(o, &cfg.image)? {
        Value::String(s) => s.trim().to_string(),
        Value::Object(m) => m.get("path").and_then(Value::as_str)?.trim().to_string(),
        _ => return None,
    };
    if pic.is_empty() {
        return None;
    }
    let caption = cfg.caption.iter().find_map(|n| pick(o, std::slice::from_ref(n)).and_then(Value::as_str).and_then(clean_caption))?;
    let question = cfg.question.as_ref().and_then(|q| pick(o, std::slice::from_ref(q))).and_then(Value::as_str).and_then(clean_caption);
    if cfg.question.is_some() && question.is_none() {
        return None; // a per-row question asked for and missing: the row is not a pair
    }
    Some(Row { picture: Picture::Name(pic), caption, question })
}

/// The pairs a JSONL, CSV or TSV names (rows without a picture or a caption left out). Not UTF-8: none.
pub fn table_rows(bytes: &[u8], ext: &str, cfg: &Config) -> Vec<Row> {
    let Ok(text) = std::str::from_utf8(bytes) else { return vec![] };
    match ext {
        "jsonl" => text.lines().filter_map(|l| match serde_json::from_str::<Value>(l) {
            Ok(Value::Object(o)) => row_of(&o, cfg),
            _ => None,
        }).collect(),
        "csv" | "tsv" => {
            let mut rb = csv::ReaderBuilder::new();
            rb.delimiter(if ext == "tsv" { b'\t' } else { b',' }).flexible(true).has_headers(true);
            let mut r = rb.from_reader(text.as_bytes());
            let Ok(h) = r.headers() else { return vec![] };
            let names: Vec<String> = h.iter().map(|x| x.trim_start_matches('\u{feff}').trim().to_string()).collect();
            r.records().map_while(|x| x.ok()).filter_map(|rec| {
                let o: serde_json::Map<String, Value> = names.iter().zip(rec.iter()).map(|(k, v)| (k.clone(), Value::String(v.to_string()))).collect();
                row_of(&o, cfg)
            }).collect()
        }
        _ => vec![],
    }
}

fn field_text(f: &parquet::record::Field) -> Option<String> {
    match f {
        parquet::record::Field::Str(s) => Some(s.clone()),
        parquet::record::Field::Bytes(b) => std::str::from_utf8(b.data()).ok().map(str::to_string),
        _ => None,
    }
}

fn field_picture(f: &parquet::record::Field) -> Option<Picture> {
    use parquet::record::Field;
    match f {
        Field::Bytes(b) if !b.data().is_empty() => Some(Picture::Bytes(b.data().to_vec())),
        Field::Str(s) if !s.trim().is_empty() => Some(Picture::Name(s.trim().to_string())),
        // the Hugging Face Image feature: {bytes, path}; the bytes when there are some, else the path
        Field::Group(g) => {
            let cols: Vec<(&String, &Field)> = g.get_column_iter().collect();
            let get = |n: &str| cols.iter().find(|(k, _)| k.eq_ignore_ascii_case(n)).map(|(_, v)| *v);
            match get("bytes") {
                Some(Field::Bytes(b)) if !b.data().is_empty() => Some(Picture::Bytes(b.data().to_vec())),
                _ => get("path").and_then(field_text).map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).map(Picture::Name),
            }
        }
        _ => None,
    }
}

/// Each row of a Parquet file with a picture and a caption, to `f` (in file order). An unreadable file, or a reader
/// that panics on a malformed one, is an error (the file is then not used for pairs).
pub fn parquet_rows(path: &Path, cfg: &Config, f: &mut dyn FnMut(Row) -> Result<()>) -> Result<usize> {
    use parquet::file::reader::{FileReader, SerializedFileReader};
    let run = || -> Result<usize> {
        let reader = SerializedFileReader::new(std::fs::File::open(path)?)?;
        let mut n = 0;
        for row in reader.get_row_iter(None)? {
            let row = row?;
            let cols: Vec<(&String, &parquet::record::Field)> = row.get_column_iter().collect();
            let get = |names: &[String]| names.iter().find_map(|n| cols.iter().find(|(k, _)| k.eq_ignore_ascii_case(n)).map(|(_, v)| *v));
            let Some(picture) = get(&cfg.image).and_then(field_picture) else { continue };
            let Some(caption) = cfg.caption.iter().find_map(|c| get(std::slice::from_ref(c)).and_then(field_text).as_deref().and_then(clean_caption)) else { continue };
            let question = cfg.question.as_ref().and_then(|q| get(std::slice::from_ref(q))).and_then(field_text).as_deref().and_then(clean_caption);
            if cfg.question.is_some() && question.is_none() {
                continue;
            }
            f(Row { picture, caption, question })?;
            n += 1;
        }
        Ok(n)
    };
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(run)) {
        Ok(r) => r,
        Err(_) => bail!("the Parquet reader failed on this file"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_columns_and_tables() {
        assert_eq!(norm_rel("a/b", "../c/x.png").as_deref(), Some("a/c/x.png"));
        assert_eq!(norm_rel("", "./x.png").as_deref(), Some("x.png"));
        assert_eq!(norm_rel("a", "../../x.png"), None, "leaves the source");
        assert_eq!(norm_rel("", "/etc/x.png"), None);
        assert_eq!(norm_rel("", "https://x/y.png"), None);
        assert_eq!((stem("a/b/x.png"), stem("x"), stem("a.d/x"), stem(".x")), ("a/b/x", "x", "a.d/x", ".x"));
        assert_ne!(name_hash("i-1", "x.png"), name_hash("i-2", "x.png"), "salted by the import");
        let c = Config::from_source("owner_attests_adults_only = true\nimage = \"not-this\"\n[drishti]\nimage = \"file\"\ncaption = \"alt, desc\"\nprompt = \"What is shown?\"\n[other]\nquestion = \"no\"\n").unwrap();
        assert_eq!((c.image, c.caption, c.question, c.prompt.as_str()), (vec!["file".to_string()], vec!["alt".to_string(), "desc".to_string()], None, "What is shown?"));
        assert_eq!(Config::from_source("origin = \"x\"\n").unwrap(), Config::default());
        let d = Config::default();
        let rows = table_rows(b"{\"file_name\": \"a.png\", \"text\": \" one \"}\n{\"file_name\": \"b.png\"}\nnot json\n{\"image\": {\"path\": \"c.png\"}, \"caption\": \"three\"}\n", "jsonl", &d);
        assert_eq!(rows.len(), 2);
        assert_eq!((rows[0].picture.clone(), rows[0].caption.as_str()), (Picture::Name("a.png".into()), "one"));
        let rows = table_rows(b"\xef\xbb\xbfimage,caption\nx.png,\"a, quoted\"\ny.png,\n", "csv", &d);
        assert_eq!(rows, vec![Row { picture: Picture::Name("x.png".into()), caption: "a, quoted".into(), question: None }]);
        assert!(table_rows(&[0xff, 0xfe], "csv", &d).is_empty());
    }
}
