//! The owner's viewer for private datasets (docs/internal/PRIVATE-DATA.md, "Viewer and review"): the datasets, one
//! dataset's kept items and dropped files, a kept item's picture, and the owner's review of a dropped file. The list,
//! show and review are `am2strata-workshop private-data-list|show|review` (strata-workshop's `private_review`); the
//! picture is read here.
//!
//! Owner only (the server's own key, never a client profile), never cached, and never through the cluster. A picture
//! is served only for a kept item: a regular file inside the Workshop's folders whose SHA-256 is still the one its row
//! recorded and is not on the blocklist. Dropped files are named, never shown.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use axum::extract::{Path as UrlPath, Query, State};
use axum::http::{header, HeaderMap, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde_json::Value;
use sha2::Digest as _;

use super::private_import::run_command;
use super::{admin, private_root, Workshop};
use crate::{error, AppState};

fn plain(s: &str) -> bool {
    !s.is_empty() && s.len() <= 64 && !s.starts_with('.') && s.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'))
}

fn no_store(mut r: Response) -> Response {
    r.headers_mut().insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    r
}

fn info(events: Vec<Value>) -> Response {
    match events.into_iter().find(|e| e["event"] == "info") {
        Some(e) => no_store(Json(e["info"].clone()).into_response()),
        None => error(StatusCode::BAD_GATEWAY, "server_error", "the Workshop command gave no answer"),
    }
}

/// `GET /v1/workshop/private-data`: the private datasets (name, kept items, dropped files by reason, not reviewed).
pub async fn list_get(State(s): State<AppState>, headers: HeaderMap) -> Response {
    let w = match admin(&s, &headers) { Ok(w) => w, Err(r) => return r };
    match run_command(vec!["private-data-list".into(), "--data-dir".into(), w.data_dir().display().to_string()]).await {
        Ok(ev) => info(ev),
        Err(e) => error(StatusCode::BAD_REQUEST, "invalid_request_error", e),
    }
}

/// `GET /v1/workshop/private-data/{name}?offset=&limit=`: kept items (id, file, description, tags) and every dropped
/// file (path, reason, fixed detail, review, the actions it allows).
pub async fn show_get(State(s): State<AppState>, headers: HeaderMap, UrlPath(name): UrlPath<String>,
                      Query(q): Query<HashMap<String, String>>) -> Response {
    let w = match admin(&s, &headers) { Ok(w) => w, Err(r) => return r };
    if !plain(&name) {
        return error(StatusCode::BAD_REQUEST, "invalid_request_error", "not a dataset name");
    }
    let num = |k: &str, d: usize| q.get(k).and_then(|v| v.parse::<usize>().ok()).unwrap_or(d);
    let args = vec!["private-data-show".into(), name, "--offset".into(), num("offset", 0).to_string(),
                    "--limit".into(), num("limit", 50).clamp(1, 200).to_string(), "--data-dir".into(), w.data_dir().display().to_string()];
    match run_command(args).await {
        Ok(ev) => info(ev),
        Err(e) => error(StatusCode::BAD_REQUEST, "invalid_request_error", e),
    }
}

/// A kept item's picture: `(bytes, mime)`, or why it is refused.
pub(crate) fn kept_picture(w: &Workshop, name: &str, id: usize) -> Result<(Vec<u8>, &'static str), String> {
    if !plain(name) {
        return Err("not a dataset name".into());
    }
    let root = private_root(&w.data_dir());
    let dir = root.join(name);
    let card = std::fs::read_to_string(dir.join("dataset.card.md")).map_err(|_| format!("{name:?}: no private dataset of this name"))?;
    if !card.starts_with("<!-- prastara: private -->") {
        return Err(format!("{name:?}: not a private dataset"));
    }
    let rows = std::fs::read_to_string(dir.join("vision.jsonl")).unwrap_or_default();
    let row: Value = rows.lines().nth(id).and_then(|l| serde_json::from_str(l).ok()).ok_or("not a kept item")?;
    let image = PathBuf::from(row["image"].as_str().ok_or("not a kept item")?);
    let want = row["meta"]["sha256"].as_str().unwrap_or("").to_lowercase();
    let mime = match image.extension().and_then(|e| e.to_str()).unwrap_or("").to_lowercase().as_str() {
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "webp" => "image/webp",
        _ => return Err("not a picture".into()),
    };
    // a plain file, inside the Workshop's folders (links resolved), with the hash its row recorded
    if !std::fs::symlink_metadata(&image).is_ok_and(|m| m.is_file()) {
        return Err("the picture is gone or not a plain file".into());
    }
    let resolved = w.allowed(&image.display().to_string(), true)?;
    let bytes = std::fs::read(&resolved).map_err(|e| format!("the picture could not be read: {e}"))?;
    let hash: String = sha2::Sha256::digest(&bytes).iter().map(|b| format!("{b:02x}")).collect();
    if want.len() != 64 || hash != want {
        return Err("the picture changed since the run".into());
    }
    let blocked = std::fs::read_to_string(root.join("blocklist.sha256")).unwrap_or_default().lines()
        .any(|l| l.split_whitespace().next().is_some_and(|h| h.eq_ignore_ascii_case(&hash)));
    if blocked {
        return Err("refused: this picture's hash is on the blocklist".into());
    }
    Ok((bytes, mime))
}

/// `GET /v1/workshop/private-data/{name}/image/{id}`: the picture of kept item `id` (see [`kept_picture`]).
pub async fn image_get(State(s): State<AppState>, headers: HeaderMap, UrlPath((name, id)): UrlPath<(String, usize)>) -> Response {
    let w = match admin(&s, &headers) { Ok(w) => w, Err(r) => return r };
    match tokio::task::spawn_blocking(move || kept_picture(&w, &name, id)).await {
        Ok(Ok((bytes, mime))) => no_store(([(header::CONTENT_TYPE, mime)], bytes).into_response()),
        Ok(Err(e)) => error(StatusCode::NOT_FOUND, "invalid_request_error", e),
        Err(_) => error(StatusCode::INTERNAL_SERVER_ERROR, "server_error", "the picture could not be read"),
    }
}

/// `POST /v1/workshop/private-data/{name}/review` `{"sha256", "action"}`: `keep_blocked`, `delete_file` or `retry`
/// (technical failures only, once). A minor-safety or age drop can only be kept blocked or deleted; nothing here
/// changes the blocklist.
pub async fn review_post(State(s): State<AppState>, headers: HeaderMap, UrlPath(name): UrlPath<String>, Json(req): Json<Value>) -> Response {
    let w = match admin(&s, &headers) { Ok(w) => w, Err(r) => return r };
    if crate::foreign_origin(&s, &headers) {
        return crate::not_own_page("a private dataset can be reviewed");
    }
    if !plain(&name) {
        return error(StatusCode::BAD_REQUEST, "invalid_request_error", "not a dataset name");
    }
    let sha = req["sha256"].as_str().unwrap_or("").trim().to_string();
    if sha.len() != 64 || !sha.chars().all(|c| c.is_ascii_hexdigit()) {
        return error(StatusCode::BAD_REQUEST, "invalid_request_error", "\"sha256\" is the dropped file's SHA-256");
    }
    let action = match req["action"].as_str() {
        Some("keep_blocked") => "keep-blocked",
        Some("delete_file") => "delete-file",
        Some("retry") => "retry",
        _ => return error(StatusCode::BAD_REQUEST, "invalid_request_error", "\"action\" is keep_blocked, delete_file or retry"),
    };
    let out = private_root(&w.data_dir()).join(&name);
    let busy = w.jobs.lock().unwrap().iter().any(|j| j.kind == "private-data" && matches!(j.state, "queued" | "running") && j.output == out);
    if busy {
        return error(StatusCode::CONFLICT, "invalid_request_error", "this dataset's job is still running: wait for it or cancel it");
    }
    let args = vec!["private-data-review".into(), name, sha, action.into(), "--data-dir".into(), w.data_dir().display().to_string()];
    match run_command(args).await {
        Ok(ev) => info(ev),
        Err(e) => error(StatusCode::BAD_REQUEST, "invalid_request_error", e),
    }
}

/// `POST /v1/workshop/private-data/{name}/block` `{"id": n}`: the owner blocks kept item n (stricter only): its rows
/// leave the dataset, its hash (a video's too) goes on the blocklist, and it is listed as `owner_blocked`.
pub async fn block_post(State(s): State<AppState>, headers: HeaderMap, UrlPath(name): UrlPath<String>, Json(req): Json<Value>) -> Response {
    let w = match admin(&s, &headers) { Ok(w) => w, Err(r) => return r };
    if crate::foreign_origin(&s, &headers) {
        return crate::not_own_page("a private dataset can be changed");
    }
    if !plain(&name) {
        return error(StatusCode::BAD_REQUEST, "invalid_request_error", "not a dataset name");
    }
    let Some(id) = req["id"].as_u64() else {
        return error(StatusCode::BAD_REQUEST, "invalid_request_error", "\"id\" is the kept item's id");
    };
    let out = private_root(&w.data_dir()).join(&name);
    let busy = w.jobs.lock().unwrap().iter().any(|j| j.kind == "private-data" && matches!(j.state, "queued" | "running") && j.output == out);
    if busy {
        return error(StatusCode::CONFLICT, "invalid_request_error", "this dataset's job is still running: wait for it or cancel it");
    }
    let args = vec!["private-data-block".into(), name, id.to_string(), "--data-dir".into(), w.data_dir().display().to_string()];
    match run_command(args).await {
        Ok(ev) => info(ev),
        Err(e) => error(StatusCode::BAD_REQUEST, "invalid_request_error", e),
    }
}

/// Whether `p` is inside `<data>/private` (a retry's dataset): used by the job planner.
pub(crate) fn is_private_dataset_dir(data_dir: &Path, name: &str) -> bool {
    plain(name) && std::fs::read_to_string(private_root(data_dir).join(name).join("dataset.card.md"))
        .is_ok_and(|c| c.starts_with("<!-- prastara: private -->"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sha(b: &[u8]) -> String {
        sha2::Sha256::digest(b).iter().map(|x| format!("{x:02x}")).collect()
    }

    /// A Workshop over a temporary data folder whose Workshop folders are `workshop`, `private` and `src`.
    fn workshop(tag: &str) -> (Workshop, PathBuf) {
        let base = std::env::temp_dir().join(format!("ws-pv-{tag}-{}", std::process::id()));
        std::fs::remove_dir_all(&base).ok();
        let data = base.join("Strata-data");
        for d in ["workshop", "private/set", "models", "src"] {
            std::fs::create_dir_all(data.join(d)).unwrap();
        }
        std::fs::write(data.join("private/set/dataset.card.md"), "<!-- prastara: private -->\n# card\n").unwrap();
        let roots = [data.join("workshop"), data.join("private"), data.join("src")].iter().map(|r| r.canonicalize().unwrap()).collect();
        let w = Workshop { roots, out_dir: data.join("workshop").canonicalize().unwrap(), models_dir: data.join("models"), packs_dir: data.join("packs"),
                           aipacs_dir: data.join("aipacs"), jobs: Default::default(), next: std::sync::Mutex::new(1), gate: tokio::sync::Mutex::new(()),
                           server: Default::default(), mgr: Default::default() };
        (w, base)
    }

    fn rows(base: &Path, items: &[(&Path, &str)]) {
        let lines: String = items.iter().map(|(p, h)| format!("{}\n", serde_json::json!({"image": p.display().to_string(), "description": "d",
            "tags": [], "meta": {"sha256": h}}))).collect();
        std::fs::write(base.join("Strata-data/private/set/vision.jsonl"), lines).unwrap();
    }

    #[test]
    fn only_kept_unchanged_unblocked_pictures_inside_the_folders_are_served() {
        let (w, base) = workshop("pic");
        let src = base.join("Strata-data/src");
        let ok = src.join("a.png");
        std::fs::write(&ok, b"picture a").unwrap();
        let changed = src.join("b.jpg");
        std::fs::write(&changed, b"now different").unwrap();
        let blocked = src.join("c.webp");
        std::fs::write(&blocked, b"picture c").unwrap();
        let outside = base.join("outside.png");
        std::fs::write(&outside, b"outside").unwrap();
        let link = src.join("link.png");
        #[cfg(unix)]
        std::os::unix::fs::symlink(&outside, &link).unwrap();
        let text = src.join("notes.txt");
        std::fs::write(&text, b"t").unwrap();
        rows(&base, &[(&ok, &sha(b"picture a")), (&changed, &sha(b"before")), (&blocked, &sha(b"picture c")), (&outside, &sha(b"outside")),
                      (&link, &sha(b"outside")), (&text, &sha(b"t"))]);
        std::fs::write(base.join("Strata-data/private/blocklist.sha256"), format!("{} minor_safety\n", sha(b"picture c"))).unwrap();
        let (bytes, mime) = kept_picture(&w, "set", 0).unwrap();
        assert_eq!((bytes.as_slice(), mime), (&b"picture a"[..], "image/png"));
        assert!(kept_picture(&w, "set", 1).unwrap_err().contains("changed"));
        assert!(kept_picture(&w, "set", 2).unwrap_err().contains("blocklist"));
        assert!(kept_picture(&w, "set", 3).is_err(), "outside the Workshop's folders");
        #[cfg(unix)]
        assert!(kept_picture(&w, "set", 4).is_err(), "a link is not served");
        assert!(kept_picture(&w, "set", 5).unwrap_err().contains("not a picture"));
        assert!(kept_picture(&w, "set", 6).unwrap_err().contains("not a kept item"));
        assert!(kept_picture(&w, "../set", 0).is_err());
        assert!(kept_picture(&w, "other", 0).is_err());
        std::fs::remove_dir_all(&base).ok();
    }

    #[test]
    fn a_retry_job_is_planned_for_a_private_dataset_only() {
        let (w, base) = workshop("retry");
        let (kind, args, out) = w.plan_private(&serde_json::json!({"retry_of": "set", "model": "m1"})).unwrap();
        assert_eq!(kind, "private-data");
        assert!(args.windows(2).any(|a| a[0] == "--retry-of" && a[1] == "set"));
        assert!(out.ends_with("private/set"));
        assert!(args.windows(2).any(|a| a[0] == "--model" && a[1] == "m1"));
        // never "whatever is loaded": a retry names its model
        assert!(w.plan_private(&serde_json::json!({"retry_of": "set"})).unwrap_err().contains("\"model\""));
        assert!(w.plan_private(&serde_json::json!({"retry_of": "nope", "model": "m1"})).is_err());
        assert!(w.plan_private(&serde_json::json!({"retry_of": "../x"})).is_err());
        assert!(w.plan_private(&serde_json::json!({"retry_of": "set", "model": "openai/gpt-5.5"})).unwrap_err().contains("remote"));
        std::fs::remove_dir_all(&base).ok();
    }
}
