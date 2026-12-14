//! Prastara: a local AI server, written in Rust.
//!
//! Serves every installed model (the `strata-*.json` run configs of the models folder) through one address,
//! switching between them on request, with the OpenAI (`/v1/chat/completions`) and Anthropic (`/v1/messages`) APIs,
//! pictures and video frames, tool calls, and the web app. It drives the C++/CUDA engines over
//! their line protocol; prompts and token ids match PolyStrata's Python server exactly (golden tests).

mod agents;
mod media_files;
mod edit_controls;
mod image_search;
mod cluster;
mod cluster_tls;
mod cluster_workshop;
mod workshop;
mod server_tls;
mod machine;
mod optimizer;
mod clients;
mod experts;
mod gemini;
mod anthropic;
mod browser;
mod datasets;
mod browser_api;
mod browser_test;
mod computer;
mod api_monitor;
mod api_keys;
mod audio_api;
mod langdetect;
mod live_channel;
mod music;
mod code_run;
mod direction;
mod image_gen;
mod preview;
mod production;
mod queue;
mod remote;
mod manager;
mod minor_safety;
mod hub_api;
mod mcp_api;
mod mem;
mod doctor;
mod mcp;
mod memory;
mod media;
mod compose;
mod captions;
mod media_check;
mod media_analyze;
mod media_sing_check;
mod media_dub;
mod media_jobs;
mod model_remove;
mod monitor;
mod openai;
mod responses;
mod run;
mod server_tools;
mod settings;
mod snapshots;
mod structured;
mod unsloth;
mod web;
mod web_tools;
mod vani;
mod vani_talk;
mod skill_tools;
mod skills_api;
mod workflow_tools;

use anyhow::{bail, Context, Result};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use clap::Parser;
use manager::Manager;
use serde_json::json;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tower_http::services::{ServeDir, ServeFile};

#[derive(Parser)]
#[command(name = "am2strata", version, about = "Prastara: every installed model behind one address - OpenAI, Anthropic and Responses APIs, MCP tools, the web app")]
struct Args {
    /// folder with the strata-<model>.json run configs and the engines
    #[arg(long, default_value = "~/Development/PolyStrata")]
    models_dir: String,
    /// the model loaded at start and after an unload (id or a unique part of it; default: the first config's)
    #[arg(long)]
    model: Option<String>,
    /// port (default: the default model's config, else 8080)
    #[arg(long)]
    port: Option<u16>,
    /// address (default: the default model's config host, else 127.0.0.1)
    #[arg(long)]
    host: Option<String>,
    /// API key (default: the default model's config api_key)
    #[arg(long)]
    api_key: Option<String>,
    /// the web app's files (default: the Prastara app, web/ in the folder the binary was built in)
    #[arg(long)]
    web_dir: Option<String>,
    /// keep the last 100 API calls (bodies, output, timings) in memory for /api-monitor (also "api_monitor": true
    /// in the config)
    #[arg(long)]
    api_monitor: bool,
    /// where models downloaded from Hugging Face go (their files under models/, tokenizers under packs/)
    #[arg(long, default_value = "~/Development/Strata-data")]
    data_dir: String,
    /// do not load a model until the first request
    #[arg(long)]
    lazy: bool,
    /// seconds to wait for an engine to load
    #[arg(long, default_value_t = 900)]
    ready_timeout: u64,
    /// only check that the configs are readable and --model names one installed model, print its id, and exit
    /// (am2strata-run does this before it stops a running server)
    #[arg(long)]
    check: bool,
}

#[derive(Clone)]
pub struct AppState {
    pub mgr: Arc<Manager>,
    pub api_key: Option<String>,
    /// the run config's client profiles: other API keys, each with its tools (clients.rs)
    pub clients: Arc<clients::Clients>,
    /// the keys made while the server runs, and everyone's usage counts (api_keys.rs)
    pub keys: Arc<api_keys::ApiKeys>,
    /// the MCP servers: the default model's run config's and the app's (always there; it may have none)
    pub mcp: Option<Arc<mcp::McpHub>>,
    /// web origins besides this server's own that may change settings and run tools (the config's trusted_origins)
    pub trusted_origins: Vec<String>,
    pub api_monitor: Arc<api_monitor::ApiMonitor>,
    /// the Hugging Face download running or last run (Settings › Models)
    pub hub_job: Arc<std::sync::Mutex<serde_json::Value>>,
    pub models_dir: PathBuf,
    pub data_dir: PathBuf,
    /// running a chat's Python code for the canvas (POST /api/run)
    pub code_run: Arc<code_run::CodeRun>,
    pub code_run_config_on: bool,
    /// the canvas's pages, served sandboxed at /preview/<id>
    pub previews: Arc<preview::Previews>,
    /// the workers this server routes requests to (cluster.rs; none: a single machine)
    pub cluster: Arc<cluster::Cluster>,
    /// image generation (v2): the am2strata-media engine process
    pub media: Arc<image_gen::Media>,
    /// media jobs a chat's tools queued (media_jobs.rs)
    pub media_jobs: Arc<media_jobs::Jobs>,
}

/// A web page of another origin sent this: its Origin is neither this server's address nor a trusted one (no Origin
/// is a client that is no browser). Settings, the run config and MCP tools refuse it (serve/server.py).
pub fn foreign_origin(state: &AppState, headers: &HeaderMap) -> bool {
    let origin = headers.get("origin").and_then(|v| v.to_str().ok()).unwrap_or("").trim_end_matches('/');
    let host = headers.get("host").and_then(|v| v.to_str().ok()).unwrap_or("");
    !origin.is_empty() && origin.split("://").last() != Some(host) && !state.trusted_origins.iter().any(|t| t == origin)
}

pub fn not_own_page(what: &str) -> Response {
    error(StatusCode::FORBIDDEN, "permission_error",
          format!("{what} only from Prastara's own page (or an origin in the config's trusted_origins)"))
}

/// The priority and client of a request, for the queue: high for this server's own page (a person waiting), normal
/// for API calls, or what `x-strata-priority` asks (a client profile's key may ask normal or low, not high).
async fn priority_scope(axum::extract::State(s): axum::extract::State<AppState>, req: axum::extract::Request,
                        next: axum::middleware::Next) -> axum::response::Response {
    use crate::queue::Priority;
    let h = req.headers();
    let own_page = h.contains_key("origin") && !foreign_origin(&s, h);
    let client_profile = if authorized(&s, h) { None } else { clients::given_key(h).and_then(|k| s.clients.by_key(k)).map(|p| p.name.clone()) };
    let asked = h.get("x-strata-priority").and_then(|v| v.to_str().ok()).and_then(Priority::parse);
    let mut p = asked.unwrap_or(if own_page { Priority::High } else { Priority::Normal });
    if client_profile.is_some() && p == Priority::High {
        p = Priority::Normal;
    }
    let client = client_profile.unwrap_or_else(|| if own_page { "web".into() } else { "api".into() });
    crate::queue::PRIORITY.scope(p, crate::queue::CLIENT.scope(client, next.run(req))).await
}

/// Requests waiting for the GPU's turn from which an answer carries a "busy" warning.
const BUSY_WAITING: usize = 4;

/// Every 503 and 429 gets a Retry-After (a client backs off instead of hammering a PC that is busy or short of
/// memory); every API answer made while the PC is short of memory or the queue is long carries `x-strata-warning`.
async fn overload_headers(axum::extract::State(s): axum::extract::State<AppState>, req: axum::extract::Request, next: axum::middleware::Next) -> axum::response::Response {
    let api = { let p = req.uri().path(); p.starts_with("/v1") || p.starts_with("/api/inference") };
    let mut r = next.run(req).await;
    let st = r.status();
    if (st == StatusCode::SERVICE_UNAVAILABLE || st == StatusCode::TOO_MANY_REQUESTS) && !r.headers().contains_key("retry-after") {
        r.headers_mut().insert("retry-after", axum::http::HeaderValue::from_static("30"));
    }
    if api {
        let (avail, total) = (mem::available_gb(), mem::total_gb());
        let waiting = s.mgr.queue.waiting();
        let mut w = Vec::new();
        if mem::low(avail, total) {
            w.push(format!("low memory: {avail:.1} GB free"));
            s.mgr.monitor.notice("this PC is low on free memory: new models and media jobs may wait, or be refused");
        }
        if waiting >= BUSY_WAITING {
            w.push(format!("busy: {waiting} requests waiting for their turn"));
            s.mgr.monitor.notice("the server is busy: requests are waiting for their turn");
        }
        if let (false, Ok(v)) = (w.is_empty(), axum::http::HeaderValue::from_str(&w.join("; "))) {
            r.headers_mut().insert("x-strata-warning", v);
        }
    }
    r
}

/// A body axum could not read (broken JSON, a wrong content type, too large) is refused by axum before the handler
/// runs, in plain text. Two things are put right here, for every route at once:
/// - a caller without a valid key gets the 401 the handler would have given: the key comes before the body, so a
///   stranger learns nothing from a route (not even that it reads JSON);
/// - everyone else gets the refusal in the APIs' JSON error shape, like every other refusal.
/// Not for the two places whose proof is not a key header: a worker's pairing code and Gemini's `?key=`.
async fn body_rejections(axum::extract::State(s): axum::extract::State<AppState>, req: axum::extract::Request, next: axum::middleware::Next) -> Response {
    let stranger = !api_authorized(&s, req.headers());
    let own_proof = { let p = req.uri().path(); p == "/api/cluster/join" || p.starts_with("/v1beta/") };
    let r = next.run(req).await;
    let st = r.status();
    let plain = r.headers().get(axum::http::header::CONTENT_TYPE).and_then(|v| v.to_str().ok()).is_some_and(|c| c.starts_with("text/plain"));
    if !plain || !matches!(st, StatusCode::BAD_REQUEST | StatusCode::PAYLOAD_TOO_LARGE | StatusCode::UNSUPPORTED_MEDIA_TYPE | StatusCode::UNPROCESSABLE_ENTITY) {
        return r;
    }
    if stranger && !own_proof {
        return error(StatusCode::UNAUTHORIZED, "authentication_error", "a valid API key is required");
    }
    let why = axum::body::to_bytes(r.into_body(), 4096).await.map(|b| String::from_utf8_lossy(&b).into_owned()).unwrap_or_default();
    error(st, "invalid_request_error", if why.is_empty() { "the request body could not be read".to_string() } else { why })
}

/// A panic in a handler, as a 500 in the APIs' error shape (the panic itself is logged).
fn panic_answer(err: Box<dyn std::any::Any + Send + 'static>) -> axum::http::Response<axum::body::Body> {
    let what = err.downcast_ref::<String>().cloned().or_else(|| err.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_default();
    tracing::error!("a request handler panicked: {what}");
    error(StatusCode::INTERNAL_SERVER_ERROR, "server_error",
          "the server hit an internal error on this request (its log has the details); it keeps running: send the request again")
}

pub fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

pub fn error(status: StatusCode, kind: &str, message: impl Into<String>) -> Response {
    (status, Json(json!({"error": {"type": kind, "message": message.into()}}))).into_response()
}

pub fn authorized(state: &AppState, headers: &HeaderMap) -> bool {
    let Some(key) = state.api_key.as_deref().filter(|k| !k.is_empty()) else { return true };
    let bearer = headers.get("authorization").and_then(|v| v.to_str().ok()).and_then(|v| v.strip_prefix("Bearer "));
    let x_key = headers.get("x-api-key").and_then(|v| v.to_str().ok());
    // compared in constant time (the key is not guessed byte by byte from response times)
    let same = |given: Option<&str>| given.is_some_and(|g| {
        let (a, b) = (g.as_bytes(), key.as_bytes());
        a.len() == b.len() && a.iter().zip(b).fold(0u8, |d, (x, y)| d | (x ^ y)) == 0
    });
    same(bearer) || same(x_key)
}

/// Who may use the model APIs (chat, messages, responses, Gemini, media): the main key (Some(the "default" profile,
/// if the run config has one)), or a client profile's key (Some(Some(that profile))). None: neither. The server's
/// settings stay the main key's (`authorized`).
pub fn api_access(state: &AppState, headers: &HeaderMap) -> Option<Option<clients::Profile>> {
    if authorized(state, headers) {
        return Some(state.clients.default.clone());
    }
    let k = clients::given_key(headers)?;
    // a key this worker minted for its master (cluster.rs): the model APIs, no tools of a profile
    if state.cluster.is_master_key(k, cluster_tls::peer_of(headers)) {
        return Some(None);
    }
    state.clients.by_key(k).map(Some)
}

/// The main key, or (on a worker) a key it gave its master: what the master polls, the model list and the queue.
pub fn authorized_or_master(state: &AppState, headers: &HeaderMap) -> bool {
    authorized(state, headers) || clients::given_key(headers).is_some_and(|k| state.cluster.is_master_key(k, cluster_tls::peer_of(headers)))
}

/// On a worker: the request came from a cluster master, with the key this worker gave it (on its pinned link).
pub fn is_master_request(state: &AppState, headers: &HeaderMap) -> bool {
    !authorized(state, headers)
        && clients::given_key(headers).is_some_and(|k| state.cluster.is_master_key(k, cluster_tls::peer_of(headers)))
}

/// On a worker: the tool sets a master sent with a request it routed here (x-strata-routed-tools: the caller's
/// profile on the master, without memory and MCP, which stay there), as a profile of its own. None without the header.
pub fn routed_profile(state: &AppState, headers: &HeaderMap) -> Option<clients::Profile> {
    if !is_master_request(state, headers) {
        return None;
    }
    let sets = headers.get("x-strata-routed-tools")?.to_str().ok()?;
    let tools = sets.split(',').map(str::trim).filter(|t| *t != "memory" && clients::SETS.contains(t)).map(str::to_string).collect();
    let who = headers.get("x-strata-routed-for").and_then(|v| v.to_str().ok()).unwrap_or("master");
    Some(clients::Profile::generated(format!("routed:{who}"), tools, "routed".into()))
}

/// Run a request's work as its own task (with the queue's priority and client carried over) and wait for it. If the
/// client goes away, only the waiting stops: the work finishes and its GPU turn is held until then.
pub async fn run_detached<F>(fut: F) -> Response
where F: std::future::Future<Output = Response> + Send + 'static {
    match tokio::spawn(crate::queue::carry(fut)).await {
        Ok(r) => r,
        Err(e) => error(StatusCode::INTERNAL_SERVER_ERROR, "server_error", format!("the job stopped: {e}")),
    }
}

pub fn api_authorized(state: &AppState, headers: &HeaderMap) -> bool {
    api_access(state, headers).is_some()
}

/// The key in use when the default model's run config has none: the newest other run config's `api_key` (the key the
/// server ran with before its default model changed), so a new default never leaves the server open by accident.
fn other_key(models: &[manager::ModelEntry], default: &str) -> Option<String> {
    let mut with_key: Vec<&manager::ModelEntry> = models.iter()
        .filter(|m| m.id != default && m.cfg.api_key.as_deref().is_some_and(|k| !k.is_empty())).collect();
    with_key.sort_by_key(|m| std::cmp::Reverse(std::fs::metadata(&m.path).and_then(|md| md.modified()).ok()));
    let m = with_key.first()?;
    let distinct: std::collections::HashSet<_> = with_key.iter().filter_map(|m| m.cfg.api_key.as_deref()).collect();
    tracing::warn!("{default}'s run config has no api_key: using the one in {} (set \"api_key\" there to choose){}",
                   m.path.display(), if distinct.len() > 1 { "; the run configs hold different keys, the newest was taken" } else { "" });
    m.cfg.api_key.clone()
}

/// The names this server answers to: IP addresses, localhost, this PC's name (and name.local), the hosts of the
/// trusted origins and the config's `allowed_hosts`. A request for any other Host is refused: a web page that points
/// its own domain at this PC (DNS rebinding) would otherwise pass for this server's own page.
#[derive(Clone)]
pub struct Hosts(Arc<Vec<String>>);

impl Hosts {
    pub fn new(trusted_origins: &[String], extra: &[String]) -> Hosts {
        let mut v: Vec<String> = vec!["localhost".into()];
        if let Ok(h) = std::fs::read_to_string("/etc/hostname") {
            let h = h.trim().to_lowercase();
            if !h.is_empty() {
                // this PC's name under the usual LAN suffixes (mDNS, routers)
                for suffix in ["local", "lan", "home", "localdomain", "internal", "home.arpa"] {
                    v.push(format!("{h}.{suffix}"));
                }
                v.push(h);
            }
        }
        // its Tailscale name (MagicDNS)
        if let Ok(o) = std::process::Command::new(crate::server_tls::program("tailscale")).args(["status", "--json"]).output() {
            if let Some(name) = serde_json::from_slice::<serde_json::Value>(&o.stdout).ok()
                .and_then(|j| j["Self"]["DNSName"].as_str().map(|d| d.trim_end_matches('.').to_lowercase())).filter(|d| !d.is_empty()) {
                v.push(name);
            }
        }
        v.extend(trusted_origins.iter().filter_map(|o| o.split("://").nth(1)).map(|h| strip_port(h).to_lowercase()));
        v.extend(extra.iter().map(|h| h.to_lowercase()));
        Hosts(Arc::new(v))
    }

    pub fn allows(&self, host: &str) -> bool {
        let name = strip_port(host).trim_start_matches('[').trim_end_matches(']').to_lowercase();
        name.parse::<std::net::IpAddr>().is_ok() || name.ends_with(".localhost") || self.0.iter().any(|h| *h == name)
    }
}

fn strip_port(h: &str) -> &str {
    if h.starts_with('[') {
        return h.split(']').next().map(|x| &h[..x.len() + 1]).unwrap_or(h);
    }
    match h.rsplit_once(':') {
        Some((n, p)) if p.chars().all(|c| c.is_ascii_digit()) && !n.contains(':') => n,
        _ => h,
    }
}

async fn check_host(axum::extract::State(hosts): axum::extract::State<Hosts>, req: axum::extract::Request, next: axum::middleware::Next) -> Response {
    let host = req.headers().get("host").and_then(|v| v.to_str().ok()).unwrap_or("");
    if !host.is_empty() && !hosts.allows(host) {
        return error(StatusCode::MISDIRECTED_REQUEST, "permission_error",
                     format!("this server does not answer to the name {host:?}: add it to \"allowed_hosts\" in the run config"));
    }
    next.run(req).await
}

/// `~/` expanded (for the modules that take paths from requests or the run config).
pub fn expand_path(p: &str) -> PathBuf {
    expand(p)
}

fn expand(p: &str) -> PathBuf {
    match p.strip_prefix("~/") {
        Some(rest) => std::env::var("HOME").or_else(|_| std::env::var("USERPROFILE")).map(|h| PathBuf::from(h).join(rest)).unwrap_or_else(|_| PathBuf::from(p)),
        None => PathBuf::from(p),
    }
}

/// Prastara's own web app: `web/` beside the binary or in a folder above it (target/release/am2strata ->
/// <am2strata folder>/web), so the folder can be moved or renamed.
fn own_web_dir() -> Option<PathBuf> {
    let exe = std::env::current_exe().ok()?.canonicalize().ok()?;
    exe.ancestors().skip(1).take(4).map(|d| d.join("web")).find(|w| w.join("index.html").exists())
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()))
        .init();
    // `am2strata agent ...`: the coding agents' command lives in am2strata-run, beside this binary
    if matches!(std::env::args().nth(1).as_deref(), Some("agent" | "agentrun")) {
        let exe = std::env::current_exe()?.with_file_name(if cfg!(windows) { "am2strata-run.exe" } else { "am2strata-run" });
        let status = std::process::Command::new(&exe).args(std::env::args_os().skip(1)).status()
            .map_err(|e| anyhow::anyhow!("{}: {e}", exe.display()))?;
        std::process::exit(status.code().unwrap_or(1));
    }
    let args = Args::parse();
    let dir = expand(&args.models_dir);
    let models = manager::scan(&dir);
    if models.is_empty() {
        let found: Vec<String> = std::fs::read_dir(&dir).map(|rd| rd.flatten().map(|e| e.file_name().to_string_lossy().into_owned())
            .filter(|n| n.starts_with("strata-") && n.ends_with(".json")).collect()).unwrap_or_default();
        if found.is_empty() {
            bail!("no strata-*.json run configs in {}", dir.display());
        }
        let why: Vec<String> = found.iter().map(|n| match strata_engine::RunConfig::load(dir.join(n)) {
            Ok(c) => format!("{n}: its engine {} does not exist (deploy/build-engines.sh builds it)", c.exe.display()),
            Err(e) => format!("{n}: {e}"),
        }).collect();
        bail!("no usable run config in {}:\n  {}", dir.display(), why.join("\n  "));
    }
    let default = match &args.model {
        Some(m) => {
            let hits: Vec<_> = models.iter().filter(|e| e.id == *m || e.id.contains(m.as_str())).collect();
            match hits.as_slice() {
                [one] => one.id.clone(),
                [] => bail!("no installed model matches {m:?}; installed: {}", models.iter().map(|e| e.id.as_str()).collect::<Vec<_>>().join(", ")),
                _ => hits.iter().find(|e| e.id == *m).map(|e| e.id.clone()).with_context(|| format!("{m:?} matches several models"))?,
            }
        }
        // the first model this machine can run (a config `pull` marked unavailable sorts in the list but never starts)
        None => match models.iter().find(|e| manager::runnable(e).is_ok()) {
            Some(e) => e.id.clone(),
            None => bail!("no model in {} can run on this machine: {}", dir.display(),
                models.iter().map(|e| manager::runnable(e).unwrap_err().to_string()).collect::<Vec<_>>().join("; ")),
        },
    };
    let first = models.iter().find(|e| e.id == default).cloned().expect("default exists");
    if args.check {
        println!("{default}");
        return Ok(());
    }
    let host = args.host.or(first.cfg.host.clone()).unwrap_or_else(|| "127.0.0.1".into());
    let port = args.port.or(first.cfg.port).unwrap_or(8080);
    let api_key = args.api_key.or(first.cfg.api_key.clone()).filter(|k| !k.is_empty())
        .or_else(|| other_key(&models, &default));
    for m in &models {
        tracing::info!(id = %m.id, context = m.cfg.max_context(), images = m.cfg.vision.is_some(), "installed model");
    }
    // queue_max_wait_s (the default model's run config): how long a job may wait for its turn before it is refused
    let max_wait = first.cfg.rest.get("queue_max_wait_s").and_then(|v| v.as_f64()).filter(|v| *v > 0.0).map(Duration::from_secs_f64);
    let mgr = Arc::new(Manager::new(models, dir.clone(), default.clone(), Duration::from_secs(args.ready_timeout), expand(&args.data_dir), max_wait));
    let switch = first.cfg.rest.get("switch_on_request") == Some(&serde_json::Value::Bool(true));
    mgr.switch_on_request.store(switch, std::sync::atomic::Ordering::Relaxed);
    for g in &mgr.hw.gpus {
        tracing::info!("GPU {}: {} ({} MiB, sm_{})", g.index, g.name, g.vram_mib, g.arch);
    }
    let video = if media::ffmpeg_available() { "with ffmpeg".to_string() } else {
        format!("need ffmpeg ({})", crate::doctor::install_hint(std::env::consts::OS, "ffmpeg", "ffmpeg", "Gyan.FFmpeg"))
    };
    tracing::info!("RAM {} MiB, {} CPUs; video frames {}", mgr.hw.ram_mib, mgr.hw.cpus, video);
    if !args.lazy {
        mgr.load(&default).await.with_context(|| format!("loading {default}"))?;
    }
    // the run config's MCP servers and the app's (Settings › Tools)
    let hub = mcp::McpHub::from_config(&first.cfg.rest, Some(expand(&args.data_dir).join("mcp-servers.json"))).map_err(anyhow::Error::msg)?;
    hub.start();
    let trusted_origins: Vec<String> = first.cfg.rest.get("trusted_origins").and_then(|v| v.as_array())
        .map(|a| a.iter().filter_map(|x| x.as_str().map(|s| s.trim_end_matches('/').to_string())).collect()).unwrap_or_default();
    let monitor_on = args.api_monitor || first.cfg.rest.get("api_monitor") == Some(&serde_json::Value::Bool(true));
    if monitor_on {
        tracing::info!("API monitor on: the last 100 API calls are kept in memory, at /api-monitor");
    }
    let extra_hosts: Vec<String> = first.cfg.rest.get("allowed_hosts").and_then(|v| v.as_array())
        .map(|a| a.iter().filter_map(|x| x.as_str().map(str::to_string)).collect()).unwrap_or_default();
    let hosts = Hosts::new(&trusted_origins, &extra_hosts);
    // HTTPS (server_tls.rs): checked now so a wrong "tls" block stops the start; turned on once the app exists
    let tls_cfg = server_tls::Config::from_config(&first.cfg.rest).map_err(anyhow::Error::msg)?;
    tracing::info!("answering to IP addresses, localhost and {}", hosts.0.join(", "));
    let loopback = matches!(host.as_str(), "127.0.0.1" | "::1" | "localhost");
    let flag = |k: &str| first.cfg.rest.get(k).and_then(|v| v.as_bool());
    let _ = media::POLICY.set(media::SourcePolicy { local_files: flag("allow_local_files").unwrap_or(loopback),
                                                     private_urls: flag("allow_private_urls").unwrap_or(false) });
    let mut code_run = code_run::CodeRun::from_config(&first.cfg.rest);
    if api_key.as_deref().unwrap_or("").is_empty() && !loopback {
        tracing::warn!("no API key and listening on {host}: anyone on the network can use this server; set \"api_key\" in the run config");
        if code_run.enabled {
            tracing::warn!("running code (the canvas) is off: it needs an API key when the server listens beyond this PC");
            code_run.enabled = false;
            code_run.needs_key = true;
        }
    }
    // client profiles: an API key per client, with its tools (clients.rs)
    // keys made while the server runs (api_keys.rs): each is a client profile too
    let keys = api_keys::ApiKeys::open(Some(&expand(&args.data_dir)));
    keys.start_flush();
    let clients = clients::Clients::from_config(&first.cfg.rest, api_key.as_deref()).map_err(anyhow::Error::msg)?.with_generated(keys.clone());
    // remote models (remote/): off unless the run config has a "remote" block
    remote::init(&first.cfg.rest, &expand(&args.data_dir), Some(first.path.clone())).map_err(anyhow::Error::msg)?;
    if !clients.is_empty() {
        tracing::info!("client profiles: {}", clients.names().join(", "));
    }
    // the models to try, in order, when the one asked for cannot load
    *mgr.preferences.write().unwrap() = first.cfg.rest.get("model_preferences").and_then(|v| v.as_array())
        .map(|a| a.iter().filter_map(|x| x.as_str().map(str::to_string)).collect()).unwrap_or_default();
    // quick switching: the switch costs learnt before, and the files of a model a job waits for warmed up
    mgr.seed_switch_costs();
    {
        let mgr = mgr.clone();
        tokio::spawn(async move {
            loop {
                tokio::time::sleep(Duration::from_secs(3)).await;
                mgr.warm_wanted();
            }
        });
    }
    let cluster = Arc::new(match cluster::Cluster::from_config(&first.cfg.rest, Some(&expand(&args.data_dir))) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("am2strata: {e}");
            std::process::exit(2);
        }
    });
    if !cluster.is_empty() {
        tracing::info!("cluster: master of {}", cluster.workers().iter().map(|w| format!("{} ({})", w.name, w.url)).collect::<Vec<_>>().join(", "));
    }
    cluster.start(port);
    let clients = Arc::new(clients);
    let _ = mgr.clients.set(clients.clone());
    let state = AppState { mgr: mgr.clone(), api_key, clients: clients.clone(), keys: keys.clone(), mcp: Some(hub.clone()), trusted_origins,
                           api_monitor: api_monitor::ApiMonitor::new(monitor_on, Some(expand(&args.data_dir).join("api-calls"))),
                           hub_job: Arc::new(std::sync::Mutex::new(json!({"state": "idle"}))),
                           models_dir: dir.clone(), data_dir: expand(&args.data_dir),
                           code_run: Arc::new(code_run),
                           code_run_config_on: first.cfg.rest.get("code_run") != Some(&serde_json::Value::Bool(false)),
                           previews: Arc::new(preview::Previews::default()),
                           cluster: cluster.clone(),
                           media: Arc::new(image_gen::Media::new(&expand(&args.data_dir), &first.cfg.rest)),
                           media_jobs: Arc::new(media_jobs::Jobs::new()) };
    // media jobs kept across restarts; the ones the server stopped in run again
    let _ = media::ENGINE.set(state.media.clone()); // MP4/H.264 frames without ffmpeg (media.rs rust_frames)
    // the media library: what the server makes and what it is sent, kept for use again by id (media_files.rs)
    let max_gib = first.cfg.rest.get("media_files_max_gib").and_then(|v| v.as_f64()).unwrap_or(10.0);
    let max_age = first.cfg.rest.get("media_files_max_age_days").and_then(|v| v.as_f64()).unwrap_or(90.0);
    let _ = media_files::FILES.set(Arc::new(media_files::Library::open_with_age(expand(&args.data_dir).join("media-files"), max_gib, max_age)));
    // the age limit is checked when the library is used, and once a day in case it is not
    tokio::spawn(async {
        loop {
            tokio::time::sleep(Duration::from_secs(86400)).await;
            if let Some(l) = media_files::FILES.get() {
                l.expire();
            }
        }
    });
    let unfinished = state.media_jobs.open(expand(&args.data_dir).join("media-jobs"));
    state.media_jobs.bind(state.clone());
    let _ = mgr.code.set(state.code_run.clone());
    let _ = mgr.media_check.set(Arc::new(media_check::Checker::new(Arc::new(state.clone()))));
    let _ = mgr.media_dub.set(Arc::new(media_dub::Dubbing::new(Arc::new(state.clone()))));
    state.media_jobs.resume(unfinished);
    vani::start_watch(state.clone());
    let _ = mgr.media_jobs.set(state.media_jobs.clone());
    let _ = mgr.web.set(Arc::new(web_tools::WebTools::from_config(&first.cfg.rest)));
    let _ = mgr.skills.set(Arc::new(skill_tools::SkillServer::from_config(&first.cfg.rest, expand(&args.data_dir))
        .with_self(format!("http://127.0.0.1:{port}"), state.api_key.clone())));
    // the specialist models the main model consults (ask_expert); a bad entry is skipped with a warning above. Our own listen
    // address lets call() refuse an expert whose url points back at us (it would wait for this chat's own GPU turn and hang).
    // The cluster lets a worker-form expert reach its paired worker over that worker's pinned mutual-TLS client at call time.
    let experts = crate::experts::Experts::from_config(&first.cfg.rest)
        .with_self_addr(&host, port)
        .with_cluster(cluster.clone());
    if !experts.is_empty() {
        tracing::info!("ask_expert: {} expert(s) configured", experts.len());
    }
    let _ = mgr.experts.set(Arc::new(experts));
    let _ = mgr.browser.set(Arc::new(browser::Browsers::new(browser::Settings::from_config(&first.cfg.rest, &expand(&args.data_dir)))));
    // browser-use sessions are thrown away: one idle for 10 minutes ends, its tabs and context (cookies, cache,
    // storage) deleted, and the server's browser closes with its profile when no session is left (browser.rs)
    let sweep = mgr.clone();
    tokio::spawn(async move {
        loop {
            tokio::time::sleep(Duration::from_secs(60)).await;
            let mut all = browser_api::others();
            all.extend(sweep.browser.get().cloned());
            for b in all {
                b.sweep_idle().await;
            }
        }
    });
    // the sandbox VM (computer/vm): made before computer use, whose "vm" mode drives it; it starts only when used
    #[cfg(target_os = "linux")]
    computer::vm::Vm::init(&expand(&args.data_dir));
    // desktop computer use: the mode and preset from the run config (off by default; the backend is this platform's)
    let _ = mgr.computer.set(Arc::new(computer::Computers::new(computer::settings::Config::from_config(&first.cfg.rest, &expand(&args.data_dir)))));
    // the Workshop: convert, quantize and merge jobs (workshop.rs)
    let ws = workshop::Workshop::init(&dir, &expand(&args.data_dir), &first.cfg.rest);
    ws.set_server(&host, port, state.api_key.clone());
    ws.set_manager(mgr.clone());
    cluster_workshop::init(&first.cfg.rest);
    let web_dir = match args.web_dir.map(|p| expand(&p)) {
        Some(d) => d,
        None => own_web_dir().context("the Prastara web app (web/ in the am2strata folder) was not found; pass --web-dir")?,
    };
    captions::set_font_dir(&web_dir); // the caption fonts ship in web/fonts/captions
    let app = Router::new()
        .route("/health", get(web::health))
        .route("/api/health", get(unsloth::health))
        .route("/api/inference/loaded-models", get(unsloth::loaded_models))
        .route("/api/inference/status", get(unsloth::status))
        .route("/api/inference/load", post(unsloth::load))
        .route("/v1/models", get(openai::models))
        .route("/v1/chat/completions", post(openai::chat))
        .route("/v1/responses", post(responses::responses))
        .route("/v1/responses/{*rest}", get(responses::not_stored).post(responses::not_stored).delete(responses::not_stored))
        .route("/v1/messages", post(anthropic::messages))
        .route("/v1/messages/count_tokens", post(anthropic::count_tokens))
        .route("/api/system", get(web::system))
        .route("/api/models", get(web::list_models))
        .route("/api/models/current", get(web::current_model))
        .route("/api/models/load", post(web::load_model))
        .route("/api/models/unload", post(web::unload_model))
        .route("/api/queue", get(web::queue))
        .route("/api/queue/{id}/cancel", post(web::queue_cancel))
        .route("/api/gpus", get(web::gpus))
        .route("/api/machine", get(web::machine))
        .route("/api/cluster", get(cluster::status))
        .route("/api/cluster/system", get(cluster::systems))
        .route("/api/cluster/pair", post(cluster::pair))
        .route("/api/cluster/join", post(cluster::join))
        .route("/api/cluster/forget", post(cluster::forget))
        .route("/api/cluster/workers/{name}", axum::routing::delete(cluster::remove))
        // Workshop jobs across the cluster (cluster_workshop.rs): the nodes for the master's "Run on"; the rest a worker
        // answers for a master's key on its pinned link only
        .route("/api/cluster/workshop", get(cluster_workshop::nodes_get))
        .route("/api/cluster/workshop/caps", get(cluster_workshop::caps_get))
        .route("/api/cluster/files/{sha}", get(cluster_workshop::blob_get).put(cluster_workshop::blob_put).layer(axum::extract::DefaultBodyLimit::disable()))
        .route("/api/cluster/workshop/jobs", post(cluster_workshop::jobs_post))
        .route("/api/cluster/workshop/jobs/{id}", get(cluster_workshop::job_get).delete(cluster_workshop::job_delete))
        .route("/api/cluster/workshop/jobs/{id}/outputs", get(cluster_workshop::job_outputs))
        .route("/api/cluster/workshop/jobs/{id}/file", get(cluster_workshop::job_file))
        .route("/api/machine/measure", post(web::machine_measure))
        .route("/api/optimise", get(web::optimise_status))
        .route("/api/models/{id}/optimise", post(web::optimise))
        .route("/api/models/{id}/tuned", post(web::set_tuned))
        .route("/api/tools/approve", post(browser::approve))
        .route("/api/browser", get(browser_api::status))
        .route("/api/browser/step", post(browser_api::step))
        .route("/api/browser/view", get(browser_api::view))
        .route("/api/browser/approvals", get(browser_api::approvals_get))
        .route("/api/browser/test", post(browser_api::test_run))
        .route("/api/browser/tests/{name}", get(browser_api::test_get).put(browser_api::test_put).delete(browser_api::test_delete))
        .route("/api/datasets", get(browser_api::datasets_list).post(browser_api::datasets_post))
        .route("/api/datasets/{name}", get(browser_api::dataset_get).delete(browser_api::dataset_delete))
        .route("/v1/mcp/browser", post(browser_api::mcp))
        .route("/api/skills", get(skills_api::list))
        .route("/api/skills/call", post(skills_api::call))
        .route("/api/skills/diagrams/{file}", get(skills_api::diagram))
        .route("/api/skills/{name}", get(skills_api::get))
        .route("/api/web/fetch", post(skills_api::web_fetch))
        .route("/v1/mcp/skills", post(skills_api::mcp))
        .route("/api/workflow", get(workflow_tools::overview))
        .route("/api/workflow/decide", post(workflow_tools::decide_route))
        .route("/api/workflow/replies/{id}", post(workflow_tools::reply_route))
        .route("/api/workflow/file", get(workflow_tools::file_route))
        .route("/api/cache/snapshots/clear", post(web::clear_snapshots))
        .route("/api/models/{id}", axum::routing::delete(model_remove::remove))
        .route("/api/models/{id}/removal", get(model_remove::removal))
        .route("/api/media/models/{name}", axum::routing::delete(model_remove::media_remove))
        .route("/api/media/models/{name}/removal", get(model_remove::media_removal))
        .route("/api/media/capabilities", get(media_jobs::capabilities))
        .route("/api/media/genres", get(music::genres))
        .route("/api/jobs", post(media_jobs::again))
        .route("/v1/media/productions", post(media_jobs::productions))
        .route("/v1/media/videos/compose", post(compose::compose_videos))
        .route("/v1/media/thumbnails", post(compose::thumbnails))
        .route("/v1/media/check", post(media_check::check_endpoint))
        .route("/v1/media/analyze", post(media_analyze::analyze_endpoint))
        .route("/v1/media/sing-check", post(media_sing_check::sing_check_endpoint))
        .route("/v1/media/syllables", post(media_sing_check::syllables_endpoint))
        .route("/v1/media/dub", post(media_dub::dub_endpoint))
        .route("/api/jobs/{id}", get(media_jobs::status))
        .route("/api/vani", get(vani::overview))
        .route("/api/vani/voices", get(vani::voices))
        .route("/api/vani/voices/{id}", axum::routing::delete(vani::voice_delete))
        .route("/api/vani/voices/{id}/audio", get(vani::voice_clip))
        .route("/api/vani/jobs", get(vani::jobs).post(vani::submit))
        .route("/api/vani/batch", post(vani::batch))
        .route("/api/vani/talk/turn", post(vani_talk::turn))
        .route("/api/vani/watch", get(vani::watch_get).post(vani::watch_post))
        .route("/api/vani/watch/{id}", axum::routing::delete(vani::watch_delete))
        .route("/v1/search/images", post(image_search::images))
        .route("/v1/search/reverse", post(image_search::reverse))
        .route("/v1/media/files", get(media_files::list).post(media_files::upload))
        .route("/v1/media/files/{id}", get(media_files::get).delete(media_files::delete).patch(media_files::patch))
        .route("/v1/media/files/{id}/content", get(media_files::content))
        .route("/v1/media/jobs/{id}", get(media_jobs::status))
        .route("/v1/media/jobs/{id}/content", get(media_jobs::content))
        .route("/v1/media/jobs/{id}/captions.srt", get(media_jobs::captions))
        .route("/api/models/updates", get(hub_api::updates))
        .route("/api/models/update", post(hub_api::update))
        .route("/api/requests", get(api_monitor::requests))
        .route("/api/requests/clear", post(api_monitor::clear))
        .route("/api/hub/quants", post(hub_api::quants))
        .route("/api/hub/pull", get(hub_api::status).post(hub_api::pull))
        .route("/api/run", get(code_run::info).post(code_run::run))
        .route("/v1/images/generations", post(image_gen::generations))
        .route("/v1/images/edits", post(image_gen::edits))
        .route("/v1/videos/generations", post(image_gen::video_generations))
        .route("/v1/videos/animate", post(image_gen::video_animate))
        .route("/v1/audio/transcriptions", post(audio_api::transcriptions))
        .route("/v1/audio/translations", post(audio_api::translations))
        .route("/v1/audio/speech", post(audio_api::speech))
        .route("/v1/audio/music", post(music::music))
        .route("/api/media/audio/device", post(audio_api::set_device))
        .route("/api/memory", get(memory::list).post(memory::add))
        .route("/v1/memory", get(memory::v1_list).post(memory::v1_add))
        .route("/v1/memory/{id}", axum::routing::delete(memory::v1_delete))
        .route("/api/memory/settings", post(memory::set_settings))
        .route("/api/memory/{id}", axum::routing::delete(memory::delete))
        .route("/api/media/models", get(image_gen::models))
        .route("/api/media/models/pull", get(image_gen::pull_status).post(image_gen::pull))
        .route("/api/media/models/default", post(image_gen::set_default))
        .route("/api/media/licenses/accept", post(image_gen::accept_license))
        .route("/api/preview", post(preview::create))
        .route("/preview/{id}", get(preview::show))
        .route("/load", post(api_monitor::load))
        .route("/unload", post(api_monitor::unload))
        .route("/settings", get(web::settings_get).post(web::settings_post))
        .route("/config", get(web::config_get).post(web::config_post))
        .route("/v1/workshop/jobs", get(workshop::jobs_get).post(workshop::jobs_post))
        .route("/v1/workshop/jobs/{id}", get(workshop::job_get).delete(workshop::job_delete))
        .route("/v1/workshop/files", get(workshop::files_get))
        .route("/v1/workshop/library", get(workshop::library_get).post(workshop::library_post))
        .route("/v1/workshop/uploads", axum::routing::post(workshop::upload_post))
        .route("/v1/workshop/upload", axum::routing::put(workshop::upload_put).layer(axum::extract::DefaultBodyLimit::disable()))
        .route("/v1/workshop/upload-folder", axum::routing::post(workshop::upload_folder_post))
        .route("/v1/workshop/browse", get(workshop::browse_get))
        .route("/v1/workshop/estimate", axum::routing::post(workshop::estimate_post))
        .route("/v1/workshop/dataset", get(workshop::dataset_get).post(workshop::dataset_post))
        .route("/v1/workshop/private-import/probe", axum::routing::post(workshop::private_import_probe_post))
        .route("/v1/workshop/private-imports", get(workshop::private_imports_get))
        .route("/v1/workshop/private-imports/{id}/discard", axum::routing::post(workshop::private_import_discard_post))
        .route("/v1/workshop/private-data", get(workshop::private_data_list_get))
        .route("/v1/workshop/private-data/{name}", get(workshop::private_data_show_get))
        .route("/v1/workshop/private-data/{name}/image/{id}", get(workshop::private_data_image_get))
        .route("/v1/workshop/private-data/{name}/review", axum::routing::post(workshop::private_data_review_post))
        .route("/v1/workshop/private-data/{name}/block", axum::routing::post(workshop::private_data_block_post))
        .route("/api/tls", get(web::tls_get).post(web::tls_post))
        // remote models: the owner's page and its API (remote/api.rs), linked from nowhere
        .route("/rtenai", get(remote::api::page))
        .route("/api/rtenai", get(remote::api::status).post(remote::api::save))
        .route("/api/rtenai/keys/{provider}", post(remote::api::set_key).delete(remote::api::remove_key))
        .route("/api/rtenai/test/{provider}", post(remote::api::test))
        .route("/api/rtenai/models/{provider}", get(remote::api::models))
        .route("/api/rtenai/usage", get(remote::api::usage))
        // the Computer tab: the sandbox desktop live, the operator's control and clipboard (computer/live.rs)
        .route("/api/computer/status", get(computer::live::status_get))
        .route("/api/computer/stream", get(computer::live::stream))
        .route("/api/computer/screenshot", get(computer::live::screenshot_get))
        .route("/api/computer/control", post(computer::live::control_post))
        .route("/api/computer/clipboard", get(computer::live::clipboard_get_h).post(computer::live::clipboard_post))
        .route("/api/computer/type", post(computer::live::type_post))
        .route("/api/computer/open", post(computer::live::open_post))
        .merge(computer::vm_routes())
        .route("/mcp", get(web::mcp))
        .route("/api/mcp/servers", get(mcp_api::list).post(mcp_api::add))
        .route("/api/mcp/servers/test", post(mcp_api::test))
        .route("/api/mcp/servers/{name}", axum::routing::put(mcp_api::update).delete(mcp_api::remove))
        .route("/api/mcp/servers/{name}/tools", post(mcp_api::tools))
        .route("/metrics", get(web::metrics))
        .route("/api/monitor/clear", post(web::monitor_clear))
        .route("/api/agents", get(web::agents))
        .route("/api/clients", get(web::clients))
        .route("/api/keys", get(api_keys::list).post(api_keys::create))
        .route("/api/keys/{id}", post(api_keys::update).delete(api_keys::revoke))
        .route("/api/usage", get(api_keys::usage))
        .route("/v1/usage", get(api_keys::own_usage))
        .route("/v1beta/models", get(gemini::models))
        .route("/v1beta/models/{target}", get(gemini::model).post(gemini::call))
        .route("/api/monitor/media/{name}", get(web::monitor_media))
        .route("/metrics/prometheus", get(web::prometheus))
        .route("/v1/status", get(web::status))
        // the live channel: one WebSocket for pushed updates and requests (live_channel.rs)
        .route("/v1/live", get(live_channel::live))
        // the web app: the page at /, its files under /web/ (as PolyStrata serves them), the monitor at /api-monitor
        .route_service("/", ServeFile::new(web_dir.join("index.html")))
        .route_service("/api-monitor", ServeFile::new(web_dir.join("monitor.html")))
        .nest_service("/web", ServeDir::new(&web_dir))
        .nest_service("/fonts", ServeDir::new(web_dir.join("fonts")))
        // browsers check the web app's files for a newer version every time (an update is never stuck behind a cache)
        .layer(tower_http::set_header::SetResponseHeaderLayer::if_not_present(
            axum::http::header::CACHE_CONTROL, axum::http::HeaderValue::from_static("no-cache")))
        // no other site may frame the app (clickjacking), nothing is sniffed as another type, no address leaks out
        .layer(tower_http::set_header::SetResponseHeaderLayer::if_not_present(
            axum::http::header::X_FRAME_OPTIONS, axum::http::HeaderValue::from_static("SAMEORIGIN")))
        .layer(tower_http::set_header::SetResponseHeaderLayer::if_not_present(
            axum::http::header::X_CONTENT_TYPE_OPTIONS, axum::http::HeaderValue::from_static("nosniff")))
        .layer(tower_http::set_header::SetResponseHeaderLayer::if_not_present(
            axum::http::header::REFERRER_POLICY, axum::http::HeaderValue::from_static("no-referrer")))
        // a body axum refused: 401 first for a caller without a key, and the APIs' JSON error shape for the rest
        .layer(axum::middleware::from_fn_with_state(state.clone(), body_rejections))
        // a chat whose model a worker should answer goes there (cluster.rs); inside the records, so they show it
        .layer(axum::middleware::from_fn_with_state(state.clone(), cluster::route))
        // remote models and the mix (remote/): who may use them, the mix's choice, x-strata-routed; a no-op while off
        .layer(axum::middleware::from_fn_with_state(state.clone(), remote::layer))
        .layer(axum::middleware::from_fn_with_state(state.clone(), api_monitor::layer))
        // generated keys: a revoked or expired one refused, limits, and everyone's usage counted (api_keys.rs)
        .layer(axum::middleware::from_fn_with_state(state.clone(), api_keys::layer))
        // overload told plainly: Retry-After on every refusal for load, a warning header while the PC is short of memory
        // or the queue is long
        .layer(axum::middleware::from_fn_with_state(state.clone(), overload_headers))
        // each request's priority and client, for the queue (queue.rs)
        .layer(axum::middleware::from_fn_with_state(state.clone(), priority_scope))
        .layer(axum::extract::DefaultBodyLimit::max(256 << 20))
        // a handler that panics is answered with a JSON error, never a dropped connection
        .layer(tower_http::catch_panic::CatchPanicLayer::custom(panic_answer))
        // HTTPS: HSTS on TLS responses; plain HTTP from elsewhere than this PC sent to HTTPS (server_tls.rs). Inside
        // check_host, so a redirect only ever names a host this server answers to (no open redirect via a forged Host)
        .layer(axum::middleware::from_fn(server_tls::security_headers))
        .layer(axum::middleware::from_fn(server_tls::http_policy))
        .layer(axum::middleware::from_fn_with_state(hosts, check_host))
        // a TLS peer's pin (cluster_tls.rs): set only for the cluster listener's requests, removed from all others
        .layer(axum::middleware::from_fn(cluster_tls::peer_header))
        .with_state(state);
    // a worker: the encrypted listener for its paired masters (the same app)
    cluster.serve_tls(app.clone(), host.clone(), port);
    // HTTPS: the same app over TLS on its own port (8001 by default), changeable later from Settings or the CLI
    let worker_tls = if cluster.role == cluster::Role::Worker { cluster.tls_port(port) } else { None };
    let tls_rt = server_tls::Runtime::init(expand(&args.data_dir), host.clone(), port, worker_tls);
    tls_rt.set_app(app.clone());
    live_channel::set_app(app.clone());
    if tls_cfg.is_some() {
        if let Err(e) = tls_rt.apply(tls_cfg).await {
            tracing::error!("https: not started: {e} (plain HTTP keeps working as before)");
        }
    }
    let listener = tokio::net::TcpListener::bind((host.as_str(), port)).await.with_context(|| format!("bind {host}:{port}"))?;
    tracing::info!("listening on http://{host}:{port}/ (web app from {}), API at /v1", web_dir.display());
    // each request's address is known (adding a command MCP server is allowed only from this PC)
    axum::serve(listener, app.into_make_service_with_connect_info::<std::net::SocketAddr>())
        .with_graceful_shutdown(async {
            // Ctrl+C, or SIGTERM (how systemd stops the service): either way the clean shutdown below runs, so the
            // engine and the sandbox desktop's Xvfb stop with the server instead of being left running
            #[cfg(unix)]
            {
                let mut term = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()).ok();
                tokio::select! {
                    _ = tokio::signal::ctrl_c() => {}
                    _ = async { match term.as_mut() { Some(t) => { t.recv().await; } None => std::future::pending::<()>().await } } => {}
                }
            }
            #[cfg(not(unix))]
            let _ = tokio::signal::ctrl_c().await;
        })
        .await?;
    keys.usage.flush();
    mgr.unload().await;
    if let Some(c) = mgr.computer.get() {
        c.shutdown();
    }
    // the sandbox VM is saved, so it comes back as it was at the next start
    #[cfg(target_os = "linux")]
    if let Some(vm) = computer::vm::get() {
        if let Err(e) = tokio::task::spawn_blocking(move || vm.shutdown_for_exit()).await {
            tracing::warn!("sandbox VM: saving it at exit failed: {e}");
        }
    }
    if let Some(b) = mgr.browser.get() {
        b.close().await;
    }
    hub.close().await;
    Ok(())
}
