//! `am2strata-run vani <action> …`: Vani, the voice studio, from a terminal — the same API as the web app's Vani tab
//! (vani.rs): every job is queued on the server, followed until it is done, and its file written to --out.
//!
//!   engines                                   the speech engines and their licences (commercial or not)
//!   voices | rm-voice <id>                    the voice library
//!   speak "<text>" | --file book.txt [--voice V] [--engine E] [--language xx] [--monetised] --out a.wav
//!   clone <clip> --name N --consent [--transcript "…"] [--rights commercial] [--preview "text"] [--out a.wav]
//!   design "<description>" [--name N] [--text "sample"] [--language xx] [--out a.wav]
//!   dub <audio> --language xx [--voice V] [--lines lines.json] [--background bed.wav] --out dub.wav
//!   transcribe <audio> [--format text|srt|vtt|json] [--language xx] [--out file]
//!   audiobook <book.md> [--title T] [--voice V] --out book.wav   (each # heading a chapter; chapter marks in the meta)
//!   dictate <recording> [--language xx]       the recording as text, quickly
//!   talk <recording | "text"> [--voice V] [--engine E] [--lines history.json] [--out reply.wav]
//!                                             one spoken turn with the loaded model (the web app's Talk is live)
//!   batch <file,file|folder> [--voice V]      each text or Markdown file a job (they run in order)
//!   watch | watch-add <folder> [--out dir] [--voice V] | watch-rm <id>   watch folders (inside the Workshop's folders)
//!   jobs                                      the Vani jobs (the batch queue)
//!   job <id> [--out file]

use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Duration;

use base64::Engine as _;
use clap::Args;
use serde_json::{json, Value};

use crate::{expand_path, local_server};

#[derive(Args, Debug, Default)]
pub struct VaniOpts {
    /// where the job's file goes
    #[arg(long)]
    pub out: Option<String>,
    /// a voice: its id (v-…), its name in the library, or a preset (laura, jon, lea, gary, gautham, female, male)
    #[arg(long)]
    pub voice: Option<String>,
    /// the speech engine (default: the voice's own, or the server's choice for the job)
    #[arg(long)]
    pub engine: Option<String>,
    /// the language as an ISO 639-1 code (hi, ml, ta, en …); for dub, the language to dub into
    #[arg(long)]
    pub language: Option<String>,
    /// the job is for monetised use: non-commercial engines and voices are refused
    #[arg(long)]
    pub monetised: bool,
    /// a new voice's name (clone, design)
    #[arg(long)]
    pub name: Option<String>,
    /// clone: you have the speaker's permission to clone this voice
    #[arg(long)]
    pub consent: bool,
    /// clone: "commercial" when the speaker agreed to commercial use (default: personal use only)
    #[arg(long)]
    pub rights: Option<String>,
    /// clone: what the clip says (default: Whisper hears it)
    #[arg(long)]
    pub transcript: Option<String>,
    /// clone: a line to speak in the new voice as the job's file
    #[arg(long)]
    pub preview: Option<String>,
    /// design: the line the new voice says; speak: the text
    #[arg(long)]
    pub text: Option<String>,
    /// speak, audiobook: read the text from this file
    #[arg(long)]
    pub file: Option<String>,
    /// audiobook: its title
    #[arg(long)]
    pub title: Option<String>,
    /// dub: the translated lines (a JSON list of strings, one per heard line)
    #[arg(long)]
    pub lines: Option<String>,
    /// dub: music or background to mix under the new voice
    #[arg(long)]
    pub background: Option<String>,
    /// transcribe: text, srt, vtt, json or verbose_json
    #[arg(long)]
    pub format: Option<String>,
    #[arg(long)]
    pub seed: Option<u64>,
    /// transcribe, dub: name the speakers (S1, S2 …)
    #[arg(long)]
    pub diarize: bool,
    /// transcribe, dub: how many speakers there are (default: found)
    #[arg(long)]
    pub speakers: Option<u64>,
    /// dub: each speaker's voice, "S1=Asha,S2=laura" (with --diarize)
    #[arg(long)]
    pub voices: Option<String>,
    /// dub: separate the voice from the music first (needs a separation model)
    #[arg(long)]
    pub isolate: bool,
    /// queue it and print the job id, without waiting
    #[arg(long)]
    pub no_wait: bool,
    /// print the server's JSON
    #[arg(long)]
    pub json: bool,
}

type Send<'a> = dyn Fn(reqwest::blocking::RequestBuilder) -> Result<reqwest::blocking::Response, String> + 'a;

/// A local file as a data: URL; anything else (an mj-… job id, an mf_… library id, a URL, a data: URL) as it is.
pub fn audio_arg(a: &str) -> Result<String, String> {
    let p = expand_path(Path::new(a));
    if !p.is_file() {
        if a.starts_with("mj-") || a.starts_with("mf_") || a.starts_with("data:") || a.starts_with("http") {
            return Ok(a.to_string());
        }
        return Err(format!("{a}: no such file"));
    }
    let b = std::fs::read(&p).map_err(|e| format!("{}: {e}", p.display()))?;
    Ok(format!("data:application/octet-stream;base64,{}", base64::engine::general_purpose::STANDARD.encode(b)))
}

/// The request a Vani action sends to POST /api/vani/jobs (pure, for the tests).
pub fn request(action: &str, first: Option<&str>, o: &VaniOpts) -> Result<Value, String> {
    let read = |f: &str| std::fs::read_to_string(expand_path(Path::new(f))).map_err(|e| format!("{f}: {e}"));
    let mut r = json!({"kind": action});
    match action {
        "speak" => {
            let text = match (&o.file, first.or(o.text.as_deref())) {
                (Some(f), _) => read(f)?,
                (None, Some(t)) => t.to_string(),
                _ => return Err("speak needs the text (or --file)".into()),
            };
            r["text"] = json!(text);
        }
        "clone" => {
            if !o.consent {
                return Err("only clone voices you have permission to use: add --consent to confirm you have it".into());
            }
            r["audio"] = json!(audio_arg(first.ok_or("clone needs the clip of the voice")?)?);
            r["name"] = json!(o.name.clone().ok_or("clone needs --name for the voice")?);
            r["consent"] = json!(true);
            if let Some(x) = &o.rights { r["rights"] = json!(x); }
            if let Some(x) = &o.transcript { r["transcript"] = json!(x); }
            if let Some(x) = &o.preview { r["preview_text"] = json!(x); }
        }
        "design" => {
            r["description"] = json!(first.ok_or("design needs the voice in words, e.g. \"a calm, low female voice, close up\"")?);
            if let Some(x) = &o.name { r["name"] = json!(x); }
            if let Some(x) = &o.text { r["text"] = json!(x); }
        }
        "dub" => {
            r["audio"] = json!(audio_arg(first.ok_or("dub needs the audio to dub")?)?);
            if let Some(l) = &o.lines {
                let v: Value = serde_json::from_str(&read(l)?).map_err(|e| format!("{l}: {e}"))?;
                r["lines"] = v;
            }
            if let Some(b) = &o.background { r["background"] = json!(audio_arg(b)?); }
            if o.diarize { r["diarize"] = json!(true); }
            if let Some(n) = o.speakers { r["speakers"] = json!(n); }
            if o.isolate { r["isolate"] = json!(true); }
            if let Some(v) = &o.voices { r["voices"] = voices_map(v)?; }
        }
        "transcribe" => {
            r["audio"] = json!(audio_arg(first.ok_or("transcribe needs the audio")?)?);
            r["format"] = json!(o.format.clone().unwrap_or_else(|| "text".into()));
            if o.diarize { r["diarize"] = json!(true); }
            if let Some(n) = o.speakers { r["speakers"] = json!(n); }
        }
        "audiobook" => {
            let f = o.file.as_deref().or(first).ok_or("audiobook needs the book (a Markdown or text file)")?;
            r["text"] = json!(read(f)?);
            let stem = Path::new(f).file_stem().and_then(|s| s.to_str()).unwrap_or("audiobook").to_string();
            r["title"] = json!(o.title.clone().unwrap_or(stem));
        }
        a => return Err(format!("unknown action {a:?}")),
    }
    for (k, v) in [("voice", &o.voice), ("engine", &o.engine), ("language", &o.language)] {
        if let Some(v) = v { r[k] = json!(v); }
    }
    if o.monetised { r["monetised"] = json!(true); }
    if let Some(s) = o.seed { r["seed"] = json!(s); }
    Ok(r)
}

/// "S1=Asha, S2=laura" as {"S1": "Asha", "S2": "laura"}.
pub fn voices_map(v: &str) -> Result<Value, String> {
    let mut m = serde_json::Map::new();
    for pair in v.split(',').map(str::trim).filter(|p| !p.is_empty()) {
        let (k, val) = pair.split_once('=').ok_or_else(|| format!("--voices: {pair:?} is not SPEAKER=voice"))?;
        m.insert(k.trim().to_uppercase(), json!(val.trim()));
    }
    Ok(Value::Object(m))
}

fn lic(l: &Value) -> String {
    format!("{} ({})", if l["commercial"] == true { "commercial" } else { "non-commercial" }, l["name"].as_str().unwrap_or("?"))
}

pub fn vani_cmd(action: &str, first: Option<String>, o: &VaniOpts, url: Option<String>, api_key: Option<String>, models_dir: &str) -> ExitCode {
    let (local_url, local_key) = local_server(models_dir);
    let url = url.or_else(|| std::env::var("AM2STRATA_URL").ok()).unwrap_or(local_url).trim_end_matches('/').to_string();
    let key = api_key.or_else(|| std::env::var("AM2STRATA_API_KEY").ok()).or(local_key);
    eprintln!("[am2strata] vani {action}: {url}");
    let client = reqwest::blocking::Client::builder().timeout(Duration::from_secs(600)).build().unwrap();
    let send = |rb: reqwest::blocking::RequestBuilder| -> Result<reqwest::blocking::Response, String> {
        let rb = match &key { Some(k) => rb.bearer_auth(k), None => rb };
        let r = rb.send().map_err(|e| format!("{url} does not answer ({e}); is the server running?"))?;
        if r.status().is_success() { return Ok(r); }
        let j: Value = r.json().unwrap_or_default();
        Err(j["error"]["message"].as_str().unwrap_or("failed").to_string())
    };
    let r = run(action, first.as_deref(), o, &client, &send, &url);
    match r {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => { eprintln!("{e}"); ExitCode::from(1) }
    }
}

fn run(action: &str, first: Option<&str>, o: &VaniOpts, client: &reqwest::blocking::Client, send: &Send, url: &str) -> Result<(), String> {
    let get = |p: &str| -> Result<Value, String> { send(client.get(format!("{url}{p}")))?.json().map_err(|e| e.to_string()) };
    match action {
        "engines" => {
            let v = get("/api/vani")?;
            if o.json { println!("{}", serde_json::to_string_pretty(&v["engines"]).unwrap()); return Ok(()); }
            for e in v["engines"].as_array().into_iter().flatten() {
                println!("{:30} {:4} {:10} {}{}{}", e["name"].as_str().unwrap_or(""), e["task"].as_str().unwrap_or(""),
                         if e["downloaded"] == true { "downloaded" } else { "-" }, lic(&e["licence"]),
                         if e["clones"] == true { ", clones" } else { "" }, if e["designs"] == true { ", designs" } else { "" });
            }
        }
        "voices" => {
            let v = get("/api/vani/voices")?;
            if o.json { println!("{}", serde_json::to_string_pretty(&v).unwrap()); return Ok(()); }
            for x in v["voices"].as_array().into_iter().flatten().chain(v["presets"].as_array().into_iter().flatten()) {
                println!("{:16} {:20} {:7} {:24} {}", x["id"].as_str().unwrap_or(""), x["name"].as_str().unwrap_or(""),
                         x["kind"].as_str().unwrap_or(""), x["engine"].as_str().unwrap_or("any engine"), lic(&x["licence"]));
            }
        }
        "rm-voice" => {
            let id = first.ok_or("rm-voice needs the voice's id")?;
            send(client.delete(format!("{url}/api/vani/voices/{id}")))?;
            println!("deleted {id}");
        }
        "jobs" => {
            let v = get("/api/vani/jobs")?;
            if o.json { println!("{}", serde_json::to_string_pretty(&v).unwrap()); return Ok(()); }
            for j in v["jobs"].as_array().into_iter().flatten() {
                println!("{:10} {:8} {:26} {}", j["id"].as_str().unwrap_or(""), j["state"].as_str().unwrap_or(""),
                         j["model"].as_str().unwrap_or(""), j["prompt"].as_str().unwrap_or(""));
            }
        }
        "job" => {
            let id = first.ok_or("job needs an id")?;
            follow(client, send, url, id, o)?;
        }
        "talk" => {
            // a spoken turn from a recording (or typed text): what was heard, the reply, its speech in --out and each
            // stage's time. The media stack has no microphone capture of its own: the web app's Talk is the live one.
            // --lines names a history file (JSON) the turn is read from and added to, for a conversation over turns.
            let a = first.ok_or("talk needs a recording (or the text in quotes)")?;
            let p = expand_path(Path::new(a));
            let mut body = if p.is_file() { json!({"audio": audio_arg(a)?}) } else { json!({"text": a}) };
            for (k, v) in [("voice", &o.voice), ("engine", &o.engine), ("language", &o.language)] {
                if let Some(v) = v { body[k] = json!(v); }
            }
            let hist_path = o.lines.as_ref().map(|h| expand_path(Path::new(h)));
            let mut history: Vec<Value> = hist_path.as_ref().and_then(|h| std::fs::read(h).ok())
                .and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default();
            body["history"] = json!(history);
            let j: Value = send(client.post(format!("{url}/api/vani/talk/turn")).json(&body))?.json().map_err(|e| e.to_string())?;
            println!("you:   {}", j["user"].as_str().unwrap_or(""));
            println!("model: {}", j["assistant"].as_str().unwrap_or(""));
            let t = &j["timings"];
            eprintln!("{} · end of speech -> text {} ms, -> first token {} ms, -> first audio {} ms, total {} ms",
                      j["engine"].as_str().unwrap_or(""), t["stt_ms"], t["first_token_ms"], t["first_audio_ms"], t["total_ms"]);
            if let Some(out) = &o.out {
                let wav = base64::engine::general_purpose::STANDARD.decode(j["wav"].as_str().unwrap_or("")).map_err(|e| e.to_string())?;
                let out = expand_path(Path::new(out));
                std::fs::write(&out, wav).map_err(|e| format!("{}: {e}", out.display()))?;
                println!("saved {}", out.display());
            }
            if let Some(h) = hist_path {
                history.push(json!({"role": "user", "content": j["user"]}));
                history.push(json!({"role": "assistant", "content": j["assistant"]}));
                std::fs::write(&h, serde_json::to_vec_pretty(&history).unwrap()).map_err(|e| format!("{}: {e}", h.display()))?;
            }
        }
        "dictate" => {
            // a recording as text, quickly (the web app's push-to-talk does the same from the microphone)
            let audio = audio_arg(first.ok_or("dictate needs a recording")?)?;
            let mut body = json!({"file": audio, "response_format": "json"});
            if let Some(l) = &o.language { body["language"] = json!(l); }
            // the speech-to-text model asked for, else the fastest one downloaded (dictation wants speed)
            let model = match &o.engine {
                Some(m) => Some(m.clone()),
                None => {
                    let v = get("/api/vani")?;
                    let stt: Vec<&Value> = v["engines"].as_array().into_iter().flatten().filter(|e| e["task"] == "stt" && e["downloaded"] == true).collect();
                    ["whisper-base", "whisper-small", "whisper-large-v3-turbo"].iter()
                        .find(|n| stt.iter().any(|e| e["name"] == **n)).map(|n| n.to_string())
                        .or_else(|| stt.first().and_then(|e| e["name"].as_str().map(str::to_string)))
                }
            };
            if let Some(m) = model { body["model"] = json!(m); }
            let j: Value = send(client.post(format!("{url}/v1/audio/transcriptions")).json(&body))?.json().map_err(|e| e.to_string())?;
            println!("{}", j["text"].as_str().unwrap_or("").trim());
        }
        "batch" => {
            // each file (or each file in a folder) a job in the one voice
            let p = first.ok_or("batch needs files or a folder")?;
            let mut files: Vec<PathBuf> = Vec::new();
            for part in p.split(',') {
                let path = expand_path(Path::new(part.trim()));
                if path.is_dir() {
                    let mut v: Vec<PathBuf> = std::fs::read_dir(&path).map_err(|e| e.to_string())?.flatten().map(|e| e.path())
                        .filter(|f| f.extension().and_then(|x| x.to_str()).is_some_and(|x| matches!(x, "txt" | "md"))).collect();
                    v.sort();
                    files.extend(v);
                } else {
                    files.push(path);
                }
            }
            let texts: Vec<String> = files.iter().map(|f| std::fs::read_to_string(f).map_err(|e| format!("{}: {e}", f.display())))
                .collect::<Result<_, _>>()?;
            let mut body = json!({"texts": texts});
            for (k, v) in [("voice", &o.voice), ("engine", &o.engine), ("language", &o.language)] {
                if let Some(v) = v { body[k] = json!(v); }
            }
            if o.monetised { body["monetised"] = json!(true); }
            let j: Value = send(client.post(format!("{url}/api/vani/batch")).json(&body))?.json().map_err(|e| e.to_string())?;
            for (f, it) in files.iter().zip(j["items"].as_array().into_iter().flatten()) {
                match it["job"]["id"].as_str() {
                    Some(id) => println!("{id}  {}", f.display()),
                    None => println!("not queued  {}: {}", f.display(), it["error"].as_str().unwrap_or("")),
                }
            }
            println!("{} of {} queued (am2strata-run vani jobs shows them)", j["queued"], files.len());
        }
        "watch" | "watch-add" | "watch-rm" => {
            // watch (the list) | watch-add <folder> [--out folder] [--voice V] | watch-rm <id>
            let arg = first;
            match action {
                "watch" => {
                    let v = get("/api/vani/watch")?;
                    if o.json { println!("{}", serde_json::to_string_pretty(&v).unwrap()); return Ok(()); }
                    for w in v["watches"].as_array().into_iter().flatten() {
                        println!("{}  {} -> {}  ({})", w["id"].as_str().unwrap_or(""), w["folder"].as_str().unwrap_or(""),
                                 w["out"].as_str().unwrap_or(""), w["voice"].as_str().unwrap_or("default voice"));
                    }
                    for (p, f) in v["files"].as_object().into_iter().flatten() {
                        println!("  {p}: {}{}", f["state"].as_str().unwrap_or(""), f["error"].as_str().map(|e| format!(" ({e})")).unwrap_or_default());
                    }
                }
                "watch-add" => {
                    let folder = arg.ok_or("watch-add needs the folder to watch")?;
                    let mut body = json!({"folder": expand_path(Path::new(folder))});
                    if let Some(out) = &o.out { body["out"] = json!(expand_path(Path::new(out))); }
                    for (k, v) in [("voice", &o.voice), ("engine", &o.engine), ("language", &o.language)] {
                        if let Some(v) = v { body[k] = json!(v); }
                    }
                    if o.monetised { body["monetised"] = json!(true); }
                    let w: Value = send(client.post(format!("{url}/api/vani/watch")).json(&body))?.json().map_err(|e| e.to_string())?;
                    println!("watching {} ({}): audio to {}", w["folder"].as_str().unwrap_or(""), w["id"].as_str().unwrap_or(""), w["out"].as_str().unwrap_or(""));
                }
                _ => {
                    let id = arg.ok_or("watch-rm needs the watch's id")?;
                    send(client.delete(format!("{url}/api/vani/watch/{id}")))?;
                    println!("stopped watching {id}");
                }
            }
        }
        "speak" | "clone" | "design" | "dub" | "transcribe" | "audiobook" => {
            if action == "clone" {
                eprintln!("Only clone voices you have permission to use.");
            }
            if !o.no_wait && o.out.is_none() && !matches!(action, "clone" | "design" | "transcribe") {
                return Err(format!("{action} needs --out (the file to write), or --no-wait"));
            }
            let body = request(action, first, o)?;
            let j: Value = send(client.post(format!("{url}/api/vani/jobs")).json(&body))?.json().map_err(|e| e.to_string())?;
            let id = j["id"].as_str().ok_or("no job id in the answer")?.to_string();
            println!("queued {id} ({}, {})", j["model"].as_str().unwrap_or(""), lic(&j["licence"]));
            if o.no_wait { return Ok(()); }
            follow(client, send, url, &id, o)?;
        }
        a => return Err(format!("unknown action {a:?}: engines, voices, rm-voice, speak, clone, design, dub, transcribe, audiobook, talk, dictate, batch, watch, watch-add, watch-rm, jobs, job")),
    }
    Ok(())
}

/// Follow a job to its end; print what it made; write its file to --out (a transcript to stdout without --out).
fn follow(client: &reqwest::blocking::Client, send: &Send, url: &str, id: &str, o: &VaniOpts) -> Result<(), String> {
    let mut last = String::new();
    let j = loop {
        let j: Value = send(client.get(format!("{url}/api/jobs/{id}")))?.json().map_err(|e| e.to_string())?;
        match j["state"].as_str() {
            Some("done") => break j,
            Some("error") => return Err(format!("{id} failed: {}", j["error"].as_str().unwrap_or("no reason given"))),
            _ => {}
        }
        let now = match (j["meta"]["now"].as_str(), j["meta"]["part"].as_u64(), j["meta"]["parts"].as_u64()) {
            (Some(w), Some(p), Some(t)) => format!("{w} {p} of {t}"),
            (_, Some(p), Some(t)) => format!("part {p} of {t}"),
            (Some(w), ..) => w.to_string(),
            _ => String::new(),
        };
        if !now.is_empty() && now != last { eprintln!("{id}: {now}"); last = now; }
        std::thread::sleep(Duration::from_millis(1500));
    };
    if o.json { println!("{}", serde_json::to_string_pretty(&j).unwrap()); }
    let m = &j["meta"];
    if let Some(v) = m["voice"].as_object() {
        println!("voice saved: {} ({})", v.get("id").and_then(|x| x.as_str()).unwrap_or(""), v.get("name").and_then(|x| x.as_str()).unwrap_or(""));
    }
    for c in m["chapters"].as_array().into_iter().flatten() {
        println!("  {:>8.1} s  {}", c["start_s"].as_f64().unwrap_or(0.0), c["title"].as_str().unwrap_or(""));
    }
    let bytes = send(client.get(format!("{url}/v1/media/jobs/{id}/content")))?.bytes().map_err(|e| e.to_string())?;
    match &o.out {
        Some(p) => {
            let p: PathBuf = expand_path(Path::new(p));
            std::fs::write(&p, &bytes).map_err(|e| format!("{}: {e}", p.display()))?;
            println!("saved {} ({} KB)", p.display(), bytes.len() / 1024);
        }
        None if j["mime"].as_str().is_some_and(|m| !m.starts_with("audio/")) => print!("{}", String::from_utf8_lossy(&bytes)),
        None => {}
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn requests_are_built_from_the_flags() {
        let o = VaniOpts { voice: Some("laura".into()), language: Some("hi".into()), monetised: true, ..Default::default() };
        let r = request("speak", Some("नमस्ते"), &o).unwrap();
        assert_eq!(r, json!({"kind": "speak", "text": "नमस्ते", "voice": "laura", "language": "hi", "monetised": true}));
        let e = request("clone", Some("x.wav"), &VaniOpts { name: Some("A".into()), ..Default::default() }).unwrap_err();
        assert!(e.contains("permission"), "{e}");
        let r = request("design", Some("a calm voice"), &VaniOpts { name: Some("Calm".into()), ..Default::default() }).unwrap();
        assert_eq!(r["description"], "a calm voice");
        assert!(request("dub", Some("/no/such/file.wav"), &VaniOpts::default()).is_err());
        assert_eq!(request("transcribe", Some("mj-12"), &VaniOpts::default()).unwrap()["audio"], "mj-12");
        let t = request("transcribe", Some("mj-12"), &VaniOpts { diarize: true, speakers: Some(2), ..Default::default() }).unwrap();
        assert_eq!((t["diarize"].as_bool(), t["speakers"].as_u64()), (Some(true), Some(2)));
        assert_eq!(voices_map("s1=Asha, S2 = laura").unwrap(), json!({"S1": "Asha", "S2": "laura"}));
        assert!(voices_map("Asha").is_err());
    }
}
