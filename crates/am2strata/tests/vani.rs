//! Vani, the voice studio (vani.rs, bin_vani.rs): its API and `am2strata-run vani …` against a running server and
//! strata-mock-media. Engines carry licence flags; a monetised job refuses a non-commercial engine or voice; a clone
//! needs consent; speak, design, clone, transcribe and audiobook jobs run through the media job queue and their files
//! come back; the CLI does the same from a terminal.

mod common;

use common::*;
use serde_json::{json, Value};
use std::time::{Duration, Instant};

fn wait(s: &Server, id: &str) -> Value {
    let t0 = Instant::now();
    loop {
        let (_, j) = s.get(&format!("/api/jobs/{id}"), true);
        if j["state"] == "done" || j["state"] == "error" {
            return j;
        }
        assert!(t0.elapsed() < Duration::from_secs(60), "job {id} did not finish: {j}");
        std::thread::sleep(Duration::from_millis(200));
    }
}

fn content(s: &Server, id: &str) -> Vec<u8> {
    reqwest::blocking::Client::new().get(format!("{}/v1/media/jobs/{id}/content", s.base)).bearer_auth(KEY).send().unwrap()
        .bytes().unwrap().to_vec()
}

fn wav() -> String {
    // a short 16-bit mono WAV, as a data URL
    let mut d = Vec::new();
    for i in 0..1600 { d.extend_from_slice(&(((i as f32 * 0.1).sin() * 8000.0) as i16).to_le_bytes()); }
    let mut w = b"RIFF".to_vec();
    w.extend_from_slice(&((36 + d.len()) as u32).to_le_bytes());
    w.extend(b"WAVEfmt ");
    for x in [16u32] { w.extend_from_slice(&x.to_le_bytes()); }
    w.extend_from_slice(&1u16.to_le_bytes());
    w.extend_from_slice(&1u16.to_le_bytes());
    w.extend_from_slice(&16000u32.to_le_bytes());
    w.extend_from_slice(&32000u32.to_le_bytes());
    w.extend_from_slice(&2u16.to_le_bytes());
    w.extend_from_slice(&16u16.to_le_bytes());
    w.extend(b"data");
    w.extend_from_slice(&(d.len() as u32).to_le_bytes());
    w.extend(d);
    use base64::Engine as _;
    format!("data:audio/wav;base64,{}", base64::engine::general_purpose::STANDARD.encode(w))
}

#[test]
fn vani_engines_voices_licences_and_jobs() {
    let s = Server::start(&[Model::default()], &[], json!({}));

    // the engines, each with its licence flag; OmniVoice is non-commercial whatever its catalog says
    let (c, v) = s.get("/api/vani", true);
    assert_eq!(c, 200, "{v}");
    let e = |n: &str| v["engines"].as_array().unwrap().iter().find(|e| e["name"] == n).cloned().unwrap_or_else(|| panic!("{n} in {v}"));
    assert_eq!(e("parler-tts-mini-v1")["licence"]["commercial"], true);
    assert_eq!(e("chatterbox-turbo")["licence"]["commercial"], true);
    assert_eq!(e("chatterbox-turbo")["clones"], true);
    assert_eq!(e("omnivoice")["licence"]["commercial"], false);
    assert_eq!(e("omnivoice")["private"], true);
    assert!(v["consent"].as_str().unwrap().contains("permission"));
    assert_eq!(s.get("/api/vani", false).0, 401);

    // speak with a preset voice: a WAV
    let (c, j) = s.post("/api/vani/jobs", &json!({"kind": "speak", "text": "hello there", "voice": "laura"}));
    assert_eq!(c, 200, "{j}");
    assert_eq!(j["licence"]["commercial"], true);
    let done = wait(&s, j["id"].as_str().unwrap());
    assert_eq!(done["state"], "done", "{done}");
    assert_eq!(done["meta"]["vani"], "speak");
    assert_eq!(&content(&s, j["id"].as_str().unwrap())[0..4], b"RIFF");

    // monetised: OmniVoice is refused, Parler is not
    let (c, r) = s.post("/api/vani/jobs", &json!({"kind": "speak", "text": "नमस्ते", "engine": "omnivoice", "language": "hi", "monetised": true}));
    assert_eq!(c, 400);
    assert!(r["error"]["message"].as_str().unwrap().contains("not commercially usable"), "{r}");
    let (c, _) = s.post("/api/vani/jobs", &json!({"kind": "speak", "text": "नमस्ते", "engine": "omnivoice", "language": "hi"}));
    assert_eq!(c, 200, "non-commercial use is fine");

    // a clone needs consent
    let (c, r) = s.post("/api/vani/jobs", &json!({"kind": "clone", "name": "Asha", "audio": wav()}));
    assert_eq!(c, 400);
    assert!(r["error"]["message"].as_str().unwrap().contains("permission"), "{r}");
    let (c, j) = s.post("/api/vani/jobs", &json!({"kind": "clone", "name": "Asha", "audio": wav(), "consent": true}));
    assert_eq!(c, 200, "{j}");
    let done = wait(&s, j["id"].as_str().unwrap());
    assert_eq!(done["state"], "done", "{done}");
    let id = done["meta"]["voice"]["id"].as_str().unwrap().to_string();
    assert_eq!(done["meta"]["transcript"], "Hello world.", "Whisper heard the clip");
    let (_, lib) = s.get("/api/vani/voices", true);
    let asha = lib["voices"].as_array().unwrap().iter().find(|x| x["id"] == id.as_str()).unwrap().clone();
    assert_eq!(asha["kind"], "clone");
    assert_eq!(asha["licence"]["commercial"], false, "personal use unless the speaker agreed to commercial use");

    // the clone speaks through a cloning engine; Parler cannot; a monetised job refuses the personal-use voice
    let (c, r) = s.post("/api/vani/jobs", &json!({"kind": "speak", "text": "hi", "voice": "Asha", "engine": "parler-tts-mini-v1"}));
    assert_eq!(c, 400, "{r}");
    let (c, r) = s.post("/api/vani/jobs", &json!({"kind": "speak", "text": "hi", "voice": id, "monetised": true}));
    assert_eq!(c, 400);
    assert!(r["error"]["message"].as_str().unwrap().contains("Asha"), "{r}");
    let (c, j) = s.post("/api/vani/jobs", &json!({"kind": "speak", "text": "hi", "voice": id}));
    assert_eq!(c, 200, "{j}");
    assert_eq!(j["model"], "chatterbox-turbo");
    assert_eq!(wait(&s, j["id"].as_str().unwrap())["state"], "done");
    let speaks: Vec<Value> = media_cmds(&s).iter().filter_map(|l| serde_json::from_str::<Value>(l).ok()).filter(|c| c["op"] == "speak").collect();
    assert!(speaks.iter().any(|c| c["model"] == "chatterbox-turbo" && c["voice_audio"].as_str().is_some_and(|a| a.len() > 100)),
            "the clip went to the engine");
    assert!(speaks.iter().any(|c| c["model"] == "omnivoice" && c["language"] == "hi"));

    // design: a voice from a description, saved in the library
    let (c, j) = s.post("/api/vani/jobs", &json!({"kind": "design", "description": "A calm, low female voice, close up.", "name": "Calm"}));
    assert_eq!(c, 200, "{j}");
    let done = wait(&s, j["id"].as_str().unwrap());
    assert_eq!(done["state"], "done", "{done}");
    assert!(speaks_with(&s, "A calm, low female voice, close up."), "Parler got the description as the voice");
    let (_, lib) = s.get("/api/vani/voices", true);
    assert!(lib["voices"].as_array().unwrap().iter().any(|x| x["name"] == "Calm" && x["kind"] == "design"));

    // transcribe: text
    let (_, j) = s.post("/api/vani/jobs", &json!({"kind": "transcribe", "audio": wav()}));
    let done = wait(&s, j["id"].as_str().unwrap());
    assert_eq!(done["mime"], "text/plain", "{done}");
    assert_eq!(String::from_utf8(content(&s, j["id"].as_str().unwrap())).unwrap().trim(), "Hello world.");

    // audiobook: chapters from Markdown headings, joined with chapter marks
    let (c, j) = s.post("/api/vani/jobs", &json!({"kind": "audiobook", "title": "Tales", "voice": "jon",
                                                  "text": "# The River\nIt flowed.\n\n# The Hill\nIt stood."}));
    assert_eq!(c, 200, "{j}");
    let done = wait(&s, j["id"].as_str().unwrap());
    assert_eq!(done["state"], "done", "{done}");
    let ch: Vec<&str> = done["meta"]["chapters"].as_array().unwrap().iter().map(|c| c["title"].as_str().unwrap()).collect();
    assert_eq!(ch, vec!["1. The River", "2. The Hill"]);

    // the batch view lists them, and the voice can be deleted
    let (_, list) = s.get("/api/vani/jobs", true);
    assert!(list["jobs"].as_array().unwrap().len() >= 6);
    assert_eq!(s.delete(&format!("/api/vani/voices/{id}")).0, 200);
    assert_eq!(s.delete("/api/vani/voices/v-..%2F..%2Fx").0, 404);
}

#[test]
fn vani_maya2_clones_indic_voices_for_monetised_jobs() {
    let s = Server::start(&[Model::default()], &[], json!({}));

    // Maya 2 Native: Apache-2.0, so commercial; it clones
    let (_, v) = s.get("/api/vani", true);
    let m = v["engines"].as_array().unwrap().iter().find(|e| e["name"] == "maya2").cloned().expect("maya2 in the engines");
    assert_eq!((m["licence"]["commercial"].as_bool(), m["clones"].as_bool()), (Some(true), Some(true)), "{m}");

    // a Hindi clone with the speaker's commercial consent, for monetised work: Maya 2 is the default cloner
    let (c, j) = s.post("/api/vani/jobs", &json!({"kind": "clone", "name": "Meera", "audio": wav(), "consent": true, "language": "hi",
                                                  "transcript": "नमस्ते, यह मेरी आवाज़ है।", "rights": "commercial", "monetised": true}));
    assert_eq!(c, 200, "{j}");
    assert_eq!(j["model"], "maya2");
    let done = wait(&s, j["id"].as_str().unwrap());
    assert_eq!(done["state"], "done", "{done}");
    let id = done["meta"]["voice"]["id"].as_str().unwrap().to_string();

    // monetised speech in the clone, in Hindi and (cross-lingual) in English: the clip, its transcript and its language go along
    for (text, lang) in [("आज मौसम अच्छा है।", "hi"), ("The weather is lovely today.", "en")] {
        let (c, j) = s.post("/api/vani/jobs", &json!({"kind": "speak", "text": text, "voice": id, "language": lang, "monetised": true}));
        assert_eq!(c, 200, "{j}");
        assert_eq!(j["model"], "maya2");
        assert_eq!(j["licence"]["commercial"], true);
        assert_eq!(wait(&s, j["id"].as_str().unwrap())["state"], "done");
    }
    let speaks: Vec<Value> = media_cmds(&s).iter().filter_map(|l| serde_json::from_str::<Value>(l).ok())
        .filter(|c| c["op"] == "speak" && c["model"] == "maya2").collect();
    assert!(speaks.iter().any(|c| c["language"] == "hi" && c["voice_language"] == "hi" && c["voice_text"] == "नमस्ते, यह मेरी आवाज़ है।"
                              && c["voice_audio"].as_str().is_some_and(|a| a.len() > 100)), "{speaks:?}");
    assert!(speaks.iter().any(|c| c["language"] == "en" && c["voice_language"] == "hi"), "{speaks:?}");

    // its named voices through the OpenAI-style endpoint
    let (c, _) = s.post("/v1/audio/speech", &json!({"input": "नमस्ते", "model": "maya2", "voice": "Ahana", "language": "hi"}));
    assert_eq!(c, 200);
    assert!(media_cmds(&s).iter().filter_map(|l| serde_json::from_str::<Value>(l).ok())
        .any(|c| c["op"] == "speak" && c["model"] == "maya2" && c["voice"] == "Ahana"));

    // and from the CLI, monetised
    let dir = std::env::temp_dir().join(format!("vani-maya2-{}-{}", std::process::id(), uuid::Uuid::new_v4().simple()));
    std::fs::create_dir_all(&dir).unwrap();
    let a = dir.join("m.wav");
    let (ok, out, err) = cli(&s, &["speak", "--engine", "maya2", "--language", "ta", "--monetised", "--out", a.to_str().unwrap(), "--", "வணக்கம்"]);
    assert!(ok, "{out} {err}");
    assert_eq!(&std::fs::read(&a).unwrap()[0..4], b"RIFF");
    let _ = std::fs::remove_dir_all(&dir);
}

fn media_cmds(s: &Server) -> Vec<String> {
    std::fs::read_to_string(s.dir.join("media-record.txt")).unwrap_or_default().lines().map(str::to_owned).collect()
}

fn speaks_with(s: &Server, voice: &str) -> bool {
    media_cmds(s).iter().filter_map(|l| serde_json::from_str::<Value>(l).ok()).any(|c| c["op"] == "speak" && c["voice"] == voice)
}

fn cli(s: &Server, args: &[&str]) -> (bool, String, String) {
    let mut full: Vec<String> = vec!["vani".into(), "--models-dir".into(), s.dir.to_string_lossy().into_owned(),
                                     "--url".into(), s.base.clone(), "--api-key".into(), KEY.into()];
    full.extend(args.iter().map(|a| a.to_string()));
    let o = std::process::Command::new(env!("CARGO_BIN_EXE_am2strata-run")).args(&full).output().expect("am2strata-run vani");
    (o.status.success(), String::from_utf8_lossy(&o.stdout).into_owned(), String::from_utf8_lossy(&o.stderr).into_owned())
}

#[test]
fn vani_cli_speaks_clones_and_lists() {
    let s = Server::start(&[Model::default()], &[], json!({}));
    let dir = std::env::temp_dir().join(format!("vani-cli-{}-{}", std::process::id(), uuid::Uuid::new_v4().simple()));
    std::fs::create_dir_all(&dir).unwrap();

    let (ok, out, err) = cli(&s, &["engines"]);
    assert!(ok, "{err}");
    assert!(out.lines().any(|l| l.starts_with("omnivoice") && l.contains("non-commercial")), "{out}");
    assert!(out.lines().any(|l| l.starts_with("parler-tts-mini-v1") && l.contains(" commercial (Apache-2.0)")), "{out}");

    let a = dir.join("a.wav");
    let (ok, out, err) = cli(&s, &["speak", "--voice", "gary", "--out", a.to_str().unwrap(), "--", "good morning"]);
    assert!(ok, "{out} {err}");
    assert_eq!(&std::fs::read(&a).unwrap()[0..4], b"RIFF");

    let (ok, _, err) = cli(&s, &["speak", "--engine", "omnivoice", "--monetised", "--out", a.to_str().unwrap(), "--", "x"]);
    assert!(!ok && err.contains("not commercially usable"), "{err}");

    let clip = dir.join("me.wav");
    use base64::Engine as _;
    std::fs::write(&clip, base64::engine::general_purpose::STANDARD.decode(wav().split_once(",").unwrap().1).unwrap()).unwrap();
    let (ok, _, err) = cli(&s, &["clone", "--name", "Me", "--", clip.to_str().unwrap()]);
    assert!(!ok && err.contains("permission"), "{err}");
    let (ok, out, err) = cli(&s, &["clone", "--name", "Me", "--consent", "--", clip.to_str().unwrap()]);
    assert!(ok && out.contains("voice saved: v-"), "{out} {err}");
    assert!(err.contains("Only clone voices you have permission to use."));

    let (ok, out, _) = cli(&s, &["voices"]);
    assert!(ok && out.lines().any(|l| l.contains("Me") && l.contains("clone") && l.contains("non-commercial")), "{out}");

    let (ok, out, err) = cli(&s, &["transcribe", "--", clip.to_str().unwrap()]);
    assert!(ok && out.contains("Hello world."), "{out} {err}");

    let book = dir.join("tales.md");
    std::fs::write(&book, "# One\nFirst.\n# Two\nSecond.\n").unwrap();
    let b = dir.join("book.wav");
    let (ok, out, err) = cli(&s, &["audiobook", "--voice", "lea", "--out", b.to_str().unwrap(), "--", book.to_str().unwrap()]);
    assert!(ok && out.contains("1. One") && out.contains("2. Two"), "{out} {err}");

    let (ok, out, _) = cli(&s, &["jobs"]);
    assert!(ok && out.contains("audiobook: tales"), "{out}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn vani_speakers_dubs_and_isolation() {
    let s = Server::start(&[Model::default()], &[], json!({}));
    // a transcript with its speakers named (the mock alternates them; its one segment is S1)
    let (c, j) = s.post("/api/vani/jobs", &json!({"kind": "transcribe", "audio": wav(), "diarize": true, "format": "srt"}));
    assert_eq!(c, 200, "{j}");
    let done = wait(&s, j["id"].as_str().unwrap());
    assert_eq!(done["state"], "done", "{done}");
    assert_eq!(done["meta"]["speakers"], 1);
    let srt = String::from_utf8(content(&s, j["id"].as_str().unwrap())).unwrap();
    assert!(srt.contains("[S1] Hello world."), "{srt}");
    assert!(media_cmds(&s).iter().any(|l| l.contains("\"op\":\"diarize\"")));

    // vocal isolation: the voice taken out (Demucs) before the dub, the background under the new voice
    let (c, j) = s.post("/api/vani/jobs", &json!({"kind": "dub", "audio": wav(), "language": "en", "isolate": true, "lines": ["Hi."]}));
    assert_eq!(c, 200, "{j}");
    assert_eq!(wait(&s, j["id"].as_str().unwrap())["state"], "done");
    assert!(media_cmds(&s).iter().any(|l| l.contains("\"op\":\"separate\"")), "Demucs ran");
    let (_, v) = s.get("/api/vani", true);
    let d = v["engines"].as_array().unwrap().iter().find(|e| e["name"] == "demucs").cloned().unwrap();
    assert_eq!((d["licence"]["commercial"].as_bool(), d["licence"]["name"].as_str()), (Some(true), Some("MIT")));

    // a dub with its own lines, the speakers found and each speaker's own voice
    let (c, j) = s.post("/api/vani/jobs", &json!({"kind": "dub", "audio": wav(), "language": "en", "lines": ["Hi there."],
                                                  "diarize": true, "voices": {"S1": "gary"}}));
    assert_eq!(c, 200, "{j}");
    let done = wait(&s, j["id"].as_str().unwrap());
    assert_eq!(done["state"], "done", "{done}");
    assert_eq!(done["meta"]["lines"][0]["speaker"], "S1");
    assert_eq!(done["meta"]["lines"][0]["dub"], "Hi there.");
    assert!(speaks_with(&s, "gary"), "S1 spoke in gary's voice");
    let (c, j) = s.post("/api/vani/jobs", &json!({"kind": "dub", "audio": wav(), "language": "en", "lines": ["x"], "diarize": true,
                                                  "voices": {"S1": "nobody"}}));
    assert_eq!(c, 200, "{j}");
    assert!(wait(&s, j["id"].as_str().unwrap())["error"].as_str().unwrap().contains("nobody"));
}

#[test]
fn vani_batches_and_watch_folders() {
    let s = Server::start(&[Model::default()], &[], json!({"env": {"AM2_VANI_WATCH_SECS": "1"}}));
    // a batch: each text a job, in order; a bad item says why and the rest are queued
    let (c, b) = s.post("/api/vani/batch", &json!({"texts": ["one", "two", "# Book\nThree."], "voice": "laura"}));
    assert_eq!(c, 200, "{b}");
    assert_eq!(b["queued"], 3);
    let (_, b2) = s.post("/api/vani/batch", &json!({"items": [{"kind": "speak", "text": "ok"}, {"kind": "speak"}]}));
    assert_eq!((b2["queued"].as_u64(), b2["items"][1]["ok"].as_bool()), (Some(1), Some(false)));
    for it in b["items"].as_array().unwrap() {
        assert_eq!(wait(&s, it["job"]["id"].as_str().unwrap())["state"], "done");
    }

    // a watch folder: only inside the Workshop's folders
    let (c, r) = s.post("/api/vani/watch", &json!({"folder": "/etc"}));
    assert_eq!(c, 400, "{r}");
    let inbox = s.dir.join("scripts");
    std::fs::create_dir_all(&inbox).unwrap();
    let (c, w) = s.post("/api/vani/watch", &json!({"folder": inbox, "voice": "jon"}));
    assert_eq!(c, 200, "{w}");
    let (c, _) = s.post("/api/vani/watch", &json!({"folder": inbox}));
    assert_eq!(c, 400, "the same folder twice");
    std::fs::write(inbox.join("hello.txt"), "Hello from a watched folder.").unwrap();
    std::fs::write(inbox.join("ignored.wav"), "x").unwrap();
    let out = inbox.join("vani-audio").join("hello.wav");
    let t0 = Instant::now();
    while !out.is_file() {
        assert!(t0.elapsed() < Duration::from_secs(40), "the watched file became no audio: {}", s.get("/api/vani/watch", true).1);
        std::thread::sleep(Duration::from_millis(300));
    }
    assert_eq!(&std::fs::read(&out).unwrap()[0..4], b"RIFF");
    let (_, l) = s.get("/api/vani/watch", true);
    assert_eq!(l["watches"].as_array().unwrap().len(), 1);
    assert!(l["files"].as_object().unwrap().keys().all(|k| k.ends_with("hello.txt")), "{l}");
    assert!(speaks_with(&s, "jon"));
    assert_eq!(s.delete(&format!("/api/vani/watch/{}", w["id"].as_str().unwrap())).0, 200);
    assert_eq!(s.delete("/api/vani/watch/w0").0, 404);
}

#[test]
fn vani_cli_batches_watches_and_dictates() {
    let s = Server::start(&[Model::default()], &[], json!({}));
    let dir = s.dir.join("cli-texts");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("a.txt"), "First text.").unwrap();
    std::fs::write(dir.join("b.md"), "# B\nSecond.").unwrap();
    let (ok, out, err) = cli(&s, &["batch", "--voice", "lea", "--", dir.to_str().unwrap()]);
    assert!(ok && out.contains("2 of 2 queued"), "{out} {err}");
    let (ok, out, err) = cli(&s, &["watch-add", "--voice", "lea", "--", dir.to_str().unwrap()]);
    assert!(ok && out.contains("watching"), "{out} {err}");
    let (ok, out, _) = cli(&s, &["watch"]);
    assert!(ok && out.contains("cli-texts"), "{out}");
    let clip = dir.join("me.wav");
    use base64::Engine as _;
    std::fs::write(&clip, base64::engine::general_purpose::STANDARD.decode(wav().split_once(',').unwrap().1).unwrap()).unwrap();
    let (ok, out, err) = cli(&s, &["dictate", "--", clip.to_str().unwrap()]);
    assert!(ok && out.trim() == "Hello world.", "{out} {err}");
    let (ok, out, err) = cli(&s, &["transcribe", "--diarize", "--", clip.to_str().unwrap()]);
    assert!(ok && out.contains("S1: Hello world."), "{out} {err}");
}
