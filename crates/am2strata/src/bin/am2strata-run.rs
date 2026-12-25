//! am2strata-run: the launcher (it replaced run.py; Prastara has no Python).
//!
//!   cargo run -q --release --bin am2strata-run -- serve --port 8001          in the foreground
//!   cargo run -q --release --bin am2strata-run -- serve --take-over --port 8000
//!                                       stop the strata-orca service while it runs (the GPU fits one engine)
//!   cargo run -q --release --bin am2strata-run -- temp-service --port 8000
//!                                       a temporary user service in place of strata-orca, which comes back when
//!                                       it stops (however it stops: a crash, stop-temp-service, a reboot)
//!   cargo run -q --release --bin am2strata-run -- stop-temp-service
//!   cargo run -q --release --bin am2strata-run -- install --port 8000
//!                                       make Prastara the service that starts at boot in place of strata-orca
//!   cargo run -q --release --bin am2strata-run -- uninstall      give the boot service back to strata-orca
//!   cargo run -q --release --bin am2strata-run -- test           the whole test suite (no GPU)
//!   cargo run -q --release --bin am2strata-run -- pull unsloth/Qwen3.6-35B-A3B-GGUF            list its quantizations
//!   cargo run -q --release --bin am2strata-run -- pull unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-Q4_K_XL
//!                                       download (token optional: --token, HF_TOKEN or the hf login file), check, and
//!                                       write its run config when an engine here runs its architecture
//!
//!   cargo run -q --release --bin am2strata-run -- regression [--url http://host:8000 --api-key KEY] [--quick|--full] [--json]
//!                                       check a RUNNING server after an update (docs/REGRESSION.md): a pass/fail table,
//!                                       non-zero exit on a failure; --quick changes nothing and makes 3 short model calls
//!
//! Everything after `--` on serve / temp-service / install goes to the am2strata server (`am2strata --help`).

#[path = "../agents.rs"]
mod agents;
#[path = "../regression_run.rs"]
mod regression_run;
#[path = "../doctor.rs"]
mod doctor;
#[path = "../eval_run.rs"]
mod eval_run;
#[path = "../bin_media.rs"]
mod bin_media;
#[path = "../bin_ops.rs"]
mod bin_ops;
#[path = "../bin_vani.rs"]
mod bin_vani;
#[path = "../bin_skills.rs"]
mod bin_skills;

use clap::{Args, Parser, Subcommand};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode, Stdio};
use std::time::{Duration, Instant};

const SERVICE: &str = "strata-orca";
const TEMP_UNIT: &str = "am2strata";
const BOOT_UNIT: &str = "am2strata-boot";

#[derive(Parser)]
#[command(name = "am2strata-run", version, about = "Run Prastara: in the foreground, as a temporary service, or as the boot service")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// run in the foreground (Ctrl+C stops it)
    Serve {
        #[command(flatten)]
        s: ServerArgs,
        /// stop the strata-orca service while this runs, start it again after
        #[arg(long)]
        take_over: bool,
    },
    /// run as the temporary user service am2strata in place of strata-orca (restored when it stops)
    TempService {
        #[command(flatten)]
        s: ServerArgs,
    },
    /// stop the temporary service; strata-orca starts again
    StopTempService,
    /// make Prastara the service that starts at boot, in place of strata-orca
    Install {
        #[command(flatten)]
        s: ServerArgs,
    },
    /// remove Prastara's boot service and enable strata-orca again
    Uninstall,
    /// run the whole test suite (no GPU)
    Test,
    /// which optional features this PC is ready for (HTTPS, the Workshop, PDFs, ffmpeg, the browser tool, the
    /// Computer tab, the sandbox VM) and exactly what each still needs; installs nothing
    Doctor {
        /// print only the packages this package manager would install for what is missing: apt, dnf, pacman, brew
        /// or winget (the installers' --with-deps)
        #[arg(long)]
        packages: Option<String>,
        /// the server's data folder, where the installer puts the browser tool's Chrome
        #[arg(long)]
        data_dir: Option<PathBuf>,
    },
    /// download a model from Hugging Face and write its run config (no --quant: list what the repository offers)
    Pull(PullArgs),
    /// coding agents on Prastara, this PC's or another's: list | start <agent> | setup <agent> | reset <agent> | show <agent>
    Agent(AgentArgs),
    /// run a coding agent on Prastara once, as `unsloth start <agent>` does: `agentrun opencode`,
    /// `agentrun claude --model tiel --continue`; --model, --small-model, --url, --api-key and --dry-run are
    /// Prastara's, every other argument goes to the agent
    #[command(disable_help_flag = true)]
    Agentrun {
        #[arg(trailing_var_arg = true, allow_hyphen_values = true, num_args = 0..)]
        args: Vec<String>,
    },
    /// model packs (Kosha, .kosha; older .am2aipac files are read too): one file holding a model, its image projector and its experts laid out for a fast
    /// load: `pack build --model m.gguf --mmproj mmproj.gguf --out m.kosha`, `pack inspect|verify|unpack`
    #[cfg(feature = "pack")]
    Pack {
        #[command(subcommand)]
        cmd: PackCmd,
    },
    /// a native pack for the strata engine from a model's GGUF (Orca, Qwen3.8 Flash Next)
    IqPack {
        /// the model's shard 1
        #[arg(long)]
        gguf: PathBuf,
        /// the pack folder (e.g. ~/Development/Strata-data/packs/orca-iq3_xxs)
        #[arg(long)]
        out: PathBuf,
        /// a Q2_0 canonical pack whose dense.bin holds the shared float tensors
        #[arg(long)]
        base: Option<PathBuf>,
        /// rewrite the index only
        #[arg(long)]
        skip_experts: bool,
        /// dequantize small non-native projections to BF16 for ordinary GGUFs (rounds them; experts and the PLE table stay)
        #[arg(long)]
        compat_bf16: bool,
        /// also write experts.bin (the engine otherwise reads the experts from the GGUF itself)
        #[arg(long)]
        experts_bin: bool,
    },
    /// the MTP tensors from the Qwen3.8 Flash Next BF16 checkpoint by range requests
    MtpFetch {
        /// inventory (headers only), fetch (the tensors, resumable) or verify (against the pinned SHA-256; exit 3 when bad)
        #[arg(value_parser = ["inventory", "fetch", "verify"])]
        cmd: String,
        #[arg(long)]
        out: PathBuf,
        /// only tensors whose name contains this
        #[arg(long)]
        only: Option<String>,
    },
    /// the MTP draft block as a GGUF from the fetched tensors
    MtpPack {
        /// the folder mtp-fetch wrote
        #[arg(long)]
        src: PathBuf,
        #[arg(long, default_value = "q2_0", value_parser = ["q2_0", "q4_0", "q8_0"])]
        experts: String,
        #[arg(long)]
        out: PathBuf,
        /// experts per tensor used for the error report
        #[arg(long, default_value_t = 8)]
        check_experts: usize,
    },
    /// the Workshop through the running server (its jobs show in the web app's Workshop tab):
    /// convert <hf-folder> | quantize <gguf> --type q4_k | merge <base> <adapter> | strata <gguf> [--name N] [--pack]
    /// | pack <gguf> [--name N] [--mmproj p.gguf] [--profile f.strp] [--no-install] (a Kosha pack, installed as <name>-pack)
    /// | loop <hf-folder> 12..24x2 (a looped copy: blocks 12-23 run twice, behind gates that start closed)
    /// | upcycle <hf-folder> 10x1 (a mixture of 10 experts, top-1, that starts as its base; train it, then export-moe)
    /// | export-moe <upcycled-folder> [<adapter>] [--type q4_k] [--pack] (the real qwen3moe GGUF, quantized as it is written)
    /// | branch <hf-folder> --data d.jsonl [--hours 2] [--gate-suite s.json] (Growing Mula: a native MXFP4 feed-forward LoRA on the root)
    /// | heal <hf-folder> --data d.jsonl [--merged <folder>] (the root itself made native MXFP4)
    /// | merge-branches <root> --branch a --branch b [--top-k 2] [--root-expert] (a qwen3moe GGUF, MXFP4 experts, router from centroids)
    /// | grow <mula.gguf> --root <root> --branch c (one more expert; the others' bytes stay as they are)
    /// | abliterate <hf-folder> --harmful a.txt --harmless b.txt [--layer auto] [--check 8] (a private copy)
    /// | datagen [<doc>] --source <doc> --recipe qa|chat|instruct|code|indic|translate --count 100 | upload <file>
    /// | dataset <jsonl> | library [<search>] | library-init <recipe>
    /// | train <hf-folder> --data train.jsonl [--rank 16] [--devices cuda:0,cuda:1] [--stream-layers ram|disk|auto] [--stream-buffers 2]
    ///   [--lisa-layers K --lisa-interval N] [--freeze-bottom N] (a LoRA adapter; layer by layer after Soup)
    /// | regress <hf-folder> [<adapter>] --suite suite.json [--passes 1,2] [--against <report>] (the regression report card)
    /// | grade-train <hf-folder> --data prompts.jsonl --suite suite.json [--grader code|judge] [--samples 4] [--rounds 1]
    /// | clean <in.jsonl> [--input more.jsonl] [--tokenizer <hf-folder>] [--max-len 1024] [--min-answer-tokens 4] [--max-repeat 0.5]
    ///   [--dedupe near|exact|off] [--lang-match] [--exclude held-out.jsonl] [--cap-per-language N] (a dataset cleaned, with its card)
    /// | private-datasets | private-data-show <name> (kept items and dropped files, by name and reason only)
    /// | private-data-keep|private-data-delete|private-data-retry <name> <sha256> (the owner's review of a dropped file;
    ///   a minor-safety or age drop can only be kept blocked or deleted) | private-data-reread <name> --writer <model> (read sent-back files again)
    /// | private-data-block <name> <id> (block a kept item: it leaves the dataset and its hash is blocked; stricter only)
    /// | jobs | job <id> | cancel <id> | files
    /// Any job takes --node <worker>|any to run on another machine of the cluster (--keep-on-node leaves its outputs there)
    Workshop {
        action: String,
        /// convert/quantize/loop: the input; merge: the base model; job/cancel: the job id
        first: Option<String>,
        /// merge: the adapter folder; loop: the blocks and passes, <start>..<end>[x<passes>]; upcycle: <experts>x<top-k>;
        /// export-moe: the adapter trained on the upcycled folder
        second: Option<String>,
        #[arg(long)]
        out: Option<String>,
        /// quantize: q8_0, q6_k, q5_k, q4_k, q4_0 or f16
        #[arg(long = "type")]
        ty: Option<String>,
        /// convert: f16 or f32
        #[arg(long)]
        outtype: Option<String>,
        /// convert: name the BPE pre-tokenizer when its hash is unknown
        #[arg(long)]
        pre_tokenizer: Option<String>,
        /// strata: the model's name (default: from the file) and display name; --overwrite replaces one of that name
        #[arg(long)]
        name: Option<String>,
        #[arg(long)]
        display_name: Option<String>,
        #[arg(long)]
        overwrite: bool,
        /// follow the job until it ends
        #[arg(long)]
        wait: bool,
        #[arg(long)]
        url: Option<String>,
        #[arg(long)]
        api_key: Option<String>,
        #[arg(long, default_value = "~/Development/PolyStrata")]
        models_dir: String,
        #[command(flatten)]
        dg: DatagenOpts,
    },
    /// the Computer tab from a terminal: status | screenshot <file.png> | take | give | copy | paste <text>
    /// | type <text> | open <app>  (the sandbox desktop computer use works on)
    Computer {
        action: String,
        /// screenshot: the file; paste/type: the text; open: the app
        arg: Option<String>,
        #[arg(long)]
        url: Option<String>,
        #[arg(long)]
        api_key: Option<String>,
        #[arg(long, default_value = "~/Development/PolyStrata")]
        models_dir: String,
    },
    /// agent jobs with locked checkers (docs/GAPS-PLAN.md A18): run [--jobs a,b] [--model m] [--tries 3] [--unlocked] |
    /// selftest (each checker on its known-good answer) | lock (after reviewing the jobs) | list. Jobs are evals/jobs/*.json; reports go to evals/results/.
    Eval {
        action: String,
        #[arg(long, value_delimiter = ',')]
        jobs: Vec<String>,
        #[arg(long)]
        model: Option<String>,
        #[arg(long, default_value_t = 1)]
        tries: u32,
        /// run jobs that changed since the lock (a trial: the report says so)
        #[arg(long)]
        unlocked: bool,
        /// the eval folder (default: evals/ in the repository)
        #[arg(long)]
        dir: Option<String>,
        #[arg(long)]
        quiet: bool,
        #[arg(long)]
        url: Option<String>,
        #[arg(long)]
        api_key: Option<String>,
        #[arg(long, default_value = "~/Development/PolyStrata")]
        models_dir: String,
    },
    /// browser use from a terminal (the Browser tab): status | open <url> | read | elements | click <text|e12> | type <text> |
    /// key <keys> | fill <json> | extract --kind table|items|links|meta [--selector] [--fields json] [--next] [--pages] [--dataset] [--key] |
    /// check <json checks> | console | shot <file.jpg> [--full] | tool <name> <json args> | datasets | dataset <name> [--format csv|json|jsonl] [--out f] |
    /// delete-dataset <name> | test <suite.json|saved name> [--junit report.xml] | save-test <name> <suite.json> | mcp (how to connect an agent)
    Browser {
        action: String,
        args: Vec<String>,
        /// server, mine or sandbox (default: the config's browser)
        #[arg(long)]
        target: Option<String>,
        /// the session (tab) to act in; the Browser tab uses "main"
        #[arg(long, default_value = "main")]
        session: String,
        #[arg(long)]
        kind: Option<String>,
        #[arg(long)]
        selector: Option<String>,
        #[arg(long)]
        fields: Option<String>,
        #[arg(long)]
        next: Option<String>,
        #[arg(long)]
        pages: Option<u32>,
        #[arg(long)]
        dataset: Option<String>,
        #[arg(long, value_delimiter = ',')]
        key: Vec<String>,
        #[arg(long)]
        format: Option<String>,
        #[arg(long)]
        out: Option<String>,
        #[arg(long)]
        junit: Option<String>,
        #[arg(long)]
        full: bool,
        #[arg(long)]
        json: bool,
        #[arg(long)]
        url: Option<String>,
        #[arg(long)]
        api_key: Option<String>,
        #[arg(long, default_value = "~/Development/PolyStrata")]
        models_dir: String,
    },
    /// the sandbox VM (a Debian virtual machine Prastara runs; anything may be installed in it):
    /// status | start | stop | pause | shutdown | setup | download | reset --yes | apps | install <app> |
    /// install --kind apt|flatpak|deb|appimage <target> | remove … | open <app> | exec [--root] <command> |
    /// settings key=value … | ads on|off [--lists pihole,adguard] [allowed.domain …] | snapshot [name] | snapshots |
    /// rollback <name> --yes | delete-snapshot <name> (a job in the VM takes its own snapshot first)
    Vm {
        action: String,
        /// install/remove/open: a catalog app or the target; exec: the command; settings: key=value pairs
        args: Vec<String>,
        /// install/remove by kind instead of a catalog app
        #[arg(long)]
        kind: Option<String>,
        /// exec as root
        #[arg(long)]
        root: bool,
        /// ads: pihole (Pi-hole's default list), adguard (the AdGuard DNS filter) or both
        #[arg(long, value_delimiter = ',')]
        lists: Vec<String>,
        /// reset: yes, delete the VM's disk
        #[arg(long)]
        yes: bool,
        /// do not wait for a task to finish
        #[arg(long)]
        no_wait: bool,
        #[arg(long)]
        url: Option<String>,
        #[arg(long)]
        api_key: Option<String>,
        #[arg(long, default_value = "~/Development/PolyStrata")]
        models_dir: String,
    },
    // remote models of the running server (docs/internal/REMOTE-MODELS.md): status | test <provider> |
    // models <provider> | set-key <provider> (the key read from stdin). Not listed in --help.
    #[command(hide = true)]
    Remote {
        action: String,
        provider: Option<String>,
        #[arg(long)]
        url: Option<String>,
        #[arg(long)]
        api_key: Option<String>,
        #[arg(long, default_value = "~/Development/PolyStrata")]
        models_dir: String,
    },
    /// API keys of the running server, and their usage:
    /// create --name X [--tools web,memory] [--expires 30d] | list | revoke <id> | usage [--days 30] [--key <id>]
    Keys {
        action: String,
        /// revoke: the key's id (from `keys list`)
        id: Option<String>,
        /// create: the key's name (an app, a user, a machine)
        #[arg(long)]
        name: Option<String>,
        /// create: its tool sets, comma separated (memory, web, image, video, speech, music, browser, code, mcp:<server>, mcp:*)
        #[arg(long)]
        tools: Option<String>,
        /// create: how long it works (30d, 12h, 90m; default: until revoked)
        #[arg(long)]
        expires: Option<String>,
        /// create: its memory space (default: one of its own)
        #[arg(long)]
        memory: Option<String>,
        /// create: model API requests it may send in a day
        #[arg(long)]
        requests_per_day: Option<u64>,
        /// create: tokens it may use in a day
        #[arg(long)]
        tokens_per_day: Option<u64>,
        /// create: the only models it may ask for, comma separated (default: every model)
        #[arg(long)]
        models: Option<String>,
        /// usage: how many days back (today included)
        #[arg(long, default_value_t = 30)]
        days: u64,
        /// usage: one key only (its id, "owner", or "client:<name>")
        #[arg(long)]
        key: Option<String>,
        /// the server (default: this PC's, from its run configs; or AM2STRATA_URL)
        #[arg(long)]
        url: Option<String>,
        /// its own API key (default: from the run configs; or AM2STRATA_API_KEY)
        #[arg(long)]
        api_key: Option<String>,
        #[arg(long, default_value = "~/Development/PolyStrata")]
        models_dir: String,
    },
    /// HTTPS on the running server, applied at once and kept in its run config:
    /// status | self-signed | tailscale | load --cert <pem> --key <pem> | renew | off
    Tls {
        action: String,
        /// load: the certificate (PEM, with its chain)
        #[arg(long)]
        cert: Option<PathBuf>,
        /// load: its private key (PEM)
        #[arg(long)]
        key: Option<PathBuf>,
        /// the HTTPS (and wss) port (default 8001)
        #[arg(long)]
        port: Option<u16>,
        /// what plain HTTP does then: keep (default: http:// and ws:// keep working), local-only or redirect
        #[arg(long)]
        http: Option<String>,
        /// the server (default: this PC's, from its run configs; or AM2STRATA_URL)
        #[arg(long)]
        url: Option<String>,
        /// its API key (default: from the run configs; or AM2STRATA_API_KEY)
        #[arg(long)]
        api_key: Option<String>,
        #[arg(long, default_value = "~/Development/PolyStrata")]
        models_dir: String,
    },
    /// check a RUNNING server after an update (docs/REGRESSION.md): health, every API's minimal call, metrics, queue,
    /// HTTPS, Workshop, Computer and VM status; a pass/fail table with timings, non-zero exit on any failure
    Regression {
        /// the server (default: this PC's, from its run configs; or AM2STRATA_URL)
        #[arg(long)]
        url: Option<String>,
        /// its API key (default: from the run configs; or AM2STRATA_API_KEY); never printed
        #[arg(long)]
        api_key: Option<String>,
        /// the default: no state changes, at most 3 short model calls
        #[arg(long, conflicts_with = "full")]
        quick: bool,
        /// also a real call to every compatibility API and a tool round trip (about 8 short model calls)
        #[arg(long)]
        full: bool,
        /// the result as JSON
        #[arg(long)]
        json: bool,
        /// trust a certificate that cannot be verified (a self-signed one) on a server that is not this PC
        #[arg(long)]
        insecure: bool,
        #[arg(long, default_value = "~/Development/PolyStrata")]
        models_dir: String,
    },
    /// the live channel from a terminal (ws:// or wss://): what the server pushes, one JSON per line, until Ctrl+C
    Live {
        /// the topics to follow: status, queue, jobs, workshop, metrics
        #[arg(long, default_value = "status,queue")]
        topics: String,
        /// wss://: a certificate to trust besides the public ones (the server's self-signed one, e.g.
        /// <data-dir>/server-tls/cert.pem)
        #[arg(long)]
        cert: Option<PathBuf>,
        /// the server: http://, https://, ws:// or wss:// (default: this PC's, from its run configs; or AM2STRATA_URL)
        #[arg(long)]
        url: Option<String>,
        /// its API key (default: from the run configs; or AM2STRATA_API_KEY)
        #[arg(long)]
        api_key: Option<String>,
        #[arg(long, default_value = "~/Development/PolyStrata")]
        models_dir: String,
    },
    /// what the upstream repositories listed in tools/upstream.json changed since the code taken from them: against GitHub, read-only
    UpstreamCheck {
        /// the manifest (default: tools/upstream.json in this checkout)
        #[arg(long)]
        manifest: Option<PathBuf>,
    },
    /// media generation from a terminal (docs/GAPS-PLAN B; docs/MEDIA.md has every example):
    /// image "prompt" [--size WxH] [--model M] [--n N] --out file.png | video "prompt" [--frames N] [--size WxH] [--format mp4|gif|apng] [--model M] --out file |
    /// speak "text" [--voice V] [--model M] --out file.wav (or --words "a|b|c": each word alone, split into syllables; writes file-0.wav ... and file-words.json) | syllables <word.wav> --text <word> | sing-check <take> --score <score.json> [--from S] [--tonic-hz H] | transcribe <file> [--language xx] [--response-format json|text|srt|vtt|verbose_json] [--translate] [--out file] |
    /// song "prompt" [--lyrics file.txt] [--seconds N] --out file.wav | check <file> [--expect "text"] [--language xx] (prints each finding; exit 1 when any is not ok) |
    /// dub <request.json> [--out file.wav] | produce <plan.json> [--out file.wav] (posts the plan, polls step N of M every 3 s, then downloads the content) |
    /// job <id> [--out file] (the job status; with --out also its /content) |
    /// compose --out video.mp4 -- <request.json> (pictures, clips, audio and captions into one MP4; local files go inside the request) |
    /// thumbnail --out thumb.jpg -- <request.json> | judge [--brief text|file] [--min-score 7] -- <video> (hard checks, then a model that sees
    /// the frames scores picture, captions, fit, sequence and thumbnail; exit 1 unless it passes). A file argument goes after --
    Media {
        action: String,
        /// the prompt (image/speak/song) or the file to send (transcribe/check/dub/produce); an id for job. Either right
        /// after the action (`media image "a lake" --out a.png`) or after `--` (`media judge --brief b.txt -- v.mp4`)
        first: Option<String>,
        #[command(flatten)]
        m: bin_media::MediaOpts,
        /// server, mine or sandbox (default: the config's; or AM2STRATA_URL)
        #[arg(long)]
        url: Option<String>,
        /// its own API key (default: from the run configs; or AM2STRATA_API_KEY)
        #[arg(long)]
        api_key: Option<String>,
        #[arg(long, default_value = "~/Development/PolyStrata")]
        models_dir: String,
    },
    /// Vani, the voice studio (the web app's Vani tab): engines | voices | rm-voice <id> | speak "text" --out a.wav |
    /// clone <clip> --name N --consent | design "description" | dub <audio> --language xx --out d.wav |
    /// transcribe <audio> [--format srt] [--diarize] | audiobook <book.md> --out b.wav | dictate <rec> | talk <rec|"text"> [--lines history.json] --out reply.wav | batch <files|folder> |
    /// watch | watch-add <folder> [--out dir] | watch-rm <id> | jobs | job <id>. Every engine and voice shows
    /// its licence; --monetised refuses non-commercial ones. A file argument goes after --
    Vani {
        action: String,
        /// the text, description, file or id the action works on
        first: Option<String>,
        #[command(flatten)]
        o: bin_vani::VaniOpts,
        #[arg(long)]
        url: Option<String>,
        #[arg(long)]
        api_key: Option<String>,
        #[arg(long, default_value = "~/Development/PolyStrata")]
        models_dir: String,
    },
    /// a cluster from a terminal (Settings › Cluster): status | pair <url> <code> | forget <name> — as the server's own
    /// /api/cluster API. status shows this node, each paired worker and, on a worker, its pairing code; pair takes the
    /// worker by its 6-digit code; forget stops using a worker (and tells it to forget us).
    Cluster {
        action: String,
        #[arg(last = true)]
        values: Vec<String>,
        #[arg(long)]
        json: bool,
        #[arg(long)]
        url: Option<String>,
        #[arg(long)]
        api_key: Option<String>,
        #[arg(long, default_value = "~/Development/PolyStrata")]
        models_dir: String,
    },
    /// tune a model with the optimizer (Settings › Models "Tune"), from a terminal — start it, follow its progress and
    /// print the result. The run config is never changed; chats wait while it runs.
    Tune {
        model: String,
        #[arg(long, default_value = "decode")]
        objective: String,
        #[arg(long)]
        json: bool,
        #[arg(long)]
        url: Option<String>,
        #[arg(long)]
        api_key: Option<String>,
        #[arg(long, default_value = "~/Development/PolyStrata")]
        models_dir: String,
    },
    /// client profiles and their keys (Settings › Clients), from a terminal: list | new <name> [--tools a,b] [--expires 30d]
    /// | edit <id> [--name n] [--tools a,b] [--expires 30d|never] | revoke <id>. A key is shown once and kept nowhere.
    Clients {
        action: String,
        #[arg(last = true)]
        values: Vec<String>,
        #[arg(long)]
        name: Option<String>,
        #[arg(long)]
        tools: Option<String>,
        #[arg(long)]
        expires: Option<String>,
        /// new, edit: requests a day ("none" for no limit)
        #[arg(long)]
        requests_per_day: Option<String>,
        /// new, edit: tokens a day ("none" for no limit)
        #[arg(long)]
        tokens_per_day: Option<String>,
        /// new, edit: allowed models, comma separated ("all" for every model)
        #[arg(long)]
        models: Option<String>,
        #[arg(long)]
        json: bool,
        #[arg(long)]
        url: Option<String>,
        #[arg(long)]
        api_key: Option<String>,
        #[arg(long, default_value = "~/Development/PolyStrata")]
        models_dir: String,
    },
    /// memory facts (in chat), from a terminal — list [--query q] | add "<text>" | forget <id>, as the server's /v1/memory.
    Memory {
        action: String,
        #[arg(last = true)]
        values: Vec<String>,
        #[arg(long)]
        query: Option<String>,
        #[arg(long)]
        json: bool,
        #[arg(long)]
        url: Option<String>,
        #[arg(long)]
        api_key: Option<String>,
        #[arg(long, default_value = "~/Development/PolyStrata")]
        models_dir: String,
    },
    /// the skills from a terminal (the Skills tab): list | show <name> [--part p] | lint <file|-> | audit <page.html|.css>
    /// | diagram <spec.json> --out f.html | types | call <tool> '<json>'. list..types run here with no server; call uses the server
    Skills {
        #[command(flatten)]
        o: bin_skills::SkillsOpts,
        #[arg(long)]
        url: Option<String>,
        #[arg(long)]
        api_key: Option<String>,
        #[arg(long, default_value = "~/Development/PolyStrata")]
        models_dir: String,
    },
    /// read a page through the server's polite fetch path (robots.txt obeyed, rate-limited, cached):
    /// fetch <url> [--format text|markdown|html|links] [--selector css] [--adaptive] [--max-chars N]
    Fetch {
        #[command(flatten)]
        o: bin_skills::FetchOpts,
        #[arg(long)]
        url: Option<String>,
        #[arg(long)]
        api_key: Option<String>,
        #[arg(long, default_value = "~/Development/PolyStrata")]
        models_dir: String,
    },
    /// the content workflow from a terminal (the Producer uses it): outliers [--lane L] | pick [--day D] | factcheck <script.json> [--round N]
    /// | frames <sheet.jpg> | comments | pieces. Nothing here uploads, publishes or posts
    Workflow {
        #[command(flatten)]
        o: bin_skills::WorkflowOpts,
        #[arg(long)]
        url: Option<String>,
        #[arg(long)]
        api_key: Option<String>,
        #[arg(long, default_value = "~/Development/PolyStrata")]
        models_dir: String,
    },
    /// what was published about a topic in the last days, dated and linked (the last30days skill's tool, on the server):
    /// research "topic" [--days 30] [--max-items 25] [--json]
    Research {
        #[command(flatten)]
        o: bin_skills::ResearchOpts,
        #[arg(long)]
        url: Option<String>,
        #[arg(long)]
        api_key: Option<String>,
        #[arg(long, default_value = "~/Development/PolyStrata")]
        models_dir: String,
    },
    /// download an image (later: video, voice) model for the media engine into <data-dir>/media, e.g. z-image-turbo:q8
    MediaPull {
        model: String,
        #[arg(long, default_value = "~/Development/Strata-data")]
        data_dir: PathBuf,
    },
    /// rewrite a GGUF with one tensor per expert (Mixtral 8x7B files from before April 2024) with the experts stacked,
    /// as llama.cpp reads them now; the weights are copied byte for byte
    GgufStackExperts {
        #[arg(long = "in")]
        input: PathBuf,
        #[arg(long)]
        out: PathBuf,
    },
    /// wait until nvidia-smi sees every NVIDIA card on the PCI bus (a GPU on USB4 comes up after the boot); never fails
    WaitGpus {
        #[arg(long, default_value_t = 150)]
        timeout: u64,
    },
    /// a STRP expert profile (*.prof) as strata-poly's "layer expert count" text
    ProfileToCounts {
        #[arg(long = "in")]
        input: PathBuf,
        #[arg(long)]
        out: PathBuf,
    },
    /// the MTP draft layer's runtime files (experts.bin, dense.bin, dense.txt) from the MTP GGUF: tools/mtp_rt.py
    MtpRt {
        #[arg(long)]
        gguf: PathBuf,
        #[arg(long)]
        out: PathBuf,
    },
}

#[derive(Args)]
struct PullArgs {
    /// the repository, e.g. unsloth/Qwen3.6-35B-A3B-GGUF (a https://huggingface.co/... address works too)
    repo: String,
    /// the quantization, e.g. Q4_K_M or UD-Q6_K_XL (case does not matter)
    #[arg(long)]
    quant: Option<String>,
    /// an exact file path in the repository instead of --quant (repeat for several)
    #[arg(long)]
    file: Vec<String>,
    #[arg(long, default_value = "main")]
    revision: String,
    /// access token for gated or private repositories (else HF_TOKEN, else the `hf auth login` file; none: public only)
    #[arg(long)]
    token: Option<String>,
    /// do not fetch the picture encoder (mmproj) even when the repository has one
    #[arg(long)]
    no_mmproj: bool,
    /// where the model files and packs go (the folder the installed models use)
    #[arg(long, default_value = "~/Development/Strata-data")]
    data_dir: String,
    /// the folder with the engines, and where the run config is written
    #[arg(long, default_value = "~/Development/PolyStrata")]
    models_dir: String,
    /// the context to configure (default: the model's own, from its GGUF)
    #[arg(long)]
    context: Option<u64>,
    /// download only; write no run config
    #[arg(long)]
    no_config: bool,
    /// the folder under <data-dir>/models for the files (default: the repository's name and the quantization)
    #[arg(long)]
    dir: Option<String>,
}

#[derive(Args)]
struct AgentArgs {
    /// list, start (one run, nothing of yours changes), setup (its config, backed up), reset (the backup back),
    /// show (what to enter, and what start would set)
    action: String,
    /// claude, codex, opencode, pi, droid, qwen, aider, goose, omp, crush, hermes, openclaw, continue, cline,
    /// kilocode, zed, vscode (agy and cursor-agent take no custom endpoint)
    agent: Option<String>,
    /// another Prastara, e.g. http://192.168.1.20:8000 (default: this PC's, from the run configs)
    #[arg(long, env = "AM2STRATA_URL")]
    url: Option<String>,
    /// that server's API key (default: this PC's run config's)
    #[arg(long, env = "AM2STRATA_API_KEY", hide_env_values = true)]
    api_key: Option<String>,
    /// the model the agent uses (default: the one the server has loaded)
    #[arg(long, short)]
    model: Option<String>,
    /// a small, fast model for background work (Claude Code's haiku; default: --model)
    #[arg(long)]
    small_model: Option<String>,
    /// the server's tools this run asks for, within the key's client profile: web, memory, image, video, speech,
    /// music, mcp:<server> (sent as the x-strata-tools header by Claude Code, Codex and OpenCode)
    #[arg(long)]
    tools: Option<String>,
    /// the folder with the run configs, for this PC's address and key
    #[arg(long, default_value = "~/Development/PolyStrata")]
    models_dir: String,
    /// print what would run or be written, and stop
    #[arg(long)]
    dry_run: bool,
    /// passed to the agent as they are (after --)
    #[arg(last = true)]
    rest: Vec<String>,
}

#[derive(Args, Clone)]
struct ServerArgs {
    /// the folder with the engines and the run configs of the models to serve
    #[arg(long, default_value = "~/Development/PolyStrata")]
    models_dir: String,
    /// model loaded at start (id or a unique part of it)
    #[arg(long)]
    model: Option<String>,
    #[arg(long, default_value_t = 8001)]
    port: u16,
    #[arg(long, default_value = "0.0.0.0")]
    host: String,
    /// do not keep the last 100 API calls for /api-monitor (on by default)
    #[arg(long)]
    no_api_monitor: bool,
    /// passed to the server as they are
    #[arg(last = true)]
    rest: Vec<String>,
}

fn say(msg: impl AsRef<str>) {
    println!("[am2strata] {}", msg.as_ref());
}

/// The am2strata folder (this crate is crates/am2strata in it).
fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..").canonicalize().expect("the am2strata folder")
}

fn binary() -> PathBuf {
    root().join("target/release/am2strata")
}

fn expand(p: &str) -> String {
    match p.strip_prefix("~/") {
        Some(rest) => format!("{}/{rest}", std::env::var("HOME").or_else(|_| std::env::var("USERPROFILE")).unwrap_or_default()),
        None => p.to_string(),
    }
}

fn run(cmd: &mut Command) -> bool {
    cmd.status().map(|s| s.success()).unwrap_or(false)
}

fn systemctl(args: &[&str]) -> bool {
    run(Command::new("systemctl").arg("--user").args(args))
}

fn quiet_systemctl(args: &[&str]) -> bool {
    run(Command::new("systemctl").arg("--user").args(args).stdout(Stdio::null()).stderr(Stdio::null()))
}

fn active(unit: &str) -> bool {
    quiet_systemctl(&["is-active", "--quiet", unit])
}

/// Build the server when its source changed (cargo decides; a no-op when it is current).
fn build() -> bool {
    say("building am2strata (cargo build --release) ...");
    run(Command::new("cargo").args(["build", "--release", "-q", "-p", "am2strata"]).current_dir(root()))
}

fn server_cmd(s: &ServerArgs) -> Vec<String> {
    let mut c = vec![binary().display().to_string(), "--models-dir".into(), expand(&s.models_dir), "--port".into(),
                     s.port.to_string(), "--host".into(), s.host.clone()];
    if let Some(m) = &s.model {
        c.extend(["--model".into(), m.clone()]);
    }
    if !s.no_api_monitor {
        c.push("--api-monitor".into());
    }
    c.extend(s.rest.iter().cloned());
    c
}

/// The server resolves the configs and the model name, and exits: a typo fails here, before a running server
/// is stopped.
fn check(s: &ServerArgs) -> bool {
    let mut c = server_cmd(s);
    c.push("--check".into());
    match Command::new(&c[0]).args(&c[1..]).env("RUST_LOG", "warn").output() {
        Ok(o) if o.status.success() => {
            say(format!("model: {}", String::from_utf8_lossy(&o.stdout).trim()));
            true
        }
        Ok(o) => {
            say(format!("not started, nothing stopped: {}", String::from_utf8_lossy(&o.stderr).trim().trim_start_matches("Error: ")));
            false
        }
        Err(e) => {
            say(format!("could not run {}: {e}", c[0]));
            false
        }
    }
}

/// GET /health over a plain socket (the launcher needs no HTTP client): Some(body) once the server answers 200.
fn health(host: &str, port: u16) -> Option<String> {
    let host = if host == "0.0.0.0" || host.is_empty() { "127.0.0.1" } else { host };
    let mut s = std::net::TcpStream::connect_timeout(&format!("{host}:{port}").parse().ok()?, Duration::from_secs(2)).ok()?;
    s.set_read_timeout(Some(Duration::from_secs(3))).ok()?;
    write!(s, "GET /health HTTP/1.1\r\nHost: {host}\r\nConnection: close\r\n\r\n").ok()?;
    let mut buf = String::new();
    s.read_to_string(&mut buf).ok()?;
    let (head, body) = buf.split_once("\r\n\r\n")?;
    head.starts_with("HTTP/1.1 200").then(|| body.to_string())
}

/// Wait for /health while `alive()` holds (up to 15 minutes: a resident-RAM load takes minutes).
fn wait_ready(s: &ServerArgs, alive: impl Fn() -> bool) -> bool {
    let t0 = Instant::now();
    while t0.elapsed() < Duration::from_secs(900) {
        if !alive() {
            return false;
        }
        if let Some(body) = health(&s.host, s.port) {
            let v: serde_json::Value = serde_json::from_str(body.trim_start_matches(|c: char| c.is_ascii_hexdigit() || c == '\r' || c == '\n'))
                .unwrap_or_default();
            say(format!("ready: {} (images: {}, video: {})", v["model"].as_str().unwrap_or("?"), v["images"], v["video"]));
            say(format!("web app: http://127.0.0.1:{0}/   API: http://127.0.0.1:{0}/v1   API monitor: /api-monitor", s.port));
            return true;
        }
        std::thread::sleep(Duration::from_secs(2));
    }
    false
}

fn free_gpu() {
    if active(SERVICE) {
        say(format!("systemctl --user stop {SERVICE}"));
        systemctl(&["stop", SERVICE]);
        std::thread::sleep(Duration::from_secs(3)); // the engine gives its GPU memory back
    }
}

fn serve(s: &ServerArgs, take_over: bool) -> ExitCode {
    if !build() {
        return ExitCode::FAILURE;
    }
    let restore = take_over && active(SERVICE);
    if restore {
        free_gpu();
    }
    let cmd = server_cmd(s);
    say(cmd.join(" "));
    let mut child = match Command::new(&cmd[0]).args(&cmd[1..]).current_dir(root()).spawn() {
        Ok(c) => c,
        Err(e) => {
            say(format!("could not start {}: {e}", cmd[0]));
            return ExitCode::FAILURE;
        }
    };
    // Ctrl+C reaches the server too (same process group): it stops its engine and image encoder itself
    let pid = child.id();
    let alive = || Path::new(&format!("/proc/{pid}")).exists();
    wait_ready(s, alive);
    let code = child.wait().map(|s| s.code().unwrap_or(1)).unwrap_or(1);
    if restore {
        say(format!("systemctl --user start {SERVICE}"));
        systemctl(&["start", SERVICE]);
    }
    ExitCode::from(code as u8)
}

fn temp_service(s: &ServerArgs) -> ExitCode {
    if !build() || !check(s) {
        return ExitCode::FAILURE;
    }
    if active(TEMP_UNIT) {
        // a restart: stop the running one and wait until systemd has unloaded it (a transient unit's name is busy
        // until then, and systemd-run would fail)
        say(format!("{TEMP_UNIT} is running: restarting it"));
        systemctl(&["stop", TEMP_UNIT]);
        for _ in 0..100 {
            if !quiet_systemctl(&["cat", TEMP_UNIT]) {
                break;
            }
            quiet_systemctl(&["reset-failed", TEMP_UNIT]);
            std::thread::sleep(Duration::from_millis(200));
        }
    }
    quiet_systemctl(&["reset-failed", TEMP_UNIT]);
    if active(BOOT_UNIT) {
        say(format!("{BOOT_UNIT} (Prastara's boot service) is running already"));
        return ExitCode::FAILURE;
    }
    free_gpu();
    let root = root().display().to_string();
    let mut unit = vec!["systemd-run".to_string(), "--user".into(), format!("--unit={TEMP_UNIT}"),
                        "--description=Prastara (temporary)".into(), format!("--working-directory={root}"),
                        format!("--property=Conflicts={SERVICE}.service"),
                        format!("--property=ExecStopPost=/usr/bin/systemctl --user start {SERVICE}.service"),
                        "--property=KillSignal=SIGINT".into(), "--property=TimeoutStopSec=90".into()];
    unit.extend(server_cmd(s));
    say(unit.join(" "));
    if !run(Command::new(&unit[0]).args(&unit[1..])) {
        systemctl(&["start", SERVICE]);
        return ExitCode::FAILURE;
    }
    say(format!("logs: journalctl --user -u {TEMP_UNIT} -f    stop: am2strata-run stop-temp-service"));
    if !wait_ready(s, || active(TEMP_UNIT)) {
        say(format!("{TEMP_UNIT} did not become ready; see journalctl --user -u {TEMP_UNIT}"));
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}

fn unit_dir() -> PathBuf {
    PathBuf::from(expand("~/.config/systemd/user"))
}

/// The boot service: the same place in the system as strata-orca (port, configs, models, linger), Prastara's binary.
fn install(s: &ServerArgs) -> ExitCode {
    if !build() || !check(s) {
        return ExitCode::FAILURE;
    }
    let cmd = server_cmd(s).iter().map(|a| if a.contains(' ') { format!("\"{a}\"") } else { a.clone() }).collect::<Vec<_>>().join(" ");
    let text = format!(
        "[Unit]\nDescription=Prastara server (port {port}); replaces {SERVICE} while installed\nAfter=network-online.target\n\
         Conflicts={SERVICE}.service\n\n[Service]\nType=simple\nWorkingDirectory={root}\nExecStartPre={wait} wait-gpus\n\
         TimeoutStartSec=240\nExecStart={cmd}\nKillSignal=SIGINT\n\
         Restart=on-failure\nRestartSec=15\nTimeoutStopSec=90\n\n[Install]\nWantedBy=default.target\n",
        port = s.port, root = root().display(), wait = binary().with_file_name("am2strata-run").display());
    let path = unit_dir().join(format!("{BOOT_UNIT}.service"));
    if let Err(e) = std::fs::create_dir_all(unit_dir()).and_then(|_| std::fs::write(&path, text)) {
        say(format!("could not write {}: {e}", path.display()));
        return ExitCode::FAILURE;
    }
    say(format!("wrote {}", path.display()));
    if active(TEMP_UNIT) {
        systemctl(&["stop", TEMP_UNIT]);
    }
    systemctl(&["daemon-reload"]);
    systemctl(&["disable", SERVICE]);
    systemctl(&["stop", SERVICE]);
    std::thread::sleep(Duration::from_secs(3));
    // restart, not `enable --now`: a boot unit already running would keep the old binary and unit
    systemctl(&["enable", BOOT_UNIT]);
    systemctl(&["restart", BOOT_UNIT]);
    if !wait_ready(s, || active(BOOT_UNIT)) {
        say(format!("{BOOT_UNIT} did not become ready; see journalctl --user -u {BOOT_UNIT}. `am2strata-run uninstall` restores {SERVICE}"));
        return ExitCode::FAILURE;
    }
    say(format!("Prastara now starts at boot ({BOOT_UNIT}); {SERVICE} is disabled. Undo: am2strata-run uninstall"));
    ExitCode::SUCCESS
}

/// The boot service starts after this, so a split config finds both cards; a card that never comes is the server's to
/// report (it runs on the others), so this always succeeds.
fn wait_gpus(timeout: u64) -> ExitCode {
    let cards = || std::fs::read_dir("/sys/bus/pci/devices").into_iter().flatten().flatten().filter(|d| {
        let read = |n: &str| std::fs::read_to_string(d.path().join(n)).unwrap_or_default();
        read("vendor").trim() == "0x10de" && read("class").starts_with("0x03")
    }).count();
    let seen = || Command::new("nvidia-smi").arg("-L").output().map(|o| String::from_utf8_lossy(&o.stdout).lines().filter(|l| l.starts_with("GPU ")).count()).unwrap_or(0);
    let t0 = std::time::Instant::now();
    loop {
        let (want, have) = (cards(), seen());
        if have >= want {
            say(format!("{have} of {want} GPU(s) ready"));
            return ExitCode::SUCCESS;
        }
        if t0.elapsed().as_secs() >= timeout {
            say(format!("only {have} of {want} GPU(s) after {timeout} s; going on without the others"));
            return ExitCode::SUCCESS;
        }
        std::thread::sleep(Duration::from_secs(3));
    }
}

fn uninstall() -> ExitCode {
    systemctl(&["disable", "--now", BOOT_UNIT]);
    let _ = std::fs::remove_file(unit_dir().join(format!("{BOOT_UNIT}.service")));
    systemctl(&["daemon-reload"]);
    systemctl(&["enable", "--now", SERVICE]);
    say(format!("{SERVICE} starts at boot again and is starting now"));
    ExitCode::SUCCESS
}

fn pull(p: PullArgs) -> ExitCode {
    let rt = tokio::runtime::Runtime::new().expect("tokio runtime");
    match rt.block_on(pull_async(p)) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            say(format!("pull failed: {e}"));
            ExitCode::FAILURE
        }
    }
}

async fn pull_async(p: PullArgs) -> Result<(), String> {
    use strata_hub::human;
    use strata_hub::pull::{Event, Outcome, Spec};
    let repo = strata_hub::pull::repo_name(&p.repo);
    let token = strata_hub::token(p.token.as_deref());
    say(format!("{repo} on {} ({})", strata_hub::endpoint(), if token.is_some() { "with a token" } else { "no token: public files only" }));
    if p.quant.is_none() && p.file.is_empty() {
        let qs = strata_hub::pull::list(&repo, token).await?;
        if qs.is_empty() {
            return Err(format!("{repo} has no GGUF files (Prastara runs GGUF models)"));
        }
        say("quantizations (pass one with --quant):");
        for (q, size, n) in qs {
            println!("  {q:<14} {:>10}{}", human(size), if n > 1 { format!("  ({n} files)") } else { String::new() });
        }
        return Ok(());
    }
    let spec = Spec { repo, revision: p.revision.clone(), quant: p.quant.clone(), files: p.file.clone(), token, mmproj: !p.no_mmproj,
                      data_dir: PathBuf::from(expand(&p.data_dir)), models_dir: PathBuf::from(expand(&p.models_dir)),
                      context: p.context, write_config: !p.no_config, dir: p.dir.clone() };
    let t0 = Instant::now();
    let mut on = |e: Event| match e {
        Event::Note(n) => say(n),
        Event::Progress { file, done, total } => {
            let s = t0.elapsed().as_secs_f64().max(0.1);
            print!("\r  {file}: {} / {} ({:.0}%, {:.1} MB/s)   ", human(done), human(total), done as f64 * 100.0 / total.max(1) as f64,
                   done as f64 / s / 1048576.0);
            let _ = std::io::stdout().flush();
        }
        Event::FileDone { file, checked } => println!("\r  {file}: done, SHA-256 {}                    ", if checked { "checked" } else { "not published" }),
    };
    match strata_hub::pull::run(&spec, &mut on).await? {
        Outcome::Configured { id, config } => {
            say(format!("run config: {}", config.display()));
            // `pull` still downloads an architecture no engine here runs, and marks that config unavailable with the
            // reason; say it plainly so the caller knows it must not be loaded until an engine is available.
            match std::fs::read_to_string(&config).ok()
                .and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok())
                .and_then(|v| v["engine_unavailable_reason"].as_str().map(str::to_owned)) {
                Some(why) => say(format!("{why}")),
                None => say(format!("ready: load it from the web app's model picker, or POST /api/models/load {{\"model\": \"{id}\"}}")),
            }
        }
        Outcome::Downloaded { dir, why: Some(why) } => say(format!("downloaded, but no run config was written: {why}. The files stay in {}", dir.display())),
        Outcome::Downloaded { dir, why: None } => say(format!("downloaded to {}", dir.display())),
    }
    Ok(())
}

fn main() -> ExitCode {
    // a closed pipe (`am2strata agent list | head`) ends the program quietly, as other command-line tools do; Rust's
    // default ignores SIGPIPE, and the next print then panicked with "failed printing to stdout: Broken pipe"
    #[cfg(unix)]
    unsafe {
        libc::signal(libc::SIGPIPE, libc::SIG_DFL);
    }
    match Cli::parse().cmd {
        Cmd::Serve { s, take_over } => serve(&s, take_over),
        Cmd::TempService { s } => temp_service(&s),
        Cmd::StopTempService => {
            say(format!("systemctl --user stop {TEMP_UNIT}  ({SERVICE} starts again)"));
            if systemctl(&["stop", TEMP_UNIT]) { ExitCode::SUCCESS } else { ExitCode::FAILURE }
        }
        Cmd::Install { s } => install(&s),
        Cmd::Uninstall => uninstall(),
        Cmd::Doctor { packages, data_dir } => {
            let host = doctor::Host::probe(data_dir.as_deref().map(expand_path).as_deref());
            let features = doctor::report(&host);
            match packages {
                Some(manager) => println!("{}", doctor::packages(&features, &manager).join(" ")),
                None => print!("{}", doctor::render(&host, &features, env!("CARGO_PKG_VERSION"))),
            }
            ExitCode::SUCCESS
        }
        Cmd::Pull(p) => pull(p),
        Cmd::Agent(a) => agent(a),
        Cmd::Agentrun { args } => match agentrun_args(args) {
            Ok(a) => agent(a),
            Err(e) => { eprintln!("{e}"); ExitCode::from(2) }
        },
        #[cfg(feature = "pack")]
        Cmd::Pack { cmd } => done(pack_cmd(cmd)),
        Cmd::IqPack { gguf, out, base, skip_experts, compat_bf16, experts_bin } => done(strata_pack::iq_pack::run(&strata_pack::iq_pack::Options {
            gguf: expand_path(&gguf), out: expand_path(&out), base: base.map(|b| expand_path(&b)), skip_experts, compat_bf16, experts_bin })),
        Cmd::MtpFetch { cmd, out, only } => {
            let out = expand_path(&out);
            let mut src = strata_pack::mtp_fetch::Source::from_env();
            match cmd.as_str() {
                "verify" => {
                    let bad = strata_pack::mtp_fetch::verify(&src, &out);
                    for n in &bad {
                        eprintln!("MTP tensor missing or corrupt: {n}");
                    }
                    if bad.is_empty() { ExitCode::SUCCESS } else { ExitCode::from(strata_pack::mtp_fetch::BAD as u8) }
                }
                "inventory" => done(src.resolve().and_then(|_| strata_pack::mtp_fetch::inventory(&src, &out).map(|_| ()))),
                _ => {
                    strata_pack::mtp_fetch::exit_with_parent();
                    let lock = strata_pack::mtp_fetch::lock_folder(&out, std::time::Duration::from_secs(900));
                    done(lock.and_then(|_l| src.resolve().and_then(|_| strata_pack::mtp_fetch::fetch(&src, &out, only.as_deref()))))
                }
            }
        }
        Cmd::MtpPack { src, experts, out, check_experts } => done(strata_pack::mtp_pack::run(&strata_pack::mtp_pack::Options {
            src: expand_path(&src), experts, out: expand_path(&out), check_experts })),
        Cmd::UpstreamCheck { manifest } => upstream_check(manifest),
        Cmd::Regression { url, api_key, quick: _, full, json, insecure, models_dir } => {
            // the run configs are read only for what was not given (a server elsewhere needs none of them)
            let from_env = |k: &str| std::env::var(k).ok().filter(|v| !v.is_empty());
            let (url, key) = match (url.or_else(|| from_env("AM2STRATA_URL")), api_key.or_else(|| from_env("AM2STRATA_API_KEY"))) {
                (Some(u), Some(k)) => (u, Some(k)),
                (u, k) => {
                    let (local_url, local_key) = local_server(&models_dir);
                    // a key from this PC's run configs is for this PC's server only: never sent to another address
                    let local = u.is_none();
                    (u.unwrap_or(local_url), k.or(if local { local_key } else { None }))
                }
            };
            if regression_run::run(regression_run::Options { url, key, full, json, insecure }) { ExitCode::SUCCESS } else { ExitCode::FAILURE }
        }
        Cmd::Computer { action, arg, url, api_key, models_dir } => computer_cmd(&action, arg, url, api_key, &models_dir),
        Cmd::Eval { action, jobs, model, tries, unlocked, dir, quiet, url, api_key, models_dir } => {
            let dir = dir.map(|d| expand_path(Path::new(&d))).unwrap_or_else(|| root().join("evals"));
            let (local_url, local_key) = local_server(&models_dir);
            let srv = eval_run::Server { url: url.or_else(|| std::env::var("AM2STRATA_URL").ok()).unwrap_or(local_url).trim_end_matches('/').to_string(),
                                         key: api_key.or_else(|| std::env::var("AM2STRATA_API_KEY").ok()).or(local_key) };
            let r = match action.as_str() {
                "lock" => eval_run::lock(&dir).map(|m| println!("{m}")),
                "selftest" => eval_run::selftest(&srv, &dir).and_then(|ok| if ok { Ok(()) } else { Err("a checker failed on its known-good answer".into()) }),
                "list" => eval_run::load_jobs(&dir).map(|js| {
                    let open = eval_run::unlocked(&dir, &js);
                    for j in &js { println!("{:<22} {:<12} {}{}", j["name"].as_str().unwrap_or(""), j["check"]["kind"].as_str().unwrap_or(""),
                                            j["about"].as_str().unwrap_or(""), if open.iter().any(|n| j["name"] == n.as_str()) { "  [not locked]" } else { "" }); }
                }),
                "run" => eval_run::run(&srv, &eval_run::Opts { dir, jobs, model, tries: tries.max(1), unlocked, quiet }).map(|rep| println!("{}", eval_run::table(&rep))),
                other => Err(format!("unknown action {other:?}: run, selftest, lock or list")),
            };
            done(r)
        }
        Cmd::Browser { action, args, target, session, kind, selector, fields, next, pages, dataset, key, format, out, junit, full, json, url, api_key, models_dir } =>
            browser_cmd(&action, &args, BrowserOpts { target, session, kind, selector, fields, next, pages, dataset, key, format, out, junit, full, json }, url, api_key, &models_dir),
        Cmd::Vm { action, args, kind, root, lists, yes, no_wait, url, api_key, models_dir } =>
            vm_cmd(&action, &args, kind, root, &lists, yes, !no_wait, url, api_key, &models_dir),
        Cmd::Workshop { action, first, second, out, ty, outtype, pre_tokenizer, name, display_name, overwrite, wait, url, api_key, models_dir, dg } =>
            workshop_cmd(&action, first, second, out, ty, outtype, pre_tokenizer, (name, display_name, overwrite), wait, url, api_key, &models_dir, dg),
        Cmd::Remote { action, provider, url, api_key, models_dir } => remote_cmd(&action, provider, url, api_key, &models_dir),
        Cmd::Keys { action, id, name, tools, expires, memory, requests_per_day, tokens_per_day, models, days, key, url, api_key, models_dir } =>
            keys_cmd(&action, id, serde_json::json!({"name": name, "tools": tools, "expires_in": expires, "memory": memory, "models": models,
                                                     "limits": {"requests_per_day": requests_per_day, "tokens_per_day": tokens_per_day}}),
                     days, key, url, api_key, &models_dir),
        Cmd::Tls { action, cert, key, port, http, url, api_key, models_dir } => tls_cmd(&action, cert, key, port, http, url, api_key, &models_dir),
        Cmd::Live { topics, cert, url, api_key, models_dir } => live_cmd(&topics, cert, url, api_key, &models_dir),
        Cmd::Media { action, first, m, url, api_key, models_dir } =>
            bin_media::media_cmd(&action, first, &m, url, api_key, &models_dir),
        Cmd::Vani { action, first, o, url, api_key, models_dir } =>
            bin_vani::vani_cmd(&action, first, &o, url, api_key, &models_dir),
        Cmd::Cluster { action, values, json, url, api_key, models_dir } =>
            bin_ops::cluster_cmd(bin_ops::ClusterOpts { action, values, json }, url, api_key, &models_dir),
        Cmd::Tune { model, objective, json, url, api_key, models_dir } =>
            bin_ops::tune_cmd(bin_ops::TuneOpts { model, objective, json }, url, api_key, &models_dir),
        Cmd::Clients { action, values, name, tools, expires, requests_per_day, tokens_per_day, models, json, url, api_key, models_dir } =>
            bin_ops::clients_cmd(bin_ops::ClientsOpts { action, values, name, tools, expires, requests_per_day, tokens_per_day, models, json }, url, api_key, &models_dir),
        Cmd::Memory { action, values, query, json, url, api_key, models_dir } =>
            bin_ops::memory_cmd(bin_ops::MemoryOpts { action, values, query, json }, url, api_key, &models_dir),
        Cmd::Skills { o, url, api_key, models_dir } => bin_skills::skills_cmd(o, url, api_key, &models_dir),
        Cmd::Fetch { o, url, api_key, models_dir } => bin_skills::fetch_cmd(o, url, api_key, &models_dir),
        Cmd::Workflow { o, url, api_key, models_dir } => bin_skills::workflow_cmd(o, url, api_key, &models_dir),
        Cmd::Research { o, url, api_key, models_dir } => bin_skills::research_cmd(o, url, api_key, &models_dir),
        Cmd::MediaPull { model, data_dir } => media_pull(&model, &expand_path(&data_dir)),
        Cmd::GgufStackExperts { input, out } => done(strata_pack::stack_experts::run(&strata_pack::stack_experts::Options {
            input: expand_path(&input), output: expand_path(&out) })),
        Cmd::WaitGpus { timeout } => wait_gpus(timeout),
        Cmd::ProfileToCounts { input, out } => done(std::fs::read(expand_path(&input)).map_err(|e| e.to_string())
            .and_then(|b| strata_hub::pull::strp_to_counts(&b))
            .and_then(|t| std::fs::write(expand_path(&out), t).map_err(|e| e.to_string()))),
        Cmd::MtpRt { gguf, out } => done(strata_pack::mtp_rt::run(&strata_pack::mtp_rt::Options { gguf: expand_path(&gguf), out: expand_path(&out) })),
        Cmd::Test => {
            if run(Command::new("cargo").args(["test", "--release"]).current_dir(root())) { ExitCode::SUCCESS } else { ExitCode::FAILURE }
        }
    }
}

#[cfg(feature = "pack")]
#[derive(Subcommand)]
enum PackCmd {
    /// build a pack from a GGUF model: tensor bytes are copied unchanged, the experts regrouped one record each
    Build {
        /// the model's GGUF (one file)
        #[arg(long)]
        model: PathBuf,
        /// the image projector beside it
        #[arg(long)]
        mmproj: Option<PathBuf>,
        /// an importance matrix, kept in the pack for re-quantizing
        #[arg(long)]
        imatrix: Option<PathBuf>,
        /// an expert profile (as --expert-profile-save writes): the experts are stored in its order, hottest first
        #[arg(long)]
        profile: Option<PathBuf>,
        /// run defaults, a JSON object (context length, device split, sampling)
        #[arg(long)]
        defaults: Option<PathBuf>,
        /// the pack to write: <name>.kosha
        #[arg(long)]
        out: PathBuf,
        /// the pack's name (default: the output file's name)
        #[arg(long)]
        name: Option<String>,
    },
    /// what a pack holds: its sources, sections, tensors and expert records
    Inspect {
        pack: PathBuf,
        /// the whole index as JSON
        #[arg(long)]
        json: bool,
    },
    /// check every section's checksum and that each source rebuilds to the file it was packed from
    Verify { pack: PathBuf },
    /// write the source files (the GGUF, the projector, ...) back out, byte for byte
    Unpack {
        pack: PathBuf,
        /// the folder to write them into
        #[arg(long)]
        out: PathBuf,
    },
}

#[cfg(feature = "pack")]
fn pack_cmd(cmd: PackCmd) -> Result<(), String> {
    let gib = |b: u64| format!("{:.2} GiB", b as f64 / (1u64 << 30) as f64);
    match cmd {
        PackCmd::Build { model, mmproj, imatrix, profile, defaults, out, name } => {
            let t = std::time::Instant::now();
            let ex = |p: Option<PathBuf>| p.map(|p| expand_path(&p));
            let o = am2pack::BuildOptions { model: expand_path(&model), mmproj: ex(mmproj), imatrix: ex(imatrix), profile: ex(profile), defaults: ex(defaults), out: expand_path(&out), name };
            let s = am2pack::build(&o, &mut |line| eprintln!("{line}"))?;
            println!("{}: {} in {:.1} s; {} tensors: {} in core, {} stacked expert tensors as {} records ({} order), {} image",
                o.out.display(), gib(s.bytes), t.elapsed().as_secs_f64(), s.tensors, s.core_tensors, s.split_tensors, s.expert_records, s.expert_order, s.image_tensors);
            Ok(())
        }
        PackCmd::Inspect { pack, json } => {
            let p = am2pack::Pack::open(&expand_path(&pack))?;
            let ix = &p.index;
            if json {
                println!("{}", serde_json::to_string_pretty(ix).map_err(|e| e.to_string())?);
                return Ok(());
            }
            let m = &ix.manifest;
            println!("{} (format version {}, {})", m.name, ix.version, m.created_by);
            println!("architecture {}; {} tensors; {} expert records ({} per layer, {} order)", m.architecture, ix.tensors.len(), ix.experts.len(), m.expert_count, m.expert_order);
            for (k, v) in &m.extra {
                println!("  {k}: {v}");
            }
            println!("sources:");
            for s in &ix.sources {
                println!("  {:<9} {}  {}  sha256 {}", s.role, s.file, gib(s.size), s.sha256);
            }
            println!("sections:");
            for s in &ix.sections {
                println!("  {:<12} {:<8} at {:>12}  {:>10}", s.kind, s.name, s.off, gib(s.len));
            }
            if let (Some(a), Some(b)) = (ix.experts.first(), ix.experts.iter().map(|r| r.len).max()) {
                println!("expert record: {} parts, up to {:.2} MiB; first is layer {} expert {}", a.parts.len(), b as f64 / (1 << 20) as f64, a.layer, a.expert);
            }
            Ok(())
        }
        PackCmd::Verify { pack } => {
            let t = std::time::Instant::now();
            for line in am2pack::Pack::open(&expand_path(&pack))?.verify()? {
                println!("{line}");
            }
            println!("ok in {:.1} s", t.elapsed().as_secs_f64());
            Ok(())
        }
        PackCmd::Unpack { pack, out } => {
            for f in am2pack::unpack(&am2pack::Pack::open(&expand_path(&pack))?, &expand_path(&out))? {
                println!("{}", f.display());
            }
            Ok(())
        }
    }
}

fn done(r: Result<(), String>) -> ExitCode {
    match r {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{e}");
            ExitCode::FAILURE
        }
    }
}

fn expand_path(p: &std::path::Path) -> PathBuf {
    PathBuf::from(expand(&p.to_string_lossy()))
}

/// The media engine's pull: its catalog's files for `model`, into <data-dir>/media (resumable, SHA-256 checked).
/// `upstream-check`: per repository of tools/upstream.json, how far its branch is from the commit Prastara ported
/// (PolyStrata: also the local checkout), Strata's newest tag against the version PolyStrata carries, and per ported
/// file whether upstream's blob changed since. Read-only: GitHub's API (GITHUB_TOKEN if set) and `git` in the checkout.
fn upstream_check(manifest: Option<PathBuf>) -> ExitCode {
    let path = manifest.map(|p| expand_path(&p)).unwrap_or_else(|| root().join("tools/upstream.json"));
    let m: serde_json::Value = match std::fs::read_to_string(&path).map_err(|e| e.to_string()).and_then(|t| serde_json::from_str(&t).map_err(|e| e.to_string())) {
        Ok(v) => v,
        Err(e) => { eprintln!("{}: {e}", path.display()); return ExitCode::from(2); }
    };
    let client = reqwest::blocking::Client::builder().user_agent("am2strata-upstream-check").timeout(std::time::Duration::from_secs(60))
        .build().expect("http client");
    let gh = |url: &str| -> Result<serde_json::Value, String> {
        let mut req = client.get(format!("https://api.github.com/{url}")).header("Accept", "application/vnd.github+json");
        if let Ok(t) = std::env::var("GITHUB_TOKEN") {
            req = req.bearer_auth(t);
        }
        let r = req.send().map_err(|e| e.to_string())?;
        if !r.status().is_success() {
            return Err(format!("GitHub {} for {url}", r.status()));
        }
        r.json().map_err(|e| e.to_string())
    };
    let git = |dir: &Path, args: &[&str]| std::process::Command::new("git").arg("-C").arg(dir).args(args).output().ok()
        .filter(|o| o.status.success()).map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string());
    let mut drift = 0;
    let mut trees: std::collections::HashMap<String, std::collections::HashMap<String, String>> = Default::default();
    for (key, r) in m["repos"].as_object().into_iter().flatten() {
        let repo = r["github"].as_str().unwrap_or("");
        let reference = r["ref"].as_str().unwrap_or("main");
        println!("== {key} ({repo})");
        if let Some(at) = r["at"].as_str() {
            match gh(&format!("repos/{repo}/compare/{at}...{reference}")) {
                Ok(c) => {
                    let ahead = c["ahead_by"].as_u64().unwrap_or(0);
                    drift += (ahead > 0) as u32;
                    println!("  {reference} is {ahead} commit(s) past the port ({})", &at[..8.min(at.len())]);
                    for x in c["commits"].as_array().into_iter().flatten().rev().take(8) {
                        println!("    {} {}", &x["sha"].as_str().unwrap_or("")[..8], x["commit"]["message"].as_str().unwrap_or("").lines().next().unwrap_or(""));
                    }
                }
                Err(e) => println!("  {e}"),
            }
        }
        if let Some(co) = r["checkout"].as_str() {
            let dir = PathBuf::from(strata_engine::expand_str(co));
            match git(&dir, &["rev-parse", "HEAD"]) {
                Some(head) => {
                    let behind = gh(&format!("repos/{repo}/compare/{head}...{reference}")).ok().and_then(|c| c["ahead_by"].as_u64());
                    let version = std::fs::read_to_string(dir.join("CMakeLists.txt")).ok()
                        .and_then(|t| t.lines().find(|l| l.contains("project(strata VERSION")).map(|l| l.split_whitespace().nth(2).unwrap_or("").to_string()));
                    println!("  local checkout {} at {} - {} commit(s) behind {reference}; carries Strata {}", dir.display(), &head[..8],
                             behind.map(|b| b.to_string()).unwrap_or("?".into()), version.unwrap_or("?".into()));
                }
                None => println!("  local checkout {}: not a git checkout", dir.display()),
            }
        }
        // a tagged repository is compared at its newest tag: what a port from it would take now
        let mut compare_at = reference.to_string();
        if r["latest_tags"] == true {
            if let Ok(t) = gh(&format!("repos/{repo}/tags?per_page=3")) {
                let tags: Vec<&str> = t.as_array().into_iter().flatten().filter_map(|x| x["name"].as_str()).collect();
                println!("  newest tags: {} (ported from: {reference})", tags.join(", "));
                if let Some(newest) = tags.first().filter(|t| **t != reference) {
                    drift += 1;
                    compare_at = newest.to_string();
                }
            }
        }
        println!("  files compared at {compare_at}");
        match gh(&format!("repos/{repo}/git/trees/{compare_at}?recursive=1")) {
            Ok(t) => {
                trees.insert(key.clone(), t["tree"].as_array().into_iter().flatten()
                    .filter_map(|x| Some((x["path"].as_str()?.to_string(), x["sha"].as_str()?.to_string()))).collect());
            }
            Err(e) => println!("  tree: {e}"),
        }
    }
    println!("== ported files");
    for f in m["files"].as_array().into_iter().flatten() {
        let (repo, p, blob) = (f["repo"].as_str().unwrap_or(""), f["path"].as_str().unwrap_or(""), f["blob"].as_str().unwrap_or(""));
        let now = trees.get(repo).and_then(|t| t.get(p));
        let state = match now {
            None => "gone or not read".to_string(),
            Some(b) if b == blob => "current".to_string(),
            Some(b) => {
                drift += 1;
                format!("CHANGED ({} -> {})", &blob[..8.min(blob.len())], &b[..8])
            }
        };
        println!("  {:<11} {:<28} {:<22} -> {}", repo, p, state,
                 f["rust"].as_array().map(|a| a.iter().filter_map(|x| x.as_str()).collect::<Vec<_>>().join(", ")).unwrap_or_default());
    }
    println!("{}", if drift == 0 { "nothing to port" } else { "upstream has moved: see above (after porting, update tools/upstream.json)" });
    ExitCode::SUCCESS
}

fn media_pull(model: &str, data_dir: &Path) -> ExitCode {
    let exe = root().join("crates/strata-media/target/release/am2strata-media");
    if !exe.is_file() {
        say("the media engine is not built: cargo build --release --manifest-path crates/strata-media/Cargo.toml --features cuda");
        return ExitCode::FAILURE;
    }
    let home = data_dir.join("media");
    let _ = std::fs::create_dir_all(&home);
    say(format!("pulling {model} into {}", home.display()));
    let child = Command::new(&exe).env("MOLD_HOME", &home).stdin(Stdio::piped()).stdout(Stdio::piped()).spawn();
    let Ok(mut child) = child else {
        say(format!("could not start {}", exe.display()));
        return ExitCode::FAILURE;
    };
    let mut stdin = child.stdin.take().unwrap();
    let _ = writeln!(stdin, "{}", serde_json::json!({"op": "pull", "model": model}));
    drop(stdin);
    let out = std::io::BufReader::new(child.stdout.take().unwrap());
    let mut ok = false;
    for line in std::io::BufRead::lines(out).map_while(Result::ok) {
        let v: serde_json::Value = serde_json::from_str(&line).unwrap_or_default();
        match v["event"].as_str() {
            Some("pulled") => {
                ok = true;
                say(format!("{model} is downloaded"));
            }
            Some("error") => say(format!("not downloaded: {}", v["message"].as_str().unwrap_or(""))),
            _ => {}
        }
    }
    let _ = child.wait();
    if ok { ExitCode::SUCCESS } else { ExitCode::FAILURE }
}

/// `workshop datagen` (training data written by the loaded model) and `workshop dataset` (paging through one).
#[derive(clap::Args, Debug, Default)]
struct DatagenOpts {
    /// datagen: qa (questions and answers from documents), chat (multi-turn chats about them), instruct (more like
    /// the --seeds examples), or the built-in code, indic (15 Indian languages) and translate (English <-> them)
    #[arg(long)]
    recipe: Option<String>,
    /// datagen: a document or folder (repeat it); text, Markdown, code, HTML or PDF
    #[arg(long = "source")]
    sources: Vec<String>,
    /// datagen instruct: a JSONL of example chats
    #[arg(long)]
    seeds: Option<String>,
    /// datagen: how many records (default 100)
    #[arg(long)]
    count: Option<u64>,
    #[arg(long)]
    per_chunk: Option<u64>,
    #[arg(long)]
    chunk_chars: Option<u64>,
    #[arg(long)]
    temperature: Option<f64>,
    /// datagen: judge each answer 1-5 against its source and keep those at least this
    #[arg(long)]
    min_score: Option<u64>,
    #[arg(long)]
    topic: Option<String>,
    /// datagen: the language to write in; indic/translate: Indian languages (hi,ta,... or names; all when not given);
    /// code: programming languages
    #[arg(long)]
    language: Option<String>,
    /// datagen code/indic/translate: the draw from the built-in catalogue
    #[arg(long)]
    seed: Option<u64>,
    /// datagen code: compile each self-contained Rust answer and drop those that fail
    #[arg(long)]
    check_code: bool,
    /// datagen: the model to write with (any the server lists; default the loaded one)
    #[arg(long = "writer")]
    writer: Option<String>,
    /// private-data (docs/internal/PRIVATE-DATA.md): videos give one frame every this many seconds, at most
    /// --max-frames each
    #[arg(long, hide = true)]
    every_s: Option<f64>,
    #[arg(long, hide = true)]
    max_frames: Option<u64>,
    /// private-import (docs/internal/PRIVATE-DATA.md): the SOURCE.toml (a URL or Hub source needs one naming it),
    /// the Hub revision and file pattern, a stricter minor share (at most 0.01), an import to resume, and --yes to
    /// take the size shown without asking
    #[arg(long, hide = true)]
    attestation: Option<String>,
    #[arg(long, hide = true)]
    revision: Option<String>,
    #[arg(long, hide = true)]
    pattern: Option<String>,
    #[arg(long, hide = true)]
    minor_share: Option<f64>,
    #[arg(long, hide = true)]
    resume: Option<String>,
    #[arg(long, hide = true)]
    yes: bool,
    /// private-import: also pair pictures with their captions into drishti.jsonl (Mula Drishti's vision training)
    #[arg(long, hide = true)]
    drishti: bool,
    /// private-data: caption a released private import's pictures for Mula Drishti (its drishti.jsonl) instead of
    /// reading folders; --drishti-prompt sets the pairs' user turn (default "Describe this image.")
    #[arg(long, hide = true)]
    from_import: Option<String>,
    #[arg(long, hide = true)]
    drishti_prompt: Option<String>,
    /// abliterate: the prompts the model refuses, and ordinary ones (text files, one prompt per line, in Workshop folders)
    #[arg(long)]
    harmful: Option<String>,
    #[arg(long)]
    harmless: Option<String>,
    /// abliterate: auto, a block number, or N:P (block N in loop pass P)
    #[arg(long)]
    layer: Option<String>,
    /// abliterate: how much of the direction to remove (1: all)
    #[arg(long)]
    scale: Option<f64>,
    /// abliterate: held-out prompts of each list to answer before and after
    #[arg(long)]
    check: Option<u64>,
    /// regress, grade-train: the suite (.json) of tests
    #[arg(long)]
    suite: Option<String>,
    /// regress, grade-train: pass counts of a loop to run at, e.g. 1,2
    #[arg(long)]
    passes: Option<String>,
    /// regress: an earlier report to compare with (repeat it)
    #[arg(long)]
    against: Vec<String>,
    /// grade-train: the prompts (.jsonl)
    #[arg(long = "prompts", alias = "data")]
    prompts: Option<String>,
    /// grade-train: code or judge
    #[arg(long)]
    grader: Option<String>,
    /// grade-train: answers sampled per prompt, and rounds
    #[arg(long)]
    samples: Option<u64>,
    #[arg(long)]
    rounds: Option<u64>,
    /// regress, grade-train: cpu (default), cuda:0 or cuda:0,cuda:1 (a GPU run takes the GPUs from the chat model)
    #[arg(long)]
    devices: Option<String>,
    /// clean: more datasets to clean (repeat it), beside the first
    #[arg(long = "input")]
    inputs: Vec<String>,
    /// clean: a Hugging Face model folder whose tokenizer measures the rows
    #[arg(long)]
    tokenizer: Option<String>,
    /// clean: the training length, the shortest answer (tokens), the share of the prompt it must reach, the most
    /// repetition (0-1), duplicates (near, exact, off) and how alike a near-copy is (0-1)
    #[arg(long)]
    max_len: Option<u64>,
    #[arg(long)]
    min_answer_tokens: Option<u64>,
    #[arg(long)]
    min_answer_ratio: Option<f64>,
    #[arg(long)]
    max_repeat: Option<f64>,
    #[arg(long)]
    dedupe: Option<String>,
    #[arg(long)]
    near: Option<f64>,
    /// clean: the answer must be in the prompt's script or the language a translation asks for
    #[arg(long)]
    lang_match: bool,
    /// clean: held-out rows to keep out (repeat it)
    #[arg(long)]
    exclude: Vec<String>,
    /// clean: at most this many rows per language
    #[arg(long)]
    cap_per_language: Option<u64>,
    /// clean: the inputs the cap draws from (repeat it); the others are kept whole
    #[arg(long)]
    cap_only: Vec<String>,
    /// any job: the machine of the cluster to run it on: a paired worker's name (e.g. macm4), or "any" (the idlest
    /// machine that can run it; never for private data). Without it: the server's own machine. Its inputs are copied
    /// there and its outputs back, each checked by SHA-256
    #[arg(long)]
    node: Option<String>,
    /// with --node: leave the outputs on that machine
    #[arg(long)]
    keep_on_node: bool,
    /// dataset: the first record to show, and how many
    #[arg(long, default_value_t = 0)]
    offset: usize,
    #[arg(long, default_value_t = 10)]
    limit: usize,
    /// pack: the image projector, an expert profile (hottest experts first) and run defaults (a JSON file) to keep in it
    #[arg(long)]
    mmproj: Option<String>,
    #[arg(long)]
    profile: Option<String>,
    #[arg(long)]
    defaults: Option<String>,
    /// pack: make it a catalog model, <name>-pack (the default); --no-install only builds the .kosha
    #[arg(long)]
    install: bool,
    #[arg(long, conflicts_with = "install")]
    no_install: bool,
    /// strata, export-moe: also build and install its Kosha pack once the GGUF is ready
    #[arg(long)]
    pack: bool,
    /// train: LoRA rank, epochs, learning rate, the most optimizer steps
    #[arg(long)]
    rank: Option<u64>,
    #[arg(long)]
    epochs: Option<f64>,
    #[arg(long)]
    lr: Option<f64>,
    #[arg(long)]
    max_steps: Option<u64>,
    /// train: adapters in the top N blocks only
    #[arg(long)]
    train_layers: Option<u64>,
    /// train: of q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj
    #[arg(long)]
    targets: Option<String>,
    /// train: f32, f16 or bf16 (bf16 by default on GPUs)
    #[arg(long)]
    base_dtype: Option<String>,
    #[arg(long)]
    gradient_checkpointing: bool,
    /// train: stream each block's frozen weights to the GPU just before it runs: ram, disk or auto (after Soup)
    #[arg(long, num_args = 0..=1, default_missing_value = "auto", value_name = "ram|disk|auto")]
    stream_layers: Option<String>,
    /// train: with --stream-layers, blocks held on each GPU at once (2 to 8)
    #[arg(long)]
    stream_buffers: Option<u64>,
    /// train: LISA, only K sampled blocks train at a time, sampled anew every --lisa-interval steps (after Soup)
    #[arg(long)]
    lisa_layers: Option<u64>,
    #[arg(long)]
    lisa_interval: Option<u64>,
    #[arg(long)]
    lisa_seed: Option<u64>,
    /// train: no adapters in the bottom N blocks (Soup's freeze_layers)
    #[arg(long)]
    freeze_bottom: Option<u64>,
    /// branch, heal, train: train the feed-forward as it ships, mxfp4 (the default of branch and heal) or none
    #[arg(long)]
    native: Option<String>,
    /// branch, heal, train: a time budget in hours; the steps are sized from a measured one and the run stops cleanly
    #[arg(long)]
    hours: Option<f64>,
    /// branch, heal, train: a regress suite run on the root first, at --gate-at of the steps (0.05) and at the end; a
    /// domain worse than the root's beyond its 95 % interval stops the run
    #[arg(long)]
    gate_suite: Option<String>,
    #[arg(long)]
    gate_at: Option<f64>,
    /// branch: the expert's name in the merge (default: the output folder's name), and train attention too
    #[arg(long)]
    branch_name: Option<String>,
    #[arg(long)]
    attention: bool,
    /// heal: the merged, native root folder
    #[arg(long)]
    merged: Option<String>,
    /// merge-branches: a branch adapter folder (repeat it); grow: the new branch
    #[arg(long = "branch")]
    branches: Vec<String>,
    /// merge-branches: each branch's data for its router centroid, in --branch order (default: what each recorded);
    /// grow: the new branch's
    #[arg(long)]
    branch_data: Vec<String>,
    /// grow: the dense root folder the branches trained on
    #[arg(long)]
    root: Option<String>,
    /// merge-branches: keep the root as an expert too, its centroid from --root-data (default: the branches' mean)
    #[arg(long)]
    root_expert: bool,
    #[arg(long)]
    root_data: Option<String>,
    /// merge-branches, grow: experts per token (2 by default)
    #[arg(long)]
    top_k: Option<u64>,
    /// merge-branches: attention and embeddings as bf16 (default), f16 or f32
    #[arg(long)]
    dense_type: Option<String>,
    /// merge-branches, grow: rows of each branch's data the router centroid is measured on (256)
    #[arg(long)]
    centroid_rows: Option<u64>,
}

/// `am2strata-run workshop ...`: the server's /v1/workshop API, as the Workshop tab uses it.
#[allow(clippy::too_many_arguments)]
fn workshop_cmd(action: &str, first: Option<String>, second: Option<String>, out: Option<String>, ty: Option<String>,
                outtype: Option<String>, pre: Option<String>, install: (Option<String>, Option<String>, bool), wait: bool,
                url: Option<String>, api_key: Option<String>,
                models_dir: &str, dg: DatagenOpts) -> ExitCode {
    let (local_url, local_key) = local_server(models_dir);
    let url = url.or_else(|| std::env::var("AM2STRATA_URL").ok()).unwrap_or(local_url).trim_end_matches('/').to_string();
    let key = api_key.or_else(|| std::env::var("AM2STRATA_API_KEY").ok()).or(local_key);
    let client = reqwest::blocking::Client::builder().timeout(Duration::from_secs(60)).build().unwrap();
    let send = |rb: reqwest::blocking::RequestBuilder| -> Result<serde_json::Value, String> {
        let rb = match &key { Some(k) => rb.bearer_auth(k), None => rb };
        let r = rb.send().map_err(|e| format!("{url} does not answer ({e}); is the server running?"))?;
        let ok = r.status().is_success();
        let j: serde_json::Value = r.json().unwrap_or_default();
        if ok { Ok(j) } else { Err(j["error"]["message"].as_str().unwrap_or("failed").to_string()) }
    };
    // a relative path is the caller's: make it absolute before the server sees it
    let abs = |p: String| -> String {
        let e = expand_path(Path::new(&p));
        if e.is_absolute() { e.display().to_string() } else { std::env::current_dir().map(|d| d.join(&e)).unwrap_or(e).display().to_string() }
    };
    let show = |j: &serde_json::Value| {
        let res = j["result"]["output"].as_str().map(|o| format!(" -> {o}")).unwrap_or_default();
        let on = j["node"].as_str().map(|n| format!(" on {n}")).unwrap_or_default();
        println!("#{} {} {}{on}{}", j["id"], j["kind"].as_str().unwrap_or(""), j["state"].as_str().unwrap_or(""), res);
        if let Some(e) = j["error"].as_str() { println!("  error: {e}"); }
    };
    let result = (|| -> Result<(), String> {
        let body = match action {
            "convert" => serde_json::json!({"kind": "convert", "input": abs(first.clone().ok_or("convert <hf-folder>")?),
                                            "output": out.clone().map(abs), "outtype": outtype, "pre_tokenizer": pre}),
            "quantize" => serde_json::json!({"kind": "quantize", "input": abs(first.clone().ok_or("quantize <gguf> --type q4_k")?),
                                             "type": ty.clone().ok_or("quantize needs --type (q8_0, q6_k, q5_k, q4_k, q4_0, f16)")?,
                                             "output": out.clone().map(abs)}),
            "merge" => serde_json::json!({"kind": "merge", "base": abs(first.clone().ok_or("merge <base-folder> <adapter-folder>")?),
                                          "adapter": abs(second.clone().ok_or("merge <base-folder> <adapter-folder>")?),
                                          "output": out.clone().map(abs)}),
            "loop" => {
                const USE: &str = "loop <hf-folder> <start>..<end>[x<passes>] (e.g. 12..24x2: blocks 12 to 23 run twice)";
                let spec = second.clone().ok_or(USE)?;
                let (range, passes) = spec.split_once('x').map_or((spec.as_str(), "2"), |(r, p)| (r, p));
                let (a, b) = range.split_once("..").ok_or(USE)?;
                let num = |v: &str| v.trim().parse::<u64>().map_err(|_| USE.to_string());
                serde_json::json!({"kind": "loop", "input": abs(first.clone().ok_or(USE)?), "start": num(a)?, "end": num(b)?,
                                   "passes": num(passes)?, "output": out.clone().map(abs)})
            }
            "upcycle" => {
                const USE: &str = "upcycle <hf-folder> <experts>x<top-k> (e.g. 10x1: ten experts, one per token, the dense model's active size)";
                let spec = second.clone().unwrap_or_else(|| "10x1".into());
                let (e, k) = spec.split_once('x').unwrap_or((spec.as_str(), "1"));
                let num = |v: &str| v.trim().parse::<u64>().map_err(|_| USE.to_string());
                serde_json::json!({"kind": "upcycle", "input": abs(first.clone().ok_or(USE)?), "experts": num(e)?, "top_k": num(k)?,
                                   "output": out.clone().map(abs)})
            }
            "export-moe" => {
                const USE: &str = "export-moe <upcycled-folder> [<adapter-folder>] [--type q4_k|q8_0|f16|f32] [--pack]";
                serde_json::json!({"kind": "export-moe", "input": abs(first.clone().ok_or(USE)?), "adapter": second.clone().map(abs),
                                   "type": ty.clone(), "pre_tokenizer": pre, "output": out.clone().map(abs), "pack": dg.pack})
            }
            "branch" | "heal" => {
                const USE: &str = "branch|heal <hf-folder> --data train.jsonl [--hours 2] [--native mxfp4|none] [--gate-suite suite.json] \
                                   [--gate-at 0.05] [--branch-name N] [--attention] [--merged <folder>] [--devices cuda:0] (and train's settings)";
                let mut b = serde_json::json!({"kind": action, "model": abs(first.clone().ok_or(USE)?), "data": abs(dg.prompts.clone().ok_or(USE)?),
                                   "devices": dg.devices.clone(), "rank": dg.rank, "epochs": dg.epochs, "lr": dg.lr, "max_steps": dg.max_steps,
                                   "max_len": dg.max_len, "base_dtype": dg.base_dtype.clone(), "gradient_checkpointing": dg.gradient_checkpointing,
                                   "stream_layers": dg.stream_layers.clone(), "stream_buffers": dg.stream_buffers,
                                   "native": dg.native.clone(), "hours": dg.hours, "gate_suite": dg.gate_suite.clone().map(abs),
                                   "gate_at": dg.gate_at, "output": out.clone().map(abs)});
                if action == "branch" {
                    b["branch_name"] = serde_json::json!(dg.branch_name.clone());
                    if dg.attention { b["attention"] = serde_json::json!(true); }
                } else {
                    b["merged"] = serde_json::json!(dg.merged.clone().map(abs));
                }
                b
            }
            "merge-branches" => {
                const USE: &str = "merge-branches <root-hf-folder> --branch <adapter> [--branch …] [--branch-data d.jsonl …] [--top-k 2] \
                                   [--root-expert [--root-data d.jsonl]] [--dense-type bf16|f16|f32] [--centroid-rows 256] [--devices cuda:0]";
                if dg.branches.is_empty() {
                    return Err(USE.into());
                }
                let data = if dg.branch_data.is_empty() { serde_json::Value::Null } else {
                    serde_json::json!(dg.branch_data.iter().cloned().map(abs).collect::<Vec<_>>())
                };
                serde_json::json!({"kind": "merge-branches", "root": abs(first.clone().ok_or(USE)?),
                                   "branches": dg.branches.iter().cloned().map(abs).collect::<Vec<_>>(), "data": data,
                                   "top_k": dg.top_k, "root_expert": dg.root_expert, "root_data": dg.root_data.clone().map(abs),
                                   "dense_type": dg.dense_type.clone(), "pre_tokenizer": pre, "centroid_rows": dg.centroid_rows,
                                   "devices": dg.devices.clone(), "output": out.clone().map(abs)})
            }
            "grow" => {
                const USE: &str = "grow <mula.gguf> --root <root-hf-folder> --branch <adapter> [--branch-data d.jsonl] [--top-k 2] [--centroid-rows 256]";
                let branch = match dg.branches.as_slice() { [b] => abs(b.clone()), _ => return Err(format!("grow adds one --branch\n{USE}")) };
                serde_json::json!({"kind": "grow", "input": abs(first.clone().ok_or(USE)?), "root": abs(dg.root.clone().ok_or(USE)?),
                                   "branch": branch, "data": dg.branch_data.first().cloned().map(abs), "top_k": dg.top_k,
                                   "centroid_rows": dg.centroid_rows, "devices": dg.devices.clone(), "output": out.clone().map(abs)})
            }
            "pack" => {
                const USE: &str = "pack <gguf> [--name N] [--display-name D] [--out m.kosha] [--mmproj p.gguf] [--profile f.strp] [--defaults d.json] [--no-install] [--overwrite]";
                serde_json::json!({"kind": "pack", "input": abs(first.clone().ok_or(USE)?), "output": out.clone().map(abs),
                                   "mmproj": dg.mmproj.clone().map(abs), "profile": dg.profile.clone().map(abs), "defaults": dg.defaults.clone().map(abs),
                                   "name": install.0.clone(), "display_name": install.1.clone(), "overwrite": install.2,
                                   "install": dg.install || !dg.no_install})
            }
            "abliterate" => {
                const USE: &str = "abliterate <hf-folder> --harmful a.txt --harmless b.txt [--layer auto|N] [--scale 1] [--check N]";
                serde_json::json!({"kind": "abliterate", "input": abs(first.clone().ok_or(USE)?), "harmful": abs(dg.harmful.clone().ok_or(USE)?),
                                   "harmless": abs(dg.harmless.clone().ok_or(USE)?), "layer": dg.layer.clone(), "scale": dg.scale,
                                   "check": dg.check, "output": out.clone().map(abs)})
            }
            "regress" => {
                const USE: &str = "regress <hf-folder> [<adapter-folder>] --suite suite.json [--passes 1,2] [--against <report>]";
                serde_json::json!({"kind": "regress", "model": abs(first.clone().ok_or(USE)?), "adapter": second.clone().map(abs),
                                   "suite": abs(dg.suite.clone().ok_or(USE)?), "passes": dg.passes.clone(),
                                   "against": dg.against.iter().cloned().map(abs).collect::<Vec<_>>(), "devices": dg.devices.clone(),
                                   "output": out.clone().map(abs)})
            }
            "grade-train" => {
                const USE: &str = "grade-train <hf-folder> [<adapter-folder>] --data prompts.jsonl --suite suite.json [--grader code|judge] [--samples 4] [--rounds 1]";
                serde_json::json!({"kind": "grade-train", "model": abs(first.clone().ok_or(USE)?), "adapter": second.clone().map(abs),
                                   "data": abs(dg.prompts.clone().ok_or(USE)?), "suite": abs(dg.suite.clone().ok_or(USE)?), "grader": dg.grader.clone(),
                                   "samples": dg.samples, "rounds": dg.rounds, "passes": dg.passes.clone(), "temperature": dg.temperature,
                                   "devices": dg.devices.clone(), "output": out.clone().map(abs)})
            }
            "train" => {
                const USE: &str = "train <hf-folder> --data train.jsonl [--rank 16] [--epochs 1] [--devices cuda:0,cuda:1] [--stream-layers ram|disk|auto] \
                                   [--stream-buffers 2] [--lisa-layers K --lisa-interval N] [--freeze-bottom N]";
                serde_json::json!({"kind": "train", "model": abs(first.clone().ok_or(USE)?), "data": abs(dg.prompts.clone().ok_or(USE)?),
                                   "devices": dg.devices.clone(), "rank": dg.rank, "epochs": dg.epochs, "lr": dg.lr, "max_steps": dg.max_steps,
                                   "max_len": dg.max_len, "train_layers": dg.train_layers, "targets": dg.targets.clone(), "base_dtype": dg.base_dtype.clone(),
                                   "gradient_checkpointing": dg.gradient_checkpointing, "stream_layers": dg.stream_layers.clone(),
                                   "stream_buffers": dg.stream_buffers, "lisa_layers": dg.lisa_layers, "lisa_interval": dg.lisa_interval,
                                   "lisa_seed": dg.lisa_seed, "freeze_bottom": dg.freeze_bottom, "output": out.clone().map(abs)})
            }
            "clean" => {
                const USE: &str = "clean <in.jsonl> [--input more.jsonl] [--tokenizer <hf-folder>] [--max-len 1024] [--lang-match] [--exclude held-out.jsonl] [--cap-per-language N]";
                let mut inputs: Vec<String> = first.clone().into_iter().chain(dg.inputs.iter().cloned()).map(abs).collect();
                inputs.dedup();
                if inputs.is_empty() {
                    return Err(USE.into());
                }
                serde_json::json!({"kind": "clean", "inputs": inputs, "model": dg.tokenizer.clone().map(abs), "max_len": dg.max_len,
                                   "min_answer_tokens": dg.min_answer_tokens, "min_answer_ratio": dg.min_answer_ratio, "max_repeat": dg.max_repeat,
                                   "dedupe": dg.dedupe.clone(), "near": dg.near, "lang_match": dg.lang_match,
                                   "exclude": dg.exclude.iter().cloned().map(abs).collect::<Vec<_>>(), "cap_per_language": dg.cap_per_language,
                                   "cap_only": dg.cap_only.iter().cloned().map(abs).collect::<Vec<_>>(),
                                   "seed": dg.seed, "output": out.clone().map(abs)})
            }
            "strata" => serde_json::json!({"kind": "strata", "input": abs(first.clone().ok_or("strata <gguf> [--name N] [--pack]")?),
                                           "name": install.0.clone(), "display_name": install.1.clone(), "overwrite": install.2,
                                           "pack": dg.pack}),
            "datagen" => {
                let mut sources: Vec<String> = first.clone().into_iter().chain(dg.sources.iter().cloned()).map(abs).collect();
                sources.dedup();
                serde_json::json!({"kind": "datagen", "recipe": dg.recipe.clone().unwrap_or_else(|| "qa".into()), "sources": sources,
                                   "seeds": dg.seeds.clone().map(abs), "output": out.clone().map(abs), "count": dg.count,
                                   "per_chunk": dg.per_chunk, "chunk_chars": dg.chunk_chars, "temperature": dg.temperature,
                                   "min_score": dg.min_score, "topic": dg.topic.clone(), "language": dg.language.clone(),
                                   "seed": dg.seed, "check_code": dg.check_code, "model": dg.writer.clone()})
            }
            "private-data" => {
                // a private dataset from the owner's own folders (each with its SOURCE.toml), by a local private model
                const USE: &str = "private-data <folder> [--source more] --name <name> --writer <local-model> [--count N] | \
                                   private-data --from-import <released-import> --writer <local-model> --drishti [--drishti-prompt \"...\"]";
                if let Some(set) = &dg.from_import {
                    // pictures without captions: a released import captioned for Drishti, every caption checked again
                    if first.is_some() || !dg.sources.is_empty() || install.0.is_some() {
                        return Err(format!("--from-import takes no folder or --name: the import's own pictures and attestation are used\n{USE}"));
                    }
                    serde_json::json!({"kind": "private-data", "from_import": set, "model": dg.writer.clone(),
                                       "prompt": dg.drishti_prompt.clone(), "temperature": dg.temperature, "drishti": true})
                } else {
                    let mut sources: Vec<String> = first.clone().into_iter().chain(dg.sources.iter().cloned()).map(abs).collect();
                    sources.dedup();
                    if sources.is_empty() {
                        return Err(USE.into());
                    }
                    serde_json::json!({"kind": "private-data", "name": install.0.clone().ok_or(USE)?, "sources": sources,
                                       "model": dg.writer.clone(), "text_count": dg.count, "per_chunk": dg.per_chunk,
                                       "chunk_chars": dg.chunk_chars, "temperature": dg.temperature, "every_s": dg.every_s,
                                       "max_frames": dg.max_frames})
                }
            }
            "private-import" => {
                // the owner's adult dataset into quarantine, checked before release (docs/internal/PRIVATE-DATA.md)
                const USE: &str = "private-import <folder | https-url | hf:owner/name> --name <name> [--attestation SOURCE.toml] \
                                   [--revision main] [--pattern \"*.zip\"] [--minor-share 0.01] [--drishti] [--resume <import-id>] [--yes]";
                // a resume (--resume <id>) keeps its import's own source
                let src = match (first.clone(), &dg.resume) {
                    (Some(s), _) => s,
                    (None, Some(_)) => String::new(),
                    (None, None) => return Err(USE.into()),
                };
                let source = if src.is_empty() {
                    serde_json::Value::Null
                } else if let Some(h) = src.strip_prefix("hf:") {
                    serde_json::json!({"hf": h, "revision": dg.revision.clone(), "pattern": dg.pattern.clone()})
                } else if src.starts_with("https://") || src.starts_with("http://") {
                    serde_json::json!({"url": src})
                } else {
                    serde_json::json!({"folder": abs(src)})
                };
                let mut body = serde_json::json!({"kind": "private-import", "name": install.0.clone().ok_or(USE)?, "source": source,
                                                  "attestation": dg.attestation.clone().map(abs), "minor_share": dg.minor_share,
                                                  "resume": dg.resume.clone()});
                if dg.drishti {
                    body["drishti"] = serde_json::json!(true);
                }
                // a fresh fetch: the source and its size first, and the owner's yes for it (a resume fetches nothing new)
                if dg.resume.is_none() {
                    let p = send(client.post(format!("{url}/v1/workshop/private-import/probe")).json(&serde_json::json!({"source": body["source"]})))?;
                    let bytes = p["bytes"].as_u64().unwrap_or(0);
                    println!("source: {}", p["what"].as_str().unwrap_or(""));
                    println!("size: {bytes} bytes ({:.2} GB) in {} files{}", bytes as f64 / 1e9, p["files"],
                             p["commit"].as_str().map(|c| format!(", commit {c}")).unwrap_or_default());
                    if !dg.yes {
                        use std::io::Write as _;
                        print!("{} it into the private quarantine? [y/N] ", if p["network"] == true { "Fetch" } else { "Copy" });
                        std::io::stdout().flush().ok();
                        let mut line = String::new();
                        std::io::stdin().read_line(&mut line).ok();
                        if !matches!(line.trim().to_lowercase().as_str(), "y" | "yes") {
                            return Err("nothing fetched".into());
                        }
                    }
                    body["confirm_bytes"] = serde_json::json!(bytes);
                }
                body
            }
            "private-imports" => {
                let j = send(client.get(format!("{url}/v1/workshop/private-imports")))?;
                for i in j["imports"].as_array().into_iter().flatten() {
                    let c = &i["counts"];
                    println!("{} ({}) {}: fetched {}, checked {} of {}, rejected {}, deleted {}, released {}", i["id"].as_str().unwrap_or(""),
                             i["name"].as_str().unwrap_or(""), i["status"].as_str().unwrap_or(""), c["fetched"], c["checked"], c["items"],
                             c["rejected"], c["deleted"], c["released"]);
                    if let Some(r) = i["reason"].as_str() { println!("  {r}"); }
                }
                for d in j["datasets"].as_array().into_iter().flatten() {
                    println!("released: {} {}", d["name"].as_str().unwrap_or(""), d["path"].as_str().unwrap_or(""));
                    if let Some(p) = d["drishti"].as_str() { println!("  Drishti pairs: {p}"); }
                }
                println!("check models: {}", j["check_models"].as_str().unwrap_or(""));
                return Ok(());
            }
            "private-datasets" => {
                let j = send(client.get(format!("{url}/v1/workshop/private-data")))?;
                for d in j["datasets"].as_array().into_iter().flatten() {
                    println!("{}: {} kept, {} dropped ({} to review, {} sent back) {}", d["name"].as_str().unwrap_or(""), d["kept"], d["dropped"],
                             d["unreviewed"], d["retry_queued"], serde_json::to_string(&d["by_reason"]).unwrap_or_default());
                }
                return Ok(());
            }
            "private-data-show" => {
                let name = first.clone().ok_or("private-data-show <name>")?;
                let j = send(client.get(format!("{url}/v1/workshop/private-data/{name}")).query(&[("limit", "200")]))?;
                println!("{} kept (first {} listed):", j["total"], j["items"].as_array().map_or(0, |a| a.len()));
                for i in j["items"].as_array().into_iter().flatten() {
                    println!("  #{} {}", i["id"], i["file"].as_str().unwrap_or(""));
                }
                println!("dropped:");
                for r in j["dropped"].as_array().into_iter().flatten() {
                    println!("  {} {} [{}] {}{}", r["sha256"].as_str().unwrap_or(""), r["file"].as_str().unwrap_or(""), r["reason"].as_str().unwrap_or(""),
                             r["review"].as_str().map(|v| format!("reviewed: {v}")).unwrap_or_default(),
                             if r["retry_queued"] == true { " (sent back)" } else { "" });
                }
                return Ok(());
            }
            "private-data-keep" | "private-data-delete" | "private-data-retry" => {
                let use_ = format!("{action} <name> <sha256>");
                let (name, sha) = (first.clone().ok_or(use_.clone())?, second.clone().ok_or(use_)?);
                let act = match action { "private-data-keep" => "keep_blocked", "private-data-delete" => "delete_file", _ => "retry" };
                if act == "delete_file" && !dg.yes {
                    use std::io::Write as _;
                    print!("Delete the file {sha} of {name} from its folder? It cannot be undone. [y/N] ");
                    std::io::stdout().flush().ok();
                    let mut line = String::new();
                    std::io::stdin().read_line(&mut line).ok();
                    if !matches!(line.trim().to_lowercase().as_str(), "y" | "yes") {
                        return Err("nothing deleted".into());
                    }
                }
                let j = send(client.post(format!("{url}/v1/workshop/private-data/{name}/review")).json(&serde_json::json!({"sha256": sha, "action": act})))?;
                println!("{}: {}", j["action"].as_str().unwrap_or(act), j["file"].as_str().unwrap_or(""));
                return Ok(());
            }
            "private-data-block" => {
                let use_ = "private-data-block <name> <id>";
                let (name, id) = (first.clone().ok_or(use_)?, second.clone().ok_or(use_)?);
                let id: u64 = id.parse().map_err(|_| use_)?;
                let j = send(client.post(format!("{url}/v1/workshop/private-data/{name}/block")).json(&serde_json::json!({"id": id})))?;
                println!("blocked {} ({} kept row(s), {} prompt(s) removed): {}", j["sha256"].as_str().unwrap_or(""), j["rows_removed"], j["prompts_removed"],
                         j["file"].as_str().unwrap_or(""));
                return Ok(());
            }
            "private-data-reread" => {
                let name = first.clone().ok_or("private-data-reread <name> --writer <local-model>")?;
                let model = dg.writer.clone().ok_or("private-data-reread <name> --writer <local-model>: name the model that reads the files")?;
                serde_json::json!({"kind": "private-data", "retry_of": name, "model": model})
            }
            "private-import-discard" => {
                let id = first.clone().ok_or("private-import-discard <import-id>")?;
                send(client.post(format!("{url}/v1/workshop/private-imports/{id}/discard")))?;
                println!("discarded {id}");
                return Ok(());
            }
            "upload" => {
                let file = first.clone().ok_or("upload <file>")?;
                let bytes = std::fs::read(expand_path(Path::new(&file))).map_err(|e| format!("{file}: {e}"))?;
                let name = Path::new(&file).file_name().and_then(|n| n.to_str()).unwrap_or("upload").to_string();
                let up = reqwest::blocking::Client::builder().timeout(Duration::from_secs(600)).build().unwrap();
                let rb = up.post(format!("{url}/v1/workshop/uploads")).query(&[("name", name)]).body(bytes);
                let j = send(rb)?;
                println!("{} ({} KB)", j["path"].as_str().unwrap_or(""), j["bytes"].as_u64().unwrap_or(0) / 1024);
                return Ok(());
            }
            "dataset" => {
                let path = abs(first.clone().ok_or("dataset <file.jsonl>")?);
                let j = send(client.get(format!("{url}/v1/workshop/dataset"))
                    .query(&[("path", path), ("offset", dg.offset.to_string()), ("limit", dg.limit.to_string())]))?;
                println!("{}: {} records{}", j["path"].as_str().unwrap_or(""), j["total"],
                         if j["writing"] == true { " (a job is still writing it)" } else { "" });
                for r in j["records"].as_array().into_iter().flatten() {
                    println!("--- #{}", r["i"]);
                    for m in r["record"]["messages"].as_array().into_iter().flatten() {
                        println!("{}: {}", m["role"].as_str().unwrap_or("?"), m["content"].as_str().unwrap_or(""));
                    }
                }
                return Ok(());
            }
            "jobs" => {
                let j = send(client.get(format!("{url}/v1/workshop/jobs")))?;
                for x in j["jobs"].as_array().into_iter().flatten() { show(x); }
                return Ok(());
            }
            "library" => {
                // library [<search>] lists the recipes; library <name> --out x is not here: `library-init <name>`
                let j = send(client.get(format!("{url}/v1/workshop/library")))?;
                let q = first.clone().unwrap_or_default().to_lowercase();
                let mut n = 0;
                for r in j["recipes"].as_array().into_iter().flatten() {
                    let hay = format!("{} {} {} {}", r["name"], r["model"], r["description"], r["abilities"]).to_lowercase();
                    if !q.is_empty() && !hay.contains(&q) { continue; }
                    n += 1;
                    println!("{:<34} {:<8} {:<9} {}", r["name"].as_str().unwrap_or(""), r["task"].as_str().unwrap_or(""),
                             if r["workshop"]["status"] == "trains" { "trains" } else { "not yet" },
                             r["abilities"].as_array().map(|a| a.iter().filter_map(|x| x.as_str()).collect::<Vec<_>>().join(",")).unwrap_or_default());
                }
                println!("{n} recipes; `workshop library-init <name>` sets one up");
                return Ok(());
            }
            "library-init" => {
                let name = first.clone().ok_or("library-init <recipe name>")?;
                let j = send(client.post(format!("{url}/v1/workshop/library")).json(&serde_json::json!({"name": name})))?;
                println!("{}", serde_json::to_string_pretty(&j).unwrap_or_default());
                return Ok(());
            }
            "files" => {
                let j = send(client.get(format!("{url}/v1/workshop/files")))?;
                println!("{}", serde_json::to_string_pretty(&j).unwrap_or_default());
                return Ok(());
            }
            "job" | "cancel" => {
                let id = first.clone().ok_or(format!("{action} <job id>"))?;
                let j = if action == "job" { send(client.get(format!("{url}/v1/workshop/jobs/{id}")))? }
                        else { send(client.delete(format!("{url}/v1/workshop/jobs/{id}")))? };
                show(&j);
                for l in j["log"].as_array().into_iter().flatten() { println!("  {}", l.as_str().unwrap_or("")); }
                return Ok(());
            }
            other => return Err(format!("unknown action {other:?}: convert, quantize, merge, strata, pack, export-moe, branch, heal, merge-branches, grow, datagen, clean, upload, dataset, jobs, job, cancel, files")),
        };
        let mut body = body;
        if let Some(n) = &dg.node {
            body["node"] = serde_json::json!(n);
            if dg.keep_on_node { body["keep_on_node"] = serde_json::json!(true); }
        }
        if let Some(o) = body.as_object_mut() { o.retain(|_, v| !v.is_null()); }
        let j = send(client.post(format!("{url}/v1/workshop/jobs")).json(&body))?;
        show(&j);
        if wait {
            let id = j["id"].clone();
            let mut seen = 0usize;
            loop {
                std::thread::sleep(Duration::from_millis(800));
                let j = send(client.get(format!("{url}/v1/workshop/jobs/{id}")))?;
                let log = j["log"].as_array().cloned().unwrap_or_default();
                for l in log.iter().skip(seen) { println!("  {}", l.as_str().unwrap_or("")); }
                seen = log.len();
                if !matches!(j["state"].as_str(), Some("queued" | "running")) {
                    show(&j);
                    return if j["state"] == "done" { Ok(()) } else { Err(format!("job {id} {}", j["state"].as_str().unwrap_or(""))) };
                }
            }
        }
        Ok(())
    })();
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => { eprintln!("workshop: {e}"); ExitCode::from(1) }
    }
}

/// `am2strata-run computer ...`: the Computer tab's REST side (/api/computer/*).
/// `am2strata-run vm …`: the server's /api/vm, as the Computer tab's VM panel uses it.
#[allow(clippy::too_many_arguments)]
fn vm_cmd(action: &str, args: &[String], kind: Option<String>, root: bool, lists: &[String], yes: bool, wait: bool, url: Option<String>,
          api_key: Option<String>, models_dir: &str) -> ExitCode {
    let (local_url, local_key) = local_server(models_dir);
    let url = url.or_else(|| std::env::var("AM2STRATA_URL").ok()).unwrap_or(local_url).trim_end_matches('/').to_string();
    let key = api_key.or_else(|| std::env::var("AM2STRATA_API_KEY").ok()).or(local_key);
    let client = reqwest::blocking::Client::builder().timeout(Duration::from_secs(3700)).build().unwrap();
    let send = |rb: reqwest::blocking::RequestBuilder| -> Result<serde_json::Value, String> {
        let rb = match &key { Some(k) => rb.bearer_auth(k), None => rb };
        let r = rb.send().map_err(|e| format!("{url} does not answer ({e}); is the server running?"))?;
        let ok = r.status().is_success();
        let j: serde_json::Value = r.json().unwrap_or_default();
        if ok { Ok(j) } else { Err(j["error"]["message"].as_str().unwrap_or("failed").to_string()) }
    };
    let follow = |j: serde_json::Value| -> Result<(), String> {
        let Some(id) = j["task"].as_u64() else { return Ok(()) };
        if !wait {
            println!("task {id} started (am2strata-run vm status to follow it)");
            return Ok(());
        }
        let mut seen = 0usize;
        loop {
            std::thread::sleep(Duration::from_millis(700));
            let t = send(client.get(format!("{url}/api/vm/tasks/{id}")))?;
            let log = t["log"].as_array().cloned().unwrap_or_default();
            // the log keeps its last lines: print only the new ones
            for l in log.iter().skip(seen.min(log.len())) { println!("  {}", l.as_str().unwrap_or("")); }
            seen = log.len();
            match t["state"].as_str() {
                Some("running") => continue,
                Some("done") => { println!("{}: {}", t["what"].as_str().unwrap_or(""), t["result"].as_str().unwrap_or("done")); return Ok(()); }
                _ => return Err(format!("{}: {}", t["what"].as_str().unwrap_or(""), t["error"].as_str().unwrap_or("failed"))),
            }
        }
    };
    let joined = args.join(" ");
    let result = (|| -> Result<(), String> {
        match action {
            "snapshot" => {
                let mut body = serde_json::json!({"action": "snapshot"});
                if let Some(n) = args.first() { body["name"] = serde_json::json!(n); }
                let j = send(client.post(format!("{url}/api/vm")).json(&body))?;
                println!("snapshot {}", j["snapshot"].as_str().unwrap_or("?"));
                Ok(())
            }
            "snapshots" => {
                let j = send(client.post(format!("{url}/api/vm")).json(&serde_json::json!({"action": "snapshots"})))?;
                for s in j["snapshots"].as_array().into_iter().flatten() { println!("{:<40} {}", s["name"].as_str().unwrap_or(""), s["date"].as_str().unwrap_or("")); }
                Ok(())
            }
            "delete-snapshot" => {
                let name = args.first().ok_or("give the snapshot's name")?;
                send(client.post(format!("{url}/api/vm")).json(&serde_json::json!({"action": "delete_snapshot", "name": name})))?;
                println!("deleted {name}");
                Ok(())
            }
            "rollback" => {
                let name = args.first().ok_or("give the snapshot to roll back to (am2strata-run vm snapshots lists them)")?;
                if !yes { return Err(format!("rolling back loses every change made in the VM since {name}: add --yes")); }
                follow(send(client.post(format!("{url}/api/vm")).json(&serde_json::json!({"action": "rollback", "name": name, "confirm": true})))?)
            }
            "status" => {
                let j = send(client.get(format!("{url}/api/vm")))?;
                println!("phase: {}", j["phase"].as_str().unwrap_or("?"));
                if !j["host"].is_null() {
                    println!("on this PC: {} MB RAM, {}% CPU", j["host"]["rss_mb"], j["host"]["cpu_percent"]);
                }
                println!("settings: {}", j["config"]);
                println!("disk used: {} MB · free RAM on this PC: {} MB · image: {}", j["disk_used_mb"], j["host_free_mb"], j["image"]);
                for m in j["requirements_missing"].as_array().into_iter().flatten() { println!("needs: {}", m.as_str().unwrap_or("")); }
                if let Some(t) = j["task"].as_object() {
                    println!("task: {} ({})", t["what"].as_str().unwrap_or(""), t["state"].as_str().unwrap_or(""));
                }
                if let Some(e) = j["error"].as_str() { println!("last error: {e}"); }
                Ok(())
            }
            "start" | "stop" | "pause" | "shutdown" | "setup" | "download" | "reset" => {
                if action == "reset" && !yes {
                    return Err("reset deletes the VM's disk (its apps and files): add --yes".into());
                }
                let j = send(client.post(format!("{url}/api/vm")).json(&serde_json::json!({"action": action, "confirm": yes})))?;
                follow(j)
            }
            "apps" => {
                let j = send(client.get(format!("{url}/api/vm/apps")))?;
                for a in j["apps"].as_array().into_iter().flatten() {
                    let st = match a["installed"].as_bool() { Some(true) => "installed", Some(false) => "-", None => "?" };
                    println!("{:<20} {:<10} {:<8} {}", a["id"].as_str().unwrap_or(""), st, a["source"].as_str().unwrap_or(""), a["about"].as_str().unwrap_or(""));
                }
                Ok(())
            }
            "install" | "remove" | "open" => {
                let body = match &kind {
                    Some(k) => serde_json::json!({"kind": k, "target": joined, "action": action}),
                    None => serde_json::json!({"app": args.first().ok_or(format!("vm {action} <app> (or --kind apt|flatpak|deb|appimage <target>)"))?, "action": action}),
                };
                follow(send(client.post(format!("{url}/api/vm/apps")).json(&body))?)
            }
            "ads" => {
                let block = match args.first().map(String::as_str) {
                    Some("on" | "block") => true,
                    Some("off" | "allow") => false,
                    _ => return Err("vm ads on [--lists pihole,adguard] [allowed.domain …] | vm ads off".into()),
                };
                let j = send(client.post(format!("{url}/api/vm/ads")).json(&serde_json::json!({"block": block, "lists": lists, "allow": &args[1..]})))?;
                println!("{}", j["message"].as_str().unwrap_or(""));
                Ok(())
            }
            "exec" => {
                if joined.trim().is_empty() { return Err("vm exec <command>".into()); }
                let j = send(client.post(format!("{url}/api/vm/exec")).json(&serde_json::json!({"command": joined, "root": root, "timeout_s": 3600})))?;
                print!("{}", j["output"].as_str().unwrap_or(""));
                let code = j["code"].as_i64().unwrap_or(0);
                if code != 0 { return Err(format!("exit {code}")); }
                Ok(())
            }
            "settings" => {
                let mut body = serde_json::Map::new();
                for kv in args {
                    let (k, v) = kv.split_once('=').ok_or(format!("{kv:?}: give key=value (cpus, memory_mb, disk_gb, width, height, idle_pause_s, idle_stop_s, host_reserve_mb)"))?;
                    body.insert(k.into(), v.parse::<u64>().map(serde_json::Value::from).map_err(|_| format!("{k}: a number"))?);
                }
                let j = send(client.post(format!("{url}/api/vm/settings")).json(&body))?;
                println!("{} (applies {})", j["config"], j["applies"].as_str().unwrap_or(""));
                Ok(())
            }
            other => Err(format!("unknown action {other:?}: status, start, stop, pause, shutdown, setup, download, reset, apps, install, remove, open, exec, settings, ads")),
        }
    })();
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => { eprintln!("vm: {e}"); ExitCode::from(1) }
    }
}

struct BrowserOpts { target: Option<String>, session: String, kind: Option<String>, selector: Option<String>, fields: Option<String>,
                     next: Option<String>, pages: Option<u32>, dataset: Option<String>, key: Vec<String>, format: Option<String>,
                     out: Option<String>, junit: Option<String>, full: bool, json: bool }

/// `am2strata-run browser …`: the Browser tab's API (browser_api.rs) from a terminal or a CI job.
fn browser_cmd(action: &str, args: &[String], o: BrowserOpts, url: Option<String>, api_key: Option<String>, models_dir: &str) -> ExitCode {
    use serde_json::{json, Value};
    let (local_url, local_key) = local_server(models_dir);
    let url = url.or_else(|| std::env::var("AM2STRATA_URL").ok()).unwrap_or(local_url).trim_end_matches('/').to_string();
    let key = api_key.or_else(|| std::env::var("AM2STRATA_API_KEY").ok()).or(local_key);
    let client = reqwest::blocking::Client::builder().timeout(Duration::from_secs(1800)).build().unwrap();
    let auth = |rb: reqwest::blocking::RequestBuilder| match &key { Some(k) => rb.bearer_auth(k), None => rb };
    let send = |rb: reqwest::blocking::RequestBuilder| -> Result<reqwest::blocking::Response, String> {
        let r = auth(rb).send().map_err(|e| format!("{url} does not answer ({e}); is the server running?"))?;
        if r.status().is_success() { return Ok(r); }
        let j: Value = r.json().unwrap_or_default();
        Err(j["error"]["message"].as_str().unwrap_or("failed").to_string())
    };
    let arg = |i: usize, what: &str| args.get(i).cloned().ok_or_else(|| format!("browser {action} needs {what}"));
    let parse = |t: &str, what: &str| -> Result<Value, String> {
        let text = if std::path::Path::new(t).is_file() { std::fs::read_to_string(t).map_err(|e| e.to_string())? } else { t.to_string() };
        serde_json::from_str(&text).map_err(|e| format!("{what} is not valid JSON: {e}"))
    };
    let step = |tool: &str, a: Value| -> Result<Value, String> {
        let r = send(client.post(format!("{url}/api/browser/step")).json(&json!({"target": o.target, "session": o.session, "tool": tool, "args": a})))?;
        r.json::<Value>().map_err(|e| e.to_string())
    };
    let result = (|| -> Result<bool, String> {
        let r = match action {
            "status" => {
                let j: Value = send(client.get(format!("{url}/api/browser")))?.json().map_err(|e| e.to_string())?;
                if o.json { println!("{}", serde_json::to_string_pretty(&j).unwrap()); return Ok(true); }
                for t in j["targets"].as_array().into_iter().flatten() {
                    println!("{:8} {:4} {}{}", t["id"].as_str().unwrap_or(""), if t["available"] == true { "on" } else { "off" },
                             t["about"].as_str().unwrap_or(""), t["why"].as_str().map(|w| format!(" ({w})")).unwrap_or_default());
                }
                for w in j["waiting"].as_array().into_iter().flatten() { println!("waiting for you: {} (id {})", w["what"].as_str().unwrap_or(""), w["id"].as_str().unwrap_or("")); }
                println!("{} dataset(s), {} saved test(s)", j["datasets"].as_array().map(|a| a.len()).unwrap_or(0), j["tests"].as_array().map(|a| a.len()).unwrap_or(0));
                return Ok(true);
            }
            "open" => step("browser_open", json!({"url": arg(0, "an address")?}))?,
            "read" => step("browser_read", json!({}))?,
            "elements" => step("browser_elements", json!({"kind": args.first().map(String::as_str).unwrap_or("all")}))?,
            "click" => {
                let t = arg(0, "the text of a link or button, or an element number like e12")?;
                let is_ref = t.len() > 1 && t.starts_with('e') && t[1..].chars().all(|c| c.is_ascii_digit());
                step("browser_click", if is_ref { json!({"ref": t}) } else { json!({"text": t}) })?
            }
            "type" => step("browser_type", json!({"text": arg(0, "the text")?, "selector": o.selector}))?,
            "key" => step("browser_key", json!({"keys": arg(0, "the keys, e.g. Enter or Ctrl+A")?}))?,
            "fill" => step("browser_fill", json!({"fields": parse(&arg(0, "the fields as JSON (or a file)")?, "the fields")?}))?,
            "extract" => {
                let mut a = json!({"kind": o.kind.clone().unwrap_or_else(|| "table".into())});
                if let Some(v) = &o.selector { a["selector"] = json!(v); }
                if let Some(v) = &o.fields { a["fields"] = parse(v, "--fields")?; }
                if let Some(v) = &o.next { a["next"] = json!(v); }
                if let Some(v) = o.pages { a["pages"] = json!(v); }
                if let Some(v) = &o.dataset { a["dataset"] = json!(v); }
                if !o.key.is_empty() { a["key"] = json!(o.key); }
                step("browser_extract", a)?
            }
            "check" => step("browser_check", json!({"checks": parse(&arg(0, "the checks as JSON (or a file)")?, "the checks")?}))?,
            "console" => step("browser_console", json!({}))?,
            "shot" | "screenshot" => {
                let file = arg(0, "a file name (e.g. page.jpg)")?;
                let j = step("browser_screenshot", json!({"full": o.full, "selector": o.selector}))?;
                let data = j["image"].as_str().and_then(|i| i.split(',').nth(1)).ok_or_else(|| j["text"].as_str().unwrap_or("no picture").to_string())?;
                use base64::Engine as _;
                let bytes = base64::engine::general_purpose::STANDARD.decode(data).map_err(|e| e.to_string())?;
                std::fs::write(&file, &bytes).map_err(|e| format!("{file}: {e}"))?;
                println!("saved {file} ({} KB)", bytes.len() / 1024);
                return Ok(true);
            }
            "tool" => step(&arg(0, "the tool's name")?, args.get(1).map(|a| parse(a, "the arguments")).transpose()?.unwrap_or(json!({})))?,
            "datasets" => {
                let j: Value = send(client.get(format!("{url}/api/datasets")))?.json().map_err(|e| e.to_string())?;
                for d in j["datasets"].as_array().into_iter().flatten() {
                    println!("{:24} {:>7} rows  {}", d["name"].as_str().unwrap_or(""), d["rows"], d["columns"].as_array().map(|c| c.iter().filter_map(|x| x.as_str()).take(8).collect::<Vec<_>>().join(", ")).unwrap_or_default());
                }
                return Ok(true);
            }
            "dataset" => {
                let name = arg(0, "the dataset's name")?;
                let f = o.format.clone().unwrap_or_else(|| "csv".into());
                let body = send(client.get(format!("{url}/api/datasets/{name}?format={f}")))?.text().map_err(|e| e.to_string())?;
                match &o.out { Some(p) => { std::fs::write(p, &body).map_err(|e| format!("{p}: {e}"))?; println!("saved {p}"); } None => print!("{body}") }
                return Ok(true);
            }
            "delete-dataset" => {
                let name = arg(0, "the dataset's name")?;
                let j: Value = send(client.delete(format!("{url}/api/datasets/{name}")))?.json().map_err(|e| e.to_string())?;
                println!("{}", if j["deleted"] == true { "deleted" } else { "there was no such dataset" });
                return Ok(true);
            }
            "save-test" => {
                let (name, suite) = (arg(0, "the test's name")?, parse(&arg(1, "the suite (a JSON file)")?, "the suite")?);
                send(client.put(format!("{url}/api/browser/tests/{name}")).json(&suite))?;
                println!("saved test {name}");
                return Ok(true);
            }
            "test" => {
                let which = arg(0, "a suite file or a saved test's name")?;
                let body = if std::path::Path::new(&which).is_file() { json!({"suite": parse(&which, "the suite")?}) } else { json!({"name": which}) };
                let t = o.target.clone().map(|t| format!("?target={t}")).unwrap_or_default();
                let rep: Value = send(client.post(format!("{url}/api/browser/test{t}")).json(&body))?.json().map_err(|e| e.to_string())?;
                if let Some(path) = &o.junit {
                    let sep = if t.is_empty() { "?" } else { "&" };
                    let x = send(client.post(format!("{url}/api/browser/test{t}{sep}format=junit")).json(&body))?.text().map_err(|e| e.to_string())?;
                    std::fs::write(path, x).map_err(|e| format!("{path}: {e}"))?;
                }
                if o.json { println!("{}", serde_json::to_string_pretty(&rep).unwrap()); } else {
                    for s in rep["steps"].as_array().into_iter().flatten() {
                        println!("{} {:>3}. {} ({} ms){}", if s["ok"] == true { "✓" } else { "✗" }, s["n"], s["step"], s["ms"],
                                 s["error"].as_str().map(|e| format!("\n       {e}")).unwrap_or_default());
                        if s["checks"].is_array() && s["ok"] != true { println!("{}", s["text"].as_str().unwrap_or("")); }
                    }
                    println!("{}: {} passed, {} failed, {} not run, {:.1} s", if rep["ok"] == true { "PASS" } else { "FAIL" },
                             rep["passed"], rep["failed"], rep["skipped"], rep["ms"].as_f64().unwrap_or(0.0) / 1000.0);
                }
                return Ok(rep["ok"] == true);
            }
            "mcp" => {
                println!("MCP (Streamable HTTP): {url}/v1/mcp/browser   (?target=server|mine|sandbox)\n\nClaude Code:\n  claude mcp add --transport http am2strata-browser {url}/v1/mcp/browser --header \"Authorization: Bearer <key>\"\n\nIn a chat request: \"strata_browser\": true (or \"server\", \"mine\", \"sandbox\").");
                return Ok(true);
            }
            other => return Err(format!("unknown action {other:?}: status, open, read, elements, click, type, key, fill, extract, check, console, shot, tool, datasets, dataset, delete-dataset, test, save-test, mcp")),
        };
        if o.json { println!("{}", serde_json::to_string_pretty(&r).unwrap()); } else { println!("{}", r["text"].as_str().unwrap_or("")); }
        Ok(r["ok"] == true)
    })();
    match result {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(e) => { eprintln!("{e}"); ExitCode::FAILURE }
    }
}

fn computer_cmd(action: &str, arg: Option<String>, url: Option<String>, api_key: Option<String>, models_dir: &str) -> ExitCode {
    let (local_url, local_key) = local_server(models_dir);
    let url = url.or_else(|| std::env::var("AM2STRATA_URL").ok()).unwrap_or(local_url).trim_end_matches('/').to_string();
    let key = api_key.or_else(|| std::env::var("AM2STRATA_API_KEY").ok()).or(local_key);
    let client = reqwest::blocking::Client::builder().timeout(Duration::from_secs(60)).build().unwrap();
    let auth = |rb: reqwest::blocking::RequestBuilder| match &key { Some(k) => rb.bearer_auth(k), None => rb };
    let need = |what: &str| arg.clone().ok_or_else(|| format!("computer {action} needs {what}"));
    let result = (|| -> Result<(), String> {
        let rb = match action {
            "status" => client.get(format!("{url}/api/computer/status")),
            "screenshot" => {
                let file = need("a file name (e.g. desktop.png)")?;
                let r = auth(client.get(format!("{url}/api/computer/screenshot"))).send().map_err(|e| format!("{url}: {e}"))?;
                if !r.status().is_success() {
                    let j: serde_json::Value = r.json().unwrap_or_default();
                    return Err(j["error"]["message"].as_str().unwrap_or("failed").to_string());
                }
                let bytes = r.bytes().map_err(|e| e.to_string())?;
                std::fs::write(&file, &bytes).map_err(|e| format!("{file}: {e}"))?;
                println!("saved {file} ({} KB)", bytes.len() / 1024);
                return Ok(());
            }
            "take" | "give" => client.post(format!("{url}/api/computer/control")).json(&serde_json::json!({"action": action})),
            "copy" => client.get(format!("{url}/api/computer/clipboard")),
            "paste" => client.post(format!("{url}/api/computer/clipboard")).json(&serde_json::json!({"text": need("the text")?})),
            "type" => client.post(format!("{url}/api/computer/type")).json(&serde_json::json!({"text": need("the text")?})),
            "open" => client.post(format!("{url}/api/computer/open")).json(&serde_json::json!({"app": need("an app name")?})),
            other => return Err(format!("unknown action {other:?}: status, screenshot, take, give, copy, paste, type, open")),
        };
        let r = auth(rb).send().map_err(|e| format!("{url} does not answer ({e}); is the server running?"))?;
        let ok = r.status().is_success();
        let j: serde_json::Value = r.json().unwrap_or_default();
        if !ok {
            return Err(j["error"]["message"].as_str().unwrap_or("failed").to_string());
        }
        match action {
            "copy" => print!("{}", j["text"].as_str().unwrap_or("")),
            "status" | "take" | "give" => println!("computer use: {}, mode {}, {}{}",
                if j["on"] == true { "on" } else { "off" }, j["mode"].as_str().unwrap_or("?"),
                if j["operator_in_control"] == true { "you have control" } else { "Prastara may act" },
                j["apps"].as_array().filter(|a| !a.is_empty()).map(|a| format!(", apps: {}", a.iter().filter_map(|x| x.as_str()).collect::<Vec<_>>().join(", "))).unwrap_or_default()),
            _ => println!("done"),
        }
        Ok(())
    })();
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => { eprintln!("computer: {e}"); ExitCode::from(1) }
    }
}

/// `am2strata-run live [--topics status,queue]`: the live channel (GET /v1/live), for scripts and cluster nodes. Each
/// pushed update is printed as one line of JSON on stdout; what the server says about the connection goes to stderr.
fn live_cmd(topics: &str, cert: Option<PathBuf>, url: Option<String>, api_key: Option<String>, models_dir: &str) -> ExitCode {
    let (local_url, local_key) = local_server(models_dir);
    let url = url.or_else(|| std::env::var("AM2STRATA_URL").ok()).unwrap_or(local_url).trim_end_matches('/').to_string();
    let key = api_key.or_else(|| std::env::var("AM2STRATA_API_KEY").ok()).or(local_key);
    let result = (|| -> Result<(), String> {
        use tungstenite::client::IntoClientRequest;
        let (secure, rest) = match url.split_once("://") {
            Some(("https" | "wss", r)) => (true, r),
            Some(("http" | "ws", r)) => (false, r),
            _ => return Err(format!("{url:?} is not an http://, https://, ws:// or wss:// address")),
        };
        let authority = rest.split('/').next().unwrap_or(rest);
        let ws_url = format!("{}://{authority}/v1/live", if secure { "wss" } else { "ws" });
        let parsed = reqwest::Url::parse(&ws_url).map_err(|e| format!("{url}: {e}"))?;
        let host = parsed.host_str().ok_or_else(|| format!("{url}: no host in it"))?.trim_start_matches('[').trim_end_matches(']').to_string();
        let port = parsed.port().unwrap_or(if secure { 443 } else { 80 });
        let mut req = ws_url.as_str().into_client_request().map_err(|e| e.to_string())?;
        // a program can send the key as a header (a browser cannot, and sends it as the first message)
        if let Some(k) = &key {
            req.headers_mut().insert("authorization", format!("Bearer {k}").parse().map_err(|_| "the API key has characters a header cannot carry")?);
        }
        let tcp = std::net::TcpStream::connect((host.as_str(), port)).map_err(|e| format!("{host}:{port} does not answer ({e}); is the server running?"))?;
        let stream: Box<dyn ReadWrite> = if secure {
            use rustls::pki_types::pem::PemObject;
            let mut roots = rustls::RootCertStore::empty();
            roots.extend(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
            if let Some(c) = &cert {
                for der in rustls::pki_types::CertificateDer::pem_file_iter(c).map_err(|e| format!("{}: {e}", c.display()))? {
                    roots.add(der.map_err(|e| format!("{}: {e}", c.display()))?).map_err(|e| format!("{}: {e}", c.display()))?;
                }
            }
            let cfg = rustls::ClientConfig::builder_with_provider(std::sync::Arc::new(rustls::crypto::ring::default_provider()))
                .with_safe_default_protocol_versions().map_err(|e| e.to_string())?
                .with_root_certificates(roots).with_no_client_auth();
            let name = rustls::pki_types::ServerName::try_from(host.clone()).map_err(|e| format!("{host}: {e}"))?;
            let conn = rustls::ClientConnection::new(std::sync::Arc::new(cfg), name).map_err(|e| e.to_string())?;
            Box::new(rustls::StreamOwned::new(conn, tcp))
        } else {
            Box::new(tcp)
        };
        let (mut ws, _) = tungstenite::client(req, stream).map_err(|e| match e {
            tungstenite::HandshakeError::Failure(tungstenite::Error::Http(r)) if r.status() == 403 =>
                "refused (403): the server took this for another site's page".to_string(),
            tungstenite::HandshakeError::Failure(tungstenite::Error::Io(e)) if secure =>
                format!("{ws_url}: {e} (a self-signed certificate is trusted with --cert <its cert.pem>)"),
            tungstenite::HandshakeError::Failure(e) => format!("{ws_url}: {e}"),
            tungstenite::HandshakeError::Interrupted(_) => format!("{ws_url}: the handshake was interrupted"),
        })?;
        let list: Vec<&str> = topics.split(',').map(str::trim).filter(|t| !t.is_empty()).collect();
        ws.send(tungstenite::Message::Text(serde_json::json!({"type": "subscribe", "topics": list}).to_string().into())).map_err(|e| e.to_string())?;
        let mut refused = None;
        loop {
            // (pings from the server are answered by the socket as it reads)
            let text = match ws.read() {
                Ok(tungstenite::Message::Text(t)) => t,
                Ok(tungstenite::Message::Close(_)) | Err(tungstenite::Error::ConnectionClosed) =>
                    return Err(refused.unwrap_or_else(|| "the server closed the connection".to_string())),
                Ok(_) => continue,
                Err(e) => return Err(format!("the connection broke: {e}")),
            };
            let m: serde_json::Value = serde_json::from_str(text.as_str()).unwrap_or_default();
            match m["type"].as_str() {
                Some("update") => {
                    let mut out = std::io::stdout().lock();
                    // a closed pipe (`| head -1`) ends it quietly
                    if writeln!(out, "{}", text.as_str()).and_then(|_| out.flush()).is_err() {
                        return Ok(());
                    }
                }
                Some("error") => {
                    let what = m["message"].as_str().unwrap_or("error").to_string();
                    eprintln!("live: {what}");
                    refused = Some(what);
                }
                Some("ready") => eprintln!("live: connected to {ws_url} as {}{}", m["role"].as_str().unwrap_or("?"),
                                           m["client"].as_str().map(|c| format!(" ({c})")).unwrap_or_default()),
                Some("subscribed") => eprintln!("live: following {} (Ctrl+C stops)", m["topics"].as_array().map(|a| a.iter().filter_map(|t| t.as_str()).collect::<Vec<_>>().join(", ")).unwrap_or_default()),
                _ => {}
            }
        }
    })();
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => { eprintln!("live: {e}"); ExitCode::from(1) }
    }
}

trait ReadWrite: Read + Write {}
impl<T: Read + Write> ReadWrite for T {}

/// `am2strata-run tls ...`: the same /api/tls the web app's Settings › Secure connection uses.
#[allow(clippy::too_many_arguments)]
fn tls_cmd(action: &str, cert: Option<PathBuf>, key_file: Option<PathBuf>, port: Option<u16>, http: Option<String>,
           url: Option<String>, api_key: Option<String>, models_dir: &str) -> ExitCode {
    let (local_url, local_key) = local_server(models_dir);
    let url = url.or_else(|| std::env::var("AM2STRATA_URL").ok()).unwrap_or(local_url).trim_end_matches('/').to_string();
    let api_key = api_key.or_else(|| std::env::var("AM2STRATA_API_KEY").ok()).or(local_key);
    let mut body = match action {
        "status" => None,
        "self-signed" | "tailscale" | "renew" | "off" => Some(serde_json::json!({"action": action})),
        "load" => {
            let (Some(c), Some(k)) = (cert, key_file) else {
                eprintln!("tls load needs --cert <certificate.pem> and --key <private-key.pem>");
                return ExitCode::from(2);
            };
            let read = |p: &Path| std::fs::read_to_string(expand_path(p)).map_err(|e| format!("{}: {e}", p.display()));
            match (read(&c), read(&k)) {
                (Ok(cp), Ok(kp)) => Some(serde_json::json!({"action": "load", "cert_pem": cp, "key_pem": kp})),
                (Err(e), _) | (_, Err(e)) => { eprintln!("tls load: {e}"); return ExitCode::from(2); }
            }
        }
        other => {
            eprintln!("tls: unknown action {other:?} (status, self-signed, tailscale, load, renew, off)");
            return ExitCode::from(2);
        }
    };
    if let Some(b) = body.as_mut() {
        if let Some(p) = port { b["https_port"] = serde_json::json!(p); }
        if let Some(h) = &http { b["http"] = serde_json::json!(h); }
    }
    let client = reqwest::blocking::Client::builder().timeout(Duration::from_secs(120)).build().unwrap();
    let mut rb = match &body {
        None => client.get(format!("{url}/api/tls")),
        Some(b) => client.post(format!("{url}/api/tls")).json(b),
    };
    if let Some(k) = &api_key {
        rb = rb.bearer_auth(k);
    }
    let r = match rb.send() {
        Ok(r) => r,
        Err(e) => { eprintln!("tls: {url} does not answer ({e}); is the server running?"); return ExitCode::from(1); }
    };
    let ok = r.status().is_success();
    let j: serde_json::Value = r.json().unwrap_or_default();
    if !ok {
        eprintln!("tls {action}: {}", j["error"]["message"].as_str().unwrap_or("failed"));
        return ExitCode::from(1);
    }
    print_tls(&j);
    if let Some(e) = j["saved_error"].as_str() { eprintln!("warning: {e}"); }
    ExitCode::SUCCESS
}

fn print_tls(j: &serde_json::Value) {
    let s = |v: &serde_json::Value| v.as_str().unwrap_or("").to_string();
    if j["on"] != true {
        println!("HTTPS: off (plain HTTP on port {})", j["api_port"]);
    } else {
        println!("HTTPS: on, {} certificate, port {} (wss on the same port)", s(&j["mode"]), j["https_port"]);
        println!("  plain HTTP: {}", s(&j["http"]));
        println!("  HSTS: {}", s(&j["hsts"]));
        let c = &j["certificate"];
        println!("  certificate: {}{}", s(&c["subject"]), if c["self_signed"] == true { " (self-signed)".into() } else { format!(", issued by {}", s(&c["issuer"])) });
        println!("  names: {}", c["names"].as_array().map(|a| a.iter().map(|x| s(x)).collect::<Vec<_>>().join(", ")).unwrap_or_default());
        println!("  valid until: {} ({} days)", s(&c["not_after"]), c["expires_in_days"]);
        println!("  SHA-256: {}", s(&c["sha256"]));
        for u in j["urls"].as_array().into_iter().flatten() { println!("  open: {}", s(u)); }
    }
    match j["tailscale"].as_object() {
        Some(t) => println!("Tailscale: {} {}", t.get("name").and_then(|v| v.as_str()).unwrap_or("(no MagicDNS name)"),
                            t.get("ips").and_then(|v| v.as_array()).map(|a| a.iter().filter_map(|x| x.as_str()).collect::<Vec<_>>().join(", ")).unwrap_or_default()),
        None => println!("Tailscale: not running or not logged in"),
    }
    if let Some(e) = j["last_error"].as_str() { println!("last error: {e}"); }
    if let Some(p) = j["saved"].as_str() { println!("kept in {p}"); }
}

/// `am2strata-run keys ...`: the server's /api/keys and /api/usage, as Settings › Clients uses them.
#[allow(clippy::too_many_arguments)]
fn keys_cmd(action: &str, id: Option<String>, spec: serde_json::Value, days: u64, of: Option<String>,
            url: Option<String>, api_key: Option<String>, models_dir: &str) -> ExitCode {
    let (local_url, local_key) = local_server(models_dir);
    let url = url.or_else(|| std::env::var("AM2STRATA_URL").ok()).unwrap_or(local_url).trim_end_matches('/').to_string();
    let key = api_key.or_else(|| std::env::var("AM2STRATA_API_KEY").ok()).or(local_key);
    let client = reqwest::blocking::Client::builder().timeout(Duration::from_secs(60)).build().unwrap();
    let send = |rb: reqwest::blocking::RequestBuilder| -> Result<serde_json::Value, String> {
        let rb = match &key { Some(k) => rb.bearer_auth(k), None => rb };
        let r = rb.send().map_err(|e| format!("{url} does not answer ({e}); is the server running?"))?;
        let ok = r.status().is_success();
        let j: serde_json::Value = r.json().unwrap_or_default();
        if ok { Ok(j) } else { Err(j["error"]["message"].as_str().unwrap_or("failed").to_string()) }
    };
    let n = |v: &serde_json::Value| v.as_u64().unwrap_or(0);
    let list_of = |v: &serde_json::Value| v.as_array().map(|a| a.iter().filter_map(|x| x.as_str()).collect::<Vec<_>>().join(",")).unwrap_or_default();
    let result = (|| -> Result<(), String> {
        match action {
            "create" => {
                if spec["name"].is_null() {
                    return Err("create needs --name".into());
                }
                let j = send(client.post(format!("{url}/api/keys")).json(&spec))?;
                println!("{}", j["key"].as_str().unwrap_or(""));
                eprintln!("key {} ({}) made. It is shown this once and kept nowhere: copy it now.", j["id"].as_str().unwrap_or(""), j["name"].as_str().unwrap_or(""));
                let tools = list_of(&j["tools"]);
                eprintln!("  tools: {}{}", if tools.is_empty() { "none" } else { &tools },
                          j["expires_at"].as_u64().map(|e| format!("; expires in {} days", (e.saturating_sub(now_s()) + 43200) / 86400)).unwrap_or_default());
            }
            "list" => {
                let j = send(client.get(format!("{url}/api/keys")))?;
                let keys = j["keys"].as_array().cloned().unwrap_or_default();
                if keys.is_empty() {
                    println!("no keys yet: am2strata-run keys create --name <name>");
                }
                for k in &keys {
                    let tools = list_of(&k["tools"]);
                    println!("{}  {:<8}  {:<24}  {}…  today {} req / {} tok, 30 days {} req / {} tok  tools: {}  models: {}",
                             k["id"].as_str().unwrap_or(""), k["status"].as_str().unwrap_or(""), k["name"].as_str().unwrap_or(""),
                             k["prefix"].as_str().unwrap_or(""),
                             n(&k["usage"]["today"]["requests"]), n(&k["usage"]["today"]["total_tokens"]),
                             n(&k["usage"]["days_30"]["requests"]), n(&k["usage"]["days_30"]["total_tokens"]),
                             if tools.is_empty() { "none" } else { &tools },
                             { let m = list_of(&k["usage"]["models"]); if m.is_empty() { "-".to_string() } else { m } });
                }
            }
            "revoke" => {
                let id = id.clone().ok_or("revoke <id> (from `keys list`)")?;
                let j = send(client.delete(format!("{url}/api/keys/{id}")))?;
                println!("key {} ({}) is revoked: it stopped working now", j["id"].as_str().unwrap_or(""), j["name"].as_str().unwrap_or(""));
            }
            "usage" => {
                let mut rb = client.get(format!("{url}/api/usage")).query(&[("days", days.to_string())]);
                if let Some(k) = &of {
                    rb = rb.query(&[("key", k)]);
                }
                let j = send(rb)?;
                let row = |name: &str, c: &serde_json::Value| println!("  {name:<32} {:>8} req  {:>11} prompt  {:>11} completion  {:>10} cached  {:>5} media  {:>5} errors",
                    n(&c["requests"]), n(&c["prompt_tokens"]), n(&c["completion_tokens"]), n(&c["cached_tokens"]), n(&c["media_jobs"]), n(&c["errors"]));
                println!("{} to {} (UTC)", j["from"].as_str().unwrap_or(""), j["to"].as_str().unwrap_or(""));
                row("total", &j["totals"]);
                println!("by key:");
                for k in j["by_key"].as_array().into_iter().flatten() {
                    row(&format!("{} [{}]", k["name"].as_str().unwrap_or(""), k["key"].as_str().unwrap_or("")), k);
                    for m in k["models"].as_array().into_iter().flatten() {
                        row(&format!("    {}", m["model"].as_str().unwrap_or("")), m);
                    }
                }
                println!("by model:");
                for m in j["by_model"].as_array().into_iter().flatten() {
                    row(m["model"].as_str().unwrap_or(""), m);
                }
                println!("by day:");
                for d in j["by_day"].as_array().into_iter().flatten().filter(|d| n(&d["requests"]) > 0) {
                    row(d["day"].as_str().unwrap_or(""), d);
                }
            }
            other => return Err(format!("unknown action {other:?} (create, list, revoke, usage)")),
        }
        Ok(())
    })();
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => { eprintln!("keys: {e}"); ExitCode::from(1) }
    }
}

/// `am2strata-run remote ...`: the running server's /api/rtenai (its own key only).
fn remote_cmd(action: &str, provider: Option<String>, url: Option<String>, api_key: Option<String>, models_dir: &str) -> ExitCode {
    let (local_url, local_key) = local_server(models_dir);
    let url = url.or_else(|| std::env::var("AM2STRATA_URL").ok()).unwrap_or(local_url).trim_end_matches('/').to_string();
    let key = api_key.or_else(|| std::env::var("AM2STRATA_API_KEY").ok()).or(local_key);
    let client = reqwest::blocking::Client::builder().timeout(Duration::from_secs(60)).build().unwrap();
    let send = |rb: reqwest::blocking::RequestBuilder| -> Result<serde_json::Value, String> {
        let rb = match &key { Some(k) => rb.bearer_auth(k), None => rb };
        let r = rb.send().map_err(|e| format!("{url} does not answer ({e}); is the server running?"))?;
        let ok = r.status().is_success();
        let j: serde_json::Value = r.json().unwrap_or_default();
        if ok { Ok(j) } else { Err(j["error"]["message"].as_str().unwrap_or("failed").to_string()) }
    };
    let result = (|| -> Result<(), String> {
        let st = send(client.get(format!("{url}/api/rtenai")))?;
        if st["enabled"] != true {
            return Err("remote models are off on this server (no \"remote\" block in its run config)".into());
        }
        let p = || provider.clone().ok_or(format!("{action} <provider> (one of: {})",
            st["providers"].as_array().into_iter().flatten().filter_map(|p| p["name"].as_str()).collect::<Vec<_>>().join(", ")));
        match action {
            "status" => {
                for p in st["providers"].as_array().into_iter().flatten() {
                    let k = &p["key"];
                    let key = if k["set"] == true {
                        format!("key set ({}{})", k["source"].as_str().unwrap_or(""), k["last4"].as_str().map(|l| format!(", …{l}")).unwrap_or_default())
                    } else {
                        format!("NO KEY: {}", k["error"].as_str().unwrap_or(""))
                    };
                    let models: Vec<&str> = p["models"].as_array().into_iter().flatten().filter_map(|m| m.as_str()).collect();
                    println!("{:<12} {:<9} {}  {}  models: {}", p["name"].as_str().unwrap_or(""), p["kind"].as_str().unwrap_or(""),
                             p["base_url"].as_str().unwrap_or(""), key, if models.is_empty() { "(the provider's list)".to_string() } else { models.join(", ") });
                }
                let mix = &st["mix"];
                println!("mix: {} rule(s), default {}", mix["routes"].as_array().map(|r| r.len()).unwrap_or(0), mix["default"].as_str().unwrap_or("local"));
                for (name, m) in st["mixes"].as_object().into_iter().flatten() {
                    println!("mix/{name}: {} rule(s), default {}", m["routes"].as_array().map(|r| r.len()).unwrap_or(0), m["default"].as_str().unwrap_or("local"));
                }
            }
            "test" => {
                let j = send(client.post(format!("{url}/api/rtenai/test/{}", p()?)))?;
                if j["ok"] == true {
                    println!("ok: {} models", j["models"].as_array().map(|m| m.len()).unwrap_or(0));
                } else {
                    return Err(j["error"].as_str().unwrap_or("failed").to_string());
                }
            }
            "models" => {
                let j = send(client.get(format!("{url}/api/rtenai/models/{}", p()?)))?;
                for m in j["models"].as_array().into_iter().flatten() {
                    println!("{}/{}", j["provider"].as_str().unwrap_or(""), m.as_str().unwrap_or(""));
                }
            }
            "set-key" => {
                let name = p()?;
                eprintln!("the key of {name}, then Enter (read from stdin, not echoed to any log):");
                let mut k = String::new();
                std::io::stdin().read_line(&mut k).map_err(|e| e.to_string())?;
                let k = k.trim();
                if k.is_empty() {
                    return Err("no key was given".into());
                }
                let j = send(client.post(format!("{url}/api/rtenai/keys/{name}")).json(&serde_json::json!({"key": k})))?;
                println!("{name}: key set{}", j["key"]["last4"].as_str().map(|l| format!(" (…{l})")).unwrap_or_default());
            }
            other => return Err(format!("unknown action {other:?} (status, test, models, set-key)")),
        }
        Ok(())
    })();
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => { eprintln!("remote: {e}"); ExitCode::from(1) }
    }
}

fn now_s() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

/// This PC's server from its run configs: the address (127.0.0.1 and the port) and the key.
fn local_server(models_dir: &str) -> (String, Option<String>) {
    let dir = expand_path(Path::new(models_dir));
    // every run config the server scans here: an engine exe, or one `pull` marked unavailable (findings item 3). Sorted by
    // model id so `.first()` is the default model the server loaded (`main.rs`: `models[0]`), not merely the first file on
    // disk — the CLI was asking http://127.0.0.1:8080 after a port-less model was pulled first alphabetically (item 5).
    let mut cfgs: Vec<strata_engine::RunConfig> = std::fs::read_dir(&dir).into_iter().flatten().flatten().map(|e| e.path())
        .filter(|p| p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with("strata-") && n.ends_with(".json")))
        .filter_map(|p| { let c = strata_engine::RunConfig::load(&p).ok()?;
            if c.exe.exists() || c.exe.is_relative() || c.engine_available == Some(false) { Some(c) } else { None } }).collect();
    cfgs.sort_by(|a, b| a.model_name.cmp(&b.model_name));
    // a config `pull` marked unavailable never runs, so it is never the server the CLI should dial
    cfgs.retain(|c| c.engine_available != Some(false));
    // dial the default model's port and key; a pulled/old config may name no port, so fall back to another that does, then
    // to 8000 (the server itself defaults there), always dropping an empty key.
    let pick = |c: &strata_engine::RunConfig| {
        (format!("http://127.0.0.1:{}", c.port.unwrap_or(8000)), c.api_key.clone().filter(|k| !k.is_empty()))
    };
    if let Some(c) = cfgs.iter().find(|c| c.port.is_some() && c.api_key.as_deref().is_some()) { return pick(c); }
    match cfgs.first() {
        Some(c) => pick(c),
        None => (format!("http://127.0.0.1:8000"), None),
    }
}

/// The model the server has loaded (else its first), as /api/models or /v1/models says.
fn server_model(url: &str, key: Option<&str>) -> Result<String, String> {
    let get = |path: &str| -> Result<serde_json::Value, String> {
        let mut rb = reqwest::blocking::Client::new().get(format!("{url}{path}")).timeout(Duration::from_secs(10));
        if let Some(k) = key {
            rb = rb.bearer_auth(k);
        }
        let r = rb.send().map_err(|e| format!("{url} does not answer: {e}"))?;
        if r.status().as_u16() == 401 {
            return Err(format!("{url} wants an API key: --api-key or {}", agents::KEY_VAR));
        }
        r.json().map_err(|e| e.to_string())
    };
    if let Ok(v) = get("/api/models") {
        let list = v["models"].as_array().cloned().unwrap_or_default();
        if let Some(m) = list.iter().find(|m| m["current"] == true).or(list.first()).and_then(|m| m["id"].as_str()) {
            return Ok(m.to_string());
        }
    }
    let v = get("/v1/models")?;
    v["data"][0]["id"].as_str().map(str::to_string).ok_or_else(|| format!("{url} lists no model"))
}

/// The agent's command on PATH (on Windows also its .cmd or .exe, as npm installs them).
fn find_exe(exe: &str) -> Option<PathBuf> {
    let exts: &[&str] = if cfg!(windows) { &[".exe", ".cmd", ".bat", ""] } else { &[""] };
    std::env::split_paths(&std::env::var_os("PATH")?).flat_map(|d| exts.iter().map(move |e| d.join(format!("{exe}{e}"))))
        .find(|p| p.is_file())
}

fn agent(a: AgentArgs) -> ExitCode {
    if a.action == "list" {
        for g in agents::AGENTS {
            let what = match g.support {
                agents::Support::Full => "start, setup".to_string(),
                agents::Support::Start => "start".into(),
                agents::Support::Setup => "setup".into(),
                agents::Support::Guide => "guide (show)".into(),
                agents::Support::No(why) => format!("not supported: {why}"),
            };
            let have = if find_exe(g.exe).is_some() { "installed" } else { "" };
            println!("{:<13} {:<24} {:<10} {:<14} {have}", g.name, g.label, g.api, what);
        }
        return ExitCode::SUCCESS;
    }
    let Some(name) = a.agent.as_deref() else {
        eprintln!("which agent? (am2strata agent list)");
        return ExitCode::from(2);
    };
    let Some(info) = agents::find(name) else {
        eprintln!("no agent called {name:?} (am2strata agent list)");
        return ExitCode::from(2);
    };
    let home = std::env::var_os(if cfg!(windows) { "USERPROFILE" } else { "HOME" }).map(PathBuf::from).unwrap_or_default();
    if a.action == "reset" {
        return match agents::reset(info.name, &home) {
            Ok(v) if v.is_empty() => { say(format!("nothing of {} was set up by am2strata", info.label)); ExitCode::SUCCESS }
            Ok(v) => { for p in v { say(format!("restored {}", p.display())); } ExitCode::SUCCESS }
            Err(e) => { eprintln!("{e}"); ExitCode::FAILURE }
        };
    }
    let (local_url, local_key) = local_server(&a.models_dir);
    let url = a.url.clone().unwrap_or(local_url).trim_end_matches('/').to_string();
    if !(url.starts_with("http://") || url.starts_with("https://")) {
        eprintln!("--url is an address such as http://192.168.1.20:8000");
        return ExitCode::from(2);
    }
    let key = a.api_key.clone().filter(|k| !k.is_empty()).or(if a.url.is_none() { local_key } else { None });
    let model = match a.model.clone() {
        Some(m) => m,
        None => match server_model(&url, key.as_deref()) {
            Ok(m) => m,
            Err(e) => { eprintln!("{e}; or name one with --model"); return ExitCode::FAILURE; }
        },
    };
    let t = agents::Target { url, key, model, small: a.small_model.clone(), tools: a.tools.clone().filter(|t| !t.trim().is_empty()) };
    match a.action.as_str() {
        "show" => {
            println!("{} on {} with {} ({}):\n", info.label, t.url, t.model, info.checked);
            println!("{}", agents::guide(info.name, &t).unwrap_or_default());
            ExitCode::SUCCESS
        }
        "setup" => match agents::setup(info.name, &t, &home) {
            Ok(changes) => {
                for c in &changes {
                    if a.dry_run {
                        println!("--- {}\n{}", c.path.display(), c.after);
                    } else {
                        say(format!("{} {} (backup: {}.am2strata-backup; `agent reset {}` restores it)",
                                    if c.before.is_some() { "updated" } else { "wrote" }, c.path.display(), c.path.display(), info.name));
                    }
                }
                if a.dry_run {
                    return ExitCode::SUCCESS;
                }
                if let Err(e) = agents::apply(&changes) {
                    eprintln!("{e}");
                    return ExitCode::FAILURE;
                }
                say(format!("{} now uses {} on {}", info.label, t.model, t.url));
                if t.key.is_some() {
                    say(format!("it reads the key from {} in your shell: set it in your shell profile", agents::KEY_VAR));
                }
                ExitCode::SUCCESS
            }
            Err(e) => { eprintln!("{e}"); ExitCode::FAILURE }
        },
        "start" => {
            let tmp = std::env::temp_dir().join(format!("am2strata-agent-{}-{}", info.name, std::process::id()));
            let plan = match agents::start(info.name, &t, &tmp) {
                Ok(p) => p,
                Err(e) => { eprintln!("{e}"); return ExitCode::FAILURE; }
            };
            if a.dry_run {
                for (k, v) in &plan.env {
                    let shown = if k == agents::KEY_VAR || k.contains("KEY") || k.contains("TOKEN") { "***" } else { v };
                    println!("{k}={shown}");
                }
                for (p, _) in &plan.files {
                    println!("(file) {}", p.display());
                }
                println!("{} {}", plan.exe, plan.args.iter().chain(&a.rest).cloned().collect::<Vec<_>>().join(" "));
                return ExitCode::SUCCESS;
            }
            let Some(exe) = find_exe(&plan.exe) else {
                eprintln!("{} is not installed ({} is not on PATH)", info.label, plan.exe);
                return ExitCode::from(127);
            };
            for (p, body) in &plan.files {
                if let Some(d) = p.parent() {
                    let _ = std::fs::create_dir_all(d);
                }
                if let Err(e) = std::fs::write(p, body) {
                    eprintln!("{}: {e}", p.display());
                    return ExitCode::FAILURE;
                }
            }
            for n in &plan.notes {
                say(n);
            }
            say(format!("{} on {} with {}", info.label, t.url, t.model));
            let mut cmd = if exe.extension().is_some_and(|e| e == "cmd" || e == "bat") {
                let mut c = Command::new("cmd");
                c.arg("/C").arg(&exe);
                c
            } else {
                Command::new(&exe)
            };
            let status = cmd.args(&plan.args).args(&a.rest).envs(plan.env.iter().map(|(k, v)| (k, v))).status();
            let _ = std::fs::remove_dir_all(&tmp);
            match status {
                Ok(s) => ExitCode::from(s.code().unwrap_or(1).clamp(0, 255) as u8),
                Err(e) => { eprintln!("{}: {e}", exe.display()); ExitCode::FAILURE }
            }
        }
        other => {
            eprintln!("{other}: list, start, setup, reset or show");
            ExitCode::from(2)
        }
    }
}

/// `agentrun <agent> [options] [agent arguments]`: Prastara's own options wherever they are, the rest (and all after
/// `--`) for the agent, in their order.
fn agentrun_args(args: Vec<String>) -> Result<AgentArgs, String> {
    const USAGE: &str = "usage: am2strata agentrun <agent> [--model M] [--small-model M] [--url U] [--api-key K] [--tools web,image] [--dry-run] [agent arguments]\n\
                         (am2strata agent list shows the agents)";
    let env = |k: &str| std::env::var(k).ok().filter(|v| !v.is_empty());
    let mut a = AgentArgs { action: "start".into(), agent: None, url: env("AM2STRATA_URL"), api_key: env("AM2STRATA_API_KEY"),
                            model: None, small_model: None, tools: None, models_dir: "~/Development/PolyStrata".into(), dry_run: false, rest: Vec::new() };
    let mut it = args.into_iter();
    while let Some(x) = it.next() {
        let (flag, inline) = match x.split_once('=') {
            Some((f, v)) if f.starts_with("--") => (f.to_string(), Some(v.to_string())),
            _ => (x.clone(), None),
        };
        let mut value = |name: &str| inline.clone().or_else(|| it.next()).ok_or_else(|| format!("{name} needs a value\n{USAGE}"));
        match flag.as_str() {
            "--" => { a.rest.extend(it.by_ref()); }
            "--model" | "-m" => a.model = Some(value("--model")?),
            "--small-model" => a.small_model = Some(value("--small-model")?),
            "--tools" => a.tools = Some(value("--tools")?),
            "--url" => a.url = Some(value("--url")?),
            "--api-key" => a.api_key = Some(value("--api-key")?),
            "--models-dir" => a.models_dir = value("--models-dir")?,
            "--dry-run" => a.dry_run = true,
            "-h" | "--help" if a.agent.is_none() => return Err(USAGE.into()),
            _ if a.agent.is_none() && !x.starts_with('-') => a.agent = Some(x),
            _ => a.rest.push(x),
        }
    }
    if a.agent.is_none() {
        return Err(USAGE.into());
    }
    Ok(a)
}

#[cfg(test)]
mod agentrun_tests {
    use super::*;

    #[test]
    fn its_own_options_anywhere_and_the_rest_for_the_agent() {
        let v = |s: &str| s.split(' ').map(str::to_string).collect::<Vec<_>>();
        let a = agentrun_args(v("claude --model tiel --continue -p hi --url=http://h:8000")).unwrap();
        assert_eq!((a.agent.as_deref(), a.model.as_deref(), a.url.as_deref()), (Some("claude"), Some("tiel"), Some("http://h:8000")));
        assert_eq!(a.rest, v("--continue -p hi"));
        let a = agentrun_args(v("-m x opencode -- run --model y")).unwrap();
        assert_eq!((a.agent.as_deref(), a.model.as_deref(), a.rest.clone()), (Some("opencode"), Some("x"), v("run --model y")));
        assert!(agentrun_args(v("--model")).is_err() && agentrun_args(Vec::new()).is_err());
    }

    /// Findings item 5: the CLI's local server is the port and key of the model the server actually runs (its first scan by
    /// id), not the first config file on disk — so `am2strata tls status` asks the right host after a port-less model was
    /// pulled first alphabetically. Uses relative exes so neither engine file needs to exist, never sets any env var.
    #[test]
    fn the_local_server_uses_the_default_model_port_not_the_first_file() {
        let dir = std::env::temp_dir().join(format!("am2-local-svc-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        // "lfm2moe" sorts before "ministral", has a key but no port; "ministral" is the server's default and names the port.
        let no_port = serde_json::json!({ "exe": "strata-poly", "cwd": &dir, "tokenizer": dir.join("tok"),
            "model_name": "lfm2moe-q4", "api_key": "key-lfm2" });
        let with_port = serde_json::json!({ "exe": "strata-hybrid", "cwd": &dir, "tokenizer": dir.join("tok"),
            "model_name": "ministral-3b", "port": 8000, "api_key": "key-ministral" });
        std::fs::write(dir.join("strata-lfm2moe-q4.json"), serde_json::to_string(&no_port).unwrap()).unwrap();
        std::fs::write(dir.join("strata-ministral-3b.json"), serde_json::to_string(&with_port).unwrap()).unwrap();
        let (url, key) = local_server(dir.to_str().unwrap());
        assert_eq!(url, "http://127.0.0.1:8000", "it dials the default model's port, not the port-less first file's 8080");
        assert_eq!(key.as_deref(), Some("key-ministral"), "and the default model's key");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
