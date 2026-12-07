# Prastara

![Prastara: a local AI server in Rust, with a one-line install on Linux, macOS and Windows (x64 and Arm); OpenAI, Anthropic and Gemini APIs, API keys with usage, HTTPS and one live WebSocket; a Workshop for GGUF conversion, quantizing, LoRA merging and training data; a sandbox VM for computer use; coding agents, songs, voices, images and video](docs/media/banner.webp)

[![Release](https://img.shields.io/github/v/release/abhaymin/prastara)](https://github.com/abhaymin/prastara/releases/latest)
[![GitHub stars](https://img.shields.io/github/stars/abhaymin/prastara?style=flat&logo=github&label=Stars)](https://github.com/abhaymin/prastara/stargazers)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Sponsor](https://img.shields.io/badge/Sponsor-%E2%9D%A4-db61a2?logo=githubsponsors&logoColor=white)](https://github.com/sponsors/abhaymin)

| Chat | Canvas: an HTML page, live | Python, run in a sandbox |
| --- | --- | --- |
| ![A question and its answer, streamed at 68 tok/s](docs/media/screenshot-chat.webp) | ![A digital clock the model wrote, running in the canvas](docs/media/screenshot-canvas.webp) | ![Python from the chat run in the sandbox: no network, home folders hidden](docs/media/screenshot-python.webp) |
| **Flows and the whiteboard** | **Monitor: the history, in pages** | **Coding agents** |
| ![A Mermaid flow, and shapes drawn on the whiteboard](docs/media/screenshot-whiteboard.webp) | ![The Monitor's request history in pages: songs with their players and how much of the lyrics was heard, a video clip and an image](docs/media/screenshot-monitor.webp) | ![Settings › Connect: the coding agents and what each supports](docs/media/screenshot-agents.webp) |
| **Songs** | **Cluster: a Mac mini as a worker** | |
| ![Media Generation › Song: a festive Hindi Diwali song, 3 minutes, 3 takes](docs/media/screenshot-songs.webp) | ![Settings › Cluster: a Mac mini M4 paired as a worker, answering, encrypted (setup: docs/CLUSTER.md)](docs/media/screenshot-cluster.webp) | |

<sub>Real screenshots of the web app (v0.1.1; Monitor and Songs v0.1.3; Cluster 2026-11-15 with a Mac mini M4 worker; the Workshop and Computer tabs are newer and not pictured yet) on a PC with two RTX 5060 Ti cards, running Tiel Coder 35B-A3B (Q8). The
banner's background was made with Prastara's media engine (Z-Image Turbo, Apache-2.0).</sub>

**Watch:** [what's new in v0.1.4](https://youtu.be/HP4ztKaqOyo) (4 min: songs that sing their lyrics, MCP servers from
the app, tools for every app, request routing) · [the full tour](https://youtu.be/OIHOplZPTmE) (10 min) ·
[Peace and Harmony](https://youtu.be/37CjQ2mGrWo), a music video whose song, words and pictures Prastara made.

Prastara is a local AI server written in Rust: the server, the tokenizer, chat templates, output parsing, the
Hugging Face downloader, the Workshop and the launcher. On NVIDIA cards, inference runs in native C++/CUDA engines;
a Rust engine covers the CPU and, through wgpu, other GPUs.

It runs local MoE models (Qwen3.8 / Orca, Tiel Coder, MiniCPM-V, LFM2 and the other architectures the engines
support) behind OpenAI-, Anthropic-, Responses- and Gemini-compatible APIs, with a web app for chat, monitoring and
settings. It is free and open source (MIT); see [Credits](#credits).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/media/info-overview-dark.svg">
  <img alt="Prastara at a glance, in twelve cards: compatible APIs; bigger than RAM (hot experts in RAM, cold on the SSD, 2.5x llama.cpp's generation on a 16 GB Mac); cluster (pair a Mac or PC by code, small models on workers as experts); browser use; web app; Workshop; sandbox VM; Computer tab; coding agents; media; secure by default; install and verify on six platforms." src="docs/media/info-overview-light.svg">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/media/info-tiers-dark.svg">
  <img alt="Bigger than your RAM: the weights every token uses stay in GPU memory or RAM, hot experts are pinned in RAM, cold experts are read from the SSD when picked. Measured on a 16 GB Mac mini M4 with GLM-4.7-Flash (17.5 GB): 8.9 tokens per second against llama.cpp's 3.6, with no swapping." src="docs/media/info-tiers-light.svg">
</picture>

**New in v0.1.8** ([release notes](docs/releases/v0.1.8.md)):

| | |
| --- | --- |
| **Workshop** | Convert a Hugging Face model to GGUF, quantize it, merge a LoRA adapter, and install the result, all in Rust. Generate training data from your documents with the loaded model, then review and edit it. |
| **Sandbox VM** | Computer use in its own small Debian virtual machine that Prastara runs itself: the agent is root inside and can install anything, and your PC is untouched. Ad filtering (Pi-hole and AdGuard lists) and VPNs (Tailscale, NetBird, Mullvad, WireGuard, OpenVPN) inside it. Linux with KVM. |
| **Computer tab** | Watch the desktop the agent works on, take control with your own mouse and keyboard, copy and paste across. |
| **HTTPS and wss** | A self-signed, your own, or a Tailscale certificate, from Settings or one command. Plain HTTP keeps working beside it. |
| **API keys and usage** | Make keys while the server runs, with tool sets, expiry, limits and allowed models; see requests and tokens per key and per model. |
| **Live channel** | One WebSocket (`/v1/live`) that pushes status, queue and job changes, and carries any API request with streamed answers; the web app's chat runs over it. |
| **Six platforms** | Downloads and installers for Linux, macOS and Windows on x64 and Arm, plus `am2strata-run doctor`. |
| **Regression suite** | A contract for every route, recorded response shapes, and `am2strata-run regression` to check a running server after an update. |

Guides: [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) (install, HTTPS, the Workshop, the sandbox VM, API keys, the live
channel) and [docs/REGRESSION.md](docs/REGRESSION.md).

Plans and where each stands: [docs/LEDGER.md](docs/LEDGER.md).

## Why "Prastara"

Prastara was called am2Strata until version 0.2.0. It is one platform that runs any model on any chip a machine
has, made for the whole world.

**Prastara** (प्रस्तर, *prastara*) is Sanskrit for a stone or rock, and for something spread out flat: a layer, a
bed, a level surface. It comes from *pra-* ("forth") and the root *stṛ* (स्तृ), "to spread, to lay out in layers".

The same ancient root runs through Latin *sternere* ("to spread"), which gave English *stratum* and **strata**. So
Prastara is the word *strata* in its oldest form, and that is what the platform does: it lays a model out in layers
across a machine, the hot parts on the GPU and the rest in memory and on disk.

A closely related word, *prastāra* (प्रस्तार), is the name Piṅgala's *Chandaḥśāstra* (around the 2nd century BCE)
gives to the method of laying out every possible pattern in order, one of the earliest systematic enumerations in
mathematics. Arranging the parts of a model across any hardware, in order, is what Prastara does.

## The technology names

| Name | Sanskrit | Meaning | What it is |
|---|---|---|---|
| **Prastara** | प्रस्तर (*prastara*) | stone; a layer spread out | the platform |
| **Triveni** | त्रिवेणी (*triveṇī*) | the confluence of three rivers | the layer that makes GPU, CPU and NPU work as one: which chip runs which part of each layer |
| **Kosha** | कोश (*kośa*) | treasury, container | the model file, `.kosha`: one file holding a model laid out for a fast load and fast experts (packs first written as `.am2aipac` are read too) |
| **Anu** | अणु (*aṇu*) | atom, the smallest particle | the kernels: one Rust source for NVIDIA, AMD, any Vulkan or Metal GPU and the CPU |
| **Stara** | स्तर (*stara*) | layer, level | the model and expert manager: places each part across VRAM, RAM, disk and other machines |
| **Gati** | गति (*gati*) | motion, speed | the runtime engine |
| **Avarta** | आवर्त (*āvarta*) | turning, recurrence | loop transformers: blocks that run again and again with the same weights |
| **Rupa** | रूप (*rūpa*) | form | model variants (finetunes, merges) stored inside one Kosha |
| **Kula** | कुल (*kula*) | family, lineage | model families: a base model and its variants |
| **Mandala** | मण्डल (*maṇḍala*) | circle, group | a cluster of machines working as one |
| **Gana** | गण (*gaṇa*) | group, assembly | the expert groups inside a mixture-of-experts model |

## Install

**Linux (x86_64, arm64) and macOS (Apple silicon, Intel):**

```bash
curl -fsSL https://github.com/abhaymin/prastara/releases/latest/download/install.sh | sh
```

**Windows (x64, Arm64), in PowerShell:**

```powershell
irm https://github.com/abhaymin/prastara/releases/latest/download/install.ps1 | iex
```

Then pull a small model and start the server:

```bash
am2strata pull mistralai/Ministral-3-3B-Instruct-2512-GGUF Q4_K_M
am2strata                      # open http://127.0.0.1:8000
```

The installers pick the download for your system and processor, check its SHA-256 and need no admin rights or sudo.
Everything goes under your home folder (`~/.local/share/am2strata` and `~/.local/bin`; on Windows
`%LOCALAPPDATA%\am2strata`), and an update keeps your models and settings. At the end they print what each optional
feature still needs on your PC; `am2strata doctor` prints that report again at any time.

| Option (`install.sh` / `install.ps1`) | What it does |
|---|---|
| `--version v0.1.8` / `-Version v0.1.8` | that release instead of the latest |
| `--dir DIR` / `-Dir DIR` | install there, models and settings included |
| `--service` / `-Service` | start the server when you sign in; `--no-service` / `-NoService` removes that |
| `--with-deps` / `-WithDeps` | install what the optional features miss (apt, dnf, pacman, Homebrew; winget): the command is shown and runs only after you say yes (`--yes` / `-Yes` skips the question) |
| `--from DIR` / `-From DIR` | install from a folder holding the download and its `.sha256`, without the network |
| `--uninstall` / `-Uninstall` | remove the program; your models and settings stay |

Options go after `sh -s --`: `curl -fsSL .../install.sh | sh -s -- --service`. In PowerShell:
`& ([scriptblock]::Create((irm .../install.ps1))) -Service`.

**What each platform's download supports:**

| | Linux x86_64 | Linux arm64 | macOS Apple silicon | macOS Intel | Windows x64 | Windows Arm64 |
|---|---|---|---|---|---|---|
| Server, web app, APIs, coding agents, HTTPS | yes | yes | yes | yes | yes | yes |
| Rust engine | CPU, or any GPU (wgpu) | CPU | CPU, or any GPU (wgpu) | CPU | CPU, or any GPU (wgpu) | CPU |
| Workshop (convert, quantize, merge, training data) | yes | yes | yes | yes | yes | yes |
| PDFs in chats | needs `poppler-utils` | needs `poppler-utils` | needs `poppler` | needs `poppler` | included | included (x64 Poppler, emulated) |
| Video from API clients | MP4/H.264 built in; other formats need `ffmpeg` | MP4/H.264 built in; others need `ffmpeg` | MP4/H.264 built in; others need `ffmpeg` | MP4/H.264 built in; others need `ffmpeg` | MP4/H.264 built in; others need `ffmpeg` | MP4/H.264 built in; others need `ffmpeg` |
| Browser tool | Chrome or Chromium, else fetched | an installed Chromium | Chrome, Edge or Chromium, else fetched | Chrome, Edge or Chromium, else fetched | Edge or Chrome | Edge or Chrome |
| Python in the canvas | needs `bubblewrap` | needs `bubblewrap` | no | no | no | no |
| Computer tab (sandbox desktop) | needs `xvfb xdotool xclip` | needs `xvfb xdotool xclip` | no | no | no | no |
| Sandbox VM | needs `qemu-system-x86 qemu-utils ovmf openssh-client` and `/dev/kvm` | no | no | no | no | no |
| Start at sign-in (`--service`, `-Service`) | systemd user service | systemd user service | launchd agent | launchd agent | Startup shortcut | Startup shortcut |

"needs" names the Debian/Ubuntu packages (Homebrew's on macOS); the doctor report gives the command for your system.
On Windows on Arm, a release without an Arm64 download installs the x64 one, which Windows runs emulated.

You can also take the archive for your system from [Releases](https://github.com/abhaymin/prastara/releases);
`QUICKSTART.md` inside takes a few minutes. These downloads run models on the CPU, or (see the table) on any GPU
through wgpu, so they suit small models. The build from source below is the fast path, for NVIDIA cards.

### Coding agents

```bash
am2strata agentrun opencode                      # or claude, codex, pi, qwen, aider, goose, gemini: one run, nothing changed
am2strata agent setup codex --model <id>         # the agent's default from now on (its config backed up)
am2strata agentrun claude --url http://<other-pc>:8000 --api-key ...   # another Prastara
```

Claude Code, Codex, opencode, Pi, Factory Droid, Qwen Code, Aider, Goose and the Gemini CLI (through Prastara's
Gemini API) are set up for you; Oh My Pi, Crush,
Hermes, OpenClaw, Continue, Cline, Kilo Code, Zed and VS Code get the exact block to enter. See
[docs/AGENTS.md](docs/AGENTS.md), or Settings › Connect › Coding agents.

## Build from source (the NVIDIA fast path)

### Requirements

- Linux and an NVIDIA GPU, with the C++/CUDA engines built (`strata`, `strata-poly`, `strata-vision`) and the run
  configs (`strata-*.json`) beside them. By default Prastara looks for both in `~/Development/PolyStrata`, and for
  models in `~/Development/Strata-data`.
- Rust (stable). Optional: `ffmpeg` (video from API clients), `poppler-utils` (PDFs), `bubblewrap` (to run Python
  code from the chat in a sandbox).

### Deploy

Step by step, with ready run configs for Tiel Coder, MiniCPM-V 4.7 and Qwen3.8 Flash Next (Orca):
[docs/DEPLOYMENT.md](docs/DEPLOYMENT.md). In short:

```bash
deploy/build-engines.sh --install                 # the C++/CUDA engines, for RTX 30/50 cards
deploy/pull-models.sh tiel                        # or minicpm, orca, all
deploy/install.sh --host 0.0.0.0 --new-key        # configs in place, a new API key; --service to start at boot
target/release/am2strata-run serve --port 8000 --model tiel
```

### Images, video and speech (the media engine)

```bash
cargo build --release --manifest-path crates/strata-media/Cargo.toml --features cuda,onnx
```

- **Speech to text:** Whisper (large-v3 turbo, small, base) on the CPU or the GPU.
- **Text to speech:**
  - **Parler-TTS mini v1:** a voice described in words, on the GPU.
  - **Chatterbox Turbo** (English) and **Chatterbox Multilingual** (Resemble AI, MIT): the voice of a 5 to 10 second
    clip. They run on the CPU, beside the text model, through ONNX Runtime (the `onnx` feature).
    - Multilingual speaks 20 languages here, Hindi, Spanish and French among them. Chinese, Japanese and Hebrew
      come later.
    - Turbo reads tags such as `[laugh]` and `[sigh]`.
    - The engine loads ONNX Runtime 1.23 when it starts: `sudo apt install libonnxruntime1.23` (Debian/Ubuntu), or
      set `ORT_DYLIB_PATH`. Nothing is downloaded at build time.
    - Measured on a Ryzen 7 7840HS (8 threads): about real time (9.2 s of speech in 10.7 s), 5 GB of RAM at
      peak.
- `POST /v1/audio/speech` takes OpenAI's fields. For Chatterbox it also takes:
  - `voice_audio`: a clip, in base64 or as a data URL;
  - `language`, `exaggeration`, `seed`, `temperature`.
- Speech is spoken in the language of the text:
  - `language` is a code (`es`, `hi`, ...) or `auto`; it is `auto` when left out, and the server finds the
    language from the text;
  - a model that speaks only English hands other languages to Chatterbox Multilingual when it is downloaded, unless
    the request names the model (`"switch_for_language": true` allows it anyway);
  - the answer says what was spoken in `x-strata-language` and `x-strata-model`, and what was found in
    `x-strata-language-found`. A language found but spoken by no model here is read as English; one asked for is
    refused, with the download it needs.
  - The web app's Text to speech has a Language picker (Auto by default), and Read aloud in the chat speaks each answer
    in its own language.
- `voice` names one of the built-in voices (laura, jon, lea, gary). Their clips are made once with Parler.
- Clone only a voice whose speaker has agreed to it.

- **From the command line,** `am2strata-run media` wraps these endpoints — `image/video/speak/song`, `dub/check/produce/job` (one example per action in [docs/MEDIA.md](docs/MEDIA.md)). It writes the file to `--out`, prints a transcript, and finds the server from `--url`/`AM2STRATA_URL` and the key from `--api-key`/`AM2STRATA_API_KEY`.
- **Managing this PC:** `am2strata-run cluster status` / `pair <url> <code>` joins a worker to the cluster; `am2strata-run tune <model>` runs the optimizer (it starts, follows its progress and prints the result); `am2strata-run clients new` / `list` / `revoke` edits client profiles and their keys (a key is printed once and kept nowhere); `am2strata-run memory list` / `add` / `forget` stores facts. Each reads the server from `--url`/`AM2STRATA_URL` and the key from `--api-key`/`AM2STRATA_API_KEY`, prints the answer on stdout, and exits non-zero on a server error.

## Packing tools

The model-preparation tools for the `strata` engine are in Rust too (crate `strata-pack`):

```bash
am2strata-run iq-pack --gguf <model>-00001-of-0000N.gguf --out <pack> --compat-bf16   # a native pack from a GGUF
am2strata-run mtp-fetch fetch --out <mtp>                                             # the MTP draft tensors
am2strata-run mtp-pack --src <mtp> --experts q2_0 --out <mtp>/mtp-q2_0.gguf          # the draft block as a GGUF
am2strata-run mtp-rt --gguf <mtp>/mtp-q2_0.gguf --out <mtp>/rt                        # the draft runtime files
```

## Web app

- **Chat:** several chats kept in the browser; pictures, video (frames cut in the browser) and PDFs; a thinking level.
- **Canvas** beside the chat, following what an answer makes:
  - **HTML:** a sandboxed preview with Preview / Code tabs. A Console tab appears when the page has errors, and can
    send them back to the model.
  - **Flows:** a Mermaid diagram opens by itself when an answer has one. Flow / Source / Sketch tabs (a whiteboard);
    exports to Markdown, PNG, PDF, and GIF for animated flows.
  - **Python:** runs on the server in a bubblewrap sandbox (no network, home folders hidden), only when you click Run.
  - **Links:** links in answers open in the canvas, with an address bar.
- **Monitor:** speed, GPU, VRAM, RAM, the context and the requests, live (pushed over the live channel).
- **Workshop:** merge an adapter, convert to GGUF, quantize, install; generate training data from documents and
  review it record by record. Jobs show their progress and keep running if you leave the tab.
- **Computer:** the desktop computer use works on, live, with Take control, copy and paste; and the sandbox VM's
  panel: start, pause, save, its apps, a terminal, ad filtering and settings.
- **API calls:** every request's input, output, reasoning and timings.
- **Settings:**
  - models: switch, unload, download from Hugging Face with or without a token;
  - the model's run config, chat defaults, server and access, MCP tools, connect;
  - secure connection (HTTPS and wss), clients and API keys with their usage;
  - computer and browser use: presets, modes (including the sandbox VM), allowed apps and sites;
  - browser use for every API and MCP client: forms, scraping into datasets, maps, site tests ([docs/BROWSER-USE.md](docs/BROWSER-USE.md));
  - appearance: light, dark or system theme, and an accent colour.

## What works

`am2strata` runs every model that has a run config (a `strata-*.json` file) behind one address and switches
between them, driving the native C++/CUDA engines (`strata` for Orca / Qwen3.8, `strata-poly` for Tiel Coder,
MiniCPM-V and the others) over their line protocol.

| Area | State | Checked against |
| --- | --- | --- |
| Tokenizer, chat template, request normalization (OpenAI and Anthropic), quoted special tokens, prompt ids | done | Golden files recorded from the reference Python implementation: 12 template cases, 16 tokenizer cases and 30 whole requests per model, all identical |
| Output parsing: reasoning, tool calls, streamed tool arguments, quoted `</think>`, calls in code or reasoning | done | 164 recorded parser runs, all identical |
| Tool-call formats GLM, Gemma 4, DeepSeek V4 (DSML), LFM2; gemma4 and deepseek-v3 tokenizers; per-format stop tokens and prompt rules | done | recorded parser runs; synthetic tokenizers recorded from the Python tokenizer (no such model installed here) |
| OpenAI Responses `/v1/responses` (stateless, typed SSE events, namespace and custom tools, encrypted reasoning replay) | done | mock engine; live: Orca |
| Thinking budgets (with answer room), `tool_choice` forcing a call, preserve_thinking, reasoning_close_retry, reasoning_loop_recovery, repeat stop | done | mock engine; live: budget and forced call on Orca |
| MCP tools (stdio and Streamable HTTP servers from the run config, `/mcp`, tool rounds for the web app's `strata_mcp`) | done | mock MCP server |
| Monitor (`/metrics`: request history, totals, live tok/s, GPU/CPU/RAM/disk series), `/metrics/prometheus`, `/v1/status` | done | mock engine; live |
| Hugging Face pull (`am2strata-run pull`: token optional, split shards, mmproj, resumable, SHA-256 checked; tokenizer extracted in Rust; run config written when an engine runs the architecture; new models listed without a restart) | done | live: LFM2-8B-A1B (lfm2moe) pulled, loaded in 9 s, 340 tok/s; extractor byte-identical to the reference one on Tiel and MiniCPM-V |
| Shared chat settings (`/settings`), run-config view (`/config`), config `sampling` block (merged key by key) | done | mock engine |
| OpenAI `/v1/chat/completions` (stream and not, tools, images), `/v1/models` | done | live: Orca, Tiel Q6, MiniCPM-V |
| Anthropic `/v1/messages` (stream and not, thinking, tool_use), `/v1/messages/count_tokens` | done | live |
| Images (image encoder process, cache, `GENI`), complex documents | done | live: invoice and purchase order fields exact |
| Video | as frames: MP4/H.264 is decoded by the media engine itself (no ffmpeg); other formats use ffmpeg when installed; frames sent as images always work | mock engine (the Rust path), the engine's own decode test; live (frames) |
| Model switching (`/api/models/load`, `/unload`, web picker) | done | live: Orca, MiniCPM-V, Tiel Q6 |
| Web app (`web/`) | done: chat, model picker, settings, monitor polling | live in a browser |
| Clusters: workers paired by a 6-digit code, mutual TLS 1.3 with pinned certificates, whole requests routed to a worker ([setup guide](docs/CLUSTER.md)) | done (routing; one model split across machines is not built) | two servers on one machine; live: a Mac mini M4 worker paired with the Linux PC over Tailscale |
| Stop strings, model-card default sampling, `fit_max_tokens` | done | live |
| Workshop: convert (HF Llama-family to GGUF), quantize (Q8_0, Q6_K, Q5_K, Q4_K, Q4_0), merge LoRA (PEFT and Unsloth, rsLoRA, MoE expert adapters), install | done | byte for byte against llama.cpp's converter and `llama-quantize --pure` on fixture models; merge against a PyTorch reference |
| Workshop: training data from documents (Q&A, chats, more-like-these; dedupe, judge pass, dataset card, review and edit) | done | mock server; live: 6 of 6 grounded pairs from a doc page on Tiel Coder Q8 |
| Sandbox VM for computer use (Debian 13 under QEMU/KVM; app catalog, ad filter, VPN tools; pause and save when idle) | done, Linux x86_64 | a real VM on the test PC: boot 11 s, restore under 1 s, about 0.9 GB idle; sign-ins inside it are not tested |
| Computer tab (live desktop, take control, clipboard) | done, Linux | integration test over WebSocket; a browser by hand |
| HTTPS and wss (self-signed, own certificate, Tailscale), HSTS only when plain HTTP redirects | done | integration tests; live with a Tailscale certificate |
| API keys made at run time, with usage per key and per model | done | integration tests; live |
| Live channel `/v1/live` (pushes, requests over the socket, cancel) | done; the web app's chat streams over it (HTTP when not connected) | integration tests over ws and wss; live |
| Installers and downloads for six platforms; `am2strata-run doctor` | done | built, installed, run and removed on GitHub's runners for each platform |
| Regression suite (route contracts, response shapes, bug classes) and `am2strata-run regression` | done | CI; 20 of 20 checks against the live server |
| Browser use for every client: forms, scraping into datasets, maps, site checks and tests; targets server, own Chrome, sandbox VM; Browser tab, CLI, `/v1/mcp/browser` ([docs/BROWSER-USE.md](docs/BROWSER-USE.md)) | done (after v0.1.8) | live tests on a real Chrome in CI; used by Prastara to publish its own videos |
| Media: images, video (chained past one clip), speech, songs, productions, dubbing, checks ([docs/MEDIA.md](docs/MEDIA.md)) | done; video productions, MP3 and the video checks without ffmpeg are not ([GAPS-PLAN](docs/GAPS-PLAN.md)) | live on the RTX 5060 Ti |
| Client profiles: a key picks the tools ([docs/CLIENTS.md](docs/CLIENTS.md)) | done; editing in Settings is not | integration tests |
| Hardware adaptation | GPU detection; refuses an engine not compiled for the card (with the fix); image encoder on the CPU below 15.5 GB of VRAM; encoder started before the engine so its VRAM is set aside | live on the RTX 5060 Ti |

Live numbers on the RTX 5060 Ti 16 GB (warm, greedy, thinking off): Tiel Coder Q6 104-106 tok/s median through
this server, with 3,713 experts in VRAM; Orca's engine came up with an expert cache of 3,985 slots (8.27 GB).

GPU builds: the C++/CUDA engines on the developer's PC are compiled for sm_86 and sm_120 (RTX 30 and RTX 50
cards). Only the RTX 5060 Ti has been tested; an RTX 3060 should run the same build, but it has not been tried.
Prastara refuses an engine that is not compiled for the card, and says how to rebuild it.

## Tested on

Everything above, the demo videos included, was built, tested and recorded on one PC. That PC also runs
Prastara day to day, as a user service that starts at boot.

| Part | What it is |
| --- | --- |
| CPU | AMD Ryzen 7 7840HS (8 cores, 16 threads), with Radeon 780M graphics (not used) and an XDNA NPU (not used yet) |
| RAM | 64 GB (about 60 GB visible to Linux; the integrated graphics keep the rest) |
| GPUs | 2 × NVIDIA GeForce RTX 5060 Ti 16 GB (Blackwell, sm_120): one on OCuLink, one in a USB4 dock |
| Storage | 2 TB NVMe SSD (WD Blue SN580) |
| OS | Ubuntu 26.04.1 LTS, Linux 7.0 |
| NVIDIA | driver 595.99.02 (CUDA 13.2), CUDA toolkit 13.1 |
| Rust | 1.93.1 |
| ONNX Runtime (for Chatterbox) | 1.23.2, Ubuntu's `libonnxruntime1.23` |

How it runs there:
- **Server:** `am2strata --host 0.0.0.0 --port 8000 --models-dir <the folder with the run configs> --api-monitor`, behind an
  API key, so other machines on the network can use it.
- **Default model:** Cyber-Tiel Coder 35B-A3B UD-Q8_K_XL through the `strata-poly` engine, its layers split
  across both cards.
- **Media engine:** built with `--features cuda,onnx`.

Measured there, in normal use:

| What | Result |
| --- | --- |
| Tiel Coder Q8, split across both cards, in the web app | about 68 tokens/s |
| Tiel Coder Q6 on one card | 104-106 tokens/s (median, warm, greedy, thinking off) |
| An image with Z-Image Turbo, 1024×1024, one card | about 80 s |
| An image with Qwen-Image | 186 s, its stages split across both cards (peak 8.7 GB on one, 10.7 GB on the other); on one card it ran out of memory |
| Speech with Chatterbox Turbo (ONNX), on the CPU beside the loaded text model | about real time (9.2 s of speech in 10.7 s, 8 threads); 5 GB of RAM at the peak, while loading |
| Speech to text with Whisper large-v3-turbo, on the CPU | 5 GB of RAM at the peak |

Not tested yet on real hardware: macOS and Windows (the downloads are built for them, and the tests run there in
CI), AMD and Intel GPUs, RTX 30 cards, and PCs with a single card under 16 GB. Reports from other machines are
welcome in the [issues](https://github.com/abhaymin/prastara/issues).

## Not yet

- **Media in the downloads:** image, video and voice generation come only with a build from source
  (`crates/strata-media`); the release downloads do not hold the media engine (its audio and video codecs have
  their own terms, see NOTICE). Images and video need an NVIDIA card (the `cuda` feature); speech to text and text
  to speech also run on the CPU, slowly for speech out. Tested on Linux only.
- **Parallel slots and replicas:** not supported yet. Prastara runs one request at a time on a model, and the
  others wait in its queue (a paired cluster worker can take one).
- **Training in the Workshop:** LoRA training of Llama-family models (Llama, Mistral, Qwen) works from the command
  line on the CPU (`am2strata-workshop train`, with `profile` and `autopilot` to fit the machine, and `soup.yaml`
  import). Not yet: a Train card in the Workshop tab, GPU training, QLoRA (4-bit base) and MoE expert adapters.
- **Outside Linux:** the Computer tab's desktop and the sandbox VM are Linux-only (the VM needs an x86_64 PC with
  KVM). On Linux arm64, Intel Macs and Windows Arm64 the Rust engine runs on the CPU only.

## Use

```sh
cargo run -q --release --bin am2strata-run -- test                          # the whole test suite (no GPU)
cargo run -q --release --bin am2strata-run -- serve --take-over --port 8000 # foreground; a running strata-orca service is stopped meanwhile
cargo run -q --release --bin am2strata-run -- temp-service --port 8000      # temporary user service; a stopped strata-orca service returns after it
cargo run -q --release --bin am2strata-run -- stop-temp-service
cargo run -q --release --bin am2strata-run -- install --port 8000           # the boot service (takes the place of a strata-orca unit, if there is one)
cargo run -q --release --bin am2strata-run -- uninstall                     # remove it (a strata-orca unit is enabled again)
cargo run -q --release --bin am2strata-run -- pull LiquidAI/LFM2-8B-A1B-GGUF               # list its quantizations
cargo run -q --release --bin am2strata-run -- pull LiquidAI/LFM2-8B-A1B-GGUF --quant Q4_K_M  # download + run config
# live GPU tests against a running server
STRATA_LIVE_URL=http://127.0.0.1:8000 STRATA_LIVE_KEY=... cargo test -p am2strata --release --test live -- --ignored --test-threads=1
```

Golden files are recorded from the reference Python implementation (a PolyStrata checkout) with:

```sh
~/Development/PolyStrata/.venv/bin/python tools/reference-polystrata/make_golden.py
```

The engine protocol is written down in [docs/PROTOCOL.md](docs/PROTOCOL.md).

## Support

Prastara is free and open source. If it is useful to you, you can support its development through
[GitHub Sponsors](https://github.com/sponsors/abhaymin). Thank you.

## Credits

Prastara includes and derives from code of [Strata](https://github.com/Niko1221/Strata) and
[PolyStrata](https://github.com/VecSzn/PolyStrata), both MIT (Copyright (c) 2026 Niko1221 and the Strata
contributors): parts of the server, the tools and the web app, and the C++/CUDA engines, which are built from
PolyStrata's source. Their licence text is in [web/LICENSE-PolyStrata.txt](web/LICENSE-PolyStrata.txt).

Thanks to [Unsloth](https://github.com/unslothai/unsloth) (Apache-2.0) for showing how one command can set up many
coding agents on one local server: `unsloth start` with its many agent and model options is the model for
`am2strata-run agent` / `agentrun` and Settings › Connect (written from scratch here; no Unsloth code is used).
Prastara also works as an endpoint for Unsloth Studio and `unsloth start`, and the Workshop merges Unsloth's LoRA
adapters and writes training data in the `messages` format Unsloth reads.

Vani, the voice studio tab, was inspired by the feature list of [VoiceStudio](https://github.com/debpalash/VoiceStudio)
(AGPL-3.0); Vani is written from scratch in Rust and uses none of its code, text or assets.

Vani's Indic voice engine Maya 2 Native (Apache-2.0) speaks through the Mimi codec by
[Kyutai](https://huggingface.co/kyutai/mimi), licensed CC-BY-4.0.

The skills build on open-source work, each credited in [NOTICE](NOTICE) with its licence:
- [Hallmark](https://github.com/Nutlope/hallmark) (MIT): the design skill against generic AI-looking pages.
- [Humanizer](https://github.com/blader/humanizer) (MIT): the writing skill against AI-writing tells.
- [Impeccable](https://github.com/pbakaus/impeccable) (Apache-2.0): the design vocabulary and its antipattern catalog.
- [Diagram Design](https://github.com/cathrynlavery/diagram-design) (MIT): the editorial diagram skill and its style.
- [last30days](https://github.com/mvanhorn/last30days-skill) (MIT): the idea of the last-30-days research skill.
- [Scrapling](https://github.com/D4Vinci/Scrapling) (BSD-3-Clause): the ideas behind selector extraction and adaptive re-finding.

The other third-party work that Prastara bundles, links or ports (Mermaid, the Outfit font, mold, the ggml
quantizers, ACE-Step, Chatterbox, Parler-TTS and more) is listed with its licences in [NOTICE](NOTICE).

## License

MIT, see [LICENSE](LICENSE) and [NOTICE](NOTICE).

One part has its own licence: the model pack format (`crates/am2pack`, the Kosha `.kosha` files) is AGPL-3.0-only, see
[crates/am2pack/LICENSE](crates/am2pack/LICENSE). It is a cargo feature that is on by default, and a binary built with
it is distributed under the AGPL's terms. Build with `--no-default-features` for an MIT-only binary without packs.
