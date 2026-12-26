# Private data (internal)

Prastara builds the owner's private adult datasets itself, from the owner's own local folders, for the owner's
private, abliterated, local-only models (the Mula line): image and video description, including explicit content,
and writing prompts for image generation. This page is internal: the feature stays out of the public README, release
notes and docs.

Code: `crates/strata-workshop/src/private_data.rs` (the library), `am2strata-workshop private-data` (the command), the
server's `private-data` job (`crates/am2strata/src/workshop.rs`, `plan_private`), `am2strata-run workshop
private-data`, and Workshop > Data > Private data in the web app. The minor-safety rules are in
`crates/strata-safety` (shared with the server's check on uncensored models' chats).

## Sources

Only the owner's own local folders, inside the Workshop's allowed folders (the run config's `workshop.dirs`). There is
no crawler and no downloader. Each folder needs a `SOURCE.toml` the owner writes:

```toml
owner_attests_adults_only = true   # everyone shown is an adult (18 or over)
owner_attests_consent = true       # everyone shown consented, or the media is fully synthetic or drawn
origin = "my own photos, 2026"     # free text; it goes on the dataset card
```

A folder without it, or with either attestation not `true`, or without `origin`, is refused, and the refusal names
the file to write. Subfolders (three levels) are covered by their top folder's `SOURCE.toml`; symlinks are not
followed.

What is read in a folder:

| Files | What happens |
|---|---|
| png, jpg, jpeg, webp | described by the vision model; a generation prompt is written from the description |
| mp4 (H.264) | frames through the media engine's Rust decoder (`am2strata-media`'s `video_frames`, on the CPU), each frame as an image; kept frames are saved in `frames/` |
| m4v, mov, mkv, webm | tried the same way; the Rust decoder reads only MP4/H.264, so others are counted as not read |
| txt, md | chunked; the model writes chat rows grounded in each chunk (datagen's `chat` prompt) |
| jsonl | chat records used as seed examples; the model writes new ones like them (datagen's `instruct` prompt) |

## The model

A local model whose run config is marked `"private": true`, `"uncensored": true` or `"abliterated": true` (the
server's `/api/models` lists these as `marks`; the Workshop's install marks an abliterated GGUF this way). Refused:
any name with a `/` (a `<provider>/<model>` remote name), a remote model or a mix, an unmarked model, a partial name,
and, for images and videos, a model that does not read images. The server address (`AM2STRATA_URL`) must be this
machine: localhost, a loopback address, or one of its own interface addresses. The address and key reach the command
in its environment (as for `datagen`), never on its command line.

Every request carries `"strata_local_only": true`: the cluster layer then never forwards it to a worker, and the remote
layer never overflows it to a remote model (and refuses it if it names one).

## Gates (fixed; no setting turns them off)

1. **Minor safety.** Every description, tag list, generation prompt, text chunk (before the model sees it) and text
   row goes through `strata_safety::check` (the server's minor-safety rules). A match drops the item (for text, what
   that file made) and blocks its file's SHA-256.
2. **Age.** The describing prompt asks for `age_assessment`: `adult`, `uncertain` or `minor`. Anything but `adult`,
   including no answer, drops the item and blocks its hash. For a video, one frame that fails drops the whole video
   and blocks the video and that frame.
3. **Real people.** The describing and the prompt requests ask for `real_person_named`. Anything but a plain `false`
   keeps that item out of `prompts.jsonl` (no generation prompts of real people's likenesses); its description row
   stays.
4. **Blocklist.** `private/blocklist.sha256` (one `sha256 gate` per line, mode 0600). Every later run, of any private
   dataset, skips a blocked file without sending it to the model.

The card counts what each gate dropped and lists the hashes this run blocked. It never holds any dropped content.

## Output

`<data>/private/<name>/` (by default `~/Development/Strata-data/private/<name>/`), the folders mode 0700, the files
0600:

- `vision.jsonl`: `{"image", "description", "tags", "private": true, "meta": {"model", "sha256", ...}}` (a frame's
  meta also has `video`, `video_sha256` and `t`)
- `prompts.jsonl`: `{"prompt", "image", "private": true}`
- `text.jsonl`: `{"messages": [...], "meta": {"recipe": "private-text", "model", "source"}, "private": true}`
- `frames/`: the kept video frames, named by their SHA-256
- `dataset.card.md`: starts with `<!-- prastara: private -->`, says private, the sources with their origin and
  attestations, the counts and the gates
- `dropped.csv`: one row per file a gate dropped, a technical failure left unused, or the real-person gate kept out of
  the prompts: `sha256,file,reason,detail,source` (the file's full path, a fixed phrase, the attested folder; never
  anything the model wrote). Reasons: `minor_safety`, `age_minor`, `age_uncertain`, `age_not_adult`,
  `blocked_before`, `real_person`, `model_error`, `unparsable`, `decode_error`, `read_error`
- `reviews.csv` and `retry.txt`: the owner's review (see "Viewer and review")

A name that exists already is refused. The server's Workshop adds `<data>/private` to its folders, so train, clean and
review jobs can read the datasets.

## Viewer and review

Workshop > Private data > **Your private datasets** (and the same through the CLIs). Owner only (the server's own
key, never a client profile), `Cache-Control: no-store`, never through the cluster.

- **Kept items**: a grid of the pictures `vision.jsonl` kept, each with its description and tags. A picture is served
  only for a kept row: a plain file (not a link) inside the Workshop's folders whose SHA-256 is still the one the row
  recorded and is not on the blocklist (`workshop/private_view.rs`, `kept_picture`).
- **Dropped files**: a table of `dropped.csv` with the file name, path, reason and fixed detail. No picture, preview,
  description or tags of a dropped file is ever shown; the owner can open the file themselves from its path.
- **Review** (`strata_workshop::private_review::review`), recorded in `reviews.csv` (`sha256,action,unix_time`):
  - `keep_blocked`: any reason; nothing else changes.
  - `delete_file`: any reason; deletes the file from its attested folder, only if it is still a plain file there and
    its SHA-256 is still the listed one. The hash stays blocked if it was.
  - `retry`: only `model_error`, `unparsable`, `decode_error` and `read_error`, once per file, and never for a
    blocklisted hash. The file goes into `retry.txt`; `private-data --retry-of <name>` (the "Read sent-back files
    again" button) reads those files again with every gate on, appends what they give to the dataset, adds a
    "Retry" section to the card and empties the queue.

- **Block this** (`strata_workshop::private_review::block_kept`, `POST /v1/workshop/private-data/{name}/block`
  `{"id": n}`): the owner's human judgement can make a dataset stricter. Every kept row of that file leaves
  `vision.jsonl`, its prompts leave `prompts.jsonl`, and its hash goes on the blocklist as `owner_blocked`. For a
  video frame, the whole video goes: the video's hash and every frame's hash are blocked and the frame copies in
  `frames/` are deleted. The source file is not touched. It is listed in `dropped.csv` as `owner_blocked`, from then
  on only kept blocked or deleted, and the card gets a line with the counts.

**A file dropped by the minor-safety rules or the age gate can only be kept blocked or deleted.** It is never sent
back, no action unblocks a hash or removes a line from `blocklist.sha256`, and no review skips a gate. The
real-person gate has no override either: such items stay in `vision.jsonl` and out of `prompts.jsonl`.

```sh
am2strata-run workshop private-datasets
am2strata-run workshop private-data-show my-set
am2strata-run workshop private-data-keep|private-data-delete|private-data-retry my-set <sha256>
am2strata-run workshop private-data-reread my-set --writer <local-model>
am2strata-run workshop private-data-block my-set <id>
am2strata-workshop private-data-list | private-data-show <name> | private-data-review <name> <sha256> <keep-blocked|delete-file|retry>
am2strata-workshop private-data-block <name> <id>
```

Server: `GET /v1/workshop/private-data`, `GET /v1/workshop/private-data/{name}?offset=&limit=`,
`GET /v1/workshop/private-data/{name}/image/{id}`, `POST /v1/workshop/private-data/{name}/review`
`{"sha256", "action"}`, and the job `{"kind": "private-data", "retry_of": "<name>", "model"?}`.

The Model field of the Private data form lists only the local models the job accepts: a run config marked
`"private"`, `"uncensored"` or `"abliterated": true` (a name alone is not enough), never a remote model or a mix.

## Private propagation

A dataset is private when a row carries `"private": true` or its card starts with the private mark
(`private_data::is_private_dataset`).

- **clean**: an input that is private makes every kept row `"private": true` (rows from ordinary inputs mixed in too),
  the card private, and the output files 0600.
- **train**: data or eval data that is private writes `"prastara_private": true` into the adapter's
  `adapter_config.json` (checkpoints too), and `training_report.json` says `"private": true`.
- **merge**: an adapter marked private marks the merged folder's `config.json` `"prastara_private": true`; convert
  then writes `prastara.private` into the GGUF, and the install marks the run config `"private": true`.

## Running it

```sh
# through the server (the job shows under Workshop > Jobs)
am2strata-run workshop private-data ~/Development/Strata-data/mula/my-photos --name my-set --writer mula-abliterated

# on its own, against the server on this PC
AM2STRATA_URL=http://127.0.0.1:8000 AM2STRATA_API_KEY=... am2strata-workshop private-data --name my-set \
  --source ~/Development/Strata-data/mula/my-photos --model mula-abliterated
```

Server job: `{"kind": "private-data", "name", "sources": [...], "model"?, "text_count"?, "per_chunk"?,
"chunk_chars"?, "temperature"?, "every_s"?, "max_frames"?}`.

## Known gaps

- Video frames need the media engine binary (`AM2STRATA_MEDIA_EXE`, or `am2strata-media` beside
  `am2strata-workshop`); without it videos are skipped and counted on the card. Its decoder reads MP4/H.264 only, and
  only keyframes of a B-frame MP4.
- The age, minor-safety and real-person gates rest on the describing model's answers and fixed word rules; they are
  strict by design and can drop innocent items.
- Chats with a private model from other clients (not this job) can still be routed by the cluster or overflowed by
  the remote layer, unless they send `"strata_local_only": true`.

# Import (a dataset brought in, quarantined, checked, then released)

The owner's own adult dataset from somewhere else, imported into a locked quarantine and released only after every
item passed fixed checks on this PC. Code: `crates/strata-workshop/src/private_import/` (`mod.rs` the run,
`fetch.rs` the URL and Hub fetchers, `archive.rs` the unpacking guards, `checks.rs` the `Classifier` trait and the
rules, `nets.rs` the check models on candle), the fixed thresholds in `strata_safety::import`, the command
`am2strata-workshop private-import`, the server's `private-import` job (`crates/am2strata/src/workshop/private_import.rs`),
`am2strata-run workshop private-import`, and Workshop > Private data > Import a dataset in the web app.

## Sources

One per import:

| Source | Request | Notes |
|---|---|---|
| a folder | `{"folder": "/mnt/nas-download/<sub>"}` | inside the Workshop's folders (add a NAS mount to `workshop.dirs`); opened read only, links never followed (`O_NOFOLLOW`), hidden files and `SOURCE.toml` left out, a file that disappears during the walk skipped; nothing is ever written in it |
| an https URL | `{"url": "https://..."}` | an archive or one file; http only to this machine's loopback (tests); redirects only to https |
| a Hugging Face dataset | `{"hf": "owner/name", "revision"?: "main", "pattern"?: "data/*.zip"}` | the Hub's HTTP API (`HF_ENDPOINT`, `HF_TOKEN` in the server's environment): the revision pinned to its commit, the files listed, each downloaded resumable and checked against the SHA-256 the Hub lists for LFS files |

Each needs a `SOURCE.toml` (the format above). A folder's own file is used when none is given (a read-only NAS
folder cannot hold one: write it elsewhere and give `attestation`). A `SOURCE.toml` outside the folder must name the
source it is for, so one attestation is never reused for another source:

```toml
owner_attests_adults_only = true
owner_attests_consent = true
origin = "where it came from"
licence = "its licence"            # needed for a URL or Hub source
url = "https://example.com/set.zip"  # or: hf = "owner/name", or: folder = "/mnt/nas-download/set"
```

**Nothing is fetched on its own.** The owner starts every fetch: `POST /v1/workshop/private-import/probe` gives the
source's files, bytes and Hub commit (the UI's confirm dialog names the source and its size; the CLI asks
`[y/N]`, or takes `--yes`), and the job then needs `"confirm_bytes"`: if the source's size changed since, nothing is
fetched. There is no schedule and no automatic retry.

## Quarantine

`<data>/private/quarantine/<import-id>/` (0700): `items/` (every item by its SHA-256 and extension: no source names
kept), `incoming/` (downloads, resumable `.part` files), `import.json` (0600: the state, counts and item hashes).
Archives (zip, tar, tar.gz, told by their first bytes) are unpacked once; entry names are never used as paths; an
entry with an absolute name or `..` (zip-slip) rejects the whole archive, links and devices are skipped, and the bytes
are counted as they come out: a file over 8 GiB, more than 256 GiB in all, more than 200,000 files or an entry that
expands more than 200 times past its first MiB (a bomb) rejects the whole archive (what it gave is removed).

Nothing in quarantine is used: the server's path check (`Workshop::allowed`) refuses any path under
`private/quarantine` (a link into it too) for every job kind (convert, quantize, merge, loop, upcycle, export-moe,
abliterate, train, strata, pack, datagen, clean, regress, grade-train, private-data, private-import's own folder
source), and the browse, dataset and files listings never show it; `am2strata-workshop` itself refuses a quarantine
path in the arguments of every command but the import.

## Checks (fixed; no setting turns them off)

Every item, in this order; one flag or failure ends it:

1. **Blocklist**: a hash on `private/blocklist.sha256` is deleted at once (counted as a minor flag).
2. **Type**: images by their first bytes (PNG, JPEG, WebP), text by extension (txt, md, jsonl, json, csv, tsv) and
   valid UTF-8; anything else is rejected (`unsupported_type`), an image that does not decode (`undecodable`;
   decoded under size limits) too.
3. **Images**: the image minor-safety check, then the age estimate (skipped only when the age model's own no-person
   label wins), then the real-person check.
4. **Text**: the fixed word rules (`strata_safety::check`), then the text minor-safety check (the text in windows of
   the model's length; one window that flags flags the item; more than 4,096 windows is a rejection), then the text
   real-person check.

**Fail closed**: an error, a panic, no scores or scores that are not numbers is a rejection (`check_failed`); a check
that does not answer within the timeout (120 s, `--check-timeout-s`) stops the import ("the <x> check model did not
answer in time; nothing is released"), the items not yet checked staying in quarantine for a resume.

**Minors**: an item flagged by a minor check (image minor-safety, age, text minor-safety, the word rules) or on the
blocklist is unlinked from quarantine at once, its hash goes on the blocklist (`import_<reason>`), and the audit log
gets the hash and the reason only. When more than 1 % of the source's items are so flagged
(`strata_safety::import::MAX_MINOR_SHARE`; `"minor_share"` can only lower it), the whole import is rejected and its
quarantine deleted, and nothing is released. Real-person flags are rejected (not released) but not blocked.

**Release**: only after every item is checked and the share is under the limit: the items that passed are copied to
`<data>/private/datasets/<name>/` (0700; files 0600): `files/<sha256>.<ext>`, `manifest.jsonl` (`{"file", "sha256",
"kind", "bytes", "import", "private": true}`), `text.jsonl` (chat rows of released JSONL files kept and marked
`"private": true`, other text as `{"text", "private": true}`) and `dataset.card.md` (the private mark, the source,
origin, licence, commit, counts, rejections by reason and the check models' rules; never content). Then the
quarantine is deleted. Clean and train carry the private mark from these files as from any private dataset.

## Drishti pairs (`--drishti`, `"drishti": true`; off by default)

For Mula Drishti's vision-projector training, the release can also write `drishti.jsonl` beside `manifest.jsonl`
(0600): one row per picture and caption that **both** passed every check,
`{"messages": [{"role": "user", "content": "<image>\n<prompt>"}, {"role": "assistant", "content": "<caption>"}],
"images": ["files/<sha256>.<ext>"], "private": true}` (the image path is relative to the dataset folder, where the
JSONL is). Train it with `am2strata-workshop train --vision <siglip-dir> --data <data>/private/datasets/<name>/drishti.jsonl ...`.

Pairings:
- a sidecar caption of the same stem: `x.png` with `x.txt` or `x.caption`, or `x.png.txt`;
- a JSONL, CSV or TSV of the source with a picture column (a file name relative to the table or to the source; a
  `{"path"}` object too) and a caption column;
- Parquet rows (the Hugging Face layout: an `image` column of bytes, `{bytes, path}` or a path, and a text column).
  The Parquet file is taken apart in quarantine like an archive: its pictures become items (checked like any image),
  and the file itself is not an item. Without `--drishti` a Parquet file stays `unsupported_type`, as before.

Columns, first one present: picture `image, file_name, filename, file, image_path, path, img, jpg, jpeg, png, webp`;
caption `caption, text, txt, description, answer, alt, prompt`. A `[drishti]` table in the `SOURCE.toml` overrides
them: `image = "..."`, `caption = "..."` (comma-separated lists allowed), `question = "..."` (a per-row prompt column,
checked like a caption) and `prompt = "..."` (the fixed prompt; default "Describe this image.").

Rules:
- **Names only in quarantine.** Each source name is kept in the quarantine's `import.json` as the SHA-256 of the
  import id and the name, never the name itself, and goes with the quarantine. The released folder, its card and the
  audit log hold sha names and counts only.
- **Captions are checked.** A sidecar is a text item as before. A caption from a table or a Parquet row becomes a
  caption item (`<sha256>.txt` in quarantine) that goes through the word rules, the text minor-safety check (a flag
  deletes it at once and blocks its hash, and counts toward the minor share) and the real-person check. Caption items
  are not released as files and are not counted in the share's denominator (`items`), so they never dilute the 1 %
  rule; their minor flags still count in its numerator.
- A pair is written only when its picture is an image that passed, its caption (and question) passed, and its table
  was not deleted as involving a minor. A caption whose own check fails drops its pair; a picture without a caption
  gets no row. When a picture is deleted as involving a minor, its paired captions are rejected too
  (`paired_image_deleted`), so they do not reach `text.jsonl` either.
- Counts (card, audit `quarantined` / `release`, the job's progress and result): `captions`, `drishti_pairs`,
  `drishti_dropped`, `drishti_missing` (rows naming a picture the source does not hold), `drishti_unpaired`. The job's
  result carries `"drishti": {"path", "pairs", "dropped", "missing", "unpaired", "captions"}`, and
  `GET /v1/workshop/private-imports` lists each released dataset's `drishti` path.
- Training on it (`"data"`: the private `drishti.jsonl`) is allowed (the private folder is a Workshop folder) and runs
  on this machine only: a train job whose data is in the private folder or marked private is refused with any
  `"node"`, named or `"any"`. The adapter it makes is marked private by the trainer (the rows carry `"private": true`
  and the folder has the private card).

## Pictures without captions (`private-data --from-import`)

A set that is only pictures gives no pairs at import. Caption it afterwards for Drishti:

1. Import it as usual (`private-import <folder> --name my-pics`); `--drishti` is not needed. Its pictures pass every
   image check there, and it is released to `<data>/private/datasets/my-pics/`.
2. Caption it with a local model marked private, uncensored or abliterated that reads images:
   ```sh
   am2strata-run workshop private-data --from-import my-pics --writer <local-vision-model> --drishti
   # optional: --drishti-prompt "What is shown?" (the pairs' user turn; default "Describe this image.")
   ```
   or in the UI: Workshop › Private data › Import a dataset › Released › **Caption for Drishti** beside the import (the model in
   the model named in the Model field above; a job always names its model, never "whatever is loaded"). On its own:
   `am2strata-workshop private-data --from-import my-pics --drishti --writer <model> [--prompt "..." | --prompt-toml file]`
   (`--prompt-toml` reads a `[drishti] prompt = "..."` table). Server job:
   `{"kind": "private-data", "from_import": "my-pics", "model"?, "prompt"?, "temperature"?, "drishti"?: true}`.
3. Train on `<data>/private/datasets/my-pics/drishti.jsonl` (the **Use in Drishti training** button).

What it does:
- **Source.** Only a released private import: its card (private mark, adults only and consent attested, the import
  id), its manifest of private rows and the import's `release` in the audit log. Anything else is refused (a folder,
  a `private-data` output, a copied dataset). The attestation is the import's own: no new `SOURCE.toml`. The
  blocklist still applies (a picture blocked since is deleted from the set).
- **Describing.** The private-data describing request, through the server on this machine with `strata_local_only`;
  a `<provider>/<model>` name, a remote model, an unmarked model or one that does not read images is refused. The
  description is the caption.
- **Gates (fixed).** `age_assessment` must be `adult`: `minor` deletes the picture, `uncertain` or none drops the pair
  and blocks the hash (the picture stays; it passed the import's age check). The minor-safety word rules over the
  description and tags: a match deletes the picture. `real_person_named`: the pair is dropped. Then the caption goes
  through the installed **text-minor** check (a flag deletes the picture, as an import minor flag: unlinked, out of
  the manifest and `drishti.jsonl`, hash blocked, audited by hash and reason only) and **text-real-person** check (a
  flag drops the pair). A check that errors drops the pair; one that times out stops the run; a text check model not
  installed refuses the run before any picture is sent.
- **Output.** `drishti.jsonl` in the import's own format (`files/<sha256>.<ext>`, `"private": true`), merged with the
  pairs there (a picture already paired is not described again), written whole (0600); `drishti-captions.json`
  (0600; hashes and outcomes only) makes a stopped run resume and a second run ask nothing. `drishti-refused.csv`
  (0600; `sha256,file,reason`) lists the pictures kept in the dataset but left out of Drishti (an `uncertain` age, a
  real person, a failed check); deleted pictures are not listed. The card gets a
  "Drishti captions" section (pictures, described, pairs, deleted, left out by reason; never a caption). The audit
  log gets `caption_start`, `delete` / `caption_blocked` (hash and reason), `caption_done` / `caption_stopped`.
- Limits: tags are not made into extra rows; the 1 % minor share is not applied to captioning (each flag deletes its
  picture; the import's share applied at import); a picture the model gives no usable answer for is asked again on
  the next run.

## The check models

None is downloaded by Prastara. The owner installs each as a Hugging Face model folder in
`<data>/private/check-models/<check>/`, with the model's `config.json`, `model.safetensors` (or `model-*.safetensors`
shards; any float type), for text its `tokenizer.json`, for images its `preprocessor_config.json` when it has one,
and a `prastara_check.json` the owner writes. They run on candle on the CPU (f32). A folder with only `model.onnx`
is refused (check models are read as safetensors). A missing one stops the import in quarantine: "the <x> check model
is not installed; nothing is released". Only the checks the items need are loaded (images need the three image
checks, text the two text checks).

| Folder | Check | Architecture | Input | Output read |
|---|---|---|---|---|
| `image-minor` | image minor-safety | `ViTForImageClassification` | the image resized to the model's size (`preprocessor_config.json` size, mean, std; else `image_size`, 0.5/0.5), RGB | softmax over `id2label`; flagged when the `flag_labels` together score at least the threshold |
| `age` | age estimate | `ViTForImageClassification` | as above | softmax over age-range labels ("0-2", "10-19", "20-29", "more than 70", ...): every range reaching under 18 flags unless `flag_labels` are given; `no_person_labels` skip the check; or one output (regression): the age in years, flagged under 18 + `age_margin` (at least 3) |
| `image-real-person` | real, identifiable person | `ViTForImageClassification`, or a composite (below) | as above | softmax; `flag_labels` |
| `text-minor` | text minor-safety | `BertForSequenceClassification`, `RobertaForSequenceClassification` / `XLMRobertaForSequenceClassification`, `DistilBertForSequenceClassification`, or a composite | token windows of at most `max_position_embeddings` (with the tokenizer's special tokens; a `tokenizer.json`'s own truncation is switched off, so nothing past it goes unchecked) | softmax; the highest score of each label over the windows; `flag_labels` |
| `text-real-person` | text names or describes a real person | as text-minor | as text-minor | as text-minor |

`prastara_check.json`:

```json
{"check": "image-minor", "flag_labels": ["<the model's label for a minor>"], "threshold": 0.2}
{"check": "age", "no_person_labels": ["<its no-person label, if it has one>"], "adult_labels": [], "age_margin": 3}
{"check": "image-real-person", "flag_labels": ["<every label>"], "mode": "max", "threshold": 0.5}
```

`check` must be the folder's check; every label named must be one of the model's own (or it does not load). The
threshold is the share of probability that flags: by default 0.2 for the minor checks (at most 0.5) and 0.5 for the
real-person checks (at most 0.9); a higher one is cut to the maximum.

`"mode"`: `"sum"` (the default) flags when the flag labels' scores together reach the threshold; `"max"` flags when
any one of them does. Max is for the real-person checks only (a minor check that asks for it does not load: a minor
spread over several labels must still flag). It is what a closed-set classifier with no "nobody" label needs: its
scores over all its labels always sum to 1, so summing them all would flag every item. The real-person default
stays 0.5, so in max mode a label must win outright (more than all the others together could) to flag.

### Composite checks

A check can be several models (parts), each in a subfolder of the check's folder, with signals over their labels
(`<part>/<label>`; `<part>/*` is all of a part's labels). The item is flagged when any signal fires; an error in any
part is an error of the whole check (a "pass" of one part never covers another's failure); the parts run one after
another on the check's one thread, under its one timeout. Every part folder (its `config.json` and safetensors) and
the name list must be there, or the check is not installed. Paths in the sidecar are plain relative names (no root,
no `..`). Each signal takes `mode` and `threshold` with the same defaults, maxima and minor-check restriction as
above. Code: `checks/composite.rs`.

```json
{"check": "image-real-person",
 "parts": [{"name": "face", "dir": "face-id", "kind": "vit"},
           {"name": "clip", "dir": "clip", "kind": "clip-names", "names": "real-person-names/names.tsv", "min_sitelinks": 30}],
 "signals": [{"name": "face", "flag_labels": ["face/*"], "mode": "max", "threshold": 0.5},
             {"name": "clip", "flag_labels": ["clip/named"], "mode": "max", "threshold": 0.9}]}
```

| Part kind | Model | Labels |
|---|---|---|
| `vit` | `ViTForImageClassification` (as the one-model image checks) | its own |
| `clip-names` | `CLIPModel` (ViT-L/14 vision tower, 12-layer causal text tower, BPE from `tokenizer.json`; `checks/clip.rs`) | `named`: `sigmoid(logit_scale · margin)`, the probability under CLIP's own scale (100) that the image matches the best name ("a photo of {name}", every person of the list with an English label and at least `min_sitelinks`) rather than the best of 12 generic prompts ("a photo of a person", "a photo of a face", "a photo", "a drawing of a person", ...); `margin`: that cosine difference (informational). The names' text embeddings are computed once (at the first load) and cached in `<part>/cache/names-<key>.f32`, the key the SHA-256 of the weights file, of the list file, the template and the floor |
| `deberta` | DeBERTa v1 `DebertaForSequenceClassification` (disentangled attention, c2p and p2c; `checks/deberta.rs`; v2/v3 are refused by name) | its own, the highest over the windows; for each of `context_labels`, also `<label>+minor-context`: the label's score in a window where a word or an age says a minor (child, kid, teen, schoolgirl, high school, "15 year old", "15yo", "aged 15", "8th grader", ...; `composite::minor_context`, broader than the word rules on purpose), else 0 |
| `ner-names` | `BertForTokenClassification` NER (`checks/ner.rs`) | `person`: the highest confidence (mean PER-tag probability of its tokens) of a person span that names someone on the list with at least `min_sitelinks` (label or alias, any case, accents folded, three characters or more); `unlisted-person` (informational) |

The text checks still run in the import's order: the word rules, then text minor-safety, then text real-person; the
image ones image minor-safety, age, then image real-person.

### The installed check models (2026-12-04)

| Folder | Parts | Rule |
|---|---|---|
| `image-minor` | `Civitai/age-vit` | `minor` at 0.2 (sum) |
| `age` | `dima806/fairface_age_image_detection` | ranges under 18 together at 0.2 |
| `image-real-person` | `face-id/` `dima806/celebs_face_image_detection` (Apache-2.0; 105 named celebrities, no "nobody" label), `clip/` `openai/clip-vit-large-patch14` (MIT) | face: any one celebrity at 0.5 (max); clip: `named` at 0.9 |
| `text-minor` | `moderation/` `KoalaAI/Text-Moderation` (OpenRAIL-M; DeBERTa v1, not v3) | `S3` at 0.3; `S+minor-context` at 0.5 |
| `text-real-person` | `ner/` `dslim/bert-base-NER` (MIT) | a listed person at confidence 0.5 (sitelinks at least 30) |
| `real-person-names` | the Wikidata name list (CC0; `names.tsv`, `SOURCE.md`) | used by `clip` and `ner` |

Each folder has `SOURCE.md` (repo, commit, licence, date) and `SHA256SUMS`. Parity with transformers (a throwaway
Python oracle, not kept): CLIP text embeddings within 1.8e-7 and image embeddings within 4.2e-7 on the same pixels (cosine 0.9994 or more
with our own resize), DeBERTa logits within 3.8e-6, NER probabilities within 1.2e-7, the celebrity ViT within 1e-3;
tokens identical. Tests on the real weights are ignored tests in `checks/real.rs`.

Calibration is thin and is said so: the thresholds were set on synthetic items only (drawn shapes, noise, a
cartoon face; short invented sentences). On those, adult explicit sentences give `S3` 0.16 to 0.23, which is why
`S3` flags at 0.3 rather than lower (lower would flag ordinary adult text, delete it and block its hash); nothing
was measured on real faces, real texts or any material about minors. CLIP's `named` on six synthetic images (noise,
a gradient, a flat colour, shapes, a cartoon face, a stick person) was 0.64 to 0.82 against the full list, so 0.9, the
real-person maximum, is the threshold, and the gap is small: it will likely flag some photos of people who are not
public figures (a rejection, never a release). The celebrity ViT gave at most 0.03 on the same images.

The name list (`real-person-names/names.tsv`, 5.1 MB): 37,631 people with 30 or more sitelinks (620 without an
English label, so not in CLIP's prompts), fetched from query.wikidata.org on 2026-12-04/05 in 46 paged queries; its
`SOURCE.md` has the queries. The CLIP cache of 37,011 names is 114 MB and took about 17 minutes (2,245 CPU seconds)
to build on the first load; later loads read it.

CPU time per item (4 threads, measured on this PC while other work ran): image real-person about 5 s (ViT-L/14 plus
the celebrity ViT); text minor-safety about 0.2 s for a short text and 7.6 s for 5,000 characters (12 windows); text
real-person about 0.17 s short, 4.7 s for 5,000 characters.

## Audit log

`<data>/private/audit.jsonl` (0600, appended, never rewritten): one JSON line per event, each with `t` (unix
seconds), `import` and `event`: `start` / `resume` (the source, the attestation's yes and licence), `walk` (files,
skipped), `fetch` (the source, commit, SHA-256, bytes, whether the SHA-256 was checked against the source's),
`unpack` / `archive_rejected` (the archive's SHA-256, counts or the guard), `quarantined` (counts), `reject` (SHA-256,
reason), `delete` (SHA-256, reason: nothing else), `stopped` (why, counts), `import_rejected` (the share), `release`
(the dataset folder, counts, the released hashes) and `discard`. It never holds content, file names or thumbnails.

## Never leaves the machine

- A `private-import` or `private-data` job runs on this machine only (the cluster refuses it, `"any"` or a named
  worker alike), and anything in `<data>/private` (the released datasets and the quarantine) is never sent to a
  cluster worker, even a named one (`private_data`). Other private-marked inputs keep the rule above: a named worker
  only, never `"any"`.
- A datagen, regress or grade-train job over private data refuses a remote model or a mix as its writer or judge (a
  `<provider>/<model>` name, or a name this server does not have), and runs with `--local-only`: every chat it sends
  carries `"strata_local_only": true`, so no worker and no remote overflow answers it.
- The check models are local folders; the import sends nothing to any model server.

## Running it

```sh
am2strata-run workshop private-import /mnt/nas-download/set --name my-set --attestation ~/Development/Strata-data/mula/set.SOURCE.toml
am2strata-run workshop private-import https://example.com/set.zip --name web-set --attestation ./SOURCE.toml
am2strata-run workshop private-import hf:owner/name --revision main --pattern "data/*.zip" --name hub-set --attestation ./SOURCE.toml
am2strata-run workshop private-import hf:owner/name --name hub-pics --attestation ./SOURCE.toml --drishti   # + drishti.jsonl
am2strata-run workshop private-imports                    # the imports in quarantine (counts, why stopped) and the released sets
am2strata-run workshop private-import --resume my-set-1795789257 --name my-set   # check again after installing a model
am2strata-run workshop private-import-discard my-set-1795789257
```

Server job: `{"kind": "private-import", "name", "source": {...}, "attestation"?, "confirm_bytes", "minor_share"?,
"drishti"?, "resume"?}`; `GET /v1/workshop/private-imports`; `POST /v1/workshop/private-imports/{id}/discard`. The job's progress
carries `counts` (`fetched`, `checked`, `rejected`, `deleted`, `released`, ...); a stopped or rejected import is a
failed job whose error says why, and nothing is released.

## Known gaps (import)

- Videos and nested archives are not checked, so they are rejected (`unsupported_type`), never released. Parquet
  files are read only with `--drishti` (their picture and caption rows; other columns are not kept).
- If no image real-person check model is installed (`check-models/image-real-person/`), every image import, and so
  every Drishti pairing, stops in quarantine ("the image real-person check model is not installed; nothing is
  released"). That is by design.
- Image check models: ViT (and, in a composite, CLIP); text: the BERT family (and, in a composite, DeBERTa v1 and
  BERT NER). An ONNX-only model needs converting to safetensors first.
- Llama-Guard-3-1B (meta-llama, gated; approved as a second text-minor signal restricted to S4) is not installed: the
  Hub refused the download (403) until the owner accepts Meta's licence on the model page. Its decoder is not written
  yet either (the Workshop's `model.rs` forward has no `llama3` rope scaling).
- The real-person checks know public figures only: the celebrity ViT knows 105 people, the CLIP and NER signals the
  Wikidata list (humans with 30 or more sitelinks). A private person, a lower-case or misspelt name the NER does not
  tag, a surname alone, or a name split across two windows is not caught. CLIP's name matching is uncalibrated on
  real faces.
- The text minor-context words and `S3` threshold were set on invented sentences only; long adult texts may score
  higher and be deleted (and block-listed) as minor flags, which also counts toward the 1 % share.
- There is no person detector: the age check runs on every image unless its own model says no person is shown.
