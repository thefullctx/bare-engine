# `.bssd` v2 Checkpoints

Grounded in the `.bssd` v2 adapters:
`crates/bare-model/src/qwen4_v2.rs`, `crates/bare-model/src/muse_glimmer/v2_adapter.rs`,
`crates/bare-model/src/qwen35/v2_adapter.rs`, `crates/bare-model/src/qwen3_moe_v2.rs`,
`crates/bare-model/src/inkling2_v2.rs`, `crates/bare-model/src/nemochonk_v2.rs`,
`scripts/bare_checkpoint.py`, and `scripts/verify_bssd_v2_gpu.sh`.

## 1. Architecture & Guarantees

The v2 store is one directory per cache, written by exactly one owner at a time:

```text
<dir>/pins.log              128-byte frames: one BPLG header + BPRC records
<dir>/ckpt/<16-hex>.bckpt   checkpoint manifest + mutable state, page padded
<dir>/seg/<32-hex>.bseg     segment of KV pages (header + index + payloads)
<dir>/state.lock            exclusive flock, never unlinked
<dir>/lru/{seg,ckpt}/       LRU spill staging written by the background writer
```

* **64-token incremental pages.** Full KV pages move one at a time through a single
  page-sized registered staging buffer. `page_tokens` comes from the model layout
  (`BareCompatSpec::page_tokens`), which is 64 for the Qwen4 QSA pages and the Muse
  Glimmer global (NoPE) pages. Only full pages become `ManifestPageRef` entries.
* **One mutable-state payload.** Everything that is not a full page (boundary logits,
  local rings, DFlash-2 rings, the partial tail page) travels as a single payload with
  its own `mutable_state_bytes` and `mutable_state_crc32c` in the manifest.
* **Crash-safe `pins.log`.** Every frame is 128 bytes and sealed with CRC-32C in bytes
  `124..128`. The header (`BPLG`, version 2) carries `epoch`, `high` and `base`; each
  record (`BPRC`) carries a strictly increasing sequence and one of `Pin`, `Bind`,
  `Unbind`, `Unpin`, `Deleting`, `Deleted`. Recovery replays frames and truncates a torn
  tail after the last complete record, so an interrupted append never corrupts the index.
* **Exclusive `state.lock`.** `StoreLock::acquire_exclusive` takes
  `flock(fd, LOCK_EX | LOCK_NB)`; a second opener gets `AlreadyLocked(path)`. The inode is
  never unlinked, so every process refers to the same lock.
* **Clean cut from legacy files.** Pre-v2 entries were single root-level `*.bssd` files
  (magic `BARESSD1`). v2 uses `ckpt/` and `seg/` instead, and the two layouts coexist
  without interfering. `bare cache prune-legacy` deletes only top-level regular `*.bssd`
  files and reports `removed_files`, `freed_bytes` and `skipped_entries`.

### Guarantee tiers

`CheckpointTierDto` is ordered weakest first:

| Tier | Meaning |
| --- | --- |
| `context_only` | Only the token history is reused; the KV state is prefilled again. |
| `kv_restore` | The saved KV state is restored. |
| `bitwise_continuation` | Continuing is bit-for-bit identical to never having stopped. |

`allow_context_fallback` (and the `/load --allow-context-fallback` flag) only ever
downgrades a failed `kv_restore` to `context_only`. It **never** applies to
`bitwise_continuation`, which is either honoured or refused. `bitwise_continuation` also
requires the exact execution mode (`--mode exact`) and a matching runtime build.

## 2. Model Support Matrix

| Model | Lanes | KV | v2 adapter | Status |
| --- | --- | --- | --- | --- |
| Qwen4 MoE | single-lane and multi-lane (`--batch-lanes 1..=16`) | BF16 / FP8 dense | `crates/bare-model/src/qwen4_v2.rs` | live |
| Muse Glimmer | single-lane and multi-lane (`--batch-lanes` up to 8) | BF16 and NVFP4 global KV (`--nvfp4-kv`) | `crates/bare-model/src/muse_glimmer/v2_adapter.rs` | live |
| Qwen3.5 | single-lane | FP8 E4M3 (calibrated) + GDN/MTP mutable state | `crates/bare-model/src/qwen35/v2_adapter.rs` | live |
| Qwen3-MoE | single-lane | BF16 | `crates/bare-model/src/qwen3_moe_v2.rs` | live |
| Inkling-2 Loop | single-lane (`--batch-lanes 1`, target-only and DSpark) | BF16 | `crates/bare-model/src/inkling2_v2.rs` | live |
| NemoChonk-Nano-95B-A7B | single-lane admin routes (`/v1/bare/checkpoints*`); automatic `.bssd` v2 prefix spill/restore across `--batch-lanes 1..=4` | 64-token immutable pages over 8 DSA FP8 KV + 8 FP8 indexer planes (`337,920 B/page` raw); mutable 32-layer GDP conv+SSM state (`~27.1 MiB`) + optional MTP state + sampler state | `crates/bare-model/src/nemochonk_v2.rs` | live |

All six model families implement `HybridPageSource` and `V2Store`. NemoChonk
restore calls `commit_through` before scatter under `--vmm-shrink`
(`crates/bare-model/src/nemochonk_v2.rs`); the stored page is padded up to a
4,096-byte multiple. Muse Glimmer
also spills a prompt-boundary snapshot after reasoning turns, so clients that omit
reasoning blocks still get an SSD hit across restarts. Inkling-2 multi-lane
(`--batch-lanes 2..=8`) uses a separate paged KV pool and does not expose
checkpoints.

## 3. `bare serve` HTTP Checkpoint Admin API

All five routes answer with `Cache-Control: no-store` and `Content-Type: application/json`.
Authenticate with `Authorization: Bearer <key>`; `x-api-key: <key>` is accepted as well.
When the server was started without an API key, requests are accepted without a header.

| Method | Path | Request body | Success |
| --- | --- | --- | --- |
| `GET` | `/v1/bare/checkpoints` | none | `200 OK` |
| `POST` | `/v1/bare/checkpoints` | `SaveCheckpointRequest` | `201 Created` |
| `POST` | `/v1/bare/checkpoints/restore` | `RestoreCheckpointRequest` | `200 OK` |
| `POST` | `/v1/bare/checkpoints/verify` | `SelectorCheckpointRequest` | `200 OK` |
| `POST` | `/v1/bare/checkpoints/unpin` | `SelectorCheckpointRequest` | `200 OK` |

Every `POST` body must start with `{`; otherwise the reply is `400 Bad Request` with
`{"error":{"message":"invalid checkpoint request"}}`.

### Request schemas

```jsonc
// POST /v1/bare/checkpoints  (unknown fields are rejected)
{ "tag": "before-refactor",        // optional, 1..=47 bytes, see rules below
  "tier": "bitwise_continuation",  // required: context_only | kv_restore | bitwise_continuation
  "pin": true }                    // optional, default false

// POST /v1/bare/checkpoints/restore
{ "selector": { "id": 7 },         // or { "tag": "before-refactor" }
  "min_tier": "kv_restore",        // required
  "allow_context_fallback": false } // optional, default false; never applies to bitwise

// POST /v1/bare/checkpoints/verify and /unpin
{ "selector": { "tag": "before-refactor" } }
```

### Response schemas

```jsonc
// GET /v1/bare/checkpoints -> 200 OK
{ "checkpoints": [ { "id": 7,
                     "parent_id": 6,            // omitted for a root checkpoint
                     "tag": "before-refactor",  // omitted when untagged
                     "tier": "kv_restore",
                     "created_unix_ms": 1798000000000,
                     "committed_tokens": 133,
                     "stored_bytes": 8192,
                     "pinned": true } ] }

// POST /v1/bare/checkpoints -> 201 Created
{ "checkpoint": { "id": 7, "tier": "bitwise_continuation", "created_unix_ms": 1798000000000,
                  "committed_tokens": 133, "stored_bytes": 8192, "pinned": true },
  "written_bytes": 4096 }          // pages already on disk are not counted

// POST /v1/bare/checkpoints/restore -> 200 OK
{ "id": 7, "tier": "kv_restore", "restored_tokens": 128, "reprefill_tokens": 5 }

// POST /v1/bare/checkpoints/verify -> 200 OK
{ "id": 7, "valid": true, "pages_checked": 2, "bytes_checked": 8192 }
// "error" is present only when "valid" is false

// POST /v1/bare/checkpoints/unpin -> 200 OK
{ "unpinned": true }
```

`POST /v1/bare/checkpoints/unpin` on a live server now immediately runs
unreachable segment GC to reclaim SSD space, so unpinned segments do not hold
`--ssd-cache-gb` quota until restart.

### Tag validation

`validate_checkpoint_tag` accepts 1 to 47 UTF-8 bytes that are safe as a file-name
component. Rejected: empty, longer than 47 bytes, containing `/`, containing a NUL byte,
containing `..`, or having leading/trailing whitespace. Each rejection carries its own
message, for example `invalid checkpoint tag: tag is longer than 47 bytes`.

### Error envelope and status codes

Errors are `{"error": {"code": "<snake_case>", "message": "<detail>"}}`.

| Code | Status | Meaning |
| --- | --- | --- |
| `invalid_tag` | `400 Bad Request` | Tag failed `validate_checkpoint_tag`, or the body did not parse. |
| `not_found` | `404 Not Found` | No checkpoint matches the selector. |
| `incompatible` | `409 Conflict` | Intact, but saved under a different model or runtime. |
| `busy` | `409 Conflict` | Storage is busy, for example `state.lock` is held or the queue deadline passed. |
| `integrity` | `422 Unprocessable Entity` | Stored bytes are damaged (CRC or SHA mismatch). |
| `io` | `500 Internal Server Error` | Underlying I/O failure. |
| `unsupported` | `501 Not Implemented` | The backend has no checkpoint storage. |

Body reading can also return `408 Request Timeout` (body deadline) or `413 Payload Too
Large` (over `max_body_bytes`), and a missing or wrong key returns `401 Unauthorized` with
`{"error":{"message":"...","type":"authentication_error"}}`.

### Copy-paste `curl` workflow

```bash
BASE=http://127.0.0.1:8080
KEY="Authorization: Bearer $BARE_API_KEY"

# 1. save the current state under a tag
curl -sS -X POST "$BASE/v1/bare/checkpoints" -H "$KEY" -H 'Content-Type: application/json' \
  -d '{"tag":"before-refactor","tier":"bitwise_continuation","pin":true}'

# 2. list what is stored
curl -sS "$BASE/v1/bare/checkpoints" -H "$KEY"

# 3. verify the manifest, pages and mutable state
curl -sS -X POST "$BASE/v1/bare/checkpoints/verify" -H "$KEY" -H 'Content-Type: application/json' \
  -d '{"selector":{"tag":"before-refactor"}}'

# 4. restore it (kv_restore may fall back to context_only)
curl -sS -X POST "$BASE/v1/bare/checkpoints/restore" -H "$KEY" -H 'Content-Type: application/json' \
  -d '{"selector":{"tag":"before-refactor"},"min_tier":"kv_restore","allow_context_fallback":true}'

# 5. release the pin so the LRU can evict it
curl -sS -X POST "$BASE/v1/bare/checkpoints/unpin" -H "$KEY" -H 'Content-Type: application/json' \
  -d '{"selector":{"id":7}}'
```

Add `-w '%{http_code}\n'` to read the status code, which is the fastest way for a coding
harness (Claude Code, Hermes) to branch: `201` after save, `200` after the other four,
`404` for a stale tag, `409` for an incompatible or busy store.

### Harness CLI (`scripts/bare_checkpoint.py`)

A zero-dependency Python 3 CLI over the same routes, for coding agents such as
Claude Code and Hermes: `list`, `save`, `restore`, `verify` and `unpin`, with
`--url`, `--api-key` / `BARE_API_KEY`, and `--json` for machine-readable output.

### Pairing checkpoints with `git` (for coding harnesses)

BARE owns GPU/KV/sampler state, not your working tree. Rewinding a model checkpoint
while leaving half-refactored files on disk will desync the agent from the repo.
A coding harness should snapshot and rewind the working tree and the BARE checkpoint
together, using the commit SHA in the tag (`git-<40-hex>` is 44 bytes, within the
47-byte tag limit):

```bash
# 1. Snapshot workspace + model KV together (commit or create a clean ref first)
SHA=$(git rev-parse HEAD)
python3 scripts/bare_checkpoint.py save "git-$SHA" --tier kv

# 2. If the refactor goes sideways, restore model KV first so files stay intact if restore fails,
#    then rewind tracked (staged + unstaged) and untracked files together on your branch/worktree
git cat-file -e "$SHA^{commit}" \
  && python3 scripts/bare_checkpoint.py restore "git-$SHA" \
  && git reset --hard "$SHA" && git clean -fd   # no -x: keep gitignored caches/.env
```

Keep uncommitted edits in a temporary commit or dedicated `git worktree` before
saving so a rewind restores both files and KV state to the exact same point.
Running `restore` before `git reset --hard "$SHA"` avoids rolling back files if the
checkpoint cannot be loaded; `git reset --hard "$SHA"` clears both staged (`git add`)
and unstaged edits and moves the current branch tip to `$SHA`, while `git clean -fd`
removes untracked files created during the attempt without touching gitignored build
caches or `.env` (preview with `git clean -fdn` first on a shared tree).

## 4. `bare chat` Slash Commands

`/help checkpoints` prints the built-in help (`CHAT_CHECKPOINT_HELP`).

| Command | Flags | Defaults |
| --- | --- | --- |
| `/save [tag]` | `--tier bitwise\|kv\|context`, `--no-pin` | `tier = bitwise_continuation`, `pin = true` |
| `/load <id:N\|tag>` | `--min-tier bitwise\|kv\|context`, `--allow-context-fallback` | `min_tier = kv_restore`, `allow_context_fallback = false` |
| `/checkpoints` | none | `No checkpoints found.` when the store is empty |
| `/verify <id:N\|tag>` | exactly one selector | one line with pages and bytes checked |
| `/unpin <id:N\|tag>` | exactly one selector | `Unpinned checkpoint #N` |

The long tier spellings `bitwise_continuation`, `kv_restore` and `context_only` are
accepted too. Unknown flags, a missing selector, a second positional argument, `id:0`,
`id:`, `id:abc`, `id:0x10` and `id:-1` are all rejected with a one-line message. An
unrelated line (for example `/savefoo` or plain text) is not a checkpoint command.

```text
/save before-refactor --tier kv
  -> Saved checkpoint #7 tag=before-refactor tier=kv tokens=133 wrote 4096 bytes (pinned)
/checkpoints
  -> #7 parent=6 tag=before-refactor tier=kv tokens=133 bytes=8192 pinned
/load id:7 --min-tier context --allow-context-fallback
  -> Restored checkpoint #7 at tier=context (128 tokens restored, 5 to prefill)
/verify before-refactor
  -> Checkpoint #7 is valid (2 pages, 8192 bytes checked)
/unpin before-refactor
  -> Unpinned checkpoint 'before-refactor'
```

The same five commands are available in both chat modes and render the same DTOs through
the same formatters. With `--url http://127.0.0.1:8080 --api-key <key>` they call the
`/v1/bare/checkpoints*` routes over HTTP; in local standalone mode (`bare chat <model_dir>`)
they call the `InferenceBackend` checkpoint methods directly, with no HTTP layer between.

## 5. `bare run` One-Shot Checkpoints

```bash
export BARE_SSD_CACHE_DIR=/nvme/bare/qwen4-a     # one directory per serve instance
export BARE_QWEN4_SAVE_CHECKPOINT=before-refactor
export BARE_QWEN4_RESTORE_CHECKPOINT=id:7        # or: before-refactor

bare run /models/qwen4 --prompt "continue" \
  --ssd-cache-dir /nvme/bare/qwen4-a --ssd-cache-gb 32.0
```

| Input | Effect |
| --- | --- |
| `--ssd-cache-dir <path>` | Enables the zero-copy `O_DIRECT` NVMe tier; required for checkpoints. |
| `--ssd-cache-gb <float>` | Disk cap for the tier, default `32.0`. |
| `BARE_SSD_CACHE_DIR` / `BARE_SSD_CACHE_GB` | Same as the two flags; the flags win. |
| `BARE_QWEN4_SAVE_CHECKPOINT=<tag>` | Saves once after the run under this tag. |
| `BARE_QWEN4_RESTORE_CHECKPOINT=<id:N|tag>` | Restores before the first prompt. |
| `--save-checkpoint <tag>` | Saves once after the run under this tag. Live for Muse Glimmer and Qwen4. |
| `--restore-checkpoint <id:N|tag>` | Restores before the first prompt. Live for Muse Glimmer and Qwen4. |

Notes:

* The `--save-checkpoint` / `--restore-checkpoint` CLI flags are **live** for Muse
  Glimmer and Qwen4, alongside `BARE_QWEN4_SAVE_CHECKPOINT` and
  `BARE_QWEN4_RESTORE_CHECKPOINT`; CLI flags take precedence over the Qwen4 env vars.
* A save tag is validated with `validate_checkpoint_tag`; a bad tag is a hard error.
* Structured runs are limited: `a bitwise checkpoint cannot capture structured grammar
  state`, and a checkpoint cannot resume a structured sampler without its grammar state.

## 6. `bare cache` NVMe Admin CLI & Multi-Server Operations

```text
bare cache status [--dir <path>]                    validate and list the cache files
bare cache clear  [--dir <path>]                    delete every prefix-cache file
bare cache prune  [--dir <path>] [--keep-fingerprint <32-hex>]
bare cache checkpoints [--dir <path>]               list v2 checkpoints (read-only)
bare cache verify <id:N|tag> [--dir <path>]         verify a checkpoint and its segments
bare cache unpin  <id:N|tag> [--dir <path>]         remove a checkpoint pin
bare cache gc [--dir <path>]                        delete unreachable segment files
bare cache prune-legacy [--dir <path>]              delete top-level legacy .bssd files
```

`--dir` defaults to `BARE_SSD_CACHE_DIR`; without either, the command fails with
`set BARE_SSD_CACHE_DIR or supply --dir`.

* **Read-only while a server holds `state.lock`.** `bare cache checkpoints` uses
  `inspect_v2_store`, which only reads `pins.log`, `ckpt/` and `seg/`, so it works next to
  a live `bare serve`. `verify`, `unpin` and `gc` open the durable `V2Store`, which takes
  the exclusive `flock`; while a server holds it they report the lock as busy.
* **`prune-legacy`** removes only top-level regular `*.bssd` files and skips directories,
  symlinks, `*.tmp`, `pins.log`, `state.lock`, `seg/`, `ckpt/`, `.bckpt` and `.bseg`.
* **`gc`** deletes segment files no longer referenced by any pinned checkpoint and prints
  the number of removed segments and freed bytes.

> **One `--ssd-cache-dir` per `bare serve` instance.** The store is serialized by a single
> `state.lock` per directory, so two servers pointed at the same directory contend on that
> lock and share one LRU. Give every `bare serve` (and every `bare run` that saves) its own
> directory, for example `/nvme/bare/qwen4-a` and `/nvme/bare/muse-b`.

## 7. GB10 GPU Verification

`scripts/verify_bssd_v2_gpu.sh` runs the ignored `.bssd` v2 GPU tests for five
model families (`qwen4`, `muse`, `qwen35`, `inkling2`, `qwen3_moe`).
NemoChonk's `.bssd` v2 GPU test runs via
`scripts/verify_nemochonk_gpu.sh --only checkpoints`. Use `--dry-run` to print
the planned commands without taking the lock or running cargo, and `--only <name>`
to run a single target. Real runs serialize GPU work behind
`flock -x /tmp/bare-gpu.lock` and refuse to touch the GPU while a live `bare serve`
holds it, unless `--allow-live-serve` is given.
