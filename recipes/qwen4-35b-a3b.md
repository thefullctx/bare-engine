# Recipe: Qwen4-35B-A3B NVFP4 on NVIDIA DGX Spark

Qwen4-35B-A3B is a 35 B-parameter text MoE with ~3 B active parameters per token:
40 layers (30 Gated DeltaNet `linear_attention` + 10 QSA `full_attention` at layers
3, 7, …, 39), 4-stream hyper-connections, a 256-expert NVFP4 MoE (top-8), and a
parallel lookup embedding (PLE) at 1-indexed layer 2. The RadixArk checkpoint
bundles a DFlash2 drafter (5 target taps, 8-token blocks) in `<model_dir>/Dflash2`. The
multimodal tower (`model.visual.*`) and MTP tensors are present in the checkpoint
but are **not loaded**: BARE runs text-only and rejects `--image` requests.

| Field | Value |
| :--- | :--- |
| Hugging Face repo | `RadixArk/Qwen4-35B-A3B-NVFP4` |
| `model_type` (config.json) | `qwen4_moe` / `qwen4_moe_text` |
| Quantization | NVFP4 group-16 experts + FP8 PLE n-gram shards + BF16 dense (optional rowwise FP8 dense) |
| Drafter | bundled `Dflash2/` (DFlash2, 5 taps) |
| Verified on | BARE `sm_121a` CUDA backend (`--fp8-dense --spec`), CUDA 13.0, 1× NVIDIA DGX Spark (128 GB GB10) |
| Context | default 262,144 tokens; opt-in 524,288 / 1,048,576 (`--max-seq-len`) |

## AEON4 mixed-precision checkpoint

`AEON-7/AEON4-35B-A3B-LIBERATED-NVFP4` uses the same text architecture.
BARE detects its layout from ModelOpt metadata. Use the **128 GB profile**:
the text weights occupy 59.0 GiB, including 38.1 GiB of BF16 PLE tables.
The 64 GB profile allows only 56 GiB after the OS reserve, even before
allocating context. Use a local directory or let BARE cache the repository:

```bash
model=AEON-7/AEON4-35B-A3B-LIBERATED-NVFP4
bare inspect "$model"
bare chat "$model"
bare bench "$model" --warmup 1 --iters 5
bare run "$model" --prompt "Explain how a GPU works." --max-tokens 128
bare serve "$model"
```

By default, the loader preserves NVFP4 group-16 experts, 320 E4M3 projections
with per-output-channel scales, 128 unscaled BF16 PLE shards, and BF16 input
embeddings and LM head. `--fp8-dense` additionally converts the LM head and
PLE key/value projections. It does not requantize the native FP8 weights.
The benchmark JSON reports `execution.dense`, `execution.ple`,
`execution.lm_head` and `execution.native_fp8_projections`; `fp8_dense`
records the optional flag.

The native tokenizer uses `tiktoken.model` and `tokenizer_config.json`;
`generation_config.json` supplies both stop IDs. AEON4 has no bundled
`Dflash2/`. For speculative decoding, pass `--drafter /path/to/drafter`
with a local Qwen4 DFlash2 checkpoint. `--spec` alone looks for a bundled
drafter.

### AEON4 decode on one GB10

Measured on a 128 GB DGX Spark (CUDA 13.0.88, driver 580.178.04) with the
AEON4 changes on BARE `5220a07` (v0.9.2), target revision
`2bc98267306f` and `RadixArk/Qwen4-35B-A3B-Dflash2` revision `cb9d9b218715`.
The code and prose prompts come from
[`benchmarks/reference/qwen4-35b-a3b.json`](../benchmarks/reference/qwen4-35b-a3b.json).
Each run generated 256 greedy tokens. Plain and speculative decoding
produced the same token hash at each precision. `--fp8-dense` can change
the output relative to the checkpoint's original precision.

| Prompt | `--fp8-dense` | Plain tok/s | DFlash2 tok/s | Acceptance | Output hash |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Rust LRU cache (`code`) | off | 48.8 | 122.8 | 82.3% | `14655042696648227281` |
| Rust LRU cache (`code`) | on | 54.8 | 128.2 | 79.6% | `7275665284425158782` |
| Unified memory (`prose`) | on | 54.4 | 74.5 | 54.0% | `9855622947969456235` |

To reproduce from the repository root with `model` set as above:

```bash
draft=/path/to/Qwen4-35B-A3B-Dflash2
manifest=benchmarks/reference/qwen4-35b-a3b.json
for task in code prose; do
  prompt=$(python3 -c 'import json, sys; print(json.load(sys.stdin)["prompts"][sys.argv[1]]["text"])' "$task" < "$manifest")
  args=(--mode exact --max-seq-len 8192 --chat --reasoning-effort off
        --prompt "$prompt" --tokens 256 --warmup 1 --iters 3 --json --no-color)
  if [[ $task == code ]]; then
    flock /tmp/bare-gpu.lock bare bench "$model" "${args[@]}"
    flock /tmp/bare-gpu.lock bare bench "$model" "${args[@]}" --drafter "$draft"
  fi
  flock /tmp/bare-gpu.lock bare bench "$model" "${args[@]}" --fp8-dense
  flock /tmp/bare-gpu.lock bare bench "$model" "${args[@]}" --fp8-dense --drafter "$draft"
done
```

**Precision:** BARE uses BF16 activations for the native FP8 projections.
ModelOpt's `FP8_PER_CHANNEL_PER_TOKEN` also quantizes the input per token,
so its logits can differ. The synthetic tests compare CUDA prefill and
decode logits with BARE's reference backend:

```bash
export BARE_AEON4_SYNTH=/tmp/aeon4-synth
python3 -P scripts/gen_qwen4_synth.py --aeon4 --out "$BARE_AEON4_SYNTH"
flock /tmp/bare-gpu.lock cargo test -p bare-model -p bare-cli aeon4_ -- --ignored --test-threads=1
flock /tmp/bare-gpu.lock cargo test -p bare-cuda --test qwen4_kbench bf16_ple_gathers_exact_bits_across_shards
```

## Measured RadixArk DGX Spark (1× GB10) performance

Measured end-to-end on the real 35B `RadixArk/Qwen4-35B-A3B-NVFP4` checkpoint (stock `top-8` routing, 248,320 vocabulary, `--fp8-dense --spec` with bundled `Dflash2/`, 64K FP8 draft shortlist, `Qwen4TapMode::AttnHcMixNext`, `temperature=0.0`, `809–812 MiB` host RSS). Every speculative run passed 0-ULP greedy token-hash equality against plain non-speculative target decoding (`spec_equals_plain_greedy: PASS` and `bssd_warm_equals_cold: PASS`).

| Decode workload | Throughput | `mean_k` | Acceptance | Speedup vs plain |
| :--- | ---: | ---: | ---: | ---: |
| Copy / Edit (`SuffixLookup` + `DFlash2`, 384 tok HTTP, v0.8) | **211.8 – 213.2 tok/s** | 7.68 | 99.4% | 4.14× |
| Math & proof reasoning (`effort=high`, 384 tok HTTP, v0.9.1) | **163.8 tok/s** | 4.99 | 86.2% | 3.20× |
| Multi-turn `.bssd` warm prefix restore (128 tok HTTP, v0.8) | **147.4 tok/s** | — | — | 2.88× |
| Strict JSON Schema (`DFA` + `DFlash2`, 220 tok HTTP, v0.8) | **137.5 tok/s** | 4.68 | 86.4% | 2.69× |
| Rust code generation (`effort=off`, 256 tok HTTP, v0.9.1) | **136.2 tok/s** | 4.06 | 81.7% | 2.66× |
| Technical prose (`effort=off`, 256 tok HTTP, v0.9.1) | **82.4 tok/s** | 2.19 | 61.1% | 1.61× |
| Plain target baseline (`top-8` W4A4 + FP8 dense, no drafter) | **51.2 tok/s** | 1.00 | — | 1.00× |

| Cold HTTP prefill (`0%` prefix reuse) | Prompt tokens | Prefill throughput | Cold TTFT |
| :--- | ---: | ---: | ---: |
| `2k` (v0.9.1) | 2,068 | **3,176.4 tok/s** | **0.65 s** |
| `8k` (v0.9.1) | 7,829 | **3,105.5 tok/s** | **2.52 s** |
| `32k` (v0.9.1) | 31,511 | **3,026.6 tok/s** | **10.41 s** |
| `128k` (v0.8) | 140,224 | **1,206.1 tok/s** | **116.26 s** |

High-DPI benchmark cards: `../benchmarks/bare-qwen4-decode-benchmark.png` and `../benchmarks/bare-qwen4-prefill-benchmark.png`.

---

## 1. DGX Spark (GB10) setup

```bash
export PATH="$HOME/.cargo/bin:/usr/local/cuda/bin:$PATH"
git clone <bare-engine> && cd bare-engine
cargo build --release -p bare-cli --bin bare --locked

# Model + drafter (read-only after download)
huggingface-cli download RadixArk/Qwen4-35B-A3B-NVFP4 --local-dir ~/Qwen4-35B-A3B
# <model_dir>/Dflash2/config.json + model.safetensors must exist for --spec
```

The loader uses 8 parallel `pread` workers with per-worker 64 MiB staging buffers,
fadvises each finished shard out of the page cache (`POSIX_FADV_DONTNEED`), and never
mmap-residents the 47 GB checkpoint. The token embedding stays BF16 even with
`--fp8-dense` (the drafter and 4-stream input repeat gather raw BF16 rows).
`bare run`, `bench`, `chat` and `serve` pin the calling thread to P-cores; set
`BARE_NO_PIN=1` to opt out.

## 2. Inspect the checkpoint (headers and PLE bounds)

```bash
flock /tmp/bare-gpu.lock target/release/bare inspect ~/Qwen4-35B-A3B \
  --drafter ~/Qwen4-35B-A3B/Dflash2 --fp8-dense
```

Expected identity (real checkpoint): 124,267 tensors across 11 shards,
46,861,194,748 B total payload; 122,880 NVFP4 expert tensors (16.875 GiB),
128 FP8 PLE shards (19.074 GiB), 333 skipped `model.visual.*` tensors
(893,142,496 B), 31 skipped `mtp.*` tensors (1,717,249,536 B), 41.212 GiB active
text weights. Drafter: 81 BF16 tensors / 790,317,568 B, `fc.weight=[2048,10240]`,
taps `[19,23,27,31,35]`, `block_size=8`, `mask_token_id=248077`.

## 3. Memory table

State layout: 65,581,072 B fixed per lane (60 MiB FP32 DeltaNet SSM + conv/PLE
histories, index padding and logits) and 21,120 B per token per lane (20,480 KV + 640 indexer).
The OS reserve defaults to 8 GiB at ≤72 GiB and 12 GiB above that. The table
shows historical RadixArk estimates with a single drafter allowance. Current
planning uses the checkpoint's weight layout, layer counts, and drafter,
including per-lane shortlist and tap buffers. Actual startup limits can be
lower, especially with multiple lanes.

| Machine | Dense mode | Lanes | 262K state | 524K state | 1M state | Max context |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| 128 GB | BF16 | 1 | 5.22 GiB | 10.37 GiB | 20.69 GiB | 1,048,576 |
| 128 GB | `--fp8-dense` | 1 | 5.22 GiB | 10.37 GiB | 20.69 GiB | 1,048,576 |
| 128 GB | BF16 | 8 | 41.73 GiB | — | — | 449,900 / lane |
| 128 GB | `--fp8-dense` | 8 | 41.73 GiB | — | — | 465,950 / lane |
| 64 GB | BF16 | 1 | 5.22 GiB | 10.37 GiB | — | 570,213 |
| 64 GB | `--fp8-dense` | 1 | 5.22 GiB | 10.37 GiB | — | 698,620 |
| 64 GB | `--fp8-dense` | 8 | — | — | — | 84,650 / lane |

Active text weights (41.212 GiB BF16 / 39.054 GiB `--fp8-dense`) are shared.
At startup, Qwen4 checks both live memory and `--max-mem-gb` after the OS
reserve. It budgets each lane's state, taps, adapters, and optional DFlash2
drafter and shortlist. FP8 drafting retains the original BF16 arena.

All lanes use the largest prefill capacity that fits: 4096 → 2048 → 1024 → 512.
If 512 cannot fit, reduce `--max-seq-len` or `--batch-lanes`. To limit scratch
memory, set `BARE_QWEN4_EXP_PREFILL_ROWS=1024` (about 736 MiB less per lane
than 4096 on this model before adapter scratch). Each pass uses the widest
tier that fits the remaining tokens, preserving the exact tail below 512.
For example, 4091 tokens at capacity 4096 run as 2048 + 1024 + 512 + 507.
Set `BARE_QWEN4_EXP_LOG_PASSES=1` to inspect the actual widths.

## 4. Streaming weight upload (synthetic fixture measurement)

```bash
python3 -P scripts/gen_qwen4_synth.py --out /tmp/qwen4-synth
flock /tmp/bare-gpu.lock cargo test -p bare-model --lib qwen4_weights --locked -- --nocapture
```

Release-build fixture numbers (0.813 GB read): BF16 1,303 tensors, 813,464,604 B
read, 813,464,632 GPU B in 176 ms (~4.6 GB/s); `--fp8-dense` the same payload
becomes 568,564,792 GPU B with 41 FP8 matrices in 524 ms (~1.55 GB/s, ~30% less
GPU memory; host RNE conversion dominates the extra time). Tests verify expert `(0,0)` and `(5,15)`
repacked bytes against raw safetensors, all-zero expert `(0,5)`, PLE `d_shard_ptrs`,
and rowwise-FP8 dequantisation cosine > 0.9995.

## 5. `bare run` / `bare bench` / `bare chat`

```bash
# Single prompt (text only; --image is rejected with MULTIMODAL_REJECT_MESSAGE)
target/release/bare run ~/Qwen4-35B-A3B --prompt "Explain NVFP4 in one paragraph" \
  --max-tokens 256 --max-seq-len 262144 --fp8-dense --spec \
  --system "You are a concise systems engineer" --reasoning-effort high \
  --shortlist-len 65536

# Raw (no chat template) and constrained JSON output
target/release/bare run ~/Qwen4-35B-A3B --raw --prompt "The capital of France is" \
  --json-schema '{"type":"object","required":["answer"],"properties":{"answer":{"type":"string"}}}'

# Throughput bench: plain vs speculative greedy output hashes are printed directly
target/release/bare bench ~/Qwen4-35B-A3B --tokens 256 --max-seq-len 262144 \
  --fp8-dense --warmup 1 --iters 3
target/release/bare bench ~/Qwen4-35B-A3B --tokens 256 --max-seq-len 262144 \
  --fp8-dense --spec --warmup 1 --iters 3

# Local direct chat (no HTTP server), or connect to running servers
target/release/bare chat ~/Qwen4-35B-A3B --max-tokens 256 --reasoning-effort low
```

`bare run` also supports `--mode <exact|fast>` (`exact` is the bit-identical default; `fast` opts into tensor-core prefill) and sampling flags (`--temperature`, `--top-p`, `--top-k`, `--presence-penalty`, `--repetition-penalty`). In `bare chat`, `/model [id|url]` discovers local `bare serve` instances (`127.0.0.1:8080..=8089`) and switches models or adapters mid-session, and `Esc` / `Ctrl+C` cleanly cancels an in-flight turn (including stalled prefill) back to the prompt.

`--spec` resolves `<model_dir>/Dflash2` automatically; `--drafter <path>` overrides
it. When tokenizer files are present the 64K draft shortlist is attached
automatically; `--shortlist-len <N>` changes its size and `--no-shortlist` disables
it (synthetic checkpoints without `tiktoken.model` / `tokenizer.json` skip it
gracefully). `--reasoning-effort` accepts `off|low|high|xhigh` and numeric values
mapped identically to `GenerateParams::qwen4_reasoning_effort`. Streamed `<think>`
reasoning is dim/tagged, content is clean, and XML tool calls are printed as
`[tool <index> <id> <name>] <arguments>`. Every run prints cold load, TTFT,
post-TTFT decode tok/s, acceptance / `mean_k` with `--spec`, and peak RSS/GPU MiB.

## 6. `bare serve` (OpenAI + Anthropic)

```bash
target/release/bare serve ~/Qwen4-35B-A3B --host 127.0.0.1 --port 8080 \
  --fp8-dense --spec --max-seq-len 262144 --shortlist-len 65536 \
  --ssd-cache-dir ~/.cache/bare/qwen4-ssd --ssd-cache-gb 32
```

OpenAI-compatible:

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"hi"}],"max_tokens":128}'
```

Anthropic-compatible (`/v1/messages`), including `reasoning_effort` and JSON schema:

```bash
curl http://127.0.0.1:8080/v1/messages -H 'Content-Type: application/json' \
  -H 'x-api-key: $BARE_API_KEY' -H 'anthropic-version: 2023-06-01' \
  -d '{"model":"qwen4-35b-a3b","max_tokens":128,"reasoning_effort":"high","messages":[{"role":"user","content":"hi"}]}'
```

Supported `reasoning_effort`: `off`, `low`, `high`, `xhigh` (also accepted by the
Qwen4 chat encoder as `enable_thinking`/`reasoning_effort`). Tool calls use the
Qwen4 XML protocol (`<|tool_call>` / `<|tool_call_end|>`) and are streamed as
incremental tool-call deltas with unique per-request IDs (`qwen4-serve-r{n}-{i}`
in single-lane mode, `call_qwen4-r{n}-{choice}-{i}` in multi-lane batch mode).
Structured output accepts `response_format` with `json_schema`.

**Sampling & Agent Settings:** `bare serve` supports `temperature` (default `0.0`),
`top_p` (default `1.0`), `top_k` (`0`/`-1` = disabled), `presence_penalty` (`-2.0..=2.0`,
default `0.0`), and `repetition_penalty` (`(0.0..=4.0]`, default `1.0`). Defaults
(`temperature=0, top_k=0, presence_penalty=0, repetition_penalty=1`) preserve the
bit-exact `EXACT` greedy path. Agent harnesses such as Hermes should not run greedy,
because greedy decoding can loop in reasoning and tool calls.

**Server sampling defaults:** use the `--default-*` flags (or the `BARE_DEFAULT_*`
env vars; the flag wins, empty values count as unset) to set sampling on the server.
Then every client gets the same tuned sampling without editing its own config.
The defaults fill only the fields a request leaves out. Explicit client values always
win, including `temperature: 0`, `top_k: 0` / `-1`, `presence_penalty: 0` and
`repetition_penalty: 1`. Invalid values stop `bare serve` before it loads weights.
`GET /v1/models` lists the configured values under `default_sampling`.
`/v1/messages` caps a default temperature above `1.0` at `1.0`.

| Flag | Env fallback | Range |
| :--- | :--- | :--- |
| `--default-temperature` | `BARE_DEFAULT_TEMPERATURE` | `0.0..=2.0` |
| `--default-top-p` | `BARE_DEFAULT_TOP_P` | `0.0..=1.0` |
| `--default-top-k` | `BARE_DEFAULT_TOP_K` | `N >= 0`, or `-1` (disabled, same as `0`) |
| `--default-presence-penalty` | `BARE_DEFAULT_PRESENCE_PENALTY` | `-2.0..=2.0` |
| `--default-repetition-penalty` | `BARE_DEFAULT_REPETITION_PENALTY` | `(0.0, 4.0]` |

Recommended for speculative agent serving on GB10:

```bash
target/release/bare serve ~/Qwen4-35B-A3B --fp8-dense --spec --max-seq-len 262144 \
  --default-temperature 0.4 --default-top-p 0.85 --default-top-k 12 \
  --default-presence-penalty 0.0 --default-repetition-penalty 1.0
```

The GB10 sampling sweep (DFlash2) compared these defaults with the earlier
`0.7 / 0.95 / 20 / presence 0.5 / repetition 1.05` agent preset:

| Workload | Baseline | Recommended | Change |
| :--- | ---: | ---: | ---: |
| Code (decode tok/s) | 126.0 | 145.1 | **+15.1%** (+30.8% vs upstream `T=1.0`) |
| Prose (decode tok/s) | 79.2 | 85.1 | **+7.5%** |
| Stage 2 `high` reasoning mean (decode tok/s) | 79.8 | 88.1 | **+10.4%** (93.4% of greedy) |
| DFlash2 acceptance | 60.9% | 67.6% | +6.7 pts |

If long multi-turn agent sessions ever start repeating, an easy fallback is to add
`--default-presence-penalty 0.2` (or up to `0.3`).

Claude Code:

```bash
export ANTHROPIC_BASE_URL=http://127.0.0.1:8080
export ANTHROPIC_AUTH_TOKEN="$BARE_API_KEY"   # or any token when auth is disabled
export ANTHROPIC_MODEL=qwen4-35b-a3b
claude
```

## 7. Prefix cache: `bare cache status` / `prune`

```bash
BARE_SSD_CACHE_DIR=~/.cache/bare/qwen4-ssd target/release/bare cache status
# Each line groups entries by a 32-hex fingerprint (model + state geometry + mode).
target/release/bare cache prune --dir ~/.cache/bare/qwen4-ssd \
  --keep-fingerprint <32-hex-from-status>
```

`Qwen4ServeBackend` keeps a `Qwen4PrefixCache` L1 LRU; `--ssd-cache-dir` (or
`BARE_SSD_CACHE_DIR`) opens the `.bssd` L2 tier with the checkpoint fingerprint.
Multi-turn requests reuse the longest matching token prefix (`cached_tokens` in
the response), and a cold prefix is spilled for later warm restores. The cache
format captures six components: tokens/position/logits, 30 DeltaNet conv+SSM
states, 10 QSA KV + indexer block keys **and the 0–3 token raw tail**, PLE n-gram
history + dilated conv, the DFlash2 ring KV, and fingerprint/`fp8_dense`/
`w4a4_experts`/tap metadata. Mismatched fingerprints, dense mode, tap ids or tap
mode are rejected on restore. GPU round-trip tests cover `pos % 4 ∈ {0,1,2,3}`, L1 eviction → `.bssd` spill →
cold restore bit-identity, and `Qwen4ServeBackend` restores/spills all six
device-state components directly through `Qwen4Engine::state_view`.

## 8. Checkpoint compatibility

| Upstream | Routing | Notes |
| :--- | :--- | :--- |
| `RadixArk/Qwen4-35B-A3B-NVFP4` | top-8 (`num_experts_per_tok=8`) | Reference checkpoint used above; 256 experts, `moe_intermediate_size=512`. Standalone recipe: [`thefullctx/qwen4-35b-a3b-bare-dgx-spark`](https://github.com/thefullctx/qwen4-35b-a3b-bare-dgx-spark). |
| `dealignai/Qwen4-35B-A3B-UNCENSORED-NVFP4` | top-8 (`num_experts_per_tok=8`) | ModelOpt `0.48.0` Hessian-calibrated GPTQ-NVFP4 + FP8 PLE + BF16 dense; bundles lowercase `dflash2/` (pass `--drafter <model_dir>/dflash2` or symlink `Dflash2 -> dflash2`). Pinned GB10 reference manifest: [`benchmarks/reference/qwen4-35b-a3b-uncensored-nvfp4.json`](../benchmarks/reference/qwen4-35b-a3b-uncensored-nvfp4.json). Standalone recipe: [`thefullctx/qwen4-35b-a3b-uncensored-nvfp4-bare-dgx-spark`](https://github.com/thefullctx/qwen4-35b-a3b-uncensored-nvfp4-bare-dgx-spark). |
| `piconv/Qwen4-35B-A3B-NVFP4-DGX-Spark` | top-4 (`num_experts_per_tok=4`) | Same tensor names/layout; `bare inspect` reports top-4 and the loader uses `num_experts_per_tok` from `config.json` for routing metadata. |

All three use untied `embed_tokens` / `lm_head`, `vocab_size=248320`, `hidden_size=2048`,
`max_position_embeddings=1048576` and NVFP4 group-16 experts. A fingerprint mismatch
between the model used to create a `.bssd` entry and the model being served causes
the entry to be ignored (or removed by `bare cache prune`), never silently restored.

## 9. Final benchmark & lossless verification (`scripts/bench_qwen4.py`)

stdlib-only Python 3; GPU subprocesses run under `flock /tmp/bare-gpu.lock`, or
use `--url` to drive a running `bare serve` without launching a GPU process.

```bash
# End-to-end smoke on the 0.8 GiB synthetic checkpoint (plain vs --spec hash gate)
python3 scripts/bench_qwen4.py --smoke-synth --bare target/release/bare \
  --out /tmp/qwen4-smoke --tokens 8

# Full DGX Spark sweep: cold load, 1K/4K/16K/64K/262K prefill, 5 workload
# categories, JSON + Markdown results in <out>/
python3 scripts/bench_qwen4.py --full --fp8-dense --out /tmp/qwen4-full

# HTTP path, including the warm .bssd prefix-restore gate
python3 scripts/bench_qwen4.py --url http://127.0.0.1:8080 --out /tmp/qwen4-http
```

`bare bench` emits a `BARE_BENCH_JSON {...}` line (cold load, TTFT, prefill tok/s,
decode tok/s, acceptance / `mean_k`, output hash, RSS/GPU MiB) that the harness
parses. Two automated zero-quality-loss gates fail the run (unless `--no-gate`):
`spec_equals_plain_greedy` (DFlash2 + 64K shortlist + SuffixLookup vs plain greedy,
0 token drift) and `bssd_warm_equals_cold` (HTTP warm restore vs cold prefill).
For the synthetic fixture the byte-level tokenizer shim yields empty decoded
content, so HTTP response hashes are equal but not meaningful; run the full gate
against the real checkpoint with tokenizer files for a substantive comparison.

## 10. Native Multi-LoRA Serving (Dense Trunk + 256-Expert Routed MoE, Multi-Lane)

`--lora` is repeatable and accepts `[name=]path_or_hf_repo`. Names cannot contain
whitespace and `"base"` is reserved; without `name=` the adapter name is derived
from the directory basename or the HF repo name. HF repos are looked up in
`~/.cache/bare/loras/<org>--<repo>` and
`~/.cache/huggingface/hub/models--<org>--<repo>/snapshots/*`, then auto-downloaded
via `curl` (set `HF_HUB_OFFLINE=1` to force cached-only resolution).

BARE v0.6 executes LoRA and `rsLoRA` (`use_rslora: true`) adapters directly on top
of the frozen 4-bit `NVFP4` / `FP8` checkpoint — zero 4-bit merge quantization
loss and zero 40 GB checkpoint duplication — across both **dense trunk projections**
(DeltaNet `in_proj_qkv/z/a/b`, `out_proj`; QSA `q/k/v/o_proj`; `shared_expert`)
and **all 256 routed MoE experts** (`gate_up_proj`, `gate_proj`, `up_proj`,
`down_proj` across standard PEFT 2D per-expert tensors, Tinker 3D tensors, and
PEFT 0.22 `ParamWrapper` / Unsloth `rank_major` fused 2D tensors). Active CUDA
graphs read a device-resident adapter slot ID, so per-request `"model"` swaps cost
`< 3 µs` with **0 CUDA-graph recaptures**, and `DFlash2` speculative verification
remains **100% lossless (`0` token drift)**.

```bash
# Inspect adapter headers (r, alpha, rslora, scale, experts=dense|routed+dense, GPU MiB, 32-hex fp)
target/release/bare inspect ~/Qwen4-35B-A3B \
  --lora hermes=dymoo/Qwen4-35B-A3B-Pi-Hermes-Concise-LoRA \
  --lora uncensored=OpenUncensored/Qwen4-35B-A3B-Uncensored-LoRA

# Maximum single-adapter speed (--lora-merge folds a dense-trunk LoRA into FP8/BF16 at load:
# 121.4 tok/s @ effort=low vs 89.8 tok/s base, +35.2%, 0 µs runtime overhead)
target/release/bare serve RadixArk/Qwen4-35B-A3B-NVFP4 --port 8080 \
  --fp8-dense --spec \
  --lora hermes=dymoo/Qwen4-35B-A3B-Pi-Hermes-Concise-LoRA --lora-merge \
  --ssd-cache-dir ~/.cache/bare/qwen4-ssd

# Multi-LoRA hot-swapping + shared-weight multi-lane concurrent serving (--batch-lanes 2..=16)
target/release/bare serve RadixArk/Qwen4-35B-A3B-NVFP4 --port 8080 \
  --fp8-dense --spec --batch-lanes 2 \
  --lora hermes=dymoo/Qwen4-35B-A3B-Pi-Hermes-Concise-LoRA \
  --lora antislop=Sypher760/Qwen4-35B-A3B-AntiSlop-LoRA \
  --lora uncensored=OpenUncensored/Qwen4-35B-A3B-Uncensored-LoRA \
  --default-lora hermes \
  --ssd-cache-dir ~/.cache/bare/qwen4-ssd
```

Per-request routing uses the OpenAI or Anthropic `"model"` field (`GET /v1/models`
lists the base ID plus every loaded adapter): `<name>`, `<base_id>:<name>`, and
`"base"` / `<base_id>:base` (unadapted) are accepted; unknown names return HTTP
`404` (`model_not_found`). Interactively, `bare chat` supports `/model [id|url]` to
switch adapters mid-session. Every L1 GPU slot and `.bssd` NVMe prefix-cache entry
mixes the active 128-bit `LoraFingerprint` into its header so distinct adapters
never cross-contaminate DeltaNet/QSA states while v0.5 base `.bssd` files stay
backward-compatible.

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"hermes","reasoning_effort":"low","messages":[{"role":"user","content":"be brief"}],"max_tokens":128}'
export ANTHROPIC_BASE_URL=http://127.0.0.1:8080 ANTHROPIC_MODEL=uncensored
```

Automated verification gates: `python3 -P scripts/bench_lora.py --smoke-synth
--include-experts --out /tmp/lora-v06-smoke` verifies `inspect_lora_ok`,
`routed_expert_inspect`, `lora_spec_equals_plain_greedy`, HTTP `"model"` routing
+ `404`, and concurrent multi-lane heterogeneous Multi-LoRA serving (`0 ULP`).
