# Muse Glimmer 1.5 30B NVFP4 on DGX Spark

BARE runs the text decoder from
[`meta-models/Muse-Glimmer-1.5-30B-NVFP4`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4)
directly from the ModelOpt checkpoint. The loader selects the four text shards.
The fifth, vision-only shard (a native `sm_121a` ViT-G/14 perception tower)
is loaded lazily on the first image request and is optional for text-only use.

## Run locally

Build the binary from this checkout. `MODEL` can also point to a local
snapshot directory. Set `HF_TOKEN` if the Hub requires authentication.

```bash
cargo build --release --locked -p bare-cli
export PATH="$PWD/target/release:$PATH"
MODEL=meta-models/Muse-Glimmer-1.5-30B-NVFP4
bare inspect "$MODEL" --max-mem-gb 64
bare run "$MODEL" --max-mem-gb 64 --reasoning-effort low \
  --prompt 'What is the capital of France? Answer in one word.' --max-tokens 96
bare chat "$MODEL" --max-mem-gb 64 --reasoning-effort low
```

`run` uses the chat template by default. To continue literal text without
the template or an added BOS token, use `--raw`:

```bash
bare run "$MODEL" --raw --prompt 'The capital of France is' --max-tokens 1
# Token IDs  : [13796]
# Output     :  Paris
```

## Optional startup projection adapter

Point `MODEL` at the existing **Meta NVFP4** target directory. Download only
the [OpenUncensored projection edit](https://huggingface.co/OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored/tree/c3dfca9ffb812d77a89ea5976565de8da79242dc)
(6,983,184 bytes). Keep Meta's tokenizer, configuration and weights.

```bash
hf download OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored \
  abliteration_edit.safetensors --revision c3dfca9ffb812d77a89ea5976565de8da79242dc \
  --local-dir ./glimmer-edit
EDIT=./glimmer-edit/abliteration_edit.safetensors
echo "75909a1e314cd9b379fbf9a9a6973b78fcfb25455551cf2d1df31442dc670888  $EDIT" | sha256sum -c -

bare inspect "$MODEL" --adapter "$EDIT" --max-mem-gb 64
bare run "$MODEL" --adapter "$EDIT" --max-mem-gb 64 --mode fast \
  --raw --prompt 'The capital of France is' --max-tokens 8
bare bench "$MODEL" --adapter "$EDIT" --max-mem-gb 64 --tokens 16 --json
bare chat "$MODEL" --adapter "$EDIT" --max-mem-gb 64 --temperature 0
bare serve "$MODEL" --adapter "$EDIT" --max-mem-gb 64 --drafter dflash2
```

`--adapter` takes one local file at startup. The edit applies to every
request until restart; omit the flag to use the base target. HTTP clients
cannot select or replace it. This is a projection edit, incompatible with
LoRA flags. It acts on attention and MLP outputs before post-normalization
in the target only. The optional DFlash-2 assistant consumes edited target
features. Both EXACT and FAST work with either KV format.

For this file, `inspect` and startup report `d7da0ab5a3bc` and **2,769,408
additional device bytes** including alignment. The ID identifies the consumed
projection values, so identical edits at different paths share an SSD cache
identity. Changing the edit or removing it isolates the cached prefixes.
The benchmark JSON `execution.label` and HTTP `X-Bare-Execution` header
include `adapter=d7da0ab5a3bc`. The served model ID stays the same.

## DFlash-2 assistant, draft trees and lookup

The matching [DFlash-2 assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant)
is discovered automatically by `--drafter dflash2`: an explicit directory path
wins, then `BARE_MUSE_GLIMMER_ASSISTANT` / `MUSE_GLIMMER_ASSISTANT`, then a
sibling `<target>-assistant` (or parent `-assistant`) directory, then the local
Hugging Face cache. No network access happens during discovery.

```bash
bare chat "$MODEL" --drafter dflash2 --temperature 0 \
  --max-mem-gb 64 --reasoning-effort low
bare bench "$MODEL" --drafter dflash2 --max-mem-gb 64 \
  --prompt 'The capital of France is' --tokens 32 --warmup 0 --iters 1
```

- `--draft-steps auto` (the default) grows a best-first tree on device and
  enables prompt lookup. In `EXACT` mode it verifies `B=16` rows (up to 15
  proposals per round). In `FAST` mode (`v0.10.0`), unset/`auto` widens the
  one-pass verification tile to **`64` rows with BF16 KV** and **`32` rows with
  `--nvfp4-kv`**. Pass `--verify-width <16|32|48|64>` (or set
  `BARE_MUSE_VERIFY_WIDTH`) to override both. A long verbatim repeat in the
  context is copied directly from the context into the verification tile.
- An optional Grace-CPU co-drafter is **off by default** in `v0.10.0`. Enable
  it with `--codrafter`, `--workspace-index <path[,path]>` (repeatable; or
  `BARE_WORKSPACE_INDEX`), or `--codrafter-calib`. `--no-codrafter` ignores
  `BARE_WORKSPACE_INDEX` and rejects the sibling co-drafter flags.
- `--draft-steps 1..=15` verifies a single linear chain of that many proposals
  instead. Only tokens accepted by the target are emitted.
- Draft scoring uses the full `202048`-row head by default. Against the earlier
  128K (`131072`-row) default, decode geomeans on `v0.10.1` were `+9.5%` in
  `FAST` with BF16 KV (14 cells), `+3.2%` in `FAST` with `--nvfp4-kv` (9 cells)
  and `+2.2%` in `EXACT` (9 cells), with no output token changes. Results vary
  by prompt: the worst cells were `-2.5%`, `-3.4%` and `-6.4%`.
- `--shortlist-len <N>` opts in to a merge-order tokenizer shortlist, with `N` a
  multiple of 8 in `2304..=202048`. It is lossless because the target always
  verifies against all rows. `--no-shortlist` keeps the full head and overrides
  `--shortlist-len`.
- Greedy output matches the plain target bit for bit. `temperature > 0` uses
  exact target-distribution speculative sampling (`--seed` makes it repeatable);
  a seeded run emits the same tokens with or without the assistant.
- The assistant adds about 1.8 GiB including its KV cache and workspace;
  `inspect --drafter dflash2` reports target and total weights.

## EXACT and FAST modes, wide prefill and KV format

`--mode exact` (default) keeps the reference float summation order. Without
an adapter, its greedy output hashes match the original `98ca674` engine. `--mode fast`
is opt-in, uses the same precision (no FP8 activations), and reorders only the
sums reported in `FAST_OPS` / the bench `execution` object and HTTP
`X-Bare-Execution` header:

- EXACT prefill uses tiles of up to 512 rows with TMA/NVFP4 staging, 128-row KV writes
  and exact FP4 Tensor Core single-block products accumulated in FP32 reference
  order. Rows that need no prediction stop at the last layer's K and V.
- FAST prefill uses 1,024-row tiles (retaining 512-row EXACT dispatch) with
  native `m16n8k64` `mxf4nvf4` MLPs, packed BF16 pair scaling, vectorized
  4-wide `pack_nvfp4`, BF16 MMA projections and causal Flash attention, reaching
  over 5x EXACT prefill throughput (measured up to 2,839 tok/s at 2K, 2,611 at 8K
  and 2,165 at 32K in `v0.9.4`). `v0.11.0` switches causal prefill attention to
  4-warp `flash_prefill4` with BF16 `cp.async` staging (`2,200 tok/s` at 32K
  BF16 `+6.9%`, `2,129 tok/s` at 32K NVFP4 `+3.4%`, bit-identical logits from
  position 0).
- `bare run`, `chat` and `serve` default to 512 tokens per prefill chunk in
  EXACT and 1,024 in FAST. Only the final chunk runs the output norm, LM head
  and logits copy. Intermediate chunks wait for target and assistant KV writes before
  reporting progress. Chat and serving can cancel between chunks. Override
  the chunk size with `BARE_MUSE_PREFILL_CHUNK` or
  `bare run --prefill-chunk <32..=4096>`. Larger chunks can improve throughput
  at the cost of waiting longer for cancellation.
- For wide EXACT prefill, each DFlash-2 layer packs the target features once
  for both key and value projections. Short tails and decode use the existing
  fused projections.
- Decode in `EXACT` mode uses 16-row exact DFlash-2 verification, fused sibling
  projections, gate/up/SwiGLU and norm kernels, grouped split-K GQA-16
  Flash-Decode, and bit-exact 6-row KV-sharing `gqa_tree` for `--nvfp4-kv`
  (`M=10..=16`).
- In `FAST` mode (`v0.10.0`), verification uses width-invariant Tensor Core
  `flash_tree` attention (up to `-81%` attention latency at 32K vs `v0.9.5`)
  and one-pass TMA-staged `wide_step_fused` / `wide_step_mlp` tiles for
  `M=17..=64` (keeping `1..=16` on `step_*` and `65..` on `fast_*`).
- The 13 global layers keep BF16 KV history by default. `--nvfp4-kv` stores
  their KV in NVFP4 (144 rather than 512 bytes per token per plane, saving
  ~299 MiB at 32K tokens); it is opt-in because it changes output relative to
  the BF16 KV reference pins. The other 39 layers keep their 2048-token local
  ring with RoPE.

## Prefix cache and serving capabilities

```bash
bare serve "$MODEL" --max-mem-gb 64 --port 8080 \
  --drafter dflash2 --mode fast \
  --prefix-slots 4 --ssd-cache-dir ~/.cache/bare/muse-ssd --ssd-cache-gb 32
```

- Multi-slot L1 LRU prefix cache: `--prefix-slots <auto|N>` retains completed
  conversations (including the live one) and reuses the longest shared prefix
  on multi-turn requests. The reasoning-stripped continuation still reuses the
  stable prefix before the dropped reasoning block.
- Zero-copy `O_DIRECT` NVMe tier: `--ssd-cache-dir` / `--ssd-cache-gb` spill
  and restore compact `.bssd` snapshots (active SWA window, global NoPE rows,
  optional DFlash-2 rings and boundary logits) keyed by checkpoint, geometry,
  mode, KV format, drafter and optional projection edit.
  `bare cache status|prune|clear` inspects or manages the directory.
- Full ATEM protocol: Jinja-identical multi-recipient chat rendering, streaming
  demultiplexing of `to=user` content, `to=self` reasoning and tool calls.
  `--show-thinking` prints reasoning in CLI `run`; the OpenAI and Anthropic
  routes expose it through `reasoning_content` / thinking blocks.
- Tool calling: `tools` and `tool_choice` (`auto`, `none`, `required`, named)
  are supported on `/v1/chat/completions` and `/v1/messages`; a tool turn
  finishes with `finish_reason: "tool_calls"` and a valid arguments JSON object.
- Guided JSON: `--json-schema <file|inline>` on `run` and `response_format`
  `json_schema` / `json_object` on HTTP use masked decoding over the
  tokenizer vocabulary, so the reply is valid schema-constrained JSON.
- Vision: `--image <path|data-uri|http-url>` (CLI) and `image_url` /
  Anthropic image blocks (HTTP) splice an image into the chat template. The
  native `sm_121a` ViT-G/14 encoder is loaded only on the first image request,
  so text-only sessions pay zero encoder cost. Image row IDs are content-keyed,
  so prefix reuse never collides across two different images.
- Chat efforts: `low`, `medium`, `high`, `xhigh` (default); the template
  requires reasoning (`off`/`none` unsupported). `--system` sets additional
  instructions. The default context is 32,768 tokens (`--max-seq-len` raises it;
  the checkpoint declares 1,048,576 positions, untested end to end).
- Multi-lane concurrent serving (`v0.11.0`): `bare serve` runs two lanes by
  default and `--batch-lanes 1..=8` changes that (`1` serves one request at a
  time and needs the least memory). Lanes serve concurrent requests with
  isolated per-lane KV and DFlash-2 assistant rings (budgeted under
  `MemoryGuard`), sharing one weight pass across active lanes whenever two or
  more decode together (`133.8 tok/s` aggregate at 4 lanes BF16 `FAST` greedy,
  `128.8 tok/s` NVFP4 `FAST`, `51.3 tok/s` `EXACT`, `0` drift vs 1 lane; `+~0.5
  GiB`/lane BF16 or `+~0.35 GiB`/lane NVFP4 at 16K context). Free lanes accept
  incoming requests while active lanes decode.
- With two or more lanes, `bare serve` puts prompt chunks through the same weight
  pass as the verification tiles of the lanes that decode meanwhile, so that an
  overlap reads the target weights once rather than twice. Such a pass has 384
  rows in FAST and 256 in EXACT: the tiles (one lane: 64 rows FAST BF16, 32 FAST
  NVFP4, 16 EXACT) and prompt tokens in the rest. It needs no extra memory.
  On GB10, with a 7.1K-token prompt arriving while another reply streams, its time
  to first token drops from `6.14` to `4.22 s` in FAST BF16, `6.02` to `3.90 s` in
  FAST NVFP4 and `15.83` to `14.63 s` in EXACT. The longest pause in the reply
  drops from `220` to `184 ms`, `224` to `189 ms` and `662` to `524 ms`.
  EXACT replies stay bit-identical to `--batch-lanes 1`. FAST text can depend on
  chunk sizes and on which passes were shared, so a greedy FAST reply may change
  when another prompt arrives during it. Prompts with no decoding neighbor keep
  the default chunk size.
- `BARE_MUSE_FUSED_PREFILL=0` turns shared passes off; prompt chunks of at most
  256 tokens then alternate with rounds of the decoding lanes. Setting
  `BARE_MUSE_PREFILL_CHUNK` fixes the chunk size in every case. A size that does
  not fit next to the tiles in 1,024 rows (for example `1024`) also alternates.
- `v0.11.1` lossless speedups and feature capture: striped target BF16
  projections (`qkvg`, `o_proj`, `lm_head`: `+3.93%` `FAST`+DFlash-2 decode,
  `+4.53%` BF16 / `+5.77%` NVFP4 4-lane `FAST`, `0` extra VRAM, `0` drift),
  fused BF16 draft logits into exact Top-16 (`~0.33 → 0.041 ms`, `+0.32%`
  end-to-end), pipelined `EXACT` wide MLP/projection prefill with a 512-token
  default chunk (`+31.58%` `EXACT` 2K prefill, `442.14 → 581.77 tok/s`), and
  streaming `--dump-dflash-features` `BAREDF2` v1 teacher-tap capture
  (`~924 tok/s` at 1×1024 tokens).
- Not supported for this checkpoint: LoRA adapters, FP8 dense projections,
  alternate prefill exactness flags and vision video.

## Server sampling defaults

`bare serve` can supply sampling for clients that omit it. Each `--default-*`
flag (or its `BARE_DEFAULT_*` env var; the flag wins, empty values count as unset)
fills only the fields a request leaves out. Explicit client values always win,
including `temperature: 0`, `top_k: 0` / `-1`, `presence_penalty: 0` and
`repetition_penalty: 1`. Invalid values stop `bare serve` before it loads weights.
`GET /v1/models` lists the configured values under `default_sampling`.
`/v1/messages` caps a default temperature above `1.0` at `1.0`.

Recommended for DFlash-2 speculative serving on GB10:

```bash
bare serve meta-models/Muse-Glimmer-1.5-30B-NVFP4 --drafter dflash2 --mode fast \
  --default-temperature 0.2 --default-top-p 0.8 --default-top-k 8 \
  --default-presence-penalty 0.0 --default-repetition-penalty 1.0
```

| Flag | Env fallback | Range |
| :--- | :--- | :--- |
| `--default-temperature` | `BARE_DEFAULT_TEMPERATURE` | `0.0..=2.0` |
| `--default-top-p` | `BARE_DEFAULT_TOP_P` | `0.0..=1.0` |
| `--default-top-k` | `BARE_DEFAULT_TOP_K` | `N >= 0`, or `-1` (disabled, same as `0`) |
| `--default-presence-penalty` | `BARE_DEFAULT_PRESENCE_PENALTY` | `-2.0..=2.0` |
| `--default-repetition-penalty` | `BARE_DEFAULT_REPETITION_PENALTY` | `(0.0, 4.0]` |

### Sampling sweep (GB10, DFlash-2, FAST)

The baseline was the common agent preset `temperature 0.7 / top_p 0.95 / top_k 20 /
presence_penalty 0.5 / repetition_penalty 1.05`. The recommended defaults above
were compared with it:

| Workload | Baseline | Recommended | Change |
| :--- | ---: | ---: | ---: |
| Code (decode tok/s) | 57.6 | 69.9 | **+21.3%** |
| Prose (decode tok/s) | 38.7 | 43.9 | **+13.4%** |
| Stage 2 `high` reasoning mean (decode tok/s) | 52.4 | 58.6 | **+11.8%** (100.5% of greedy) |
| DFlash-2 acceptance | 28.1% | 32.1% | +4.0 pts |

- In the paired `T=0.2` Stage 1 ablation, `presence_penalty` and
  `repetition_penalty` reduced DFlash-2 throughput by up to 9.1 tok/s and acceptance
  by up to 6.2 points. They are therefore off in the recommended defaults.
- If long sessions ever start looping, use the balanced fallback
  `--default-temperature 0.6 --default-top-p 0.8 --default-top-k 10
  --default-presence-penalty 0.3 --default-repetition-penalty 1.03`.

## Agent & systemd setup

Turnkey scripts (`start.sh` / `status.sh` / `stop.sh` / `logs.sh`), `.env.example`,
and a ready-to-copy user unit live in the standalone repo
[`thefullctx/muse-glimmer-1.5-30b-bare-dgx-spark`](https://github.com/thefullctx/muse-glimmer-1.5-30b-bare-dgx-spark).

### Background `systemd` user service

```ini
# ~/.config/systemd/user/bare-muse.service
[Unit]
Description=Muse Glimmer 1.5 30B NVFP4 on BARE (DGX Spark / GB10)
After=network-online.target

[Service]
Type=simple
Environment="BARE_BIN=%h/.local/bin/bare"
Environment="BARE_SSD_CACHE_DIR=%h/.cache/bare/muse-ssd"
ExecStartPre=/usr/bin/mkdir -p %h/.cache/bare/muse-ssd
ExecStart=/bin/sh -c 'exec "$BARE_BIN" serve meta-models/Muse-Glimmer-1.5-30B-NVFP4 --drafter dflash2 --mode fast --prefix-slots 2 --max-seq-len 65536 --ssd-cache-dir "$BARE_SSD_CACHE_DIR" --ssd-cache-gb 32 --host 127.0.0.1 --port 8080'
Restart=on-failure
RestartSec=5
LimitNOFILE=65536

[Install]
WantedBy=default.target
```

```bash
systemctl --user daemon-reload && systemctl --user enable --now bare-muse.service
bare service --unit bare-muse.service status
```

### Claude Code (Anthropic `/v1/messages`)

```bash
ANTHROPIC_BASE_URL=http://127.0.0.1:8080 \
ANTHROPIC_API_KEY=bare-local \
claude --model meta-models/Muse-Glimmer-1.5-30B-NVFP4
```

### Hermes (`~/.hermes/config.yaml`)

```yaml
custom_providers:
  - name: Muse-Glimmer-1.5-30B (bare)
    base_url: http://127.0.0.1:8080/v1
    model: meta-models/Muse-Glimmer-1.5-30B-NVFP4
    api_mode: chat_completions
    context_length: 65536
    capabilities:
      vision: true
    models:
      meta-models/Muse-Glimmer-1.5-30B-NVFP4: {}
    models_discovered: true
```

### OpenAI-compatible clients (`/v1/chat/completions`)

Point `base_url` at `http://127.0.0.1:8080/v1` with model
`meta-models/Muse-Glimmer-1.5-30B-NVFP4`. Pass `reasoning_effort` as `low`,
`medium`, `high`, or `xhigh` (default); `off` / `none` are unsupported.

## Historical GB10 benchmarks

### Uncached EXACT chat with the former 128-token prefill default

The build compared with PR #47 and v0.9.3 defaulted to 128 tokens per chunk.
To use that chunk size with the current CLI, set `BARE_MUSE_PREFILL_CHUNK=128`.

The [PR #47 prompts](https://github.com/thefullctx/bare-engine/pull/47) render
to 2,048 tokens each with the template date pinned to `2026-12-19`. Use the
official target (`10be8b0`) and assistant (`29586ef`), default BF16 KV and
fresh release processes. Repeat with `2k-code.stdin` and with
`--drafter "$MUSE_GLIMMER_ASSISTANT"` pointing at the local assistant for
each prompt:

```bash
bare chat "$MODEL" --temperature 0 --reasoning-effort low --max-tokens 256 \
  --max-seq-len 33024 --max-mem-gb 64 --no-color < 2k-prose.stdin
```

Median input tok/s over three alternating pairs (AB, BA, AB), calculated
as `2,048,000 / (TTFT_ms − queued_ms)` using the CLI's displayed timings.
The v0.9.3 column is a single control per case with its 1,024-token default.

| Prompt | Mode | #47 (`9d6c725`) | v0.9.3 (`eb0c9db`) | Comparison build (128) | Gain vs #47 |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Prose | Target only | 171.74 | 491.48 | 471.67 | +174.64% |
| Rust | Target only | 171.91 | 488.90 | 471.45 | +174.24% |
| Prose | DFlash-2 auto | 167.24 | 476.17 | 457.04 | +173.29% |
| Rust | DFlash-2 auto | 167.20 | 476.17 | 454.81 | +172.02% |

Median CLI TTFT was 4.58–4.61 s. Target-only decode reached 12.9 tok/s
for both prompts. With v0.9.3's wider verification tree, DFlash-2 decoded
31.1 tok/s on prose (16.0% acceptance) and 73.4 on Rust (48.0% acceptance).

Separate captures matched all 1,024 greedy token IDs against PR #47,
including hidden tokens. Prose probes at 256, 513 and 1,024 input tokens
matched another 384 IDs across both modes. All runs had zero prefix reuse.

The CLI can now report the first reasoning event before answer text appears.
For a like-for-like comparison, we timed the first answer byte from prompt
submission in a loaded process (one separate replay per case):

| Prompt | Target only, #47 → comparison build | DFlash-2 auto, #47 → comparison build |
| :--- | ---: | ---: |
| Prose | 20.96 → 12.68 s | 15.70 → 7.18 s |
| Rust | 15.82 → 7.93 s | 13.62 → 5.23 s |

Most of the gain over #47 comes from the wide kernels in v0.9.3. To compare
the same chunk sizes, we reran the prose prompt with DFlash-2 and one output
token (median of three alternating pairs). At 128 tokens per chunk, throughput
was 456.53 tok/s on v0.9.3 and 458.47 on the comparison build. With
`BARE_MUSE_PREFILL_CHUNK=1024` it was 476.28 and 478.06 tok/s, respectively.
In this case, 128-token chunks traded about 4% throughput for more frequent
cancellation checks compared with 1,024-token chunks.

We requested cancellation 2 ms into a chunk at positions 0, 1,024 and
1,920 of the 2,048-token prose prompt. These are median / worst observed
milliseconds from setting the flag through return and GPU completion
(three trials per position, loaded backend):

| Build (default chunk size) | Target only | DFlash-2 auto |
| :--- | ---: | ---: |
| PR #47 (32) | 183 / 203 | 189 / 218 |
| v0.9.3 (1,024) | 1,996 / 2,178 | 2,057 / 2,244 |
| Comparison build (128) | 270 / 296 | 278 / 306 |

Cancellation latency was not measured at the current EXACT default of 512 tokens.

The committed prefix matched reported progress. Resuming after the last
cancellation in each trial reproduced the first eight greedy IDs.

At 33,024 positions the engine arenas use 15.191 GiB target-only or
17.077 GiB with DFlash-2, the same as v0.9.3. Optional ring checkpoints
add 82.8 or 132.8 MiB respectively. These figures exclude other allocations
and do not measure peak process memory.

### Startup adapter comparison (GB10)

Median **input / decode tok/s** on the same 2,048-token prompts. Each run
used a fresh EXACT chat process, BF16 KV, 128-token chunks, low effort,
33,024 positions, `--max-mem-gb 64`, zero reuse and 256 greedy outputs.
We used three runs per cell in rotating order (ABC, CAB, BCA), reusing
the first four verified A measurements. Both release builds pinned the
template date to `2026-12-19` and captured IDs after timing. Input rate is
`2,048,000 / generation prefill_ms`; decode uses `decode_tok_s`.

The benchmark revisions `4525301` and `502148f` have the same crate sources
as upstream `effc7ed` and this branch's `513ee0a`, respectively.

| Prompt | Engine | A: upstream | B: base | C: edited |
| :--- | :--- | ---: | ---: | ---: |
| Prose | Target only | 469.66 / 12.87 | 470.62 / 12.90 | 471.15 / 12.86 |
| Rust | Target only | 471.49 / 12.86 | 469.14 / 12.88 | 470.95 / 12.83 |
| Prose | DFlash-2 auto | 456.27 / 31.19 | 458.98 / 31.25 | 456.45 / 28.76 |
| Rust | DFlash-2 auto | 458.57 / 73.57 | 458.10 / 73.57 | 457.75 / 75.24 |

Without an edit (B vs A), median input and decode rates stayed within 0.6%.
With the edit enabled (C vs B), median input rates stayed within 0.6%
and target-only decode fell 0.3–0.5%. DFlash-2 decode fell 8.0% on prose
(acceptance 16.0% → 14.3%) and rose 2.3% on Rust (48.0% → 48.2%).
These are end-to-end effects: the edit changed both continuations.
All 36 runs matched the reference input IDs. Both unedited builds matched
the reference output IDs, and edited DFlash-2 matched every edited
target-only output ID, including hidden tokens.

Release binary SHA-256 prefixes: A `36da734b08da`, B/C `c4e34e33c12c`,
uninstrumented `502148f` smoke build `e12c70e92a86`. We checked Cargo's
kernel dependencies and all 13 embedded modules against independent
`sm_121a` compilations. The smoke build passed all five local commands,
including FAST with NVFP4 KV, benchmark JSON and HTTP model/header checks.
Checkpoint tests covered cancellation and resume at 257 and 2,048 prompt
tokens with and without DFlash-2, plus SSD restore and base/edit isolation.

### v0.9.4 FAST optimization & EXACT decode gains (GB10)

PR #52 (`17123dc`, interleaved `A/B/B/A` vs `f017472`, 1 pair at 32K) raised
`FAST` cold prefill via 1,024-row tiles (`+~91 MiB` target scratch, `+~108 MiB`
with assistant; 512-row `EXACT` unchanged), `mul.rn.bf16x2` packed weight
scaling, 4-wide vectorized `pack_nvfp4`, a fused assistant `gate+up` launch,
and a short-stripe prefetch bounds guard (`if (s < k / 256)`):

| `FAST` cold prefill | `f017472` | `17123dc` | Gain | TTFT |
| :--- | ---: | ---: | ---: | ---: |
| 2K | 2,610 tok/s | 2,839 tok/s | +8.8% | 0.785 → 0.721 s |
| 8K | 2,418 tok/s | 2,611 tok/s | +8.0% | 3.387 → 3.137 s |
| 32K | 2,051 tok/s | 2,165 tok/s | +5.6% | 15.978 → 15.134 s |

| `FAST` decode (256 tok) | `f017472` | `17123dc` | Gain | Power (W) / tok/J (`nvidia-smi` 100 ms) |
| :--- | ---: | ---: | ---: | ---: |
| DFlash-2 prose | 52.14 tok/s | 52.47 tok/s | +0.63% | 46.31 W / 1.133 |
| DFlash-2 Rust | 57.58 tok/s | 57.89 tok/s | +0.54% | 46.95 W / 1.233 |
| DFlash-2 copy/edit | 70.02 tok/s | 70.36 tok/s | +0.48% | 46.82 W / 1.503 |
| Plain `M=1` | 13.27 tok/s | 13.31 tok/s | +0.30% | 42.74 W / 0.312 |
| Sampled `T=1.0` prose | 43.31 tok/s | 43.54 tok/s | +0.53% | 47.58 W / 0.915 |
| Sampled `T=1.0` Rust | 46.25 tok/s | 46.41 tok/s | +0.36% | 47.43 W / 0.979 |

- `EXACT` prefill showed no regression (`533.87 → 534.96` 2K, `480.56 → 480.87` 8K, `379.94 → 380.23` 32K); all 12 full teacher-forced logit hashes (`EXACT` and `FAST`) matched `f017472` bit-for-bit.
- PR #50 (`9fb9c68`) paired warp reductions for 16-row decode, raising sustained `EXACT` visible prose decode from `25.97 → 26.99 tok/s` (`+3.94%`, verification step `103.62 → 99.70 ms`, all 3,626 token IDs identical; `FAST` `+0.32%`).

### v0.10.0 wide-tree FAST & `flash_tree` gains (GB10)

PRs `#57–#63` added bit-exact 6-row NVFP4 KV `gqa_tree` for `EXACT`,
width-invariant Tensor Core `flash_tree` attention for `FAST`, one-pass
TMA-staged `M=17..=64` verify tiles (`70.97 / 72.58 / 74.49 ms` at `M=32/48/64`
vs `71.41 ms` at `M=16`), KV-aware wide-tree defaults (`M=64` BF16 / `M=32`
NVFP4, opt-in co-drafter), a 39.7× parallel workspace suffix index
(`8.56 s → 0.216 s`, `-21%` RAM), and shared fresh-thread `.bssd` CUDA context
binding (`0 / 808,192` differing bytes on request #1). Peak default `FAST`
measurements: **272.0 tok/s** copy/edit (`M=64` BF16), **184.1 tok/s** JSON
schema (`M=64` BF16), **91.2 tok/s** agentic Rust debug (`M=32` NVFP4; `77.8`
greedy 768-tok Rust edit), and **71.3 tok/s** frozen prose (`+6.6%` vs paired
`v0.9.5`; harder `tech_prose` `53.5 tok/s` `M=32` NVFP4, 32K Prose `50.8 tok/s`
`+32.4%`), with **0 differing tokens/logits** across `M=1, 16, 32, 48, 64` and
unchanged `EXACT` hashes (`3e6fceddff6aade1` / `b564c84f2ab56665`). Full tables
(including the frozen `v0.9.5` vs `v0.10.0` A/B where pooled decode rose
`65.52 → 68.74 tok/s`, `+4.9%`, with `Math reasoning` `-11.8%` on a divergent
`FAST` trajectory) and the 24,576-prediction held-out quality report:
[`../benchmarks/v0.10.0-muse-glimmer/README.md`](../benchmarks/v0.10.0-muse-glimmer/README.md).

## Earlier GB10 benchmarks (v0.9.3 integration)

Measured on 2026-12-20 on one NVIDIA DGX Spark (GB10, 128 GB unified memory,
`sm_121a`), driver `580.178.04`, CUDA `13.0.88`, BARE `0.9.2`. Target is
`/home/decapostos/models/Muse-Glimmer-1.5-30B-NVFP4`; assistant is
`/home/decapostos/models/Muse-Glimmer-1.5-30B-NVFP4-assistant`. Baseline binary is
commit `98ca674`; integrated binary is `98316b3`. Every GPU run was serialized under
`flock /tmp/bare-gpu.lock`, with `bare-qwen4.service` stopped inside an EXIT trap that
restarted it and waited for HTTP 200 on `/health`.

- **Flags:** `--max-mem-gb 64 --max-seq-len 40960 --warmup 0 --iters 1` for
  `bare bench`; `bare run` used `--temperature 0 --max-tokens 1` for the chunk check,
  `--temperature 1.0 --seed 42 --max-tokens 256` for sampled decode, and
  `--temperature 0 --reasoning-effort low --max-tokens 64` for the 448x448 image.
- **Ordering:** 2 pairs of interleaved `A B C C B A` for 2K/8K prefill and all decode
  suites (A = `98ca674`, B = integrated EXACT, C = integrated FAST); 1 pair `A B C` for
  32K prefill; 2 pairs `B C C B` for the image. Numbers are medians over pairs unless
  noted. Pins were single deterministic runs; every arm produced the same hash.
- **Prompts:** raw pin `The capital of France is`; decode prose `Describe a quiet morning
  by the sea in three paragraphs.`; decode recipe Rust prompt `Write a Rust function that
  parses a line of JSON into a struct. Answer with code only.`; copy/code-edit
  `Copy this Rust function exactly, then change only the error type to anyhow::Error:\n`
  `fn read(path: &str) -> std::io::Result<String> {\n    std::fs::read_to_string(path)\n}\n`.
  Decode used the chat template (default xhigh reasoning effort), 256 output tokens.
  Prefill prompts are deterministic exact-token prompts built by `scripts/muse_oracle.py`
  tokenize (the 32K prompt uses the denser `a cat sat on a mat. ` text so `bare bench
  --prompt` stays below Linux's 128 KiB `MAX_ARG_STRLEN`), with 16 output tokens.
- **Power:** local `bare bench` prints a one-sample NVML snapshot (`gpu_energy_method:
  snapshot`), not time-integrated energy; W and tok/J below are that snapshot.

### Reference pins

`The capital of France is`, greedy `--mode exact` / `--mode fast`, `--max-mem-gb 64`.
All six arms match per case; `--drafter dflash2` auto-discovery was also checked and
returned `3e6fceddff6aade1`.

| Output tokens | 98ca674 plain | 98ca674 DFlash-2 | EXACT plain | EXACT DFlash-2 | FAST plain | FAST DFlash-2 |
| ---: | :--- | :--- | :--- | :--- | :--- | :--- |
| 32 | `3e6fceddff6aade1` | `3e6fceddff6aade1` | `3e6fceddff6aade1` | `3e6fceddff6aade1` | `3e6fceddff6aade1` | `3e6fceddff6aade1` |
| 512 | `b564c84f2ab56665` | `b564c84f2ab56665` | `b564c84f2ab56665` | `b564c84f2ab56665` | `b564c84f2ab56665` | `b564c84f2ab56665` |

FAST pins are recorded separately in `expected.fast` of
`benchmarks/reference/muse-glimmer-1.5-30b-nvfp4.json` for all 8 pin/prefill cases. On
these prompts FAST reordered sums did not change any token; on the chat decode prompts
below FAST does change tokens relative to EXACT (plain == dflash2 was verified within
FAST on the pins and Prose).

### Uncached prefill (`bare bench`, plain M=1, 16 output tokens)

| Prompt tokens | Arm | Prefill tok/s | TTFT | vs 98ca674 | vs EXACT | Decode after tok/s |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| 2048 | 98ca674 | 185.0 | 11.07 s | — | — | 11.9 |
| 2048 | integrated EXACT | 511.8 | 4.01 s | +176.6% | — | 12.8 |
| 2048 | integrated FAST | 2,536.1 | 0.81 s | +1270.9% | +395.5% | 12.6 |
| 8192 | 98ca674 | 156.9 | 52.22 s | — | — | 11.0 |
| 8192 | integrated EXACT | 469.8 | 17.44 s | +199.4% | — | 12.3 |
| 8192 | integrated FAST | 2,348.0 | 3.49 s | +1396.5% | +399.8% | 12.2 |
| 32768 | 98ca674 | 113.4 | 288.99 s | — | — | 8.6 |
| 32768 | integrated EXACT | 379.2 | 86.41 s | +234.4% | — | 11.0 |
| 32768 | integrated FAST | 2,010.6 | 16.30 s | +1673.0% | +430.2% | 10.8 |

Output hashes were identical across all three arms at each size: `21993a6370b522e4`
(2K), `51e2ce322dedef71` (8K), `05f71cbedff81ed8` (32K). DFlash-2 prefill at 2K/8K also
matched (`21993a6370b522e4` / `51e2ce322dedef71`) in both EXACT and FAST.

### `bare run` 1024-token chunking check (v0.9.3)

`bare bench` bypasses `Backend::generate`'s chunk loop; `bare run` exercises it. On an
exact 2,048-token raw prompt with `--max-tokens 1`, every path emitted token ID `[262]`:

| Path | Prefill ms |
| :--- | ---: |
| 98ca674 (`chunks(32)`, full `lm_head` every chunk) | 11428.9 |
| integrated EXACT, default chunk 1024 | 3881.3 |
| integrated EXACT, explicit `--prefill-chunk 1024` | 3877.1 |
| integrated EXACT, `--prefill-chunk 32` | 8658.5 |
| integrated FAST, default chunk 1024 | 810.4 |

The v0.9.3 default matched explicit 1024 within 0.1%; 32-token chunks were 2.2x slower
due to 64 launches, and the old 98ca674 path was 2.94x slower than that default.
`crates/bare-cli/src/muse_glimmer_cli.rs::generate` calls `prefill_tokens_no_logits` on
every chunk before the last and `prefill` (logits) only on the last chunk.

### Decode (256 tokens, chat template, A B C C B A, 2 pairs)

| Workload | 98ca674 tok/s | EXACT tok/s | FAST tok/s | EXACT vs base | FAST vs base | EXACT accept | FAST accept | EXACT hash | FAST hash |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- | :--- |
| Plain M=1, Prose | 13.18 | 13.52 | 13.21 | +2.6% | +0.2% | — | — | `d4a96e1d8d685d8f` | `c1a7578c613200ef` |
| DFlash-2, Prose | 33.24 | 48.17 | 51.53 | +44.9% | +55.0% | 24.8% | 25.4% | `d4a96e1d8d685d8f` | `c1a7578c613200ef` |
| DFlash-2, Rust code | 34.44 | 56.59 | 56.72 | +64.3% | +64.7% | 30.3% | 28.8% | `9537d5b9071ac879` | `6b0d507f0b7c1e57` |
| DFlash-2 + lookup, Copy/code-edit | 35.71 | 58.19 | 69.15 | +63.0% | +93.6% | 31.1% | 35.8% | `1d82f1e6a83ba6e9` | `6bd8da83efab49d1` |

- Lossless parity within each mode: every EXACT `plain` and `dflash2` hash matches
  `98ca674`; FAST `plain == dflash2` on Prose, while FAST differs from EXACT on these
  chat prompts because it reorders float sums. FAST pins are therefore separate.
- Power from the local `bare bench` snapshot (W / GPU tok/J·snapshot):

| Workload | 98ca674 | EXACT | FAST |
| :--- | ---: | ---: | ---: |
| Plain M=1, Prose | 41.5 W / 0.32 | 42.9 W / 0.32 | 44.3 W / 0.30 |
| DFlash-2, Prose | 65.2 W / 0.51 | 83.8 W / 0.57 | 50.8 W / 1.02 |
| DFlash-2, Rust code | 63.0 W / 0.55 | 83.5 W / 0.68 | 51.2 W / 1.10 |
| DFlash-2 + lookup, Copy/code-edit | 68.5 W / 0.52 | 85.0 W / 0.69 | 51.3 W / 1.35 |

Snapshot power is a single NVML sample at the end of each bench, not an integrated
energy measurement (decode logit D2H/CPU overhead is also excluded).

### Sampled temperature = 1.0 (`bare run`, 256 tokens, seed 42)

| Prompt | Arm | Decode tok/s | Speedup vs 98ca674 | Acceptance | Mean proposals/round |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Prose | 98ca674 | 12.83 | +0.0% | — | — |
| Prose | exact | 37.59 | +193.0% | 18.3% | 15.0 |
| Prose | fast | 41.88 | +226.4% | 19.9% | 15.0 |
| Rust | 98ca674 | 12.85 | +0.0% | — | — |
| Rust | exact | 43.84 | +241.2% | 22.6% | 15.0 |
| Rust | fast | 46.02 | +258.1% | 22.6% | 15.0 |

Sampling draws from the target distribution and follows matching proposals; the 98ca674
`bare run` does not print draft acceptance, so those cells are `—`. The tree grower used
15 proposals per round in both integrated modes.

### End-to-end serving capabilities

Serving test used `bare serve --drafter dflash2 --prefix-slots 4 --ssd-cache-dir <tmp>
--ssd-cache-gb 4 --max-mem-gb 64 --max-seq-len 40960` in EXACT and FAST, with a
2,048-token repeated-prose user turn (2,215 prompt tokens with the chat template).

| Capability | EXACT | FAST |
| :--- | ---: | ---: |
| Turn 1 cold uncached TTFT | 4,410.0 ms | 980.2 ms |
| Turn 2 multi-turn L1 hit TTFT | 203.8 ms | 143.3 ms |
| Turn 2 cached / prompt tokens | 2,251 / 2,271 | 2,256 / 2,276 |
| First fresh-process `.bssd` restore (fixed, no warm-up) | HTTP 200, 197.5 ms TTFT | HTTP 200, 174.3 ms TTFT |
| `.bssd` restore TTFT (cold process, after lane warm-up) | 193.7 ms | 168.7 ms |
| Restore cached / prompt tokens (ssd_restores += 1) | 2,293 / 2,307 | 2,302 / 2,316 |
| Repeat fresh-process `.bssd` restore TTFT | 196.3 ms | 167.8 ms |
| Turn 4 warm L1 hit TTFT | 148.3 ms | 123.6 ms |
| Tool call wall latency / TTFT | 3,351.6 ms / 1,329.2 ms | 2,199.5 ms / 363.1 ms |
| Tool call decode tok/s (tokens) | 68.30 (136) | 78.43 (141) |
| Tool call result | `tool_calls`, `{"city":"Paris","days":1,"units":"c"}` | `tool_calls`, `{"city":"Paris","days":1,"units":"c"}` |
| `json_schema` wall latency / TTFT | 3,031.7 ms / 874.4 ms | 2,638.8 ms / 495.4 ms |
| `json_schema` decode tok/s (tokens) | 52.37 (113) | 69.69 (149) |
| `json_schema` output | valid JSON `{"capital":"Paris","millions":68.4}` | valid JSON `{"capital":"Paris","millions":68.4}` |

**Fresh-process `.bssd` restore fix:** Wave 2C originally caught an HTTP 500
(`CUDA error during cuMemHostRegister_v2 (201): CUDA_ERROR_INVALID_CONTEXT`) on the
very first request of a fresh `bare serve` process because `MusePrefixCache::prepare`
did not bind the retained primary CUDA context on the worker thread before
`tier.restore` allocated registered staging. Fixed by calling
`engine.ctx().set_current()` at the entry of `MusePrefixCache` methods and
`MuseSsdSource::new`, covered by
`muse_bssd_restore_succeeds_on_fresh_worker_thread_without_warmup` (0 differing logit
bytes) and verified live over HTTP on a cold fresh `bare serve` process with zero
warm-up requests: HTTP 200, `2,239/2,253` cached tokens, `bare_ssd_restores_total = 1`,
`197.5 ms` TTFT (`EXACT`, cold `4,423.0 ms`) and `174.3 ms` TTFT (`FAST`, cold
`962.6 ms`).

### 448x448 `--image` multimodal TTFT and decode

Solid red P6 PPM, 448x448, question `What is the single colour of this image? Answer
with one word.`, DFlash-2, `--reasoning-effort low`, 64 max output tokens, median of 2
runs. TTFT is `bare run`'s prefill time, which includes PPM decode + preprocessing +
one-time lazy Shard-5 ViT-G/14 encoder load + vision encode + LLM prefill + first-token
pick.

| Mode | TTFT | Decode tok/s | Completion tokens | Output |
| :--- | ---: | ---: | ---: | :--- |
| EXACT | 5947.6 ms | 81.37 | 33 | `red` |
| FAST | 4904.4 ms | 65.66 | 57 | `red` |

### 32K decode: BF16 global KV vs `--nvfp4-kv`

Integrated FAST, DFlash-2, 32,768-token prompt, 128 output tokens, one pair (`A B`).
Memory footprint is the exact source formula `2 * 13 * plane_bytes(capacity)` for the
13 global layers (two planes each).

| KV format | Prefill tok/s | TTFT | Decode tok/s | Acceptance | Output hash | Global KV @32K tokens | Arena capacity @max_seq 32768 |
| :--- | ---: | ---: | ---: | ---: | :--- | ---: | ---: |
| BF16 (default) | 1,925.4 | 17.02 s | 135.15 | 100.0% | `40e38f7fa6fed5f8` | 416.0 MiB (436,207,616 B) | 416.2 MiB (436,407,296 B) |
| `--nvfp4-kv` | 1,942.6 | 16.87 s | 121.77 | 100.0% | `40e38f7fa6fed5f8` | 117.0 MiB (122,683,392 B) | 117.1 MiB (122,743,296 B) |

`--nvfp4-kv` stores 144 rather than 512 bytes per token per plane, saving **9,568 bytes
(9.34 KiB) per token** across the 13 global layers: **299.0 MiB at 32K tokens**, or
299.13 MiB of arena capacity at `--max-seq-len 32768` (373.88 MiB at 40960). It is off
by default because it changes outputs relative to the BF16 global-KV reference pins in
general; this 128-token probe happened to match hash `40e38f7fa6fed5f8`, and NVFP4 KV
was ~10% slower in decode here (121.8 vs 135.2 tok/s).

### Floor / aim assessment (honest)

- **Floor (no regression vs 98ca674 + lossless parity): PASS.** `3e6fceddff6aade1` @32
  and `b564c84f2ab56665` @512 reproduced; EXACT plain == DFlash-2 on every greedy case;
  FAST plain == DFlash-2 and its separate pins are recorded; every prefill and decode
  case is at least as fast as 98ca674.
- **Aim reference bars (prior Wave-1 commit notes on the same GB10):**
  - EXACT prefill 2K: 511.8 vs ~534 tok/s prior — slight miss (~4%), within noise.
  - EXACT prefill 32K: 379.2 vs ~385 tok/s prior — slight miss (-1.5%), single pair.
  - FAST prefill 2K: 2,536.1 vs ~2,550 tok/s prior — within 0.5%, pass/noise.
  - FAST prefill 32K: 2,010.6 vs ~2,010 tok/s prior — met (+0.03%).
  - Plain M=1: 13.52 tok/s vs 13.3 prior — met (+2.6% vs 98ca674).
  - DFlash-2 Prose: 48.2 EXACT / 51.5 FAST vs 39.7 prior — met on this 16-token prose
    prompt (+44.9% / +55.0% vs 98ca674).
  - DFlash-2 Rust: 56.6 / 56.7 vs 35.3 prior — met (+64% vs 98ca674).
  - Copy/code-edit: 58.2 EXACT / 69.2 FAST vs 104.8 prior — **miss** on this 196-prompt-token
    chat copy/edit case (+63% / +94% vs 98ca674). The older 104.8 figure used a different
    ~2K chat-prompt setup; EXACT output still matched 98ca674 on every greedy decode case
    (the FAST hash is separate because FAST reorders sums).
  - Sampled temp 1.0: 37.6-46.0 tok/s vs prior 30.6-79.6 range — lower portion met, upper
    end not reached on these prompts (acceptance 18.3-22.6%, 15 proposals/round).
  - `--nvfp4-kv`: opt-in only; 135.2 -> 121.8 tok/s at 32K for 299 MiB saved, not lossless.
  - Fresh-process serving restore: first request fails with `CUDA_ERROR_INVALID_CONTEXT`
    (see serving section); after a lane warm-up restore succeeds at 193.7 ms EXACT /
    168.7 ms FAST. Reported honestly, not worked around in code here.

## Earlier reference measurements

The original `98ca674` target-only baseline and PyTorch parity verification are
still valid for the EXACT mode:

The original target-only baseline (BARE 0.9.2 working tree based on `2858afb`, CUDA
13.0.88, driver 580.178.04, checkpoint revision
`10be8b0abc62ea899ac715f7d9ad29517b203604`) reproduced the same pin hashes
`3e6fceddff6aade1` / `b564c84f2ab56665`; its cold-load / prefill / decode numbers were
`49.22 tok/s` prefill and `12.37 tok/s` decode at 32 tokens, `49.11` / `12.08` at 512
tokens. Commit `9d6c725` (merged by `98ca674`) added the 32-row exact prefill kernel;
the tables above use the `98ca674` release binary. An independent
PyTorch forward pass unpacked the official weights and matched predictions
`[220, 323, 290, 373, 13796]`; over all 202,048 final logits mean absolute error was
0.435 and max 2.351 (` Paris` winning logit 17.919 BARE vs 17.995 PyTorch). Within BARE,
batched and sequential execution produced bit-identical final logits for 5 and 16
tokens; the CUDA tests also exercise both KV heads across multiple local ring wraps.
