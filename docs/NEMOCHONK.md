# NemoChonk-Nano-95B-A7B-Preview (Mistral 5 Nano)

GB10 serving and architecture notes for `NemoChonk-Nano-95B-A7B-Preview`
(`mistral/Mistral5-NemoChonk-Preview`). Grounded in `params.json`,
`consolidated.safetensors.index.json`, and `tekken.json` for the checkpoint
at `/home/spark/NemoChonk-Nano-95B-A7B-Preview`. Detection and inspection
live in `crates/bare-model/src/nemochonk_config.rs`; this doc is the
operator-facing summary, not a second source of truth.

## At a glance

| Property | Value |
|---|---|
| Total / active params | ~95B total, ~7B active per token (A7B) |
| Hidden dim / vocab | 3072 / 262144, untied embeddings |
| Sublayers / blocks | 72 sublayers grouped into 40 decoder blocks |
| Mixers | 32 Gated DeltaProduct (`M`), 8 DSA sparse-MQA (`*`) |
| FFNs | 4 dense (`-`), 28 Shortcut-MoE (`E`), 8 mixer-only |
| Experts | 512 routed, top-10, plus shared experts; routed scale 3.16 |
| Max position | 1048576, no RoPE anywhere (`nope`) |
| Expert storage | MXFP4 packed (`PackMxfp4RoutedExperts`), BF16 trunk by default |
| KV cache | FP8 DSA + FP8 indexer (target), BF16 KV + FP8 indexer (MTP) |
| KV bytes/token | 6436 (5280 target + 1156 MTP) |
| Sampling | `temp=1.0, top_p=1.0, min_p=0.005` |

## Architecture

### Hybrid pattern

`hybrid_layer_pattern` (72 chars) is
`M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-`.
Each `M` or `*` starts a block; an immediately following `-` or `E` belongs
to that block, and consecutive mixers have no FFN. The 8 DSA mixers sit at
sublayers 5, 12, 21, 30, 39, 48, 57, 64; the 4 dense FFNs at 1, 3, 69, 71.

### Wide residual

Three residual streams (`num_residuals = 3`, `max_forget = 0.1`), all
initialised to the token embedding. Every mixer and FFN reads a
logit-weighted, RMS-normalised mix of the streams and writes back with a
per-stream write/retention gate. The final readout uses
`wide_residual_readout.read_logit` and `norm.weight`; the LM head runs in
FP32 (`unemb_logits_in_fp32 = true`).

### Gated DeltaProduct (32 layers)

24 QK heads (dim 128), 24 V heads (dim 64), 3 Householder reflections,
depthwise causal conv1d (kernel 4, SiLU). Recurrent FP32 state
`S[n_v_heads, v_head_dim, qk_head_dim]`; decay applies only on the first
Householder step, and the output is read after the last. Output is
RMSNorm-gated with SiLU, then projected by `wo`.

### DSA sparse-MQA (8 layers)

16 heads, 1 KV head, head dim 256, no RoPE. A lightning indexer
(4 heads, dim 128, `topk = 2048`) scores cached keys in FP8 and attends
only the top-2048 causal keys once the context exceeds `topk`. Target KV
is FP8 E4M3 (528 B/token); the indexer is FP8 (132 B/token).

### Shortcut-MoE (28 layers)

The routed path reads the pre-mixer stream (`shortcut_in`); the shared
path reads the post-mixer stream (`ffn_in`). Routing is sigmoid scores
plus `router_biases`, top-10 by score, renormalised and scaled by 3.16.
Routed experts run through a latent bottleneck (768 -> 4096 -> 768) with
squared-ReLU activations clamped by `tanh` at scale 16.0.

### MTP drafter

One sequential MTP layer (`depth = 3`, `norm_strategy = "megatron"`),
sharing the target embeddings and LM head. Single residual stream, DSA
attention with BF16 KV and FP8 indexer, Shortcut-MoE FFN. It is a
speculative drafter, not a second model.

By default, the drafter builds a GPU two-stage `PCA-256 -> Top-2048` head:
the MTP hidden state is projected into a 256-dimensional PCA space, the
top 2048 tokens are gathered, and those rows are rescored in BF16 against
the target's `output.weight`. The PCA basis is cached on disk as a
`BAREPCA1` `.bpca` file under `BARE_PCA_CACHE_DIR`, or under
`$HOME/.cache/bare/pca` when that variable is unset. The target still
verifies with its own LM head. Overrides: `BARE_NEMOCHONK_PCA_MTP_HEAD=0`
(packed Q4 head), `BARE_NEMOCHONK_Q4_MTP_HEAD=1` (force the Q4 head),
`BARE_NEMOCHONK_FULL_MTP_HEAD=1` or `--no-shortlist` (full BF16 head),
`--shortlist-len <N>` (static BF16 shortlist), and `--drafter none`
(plain decode).

### Checkpoint quirks

- For `E` blocks, all FFN-side tensors (`ffn_norm`, `ffn_connection`,
  `experts.*`, `gate`, `router_biases`, `routed_expert_*`,
  `shared_experts.*`, `shortcut_moe_*`) live under the mixer sublayer
  `layers.{m}.*`, not `m+1`. Dense (`-`) FFNs do use `layers.{m+1}.*`.
- Vision tensors (`vision_encoder.*`, `patch_merger.*`,
  `pre_mm_projector_norm.*`, `vision_language_adapter.*`) are skipped for
  text-only serving.
- `qscale_weight` (F32 pow2, `[out, in/32]`) exists only on DSA
  projections, dense FFNs, shared experts, and MTP. GDP projections,
  `gate.weight`, routed experts, and embeddings are plain BF16.

## Inspecting a checkpoint

```sh
bare inspect /home/spark/NemoChonk-Nano-95B-A7B-Preview
```

Prints the block/mixer/FFN census, active params, the weight breakdown
(MXFP4 experts, BF16 trunk, embed+head, MTP, vision skipped), KV
bytes/token, recommended sampling, and the VMM KV mode. Detection
requires the hybrid GDP + wide-residual triple in `params.json`.

## Serving on GB10

```sh
bare serve /home/spark/NemoChonk-Nano-95B-A7B-Preview --drafter mtp --vmm-kv \
  --default-temperature 1.0 --default-top-p 1.0 --default-min-p 0.005
```

`--default-min-p` (and its `BARE_DEFAULT_MIN_P` env fallback) sets the
server-wide `min_p` floor; per-request values still override it. The
recommended defaults above match the checkpoint's published sampling.
Bind to `127.0.0.1` unless you have a reason not to.

KV is demand-paged through the VMM slab allocator (see
`docs/VMM_KV_SLABS.md`); `BARE_DISABLE_VMM=1` is the kill-switch.
Prefix checkpoints use the `.bssd` v2 format (see `docs/CHECKPOINTS.md`).

## Verifying

```sh
scripts/verify_nemochonk_gpu.sh --dry-run --allow-live-serve
scripts/verify_nemochonk_gpu.sh --only synth
scripts/verify_nemochonk_gpu.sh --only real --model-dir /home/spark/NemoChonk-Nano-95B-A7B-Preview
```

Targets: `synth` (GB10 CUDA kernel + engine parity `--ignored` tests), `real`
(inspect + params parse), `mtp` (MTP + lossless speculation `--ignored` GPU
tests), `vmm` (VMM slab `--ignored` GPU test), `checkpoints` (`.bssd` v2
bitwise continuation `--ignored` GPU test), `serve`. Execute mode serialises
behind `flock -x /tmp/bare-gpu.lock` and refuses to run over a live
`bare serve` unless `--allow-live-serve` is given. `--dry-run` never takes the
lock.

### Benchmarking prefill & TTFT

`scripts/bench_nemochonk_prefill.sh` runs `bare bench` once per requested
prompt length and drafter mode (`none`, then `mtp` for `--drafter both`),
parses each run's `--json-out` JSON with `python3`, and prints a summary
table (`Prompt | Mode | TTFT (ms) | Prefill (tok/s) | Decode (tok/s) |
Acc/Rd | Hash`). Prompts are deterministic synthetic text passed via
`--prompt` (the word `hello ` repeated the requested number of times);
the script uses no `--prompt-file`, and the
actual `prompt_tokens` is taken from the bench JSON output. Execute mode
serialises behind `/tmp/bare-gpu.lock` and refuses to run while a live
`bare serve` holds the GPU unless `--allow-live-serve` is given.

```sh
scripts/bench_nemochonk_prefill.sh --dry-run
scripts/bench_nemochonk_prefill.sh --dry-run --allow-live-serve --lengths 30,506 --drafter mtp
scripts/bench_nemochonk_prefill.sh --lengths 30,128,506,2048,4052,8192 --drafter both --json-out /tmp/nemochonk-prefill.json
```

## Measured GB10 Performance

Measured on `d381` (NVIDIA GB10, `NemoChonk-Nano-95B-A7B-Preview`, BF16 trunk,
MXFP4 routed experts):

| Metric | Value |
|---|---|
| Cold load (56 GiB, windowed `pread` + pinned staging) | `17.2 s` plain / `19.8 s` with MTP (down from `282.6 s`) |
| Plain decode (`--drafter none`) | `24.2–24.4 tok/s` |
| MTP-3 Q4 full-262K (`2+2`, 30 → 96 tok, bit-exact) | `45.5 tok/s` (`1.76` accepted/round) |
| MTP-3 Q4 full-262K (Rust CSV coding, 38 → 256 tok, bit-exact) | `37.4 tok/s` (`1.26` accepted/round) |
| MTP-3 Q4 full-262K (`bare bench`, 506 → 634 tok, bit-exact) | `61.5 tok/s` (`2.74` accepted/round, `1.57` GPU tok/J) |
| Unified memory / VMM KV | `62.8 / 121.6 GiB` (`58.9 GiB` free) @ 8,194 ctx |
| Exact 4-token PyTorch oracle parity (`[1, 3, 19227, 4]`) | Top-1 `id=34 [THINK]` (`19.1790` vs `19.1738`, `abs_diff = 0.0052`, `19/20` overlap) |

### Wave 1 prefill & TTFT (A/B vs `v0.14.0`, `--drafter none`)

| Prompt (`actual`) | `v0.14.0` TTFT | Wave 1 TTFT | `v0.14.0` Prefill | Wave 1 Prefill | Speedup | Decode (`v0.14.0` → W1) | Output hash |
|---|---|---|---|---|---|---|---|
| `506` (`508` tok) | `701.2 ms` | `183.5 ms` | `724.6 tok/s` | `2,770.1 tok/s` | `3.82×` | `24.18 → 24.23 tok/s` | `aee3cca5...` exact match |
| `4052` (`4054` tok) | `5,799.5 ms` | `1,294.0 ms` | `699.0 tok/s` | `3,133.3 tok/s` | `4.48×` | `23.60 → 23.59 tok/s` | `aee3cca5...` exact match |

### Wave 1 full sweep (`none` / `mtp`, `aee3cca5...` 6/6 lossless `none == mtp`)

| Prompt tokens | TTFT (ms) `none` / `mtp` | Prefill (tok/s) `none` / `mtp` | Decode (tok/s) `none` / `mtp` | Acc/Rd (`mtp`) |
|---|---|---|---|---|
| `32` | `84.60 / 85.74` | `378.82 / 373.82` | `24.36 / 34.61` | `1.00` |
| `130` | `104.03 / 103.48` | `1,251.22 / 1,258.05` | `24.42 / 45.74` | `1.70` |
| `508` | `183.51 / 183.72` | `2,770.11 / 2,767.12` | `24.23 / 47.29` | `1.74` |
| `2050` | `671.91 / 672.48` | `3,051.62 / 3,049.07` | `23.60 / 48.45` | `1.95` |
| `4054` | `1,293.97 / 1,301.30` | `3,133.31 / 3,115.66` | `23.59 / 48.45` | `1.95` |
| `8194` | `2,760.23 / 2,774.89` | `2,968.72 / 2,953.05` | `23.42 / 48.19` | `1.95` (`1.77` GPU tok/J) |

Prefill uses full BF16/FP32 precision with tensor-core MXFP4 MoE, WY chunk-16
GDP recurrence, `cp.async` XOR-swizzled dense GEMM, and fused 16-head
Flash-MQA DSA attention. Prefill splits cut at multiples of 16 tokens (`>= 16`
per pass) are bit-exact; unaligned cuts differ only in low-order FP32
summation bits (`max |diff| 0.01775`, cosine `0.9999773` on realdims).

### Wave 2: Native DFlash-2, Suffix Co-Drafter, and Option A FP8

CLI flags (default remains lossless BF16 trunk + MXFP4 routed experts):

```sh
# Native causal DFlash-2 (tap_mode: "readout" on [5, 21, 39, 57, 72], K=1..=15; default K=7)
bare serve /home/spark/NemoChonk-Nano-95B-A7B-Preview \
  --drafter dflash2 --drafter-dir /home/spark/models/NemoChonk-Nano-95B-A7B-DFlash2-v12 \
  --draft-steps 7 --codrafter

# Option A FP8 (opt-in; LM head stays BF16)
bare serve /home/spark/NemoChonk-Nano-95B-A7B-Preview --drafter mtp --fp8-trunk
bare serve /home/spark/NemoChonk-Nano-95B-A7B-Preview --drafter mtp --fp8-trunk --fp8-gdp
```

#### Option A FP8 quality gate (`scripts/verify_nemochonk_fp8_quality.sh`, real 95B on `d381`)

| Mode | Flags | Verdict | Top-1 | Min Top-20 Overlap | Max `|diff|` | Exact | Needle | Plain Decode × | Prefill × | Bench Hash |
|---|---|---|---:|---:|---:|---:|---|---:|---:|---|
| `bf16` | (default) | `BASELINE` | — | — | — | — | — | `1.000×` | `1.000×` | — |
| `fp8-trunk` | `--fp8-trunk` | `WARN` | `3/3` | `15/20` | `1.650` | `0/3` | `True` | `1.136×` | `0.977×` | `True` |
| `fp8-gdp` | `--fp8-trunk --fp8-gdp` | `WARN` | `3/3` | `17/20` | `1.134` | `0/3` | `True` | `1.432×` | `0.948×` | `True` |
| `fp8-gdp-only` | `--fp8-gdp` | `WARN` | `3/3` | `17/20` | `1.154` | `1/3` | `True` | `1.231×` | `0.973×` | `True` |

`WARN` reflects the script's strict `max |diff| < 0.25` threshold; both modes keep
`3/3` first-step top-1, `100%` needle recall (`ZEBRA-QUARTZ-7391`), and coherent
math/Rust completions (`fp8-gdp-only` matches `math` `20/20` exact). `--fp8-gdp`
remains experimental opt-in.

#### Real-95B DFlash-2, MTP-3, Co-Drafter & FP8 benchmarks (`d381`, `max_seq_len=8192`)

**Rust coding prompt (`192` tok, BF16 baseline hash `ddf5161560a3`):**

| Case | TTFT (ms) | Prefill (tok/s) | Decode (tok/s) | Acc/Rd | Co-Drafter (hits/acc) | Hash | Match |
|---|---:|---:|---:|---:|---:|---|---|
| `none` (BF16) | `191.99` | `364.9` | `24.14` | — | — | `ddf5161560a3` | `BASE` |
| `mtp` (BF16, MTP-3 Q4) | `191.72` | `365.4` | `52.38` | `2.17` | — | `ddf5161560a3` | `MATCH` |
| `v12 K=3` (BF16) | `192.49` | `363.9` | `47.50` | `1.97` | — | `ddf5161560a3` | `MATCH` |
| `v12 K=4` (BF16) | `193.70` | `361.6` | `48.20` | `2.22` | — | `ddf5161560a3` | `MATCH` |
| `v12 K=5` (BF16) | `194.60` | `360.0` | `48.24` | `2.39` | — | `ddf5161560a3` | `MATCH` |
| `v12 K=7` (BF16) | `194.19` | `360.7` | `47.30` | `2.65` | — | `ddf5161560a3` | `MATCH` |
| `v12 K=15` (BF16) | `194.93` | `359.3` | `31.54` | `2.80` | — | `ddf5161560a3` | `MATCH` |
| `tlwu K=7` (BF16) | `194.75` | `359.7` | `46.62` | `2.58` | — | `ddf5161560a3` | `MATCH` |
| `tlwu K=15` (BF16) | `195.48` | `358.3` | `32.01` | `2.88` | — | `ddf5161560a3` | `MATCH` |
| `v12 K=7 + --codrafter` (BF16) | `194.49` | `360.1` | `46.81` | `2.61` | `4/9` | `ddf5161560a3` | `MATCH` |
| `--fp8-trunk + v12 K=7` | `194.86` | `359.5` | `52.94` | `2.80` | — | `e81f63415715` | FP8 |
| `--fp8-trunk + mtp` | `194.57` | `360.0` | `58.96` | `2.18` | — | `e81f63415715` | FP8 |
| `--fp8-trunk --fp8-gdp + v12 K=7` | `195.24` | `358.8` | `56.49` | `2.58` | — | `d76e9c55b54c` | FP8 |
| `--fp8-trunk --fp8-gdp + v12 K=4` | `191.29` | `366.2` | `59.68` | `2.22` | — | `d76e9c55b54c` | FP8 |
| `--fp8-trunk --fp8-gdp + mtp` | `190.40` | `367.9` | **`65.78`** | `2.06` | — | `d76e9c55b54c` | FP8 |

**Repetitive 506-word prompt (`128` tok, BF16 baseline hash `fe6715797ff1`):**

| Case | TTFT (ms) | Prefill (tok/s) | Decode (tok/s) | Speedup vs `none` | Acc/Rd | Hash |
|---|---:|---:|---:|---:|---:|---|
| `none` (BF16) | `185.42` | `2,741.7` | `24.12` | `1.00×` | — | `fe6715797ff1` |
| `mtp` (BF16, MTP-3 Q4) | `186.24` | `2,729.6` | `48.75` | `2.02×` | `1.86` | `fe6715797ff1` |
| `v12 K=7` (BF16) | `187.14` | `2,716.6` | `122.66` | **`5.09×`** | `6.94` | `fe6715797ff1` |
| `v12 K=15` (BF16) | `188.28` | `2,699.9` | **`191.03`** | **`7.92×`** | `14.88` | `fe6715797ff1` |

`K <= 7` (`<= 8` verify rows) stays on the decode GEMV path for exact parity
with plain decoding; `K=15` (`16` verify rows) uses tensor-core verification,
which boosts repetitive/copy-heavy workloads to **`191.03 tok/s` (`14.88/15`
accepted)** while reading more routed experts per round when acceptance is low
(`~2.8` on free-form Rust coding, where `K=4..5` or MTP-3 wins). DFlash-2 uses
`74 MiB` device arena (`10 MiB` 2048-row KV ring, 5 taps); `--fp8-trunk
--fp8-gdp + mtp` lowers unified memory footprint to `59.6 / 121.6 GiB`
(`62.0 GiB` free, `1.52` GPU tok/J).

### Wave 3: Multi-Lane Concurrent Serving (`--batch-lanes 1..=4`)

```sh
# Up to 4 concurrent requests sharing one set of weights (lossless BF16 default)
bare serve /home/spark/NemoChonk-Nano-95B-A7B-Preview --batch-lanes 4

# Optional FP8 trunk + GDP with 4 concurrent lanes
bare serve /home/spark/NemoChonk-Nano-95B-A7B-Preview --batch-lanes 4 --fp8-trunk --fp8-gdp
```

When a single request is active (`C=1`), the server automatically runs the
single-lane speculative fast path (MTP-3 / DFlash-2 / Co-Drafter). When 2–4
requests overlap (`C=2..=4`), Wave 8 keeps MTP drafting on every ready lane:
each lane owns an `MtpLane` (demand-paged MTP KV cache and position), swapped
on the host with no device copy, and `multi_lane_spec_step` verifies the
shared drafts in one pass of at most `EXACT_VERIFY_ROWS = 8`. Only DFlash-2
still has a single drafter owner. If fewer than two lanes can draft, the
server falls back to weight-shared batched decode: all linear, MoE, and
LM-head reads happen once across the active lanes while each lane runs its
own GDP recurrence and DSA attention inside a cached CUDA graph.

Per additional lane on the 95B shapes: `28.4 MB` recurrent state, `1 MiB`
logits row, and `32 MiB` initial 2 MiB VMM KV pages (all counted in the
startup budget). Because GDP recurrent states cannot rewind backwards, prefix
reuse is strictly exact-append (`prompt.starts_with(resident)` and strictly
longer); diverged or shared-template prompts reset the lane cleanly before
prefill so outputs match single-lane serving byte-for-byte.

#### Live 95B concurrent benchmark (`scripts/bench_nemochonk_multilane.sh`, `d381`, `max_tokens=128`, `temp=0`, `seed=42`)

**Default lossless BF16 + MTP-3 (Q4 draft head):**

| Concurrency | Wall (s) | TTFT p50 / p95 (ms) | Per-Lane (tok/s) | Aggregate (tok/s) | Parity vs `C=1` |
|---:|---:|---:|---:|---:|---|
| `1` (4 seq) | `11.865` | `239.2 / 267.0` | `47.23` | `43.15` | `baseline` |
| `2` | `6.548` | `234.1 / 646.7` | `21.96` | `39.10` | **`OK`** |
| `3` | `7.566` | `627.5 / 1,020.7` | `19.40` | **`50.75`** | **`OK`** |
| `4` | `8.626` | `637.6 / 1,405.3` | `17.30` | **`59.36`** | **`OK`** |

**Opt-in FP8 (`--fp8-trunk --fp8-gdp`) + MTP-3 (Q4 draft head):**

| Concurrency | Wall (s) | TTFT p50 / p95 (ms) | Per-Lane (tok/s) | Aggregate (tok/s) | Parity vs `C=1` |
|---:|---:|---:|---:|---:|---|
| `1` (4 seq) | `9.388` | `227.9 / 250.4` | `60.73` | `54.54` | `baseline` |
| `2` | `4.897` | `224.3 / 590.0` | `29.81` | `52.27` | **`OK`** |
| `3` | `5.897` | `563.9 / 922.9` | `25.20` | **`65.12`** | **`OK`** |
| `4` | `6.862` | `577.0 / 1,248.1` | `21.98` | **`74.61`** | **`OK`** |

Those Wave 3 rows were measured when `C=2..=4` dropped MTP and used plain
weight-shared decode. Wave 8 keeps per-lane MTP drafting under the same
concurrency; see the Wave 8 `concurrent_c2` / `concurrent_c4` results below. At `C=3` and `C=4` in the Wave 3
table, aggregate throughput pulled ahead of solo MTP-3 (`+37.6%` BF16 /
`+36.8%` FP8 at `C=4`). GB10 GPU verification also passed
`nemochonk_batch::tests` (`2/2`, bitwise parity + lossless spec) and
single-lane regression (`17/17`).

### Wave 4: Long-Context TTFT, Prompt-Boundary Rewind & Tiled Indexer

Wave 4 targets cold long-context TTFT and Hermes-style multi-turn reuse:

1. **Banked top-k, and a Tensor-Core DSA indexer in `--mode fast`.** The 8 DSA
   mixers score cached keys with a 4-head FP8 lightning indexer
   (`topk = 2048`). The top-k histogram is banked by lane in both modes. The
   default `--mode exact` scores with the scalar kernel
   (`nemochonk_indexer_score`) only. `--mode fast` scores passes of 16 rows or
   more on FP8 tensor cores (`nemochonk_indexer_score_tc`).
2. **Prompt-boundary GDP rewind + multi-lane L1/`.bssd` v2 auto-restore/spill.**
   GDP recurrent state cannot rewind, so Wave 3 prefix reuse is exact-append
   only. Wave 4 snapshots GDP at the prompt boundary; KV rows stay in place. A later turn
   that strips reasoning, as Hermes does, rewinds to that boundary or restores
   it from L1 or `.bssd` v2, and skips a full re-prefill. Multi-lane serving
   auto-spills and auto-restores those snapshots.
3. **Adaptive 2048 solo / 512 interleaved prefill chunks.** A solo request
   prefills in 2048-token chunks (`PREFILL_ROWS`). When 2–4 lanes interleave,
   chunks drop to 512 so decode stays responsive while the long prompt fills.

`scripts/bench_nemochonk_longctx.sh` is the operator HTTP client for these
paths. It talks to an already-running `bare serve`, never takes
`/tmp/bare-gpu.lock`, and uses only bash plus python3 stdlib. Suites: `cold`
(unique-nonce TTFT at each `--lengths` value), `strip` (Hermes reasoning-strip turn-2
TTFT, `cached_tokens`, and `/metrics` SSD spill/restore deltas), and `prose`
(short and ~32K-context decode tok/s). The server `max_seq_len` must cover
the longest prompt plus generation.

```sh
scripts/bench_nemochonk_longctx.sh --dry-run
scripts/bench_nemochonk_longctx.sh --url http://127.0.0.1:8080 --suite all
scripts/bench_nemochonk_longctx.sh --suite cold --lengths 4096,16384,32768,65536 --json-out /tmp/nemochonk-longctx.json
scripts/bench_nemochonk_longctx.sh --suite strip
scripts/bench_nemochonk_longctx.sh --suite prose --prose-tokens 256
```

#### EXACT and FAST

| | `--mode exact` (default) | `--mode fast` |
|---|---|---|
| Indexer scoring | `nemochonk_indexer_score` | `nemochonk_indexer_score_tc` from 16 rows on |
| Cold 55K-token prompt, 40.1 s before | 28.4 s | 23.4–23.8 s |
| Cold 110K-token prompt, 91.2 s before | not measured | 48.6 s |
| Greedy output of the fixed 55K-token prompt | `2609935a`, as at `40f8d4c` | `64eccfd4` |
| `X-Bare-Execution` | `mode=exact; dense=…; reordered-ops=none` | `mode=fast; dense=…; reordered-ops=dsa-indexer-tc,mxfp8-w8a8-mma,mxfp4-w4a4-moe,dsa-mqa-fast` |

Wave 8 adds `mxfp8-lm-head` to the FAST `reordered-ops` list when the FP8 LM
head is on.

Wave 4 introduced `nemochonk_indexer_score_tc` (reordered FP32 sums at the
same precision); Waves 6–7 added `W8A8` dense, `W4A4` MoE, 8-warp Flash-MQA,
4,096-row solo prefill chunks, `fast_quality`, and the 8-domain
`scripts/eval_nemochonk_nll.py` quality gate (see the Wave 6 and Wave 7 sections
below). Past 2,048 cached tokens a FAST prefill can select different keys or
quantized outputs than EXACT. The two modes have different checkpoint
fingerprints and `.bssd` execution modes, so neither restores the other's RAM
or SSD prefixes. EXACT keeps the fingerprints it had before.

A turn that continues from a cached prompt may round differently than a full
prefill of the same text, in both modes, as any prefill cut at no multiple of
16 tokens does. EXACT now continues stripped turns that `40f8d4c` prefilled in
full, so their output is not guaranteed to equal that of `40f8d4c`.

#### Measurements

Measured on `d381` (GB10) on 2026-12-30 with `--drafter mtp --fp8-trunk
--fp8-gdp --codrafter --batch-lanes 2 --vmm-kv --max-seq-len 262144`, one run
each, `40f8d4c` before. They predate the `--mode` switch: the FAST numbers come
from a build that always used tensor cores, the EXACT ones from one that never
did, which are the kernels each mode now selects. `--lengths` counts words, so
the prompts hold about 1.7 times as many tokens.

Cold prompts (`cold`), FAST:

| Target words | Prompt tokens | TTFT before | TTFT FAST | Prefill before | Prefill FAST | Speedup |
|---:|---:|---:|---:|---:|---:|---:|
| 4,096 | 6,949 | 4.43 s | 3.01 s | 1,567 tok/s | 2,314 tok/s | 1.48x |
| 16,384 | 27,685 | 18.38 s | 11.55 s | 1,506 tok/s | 2,398 tok/s | 1.59x |
| 32,768 | 55,333 | 39.53 s | 23.39 s | 1,400 tok/s | 2,366 tok/s | 1.69x |
| 65,536 | 110,629 | 91.21 s | 48.56 s | 1,213 tok/s | 2,278 tok/s | 1.88x |

Reasoning strip (`strip`). Turn 2 runs 13 new tokens, too few for tensor cores,
so both modes run the same kernels for it. `bare_ssd_spills_total` rose by 2.
After the restart `bare_ssd_restores_total` rose from 0 to 1, and Turn 2 gave
the same output as before it:

| Request | Cached before | Cached after | TTFT before | TTFT after |
|---|---:|---:|---:|---:|
| Turn 1, 27.7K tokens, FAST | 0 | 0 | 19.02 s | 11.81 s |
| Turn 2, reasoning stripped | 0 | 27,687 | 19.02 s | **0.10 s** |
| Turn 2 again after a server restart | not measured | 27,687 | not measured | **0.12 s** |

Prose at `temperature=0`, 256 tokens (`prose`, with the nonce fixed so that
every run gets the same prompt):

| Context | Build | TTFT | Decode | Accepted per round | Output hash |
|---:|---|---:|---:|---:|---|
| 35 | `40f8d4c` | 0.16 s | 43.1 tok/s | 1.04 | `02907b0f` |
| 35 | FAST | 0.16 s | 43.0 tok/s | 1.04 | `02907b0f` |
| 55,349 | `40f8d4c` | 40.06 s | 49.0 tok/s | 1.49 | `2609935a` |
| 55,349 | EXACT | 28.42 s | 48.6 tok/s | 1.49 | `2609935a` |
| 55,349 | FAST | 23.80 s | 53.4 tok/s | 1.71 | `64eccfd4` |

FAST decodes the long context faster only because the drafter accepts more of
its different text; the decode path is the same.

Indexer scoring at `n = 70,000` keys, without the top-k (`nemochonk_indexer_tc_matches_scalar_and_bench`):

| Rows per launch | Scalar | Tensor cores | Speedup |
|---:|---:|---:|---:|
| 1 | 0.035 ms | 0.049 ms | 0.71x (stays scalar) |
| 4 | 0.123 ms | 0.049 ms | 2.50x (stays scalar) |
| 16 | 0.455 ms | 0.054 ms | 8.36x |
| 32 | 0.906 ms | 0.053 ms | 17.22x |
| 64 | 1.802 ms | 0.121 ms | 14.92x |

### Wave 5: Sampled MTP Drafts & Drafter Ownership Across Lanes

Wave 5 speeds up chat at `temperature > 0`, such as Hermes at 1.0:

1. **Sampled MTP-3 drafts.** At `temperature > 0` each MTP draft is drawn from
   the drafter's 16 best tokens under the request's sampling parameters, and
   speculative rejection sampling verifies it, so output still follows the
   target's distribution. Greedy decoding is unchanged.
2. **Lane sharing.** A new request takes the idle lane that holds the least.
   In Wave 5 a small request in another lane left the drafters with a long
   idle chat, and then decoded without them itself. After a two-lane batch, a
   chat got its MTP rows back when it rewound to its prompt boundary. Wave 8
   replaces that MTP hand-over: every lane keeps its own `MtpLane`, so
   overlapping lanes all keep drafting. Only DFlash-2 still has a single
   drafter owner.
3. **Suffix co-drafter.** `--codrafter` in `serve` now needs a 5-token match and
   at least 3 drafted tokens, and asks for longer matches after poor acceptance.

`scripts/bench_nemochonk_longctx.sh --suite chat_temp1` measures this: four
turns at `temperature=1.0` after a 13.9K-token system prompt, reasoning
stripped between turns, with a title request between Turns 1 and 2.

#### `reasoning_effort: "none"`

`reasoning_effort: "none"` skips hidden thinking by prefilling an empty
`[THINK][/THINK]` pair, token IDs `34` and `35`, instead of generating
reasoning tokens. The empty pair keeps the assistant turn in the same
shape as a reasoning turn, so multi-turn prefix-cache reuse is preserved
across turns. `low`, `high`, and `max` are unchanged. With structured
output, `reasoning_effort: "none"` disallows `[THINK]`: the response must
be the structured payload directly, with no thinking block.

#### `chat_temp1` on `d381`

Measured on 2026-12-30 with `--mode fast --fp8-trunk --fp8-gdp --batch-lanes 2
--vmm-kv --max-seq-len 262144`. Each row is the mean of Turns 2–4 over three
runs (seeds 42, 43, 44):

| Build and drafter | Total latency | Decode | TTFT | Acceptance | Output tokens per turn |
|---|---:|---:|---:|---:|---:|
| `bf1dd964`, `--drafter mtp --codrafter` | 4.59 s | 44.9 tok/s | 168 ms | 41.6% | 185 |
| Wave 5, `--drafter mtp` | 4.56 s | 48.9 tok/s | 166 ms | 52.6% | 191 |
| **Wave 5, `--drafter mtp --codrafter`** | **4.51 s** | **48.9 tok/s** | **169 ms** | **49.2%** | 190 |
| Wave 5, `--drafter dflash2 --draft-steps 4` | 6.87 s | 31.0 tok/s | 171 ms | none | 205 |
| Wave 5, `--drafter dflash2 --draft-steps 5` | 7.27 s | 31.0 tok/s | 173 ms | none | 217 |

- Decode is 9% faster than before. Replies are sampled and each run has its own
  nonce, so their length varies (single-run latency ranged from 4.1 to 5.2 s
  with MTP), and the latency change is within that noise.
- The two MTP rows are tied. `d381` keeps `--codrafter` for code and JSON,
  which this suite does not measure.
- DFlash-2 speculates in Turn 1 but not in Turns 2–4, in all six runs, and
  decodes at the plain 31 tok/s there. This happened even when the title request
  itself ran without the drafter; PR #157 later fixed
  part of this (next section). Use MTP for multi-turn chats.

#### `chat_temp1` MTP-3 vs DFlash-2 v12 (after PR #157)

Measured on `d381` on 2026-12-30 with master `2be09ad`, `reasoning_effort:
"low"`, seed 42, `--codrafter`, and otherwise the flags above. Each row is the
mean of Turns 2–4 over three runs. Pooled decode is total tokens over total
decode time, which is fairer when reply lengths differ:

| Drafter | Total latency | TTFT | Decode | Pooled decode | Acceptance | Mean K | Output tokens per turn |
|---|---:|---:|---:|---:|---:|---:|---:|
| **MTP-3** | **4.59 s** | 166 ms | **47.4 tok/s** | **45.3 tok/s** | 46.0% | 3.25 | 193 |
| DFlash-2 v12, `k=4` | 5.85 s | 170 ms | 36.9 tok/s | 33.9 tok/s | 37.1% | 6.08 | 189 |
| DFlash-2 v12, `k=5` | 6.06 s | 169 ms | 37.4 tok/s | 34.7 tok/s | 34.3% | 6.36 | 201 |
| DFlash-2 v12, `k=7` | 6.59 s | 171 ms | 35.4 tok/s | 33.5 tok/s | 29.5% | 7.00 | 210 |

The DFlash-2 rows mix two states. In run 1 the chat kept the GPU drafters. In
runs 2–3 the background title request took them:

| Drafter | Run 1: latency | Run 1: decode | Run 1: pooled | Runs 2–3: latency | Runs 2–3: decode | Runs 2–3: pooled |
|---|---:|---:|---:|---:|---:|---:|
| MTP-3 | 5.06 s | 44.7 tok/s | 44.5 tok/s | 4.36 s | 48.8 tok/s | 45.7 tok/s |
| DFlash-2 v12, `k=4` | 4.66 s | 45.1 tok/s | 39.3 tok/s | 6.44 s | 32.8 tok/s | 32.0 tok/s |
| DFlash-2 v12, `k=5` | 5.30 s | 46.8 tok/s | 40.9 tok/s | 6.43 s | 32.7 tok/s | 32.1 tok/s |
| DFlash-2 v12, `k=7` | 5.81 s | 41.8 tok/s | 37.7 tok/s | 6.98 s | 32.1 tok/s | 31.9 tok/s |

- **Keep `--drafter mtp`.** It is faster overall, and DFlash-2 has a lower pooled
  rate even while it drafts.
- PR #157 fixed the rewind: DFlash-2 now drafts on Turns 2–4 while the chat keeps
  the drafters. A `k=5` run without the co-drafter accepted 25.8%, 26.8%, and
  45.8% on those turns.
- After the title request takes the drafters, DFlash-2 does not resume in that
  chat, and only the co-drafter still drafts (`Mean K` 7.00 at `k=4` and `k=5`).
  The likely cause, from reading the code, is that stored prefixes carry MTP rows
  but not the DFlash-2 ring, so a restored chat must first refill the 2048-token
  window. Fix this before testing DFlash-2 for multi-turn chat again.
- `/metrics` acceptance includes the co-drafter, so a value above zero does not
  prove that DFlash-2 is drafting.

#### `reasoning_effort: "none"` before and after

Real 95B on `d381` with `--drafter mtp --codrafter`. Before is master `2be09ad`
(one `chat_temp1` run); after is the empty `[THINK][/THINK]` prefill (three runs,
2026-12-31):

| Check | Before | After |
|---|---|---|
| `chat_temp1` reasoning, all turns | leaked in Turn 3 and the title request | 0 `reasoning_tokens` in all 15 requests |
| Title request (`max_tokens=32`) | 32 tokens of reasoning, no content | 7–8 tokens, 19–22 characters of content |
| Turn 3 | 769 reasoning characters, 231 tokens, 5.63 s | no reasoning, 105–118 tokens, 2.83–3.36 s |
| Turns 2–4 mean latency | 3.25 s | **2.35 s** (runs: 2.57, 2.28, 2.20 s) |
| Turns 2–4 mean TTFT | 136 ms | 106 ms |
| Turns 2–4 decode, mean / pooled | 43.3 / 40.9 tok/s | 46.0 / 42.4 tok/s |
| Turns 2–4 mean output tokens | 125 | 86 |
| Turn 4 prefix reuse | 14,094 of 14,176 tokens; Turn 3's reply is re-read | the whole previous turn except its last token, on Turns 2, 3, and 4 |
| Capitals list, `max_tokens=300`, temperature 0 | 300 of 300 tokens were reasoning, no content | 0 reasoning, 300 tokens of list |
| Capitals list, temperature 1.0 | not measured | 0 reasoning, 300 tokens of list |
| `get_weather` tool call, temperature 0 and 1.0 | not measured | 0 reasoning, valid call with `{"location": "Paris"}` |
| `low` control, "What is 17 * 23?" | not measured | reasons as usual (32 of 41 tokens), answers 391 |

- The latency gain comes mainly from shorter output: the hidden reasoning is
  gone. Decode speed is about the same.
- The model may write a short sentence before a tool call. The call itself is
  parsed normally, and the answer after the tool result was correct in both runs.
- To try an exact prompt without the chat renderer, `bare run` accepts
  comma-separated token IDs in `BARE_NEMOCHONK_PROMPT_IDS`.

#### Lossless checks

- Real 95B, `bare run --mode fast --fp8-trunk --temperature 0 --max-tokens 64`:
  `--drafter none` and `--drafter mtp` both give output hash `896e5c84`.
- The four Wave 5 servers above gave identical text for one 64-token greedy
  request.
- All 11 GB10 `--ignored` tests selected for Wave 5 pass on `d381`: mapped
  top-16 against the CPU, sampled MTP, drafter ownership, MTP against the CPU
  reference, engine and Q4-head speculation, batched speculation, batch against
  single lane, both prompt-boundary rewinds, and the co-drafter. Ten of them run
  on the synthetic real-dimension checkpoint.

### Wave 6 (GB10 `--mode fast`)

The reduced-precision prefill kernels below are opt-in through `--mode fast`.
`--mode exact` remains the default; its greedy output equalled that of the build
before Wave 6 on four fixed prompts (31 to 5,580 tokens) on the real 95B. Prefix
reuse, sampling, drafting, and SSD changes apply to both modes.

| Area | Change |
|---|---|
| FP8 dense | Native `sm_121a` W8A8 MXFP8 tensor-core kernels (`m16n8k32`) |
| Routed experts | W4A4 MXFP4 tensor-core kernels (`m16n8k64`) with a fused `pair_hidden` |
| DSA attention | 8-warp Flash-MQA |
| DSA indexer | Top-k that prunes blocks by their maximum score |
| Prefill chunk | `FAST_PREFILL_ROWS = 4096`, against `PREFILL_ROWS = 2048` in `--mode exact` |
| Prefix reuse | Snapshot of the shared system+tools prefix, reusable by other conversations |
| Sampling | Sparse `min_p` |
| SSD restore | Parallel `O_DIRECT` reads |
| MTP drafts | Fused GPU sampling |
| Verification | Sparse verify survivors |
| DFlash-2 | Snapshots of the drafter's ring, so that a restored chat can keep drafting |
| MTP across lanes | Multi-lane MTP re-sync |

W8A8 and W4A4 quantize activations as well as weights, so `--mode fast` output
can differ from `--mode exact`. Run `fast_quality` before relying on it.

Two opt-in suites of `scripts/bench_nemochonk_longctx.sh` cover this wave.
Neither is part of `--suite all`:

- `shared_sys` sends two distinct conversations behind the same 8,200-word system
  prompt and `get_weather` tool definition, and reports TTFT, cached tokens, and
  total latency for each.
- `fast_quality` checks needle recall in 16,000 words, ten three-digit
  multiplications, a Rust function, and a `get_weather` tool call. It exits 1 if
  any check fails. `--min-arithmetic` sets how many products must be right; take
  the best score of the builds you compare against.

```sh
scripts/bench_nemochonk_longctx.sh --suite shared_sys --json-out /tmp/nemochonk-shared-sys.json
scripts/bench_nemochonk_longctx.sh --suite fast_quality --json-out /tmp/nemochonk-fast-quality.json
```

Measured on `d381` (GB10) on 2027-01-01 with `--drafter mtp --fp8-trunk --fp8-gdp
--codrafter --batch-lanes 2 --vmm-kv --max-seq-len 262144` and an empty
`--ssd-cache-dir`, one run per row unless noted. Before is master `1b59b50`:

| Measurement | Command | Before Wave 6, `--mode fast` | Wave 6, `--mode fast` |
|---|---|---:|---:|
| Cold 7.0K-token prompt, TTFT | `--suite cold --lengths 4096` | 3.02 s (2,304 tok/s) | **1.72 s** (4,042 tok/s) |
| Cold 27.7K-token prompt, TTFT | `--suite cold --lengths 16384` | 11.68 s (2,370 tok/s) | **6.98 s** (3,968 tok/s) |
| Cold 55.3K-token prompt, TTFT | `--suite cold --lengths 32768` | 23.71 s (2,334 tok/s) | **14.46 s** (3,826 tok/s) |
| Cold 110.6K-token prompt, TTFT | `--suite cold --lengths 65536` | 48.99 s (2,259 tok/s) | **31.61 s** (3,500 tok/s) |
| Shared system+tools prefix, Conversation A TTFT | `--suite shared_sys` | 6.04 s | 3.77 s |
| Shared system+tools prefix, Conversation B TTFT | `--suite shared_sys` | 6.03 s | **0.12 s** |
| Shared system+tools prefix, Conversation B cached tokens | `--suite shared_sys` | 0 of 13,948 | 13,888 of 13,950 |
| Reasoning strip, Turn 2 TTFT | `--suite strip` | 0.10 s | 0.07 s |
| Turn 2 of an 18.2K-token chat, resent after a server restart, TTFT | own client | 0.10 s | 0.08 s |
| Chat at `temperature=1.0`, Turns 2–4 mean latency, 3 runs | `--suite chat_temp1`, seeds 42–44 | 4.85 s | **3.73 s** |
| Chat at `temperature=1.0`, Turns 2–4 mean TTFT, 3 runs | `--suite chat_temp1`, seeds 42–44 | 175 ms | 109 ms |
| Chat at `temperature=1.0`, Turns 2–4 mean decode, 3 runs | `--suite chat_temp1`, seeds 42–44 | 47.8 tok/s | **51.5 tok/s** |
| Chat at `temperature=1.0`, Turns 2–4 mean acceptance, 3 runs | `--suite chat_temp1`, seeds 42–44 | 48.3% | 47.2% |
| Prose decode after a 55K-token context | `--suite prose` | 36.8 tok/s | 38.1 tok/s |
| Products right, of 10 | `--suite fast_quality` | 10 (`--mode exact`, Wave 6: 10) | 10 |
| Needle, Rust function, and tool call | `--suite fast_quality` | all pass | all pass |

- Before this gate, `fast_quality` asked one differently worded question,
  `347 * 829`. The build before Wave 6, Wave 6 EXACT, and Wave 6 FAST all
  answered it wrongly with `2,786,063`, so it could not tell a regression. Ten
  products and three checks are still a small sample, not a quality benchmark.
- The prose texts differ between the builds, so that decode difference also holds
  a difference in draft acceptance.
- The chat rows are from freshly started servers. Replies are sampled, and those
  of Wave 6 were shorter (172 against 205 tokens per turn), which explains part of
  the lower latency. Pooled decode is 50.1 against 46.6 tok/s.
- In both builds the MTP drafter can stay with the other lane after unrelated
  long requests. `chat_temp1` run after the other suites on the same server
  decoded at 33.0 tok/s before Wave 6 and 33.4 tok/s with it, with only the
  co-drafter drafting (`Mean K` 7.00). Wave 6 does not fix this; Wave 7
  handed the single MTP owner over, and Wave 8 gives every lane its own
  `MtpLane`.

### Wave 7: MTP Drafter Hand-Over, NLL Gate & Reference Pins

#### MTP drafter across lanes

Before Wave 7, an idle conversation kept the MTP drafter from every prompt under
a quarter of its length, for as long as it idled. Wave 7 then:

- Kept the drafter only from prompts under `SHORT_INTERLEAVED_PROMPT_MAX =
  2048` tokens, and for `MAX_CONSECUTIVE_SHIELDS = 1` request in a row.
- Gave a lane that started without the drafter the MTP state in the middle of
  its answer, once all other lanes were idle and if it held at most 32,768
  tokens. The drafter read the earlier tokens without their hidden states.

Wave 8 retires that single MTP owner. Each lane now owns its own demand-paged
MTP KV cache and position (`MtpLane`), swapped on the host with zero device
copy, so concurrent lanes (`C=2..=4`) all keep drafting. Only DFlash-2 still
has a single drafter owner. The Wave 7 numbers below remain the measured
hand-over results from 2027-01-01.

All numbers in this section are from `d381` (GB10), 2027-01-01, `--drafter mtp
--mode fast --fp8-trunk --fp8-gdp --codrafter --batch-lanes 2 --vmm-kv
--max-seq-len 262144`. Before is `7e7314b`.

`--suite chat_temp1`, Turns 2–4 (13.9K-token prompts), on a server where one
request of 110,629 prompt tokens ran first and its lane stays idle. Three runs,
seeds 42, 43, 44:

| Build | Run | Latency | TTFT | Decode | Acceptance | `mean_k` |
|---|---|---:|---:|---:|---:|---:|
| Before | 1 | 5.86 s | 111 ms | 33.6 tok/s | 25.4% | 7.00 |
| Before | 2 | 5.05 s | 110 ms | 34.1 tok/s | 26.2% | 7.00 |
| Before | 3 | 6.12 s | 112 ms | 32.8 tok/s | 30.6% | 6.67 |
| **Before** | **mean** | **5.68 s** | **111 ms** | **33.5 tok/s** | **27.4%** | **6.89** |
| Wave 7 | 1 | 3.63 s | 111 ms | 54.3 tok/s | 50.8% | 3.24 |
| Wave 7 | 2 | 4.09 s | 111 ms | 54.0 tok/s | 50.5% | 3.25 |
| Wave 7 | 3 | 3.37 s | 111 ms | 51.1 tok/s | 45.7% | 3.31 |
| **Wave 7** | **mean** | **3.69 s** | **111 ms** | **53.1 tok/s** | **49.0%** | **3.27** |

A `mean_k` near 7 means that only the co-drafter drafts. Replies are sampled, so
their length differs (178 tokens per turn before, 169 after).

With a shorter idle owner of 55,331 prompt tokens both builds draft with MTP
(means of three runs: 51.5 tok/s before, 50.9 tok/s with Wave 7). It holds just
less than four times the chat's prompt, so the old rule did not apply.

Greedy request B (256 tokens) that starts beside a 488-token request A, each on a
fresh server so that nothing is cached. B alone is from the Wave 7 build:

| B prompt | Case | B decode | Acceptance | `mean_k` | Longest pause between chunks |
|---:|---|---:|---:|---:|---:|
| 5,945 | alone | 47.1 tok/s | 42.6% | 3.05 | 59 ms |
| 5,945 | beside A (160 tokens), before | 30.6 tok/s | 10.7% | 7.00 | 82 ms |
| 5,945 | beside A (160 tokens), Wave 7 | 35.8 tok/s | 33.1% | 3.12 | 79 ms |
| 5,945 | beside A (24 tokens), Wave 7 | 40.2 tok/s | 31.5% | 3.15 | 59 ms |
| 28,361 | alone | 41.1 tok/s | 34.9% | 2.98 | 53 ms |
| 28,361 | beside A, before | 32.1 tok/s | 4.8% | 7.00 | 63 ms |
| 28,361 | beside A, Wave 7 | 33.3 tok/s | 22.3% | 3.03 | 70 ms |

- B's text equals that of B alone in every row.
- Only in the 5,945-token rows with 160 tokens does A outlast B's prefill, so that
  B hands over in the middle of its answer, 2.5 s after its first token. In the
  others A ends during B's prefill and B catches up at its first decode step.
- Rows without hidden states draft clearly worse: acceptance falls from 42.6% to
  about 32% at 5.9K tokens and from 34.9% to 22.3% at 28.4K, where the gain over
  the co-drafter alone is only 4%. The next turn of a chat reads its new tokens
  with hidden states again.

#### EXACT against FAST: NLL and top-1 agreement

`scripts/eval_nemochonk_nll.py` runs `bare bench --eval-nll` on eight fixed
prompts, once per mode. Each prefill is teacher-forced: it scores the next token
at every position. The gate is on the token-weighted aggregate: `|ΔNLL| ≤ 0.03`
and top-1 agreement of at least 0.94.

```sh
python3 scripts/eval_nemochonk_nll.py --bare target/release/bare \
  --model /home/spark/NemoChonk-Nano-95B-A7B-Preview --max-seq-len 65536 \
  --extra-flag=--vmm-kv --max-abs-delta-nll 0.03 --min-top1-agree 0.94 \
  --out-md /tmp/nll-8domain.md --out-json /tmp/nll-8domain.json
```

Write `--extra-flag=--vmm-kv` with the `=`; `--extra-flag --vmm-kv` is an error.

| Domain | Tokens | EXACT NLL | FAST NLL | ΔNLL | Mean abs. token diff. | PPL ratio | EXACT top-1 acc. | FAST top-1 acc. | Top-1 agreement |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `rust_code` | 941 | 0.4636 | 0.4662 | +0.0026 | 0.0596 | 1.0026 | 87.57% | 87.89% | 97.56% |
| `python_algo` | 862 | 0.5883 | 0.6035 | +0.0152 | 0.0793 | 1.0153 | 84.45% | 83.87% | 95.94% |
| `math_proof` | 513 | 1.1345 | 1.1631 | +0.0286 | 0.1326 | 1.0290 | 69.01% | 67.06% | 94.35% |
| `tool_transcript` | 929 | 1.4808 | 1.5051 | +0.0243 | 0.1718 | 1.0246 | 66.74% | 66.20% | 92.46% |
| `tech_prose` | 642 | 1.4172 | 1.4677 | +0.0505 | 0.2031 | 1.0518 | 63.40% | 61.99% | 87.85% |
| `copy_code` | 565 | 0.4174 | 0.4067 | −0.0107 | 0.0563 | 0.9894 | 88.50% | 88.14% | 97.88% |
| `cuda_long_8k` | 9,251 | 0.6006 | 0.6092 | +0.0086 | 0.0701 | 1.0087 | 86.06% | 85.84% | 96.74% |
| `cuda_long_24k` | 28,318 | 0.5013 | 0.5091 | +0.0079 | 0.0675 | 1.0079 | 87.58% | 87.51% | 97.01% |
| **Aggregate** | **42,021** | **0.5663** | **0.5754** | **+0.0091** | **0.0731** | **1.0091** | **86.14%** | **85.98%** | **96.68%** |

The gate passes. The two CUDA sources hold 89% of the tokens and so dominate the
aggregate. Prose is the weakest domain: `tech_prose` alone would miss both limits,
and `tool_transcript` the one on agreement. Use `--mode exact` where that matters.

#### Reference pins

`scripts/bare_reference.py` takes `--manifest` for the two served checkpoints.
Both were recorded in EXACT and FAST at `33e352e162e5` and checked again: 14/14
Qwen4 cases (`plain == dflash2`) and 10/10 NemoChonk cases (`plain == mtp`) match
in each mode. To check a build:

```sh
# e9b5
python3 scripts/bare_reference.py --manifest benchmarks/reference/qwen4-35b-a3b-uncensored-nvfp4.json \
  --model /home/decapostos/models/Qwen4-35B-A3B-UNCENSORED-NVFP4 --mode exact check --bare target/release/bare
# d381
python3 scripts/bare_reference.py --manifest benchmarks/reference/nemochonk-nano-95b.json \
  --model /home/spark/NemoChonk-Nano-95B-A7B-Preview --mode exact check --bare target/release/bare
```

Repeat with `--mode fast`. To pin a mode, replace `check` with `record
--recorded-on <commit>`; EXACT pins change only with `--force --reason`. Both
scripts take `/tmp/bare-gpu.lock` themselves, so do not wrap them in `flock`.

## Invariants

- CPU-only builds/tests: `CUDA_VISIBLE_DEVICES=""` and
  `unset CARGO_TARGET_DIR`.
- `cargo clippy --workspace --all-targets --locked -- -D warnings` must
  stay clean.
- No new Cargo dependencies; `bare-server` stays CUDA- and
  `bare-model`-free.

## Wave 8: Sparse `ReLU²` MoE `W2`, Two-Stage `PCA-256` MTP Head, Cooled-Draft Rejection & Multi-Lane Batched MTP

Wave 8 targets the decode path for NemoChonk-Nano-95B on `d381` (GB10).
The mechanisms below are the Wave 8 scope; measured results follow them.

- **Sparse `ReLU²` MoE `W2` (opt-in):** `BARE_NEMOCHONK_W2_K32=1`
  repacks `W2` into the K32xRow4 layout at load. On that path decode
  skips hidden blocks whose squared-ReLU activations are all zero;
  `BARE_NEMOCHONK_SPARSE_W2=0` turns the mask off, and the variable
  does nothing without K32. The default is row-major `W2`, which was
  3.4% faster on prefill and 5.7% faster on decode on GB10. Output is
  bit-identical either way.
- **Dual-stream MoE overlap:** routed experts run on a second stream
  while the shared expert MLP runs on the main stream. On by default;
  `BARE_NEMOCHONK_MOE_OVERLAP=0` keeps both on the main stream.
- **Two-stage `PCA-256` MTP head:** this is the default MTP head.
  Stage 1 projects the hidden state into PCA-256 and keeps the top
  2048 tokens; stage 2 rescores those rows in BF16 against the
  target LM head. The basis is cached as `BAREPCA1` `.bpca` under
  `BARE_PCA_CACHE_DIR` (default `$HOME/.cache/bare/pca`). Disable
  with `BARE_NEMOCHONK_PCA_MTP_HEAD=0` (Q4 fallback), force Q4 with
  `BARE_NEMOCHONK_Q4_MTP_HEAD=1`, or take the full BF16 head with
  `BARE_NEMOCHONK_FULL_MTP_HEAD=1`.
- **FP8 LM head:** `--fp8-lm-head` / `--no-fp8-lm-head` select an
  MXFP8 copy of the target LM head. `BARE_NEMOCHONK_FP8_LM_HEAD=1`
  or `0` overrides the default, which is on in `--mode fast` with
  `--fp8-trunk` and otherwise BF16. The MTP drafter still reads the
  BF16 `output.weight`. FP8 changes the target's own tokens.
- **Cooled-draft rejection:** `--draft-temp-scale` and
  `BARE_DRAFT_TEMP_SCALE` scale the draft proposal temperature
  before rejection sampling. The default is `0.85` for unseeded
  requests at `T > 0`, and `1.0` for seeded requests. Target
  verification still uses the request temperature.
- **Multi-lane batched MTP:** every lane owns its own demand-paged
  MTP KV cache and position (`MtpLane`), swapped on the host with
  zero device copy, so concurrent lanes (`C=2..=4`) all keep
  drafting. Only DFlash-2 still has a single drafter owner.
  Shared verify (`multi_lane_spec_step`) is capped at
  `EXACT_VERIFY_ROWS = 8` (`GEMV_ROWS = 8`), so every row stays on
  the bit-exact decode GEMV kernels: `3+3` drafts (`8` rows
  including anchors) for `2` lanes, `2+2+1` (`8` rows) for `3`
  lanes, and `1+1+1+1` (`8` rows) for `4` lanes. The
  `concurrent_c2` and `concurrent_c4` suites in
  `scripts/bench_nemochonk_longctx.sh` measure this directly.

```sh
# Plan only, no HTTP requests:
scripts/bench_nemochonk_longctx.sh --suite concurrent_c2 --dry-run
scripts/bench_nemochonk_longctx.sh --suite concurrent_c4 --dry-run

# Live runs against a running server on d381:
scripts/bench_nemochonk_longctx.sh --suite concurrent_c2
scripts/bench_nemochonk_longctx.sh --suite concurrent_c4
```

Each suite fires `N` distinct, non-identical streaming requests in
parallel (`stream: true`, `stream_options: {"include_usage": true}`,
`temperature: 1.0`, `top_p: 1.0`, `min_p: 0.005`,
`reasoning_effort: "low"`, `max_tokens: 256`) and reports per-stream
TTFT (ms), wall time (s), `completion_tokens`, and decode tok/s, plus
the wall-clock aggregate decode tok/s
(`total_completion_tokens / max_stream_wall_s`) and the sum of
per-stream decode tok/s.

### Before / after on `d381`

Measured 2027-01-02. Before is the Wave 7 production binary with
`--batch-lanes 2`; After is the final Wave 8 binary with
`--batch-lanes 4`. Both ran `--mode fast --fp8-trunk --fp8-gdp
--drafter mtp --codrafter`. Values are means over the runs listed.

| Metric | Before | After | Status |
| --- | ---: | ---: | --- |
| `concurrent_c2` wall-clock aggregate decode tok/s | 52.57 | **72.55** (+38.0%) | 2 runs each |
| `concurrent_c2` sum decode tok/s | 55.79 | 77.66 (+39.2%) | 2 runs each |
| `concurrent_c2` mean TTFT (ms) | 304.9 | 282.9 | 2 runs each |
| `concurrent_c4` wall-clock aggregate decode tok/s | 52.20 | **95.38** (+82.7%) | 2 runs each |
| `concurrent_c4` sum decode tok/s | 109.51 | 115.69 (+5.6%) | 2 runs each |
| `concurrent_c4` mean TTFT (ms) | 5,050.9 | 568.7 | 2 runs each |
| `chat_temp1` decode tok/s, turns 2-4 (`C=1`) | 51.28 | **57.90** (+12.9%) | 3 runs each |
| `chat_temp1` mean TTFT (ms), turns 2-4 | 114.7 | 111.9 | 3 runs each |
| `chat_temp1` draft acceptance, turns 2-4 | 46.69% | 42.73% | 3 runs each |

Wave 7 had two lanes, so at `C=4` two of its streams queued for about
10 s. Most of the `C=4` aggregate and TTFT gain is that queue going
away: per-stream decode is 28.9 against 27.4 tok/s. Chat replies are
sampled and differ between runs.

Single-request `bare bench`, interleaved A B B A (A = Wave 7, B = final
Wave 8), 2 runs per binary:

| Metric | Wave 7 | Wave 8 | Change |
| --- | ---: | ---: | ---: |
| Cold prefill TTFT, 28,335 tokens, `--drafter none` | 7,294.7 ms | 7,322.4 ms | +0.4% (within noise) |
| Prose decode, 256 tokens, `--drafter mtp` | 40.27 tok/s | **47.88 tok/s** | +18.9% |

The prose texts differ between the binaries because Wave 8 uses the
MXFP8 LM head in this mode, so that row also holds a difference in
draft acceptance. Load takes 20.3-20.6 s with MTP and a cached `.bpca`
(Wave 7: 20.4-20.5 s).

#### Why K32 is opt-in

| `BARE_NEMOCHONK_W2_K32` | Cold prefill TTFT, 28,335 tokens | Prose decode, MTP |
| --- | ---: | ---: |
| `1` (K32xRow4, sparse mask on) | 7,553.6 ms | 45.43 tok/s |
| unset (row-major, default) | **7,295.8 ms** (-3.4%) | **48.03 tok/s** (+5.7%) |

Interleaved 1, 0, 0, 1 on `d381`, 2 runs per setting, identical output
hashes. With K32 on, turning the sparse mask off gave 44.80 tok/s in one
control run.

Quality and memory gates:

- EXACT pins 10/10 unchanged. FAST pins were re-recorded for the MXFP8
  LM head, then matched 10/10; the final binary was rechecked on
  `fp8/long24k/mtp` only.
- NLL, FAST against EXACT over 42,021 tokens: `+0.0098` (Wave 7
  `+0.0091`), top-1 agreement 96.52% (Wave 7 96.68%). `tech_prose`
  alone is weakest at `+0.0499` and 87.23%.
- `--draft-temp-scale 0.85` against `1.0` at `T=1.0`, unseeded, with K32
  on: +7.8% decode in the first A B B A (2 runs each) and +2.9% in a
  second (4 runs each). Runs ranged from 41.7 to 51.5 tok/s, so treat
  the size of the gain as uncertain. Qwen4 at `T=0.4` was neutral
  (+0.27%, 3 runs each).
- Four concurrent 18.6K-token prompts on 4 lanes, with K32 on: all
  returned 200, lowest `MemAvailable` 58.30 GiB. TTFT was 38.8-40.0 s,
  because overlapping lanes prefill in 512-token chunks. One run.
