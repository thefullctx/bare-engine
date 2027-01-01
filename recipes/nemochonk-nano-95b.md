# Recipe: `mistralai/NemoChonk-Nano-95B-A7B-Preview` on NVIDIA DGX Spark

Turnkey single-node playbook for serving **NemoChonk-Nano-95B-A7B-Preview**
(~95B total / ~7B active per token) on 1× NVIDIA GB10 (`sm_121a`, 128 GB
unified memory). Routed experts are MXFP4; the trunk stays BF16 by default.
The hybrid stack is a 3-stream Wide Residual, 32× Gated DeltaProduct, 8× DSA
sparse-MQA with FP8 KV and an FP8 Lightning Indexer, 28× Shortcut-MoE, and 4
dense FFNs. Positions go to `1,048,576` with no RoPE (`nope`). Tekken v15
carries `[THINK]`, `[TOOL_CALLS]`, and `[ARGS]`. Target KV plus MTP is
`6,436 B/tok` (`5,280` target + `1,156` MTP). Operator notes live in
[`docs/NEMOCHONK.md`](../docs/NEMOCHONK.md).

| Field | Value |
| :--- | :--- |
| Hugging Face repo | `mistralai/NemoChonk-Nano-95B-A7B-Preview` |
| Architecture | `nemochonk` (hybrid GDP + wide-residual triple in `params.json`) |
| Quantization | MXFP4 packed routed experts (`PackMxfp4RoutedExperts`), BF16 trunk by default |
| Drafter | built-in MTP-3 (`--drafter mtp`); optional native causal DFlash-2 |
| Sampling | `--default-temperature 1.0 --default-top-p 1.0 --default-min-p 0.005` |
| Context | max `1,048,576`; KV `6,436 B/tok` with MTP |
| Verified on | NVIDIA GB10 (`d381`), BF16 trunk, MXFP4 routed experts |

---

## 1. Hardware & memory footprint

On a 128 GB GB10 the checkpoint occupies about **59.6–62.8 GiB** of unified
RAM, leaving **58.9–62.0 GiB** free:

| Configuration | Unified memory | Free |
| :--- | :--- | :--- |
| BF16 trunk + MXFP4 experts, `--vmm-kv`, 8,194 ctx | `62.8 / 121.6 GiB` | `58.9 GiB` |
| `--fp8-trunk --fp8-gdp --drafter mtp` | `59.6 / 121.6 GiB` | `62.0 GiB` |

Windowed cold load (`pread` + pinned staging) is **`17.2 s`** plain and
**`19.8 s`** with MTP (down from `282.6 s`). KV is demand-paged through the
VMM slab allocator; `BARE_DISABLE_VMM=1` is the kill-switch. Prefix
checkpoints use the `.bssd` v2 format.

Per additional `--batch-lanes` lane on the 95B shapes: `28.4 MB` recurrent
state, `1 MiB` logits row, and `32 MiB` initial 2 MiB VMM KV pages (all
counted in the startup budget). DFlash-2 uses a `74 MiB` device arena
(`10 MiB` 2048-row KV ring, 5 taps).

---

## 2. Quickstart

Build `bare` from this checkout, then inspect and serve. `MODEL` can be the
Hub ID or a local snapshot directory.

```bash
export PATH="$HOME/.cargo/bin:/usr/local/cuda/bin:$PATH"
cargo build --release -p bare-cli --bin bare --locked
export PATH="$PWD/target/release:$PATH"
MODEL=mistralai/NemoChonk-Nano-95B-A7B-Preview
bare inspect "$MODEL"
```

### Default 100% lossless `EXACT` serving

`--mode exact` is the default. It scores the DSA indexer with the scalar
kernel (`nemochonk_indexer_score`) only. Bind to `127.0.0.1` unless you have
a reason not to.

```bash
bare serve mistralai/NemoChonk-Nano-95B-A7B-Preview --drafter mtp --vmm-kv --ssd-cache-dir ~/.cache/bare/nemochonk-ssd --ssd-cache-gb 16 --default-temperature 1.0 --default-top-p 1.0 --default-min-p 0.005 --host 127.0.0.1 --port 8080
```

`--default-min-p` (and its `BARE_DEFAULT_MIN_P` env fallback) sets the
server-wide `min_p` floor; per-request values still override it. The
recommended defaults match the checkpoint's published sampling
(`temp=1.0, top_p=1.0, min_p=0.005`).

By default the MTP drafter builds a GPU two-stage `PCA-256 -> Top-2048` head
and rescores the shortlist in BF16 against the target `output.weight`. The
PCA basis is cached as a `BAREPCA1` `.bpca` file under `BARE_PCA_CACHE_DIR`
(default `$HOME/.cache/bare/pca`). Overrides: `BARE_NEMOCHONK_PCA_MTP_HEAD=0`
(Q4 fallback), `BARE_NEMOCHONK_Q4_MTP_HEAD=1` (force Q4),
`BARE_NEMOCHONK_FULL_MTP_HEAD=1` or `--no-shortlist` (full BF16 head),
`--shortlist-len <N>`, and `--drafter none` (plain decode).
`--draft-temp-scale` (`BARE_DRAFT_TEMP_SCALE`) defaults to `0.85` on
unseeded requests at `T > 0` and `1.0` when a seed is set.

HTTP `X-Bare-Execution` on this path reports
`mode=exact; dense=…; reordered-ops=none`.

### Opt-in speed preset (`--mode fast`)

```bash
bare serve mistralai/NemoChonk-Nano-95B-A7B-Preview \
  --mode fast --fp8-trunk --fp8-gdp --codrafter --batch-lanes 2 \
  --drafter mtp --vmm-kv \
  --ssd-cache-dir ~/.cache/bare/nemochonk-ssd --ssd-cache-gb 16 \
  --default-temperature 1.0 --default-top-p 1.0 --default-min-p 0.005 \
  --host 127.0.0.1 --port 8080
```

`--mode fast` enables the Wave 4 tensor-core DSA indexer
(`nemochonk_indexer_score_tc`) and the Wave 6 `W8A8` MXFP8 dense kernels, `W4A4`
MXFP4 routed experts, 8-warp Flash-MQA, pruned DSA top-k, and 4,096-row solo
prefill chunks. Output can differ from `--mode exact`; Wave 6/7 quality checks
(`--suite fast_quality` and the 42,021-token 8-domain `eval_nemochonk_nll.py`
gate) are recorded in [`docs/NEMOCHONK.md`](../docs/NEMOCHONK.md). The two modes
have different checkpoint fingerprints and `.bssd` execution modes, so neither
restores the other's RAM or SSD prefixes.

`X-Bare-Execution`:

| Mode | Header |
| :--- | :--- |
| `--mode exact` (default) | `mode=exact; dense=…; reordered-ops=none` |
| `--mode fast` | `mode=fast; dense=…; reordered-ops=dsa-indexer-tc,mxfp8-w8a8-mma,mxfp4-w4a4-moe,dsa-mqa-fast` |
| `--mode fast` with FP8 LM head | the FAST list above, plus `mxfp8-lm-head` |

`--fp8-trunk` is opt-in Option A FP8. The LM head stays BF16 unless
`--fp8-lm-head` is set, `BARE_NEMOCHONK_FP8_LM_HEAD=1`, or the default
`--mode fast --fp8-trunk` path turns the MXFP8 head on;
`--no-fp8-lm-head` or `BARE_NEMOCHONK_FP8_LM_HEAD=0` keeps BF16.
`--fp8-gdp` is experimental opt-in. The FP8 quality gate (`scripts/verify_nemochonk_fp8_quality.sh`)
reports `WARN` against a strict `max |diff| < 0.25` threshold; both modes keep
`3/3` first-step top-1, `100%` needle recall (`ZEBRA-QUARTZ-7391`), and
coherent math/Rust completions.

| Mode | Flags | Verdict | Top-1 | Min Top-20 Overlap | Max `|diff|` | Exact | Needle | Plain Decode × | Prefill × |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | :--- | ---: | ---: |
| `bf16` | (default) | `BASELINE` | — | — | — | — | — | `1.000×` | `1.000×` |
| `fp8-trunk` | `--fp8-trunk` | `WARN` | `3/3` | `15/20` | `1.650` | `0/3` | `True` | `1.136×` | `0.977×` |
| `fp8-gdp` | `--fp8-trunk --fp8-gdp` | `WARN` | `3/3` | `17/20` | `1.134` | `0/3` | `True` | `1.432×` | `0.948×` |
| `fp8-gdp-only` | `--fp8-gdp` | `WARN` | `3/3` | `17/20` | `1.154` | `1/3` | `True` | `1.231×` | `0.973×` |

Wave 6 adds opt-in W8A8 and W4A4 prefill kernels under `--mode fast`, which cut
the TTFT of a cold 55K-token prompt from 23.7 s to 14.5 s, and shares system+tools
prefixes between conversations. `--mode exact` stays the default. See "Wave 6
(GB10 `--mode fast`)" in [`docs/NEMOCHONK.md`](../docs/NEMOCHONK.md) for the
measurements and the `shared_sys` and `fast_quality` bench suites.

### Optional native causal DFlash-2

Checkpoints: `andginja/NemoChonk-Nano-95B-A7B-DFlash2-v12` and
`tlwu/NemoChonk-Nano-95B-A7B-DFlash2`. Tap mode is `"readout"` on
`[5, 21, 39, 57, 72]`, `K=1..=15`, default `K=7`.

```bash
bare serve mistralai/NemoChonk-Nano-95B-A7B-Preview \
  --drafter dflash2 --drafter-dir <path> --draft-steps 7 \
  --vmm-kv \
  --ssd-cache-dir ~/.cache/bare/nemochonk-ssd --ssd-cache-gb 16 \
  --default-temperature 1.0 --default-top-p 1.0 --default-min-p 0.005 \
  --host 127.0.0.1 --port 8080
```

`K <= 7` (`<= 8` verify rows) stays on the decode GEMV path for exact parity
with plain decoding. `K=15` (`16` verify rows) uses tensor-core verification,
which boosts repetitive/copy-heavy workloads to **`191.03 tok/s` (`14.88/15`
accepted)** while reading more routed experts per round when acceptance is low
(`~2.8` on free-form Rust coding, where `K=4..5` or MTP-3 wins). `--draft-steps > 7`
requires `--mode fast` (above `EXACT_VERIFY_ROWS`).

`--codrafter` adds the suffix co-drafter on top of DFlash-2 or MTP.

### Multi-lane concurrent serving (`--batch-lanes 1..=4`)

```bash
bare serve mistralai/NemoChonk-Nano-95B-A7B-Preview --batch-lanes 4 \
  --drafter mtp --vmm-kv \
  --default-temperature 1.0 --default-top-p 1.0 --default-min-p 0.005 \
  --host 127.0.0.1 --port 8080
```

When a single request is active (`C=1`), the server runs the single-lane
speculative fast path (MTP-3 / DFlash-2 / Co-Drafter). When 2–4 requests
overlap (`C=2..=4`), every ready MTP lane keeps drafting from its own
`MtpLane` cache and position, swapped on the host with no device copy.
`multi_lane_spec_step` then verifies those drafts in one pass of at most
`EXACT_VERIFY_ROWS = 8`: `3+3` drafts for two lanes, `2+2+1` for three, and
`1+1+1+1` for four. Only DFlash-2 still has a single drafter owner. If fewer
than two lanes can draft, the server uses weight-shared batched decode: all
linear, MoE, and LM-head reads happen once across the active lanes while each
lane runs its own GDP recurrence and DSA attention inside a cached CUDA graph.
`BARE_NEMOCHONK_MOE_OVERLAP` defaults on; set it to `0` to keep MoE on one
stream. Sparse `W2` is opt-in through `BARE_NEMOCHONK_W2_K32=1`, because the
default row-major layout is faster on GB10.

A solo request prefills in 2048-token chunks in `--mode exact` (4096 in `--mode fast`). When 2–4 lanes interleave,
chunks drop to 512 so decode stays responsive while the long prompt fills.

GDP recurrent state cannot rewind, so Wave 3 prefix reuse is exact-append
only (`prompt.starts_with(resident)` and strictly longer). Wave 4 snapshots
GDP at the prompt boundary; KV rows stay in place. A later turn that strips
reasoning, as Hermes does, rewinds to that boundary or restores it from L1
or `.bssd` v2, and skips a full re-prefill. Multi-lane serving auto-spills
and auto-restores those snapshots.

---

## 3. Verified GB10 benchmarks

Measured on `d381` (NVIDIA GB10, `NemoChonk-Nano-95B-A7B-Preview`, BF16 trunk,
MXFP4 routed experts) unless a table names another build. Numbers below are
copied from [`docs/NEMOCHONK.md`](../docs/NEMOCHONK.md).

### Headline GB10 figures

| Metric | Value |
| :--- | :--- |
| Cold load (56 GiB, windowed `pread` + pinned staging) | `17.2 s` plain / `19.8 s` with MTP (down from `282.6 s`) |
| Plain decode (`--drafter none`) | `24.2–24.4 tok/s` |
| MTP-3 Q4 full-262K (`2+2`, 30 → 96 tok, bit-exact) | `45.5 tok/s` (`1.76` accepted/round) |
| MTP-3 Q4 full-262K (Rust CSV coding, 38 → 256 tok, bit-exact) | `37.4 tok/s` (`1.26` accepted/round) |
| MTP-3 Q4 full-262K (`bare bench`, 506 → 634 tok, bit-exact) | `61.5 tok/s` (`2.74` accepted/round, `1.57` GPU tok/J) |
| Unified memory / VMM KV | `62.8 / 121.6 GiB` (`58.9 GiB` free) @ 8,194 ctx |
| Exact 4-token PyTorch oracle parity (`[1, 3, 19227, 4]`) | Top-1 `id=34 [THINK]` (`19.1790` vs `19.1738`, `abs_diff = 0.0052`, `19/20` overlap) |

### Wave 1 prefill

A/B vs `v0.14.0`, `--drafter none`:

| Prompt (`actual`) | `v0.14.0` TTFT | Wave 1 TTFT | `v0.14.0` Prefill | Wave 1 Prefill | Speedup | Decode (`v0.14.0` → W1) | Output hash |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- |
| `506` (`508` tok) | `701.2 ms` | `183.5 ms` | `724.6 tok/s` | `2,770.1 tok/s` | `3.82×` | `24.18 → 24.23 tok/s` | `aee3cca5...` exact match |
| `4052` (`4054` tok) | `5,799.5 ms` | `1,294.0 ms` | `699.0 tok/s` | `3,133.3 tok/s` | `4.48×` | `23.60 → 23.59 tok/s` | `aee3cca5...` exact match |

Full sweep (`none` / `mtp`, `aee3cca5...` 6/6 lossless `none == mtp`):

| Prompt tokens | TTFT (ms) `none` / `mtp` | Prefill (tok/s) `none` / `mtp` | Decode (tok/s) `none` / `mtp` | Acc/Rd (`mtp`) |
| ---: | :--- | :--- | :--- | :--- |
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

### Wave 2: MTP-3 / DFlash-2 / FP8

Real-95B, `d381`, `max_seq_len=8192`. Rust coding prompt (`192` tok, BF16
baseline hash `ddf5161560a3`):

| Case | TTFT (ms) | Prefill (tok/s) | Decode (tok/s) | Acc/Rd | Co-Drafter (hits/acc) | Hash | Match |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- |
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

Repetitive 506-word prompt (`128` tok, BF16 baseline hash `fe6715797ff1`):

| Case | TTFT (ms) | Prefill (tok/s) | Decode (tok/s) | Speedup vs `none` | Acc/Rd | Hash |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `none` (BF16) | `185.42` | `2,741.7` | `24.12` | `1.00×` | — | `fe6715797ff1` |
| `mtp` (BF16, MTP-3 Q4) | `186.24` | `2,729.6` | `48.75` | `2.02×` | `1.86` | `fe6715797ff1` |
| `v12 K=7` (BF16) | `187.14` | `2,716.6` | `122.66` | **`5.09×`** | `6.94` | `fe6715797ff1` |
| `v12 K=15` (BF16) | `188.28` | `2,699.9` | **`191.03`** | **`7.92×`** | `14.88` | `fe6715797ff1` |

`--fp8-trunk --fp8-gdp + mtp` lowers unified memory footprint to
`59.6 / 121.6 GiB` (`62.0 GiB` free, `1.52` GPU tok/J).

### Wave 3: multi-lane `C=1..4`

Live 95B concurrent benchmark (`scripts/bench_nemochonk_multilane.sh`, `d381`,
`max_tokens=128`, `temp=0`, `seed=42`).

Default lossless BF16 + MTP-3 (Q4 draft head):

| Concurrency | Wall (s) | TTFT p50 / p95 (ms) | Per-Lane (tok/s) | Aggregate (tok/s) | Parity vs `C=1` |
| ---: | ---: | :--- | ---: | ---: | :--- |
| `1` (4 seq) | `11.865` | `239.2 / 267.0` | `47.23` | `43.15` | `baseline` |
| `2` | `6.548` | `234.1 / 646.7` | `21.96` | `39.10` | **`OK`** |
| `3` | `7.566` | `627.5 / 1,020.7` | `19.40` | **`50.75`** | **`OK`** |
| `4` | `8.626` | `637.6 / 1,405.3` | `17.30` | **`59.36`** | **`OK`** |

Opt-in FP8 (`--fp8-trunk --fp8-gdp`) + MTP-3 (Q4 draft head):

| Concurrency | Wall (s) | TTFT p50 / p95 (ms) | Per-Lane (tok/s) | Aggregate (tok/s) | Parity vs `C=1` |
| ---: | ---: | :--- | ---: | ---: | :--- |
| `1` (4 seq) | `9.388` | `227.9 / 250.4` | `60.73` | `54.54` | `baseline` |
| `2` | `4.897` | `224.3 / 590.0` | `29.81` | `52.27` | **`OK`** |
| `3` | `5.897` | `563.9 / 922.9` | `25.20` | **`65.12`** | **`OK`** |
| `4` | `6.862` | `577.0 / 1,248.1` | `21.98` | **`74.61`** | **`OK`** |

At `C=2`, the engine trades single-lane MTP-3 speculation for plain 2-lane
weight-shared decode (serving 2 users in parallel in ~half the wall time of 4
sequential requests while keeping exact output). At `C=3` and `C=4`, aggregate
throughput pulls clearly ahead of solo MTP-3 (`+37.6%` BF16 / `+36.8%` FP8 at
`C=4`). GB10 GPU verification also passed `nemochonk_batch::tests` (`2/2`,
bitwise parity + lossless spec) and single-lane regression (`17/17`).

### Wave 4: long-context TTFT, reasoning-strip rewind, `.bssd` restore, prose decode

Measured on `d381` (GB10) on 2026-12-30 with `--drafter mtp --fp8-trunk
--fp8-gdp --codrafter --batch-lanes 2 --vmm-kv --max-seq-len 262144`, one run
each, `40f8d4c` before. They predate the `--mode` switch: the FAST numbers come
from a build that always used tensor cores, the EXACT ones from one that never
did, which are the kernels each mode now selects. `--lengths` counts words, so
the prompts hold about 1.7 times as many tokens.

| | `--mode exact` (default) | `--mode fast` |
| :--- | :--- | :--- |
| Indexer scoring | `nemochonk_indexer_score` | `nemochonk_indexer_score_tc` from 16 rows on |
| Cold 55K-token prompt, 40.1 s before | 28.4 s | 23.4–23.8 s |
| Cold 110K-token prompt, 91.2 s before | not measured | 48.6 s |
| Greedy output of the fixed 55K-token prompt | `2609935a`, as at `40f8d4c` | `64eccfd4` |
| `X-Bare-Execution` | `mode=exact; dense=…; reordered-ops=none` | `mode=fast; dense=…; reordered-ops=dsa-indexer-tc,mxfp8-w8a8-mma,mxfp4-w4a4-moe,dsa-mqa-fast` |

Cold prompts (`cold`), FAST, 6.9K–110.6K tokens:

| Target words | Prompt tokens | TTFT before | TTFT FAST | Prefill before | Prefill FAST | Speedup |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 | 6,949 | 4.43 s | 3.01 s | 1,567 tok/s | 2,314 tok/s | 1.48x |
| 16,384 | 27,685 | 18.38 s | 11.55 s | 1,506 tok/s | 2,398 tok/s | 1.59x |
| 32,768 | 55,333 | 39.53 s | 23.39 s | 1,400 tok/s | 2,366 tok/s | 1.69x |
| 65,536 | 110,629 | 91.21 s | 48.56 s | 1,213 tok/s | 2,278 tok/s | 1.88x |

Reasoning strip (`strip`). Turn 2 runs 13 new tokens, too few for tensor cores,
so both modes run the same kernels for it. `bare_ssd_spills_total` rose by 2.
After the restart `bare_ssd_restores_total` rose from 0 to 1, and Turn 2 gave
the same output as before it. Reasoning-strip rewind: **`19.02 s → 0.10 s`**.
`.bssd` SSD restart restore: **`0.12 s`**.

| Request | Cached before | Cached after | TTFT before | TTFT after |
| :--- | ---: | ---: | ---: | ---: |
| Turn 1, 27.7K tokens, FAST | 0 | 0 | 19.02 s | 11.81 s |
| Turn 2, reasoning stripped | 0 | 27,687 | 19.02 s | **0.10 s** |
| Turn 2 again after a server restart | not measured | 27,687 | not measured | **0.12 s** |

Prose at `temperature=0`, 256 tokens (`prose`, with the nonce fixed so that
every run gets the same prompt):

| Context | Build | TTFT | Decode | Accepted per round | Output hash |
| ---: | :--- | ---: | ---: | ---: | :--- |
| 35 | `40f8d4c` | 0.16 s | 43.1 tok/s | 1.04 | `02907b0f` |
| 35 | FAST | 0.16 s | 43.0 tok/s | 1.04 | `02907b0f` |
| 55,349 | `40f8d4c` | 40.06 s | 49.0 tok/s | 1.49 | `2609935a` |
| 55,349 | EXACT | 28.42 s | 48.6 tok/s | 1.49 | `2609935a` |
| 55,349 | FAST | 23.80 s | 53.4 tok/s | 1.71 | `64eccfd4` |

FAST decodes the long context faster only because the drafter accepts more of
its different text; the decode path is the same.

A turn that continues from a cached prompt may round differently than a full
prefill of the same text, in both modes, as any prefill cut at no multiple of
16 tokens does. EXACT now continues stripped turns that `40f8d4c` prefilled in
full, so their output is not guaranteed to equal that of `40f8d4c`.

Indexer scoring at `n = 70,000` keys, without the top-k
(`nemochonk_indexer_tc_matches_scalar_and_bench`):

| Rows per launch | Scalar | Tensor cores | Speedup |
| ---: | ---: | ---: | ---: |
| 1 | 0.035 ms | 0.049 ms | 0.71x (stays scalar) |
| 4 | 0.123 ms | 0.049 ms | 2.50x (stays scalar) |
| 16 | 0.455 ms | 0.054 ms | 8.36x |
| 32 | 0.906 ms | 0.053 ms | 17.22x |
| 64 | 1.802 ms | 0.121 ms | 14.92x |

---

## 4. Inspect, verify, and long-context bench

```bash
bare inspect mistralai/NemoChonk-Nano-95B-A7B-Preview
```

Prints the block/mixer/FFN census, active params, the weight breakdown
(MXFP4 experts, BF16 trunk, embed+head, MTP, vision skipped), KV
bytes/token, recommended sampling, and the VMM KV mode. Detection
requires the hybrid GDP + wide-residual triple in `params.json`.

```bash
scripts/verify_nemochonk_gpu.sh --dry-run --allow-live-serve
scripts/verify_nemochonk_gpu.sh --only synth
scripts/verify_nemochonk_gpu.sh --only real --model-dir /path/to/NemoChonk-Nano-95B-A7B-Preview
```

Targets: `synth` (GB10 CUDA kernel + engine parity `--ignored` tests), `real`
(inspect + params parse), `mtp` (MTP + lossless speculation `--ignored` GPU
tests), `vmm` (VMM slab `--ignored` GPU test), `checkpoints` (`.bssd` v2
bitwise continuation `--ignored` GPU test), `serve`. Execute mode serialises
behind `flock -x /tmp/bare-gpu.lock` and refuses to run over a live
`bare serve` unless `--allow-live-serve` is given. `--dry-run` never takes the
lock.

`scripts/bench_nemochonk_longctx.sh` is the operator HTTP client for long-context
and serving paths. It talks to an already-running `bare serve`, never takes
`/tmp/bare-gpu.lock`, and uses only bash plus python3 stdlib. Suites: `cold`
(unique-nonce TTFT at each `--lengths` value), `strip` (Hermes reasoning-strip
turn-2 TTFT, `cached_tokens`, and `/metrics` SSD spill/restore deltas), and
`prose` (short and ~32K-context decode tok/s), plus opt-in `chat_temp1`,
`shared_sys`, and `fast_quality` (not included in `--suite all`). For
teacher-forced `EXACT` vs `FAST` NLL evaluation, run
`scripts/eval_nemochonk_nll.py` (see [`docs/NEMOCHONK.md`](../docs/NEMOCHONK.md)).
The server `max_seq_len` must cover the longest prompt plus generation.

```bash
scripts/bench_nemochonk_longctx.sh --dry-run
scripts/bench_nemochonk_longctx.sh --url http://127.0.0.1:8080 --suite all
scripts/bench_nemochonk_longctx.sh --suite cold --lengths 4096,16384,32768,65536 --json-out /tmp/nemochonk-longctx.json
scripts/bench_nemochonk_longctx.sh --suite strip
scripts/bench_nemochonk_longctx.sh --suite prose --prose-tokens 256
```

---

## 5. Background `systemd` user service

```ini
# ~/.config/systemd/user/bare-nemochonk.service
[Unit]
Description=NemoChonk-Nano-95B-A7B-Preview on BARE (DGX Spark / GB10)
After=network.target

[Service]
Type=simple
Environment="BARE_BIN=%h/.local/bin/bare"
Environment="BARE_SSD_CACHE_DIR=%h/.cache/bare/nemochonk-ssd"
ExecStartPre=/usr/bin/mkdir -p %h/.cache/bare/nemochonk-ssd
ExecStart=/bin/sh -c 'exec "$BARE_BIN" serve mistralai/NemoChonk-Nano-95B-A7B-Preview --drafter mtp --vmm-kv --ssd-cache-dir "$BARE_SSD_CACHE_DIR" --ssd-cache-gb 16 --default-temperature 1.0 --default-top-p 1.0 --default-min-p 0.005 --host 127.0.0.1 --port 8080'
Restart=always
LimitNOFILE=65536

[Install]
WantedBy=default.target
```

```bash
systemctl --user daemon-reload && systemctl --user enable --now bare-nemochonk.service
bare service --unit bare-nemochonk.service status
```

The unit binds `127.0.0.1:8080`. To serve a LAN, set `BARE_API_KEY` and
`--host 0.0.0.0` together.

---

## 6. Agent setup

```bash
# Claude Code (Anthropic /v1/messages)
ANTHROPIC_BASE_URL=http://127.0.0.1:8080 ANTHROPIC_API_KEY=bare-local \
claude --model mistralai/NemoChonk-Nano-95B-A7B-Preview
```

OpenAI-compatible tools (OpenCode, Aider, Hermes): `base_url = http://127.0.0.1:8080/v1`
with model `mistralai/NemoChonk-Nano-95B-A7B-Preview`. Chat uses Tekken v15
control tokens `[THINK]`, `[TOOL_CALLS]`, and `[ARGS]`. HTTP
`reasoning_effort: "high"` maps to High while `"xhigh"` / `"max"` map to Max.

`reasoning_effort: "none"` skips hidden thinking by prefilling an empty
`[THINK][/THINK]` pair, token IDs `34` and `35`, instead of generating
reasoning tokens. The empty pair keeps the assistant turn in the same shape
as a reasoning turn, so multi-turn prefix-cache reuse is preserved across
turns. `low`, `high`, and `max` are unchanged. With structured output,
`reasoning_effort: "none"` disallows `[THINK]`: the response must be the
structured payload directly, with no thinking block.

---

## 7. Verification checklist

Run on a GB10 under `flock /tmp/bare-gpu.lock` for GPU work, and paste the
outputs into the PR. `scripts/bench_nemochonk_longctx.sh` talks HTTP to a
running server and does not take the lock.

- [ ] `bare inspect mistralai/NemoChonk-Nano-95B-A7B-Preview` prints the block/mixer/FFN census, KV bytes/token, recommended sampling, and VMM KV mode.
- [ ] Default `bare serve` command above answers `GET /health` with 200 on `127.0.0.1:8080`.
- [ ] Greedy `Output Hash` with `--drafter none` matches `--drafter mtp` on a fixed prompt (Wave 1 sweep: `aee3cca5...` 6/6 lossless).
- [ ] `scripts/verify_nemochonk_gpu.sh --dry-run` prints the planned checks and exits 0.
- [ ] `scripts/bench_nemochonk_longctx.sh --dry-run` prints the plan and exits 0.
- [ ] Tables in section 3 list the GB10 host (`d381`) and the prompts used.

## 8. Wave 8: Sparse `ReLU²` MoE `W2`, Two-Stage `PCA-256` MTP Head, Cooled-Draft Rejection & Multi-Lane Batched MTP

Wave 8 targets the decode path on `d381` (GB10). Measured results
follow the list.

- **Sparse `ReLU²` MoE `W2` (opt-in):** `BARE_NEMOCHONK_W2_K32=1`
  enables the K32xRow4 `W2` layout and, with it, skipping of all-zero
  activation blocks in decode (`BARE_NEMOCHONK_SPARSE_W2=0` disables
  the mask). The default row-major `W2` was 3.4% faster on prefill and
  5.7% faster on decode on GB10, with identical output.
- **Dual-stream MoE overlap:** on by default.
  `BARE_NEMOCHONK_MOE_OVERLAP=0` keeps routed experts and the shared
  expert MLP on one stream.
- **Two-stage `PCA-256` MTP head:** default MTP head. PCA-256 then
  Top-2048, with BF16 rescoring of those rows. Cached as `BAREPCA1`
  `.bpca`. Overrides: `BARE_NEMOCHONK_PCA_MTP_HEAD=0`,
  `BARE_NEMOCHONK_Q4_MTP_HEAD=1`, `BARE_NEMOCHONK_FULL_MTP_HEAD=1`.
- **FP8 LM head:** `--fp8-lm-head` / `--no-fp8-lm-head`
  (`BARE_NEMOCHONK_FP8_LM_HEAD`). Default on in `--mode fast` with
  `--fp8-trunk`, otherwise BF16. The MTP head still rescores against
  BF16 `output.weight`.
- **Cooled-draft rejection:** `--draft-temp-scale`
  (`BARE_DRAFT_TEMP_SCALE`) defaults to `0.85` for unseeded requests
  at `T > 0`, and `1.0` for seeded requests.
- **Multi-lane batched MTP:** every lane owns its own demand-paged
  MTP KV cache and position (`MtpLane`), swapped on the host with
  zero device copy, so concurrent lanes (`C=2..=4`) all keep
  drafting. Only DFlash-2 still has a single drafter owner. Shared
  verify (`multi_lane_spec_step`) is capped at `EXACT_VERIFY_ROWS = 8`
  (`GEMV_ROWS = 8`): `3+3` drafts (`8` rows including anchors) for
  `2` lanes, `2+2+1` (`8` rows) for `3` lanes, and `1+1+1+1`
  (`8` rows) for `4` lanes. The `concurrent_c2` and `concurrent_c4`
  suites measure this directly.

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
