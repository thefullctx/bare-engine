# Why BARE kept the 8-row Qwen4 MoE prefill kernel

**Decision on 2026-12-12 — Keep 8 rows on GB10.** The 16-row experiment passed all tested parity checks. It improved end-to-end prefill by only 1.57% with Hermes and 1.60% without it, well below the 10% goal for this experiment. The small gain did not justify another kernel path and its maintenance cost.

## What was tested

Baseline `ec6007c1449d48f59d6f74c9bfb8ffdf7384aa80` includes PR #24. Preserve its smaller gate/up weight staging tiles. That optimization is separate from changing the activation row count in `crates/bare-cuda/kernels/qwen4.cu`.

The baseline sets `W4_ROWS` to 8 and zeroes the upper half of the NVFP4 `m16n8k64` instruction. The experiment used both halves in gate/up and down for full 512-token prefill chunks. Short chunks and speculative verification retained 8-row dispatch. The first variant staged separate activation copies. The second shared one copy when gate and up input scales matched bit for bit, falling back to 8 rows for gate/up otherwise. That reduced shared memory per gate/up block from 47,936 to 29,248 bytes versus the first variant.

The code was left uncommitted on `experiment/prefill16` in an isolated checkout at `/tmp/bare16-ec6007c` on e9b5. That temporary directory may disappear. No kernel change was merged or deployed.

## Evidence

NVIDIA GB10, Qwen4-35B-A3B, FP8 dense, DFlash2, base and Hermes LoRA. The instrumented CLI reset caches between synthetic log prompts. The table compares the baseline and shared-copy variant across two runs each, with the baseline run first and last. Rates are total prompt tokens divided by total prefill seconds, excluding warmup. The separate-copy pilot had only one run per model and is excluded.

| Prompt tokens | Base 8 → 16 tok/s | Hermes 8 → 16 tok/s | Hermes gain |
|---:|---:|---:|---:|
| 512 | 2,063 → 2,081 | 1,852 → 1,864 | 0.66% |
| 2,048 | 2,036 → 2,064 | 1,830 → 1,853 | 1.25% |
| 8,192 | 1,900 → 1,930 | 1,723 → 1,750 | 1.58% |
| 32,768 | 1,786 → 1,815 | 1,633 → 1,660 | 1.63% |

- All 52 direct comparisons matched byte for byte on packed activations, optional BF16 LoRA intermediates and down outputs. Cases covered tile boundaries, mixed scales and skewed routing.
- All 2,534 generated token IDs across the two shared-copy runs per model matched the baseline, including code, prose, reasoning, structured JSON and seed-42 sampling. This counts repeated prompts. It establishes parity for the tested cases only.
- Observed peak GPU memory was unchanged at 42,782 MiB for base and 42,876 MiB for Hermes. Aggregate decode changed by +0.07% and +0.20% respectively.
- Combined kernel throughput improved 1.81% with balanced routing and 0.53% with skewed routing. Down alone slowed 2.42% under skew. Using the upper MMA rows did not halve runtime. Memory traffic and occupancy are possible explanations. These timings do not isolate the cause.

See [full-model measurements](results.csv) and [kernel timings](kernels.csv). The small sample limits precision.

## When to revisit

Reopen if a new profile shows a material opportunity, for example a different routing distribution, hardware target or a design that demonstrably reduces weight traffic. Compare against current master in both run orders. Include balanced and skewed expert loads, 8/16-row boundaries, mixed scales, base and Hermes, long contexts and seeded sampling. Require byte-exact kernel outputs and identical token IDs. The original performance goals were at least 10% prefill improvement, at most 0.5% decode regression and no extra persistent GPU memory.
