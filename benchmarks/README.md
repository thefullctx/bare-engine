## Latest Benchmark Suites

- **NemoChonk-Nano-95B-A7B (`v0.14.0`, Waves 1–7):** [../docs/NEMOCHONK.md](../docs/NEMOCHONK.md) · [reference/nemochonk-nano-95b.json](reference/nemochonk-nano-95b.json)
- **Muse Glimmer 1.5 30B NVFP4 (`v0.10.0`, current):** [v0.10.0-muse-glimmer/README.md](v0.10.0-muse-glimmer/README.md) · [bare-v0.10.0-muse-glimmer-benchmark.png](bare-v0.10.0-muse-glimmer-benchmark.png)
- **Muse Glimmer 1.5 30B NVFP4 (`v0.9.5`):** [v0.9.5-muse-glimmer/README.md](v0.9.5-muse-glimmer/README.md) [raw A/B JSON](v0.9.5-muse-glimmer/muse-decode-f017472-ab.json)
- **Qwen4-35B-A3B (`v0.9.5`, current):** [v0.9.5-qwen4/README.md](v0.9.5-qwen4/README.md) · [summary](v0.9.5-qwen4/summary.md) · [raw report](v0.9.5-qwen4/bench.json)
- **Muse Glimmer 1.5 30B NVFP4 (`v0.9.3`):** [v0.9.3-muse-glimmer/README.md](v0.9.3-muse-glimmer/README.md) · [bare-muse-glimmer-1.5-benchmark.png](bare-muse-glimmer-1.5-benchmark.png) · [reference/muse-glimmer-1.5-30b-nvfp4.json](reference/muse-glimmer-1.5-30b-nvfp4.json)
- **Qwen4-35B-A3B (`v0.9.1`):** [v0.9-qwen4/README.md](v0.9-qwen4/README.md) · [bare-qwen4-decode-benchmark.png](bare-qwen4-decode-benchmark.png) · [bare-qwen4-prefill-benchmark.png](bare-qwen4-prefill-benchmark.png)
- **Historical `v0.1 → v0.4` progression:** [v0.1-dgx-spark.md](v0.1-dgx-spark.md)

---

# Historical: BARE v0.4 Benchmark Guide (DGX Spark / GB10)

`scripts/bench_compare.py` benchmarks any OpenAI-compatible `/v1/chat/completions` server using only Python 3's standard library across three 2K-token workloads (`PROSE_2K_PROMPT`, `CODE_2K_PROMPT`, and `CODE_RUST_IMPL_PROMPT`), measuring:
- **Cold Boot Time (s)** until `GET /health` returns 200
- **Peak Unified Memory Delta (GiB)** via `/proc/meminfo`
- **Cold TTFT (ms)** & **2nd-Turn Prefix-Cached TTFT (ms)**
- **Decode Speed (tok/s, Mean TPOT, Median TPOT)** over 128 and 512 tokens at both `temperature=0.0` (greedy) and `temperature=0.7` (sampled)
- **Greedy Output Parity** (exact text + SHA256 comparison)

![BARE v0.4 Benchmark Card](bare-v0.4-benchmark.png)

## 1. Native CLI Benchmark (`bare bench`)
```bash
# Single-stream DFlash2 + Tree + Lookup + Native Blackwell FP4/MXFP8 Prefill
./target/release/bare bench thinkingmachines/Inkling-2-Mini \
  --drafter dflash2 \
  --fp8-dense \
  --chat --reasoning-effort none \
  --tokens 512 \
  --prompt "Implement a deterministic event replay buffer in Rust with unit tests."

# Qwen3-30B-A3B-NVFP4 + FP8 LM head
./target/release/bare bench nvidia/Qwen3-30B-A3B-NVFP4 \
  --fp8-dense \
  --tokens 512 \
  --prompt "Explain paged KV caching in sparse MoE language models."
```

## 2. HTTP Streaming & Prefix-Cache Suite (`scripts/bench_compare.py`)
```bash
python3 scripts/bench_compare.py \
  --name "BARE v0.4 (DFlash2 + FP8)" \
  --url http://127.0.0.1:18082 \
  --spawn-cmd "target/release/bare serve thinkingmachines/Inkling-2-Mini --port 18082" \
  --drafter dflash2 \
  --fp8-dense \
  --save-json benchmarks/bare-v0.4-dgx-spark.json
```

## 3. Side-by-Side Comparison Against vLLM
Start vLLM on port `8000` (with weights cached in `~/.cache/huggingface`), then compare directly against a saved BARE JSON report:
```bash
python3 scripts/bench_compare.py \
  --name "vLLM (inkling-2-mini)" \
  --url http://127.0.0.1:8000 \
  --cold-boot-s <OBSERVED_BOOT_SECONDS> \
  --compare-json benchmarks/bare-v0.4-dgx-spark.json \
  --save-json benchmarks/vllm-dgx-spark.json \
  --output-md benchmarks/v0.4-vs-vllm-dgx-spark.md
```
