<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/bare-wordmark-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/bare-wordmark.svg">
    <img src="assets/bare-wordmark.svg" alt="BARE" width="220">
  </picture>
</p>

# BARE — Blackwell Accelerated Runtime Engine

<p align="center">
  <b>Fast, lightweight LLM inference built only for NVIDIA DGX Spark (GB10).</b><br>
  One Rust binary · native <code>sm_121a</code> CUDA kernels · no Python, PyTorch or Docker<br>
  <a href="https://bareengine.dev"><b>bareengine.dev</b></a>
</p>

<p align="center">
  <a href="https://github.com/thefullctx/bare-engine/releases/latest"><img src="https://img.shields.io/github/v/release/thefullctx/bare-engine?label=release&color=22d3ee" alt="Latest release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-BARE%20Community%201.0-22d3ee" alt="BARE Community License 1.0"></a>
  <a href="https://github.com/thefullctx/bare-engine/actions/workflows/ci.yml"><img src="https://github.com/thefullctx/bare-engine/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <img src="https://img.shields.io/badge/NVIDIA-GB10%20%C2%B7%20DGX%20Spark-76B900?logo=nvidia&logoColor=white" alt="NVIDIA GB10 / DGX Spark">
</p>

<p align="center">
  <img src="assets/readme/bare-serve.gif" alt="bare serve loading Qwen4-35B-A3B on a DGX Spark and becoming ready in about 17 seconds" width="820">
  <br>
  <sub>Real recording on one DGX Spark: <code>bare serve</code> loads Qwen4-35B-A3B with the DFlash2 drafter and a LoRA, ready in 17 s.</sub>
</p>

## Why BARE

- **Built for one chip.** Every kernel is written for GB10's Blackwell `sm_121a`: block-scaled NVFP4 and MXFP8 Tensor-Core math, with no cuBLAS and no generic fallbacks.
- **Fast without cutting corners.** On Qwen4-35B-A3B (`v0.9.5`, `--fp8-dense` + DFlash2, `temperature: 0`), BARE decodes at 164.8 tok/s on reasoning, 111.6 tok/s on code and 107.6 tok/s on guided JSON, and prefills cold prompts at 3,115 tok/s (2K) and 2,540 tok/s (128K). On Muse Glimmer 1.5 30B NVFP4 (`v0.10.0`), opt-in `FAST` mode with `flash_tree` Tensor Core attention and wide-tree `M=64`/`M=32` DFlash-2 verification peaks at 272.0 tok/s copy/edit, 184.1 tok/s JSON schema, 91.2 tok/s agentic Rust debug (`--nvfp4-kv`, `M=32`; 77.8 tok/s Rust edit on BF16 KV), 71.3 tok/s frozen prose (`+6.6%` vs paired `v0.9.5`), and 2,839 tok/s (2K) / 2,165 tok/s (32K) cold prefill, while `EXACT` matches the baseline bit-for-bit. `v0.10.2` adds lossless load-time striped/6-bit-scale target MLP weights and the full 202K draft head by default (frozen prose `76.9 tok/s`, copy/edit `99.4 tok/s`, plain `M=1` `15.1 tok/s`, `0` token drift). `v0.11.0` adds weight-shared multi-lane Muse Glimmer serving (`--batch-lanes 1..=8`: `133.8 tok/s` aggregate at 4 lanes BF16 `FAST` greedy, `+156.6%` vs 1 lane, `0` token drift, `+~0.5 GiB`/lane at 16K) and `flash_prefill4` + `cp.async` causal prefill (`2,200 tok/s` @ 32K BF16, `+6.9%`, bit-identical logits). `v0.11.1` adds load-time striped target BF16 projections (`qkvg`, `o_proj`, `lm_head`: `+3.93%` `FAST`+DFlash-2 decode, `+4.5%` BF16 / `+5.8%` NVFP4 4-lane `FAST`, `0` extra VRAM, `0` token drift), fused BF16 draft logits into exact Top-16 (`-87%` Top-K latency), pipelined `EXACT` wide MLP/projection prefill with a 512-token default chunk (`+31.6%` `EXACT` 2K prefill, `442 → 582 tok/s`), and streaming `--dump-dflash-features` `BAREDF2` v1 teacher-tap capture (`~924 tok/s`). `v0.12.0` adds `.bssd` v2 incremental NVMe checkpoints (64-token pages, CRC-32C `pins.log`, and tiered `bitwise_continuation` / `kv_restore` / `context_only` guarantees across Qwen4, Muse Glimmer, Qwen3.5, Qwen3-MoE and Inkling-2; Muse Glimmer post-turn prompt-boundary spills so reasoning-stripped clients keep SSD hits across restarts; authenticated `/v1/bare/checkpoints*` HTTP routes, `bare chat` slash commands, `bare run --save-checkpoint`/`--restore-checkpoint`, `bare cache` v2 admin commands, and `scripts/bare_checkpoint.py`), `bare xray` live token-source inspection, OpenAI `/v1/responses` API support, `bare monitor` model switching, and Muse Glimmer fused prefill+decode with 2 default lanes. `v0.13.0` adds CUDA VMM demand-paged KV slabs (2 MiB physical granules, fixed virtual addresses for CUDA Graph stability, per-granule `MemoryGuard` budgets, and opt-in `--vmm-shrink` / `BARE_VMM_SHRINK=1` release-on-reset across Qwen4, Muse Glimmer BF16, Qwen3-MoE, and Inkling-2; side-by-side GB10 `:8080` Qwen4 262K + `:8082` Muse 2-lane 65K saves `+6.91 GiB` idle and `+6.38 GiB` after 1 turn, 98.4% less KV RAM with bit-identical `EXACT` parity; full `bare_vmm_*` Prometheus metrics and `bare inspect` `VMM KV` reporting). `v0.14.0` adds native `sm_121a` support for `NemoChonk-Nano-95B-A7B-Preview` (Mistral 5 Nano: 3-stream Wide Residual, 32× Gated DeltaProduct, 8× DSA FP8 KV + Lightning Indexer, 28× MXFP4 Shortcut-MoE, Tekken v15 with `[THINK]`/`[TOOL_CALLS]`/`[ARGS]`, `min_p`, VMM demand-paged KV slabs, `.bssd` v2 incremental checkpoints, and built-in lossless MTP-3 with a GPU-quantized Q4 full-262K draft head; on GB10: 17.2–19.8 s windowed cold load, 24.4 tok/s plain, 37.4–61.5 tok/s bit-exact MTP-3, 36–56 MiB VMM KV, and 0.0052 top-1 logit parity with the PyTorch 95B oracle; see [docs/NEMOCHONK.md](docs/NEMOCHONK.md)). Speculative decoding is checked token by token, so the output is the same as without it. Per-prompt tables: [Qwen4](benchmarks/v0.9.5-qwen4/README.md) and [Muse Glimmer](benchmarks/v0.10.0-muse-glimmer/README.md).
- **Small and simple.** One ~27.1 MB binary (8.7 MB tarball), installed with one command. Keep it running in the background with `bare service`.
- **Fits your tools.** OpenAI (`/v1/chat/completions`, `/v1/responses`) and Anthropic APIs, so Claude Code and Hermes run on it fully local, plus hot-swappable LoRA adapters, 262K context and durable `.bssd` v2 NVMe [checkpoints](docs/CHECKPOINTS.md) and [VMM KV slabs](docs/VMM_KV_SLABS.md), including [NemoChonk-Nano-95B-A7B-Preview](docs/NEMOCHONK.md).

> **License change in v0.10.1** — BARE is now source-available for noncommercial
> use. Selling BARE or a fork, even under another name, requires prior written
> permission from The Full Context. [Read the terms](LICENSE) before installing.

## Quickstart

```bash
# 1. Install the prebuilt GB10 binary (SHA-256 verified)
curl -fsSL https://raw.githubusercontent.com/thefullctx/bare-engine/master/install.sh | bash
export PATH="$HOME/.local/bin:$PATH"

# 2. Start the server: OpenAI + Anthropic APIs on http://127.0.0.1:8080
bare serve RadixArk/Qwen4-35B-A3B-NVFP4 --fp8-dense --spec

# 3. In another terminal, chat with it
bare chat
```

<p align="center">
  <img src="assets/readme/bare-chat.gif" alt="bare chat writing a Rust Stack at 180 tokens per second, then rewriting it at 200.6 tokens per second" width="780">
  <br>
  <sub>Real, unedited recording: <code>bare chat</code> against the server above. It writes a generic <code>Stack&lt;T&gt;</code> with tests at 180 tok/s, then renames it at 200.6 tok/s with 99.3% draft acceptance.</sub>
</p>

The first `bare serve` downloads the model from Hugging Face. For other models, the background service and every flag, see [Supported models](#supported-models--weight-formats), [Background server](#background-server) and the [CLI reference](#complete-cli--configuration-reference).

### Use it from your code

The model name is the one you passed to `bare serve`; `curl http://127.0.0.1:8080/v1/models` lists it along with any LoRA adapters.

```python
# pip install openai
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="bare-local")
stream = client.chat.completions.create(
    model="RadixArk/Qwen4-35B-A3B-NVFP4",
    messages=[{"role": "user", "content": "Say hello in five words."}],
    stream=True,
)
for chunk in stream:
    print(chunk.choices[0].delta.content or "", end="", flush=True)
```

```bash
# Anthropic Messages API
curl http://127.0.0.1:8080/v1/messages \
  -H "Content-Type: application/json" \
  -H "anthropic-version: 2023-06-01" \
  -d '{"model": "RadixArk/Qwen4-35B-A3B-NVFP4", "max_tokens": 256,
       "messages": [{"role": "user", "content": "Say hello in five words."}]}'
```

### Run Claude Code on your Spark

BARE speaks the Anthropic Messages API, so Claude Code can use it as its backend, tool calls included:

```bash
ANTHROPIC_BASE_URL=http://127.0.0.1:8080 \
ANTHROPIC_API_KEY=bare-local \
CLAUDE_CODE_MAX_CONTEXT_TOKENS=262144 \
claude --model RadixArk/Qwen4-35B-A3B-NVFP4
```

`CLAUDE_CODE_MAX_CONTEXT_TOKENS` tells Claude Code the context window BARE serves (262,144 tokens), because it doesn't know the model name. To use a LoRA adapter, pass its name from `/v1/models` as the model. Tested with Claude Code 2.1.346.

---

## Supported Models & Weight Formats

- **Checkpoint format** — Standard Hugging Face `.safetensors` repositories or local directories with `config.json`, `hf_quant_config.json`, and `tokenizer.json` / `tiktoken.model`. Qwen3.5 text uses the quantization config in `config.json` and requires `chat_template.jinja`. BARE streams or memory-maps weights directly from disk and can download them from Hugging Face. Compatible vLLM and SGLang setups can use the same checkpoints with zero weight conversion.
- **Supported precisions** — Blackwell `NVFP4` (`e2m1` with `ue4m3` block scales), `MXFP8` (`e4m3` with `ue8m0` block scales), `FP8` (`e4m3`), and `BF16`. The available paths depend on the architecture and checkpoint layout.

| Architecture (`model_type`) | Reference Checkpoint & Fine-Tunes | Weights & Quantization | Speculative Decoding | Recipe Guide |
| :--- | :--- | :--- | :--- | :--- |
| **`qwen4_moe`** | `RadixArk/Qwen4-35B-A3B-NVFP4` *(+ `dealignai/Qwen4-35B-A3B-UNCENSORED-NVFP4`, `piconv/Qwen4-35B-A3B-NVFP4-DGX-Spark`; 30 Gated DeltaNet + 10 QSA Top-512 + PLE)* | NVFP4 group-16 experts (W4A4), FP8 PLE shards, BF16 or `--fp8-dense` trunk | Bundled `Dflash2/` (`--spec`) or `dflash2/` (`--drafter <dir>/dflash2`), 64K FP8 shortlist, Suffix Lookup, fused `Seq::Accept` | [recipes/qwen4-35b-a3b.md](recipes/qwen4-35b-a3b.md) |
| **`qwen4_moe`** | `AEON-7/AEON4-35B-A3B-LIBERATED-NVFP4` (text only, 128 GB profile) | NVFP4 group-16 experts, native per-channel FP8 projections, BF16 PLE shards | External Qwen4 DFlash2 (`--drafter <path>`) | [AEON4 recipe](recipes/qwen4-35b-a3b.md#aeon4-mixed-precision-checkpoint) |
| **`inkling2_loop`** | `thinkingmachines/Inkling-2-Mini` *(+ compatible fine-tunes, text + ViT vision)* | NVFP4 (L0–19) + MXFP8 (L20–23) MoE, BF16 or `--fp8-dense` trunk | `DFlash2` (`--drafter dflash2`, 128K NVFP4 shortlist), `DSpark` (`--drafter dspark`), Tree + Suffix Lookup | [recipes/inkling-2-mini.md](recipes/inkling-2-mini.md) |
| **`qwen3_moe`** | `nvidia/Qwen3-30B-A3B-NVFP4` *(+ compatible ModelOpt NVFP4 Qwen3-MoE checkpoints)* | ModelOpt NVFP4 linears & MoE, BF16 or `--fp8-dense` LM head | Plain greedy / sampled (no drafter required) | [recipes/qwen3-30b-a3b.md](recipes/qwen3-30b-a3b.md) |
| **`qwen3_5`** | `unsloth/Qwen3.8-27B-NVFP4` (dense hybrid text decoder) | Compressed-tensors NVFP4 + FP8, FP8 KV, FP32 recurrent state | Target-only greedy / sampled; single sequence | [recipes/qwen3.8-27b-nvfp4.md](recipes/qwen3.8-27b-nvfp4.md) |
| **`muse_glimmer`** | `meta-models/Muse-Glimmer-1.5-30B-NVFP4` (dense, text + lazy ViT-G/14 vision) | ModelOpt W4A16_NVFP4 attention, NVFP4 MLP, BF16 or opt-in `--nvfp4-kv`, MXFP8+NVFP4 vision, optional startup `--adapter` projection edit | DFlash-2 `M=16` EXACT / wide `M=64` (BF16) or `M=32` (NVFP4) FAST tree (`--drafter dflash2`, `--verify-width`), full 202K head (opt-in `--shortlist-len`), lookup, opt-in CPU co-drafter (`--codrafter`, `--workspace-index`, `--codrafter-calib`), lossless sampled spec; L1/`.bssd` cache, ATEM tools & guided JSON | [Muse Glimmer 1.5 recipe](recipes/muse-glimmer-1.5-30b-nvfp4.md) |
| **`nemochonk`** | `mistralai/NemoChonk-Nano-95B-A7B-Preview` (~95B total / ~7B active; 3-stream Wide Residual, 32× Gated DeltaProduct, 8× DSA sparse-MQA, 28× Shortcut-MoE) | MXFP4 routed experts, BF16 trunk by default; opt-in `--fp8-trunk` / experimental `--fp8-gdp` / `--fp8-lm-head` (default on in `--mode fast` with `--fp8-trunk`, else BF16; `--no-fp8-lm-head` forces BF16); FP8 DSA KV + FP8 indexer (target), BF16 KV + FP8 indexer (MTP); VMM demand-paged KV (`6,436 B/tok` with MTP) | Default 100% lossless `--mode exact` (`X-Bare-Execution` `reordered-ops=none`); MTP-3 Q4 full-262K head, optional native DFlash-2 (`--drafter dflash2 --drafter-dir`, `--draft-steps 7`), `--codrafter`; opt-in `--mode fast` (`reordered-ops=dsa-indexer-tc,mxfp8-w8a8-mma,mxfp4-w4a4-moe,dsa-mqa-fast`); `--batch-lanes 1..=4` with per-lane MTP; `--draft-temp-scale <0.05..=2.0>`; L1/`.bssd` v2 with Wave 4 prompt-boundary GDP rewind | [recipes/nemochonk-nano-95b.md](recipes/nemochonk-nano-95b.md) |

> GGUF (`llama.cpp`) and MLX (Apple Silicon) weight files are unsupported. BARE rejects unregistered Hugging Face `model_type` families such as `llama`, `gemma3`, `mistral`, and `deepseek` at startup. See [CONTRIBUTING.md](CONTRIBUTING.md) for wiring an architecture into `BareModelEngine`.

---

## Setup in detail

```bash
# 1. Install the prebuilt GB10 binary (SHA-256 verified)
curl -fsSL https://raw.githubusercontent.com/thefullctx/bare-engine/master/install.sh | bash
export PATH="$HOME/.local/bin:$PATH"

# 2. Check GB10 CUDA driver & unified memory budget
bare diag

# 3. Start the OpenAI + Anthropic HTTP/SSE server (port 8080)
bare serve <model_dir_or_hf_repo> --fp8-dense --ssd-cache-dir ~/.cache/bare/ssd

# 4. In another terminal, chat with the server
bare chat

# 5. Inspect or clear NVMe SSD prefix cache entries
bare cache status --dir ~/.cache/bare/ssd
bare cache clear  --dir ~/.cache/bare/ssd
```

To load a model directly for an interactive session, run `bare chat <model_dir_or_hf_repo> --fp8-dense`. A standalone session reuses the model's live KV cache as the conversation grows.

HTTP mode connects to `http://127.0.0.1:8080` by default. For a different server, use `--url http://host:port/v1` or set `BARE_CHAT_URL`. Set `BARE_API_KEY` or pass `--api-key` for an authenticated server. The client discovers the model at startup. Use `--model <id>` to override it.

Inside the REPL, enter `/help` for commands, `/clear` to restart the conversation, or `/exit` to quit. End a line with a backslash to continue the same prompt on the next line. Chat defaults to reasoning effort `none`, temperature `0`, top-p `1`, and at most `2048` completion tokens per turn. Run `bare chat --help` for flags.

See turnkey model playbooks in [recipes/qwen4-35b-a3b.md](recipes/qwen4-35b-a3b.md) (standalone repos: [`qwen4-35b-a3b-bare-dgx-spark`](https://github.com/thefullctx/qwen4-35b-a3b-bare-dgx-spark), [`qwen4-35b-a3b-uncensored-nvfp4-bare-dgx-spark`](https://github.com/thefullctx/qwen4-35b-a3b-uncensored-nvfp4-bare-dgx-spark)), [recipes/muse-glimmer-1.5-30b-nvfp4.md](recipes/muse-glimmer-1.5-30b-nvfp4.md) (standalone repo: [`muse-glimmer-1.5-30b-bare-dgx-spark`](https://github.com/thefullctx/muse-glimmer-1.5-30b-bare-dgx-spark)), [recipes/inkling-2-mini.md](recipes/inkling-2-mini.md) (standalone repo: [`inkling-2-mini-bare-dgx-spark`](https://github.com/thefullctx/inkling-2-mini-bare-dgx-spark)), [recipes/qwen3-30b-a3b.md](recipes/qwen3-30b-a3b.md), and [recipes/nemochonk-nano-95b.md](recipes/nemochonk-nano-95b.md) (standalone repo: [`nemochonk-nano-95b-bare-dgx-spark`](https://github.com/thefullctx/nemochonk-nano-95b-bare-dgx-spark)).

---

## Core Engine Capabilities

- **Native Blackwell `sm_121a` Kernels:** Block-scaled `mma.sync.aligned.block_scale` (`m16n8k64` NVFP4 with `fouroversix_mae` activation quantization & `m16n8k32` MXFP8), double-buffered `cp.async` Split-K FlashDecoding v2, streaming `__ldcs` grouped MoE, and GB10 L1-preserving shared-memory carveouts.
- **Native Multi-LoRA on Frozen 4-Bit Checkpoints:** Direct Hugging Face PEFT, Unsloth `rsLoRA`, and Tinker `.safetensors` loading (`--lora [name=]path_or_hf_repo`, dense trunk + full 128/256-expert routed MoE LoRAs), `< 3 µs` per-request `"model"` hot-swapping with **zero CUDA-graph recaptures**, optional `--lora-merge` zero-overhead folding, per-adapter L1 + `.bssd` NVMe cache isolation, and heterogeneous multi-lane Multi-LoRA batching (`0 ULP`).
- **Lossless Speculative Decoding:** Position-pointer CUDA-graphed `DFlash2` and `DSpark` drafters, depth-1 runner-up token-tree verification, zero-VRAM 10-gram verbatim suffix lookup, fused on-device `verify_accept_commit` graphs, and exact speculative rejection sampling (`temperature > 0`) — 100% lossless (`0` token drift) across both base models and active LoRA adapters.
- **Tiered Memory & 262K Paged KV Pool:** Anti-Zombie `MemoryGuard` (auto-sizing for 64 GB and 128 GB systems), paged KV storage (up to 16 Qwen4 lanes or 8 Inkling lanes, subject to memory), multi-slot L1 GPU LRU prefix cache, message-boundary & disconnect checkpoints, and zero-copy `O_DIRECT` NVMe SSD spill/restore (`DEVICEMAP` unified memory, 0 differing bytes).
- **Agentic HTTP/SSE Server:** OpenAI (`/v1/chat/completions`, stateless `/v1/responses`, `/v1/completions`, `n = 1..=8`, `response_format` JSON Schema with GPU `argmax` fast-path, `tool_calls`, vision) + native Anthropic (`/v1/messages`, `/v1/messages/count_tokens`), stateless tool-refusal loop guard, HTTP `429` queue backpressure, and Prometheus `/metrics`.

---

## Benchmarks

<p align="center">
  <img src="benchmarks/bare-qwen4-decode-benchmark.png" alt="BARE v0.9 Qwen4-35B-A3B decode benchmark: 224.5 tok/s copy/edit, 141.4 JSON schema, 138.1 code, 103.8 reasoning, 78.0 prose, 53.1 without a drafter" width="49%">
  <img src="benchmarks/bare-qwen4-prefill-benchmark.png" alt="BARE v0.9 Qwen4-35B-A3B prefill benchmark: 3,115 tok/s at 2K, 2,987 at 8K, 2,837 at 32K, 2,540 at 128K" width="49%">
</p>

<sub>Qwen4-35B-A3B charts above were measured on v0.9.1 on one DGX Spark, median of 3 runs. The prompts, raw reports and the script are in [benchmarks/v0.9-qwen4](benchmarks/v0.9-qwen4/README.md). Earlier Inkling-2-Mini charts (v0.7) and the version history are in [benchmarks/README.md](benchmarks/README.md). The same decode suite re-measured on `v0.9.5` (code 111.6, guided JSON 107.6, reasoning 164.8, prose 73.0 tok/s) is in [benchmarks/v0.9.5-qwen4](benchmarks/v0.9.5-qwen4/README.md).</sub>

<p align="center">
  <img src="benchmarks/bare-v0.10.0-muse-glimmer-benchmark.png" alt="BARE v0.10.0 Muse Glimmer 1.5 30B NVFP4 peak benchmark: 272.0 tok/s decode (copy/edit), 91.2 tok/s code (agentic Rust debug), 71.3 tok/s prose, 2,839 tok/s 2K cold prefill" width="78%">
</p>

<sub>Peak measured `FAST` throughput on `v0.10.0` (one DGX Spark, GB10, `sm_121a`, default co-drafter off, 0 token drift across `M=1..64`; cold prefill unchanged from `v0.9.4`). Full `v0.10.0` breakdown including `flash_tree`, wide-tree `M=64`/`M=32` tables, held-out quality, and parallel suffix index: [benchmarks/v0.10.0-muse-glimmer](benchmarks/v0.10.0-muse-glimmer/README.md). Earlier suites, reference JSON, and recipe: [v0.9.5](benchmarks/v0.9.5-muse-glimmer/README.md), [v0.9.3](benchmarks/v0.9.3-muse-glimmer/README.md), [muse-glimmer-1.5-30b-nvfp4.json](benchmarks/reference/muse-glimmer-1.5-30b-nvfp4.json), and [recipes/muse-glimmer-1.5-30b-nvfp4.md](recipes/muse-glimmer-1.5-30b-nvfp4.md).</sub>

---

## Complete CLI & Configuration Reference

### Commands

| Command | Purpose |
| :--- | :--- |
| `bare diag` | Probe GB10 CUDA driver, unified memory headroom, and 64/128 GB `MemoryGuard` profile |
| `bare inspect <model>` | Zero-copy `mmap` validation of checkpoint safetensors, quantization config, tokenizer, and `--lora` headers |
| `bare run <model>` | Single-prompt CLI generation (chat or `--raw`, text or `--image`) |
| `bare bench [<model>]` | Benchmark a running HTTP server or a locally loaded model |
| `bare serve <model>` | Run the OpenAI- and Anthropic-compatible HTTP/SSE server |
| `bare service [start\|stop\|restart\|logs]` | Run `bare serve` in the background as a systemd user service and check on it |
| `bare monitor [--url <url>]` | Open the live serving dashboard for throughput, unified memory, and recent request stats |
| `bare xray [--url <url>]` | Watch speculative decoding live: every token coloured by its origin, whichever client asked |
| `bare chat` | Start an interactive chat with a running HTTP server |
| `bare chat <model>` | Run an interactive chat with a locally loaded model |
| `bare theme [dark\|light]` | Show or save the terminal theme used by `chat`, `monitor`, `xray`, `bench`, and `serve` |
| `bare cache <status\|clear\|prune\|checkpoints\|verify\|unpin\|gc\|prune-legacy>` | Validate, inspect, clear or fingerprint-prune legacy `.bssd` files, and list, verify, unpin, gc or prune-legacy `.bssd` v2 checkpoints |

See [docs/CHECKPOINTS.md](docs/CHECKPOINTS.md) for `.bssd` v2 incremental checkpoints: the
guarantee tiers, the `/v1/bare/checkpoints*` HTTP admin routes, and the `bare chat` slash
commands (`/save`, `/load`, `/checkpoints`, `/verify`, `/unpin`).

Once `bare serve` is listening in an interactive terminal, press `m` to
switch between the serving screen and the full monitor. The monitor uses
the server's live stats directly. `q` or Esc returns to the serving screen;
Ctrl+C stops the server from either view.

You can also run `bare monitor` in a second terminal. It polls
`http://127.0.0.1:8080` once a second by default (automatically discovering
other running local `bare serve` instances on ports `8080–8089`) and uses
`BARE_API_KEY` if set. Press `←`/`→` or `m` to cycle between served models,
`1`–`9` to jump directly, and `r` to rescan local ports. Live output tok/s is
the total across concurrent requests. Unified memory is
system-wide; prefill speed appears when prompt chunks finish. Recent requests
shows stats only, with up to 32 entries held in server memory, each with a
tok/s bar against the fastest. Press `t` to switch between the dark and light
theme (saved for next time) and `q` to detach.
The GPU Power tile shows the serving host's NVIDIA GPU draw in watts and a
short history. It shows `—` if the driver doesn't report a fresh reading.
Use the arrow keys to browse older rows and `Tab` for extra columns in narrow
terminals. Recent request decode speed is shown when a request has a single
measured decode rate; the headline always aggregates concurrent output.

#### Speculative-decoding X-ray

`bare xray` shows where each token of a running reply comes from, for any client of
`bare serve`: white text is the target model's own, cyan was proposed by DFlash-2 or
DSpark, green was copied from earlier text (lookup), and violet comes from MTP or
SoloSpec. The dim words after the cursor are the draft that waits for the target's
verdict. The strip below shows the last round with the proposal that the target
overrode, decode speed, tokens per pass, GPU power, and each source's share.

It finds servers on ports `8080–8089` and follows the one that starts to generate.
`←`/`→`, `m`, or `1`–`9` stay on one server and `a` follows all again; `l` switches
between concurrent replies, `h` hides thinking, and `r` replays the last reply round
by round in slow motion (`Space` pauses, `←`/`→` step, `-`/`+` change the speed).
Pass `--url` to watch one server only, and `--api-key` or `BARE_API_KEY` if it needs a key.

The data comes from `GET /xray/v1/stream`, a server-sent event stream with the prompt's
progress, each draft, and each round. It is read from what the engine already holds on
the CPU, never changes a token, and is off while nobody watches. A server takes up to
eight watchers. Anyone who can read the stream sees the text of all replies, so it needs
the API key when one is set.

#### Background server

`bare serve` stops when you close its terminal. To keep it running, set it up
as a systemd user service (for example `~/.config/systemd/user/bare-qwen4.service`
with `ExecStart=… bare serve <model> …` and `Restart=always`), then manage it
with `bare service`:

| Command | What it does |
| :--- | :--- |
| `bare service` | Shows all configured `bare*.service` units (and any answering local servers on `8080–8089`), their uptime, endpoints, models, and boot state |
| `bare service start` | Starts it and waits, with the current loading step, until it answers |
| `bare service stop` | Stops it; requests in flight are dropped |
| `bare service restart` | Restarts it, for example after installing a new `bare` |
| `bare service logs [-f] [-n N]` | Shows the server log; `-f` keeps following it until Ctrl+C |

When `--unit` and `BARE_SERVICE` are omitted, `bare service` (and `bare service status`)
lists every loaded `bare*.service` unit plus any hand-started local `bare serve` answering
on ports `8080–8089`. `start`, `stop`, `restart`, and `logs` always act on one unit: pass
`--unit <name>` or set `BARE_SERVICE` when more than one exists. `bare service start` refuses
to start while something else (such as a `bare serve` started by hand) already answers on
the same port.

#### Terminal theme

`bare chat`, `bare monitor`, `bare xray`, `bare bench`, and `bare serve` paint the terminal in
the BARE dark theme by default; a light theme is also available. Choose one with
`bare theme light` (or `/theme light` in chat, or `t` in monitor and xray). The choice is
saved in `~/.config/bare/settings` (or `$XDG_CONFIG_HOME/bare/settings`) and
remembered between runs. For a single run, pass `--theme <dark|light>` or set
`BARE_THEME`; the flag wins over the variable, which wins over the saved choice.
`NO_COLOR` or `--no-color` turns colour off, and output piped to a file is plain
text. Terminals without 24-bit colour get the nearest 256-colour match.

In `bare chat`, the start screen slides away into a compact header with your
first message. Type in the shaded input row: Enter sends, end a line with `\`
or press Alt+Enter for a new line, ↑/↓ recall earlier messages, and Ctrl+C
clears the row (or exits when it is empty).

#### Benchmark & Energy Methodology

`bare bench` reports what the server actually measured, not figures reconstructed from
client-side wall-clock time. Without `--url` or `BARE_CHAT_URL`, it discovers all running
local `bare serve` instances on ports `8080–8089` and benchmarks them sequentially (pass
`--url` or `--model` to target a single server):

- **Context reporting.** Every `tok/s` row states the exact window it measured as
  `ctx start → end`, taken from the wire `usage` (`prompt_tokens → prompt_tokens +
  completion_tokens`). `--ctx` sweeps calibrate each prompt to the exact requested token
  target and report the median of the requested number of iterations.
- **`GPU tok/J (NVML)`.** Time-integrated energy efficiency. NVML samples GPU energy at the
  first decoded token and again at finish; the server integrates the difference
  `(E₁ − E₀)` strictly over the decode interval `[t_first_token, t_finish]` and divides the
  decoded tokens (`completion_tokens − 1`) by the accumulated GPU Joules. Per-workload
  energy (Code vs. Prose) is aggregated independently, so one workload never inherits
  another's power sample. JSON exports include the integrated
  `decode_gpu_joules` / `decode_gpu_watts` / `gpu_tok_per_j` and the normalized
  `gpu_energy_method: "time_integrated"`.
- **`GPU tok/J (snapshot)`.** Fallback for older servers that omit the integrated fields.
  It divides decode throughput by a single 1 Hz `GET /telemetry/v1` `gpu_power_mw` sample;
  it is a diagnostic estimate and is labelled `snapshot` so it is never confused with
  time-integrated energy (`gpu_energy_method: "snapshot"`).
- **Scope disclosure.** On NVIDIA GB10 (DGX Spark), NVML measures **GPU core power only**.
  ARM CPU cores, LPDDR5X unified memory, NVMe storage, and PSU conversion losses are
  excluded. JSON exports state this as `gpu_power_source: "NVML"` and
  `gpu_power_scope: "gpu_only"`.

### `bare serve` / `bare run` / `bare bench` Flags

| Flag | Default | Applies To | Description |
| :--- | :---: | :---: | :--- |
| `--host <ip>` | `BARE_HOST`, else `127.0.0.1` | `serve` | Bind address. Loopback by default; a non-loopback host without an API key prints a startup warning |
| `--port <port>` | `8080` | `serve` | TCP port for HTTP server |
| `--api-key <key>` | `BARE_API_KEY` | `serve` | Require `Authorization: Bearer <key>` or `x-api-key: <key>` on `/v1/*`, `/metrics`, `/telemetry/v1`, and `/xray/v1/stream` (`/health` stays open) |
| `--cors-origin <origin>` | `BARE_CORS_ORIGIN`, else off | `serve` | Send CORS headers for this origin (`'*'` or e.g. `http://localhost:3000`); off: no CORS headers and `OPTIONS` returns `405` |
| `--default-temperature <0..=2>` | `BARE_DEFAULT_TEMPERATURE`, else unset | `serve` | Server-side `temperature` for requests that omit it (built-in: `0.0` OpenAI, `1.0` Anthropic). `/v1/messages` caps a default above `1.0` at `1.0`; explicit client values always win |
| `--default-top-p <0..=1>` | `BARE_DEFAULT_TOP_P`, else unset | `serve` | Server-side `top_p` for requests that omit it (built-in `1.0`) |
| `--default-top-k <N\|-1>` | `BARE_DEFAULT_TOP_K`, else unset | `serve` | Server-side `top_k` for requests that omit it (`0` or `-1` disables; built-in off). A client `top_k: 0` or `-1` still disables it |
| `--default-min-p <0..=1>` | `BARE_DEFAULT_MIN_P`, else unset | `serve` | Server-side `min_p` for requests that omit it (built-in `0.0`) |
| `--default-presence-penalty <-2..=2>` | `BARE_DEFAULT_PRESENCE_PENALTY`, else unset | `serve` | Server-side `presence_penalty` for requests that omit it (built-in `0.0`) |
| `--default-repetition-penalty <(0,4]>` | `BARE_DEFAULT_REPETITION_PENALTY`, else unset | `serve` | Server-side `repetition_penalty` for requests that omit it (built-in `1.0`). Configured defaults appear as `default_sampling` on `GET /v1/models`; invalid values fail at startup before loading weights |
| `--max-queue <N>` | `32` | `serve` | Max queued HTTP requests before returning `429 Too Many Requests` |
| `--max-connections <N>` | `256` | `serve` | Max live HTTP connections. At capacity, the server returns `503 Service Unavailable` where possible. |
| `--max-connections-per-ip <N>` | `32` | `serve` | Max live HTTP connections per non-loopback peer IP. At capacity, the server returns `503 Service Unavailable` where possible. |
| `--first-byte-timeout-ms <MS>` | `5000` | `serve` | Time to receive the first request byte. The full request line and headers have a 30-second deadline. |
| `--body-grace-ms <MS>` | `10000` | `serve` | Fixed time added to the body transfer budget. |
| `--body-min-bytes-per-sec <N>` | `262144` | `serve` | Body size divided by this rate, plus the grace period, sets the total body deadline. |
| `--prefix-cache-ram-percent <0..=95>` | `95` | `serve` (paged Qwen4) | RAM prefix-cache ceiling as a percent of available memory after model and lane loading, subject to the OS reserve. `0` disables RAM snapshots. |
| `--lora <[name=]path_or_hf_repo>` | off | Qwen4, Inkling | Load one or more PEFT / Unsloth / Tinker LoRA adapters (repeatable; auto-downloads HF repos into `~/.cache/bare/loras/`) |
| `--default-lora <name>` | off (`serve`), 1st (`run`/`bench`/`chat`) | Qwen4, Inkling | Route requests naming the base model ID to `<name>` (`"base"` or `<base_id>:base` still routes to unadapted base unless `--lora-merge`) |
| `--lora-scale <f32>` | `1.0` | Qwen4, Inkling | Global multiplier applied on top of each adapter's `lora_alpha / r` (or `lora_alpha / sqrt(r)` for `use_rslora`) |
| `--lora-merge` | off | Qwen4, Inkling | Fold a single dense-trunk `--lora` directly into weights at load (`0 µs` runtime overhead; disables unadapted `base` route) |
| `--adapter <path>` | off | Muse Glimmer | Load one startup projection-edit `.safetensors` file (fused into post-norm, isolated by `.bssd` cache identity; incompatible with `--lora*`) |
| `--drafter <dflash2\|dspark\|solospec[:dir]\|mtp\|none\|path>` | off (`mtp` on NemoChonk) | Inkling, Qwen4, Qwen3.5, Muse Glimmer, NemoChonk | Enable speculative decoding with `DFlash2` (HF, local dir, or auto-discovered assistant) or bundled `DSpark`. Qwen3.5: `solospec[:dir]`. NemoChonk: `mtp\|dflash2\|none` (default `mtp`; `--drafter-dir <path>` supplies the `dflash2` checkpoint and replaces MTP) |
| `--spec` | off | Qwen4, Inkling | Enable bundled `Dflash2/` (Qwen4) or bundled `DSpark` (Inkling) |
| `--draft-steps <auto\|1..=7>` | `auto` | Qwen4, Inkling, Muse Glimmer | Adaptive draft length controller (`auto`) or fixed draft length `K` (Muse Glimmer: `1..=15`) |
| `--draft-temp-scale <0.05..=2.0>` | `0.85` (unseeded sampled) / `1.0` (seeded) | `run`, `bench`, `serve`, `chat` | Scales the speculative draft proposal temperature before rejection sampling (`BARE_DRAFT_TEMP_SCALE`); target verification still uses the request temperature |
| `--shortlist-len <N>` / `--no-shortlist` | `65536` (Qwen4) / `131072` (Inkling) / full `202048` head (Muse Glimmer) | Qwen4, Inkling, Muse Glimmer, NemoChonk | Lossless `DFlash2` draft-head vocabulary shortlist cap (opt-in on Muse Glimmer), or disable shortlist. NemoChonk supports `--shortlist-len` for its DFlash-2 drafter |
| `--mode <exact\|fast>` | `exact` | Qwen4, Muse Glimmer, NemoChonk | `EXACT` (default): bit-identical output; `FAST`: opt-in deterministic reordered kernels and native `sm_121a` `W8A8`/`W4A4` activation quantization (`FP32` accumulation) |
| `--nvfp4-kv` | off | Muse Glimmer | Opt-in NVFP4 global KV history (`-299 MiB` at 32K; not lossless vs BF16 KV reference pins) |
| `--verify-width <16\|32\|48\|64>` | `auto` (`64` BF16 / `32` NVFP4) | Muse Glimmer | Override `FAST` DFlash-2 verification tile width (`BARE_MUSE_VERIFY_WIDTH`); `EXACT` stays at `16` |
| `--codrafter` / `--no-codrafter` | off | Muse Glimmer, NemoChonk | Opt in to the Grace-CPU co-drafter (`--codrafter` applies to both; `--no-codrafter` is Muse Glimmer only, ignores `BARE_WORKSPACE_INDEX`, and rejects sibling co-drafter flags) |
| `--codrafter-calib` | off | Muse Glimmer | Enable session calibrator for the opt-in co-drafter (also turns on `--codrafter`) |
| `--workspace-index <path[,path]>` | `BARE_WORKSPACE_INDEX` | Muse Glimmer | Index local source files with the parallel suffix index for the opt-in co-drafter (repeatable; turns on `--codrafter`) |
| `--fp8-dense` | off | Qwen4, Inkling, Qwen3-MoE | Quantize dense trunk projections & LM head to E4M3 FP8 at load |
| `--fp8-trunk` / `--fp8-gdp` / `--fp8-lm-head` / `--no-fp8-lm-head` | off | NemoChonk | Opt-in FP8 trunk projections, experimental FP8 GDP projections, and FP8 LM head (default on in `--mode fast` with `--fp8-trunk`, else BF16; `--no-fp8-lm-head` forces BF16). Embeddings, router gates, and norms stay BF16 |
| `--batch-lanes <N>` | `2` (Muse Glimmer) / `1` (others) | `serve` | Concurrent requests. Qwen4 supports 1–16 lanes, Inkling and Muse Glimmer 1–8, NemoChonk 1–4 (`--batch-lanes 1..=4`). Qwen4 shares immutable DFlash2 weights and reserves full BF16 KV capacity per lane; Muse Glimmer shares one weight pass across active lanes with isolated KV/assistant rings (`+~0.5 GiB`/lane at 16K BF16); `--batch-lanes 1` serves one Muse Glimmer request at a time. Inkling multi-lane prefills full prompts (`cached_tokens: 0`). NemoChonk runs per-lane MTP across `--batch-lanes 1..=4` (each lane owns its own MTP KV cache and position; only DFlash-2 still has a single drafter owner). |
| `--max-seq-len <N>` | `auto` | Both | Qwen4 defaults to 262,144 tokens. Request 524,288 or 1,048,576 with `--max-seq-len 512K` or `--max-seq-len 1M`. Model and memory limits apply. |
| `--prefix-slots <auto\|0..N>` | `auto` (`2` on 128G, `1` on 64G for cache-capable backends) | `serve` | Retained conversations, including the live one (`0` disables reuse). Qwen3.5: `auto` keeps up to four checkpoints, `N` is an explicit count, and `0` disables reuse. |
| `--ssd-cache-dir <path>` | `BARE_SSD_CACHE_DIR` | `serve` | Directory for zero-copy `O_DIRECT` NVMe SSD prefix cache tier |
| `--ssd-cache-gb <float>` | `32.0` | `serve` | Disk cap in GiB for LRU eviction in `--ssd-cache-dir` |
| `--prefill-chunk <1..=4096>` | `4096` (128G) / `2048` (64G) | `run`, `bench` | Max tokens per batched prefill chunk (`1024` when `--exact-prefill` is set) |
| `--exact-prefill` | off | Both | Use CUDA-core prefill instead of Tensor-Core MMA prefill |
| `--max-mem-gb <N>` | system RAM | All | Cap total unified memory budget in GiB (e.g. `64` to coexist with other workloads) |
| `--os-reserve-gb <N>` | `12` (128G) / `8` (64G) | All | Override OS unified-memory safety reserve |
| `--vmm-kv` / `--no-vmm-kv` / `--vmm-shrink` | auto | `serve`, `run`, `bench`, `chat`, `diag`, `inspect` | Force on/off demand-paged CUDA VMM KV slabs; `--vmm-shrink` shrinks slabs on reset. `BARE_DISABLE_VMM=1` disables VMM unless `--vmm-kv` is given ([details](docs/VMM_KV_SLABS.md)) |
| `--chat` / `--raw` | raw (`bench`), chat (`run`) | `bench`, `run` | Toggle chat template formatting on CLI prompts |
| `--reasoning-effort <level>` | `0.0` (`run`), `0.9` (`bench --chat`) | `run`, `bench --chat` | `none` (`0.0`), `minimal` (`0.1`), `low` (`0.2`), `medium` (`0.7`), `high` (`0.9`), `xhigh`/`max` (`0.99`), or `0.0..=0.99` |
| `--prompt-file <path>` | unset | `run`, local `bench` | Read prompt text from a UTF-8 file (cannot be combined with `--prompt`) |
| `--eval-nll` | off | local `bench` (NemoChonk) | Evaluate teacher-forced prefill NLL and greedy top-1 next-token accuracy on the prompt |

### Environment Variables

| Variable | Default | Description |
| :--- | :---: | :--- |
| `HF_TOKEN` | unset | Hugging Face token for gated/private model & LoRA auto-downloads |
| `BARE_HOST` | `127.0.0.1` | Default `bare serve` bind address when `--host` is omitted |
| `BARE_THEME` | saved, else `dark` | Terminal theme for this run (`dark` or `light`); see Terminal theme |
| `BARE_SERVICE` | `bare-qwen4.service` | systemd user unit managed by `bare service` |
| `BARE_API_KEY` | unset | Default bearer / `x-api-key` secret for `bare serve`, and the key used by `bare monitor`, `bare xray`, and `bare chat` |
| `BARE_CORS_ORIGIN` | unset | Default `--cors-origin`; unset sends no CORS headers |
| `BARE_DEFAULT_TEMPERATURE` | unset | Default `--default-temperature`; empty is unset |
| `BARE_DEFAULT_TOP_P` | unset | Default `--default-top-p`; empty is unset |
| `BARE_DEFAULT_TOP_K` | unset | Default `--default-top-k` (`-1` disables); empty is unset |
| `BARE_DEFAULT_MIN_P` | unset | Default `--default-min-p`; empty is unset |
| `BARE_DEFAULT_PRESENCE_PENALTY` | unset | Default `--default-presence-penalty`; empty is unset |
| `BARE_DEFAULT_REPETITION_PENALTY` | unset | Default `--default-repetition-penalty`; empty is unset |
| `BARE_SSD_CACHE_DIR` | unset | Default NVMe SSD prefix-cache directory |
| `BARE_SSD_CACHE_GB` | `32.0` | Default NVMe SSD cache capacity in GiB |
| `BARE_NO_LOOKUP` | `0` | Set `1` to disable CPU prompt/history suffix lookup |
| `BARE_NO_TREE` | `0` | Set `1` to force chain-only `DFlash2` verification |
| `BARE_HOST_ACCEPT` | `0` | Set `1` to use host-side draft walk instead of fused device `verify_accept_commit` |
| `BARE_BF16_MOE_PREFILL` | `0` | Set `1` to use BF16-dequantized MoE prefill instead of native `sm_121a` FP4/MXFP8 MMA |
| `BARE_QWEN4_EXP_PREFILL_ROWS` | `4096` | Cap Qwen4 CUDA prefill capacity at `512`, `1024`, `2048`, or `4096` rows. All lanes share the largest tier that fits the context and startup memory budget. |
| `BARE_QWEN4_EXP_LOG_PASSES` | `0` | Set `1` to log requested capacity, active capacity and actual pass widths for each Qwen4 CUDA prefill chunk. |
| `BARE_ATTN_V1` | `0` | Set `1` to use legacy Split-K verify attention kernel |
| `BARE_MUSE_VERIFY_WIDTH` | unset (`auto`) | Default Muse Glimmer `FAST` `--verify-width` (`16`, `32`, `48`, or `64`; `auto` chooses `64` BF16 / `32` NVFP4) |
| `BARE_WORKSPACE_INDEX` | unset | Default Muse Glimmer `--workspace-index` paths (comma-separated; enables the opt-in CPU co-drafter unless `--no-codrafter` is set) |

### Per-Request HTTP API Parameters

Parameters vary by backend. **Qwen3.5 supports tool calling and prefix reuse, but still rejects structured output**. It runs multiple sampled choices (`n > 1`, positive temperature, non-streaming) serially and resets the sequence before each choice. Its chat template accepts `none`, `low`, `medium`, `high`, and `xhigh` effort levels (or their numeric equivalents), rather than arbitrary numeric efforts.

Request options that BARE does not implement return `400 Bad Request` and are named in the error, instead of being ignored. This includes `top_k` on `/v1/messages`. Options set to `null`, OpenAI options set to their default, and client metadata such as `metadata`, `user`, `store`, `service_tier`, `cache_control`, `context_management` and `inference_geo` are still accepted on the APIs that define them.

| Parameter | Endpoints | Description |
| :--- | :--- | :--- |
| `model` | All generation routes | Base model ID, `<adapter>`, `<base_id>:<adapter>`, or `"base"` / `<base_id>:base` (switches LoRA per request in `< 3 µs` with HTTP `404` on unknown adapters) |
| `messages`, `system` | `/v1/chat/completions`, `/v1/messages` | Conversation turns (text, base64 images, tool calls, tool results, prior reasoning) |
| `input`, `instructions` | `/v1/responses` | `input` is a string or the full item history: messages (text, images), `reasoning`, `function_call` and `function_call_output`. `instructions` is a leading system message. The server stores nothing: `previous_response_id`, `conversation` and `background: true` return `400`, and responses report `store: false` |
| `stream` | All generation routes | `true` for Server-Sent Events (OpenAI chunks, Responses `response.created`..`response.completed`, or Anthropic `message_start`..`message_stop`) |
| `max_tokens` | All generation routes except `/v1/responses` | Maximum generated tokens. On OpenAI routes, omitting this field or passing `null` defaults to 512 for completions and 32,768 for chat unless chat supplies `max_completion_tokens`. Qwen3.5 defaults to 512, requires positive integers and accepts `max_completion_tokens` on both routes; if both names are present their values must agree. |
| `max_completion_tokens` | `/v1/chat/completions` | Positive integer limit on generated tokens, including reasoning. Takes precedence over `max_tokens`. `null` is treated as absent. These precedence and null rules exclude Qwen3.5. |
| `max_output_tokens` | `/v1/responses` | Positive integer limit on generated tokens, including reasoning. Omitted or `null`: 32,768 (512 on Qwen3.5). Hitting it gives `status: "incomplete"` |
| `temperature`, `top_p`, `seed` | All generation routes | Greedy (`temperature: 0`) or exact sampled decoding |
| `n` (`1..=8`) | `/v1/chat/completions`, `/v1/completions` | Multiple non-streaming sampled completions; parallelism and prompt reuse depend on the backend |
| `stop` / `stop_sequences` | All generation routes | Custom string stop sequences |
| `reasoning_effort` | `/v1/chat/completions`, `/v1/responses` (also as `reasoning.effort`) | Default `0.9`. `"none"` (`0.0`, skips thinking completely), `"minimal"` (`0.1`), `"low"` (`0.2`), `"medium"` (`0.7`), `"high"` (`0.9`), `"xhigh"`/`"max"` (`0.99`), or a number `0.0..=0.99`. String numbers like `"0.5"` are accepted alongside JSON numbers. NemoChonk: `"high"` and `0.9` map to High; `"xhigh"`/`"max"` and numbers above `0.92` map to Max |
| `thinking` | `/v1/messages`, `/v1/messages/count_tokens` | `disabled`, `adaptive`, or `enabled` with a positive `budget_tokens`. On Qwen3.5, enabled budgets select a template effort: low through 2,048, medium through 8,192, then high. Adaptive selects medium. These tiers do not impose a separate reasoning-token limit. |
| `response_format` | `/v1/chat/completions` | `{"type": "text"}`, `{"type": "json_object"}`, or strict `{"type": "json_schema", ...}` |
| `text.format` | `/v1/responses` | Same formats, with `name`, `schema` and `strict` directly under `text.format`. Cannot be combined with stop sequences or active tools |
| `tools`, `tool_choice` | `/v1/chat/completions`, `/v1/responses`, `/v1/messages` | Function/tool definitions (`auto`, `none`, `required` / Anthropic `any`, or specific tool). `/v1/responses` takes flat function tools; hosted tools such as `web_search_preview` return `400`. Qwen3-MoE rejects `tools` / non-`none` `tool_choice`. NemoChonk cannot force a call: `required` / `any` return `400` |
| `refusal_guard` | `/v1/chat/completions`, `/v1/responses`, `/v1/messages` | Default `true` (3× nudge / 8× stop on repeated identical tool-permission denials); `false` disables |

---

## HTTP Endpoints & Client Examples

| Method & Path | Description |
| :--- | :--- |
| `POST /v1/chat/completions` | OpenAI Chat Completions (streaming SSE, tools, `response_format`, vision, `cached_tokens`) |
| `POST /v1/responses` | OpenAI Responses API, stateless (typed SSE events, reasoning items, function tools, `text.format`, vision, `cached_tokens`) |
| `POST /v1/completions` | OpenAI Text Completions |
| `POST /v1/messages` | Anthropic Messages API (Claude Code compatible) |
| `POST /v1/messages/count_tokens` | Anthropic prompt token counter |
| `GET /v1/models` | Active base model + all loaded LoRA adapter IDs |
| `GET /health` | Readiness probe (`200 OK`, never requires a key) |
| `GET /metrics` | Prometheus text metrics (requires the API key when one is set) |
| `GET /telemetry/v1` | Live serving snapshot and recent request stats for `bare monitor` (requires the API key when one is set) |
| `GET /xray/v1/stream` | Server-sent events with the origin of every token for `bare xray` (requires the API key when one is set) |

`bare serve` binds `127.0.0.1` by default. To expose it on a LAN, set a key and a host together, e.g. `BARE_API_KEY=$(openssl rand -hex 32) bare serve <model> --host 0.0.0.0`. Requests are bounded: request line ≤ 8 KiB, ≤ 64 headers / 64 KiB, body ≤ 64 MiB (`413` above that); Bodies may use `Content-Length` or `Transfer-Encoding: chunked`, under the same limit. Other transfer codings return `501`, and sending both headers returns `400`.

```bash
# Connect Claude Code directly to local BARE (base model or any loaded --lora name)
ANTHROPIC_BASE_URL=http://127.0.0.1:8080 \
ANTHROPIC_API_KEY=bare-local \
CLAUDE_CODE_MAX_CONTEXT_TOKENS=262144 \
claude --model <served-model-or-lora-id>
```

---

## Build from Source

```bash
export PATH="$HOME/.cargo/bin:/usr/local/cuda/bin:$PATH"
cargo test --workspace
cargo build --release --locked
```

Kernels are compiled only for `sm_121a` (CUDA 12.9+, 13.0 recommended; 12.8 has no `sm_121`); the build fails loudly on toolkits without it. On a machine without the NVIDIA driver (CI), set `BARE_CUDA_STUBS=1` to link against the toolkit's `libcuda.so` stub. See [CONTRIBUTING.md](CONTRIBUTING.md) for adding recipes ([template](recipes/TEMPLATE.md)) or new architectures. Coding agents: start with [llms.txt](llms.txt) and the [agent guide](docs/agent/architecture.md).

Benchmark harness and historical progression (`v0.1` → `v0.14.0`): [benchmarks/README.md](benchmarks/README.md) and [benchmarks/v0.1-dgx-spark.md](benchmarks/v0.1-dgx-spark.md).

## License
The [BARE Community License 1.0](LICENSE) incorporates
[PolyForm Noncommercial 1.0.0](https://polyformproject.org/licenses/noncommercial/1.0.0)
and adds a restriction on sales. You can use, modify, fork and share BARE
for noncommercial purposes under these terms. Include the complete license
and notices when sharing copies. Paid distribution of BARE or a fork,
including renamed versions and hardware bundles, requires prior written
permission from The Full Context. Commercial use, including ordinary internal
business use, generally requires a separate license.

Versions through v0.10.0 remain available under [Apache 2.0](LICENSE-APACHE).
See [NOTICE](NOTICE), [third-party notices](THIRD_PARTY_NOTICES.md) and
[security guidance](SECURITY.md). Model weights have their own licenses.
