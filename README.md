<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/bare-wordmark-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/bare-wordmark.svg">
    <img src="assets/bare-wordmark.svg" alt="BARE" width="220">
  </picture>
</p>

# BARE — Blackwell Accelerated Runtime Engine

**A single ARM64 Rust + native Blackwell CUDA (`sm_121a`) inference engine built exclusively for NVIDIA GB10 (DGX Spark & ASUS Ascent GX10, 64 GB & 128 GB).**

Zero Python. Zero PyTorch. Zero cuBLAS/cuDNN. Zero Docker. One ~12 MB native binary with custom `sm_121a` Tensor-Core prefill, CUDA-graphed `DFlash2` / `DSpark` speculative decoding with lossless 64K/128K draft shortlists, native Multi-LoRA hot-swapping on frozen 4-bit `NVFP4`/`MXFP8` checkpoints (dense trunk + full routed MoE experts), a shared 262K paged KV pool, zero-copy `O_DIRECT` NVMe SSD prefix caching, and native OpenAI + Anthropic (`/v1/messages`) HTTP/SSE serving.

<p align="center">
  <img src="benchmarks/bare-qwen4-decode-benchmark.png" alt="BARE v0.6 Qwen4-35B-A3B Decode Benchmark" width="49%">
  <img src="benchmarks/bare-decode-benchmark.png" alt="BARE v0.6 Inkling-2-Mini Decode Benchmark" width="49%">
</p>
<p align="center">
  <img src="benchmarks/bare-qwen4-prefill-benchmark.png" alt="BARE v0.6 Qwen4-35B-A3B Prefill Benchmark" width="49%">
  <img src="benchmarks/bare-prefill-benchmark.png" alt="BARE v0.6 Inkling-2-Mini Prefill Benchmark" width="49%">
</p>

---

## Supported Models & Weight Formats

- **Checkpoint format** — Standard Hugging Face `.safetensors` repositories or local directories with `config.json`, `hf_quant_config.json`, and `tokenizer.json` / `tiktoken.model`. BARE streams or memory-maps weights directly from disk and can download them from Hugging Face. Compatible vLLM and SGLang setups can use the same checkpoints with zero weight conversion.
- **Supported precisions** — Blackwell `NVFP4` (`e2m1` with `ue4m3` block scales), `MXFP8` (`e4m3` with `ue8m0` block scales), `FP8` (`e4m3`), and `BF16`. The available paths depend on the architecture and checkpoint layout.

| Architecture (`model_type`) | Reference Checkpoint & Fine-Tunes | Weights & Quantization | Speculative Decoding | Recipe Guide |
| :--- | :--- | :--- | :--- | :--- |
| **`qwen4_moe`** | `RadixArk/Qwen4-35B-A3B-NVFP4` *(+ `piconv/Qwen4-35B-A3B-NVFP4-DGX-Spark`, 30 Gated DeltaNet + 10 QSA Top-512 + PLE)* | NVFP4 group-16 experts (W4A4), FP8 PLE shards, BF16 or `--fp8-dense` trunk | Bundled `Dflash2/` (`--spec`), 64K FP8 shortlist, Suffix Lookup, fused `Seq::Accept` | [recipes/qwen4-35b-a3b.md](recipes/qwen4-35b-a3b.md) |
| **`inkling2_loop`** | `thinkingmachines/Inkling-2-Mini` *(+ compatible fine-tunes, text + ViT vision)* | NVFP4 (L0–19) + MXFP8 (L20–23) MoE, BF16 or `--fp8-dense` trunk | `DFlash2` (`--drafter dflash2`, 128K NVFP4 shortlist), `DSpark` (`--drafter dspark`), Tree + Suffix Lookup | [recipes/inkling-2-mini.md](recipes/inkling-2-mini.md) |
| **`qwen3_moe`** | `nvidia/Qwen3-30B-A3B-NVFP4` *(+ compatible ModelOpt NVFP4 Qwen3-MoE checkpoints)* | ModelOpt NVFP4 linears & MoE, BF16 or `--fp8-dense` LM head | Plain greedy / sampled (no drafter required) | [recipes/qwen3-30b-a3b.md](recipes/qwen3-30b-a3b.md) |

> GGUF (`llama.cpp`) and MLX (Apple Silicon) weight files are unsupported. BARE rejects unregistered Hugging Face `model_type` families such as `llama`, `gemma3`, `mistral`, and `deepseek` at startup. See [CONTRIBUTING.md](CONTRIBUTING.md) for wiring an architecture into `BareModelEngine`.

---

## Quickstart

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

See turnkey model playbooks in [recipes/qwen4-35b-a3b.md](recipes/qwen4-35b-a3b.md) (standalone repo: [`qwen4-35b-a3b-bare-dgx-spark`](https://github.com/thefullctx/qwen4-35b-a3b-bare-dgx-spark)), [recipes/inkling-2-mini.md](recipes/inkling-2-mini.md) (standalone repo: [`inkling-2-mini-bare-dgx-spark`](https://github.com/thefullctx/inkling-2-mini-bare-dgx-spark)), and [recipes/qwen3-30b-a3b.md](recipes/qwen3-30b-a3b.md).

---

## Core Engine Capabilities

- **Native Blackwell `sm_121a` Kernels:** Block-scaled `mma.sync.aligned.block_scale` (`m16n8k64` NVFP4 with `fouroversix_mae` activation quantization & `m16n8k32` MXFP8), double-buffered `cp.async` Split-K FlashDecoding v2, streaming `__ldcs` grouped MoE, and GB10 L1-preserving shared-memory carveouts.
- **Native Multi-LoRA on Frozen 4-Bit Checkpoints:** Direct Hugging Face PEFT, Unsloth `rsLoRA`, and Tinker `.safetensors` loading (`--lora [name=]path_or_hf_repo`, dense trunk + full 128/256-expert routed MoE LoRAs), `< 3 µs` per-request `"model"` hot-swapping with **zero CUDA-graph recaptures**, optional `--lora-merge` zero-overhead folding, per-adapter L1 + `.bssd` NVMe cache isolation, and heterogeneous multi-lane Multi-LoRA batching (`0 ULP`).
- **Lossless Speculative Decoding:** Position-pointer CUDA-graphed `DFlash2` and `DSpark` drafters, depth-1 runner-up token-tree verification, zero-VRAM 10-gram verbatim suffix lookup, fused on-device `verify_accept_commit` graphs, and exact speculative rejection sampling (`temperature > 0`) — 100% lossless (`0` token drift) across both base models and active LoRA adapters.
- **Tiered Memory & 262K Paged KV Pool:** Anti-Zombie `MemoryGuard` (auto-sizing for 64 GB and 128 GB systems), shared 64-token paged global KV pool (`--batch-lanes 1..=8` up to `262,144` tokens), multi-slot L1 GPU LRU prefix cache, message-boundary & disconnect checkpoints, and zero-copy `O_DIRECT` NVMe SSD spill/restore (`DEVICEMAP` unified memory, 0 differing bytes).
- **Agentic HTTP/SSE Server:** OpenAI (`/v1/chat/completions`, `/v1/completions`, `n = 1..=8`, `response_format` JSON Schema with GPU `argmax` fast-path, `tool_calls`, vision) + native Anthropic (`/v1/messages`, `/v1/messages/count_tokens`), stateless tool-refusal loop guard, HTTP `429` queue backpressure, and Prometheus `/metrics`.

---

## Complete CLI & Configuration Reference

### Commands

| Command | Purpose |
| :--- | :--- |
| `bare diag` | Probe GB10 CUDA driver, unified memory headroom, and 64/128 GB `MemoryGuard` profile |
| `bare inspect <model>` | Zero-copy `mmap` validation of checkpoint safetensors, quantization config, tokenizer, and `--lora` headers |
| `bare run <model>` | Single-prompt CLI generation (chat or `--raw`, text or `--image`) |
| `bare bench <model>` | Measure cold load, prefill `tok/s`, decode `tok/s`, TPOT, acceptance rate, and token hash |
| `bare serve <model>` | Run the OpenAI- and Anthropic-compatible HTTP/SSE server |
| `bare chat` | Start an interactive chat with a running HTTP server |
| `bare chat <model>` | Run an interactive chat with a locally loaded model |
| `bare cache <status\|clear\|prune>` | Validate, inspect, clear, or fingerprint-prune `.bssd` NVMe prefix-cache files |

### `bare serve` / `bare run` / `bare bench` Flags

| Flag | Default | Applies To | Description |
| :--- | :---: | :---: | :--- |
| `--host <ip>` | `BARE_HOST`, else `127.0.0.1` | `serve` | Bind address. Loopback by default; a non-loopback host without an API key prints a startup warning |
| `--port <port>` | `8080` | `serve` | TCP port for HTTP server |
| `--api-key <key>` | `BARE_API_KEY` | `serve` | Require `Authorization: Bearer <key>` or `x-api-key: <key>` on `/v1/*` and `/metrics` (`/health` stays open) |
| `--cors-origin <origin>` | `BARE_CORS_ORIGIN`, else off | `serve` | Send CORS headers for this origin (`'*'` or e.g. `http://localhost:3000`); off: no CORS headers and `OPTIONS` returns `405` |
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
| `--drafter <dflash2\|dspark\|path>` | off | Inkling, Qwen4 | Enable speculative decoding with `DFlash2` (HF or local dir) or bundled `DSpark` |
| `--spec` | off | Qwen4, Inkling | Enable bundled `Dflash2/` (Qwen4) or bundled `DSpark` (Inkling) |
| `--draft-steps <auto\|1..=7>` | `auto` | Qwen4, Inkling | Adaptive draft length controller (`auto`) or fixed draft length `K` |
| `--shortlist-len <N>` / `--no-shortlist` | `65536` (Qwen4) / `131072` (Inkling) | Qwen4, Inkling | Lossless `DFlash2` draft-head vocabulary shortlist cap (or disable shortlist) |
| `--fp8-dense` | off | All | Quantize dense trunk projections & LM head to E4M3 FP8 at load |
| `--batch-lanes <1..=8>` | `1` | `serve` | Enable multi-lane continuous batching / heterogeneous Multi-LoRA serving (`262K`+ paged KV pool) |
| `--max-seq-len <N>` | `auto` | Both | Max sequence context length (auto-sized by `MemoryGuard` when omitted) |
| `--prefix-slots <auto\|0..N>` | `auto` (`2` on 128G, `1` on 64G) | `serve` | Retained L1 GPU prefix-cache conversations (`0` disables prefix reuse) |
| `--ssd-cache-dir <path>` | `BARE_SSD_CACHE_DIR` | `serve` | Directory for zero-copy `O_DIRECT` NVMe SSD prefix cache tier |
| `--ssd-cache-gb <float>` | `32.0` | `serve` | Disk cap in GiB for LRU eviction in `--ssd-cache-dir` |
| `--prefill-chunk <1..=4096>` | `4096` (128G) / `2048` (64G) | `run`, `bench` | Max tokens per batched prefill chunk (`1024` when `--exact-prefill` is set) |
| `--exact-prefill` | off | Both | Use CUDA-core prefill instead of Tensor-Core MMA prefill |
| `--max-mem-gb <N>` | system RAM | All | Cap total unified memory budget in GiB (e.g. `64` to coexist with other workloads) |
| `--os-reserve-gb <N>` | `12` (128G) / `8` (64G) | All | Override OS unified-memory safety reserve |
| `--chat` / `--raw` | raw (`bench`), chat (`run`) | `bench`, `run` | Toggle chat template formatting on CLI prompts |
| `--reasoning-effort <level>` | `0.0` (`run`), `0.9` (`bench --chat`) | `run`, `bench --chat` | `none` (`0.0`), `minimal` (`0.1`), `low` (`0.2`), `medium` (`0.7`), `high` (`0.9`), `xhigh`/`max` (`0.99`), or `0.0..=0.99` |

### Environment Variables

| Variable | Default | Description |
| :--- | :---: | :--- |
| `HF_TOKEN` | unset | Hugging Face token for gated/private model & LoRA auto-downloads |
| `BARE_HOST` | `127.0.0.1` | Default `bare serve` bind address when `--host` is omitted |
| `BARE_API_KEY` | unset | Default bearer / `x-api-key` secret for `bare serve` (also protects `/metrics`) |
| `BARE_CORS_ORIGIN` | unset | Default `--cors-origin`; unset sends no CORS headers |
| `BARE_SSD_CACHE_DIR` | unset | Default NVMe SSD prefix-cache directory |
| `BARE_SSD_CACHE_GB` | `32.0` | Default NVMe SSD cache capacity in GiB |
| `BARE_NO_LOOKUP` | `0` | Set `1` to disable CPU prompt/history suffix lookup |
| `BARE_NO_TREE` | `0` | Set `1` to force chain-only `DFlash2` verification |
| `BARE_HOST_ACCEPT` | `0` | Set `1` to use host-side draft walk instead of fused device `verify_accept_commit` |
| `BARE_BF16_MOE_PREFILL` | `0` | Set `1` to use BF16-dequantized MoE prefill instead of native `sm_121a` FP4/MXFP8 MMA |
| `BARE_ATTN_V1` | `0` | Set `1` to use legacy Split-K verify attention kernel |

### Per-Request HTTP API Parameters

Supported dynamically per request without restarting `bare serve`:

| Parameter | Endpoints | Description |
| :--- | :--- | :--- |
| `model` | All generation routes | Base model ID, `<adapter>`, `<base_id>:<adapter>`, or `"base"` / `<base_id>:base` (switches LoRA per request in `< 3 µs` with HTTP `404` on unknown adapters) |
| `messages`, `system` | `/v1/chat/completions`, `/v1/messages` | Conversation turns (text, base64 images, tool calls, tool results, prior reasoning) |
| `stream` | All generation routes | `true` for Server-Sent Events (OpenAI chunks or Anthropic `message_start`..`message_stop`) |
| `max_tokens` | All generation routes | Maximum generated tokens. On OpenAI routes, omitting this field or passing `null` defaults to 512 unless chat supplies `max_completion_tokens`. |
| `max_completion_tokens` | `/v1/chat/completions` | Positive integer limit on generated tokens, including reasoning. Takes precedence over `max_tokens`. `null` is treated as absent. If both fields are absent or `null`, the limit is 512. |
| `temperature`, `top_p`, `seed` | All generation routes | Greedy (`temperature: 0`) or exact sampled decoding |
| `n` (`1..=8`) | `/v1/chat/completions`, `/v1/completions` | Parallel non-streaming completions reusing the prefilled prompt |
| `stop` / `stop_sequences` | All generation routes | Custom string stop sequences |
| `reasoning_effort` | `/v1/chat/completions` | Default `0.9`. `"none"` (`0.0`, skips thinking completely), `"minimal"` (`0.1`), `"low"` (`0.2`), `"medium"` (`0.7`), `"high"` (`0.9`), `"xhigh"`/`"max"` (`0.99`), or a number `0.0..=0.99` |
| `thinking` | `/v1/messages` | `{"type": "disabled"}` or `{"type": "enabled", "budget_tokens": N}` |
| `response_format` | `/v1/chat/completions` | `{"type": "text"}`, `{"type": "json_object"}`, or strict `{"type": "json_schema", ...}` |
| `tools`, `tool_choice` | `/v1/chat/completions`, `/v1/messages` | Function/tool definitions (`auto`, `none`, `any`, or specific tool) |
| `refusal_guard` | `/v1/chat/completions`, `/v1/messages` | Default `true` (3× nudge / 8× stop on repeated identical tool-permission denials); `false` disables |

---

## HTTP Endpoints & Client Examples

| Method & Path | Description |
| :--- | :--- |
| `POST /v1/chat/completions` | OpenAI Chat Completions (streaming SSE, tools, `response_format`, vision, `cached_tokens`) |
| `POST /v1/completions` | OpenAI Text Completions |
| `POST /v1/messages` | Anthropic Messages API (Claude Code compatible) |
| `POST /v1/messages/count_tokens` | Anthropic prompt token counter |
| `GET /v1/models` | Active base model + all loaded LoRA adapter IDs |
| `GET /health` | Readiness probe (`200 OK`, never requires a key) |
| `GET /metrics` | Prometheus text metrics (requires the API key when one is set) |

`bare serve` binds `127.0.0.1` by default. To expose it on a LAN, set a key and a host together, e.g. `BARE_API_KEY=$(openssl rand -hex 32) bare serve <model> --host 0.0.0.0`. Requests are bounded: request line ≤ 8 KiB, ≤ 64 headers / 64 KiB, body ≤ 64 MiB (`413` above that); `Transfer-Encoding` is rejected (`501`), so clients must send `Content-Length`.

```bash
# Connect Claude Code directly to local BARE (base model or any loaded --lora name)
ANTHROPIC_BASE_URL=http://127.0.0.1:8080 \
ANTHROPIC_API_KEY=bare-local \
claude --model <served-model-or-lora-id>
```

---

## Build from Source

```bash
export PATH="$HOME/.cargo/bin:/usr/local/cuda/bin:$PATH"
cargo test --workspace
cargo build --release --locked
```

Kernels are compiled only for `sm_121a` (CUDA 12.9+, 13.0 recommended; 12.8 has no `sm_121`); the build fails loudly on toolkits without it. On a machine without the NVIDIA driver (CI), set `BARE_CUDA_STUBS=1` to link against the toolkit's `libcuda.so` stub. See [CONTRIBUTING.md](CONTRIBUTING.md) for adding recipes ([template](recipes/TEMPLATE.md)) or new architectures.

Benchmark harness and historical progression (`v0.1` → `v0.6`): [benchmarks/README.md](benchmarks/README.md) and [benchmarks/v0.1-dgx-spark.md](benchmarks/v0.1-dgx-spark.md).

## License
BARE is licensed under Apache-2.0. See [LICENSE](LICENSE), [NOTICE](NOTICE), [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md), and [SECURITY.md](SECURITY.md). Model weights have their own licenses.
