# Recipe: `nvidia/Qwen3-30B-A3B-NVFP4` on NVIDIA DGX Spark (BARE v0.8)

Turnkey single-node playbook for serving **`nvidia/Qwen3-30B-A3B-NVFP4`** (30B MoE, 3B active, ModelOpt NVFP4) on 1× NVIDIA GB10 (`sm_121a`).

---

## 1. Recommended Launch

```bash
bare serve nvidia/Qwen3-30B-A3B-NVFP4 \
  --fp8-dense \
  --ssd-cache-dir ~/.cache/bare/qwen-ssd \
  --ssd-cache-gb 32 \
  --port 8080
```

- **Cold Load:** **~3.2 s** warm page-cache (`~7.0 s` cold NVMe across the 4 shards / 18.1 GB; auto-downloads from Hugging Face on first run)
- **2K Prefill:** **293 ms (`5,786 tok/s`)** on Code · **342 ms (`5,900 tok/s`)** on Prose (BF16-output FlashAttention + vectorized per-head QK RMSNorm)
- **Decode (`512` tok):** **72.7 tok/s** on Code · **70.5 tok/s** on Prose (`--fp8-dense` quantizes the BF16 LM head to row-scaled E4M3 FP8; `~64.7 tok/s` in pure BF16)
- **Prefix Caching:** Multi-slot L1 GPU LRU cache (`--prefix-slots auto|N`, 2nd-turn TTFT **~86 ms**) + zero-copy `O_DIRECT` NVMe SSD spill/restore (`0` differing bytes)


### Network Exposure, Auth & CORS
All launches above bind **`127.0.0.1:8080`** (the default; `BARE_HOST` changes it). To serve other machines, set an API key with the host, otherwise `bare serve` warns that the endpoint is unauthenticated on the network:
```bash
export BARE_API_KEY="$(openssl rand -hex 32)"
bare serve nvidia/Qwen3-30B-A3B-NVFP4 --fp8-dense --host 0.0.0.0 --port 8080
```
- Clients send `Authorization: Bearer $BARE_API_KEY` or `x-api-key: $BARE_API_KEY`; the key also protects `GET /metrics`, while `GET /health` stays open for probes.
- Browser clients need `--cors-origin http://localhost:3000` (or `BARE_CORS_ORIGIN`; `'*'` allows any origin). Without it no CORS headers are sent.

---

## 2. Chat, Thinking & Structured JSON Controls

- **ChatML & Reasoning:** Streams `<think>...</think>` into `reasoning_content` (OpenAI) or `thinking` blocks (Anthropic `/v1/messages`). Pass `"reasoning_effort": "none"` (or Anthropic `thinking: {"type": "disabled"}`) to skip thinking completely.
- **Structured Outputs:** Supports OpenAI `response_format` (`json_object` and strict `json_schema`).
- **Text-only, no tools:** Qwen3-MoE is text-only and rejects `tools` / non-`none` `tool_choice` with HTTP 400.
- **64 GB Coexistence:** Add `--max-mem-gb 64` to cap unified memory usage when running alongside another service on the same DGX Spark.

```bash
# Quick CLI benchmark
bare bench nvidia/Qwen3-30B-A3B-NVFP4 --fp8-dense --tokens 512 \
  --prompt "Implement a concurrent work-stealing deque sketch in Rust."
```
