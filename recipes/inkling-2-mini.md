# Recipe: `thinkingmachines/Inkling-2-Mini` on NVIDIA DGX Spark

Turnkey single-node playbook for serving **`thinkingmachines/Inkling-2-Mini`** (26B looped MoE, 3.4B active across 48 layer visits) with **`incoai/Inkling-2-Mini-DFlash2`** speculative decoding on 1× NVIDIA GB10 (`sm_121a`) with **100% lossless target verification**.

---

## 1. Recommended Launch Modes

### Mode A: Maximum Single-Agent Speed (Claude Code / OpenCode / Solo Dev)
```bash
bare serve thinkingmachines/Inkling-2-Mini \
  --drafter dflash2 \
  --fp8-dense \
  --ssd-cache-dir ~/.cache/bare/inkling-ssd \
  --ssd-cache-gb 32 \
  --port 8080
```
- **Cold Load:** ~2.2 s (auto-downloads model + `incoai/Inkling-2-Mini-DFlash2` on first run, prewarms CUDA graphs, attaches 128K 4-bit NVFP4 draft shortlist)
- **Cold Prefill (`2K → 128K`):** **0.48 s** (`4,238.5 tok/s`) @ `2K` · **2.23 s** (`3,780.1 tok/s`) @ `8K` · **8.98 s** (`3,661.7 tok/s`) @ `32K` · **49.73 s** (`2,624.7 tok/s`) @ `128K` *(native Blackwell `fouroversix_mae` FP4 + MXFP8 MMA)*
- **Decode (`temp=0`):** **142.3 tok/s** (copy/edit) · **129.7 tok/s** (raw code) · **99.2 tok/s** (chat Rust, `effort=none`) · **91.5 tok/s** (math reasoning, `thinking on`) · **79.0 tok/s** (prose) · **72.6 tok/s** (strict `json_schema`)
- **Prefix Caching:** 2 L1 GPU conversation slots (on 128 GB) + zero-copy `O_DIRECT` NVMe SSD tier (`53.8 ms` restore for 260 MiB state vs. `357 ms` re-prefill, 0 differing bytes)

### Mode B: Multi-Agent Continuous Batching (`2–8` Concurrent Streams, `262K` Context)
```bash
bare serve thinkingmachines/Inkling-2-Mini \
  --drafter dflash2 \
  --fp8-dense \
  --batch-lanes 8 \
  --ssd-cache-dir ~/.cache/bare/inkling-ssd \
  --port 8080
```
- Solo requests automatically take the fast `DFlash2` single-stream path (`91–142 tok/s`).
- Concurrent bursts and `n = 2..=8` multi-choice completions batch across up to **8 GPU lanes** backed by the shared **`262,144`-token (`8.00 GiB`) `PagedKvPool`**, delivering **130.5 tok/s** (8 distinct prompts) to **188.6 tok/s** (shared-routing / parallel choices).

### Mode C: Coexisting With Other GPU Workloads (`64 GB` Memory Cap)
```bash
bare serve thinkingmachines/Inkling-2-Mini \
  --drafter dflash2 \
  --fp8-dense \
  --max-mem-gb 64 \
  --ssd-cache-dir ~/.cache/bare/inkling-ssd
```
- `MemoryGuard` caps BARE to a 64 GiB envelope (retaining 1 L1 GPU slot, 2,048-token prefill chunks, and full NVMe SSD spill/restore).


### Network Exposure, Auth & CORS
All launches above bind **`127.0.0.1:8080`** (the default; `BARE_HOST` changes it). To serve other machines, set an API key with the host, otherwise `bare serve` warns that the endpoint is unauthenticated on the network:
```bash
export BARE_API_KEY="$(openssl rand -hex 32)"
bare serve thinkingmachines/Inkling-2-Mini --drafter dflash2 --fp8-dense --host 0.0.0.0 --port 8080
```
- Clients send `Authorization: Bearer $BARE_API_KEY` or `x-api-key: $BARE_API_KEY`; the key also protects `GET /metrics`, while `GET /health` stays open for probes.
- Browser clients need `--cors-origin http://localhost:3000` (or `BARE_CORS_ORIGIN`; `'*'` allows any origin). Without it no CORS headers are sent.

---

## 2. Connecting Coding Agents

### Claude Code (`/v1/messages`)
```bash
ANTHROPIC_BASE_URL=http://127.0.0.1:8080 \
ANTHROPIC_API_KEY=bare-local \
claude --model thinkingmachines/Inkling-2-Mini
```
- `ANTHROPIC_API_KEY` can be any placeholder when `bare serve` runs without a key on loopback; when `--api-key`/`BARE_API_KEY` is set, use that value.
- Tip: Disable thinking (`thinking: {"type": "disabled"}` or OpenAI `"reasoning_effort": "none"`) when you want immediate code edits without reasoning latency — BARE prefills `<|content_text|>` directly so zero tokens are spent on `<|content_thinking|>`.

### OpenCode / Aider (`/v1/chat/completions`)
Point `base_url` to `http://127.0.0.1:8080/v1` with model `thinkingmachines/Inkling-2-Mini`.

---

## 3. Drafter & Precision Options

| Option | Behavior |
| :--- | :--- |
| `--drafter dflash2` *(Recommended)* | Uses `incoai/Inkling-2-Mini-DFlash2` (5-layer block drafter, CUDA-graphed + NVFP4 head + depth-1 runner-up trees) |
| `--drafter /path/to/custom-dflash2` | Uses a local/fine-tuned `DFlash2` checkpoint directory |
| `--drafter dspark` (or `--spec`) | Uses the checkpoint's bundled `mtp.safetensors` 3-layer recurrent DSpark drafter |
| Omit `--fp8-dense` | Runs dense attention projections and LM head in pure BF16 instead of E4M3 FP8 (`--fp8-dense` enables E4M3 FP8) |
| `--exact-prefill` | Uses 8-token CUDA-core prefill tiles instead of Tensor-Core MMA prefill |
| `--shortlist-len <N>` | DFlash2 draft-head shortlist rows; **default `131072`** on Inkling (`run`, `bench`, `chat`, `serve`) |
| `--no-shortlist` | Disable the automatic DFlash2 shortlist (full-vocabulary draft head) |

---

## 4. Automatic Lossless 128K NVFP4 DFlash2 Draft Shortlist

With `--drafter dflash2` (or `--spec --drafter dflash2`), BARE automatically
gathers a 131,072-row 4-bit NVFP4 draft shortlist (or BF16 shortlist when
`--fp8-dense` is off) whenever the target checkpoint contains `tokenizer.json`.
The target still verifies against the full 200,058-token vocabulary, so
generated text is bit-identical:

```
DFlash2 shortlist active: 131072 / 200058 tokens
```

`DraftShortlist::for_inkling` keeps all 15 non-`<|unused...>` Inkling protocol
tokens and `eos_token_id` first, followed by all 256 single-byte pieces,
balanced short/space-prefixed printable ASCII BPE pieces ordered by
`model.merges` rank, and remaining multi-byte BPE merges. At `131072` rows it
retains 100% of real code/prose/reasoning acceptance while stripping ~69K rare
Unicode ideograph and unused placeholder rows (`--shortlist-len 65536` trades a
small ~1–2% acceptance dip for an even smaller 64K head: `3.99 → 3.09 ms` NVFP4,
`7.54 → 4.73 ms` BF16).

The same two flags are accepted by all four commands:

```bash
bare run thinkingmachines/Inkling-2-Mini --prompt '...' --drafter dflash2 --fp8-dense
bare bench thinkingmachines/Inkling-2-Mini --tokens 128 --chat --drafter dflash2 --fp8-dense \
  --max-seq-len 8192
bare chat thinkingmachines/Inkling-2-Mini --drafter dflash2 --no-shortlist
bare serve thinkingmachines/Inkling-2-Mini --drafter dflash2 --fp8-dense
```

`--shortlist-len 0`, a value `>= unpadded_vocab_size`, or a missing
`tokenizer.json` leaves the full-vocabulary draft head in place;
`--no-shortlist` always disables it.

---

## 5. Reproducible A/B Benchmark & Lossless-Parity Check

`bare bench` now honours `--warmup <N>` and `--iters <N>` on Inkling (in
addition to Qwen4). Each timed iteration resets caches, reports prefill
`tok/s`, TTFT `ms`, decode `tok/s` (mean and best), `mean_k`, acceptance `%`,
and the greedy FNV-1a token hash in a machine-readable line:

```
BARE_BENCH_JSON {"output_hash":"...","decode_tok_s":91.5,"mean_k":6.70,"spec":true,...}
```

For apples-to-apples parity, the non-speculative baseline uses
`--verify-baseline`, which drives target-only greedy decoding through the same
block-verify kernel as speculative verification (`generate_greedy`'s CUDA-graphed
single-token path has slightly different last-bit logits).

The full automated harness runs representative Rust-code, prose, and reasoning
workloads across three modes — `plain`, `dflash2_no_shortlist`, and
`dflash2_shortlist` — and asserts exact hash equality in all of them:

```bash
cargo build --release --locked -p bare-cli
export PATH="$HOME/.cargo/bin:/usr/local/cuda/bin:$PATH"
HF_HUB_OFFLINE=1 flock /tmp/bare-gpu.lock \
  python3 -P scripts/bench_inkling.py --tokens 128 --warmup 1 --iters 2 \
  --max-seq-len 8192
```

All GPU subprocesses are serialised by `flock /tmp/bare-gpu.lock` (the harness
detects an inherited lock and does not nest it), and `HF_HUB_OFFLINE=1` keeps
the run fully offline using the local Inkling + DFlash2 cache. Results land in
`<out>/summary.json` and `<out>/summary.md` (default `/tmp/inkling-bench`);
every gate must report **PASS**, including `spec_equals_plain_greedy`.

Measured run on 1× GB10 (`--tokens 128 --warmup 1 --iters 2 --max-seq-len 8192 --fp8-dense`,
with 8-warp `uint4` FP8 decode kernels + 4-bit NVFP4 `131072` shortlist):

| Workload | plain (tok/s) | DFlash2 no shortlist | DFlash2 128K shortlist | Greedy hash |
| :--- | ---: | ---: | ---: | :--- |
| Rust code generation | 46.5 | 68.8 (`mean_k 6.66`, 82.9%) | **69.5** (`mean_k 6.66`, 82.9%) | `6963817cbd2961d6` |
| Prose | 46.6 | 68.7 (`mean_k 6.49`, 80.0%) | **69.3** (`mean_k 6.49`, 80.0%) | `e79edec4789b1042` |
| Reasoning | 46.6 | 90.2 (`mean_k 6.70`, 90.1%) | **91.5** (`mean_k 6.70`, 90.1%) | `c39aa5d3db977915` |

All three hashes are identical per workload: **lossless parity PASS**.

## 6. Native Multi-LoRA Serving (Dense Trunk + 128-Expert Routed MoE, 8-Lane Heterogeneous Batching)

`--lora <[name=]path_or_hf_repo>` is repeatable and auto-downloads public Hugging Face
PEFT, Unsloth `rsLoRA`, and Tinker `.safetensors` adapters into `~/.cache/bare/loras/`.
Both `transformers` `Inkling2Loop` module names (`self_attn.{q,k,v,o}_proj.linear`,
`o_proj.gate_proj`, `relative_position_bias.linear`, `sink_proj`, `sconv.weight_proj`)
and **all 128 routed MoE experts** (`mlp.experts.{gate_up_proj,down_proj}` across PEFT
2D per-expert, Tinker 3D, and PEFT 0.22 `ParamWrapper` / Unsloth `rank_major` fused 2D
layouts) execute natively on `sm_121a` over the frozen `NVFP4` + `MXFP8` base weights,
including pre-softcap (`30.0 * tanh(x / 30.0)`) expert `gate_up` injection across all
48 loop visits (`24` unique layers × `2` loop iterations).

- **Zero CUDA-Graph Recapture:** Active single-token, `DFlash2` block-verify, and 8-lane
  `StepGraph` captures read a device-resident per-row adapter slot array (`0` graph
  recaptures across per-request `"model"` swaps, `< 3 µs` switch latency).
- **100% Lossless with `DFlash2`:** Target verification checks the LoRA-adapted model
  distribution (`0` token drift vs. plain non-speculative greedy; e.g. the 1.62 GB
  128-expert Unsloth `rsLoRA` `svensziglevics/Inkling-2-Mini-LV-LoRA` decodes at
  **`83.5 tok/s`** with `89.4%` DFlash2 acceptance vs. `39.8 tok/s` plain, `2.10×`).
- **Heterogeneous Multi-LoRA Batching (`--batch-lanes 2..=8`):** Concurrent requests
  naming different adapters (`blender`, `writer`, 128-expert `lv_moe`, and `base`) execute
  together in the **same forward batch** (`0 ULP` vs. isolated runs), while solo requests
  automatically take the single-stream `DFlash2` fast path.
- **Scoped L1 & `.bssd` Prefix Cache:** Every GPU prefix slot and `.bssd` NVMe file mixes
  the active 128-bit `LoraFingerprint` into its header (`v0.5` base `.bssd` files remain
  backward-compatible).

```bash
# Serve dense + 128-expert routed MoE LoRAs concurrently across 4 paged KV lanes
bare serve thinkingmachines/Inkling-2-Mini \
  --drafter dflash2 --fp8-dense --batch-lanes 4 --port 8080 \
  --lora blender=Asilarkness/blender-agent-inkling2-mini-lora-v2 \
  --lora writer=ian139/inkling-2-mini-grounded-writer-lora \
  --lora lv_moe=svensziglevics/Inkling-2-Mini-LV-LoRA \
  --default-lora blender \
  --ssd-cache-dir ~/.cache/bare/inkling-ssd

# Route per request via OpenAI or Anthropic "model" (or "/model <name>" in bare chat)
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"lv_moe","messages":[{"role":"user","content":"Sveiki!"}],"max_tokens":128}'
```

Verify offline with `python3 -P scripts/bench_lora.py --smoke-synth --include-experts
--out /tmp/lora-v06-smoke` (`5/5` gates: `inspect_lora_ok`, `routed_expert_inspect`,
`lora_spec_equals_plain_greedy`, HTTP `"model"` routing + `404`, and 4-client concurrent
heterogeneous Multi-LoRA batching).
