# Recipe: `<org>/<checkpoint>` on NVIDIA DGX Spark

<!--
Copy this file to recipes/<checkpoint-slug>.md and replace every <placeholder>.
Only publish numbers you measured on a GB10 with the commands in section 4, and
name the BARE commit they came from. See CONTRIBUTING.md (Path A).
-->

One-paragraph summary: what the checkpoint is (parameters, active parameters,
quantization), which upstream it derives from, and who it is for.

| Field | Value |
| :--- | :--- |
| Hugging Face repo | `<org>/<checkpoint>` |
| `model_type` (config.json) | `qwen4_moe`, `inkling2_loop`, `qwen3_moe`, `qwen3_5`, `muse_glimmer`, or `nemochonk` |
| Quantization (`hf_quant_config.json`) | e.g. NVFP4 experts + MXFP8 / BF16 dense |
| Drafter (optional) | e.g. `incoai/Inkling-2-Mini-DFlash2`, bundled DSpark, or none |
| Verified on | BARE `<commit sha>`, CUDA `<version>`, driver `<version>`, 128 GB / 64 GB |

---

## 1. Launch Modes

### Mode A: Single agent, lowest latency
```bash
bare serve <org>/<checkpoint> \
  <--drafter dflash2 | --spec> \
  --fp8-dense \
  --ssd-cache-dir ~/.cache/bare/<slug>-ssd \
  --port 8080
```
- Cold load: `<s>` · 2K prefill: `<ms>` (`<tok/s>`) · decode (`temperature 0`): `<tok/s>` per prompt class

### Mode B: Concurrent agents (`--batch-lanes`: `1..=16` Qwen4, `1..=8` Muse Glimmer, `2..=8` Inkling, `1..=4` NemoChonk)
```bash
bare serve <org>/<checkpoint> --batch-lanes 8 --port 8080
```
- Aggregate decode at 1/2/4/8 lanes: `<tok/s>`

### Mode C: Shared GPU (`--max-mem-gb 64`)
```bash
bare serve <org>/<checkpoint> --max-mem-gb 64 --port 8080
```

### Network exposure
`bare serve` binds `127.0.0.1` by default. To serve a LAN, set `BARE_API_KEY` and
`--host 0.0.0.0` together; add `--cors-origin <origin>` only for browser clients.

---

## 2. Agent Setup

```bash
# Claude Code (Anthropic /v1/messages)
ANTHROPIC_BASE_URL=http://127.0.0.1:8080 ANTHROPIC_API_KEY=<key or placeholder> \
claude --model <org>/<checkpoint>
```
- OpenAI-compatible tools (OpenCode, Aider, ...): `base_url = http://127.0.0.1:8080/v1`.
- Recommended `reasoning_effort` / `thinking` settings for this checkpoint: `<...>`.

---

## 3. Options That Matter for This Checkpoint

| Option | Effect on this checkpoint |
| :--- | :--- |
| `--fp8-dense` | `<measured speed / quality effect>` |
| `--exact-prefill` | `<...>` |
| `<other>` | `<...>` |

---

## 4. Verification Checklist (required before merging)

Run on a GB10 under `flock /tmp/bare-gpu.lock` and paste the outputs into the PR.

- [ ] `bare inspect <org>/<checkpoint>` passes (tensors, shapes, quant config, tokenizer) and reports the `MemoryGuard` budget for 128 GB and `--max-mem-gb 64`.
- [ ] `bare bench <org>/<checkpoint> --tokens 512 --prompt "<fixed prompt>"` prints the same `Output Hash` on two consecutive runs (determinism).
- [ ] Greedy `Output Hash` is identical with and without the drafter (`--drafter ...` / `--spec` vs plain), proving lossless speculative decoding.
- [ ] Greedy `Output Hash` with `--exact-prefill` matches the default prefill, or the difference is explained with a mean next-token NLL comparison against a reference implementation (BARE vs reference on the same token positions; report both numbers).
- [ ] `bare bench ... --chat --reasoning-effort none` and the default effort both finish without errors; note decode tok/s for each.
- [ ] `bare serve` smoke test: `GET /health` → 200, one `/v1/chat/completions` and one `/v1/messages` request succeed (streaming and non-streaming).
- [ ] Tables in sections 1–3 list the BARE commit and the prompts used.
