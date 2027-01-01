# Adding a Model

Two paths, matching [CONTRIBUTING.md](../../CONTRIBUTING.md). Pick by whether
the checkpoint already loads with a supported `model_type`.

## Path A: New checkpoint for an existing `model_type`

Use this when `bare inspect` already accepts the checkpoint. Supported
`model_type` values are registered in `ModelKind::detect_json`
(`crates/bare-model/src/model_engine.rs`).

1. Check it loads: `bare inspect <model>`. If `model_type` or tensor names
   differ, stop: this is Path B.
2. Copy [recipes/TEMPLATE.md](../../recipes/TEMPLATE.md) to a new file under
   `recipes/` named after the checkpoint slug, and fill in every placeholder. Only publish
   numbers measured on a GB10, with the BARE commit they came from.
3. Run the template's verification checklist: inspect, deterministic and
   drafter-lossless `Output Hash`, NLL if prefill modes differ, and an HTTP
   smoke test. Paste the outputs in the change description.
4. Link the recipe from the README model list if it is a new public checkpoint.

## Path B: New `model_type`

Work through all five layers. Do not skip the parity step: a new engine that
loads but drifts from the reference is not done.

### 1. Kernels: `crates/bare-cuda`

- Add or reuse kernels in `kernels/*.cu`. They compile only for
  `-gencode=arch=compute_121a,code=sm_121a`; `build.rs` fails loudly otherwise.
- Expose typed launch wrappers in `src/*_kernels.rs`.
- Document any `unsafe impl Send/Sync` with a `// SAFETY:` comment.
- Add bit-exactness and reference checks to `tests/kbench.rs`.

### 2. Engine: `crates/bare-model`

- Parse `config.json` and `hf_quant_config.json`.
- Bind safetensors zero-copy via `SafetensorsArchive`
  (`crates/bare-model/src/safetensors.rs`).
- Implement `BareModelEngine` (`crates/bare-model/src/model_engine.rs`):
  prefill, decode step, logits, and prefix reuse.
- Register the `model_type` string in `ModelKind::from_model_type` (called by
  `ModelKind::detect_json` in `crates/bare-model/src/model_engine.rs`).
- Implement `HybridPageSource` (`crates/bare-model/src/ssd_cache/v2_store.rs`)
  so the engine can serve `.bssd` v2 checkpoints. See
  [docs/CHECKPOINTS.md](../../docs/CHECKPOINTS.md) for the store contract.

### 3. Memory sizing: `crates/bare-runtime`

Size every allocation through `MemoryGuard` (`crates/bare-runtime/src/mem_guard.rs`):
weights plus KV plus scratch must fit the 128 GB profile and `--max-mem-gb 64`,
and `bare inspect` must report the budget.

### 4. CLI: `crates/bare-cli`

- Wire the new kind into `inspect`, `run`, `bench`, `chat`, and `serve`.
- Implement the five `InferenceBackend` checkpoint methods in
  `crates/bare-cli/src/main.rs`: `save_checkpoint`, `restore_checkpoint`,
  `list_checkpoints`, `verify_checkpoint`, and `unpin_checkpoint`.
- Implement the `after_turn` post-turn LRU spill hook so completed turns reach
  the `.bssd` v2 store asynchronously (reasoning models may also spill a
  prompt-boundary snapshot, as Muse Glimmer does).

### 5. Parity and recipe

- Show a deterministic `Output Hash`: identical across repeated runs.
- Show drafter on/off lossless parity if speculative decoding is wired.
- Gate EXACT against the pinned references with
  `python3 scripts/bare_reference.py check`; use
  `python3 scripts/bare_reference.py ab` (interleaved A/B/B/A) for speed claims.
- Add a new `recipes/` entry named after the slug, from
  [recipes/TEMPLATE.md](../../recipes/TEMPLATE.md), for the first supported
  checkpoint.

## Rules That Apply to Both Paths

- `cargo clippy --workspace --all-targets --locked -- -D warnings` is clean.
- EXACT never lowers precision or approximates; FAST permits deterministic
  reordered reductions and native `sm_121a` `W8A8`/`W4A4` dynamic activation
  quantization with FP32 accumulation and no fast-math approximations.
- No new external dependencies without justification; `Cargo.toml` and
  `Cargo.lock` stay unchanged otherwise.
- GPU work runs serialized behind `flock -x /tmp/bare-gpu.lock`. See
  [verification.md](verification.md) for the exact commands.
