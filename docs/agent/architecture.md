# Architecture

BARE is a single-target engine: Rust plus the CUDA Driver API on NVIDIA GB10
(`sm_121a`, DGX Spark). This page is the compact map. For the rules that gate
every change, read [CONTRIBUTING.md](../../CONTRIBUTING.md) first.

## Crate DAG

```text
crates/bare-cuda     (no workspace dependencies)
        ^
crates/bare-runtime  (bare-cuda)
        ^
crates/bare-model    (bare-runtime, bare-cuda)
        ^                    ^
crates/bare-cli      (bare-cuda, bare-runtime, bare-model, bare-server)
crates/bare-server   (no workspace dependencies)
```

- `crates/bare-cuda`: `.cu` kernels under `kernels/` and typed launch wrappers
  in `src/*_kernels.rs`. Its `Cargo.toml` has no dependencies.
- `crates/bare-runtime`: `MemoryGuard` in `src/mem_guard.rs`, plus arena,
  affinity, and diagnostics. Depends only on `bare-cuda`.
- `crates/bare-model`: engines, config and quant parsing, `SafetensorsArchive`,
  prefix cache, and the `.bssd` v2 SSD cache. Depends on `bare-runtime` and
  `bare-cuda`.
- `crates/bare-server`: HTTP/SSE handling, scheduling, and the checkpoint admin
  API. It depends only on `serde` and `serde_json`, plus `libloading` on Linux.
  It must stay free of CUDA and of `bare-model`; the CLI bridges the two through
  the `InferenceBackend` trait in `crates/bare-server/src/lib.rs`.
- `crates/bare-cli`: the `bare` binary. It is the only crate that links all
  four others, and it wires engines into `inspect`, `run`, `bench`, `chat`,
  `serve`, and `cache`.

## Hard Invariants

### CUDA target

`crates/bare-cuda/build.rs` compiles kernels strictly for
`-gencode=arch=compute_121a,code=sm_121a` and fails loudly otherwise. There is
no cuBLAS dependency and no generic-arch fallback. On a machine without NVIDIA
drivers (CPU-only CI), set `BARE_CUDA_STUBS=1` to link against the toolkit's
`libcuda.so` stub; the binary builds and links but needs a real driver to run.

### Memory sizing

`MemoryGuard` (`crates/bare-runtime/src/mem_guard.rs`) sizes weights, KV, and
scratch against the 128 GB unified-memory profile (`Spark128GB`) and the
`--max-mem-gb 64` shared-GPU cap. Every allocation in a new engine goes through
it, and `bare inspect` must report the budget. Do not size allocations ad hoc.

### EXACT vs FAST

Defined in `crates/bare-model/src/exec_mode.rs`:

- `EXACT` (default) is bit-identical to the pinned references:
  `qwen4_pinned_engine_digests` in `cargo test` and
  `python3 scripts/bare_reference.py check` must pass unchanged.
- `FAST` (`--mode fast`) keeps identical precision (same weight and activation
  formats, FP32 or wider accumulation wherever EXACT accumulates in FP32, no
  fast-math or approximate functions) while permitting reordered reductions.
  It has its own pins and quality limits, fixed before measuring.
- Neither mode may lower precision or approximate. An operation with no FAST
  kernel runs its EXACT kernel; EXACT never runs a FAST kernel.

### Dependencies

Zero unrequested external dependencies. `Cargo.toml` and `Cargo.lock` stay
unchanged unless a new dependency is justified in the change description.

### `.bssd` v2 checkpoints

The v2 store is single-owner: one directory per cache, serialized by an
exclusive `state.lock` flock that is never unlinked. Full KV pages move in
64-token incremental pages; everything else travels as one mutable-state
payload. Guarantee tiers are fail-closed: `context_only`, `kv_restore`, and
`bitwise_continuation`, weakest first. `allow_context_fallback` only ever
downgrades a failed `kv_restore` to `context_only`, never a
`bitwise_continuation`. Full format, API, and harness details:
[docs/CHECKPOINTS.md](../../docs/CHECKPOINTS.md).

## Verification Pointers

CPU-only checks and GB10 GPU checks (serialized behind
`flock -x /tmp/bare-gpu.lock`) are in [verification.md](verification.md).
Adding a checkpoint or a new `model_type` is in [adding-a-model.md](adding-a-model.md).
