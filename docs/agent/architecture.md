# Architecture

BARE is a single-target engine: Rust plus the CUDA Driver API on NVIDIA GB10
(`sm_121a`, DGX Spark). This page is the compact map. For the rules that gate
every change, read [CONTRIBUTING.md](../../CONTRIBUTING.md) first.

## Crate DAG

```text
bare-cli     -> bare-model, bare-server, bare-runtime, bare-cuda
bare-model   -> bare-runtime, bare-cuda
bare-runtime -> bare-cuda
bare-cuda    -> (no workspace dependencies)
bare-server  -> (no workspace dependencies; no CUDA, no bare-model)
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
- `FAST` (`--mode fast`) permits deterministic reordered tensor-core reductions
  and opt-in dynamic block- or row-scaled activation quantization matching
  native `sm_121a` weight formats (`W8A8` FP8/MXFP8, `W4A4` MXFP4), with FP32
  or wider accumulation wherever EXACT accumulates in FP32 and no fast-math
  approximations. It has its own pins and quality limits, fixed before
  measuring.
- EXACT never lowers precision, approximates, or runs a FAST kernel. An
  operation with no FAST kernel runs its EXACT kernel.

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

### CUDA VMM Demand-Paged KV Slabs

- `crates/bare-cuda/src/vmm.rs`: `VmmSlab` / `VmmSlabGroup` over the driver VMM
  bindings (`CudaVmmOps`), with a silent eager `cuMemAlloc_v2` fallback
  (`VmmBackingMode`) for devices without VMM support.
- `crates/bare-runtime/src/vmm_budget.rs`: `VmmBudgetTracker` accounting, the RAII
  `VmmCommitGuard` (`confirm` / drop-to-rollback), and `plan_vmm_startup`.
- `crates/bare-model/src/kv_slab.rs`: per-plane geometry (`KvSlabLayout`,
  `SlabPlaneSpec`) and the monotonic `KvCommitWatermark`.

Hard invariants: (1) each plane's `cuMemAddressReserve` base pointer is stable for
the slab's lifetime, so CUDA Graph captures keep valid base pointers across commits;
(2) every physical commit passes the `VmmBudgetTracker` guard before mapping, and the
guard's exact charged bytes (`VmmCommitGuard::delta_bytes`) plus the slab `Drop`
unmap/release keep the budget in step with the driver; (3) reset zeroes only the
committed prefix of each plane (bytes past the commit have no backing); (4) `.bssd`
v2 restore pre-commits `full_pages * page_tokens + tail_tokens` before scattering the
KV payloads. Details: [docs/VMM_KV_SLABS.md](../VMM_KV_SLABS.md).

## Verification Pointers

CPU-only checks and GB10 GPU checks (serialized behind
`flock -x /tmp/bare-gpu.lock`) are in [verification.md](verification.md).
Adding a checkpoint or a new `model_type` is in [adding-a-model.md](adding-a-model.md).
