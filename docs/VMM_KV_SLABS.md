# CUDA VMM Demand-Paged KV Slabs (GB10 / DGX Spark)

Grounded in `crates/bare-cuda` (VMM slab allocator), `crates/bare-runtime/src/mem_guard.rs`
(`MemoryGuard`), `docs/CHECKPOINTS.md` (`.bssd` v2), `scripts/verify_vmm_gpu.sh`, and the
`flock /tmp/bare-gpu.lock` rule in `CONTRIBUTING.md`.

## 1. Why it exists

With the eager path, `cuMemAlloc_v2` reserves the **full** `--max-seq-len` KV arena up
front for every engine. On a 128 GB DGX Spark that is the dominant cost: two co-resident
servers (for example `:8080` and `:8082`) each pin their entire KV arena in the shared
unified LPDDR5X pool even when only a few hundred tokens are live, so gigabytes sit idle
while the sibling process is squeezed against the OS reserve.

Demand paging via the CUDA Driver API virtual-memory-management (VMM) entry points fixes
this: the KV address space is *reserved* (cheap, address-only) and physical granules are
*committed* on first touch, proportional to the tokens actually written.

## 2. Design overview

### 2.1 Per-plane VA reservation

Each KV plane gets its own reserved virtual address range via `cuMemAddressReserve`:

- the K plane of every layer,
- the V plane of every layer,
- the Qwen4 indexer `block_keys` plane.

Because the planes are reserved independently, writing layer `L-1` at token 1 does not
commit ~90 % of the KV: only the granules that the running token position actually
touches become physical. A plane that a request never reaches (short prompt, early EOS)
never costs a byte of RAM.

### 2.2 2 MiB demand-paged physical commits

Physical memory is committed in 2 MiB granules, the native page granularity on GB10:

1. `cuMemCreate` allocates one 2 MiB granule,
2. `cuMemMap` maps it at the next free offset inside the plane's reserved VA range,
3. `cuMemSetAccess` grants the primary context access,
4. the granule is zero-filled so untouched KV rows match the eager path bit-for-bit.

Granule size and the zero-fill are what keep the parity story simple: the kernel sees the
same contiguous, zero-initialised rows it would see from a single eager `cuMemAlloc_v2`.

### 2.3 Fixed VA pointers and CUDA Graphs

The reserved VA range is fixed at creation time: `cuMemAddressReserve` returns the base
pointer once and it never moves, because granules are only ever appended inside the range
and never relocated. CUDA Graph captures that baked in the plane base pointers therefore
stay valid across commits, and the numeric results are zero-ULP EXACT parity against the
eager path (same row layout, same zero-fill, same kernel launch order).

## 3. Automatic fallback

At engine init the allocator probes
`CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED` on the target device:

- supported and not disabled by `BARE_DISABLE_VMM` -> demand-paged VMM path,
- unsupported, or disabled -> plain eager `cuMemAlloc_v2` (the pre-VMM behaviour).

The fallback is silent but logged, and both paths produce identical tokens and identical
`Output Hash` values, so a mixed fleet of VMM and non-VMM engines is safe.

## 4. Safety and coexistence (MemoryGuard)

Every physical granule commit is preceded by the same two checks `MemoryGuard` performs
(`crates/bare-runtime/src/mem_guard.rs`):

1. **Profile ceiling** from `--max-mem-gb` (the `MemoryProfile` split: effective total
   `<= 72 GiB` is `Spark-64GB`, otherwise `Spark-128GB`).
2. **Live OS reserve** from `/proc/meminfo`: `MemAvailable` minus the OS reserve must
   cover the granule. The reserve is **8 GiB** for the `<= 72 GiB` profile and **12 GiB**
   otherwise, matching `mem_guard.rs`.

Both run **before every physical granule commit**, not just at init, so a co-resident
sibling that grows between tokens is still respected.

On failure (either check, or a `CUDA_ERROR_OUT_OF_MEMORY` from the driver) the commit is
rolled back transactionally: the partially mapped granule is unmapped and released, the
reserved VA range is kept, and the error is returned to the caller. Sibling processes are
never left holding half-initialised pages, and the OS reserve is never breached.

## 5. `.bssd` v2 checkpoint interaction

A checkpoint restore must not scatter KV pages onto device pointers before the backing
memory exists. The order is fixed:

1. read the manifest (`full_pages`, `page_tokens`, `tail_tokens`),
2. **commit the required granules first**: `full_pages * page_tokens + tail_tokens` tokens
   worth of 2 MiB granules per plane, each passing the `MemoryGuard` checks above,
3. only then scatter the KV page payloads from the `.bseg` segments onto the now-backed
   device pointers.

If step 2 fails, the restore aborts with the same tier semantics as
`docs/CHECKPOINTS.md` (`kv_restore` may downgrade to `context_only` only when
`allow_context_fallback` is set; `bitwise_continuation` is honoured or refused).

## 6. Engine status (Wave 2)

Wave 2 wires demand-paged global KV into the engines that already own independent
planes:

- **Qwen4**: single-lane QSA planes and `Qwen4PagedKvPool`.
- **Muse Glimmer**: single-lane and multi-lane BF16 global KV (`2 * 13` planes).
  Local SWA rings stay in the eager arena.

Muse `--nvfp4-kv` commits each global plane **up front**. `KvFormat::slot_parts`
stores E2M1 nibbles at `[0 .. pos * 128)` and E4M3 scales at
`[capacity * 128 .. capacity * 128 + pos * 16)`. A prefix-only commit would raise
`CUDA_ERROR_ILLEGAL_ADDRESS` on token 0, so NVFP4 uses `initial_bytes = plane_bytes`
while still accounting through `VmmBudgetTracker` and `VmmSlabGroup`. BF16 rows are a
contiguous prefix, so those planes start at `initial_bytes = 0` and grow with
`ensure_all_committed_guarded`.

`.bssd` v2 restore commits `full_pages * page_tokens + tail_tokens` before scatter.

## 7. Controls

| Control | Effect |
| --- | --- |
| `BARE_DISABLE_VMM=1` | Live kill-switch: forces the eager `cuMemAlloc_v2` path. Truthy values: `1`, `true`, `yes`, `on` (case-insensitive); anything else is falsy. |

Upcoming **Wave 2b** CLI wiring (not live yet): `--vmm-kv`, `--no-vmm-kv`,
`--vmm-shrink`. Until then `BARE_DISABLE_VMM=1` is the only user-facing control.

## 8. GB10 RSS measurement (read-only)

Compare idle and side-by-side `:8080` + `:8082` residency before vs after the
kill-switch. These commands only read process and host counters:

```bash
# Live servers, if present. Do not stop them for this measurement.
pgrep -af 'bare serve'
ps -o pid,rss,vsz,cmd -p <pid8080>,<pid8082>
grep -E 'MemTotal|MemAvailable' /proc/meminfo

# After a restart with BARE_DISABLE_VMM=1, repeat the same three reads.
# RSS is KiB; MemAvailable is the host headroom both processes share.
```

Record idle RSS with one server, then both, then the same pair under
`BARE_DISABLE_VMM=1`. Demand paging should keep short-context RSS well below the
eager `--max-seq-len` arena.

## 9. Verification

Use the CPU-safe checks first, then the locked GPU run:

```bash
# CPU-only, no lock, no cargo:
./scripts/verify_vmm_gpu.sh --help
./scripts/verify_vmm_gpu.sh --dry-run
./scripts/verify_vmm_gpu.sh --dry-run --only cuda

# On the GB10, serialized behind the shared flock (CONTRIBUTING.md rule):
./scripts/verify_vmm_gpu.sh                 # refuses (exit 1) while `bare serve` is live
./scripts/verify_vmm_gpu.sh --allow-live-serve
```

Targets:

- `cuda` -> `cargo test -p bare-cuda --lib vmm::tests::vmm_gpu_ --locked -- --ignored --nocapture`
- `qwen4` -> `qwen4_v2::tests::qwen4_hybrid_adapter_gpu_roundtrip` twice (VMM on, then
  `BARE_DISABLE_VMM=1`), needs `QWEN4_SYNTH_DIR` (default `/tmp/qwen4-synth`)
- `muse` -> `muse_glimmer::v2_adapter::tests::muse_hybrid_adapter_gpu_roundtrip` twice
  (VMM on, then `BARE_DISABLE_VMM=1`), needs `MUSE_GLIMMER_DIR`
- `qwen35` / `inkling2` / `qwen3_moe` -> optional Wave 2 runner targets; skipped in
  `all` when `BARE_QWEN35_MODEL`, `BARE_MODEL_DIR`, or `BARE_QWEN3_MODEL_DIR` is unset

Every executed command runs under `flock -x /tmp/bare-gpu.lock`, so the runner coexists
with `scripts/verify_bssd_v2_gpu.sh` on the same machine. Exit codes: `0` all checks ran
or were skipped with a reason, `1` a live `bare serve` holds the GPU and neither
`--dry-run` nor `--allow-live-serve` was given, `2` bad arguments.
