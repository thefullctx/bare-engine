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

## 6. Model coverage

Per-plane geometry is planned in `crates/bare-model/src/kv_slab.rs`
(`KvSlabLayout` constructors); the six served families split as follows:

| Family | KV slab path | Paging |
| --- | --- | --- |
| **Qwen4-MoE** | Single-lane QSA planes (K, V, and indexer `block_keys` per QSA layer, `qwen4_single_lane`) and `Qwen4PagedKvPool` (`qwen4_paged_pool`: one K and one V slab per QSA layer, indexed by ascending physical page) | Demand-paged |
| **Muse Glimmer** | Single-lane and multi-lane BF16 global KV (`muse_glimmer_global`, `2 * 13` planes); local SWA rings stay in the eager arena | Demand-paged (BF16); `--nvfp4-kv` commits upfront |
| **Qwen3-MoE** | Contiguous per-layer K/V (`qwen3_moe`) | Demand-paged |
| **Inkling-2 Loop** | Contiguous heterogeneous per-layer K/V (`inkling2`) and `PagedKvPool` (`crates/bare-model/src/paged_batch.rs`, 64-token pages) | Demand-paged |
| **Qwen3.5** | Stays eager | Eager |
| **NemoChonk-Nano-95B-A7B** | 8 DSA FP8 `fp8_ds_mla` KV planes (`528 B/tok` each) + 8 FP8 indexer K planes (`132 B/tok` each) = `5,280 B/tok` on `VmmSlabGroup` (`+ 1,156 B/tok` optional MTP BF16 KV + FP8 indexer); 32 Gated DeltaProduct fixed states (`~27.1 MiB`) | Demand-paged (`--vmm-kv`, `--vmm-shrink`) |

NemoChonk's paged planes are built by `NemoChonkKvSlabs::allocate` in
`crates/bare-model/src/nemochonk_kv.rs` (one `BudgetedKvSlabs` over a
`VmmSlabGroup`, `initial_bytes = 0`); the 32 GDP conv+SSM states are fixed
eager buffers, not demand-paged. Verify with
`scripts/verify_nemochonk_gpu.sh` (`--only vmm`).

Qwen3.5 stays eager because its kernels index a single flat KV base pointer with a
layer stride, so there is no set of independent per-plane reservations to demand-page.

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
| `--vmm-kv` | Force-enable VMM KV slabs; overrides `BARE_DISABLE_VMM` |
| `--no-vmm-kv` | Disable VMM KV slabs (eager `cuMemAlloc_v2` path) |
| `--vmm-shrink` | Shrink VMM KV slabs on reset: releases unused 2 MiB physical granules back to the OS for per-lane / single-lane contiguous VMM slabs (Qwen4 single-lane, Muse BF16 single/multi-lane, Qwen3-MoE, Inkling-2 contiguous, NemoChonk). Muse `--nvfp4-kv` split-scale planes and shared multi-lane paged pools stay mapped. `bare_vmm_peak_committed_bytes` stays at peak after a shrink. |
| `BARE_VMM_SHRINK=1` | Same shrink-on-reset behaviour as `--vmm-shrink`. Truthy values match `BARE_DISABLE_VMM` (`1`, `true`, `yes`, `on`, case-insensitive). |
| `BARE_DISABLE_VMM=1` | Kill-switch in auto mode: forces the eager `cuMemAlloc_v2` path. Truthy values: `1`, `true`, `yes`, `on` (case-insensitive); anything else is falsy. An explicit `--vmm-kv` overrides it |

The flags are parsed in `crates/bare-cli/src/vmm_cli.rs`: repeated identical flags are
idempotent, and `--vmm-kv` together with `--no-vmm-kv` is a conflict error.
`bare diag` prints `VMM KV       : supported (2 MiB granule, demand-paged)`.
`bare inspect` prints the `VMM KV` section (mode, status, granularity,
reserved/committed/peak) and `GET /metrics` exposes the four `bare_vmm_*` series
across Qwen4 (single & multi-lane), Muse Glimmer (single & multi-lane),
Qwen3-MoE, and Inkling-2.

`GET /metrics` exposes four Prometheus series from `crates/bare-server/src/metrics.rs`:

- `bare_vmm_reserved_virtual_bytes` (gauge): virtual address space reserved for the slabs,
- `bare_vmm_committed_physical_bytes` (gauge): physical unified memory currently committed,
- `bare_vmm_peak_committed_bytes` (gauge): peak committed (stays high after a shrink),
- `bare_vmm_denied_total` (counter): commit requests denied by budget or headroom limits.

All VMM engines (Qwen4, Muse Glimmer, Qwen3-MoE, Inkling-2, NemoChonk)
report real budget denials from their `VmmBudgetTracker` via
`bare_vmm_denied_total`, and `--api-key` / `BARE_API_KEY` works with
`scripts/measure_vmm_rss.sh`.

## 8. GB10 RSS measurement (read-only)

`scripts/measure_vmm_rss.sh` reads process and host counters without touching the GPU:
RSS/VSZ for the live `bare serve` PIDs plus `MemTotal`/`MemAvailable` from
`/proc/meminfo`. Opt in with `--metrics` to also pull the four `bare_vmm_*` series from
`GET /metrics`, and `--json` for machine-readable output. It complements
`scripts/verify_vmm_gpu.sh` (section 9).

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

### Measured GB10 results

Side-by-side `:8080` Qwen4-35B-A3B 262K ctx + `:8082` Muse-Glimmer-1.5-30B-NVFP4
2-lane 65K ctx, `MemTotal: 121.625 GiB`, empty GPU `MemAvailable: 103.349 GiB`:

| State | MemAvailable | KV committed | DENIED |
| --- | --- | --- | --- |
| Eager (`BARE_DISABLE_VMM=1`) | 32.553 GiB | 6.783 GiB (5.156 GiB Qwen4 + 1.627 GiB Muse) | 0 / 0 |
| VMM Idle (default) | 39.465 GiB (+6.912 GiB saved vs eager) | 0.000 GiB (5.176 GiB + 1.727 GiB VA reserved) | 0 / 0 |
| VMM After 1 Turn (`max_tokens=16` each) | 38.930 GiB (+6.377 GiB saved vs eager) | 112 MiB / 0.109 GiB (60 MiB Qwen4 + 52 MiB Muse, 98.4% reduction) | 0 / 0 |

`EXACT` greedy Muse parity (`--vmm-kv` vs `--no-vmm-kv`, 128 tokens with
`--show-thinking`, `temp=0`): bit-identical 671 B
(SHA256 `fcff1eaa48562a6c0b70d2113158ba9523fd2993b6b5ceaf60152ccd736751a3`),
`15.56` vs `15.53 tok/s`.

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
