# Verification

Run the smallest check that covers your change first, then widen. CPU-only
checks never touch the GPU. GPU checks are serialized behind a lock and must
never collide with a live `bare serve`.

## CPU-only verification

Use this on CI, on a no-GPU dev machine, or while a live `bare serve` owns the
GPU. `CUDA_VISIBLE_DEVICES=""` keeps the tests off the GPU.

```bash
export PATH="$HOME/.cargo/bin:/usr/local/cuda/bin:$PATH"
CUDA_VISIBLE_DEVICES="" cargo test -p bare-server --locked
CUDA_VISIBLE_DEVICES="" cargo test -p bare-model --lib ssd_cache --locked
CUDA_VISIBLE_DEVICES="" cargo clippy --workspace --all-targets --locked -- -D warnings
python3 -m unittest discover -s scripts -p 'test_*.py'
```

On a machine without NVIDIA drivers, add `BARE_CUDA_STUBS=1` so
`crates/bare-cuda/build.rs` links against the toolkit's `libcuda.so` stub.
The resulting binaries build and link but need a real driver to run.

What each command covers:

- `cargo test -p bare-server --locked`: HTTP, scheduling, and checkpoint DTO
  logic, with no CUDA and no `bare-model` in the dependency graph.
- `cargo test -p bare-model --lib ssd_cache --locked`: the `.bssd` v2 store,
  `pins.log` recovery, and `HybridPageSource` unit tests.
- `cargo clippy --workspace --all-targets --locked -- -D warnings`: zero
  warnings across every crate and target, including tests.
- `python3 -m unittest discover -s scripts -p 'test_*.py'`: the Python
  harness scripts (`bare_checkpoint.py`, reference tooling) without a GPU.

## GB10 GPU verification

Serialize all GPU work behind `flock -x /tmp/bare-gpu.lock`. Never run these
while a live `bare serve` holds the GPU, and never share one
`--ssd-cache-dir` across two `bare serve` instances: the `.bssd` v2 store is
serialized by a single `state.lock` per directory.

```bash
flock -x /tmp/bare-gpu.lock cargo test --workspace --locked
scripts/verify_bssd_v2_gpu.sh --dry-run
scripts/verify_bssd_v2_gpu.sh --only <target>
python3 scripts/bare_reference.py check --bare target/release/bare
python3 scripts/bare_reference.py ab --baseline <old-bare> --candidate target/release/bare --case <name>
```

`bare_reference.py` runs its GPU subprocesses under `flock /tmp/bare-gpu.lock` automatically.

`scripts/verify_bssd_v2_gpu.sh` runs the ignored `.bssd` v2 GPU tests for five
model families (`qwen4`, `muse`, `qwen35`, `inkling2`, `qwen3_moe`).
NemoChonk's `.bssd` v2 GPU test runs via
`scripts/verify_nemochonk_gpu.sh --only checkpoints`. `--dry-run` prints the
planned commands without taking the lock or running cargo. `--only <target>`
runs a single target: `qwen4`, `muse`, `qwen35`, `inkling2`, or `qwen3_moe`. It
refuses to touch the GPU while a live `bare serve` holds it, unless
`--allow-live-serve` is given.

`python3 scripts/bare_reference.py check` compares greedy output hashes with
the pinned EXACT references. `python3 scripts/bare_reference.py ab` is the
interleaved A/B/B/A speed comparison of two binaries on chosen cases, with
identical output required. EXACT pins change only with
`record --force --reason`, and the change description says why.

## Common pitfalls for agents

- Never share `CARGO_TARGET_DIR` across sibling worktrees. Stale compiled test
  binaries from another worktree will run instead of your code.
- Never touch a live `bare serve` GPU process, and never point two `bare serve`
  instances at the same `--ssd-cache-dir` (see `state.lock` above).
- Narrow non-TTY terminals (fewer than 88 columns) can cause
  `bench_http_tests::ctx_sweep_is_exact_cold_median_and_exports_valid_json`
  to omit the `GPU tok/J` column. Run inside a PTY at least 88 columns wide
  (setting `COLUMNS` alone does not change the check) before treating a missing
  column as a regression.
- Never commit secrets, `dist/`, `target/`, or local checkout notes. Keep
  secrets out of commits (`.env`, keys, model tokens); `dist/` and `target/`
  are build outputs and stay untracked.
- Do not invent flags, paths, or numbers. If a command is not in
  [CONTRIBUTING.md](../../CONTRIBUTING.md), [docs/CHECKPOINTS.md](../../docs/CHECKPOINTS.md),
  or the source, verify it exists before citing it.
