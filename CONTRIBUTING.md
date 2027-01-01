# Contributing to BARE

BARE is a single-target engine: Rust + the CUDA Driver API on NVIDIA GB10
(`sm_121a`, DGX Spark). Every change must keep these invariants:

- `cargo clippy --workspace --all-targets --locked -- -D warnings` is clean (zero warnings).
- `cargo test --workspace --locked` passes on a GB10 (GPU tests included).
- No quality regressions. BARE EXACT, the default, is bit-for-bit identical to
  the pinned reference: `qwen4_pinned_engine_digests` (in `cargo test`) and
  `python3 scripts/bare_reference.py check` must both pass unchanged. EXACT never
  lowers precision or approximates. BARE FAST (`--mode fast`, opt-in) permits
  deterministic reordered tensor-core kernels, and opt-in dynamic block- or
  row-scaled activation quantization that matches native `sm_121a` weight formats
  (`W8A8` FP8/MXFP8, `W4A4` MXFP4), with FP32 accumulation and no fast-math
  approximations. Each FAST kernel needs its own pins and quality limits fixed
  before measuring. EXACT pins change only with `record --force --reason`, and
  the PR says why.
- No speed regressions: include before/after numbers for hot paths, from
  `python3 scripts/bare_reference.py ab` (interleaved A B B A, identical output).
- `crates/bare-server` stays free of CUDA and `bare-model` (serde + serde_json only, plus `libloading` on Linux).
- Run GPU work under `flock /tmp/bare-gpu.lock <cmd>` on shared machines.

## Licensing

Read the [BARE Community License 1.0](LICENSE) before contributing. It
incorporates PolyForm Noncommercial 1.0.0 and adds a restriction on sales,
including sales of renamed forks. Only submit work you have permission to
share under these terms. Identify any third-party code and its license in
your pull request. A separate agreement may be needed for commercial
licensing of your contribution.

## Path A: A recipe for an existing architecture

Use this when a checkpoint or fine-tune already loads with a supported
`model_type`: `qwen4_moe`, `inkling2_loop` (Inkling-2 looped MoE, optional DSpark/DFlash2
drafters), `qwen3_moe` (Qwen3 MoE, NVFP4), `qwen3_5`, `muse_glimmer`, or `nemochonk`.

1. Check it loads: `bare inspect <model>`. If `model_type` or tensor names
   differ, this is Path B instead.
2. Copy [`recipes/TEMPLATE.md`](recipes/TEMPLATE.md) to
   `recipes/<checkpoint-slug>.md` and fill in every placeholder.
3. Run the template's verification checklist (inspect, deterministic and
   drafter-lossless `Output Hash`, NLL if prefill modes differ, HTTP smoke test)
   and paste the outputs in the PR description.
4. Link the recipe from the README's model list if it is a new public checkpoint.

## Path B: Wiring a new `model_type`

1. **Kernels (`crates/bare-cuda`).** Add or reuse kernels in `kernels/*.cu`;
   they are compiled only for `-gencode=arch=compute_121a,code=sm_121a`
   (`build.rs` fails loudly otherwise). Expose typed launch wrappers in
   `src/*_kernels.rs`, document any `unsafe impl Send/Sync` with a `// SAFETY:`
   comment, and add bit-exactness / reference checks to `tests/kbench.rs`.
2. **Engine (`crates/bare-model`).** Parse `config.json` / `hf_quant_config.json`,
   bind safetensors zero-copy (`SafetensorsArchive`), and implement
   `BareModelEngine` (prefill, decode step, logits, prefix reuse). Register the
   `model_type` string in `ModelKind::detect_json` (`model_engine.rs`) and route
   it in `bare-cli` (`run`, `bench`, `serve`, `inspect`).
3. **Memory sizing.** Size every allocation through `MemoryGuard`
   (`crates/bare-runtime`): weights + KV + scratch must fit the 128 GB profile and
   `--max-mem-gb 64`, and `bare inspect` must report the budget.
4. **Lossless parity.** Show greedy-token parity (or a mean next-token NLL within
   noise) against a reference implementation on fixed prompts, identical
   `Output Hash` across repeated runs, and drafter on/off parity if speculative
   decoding is wired. Add a recipe (Path A) for the first supported checkpoint.

## Pull requests

- One topic per PR; describe what changed, how it was verified (commands and
  output), and any benchmark deltas.
- Keep secrets out of commits (`.env`, keys, model tokens). `dist/` and `target/`
  are build outputs and stay untracked.
