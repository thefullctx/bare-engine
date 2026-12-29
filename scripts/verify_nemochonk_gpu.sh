#!/usr/bin/env bash
# Verification runner for NemoChonk-Nano-95B-A7B-Preview on GB10.
#
# The GPU checks are `#[ignore]`d or need a real model dir, so this runner is
# the supported way to execute them. It mirrors scripts/verify_vmm_gpu.sh and
# serializes GPU work behind the shared flock file documented in
# CONTRIBUTING.md (`flock /tmp/bare-gpu.lock <cmd>`).
set -euo pipefail
export PATH="$HOME/.cargo/bin:/usr/local/cuda/bin:$PATH"

LOCK_FILE="/tmp/bare-gpu.lock"
DRY_RUN=0
ALLOW_LIVE=0
ONLY="all"
MODEL_DIR="${NEMOCHONK_MODEL_DIR:-/home/spark/NemoChonk-Nano-95B-A7B-Preview}"

usage() {
  cat <<'EOF'
USAGE
  scripts/verify_nemochonk_gpu.sh [--dry-run] [--allow-live-serve]
                                  [--only synth|real|mtp|vmm|checkpoints|serve|all]
                                  [--model-dir <path>] [--lock-file <path>]

FLAGS
  --dry-run             Print the planned checks and commands, then exit 0 without
                        taking the lock or running cargo.
  --allow-live-serve    Continue even when a live `bare serve` holds the GPU.
  --only <name>         Run one target: synth, real, mtp, vmm, checkpoints,
                        serve, or all (default: all).
  --model-dir <path>    NemoChonk model dir (default: /home/spark/NemoChonk-Nano-95B-A7B-Preview,
                        or $NEMOCHONK_MODEL_DIR).
  --lock-file <path>    flock file for GPU serialization (default: /tmp/bare-gpu.lock).
  -h, --help            Show this help and exit 0.

ENVIRONMENT
  NEMOCHONK_MODEL_DIR   Model dir (alias for --model-dir).
  BARE_DISABLE_VMM      Engine kill-switch for the VMM path (truthy: 1, true, yes, on).

EXIT CODES
  0  every planned check ran, or was skipped with a printed reason
  1  a live `bare serve` holds the GPU and neither --dry-run nor --allow-live-serve was given
  2  bad arguments
EOF
}

die() {
  echo "error: $1" >&2
  usage >&2
  exit 2
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) DRY_RUN=1 ;;
    --allow-live-serve) ALLOW_LIVE=1 ;;
    --only)
      [[ $# -ge 2 ]] || die "--only needs a value"
      ONLY="$2"
      shift
      ;;
    --model-dir)
      [[ $# -ge 2 ]] || die "--model-dir needs a value"
      MODEL_DIR="$2"
      shift
      ;;
    --lock-file)
      [[ $# -ge 2 ]] || die "--lock-file needs a value"
      LOCK_FILE="$2"
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *) die "unknown argument: $1" ;;
  esac
  shift
done

case "$ONLY" in
  synth|real|mtp|vmm|checkpoints|serve|all) ;;
  *) die "--only must be one of synth, real, mtp, vmm, checkpoints, serve, all (got: $ONLY)" ;;
esac

if [[ "$DRY_RUN" == "1" ]]; then
  echo "mode: dry-run (no lock, no cargo)"
else
  echo "mode: execute (flock -x $LOCK_FILE)"
fi
echo "model-dir: $MODEL_DIR"

# --- safety guard: the GPU is single-owner, so a live server means contention -------
live="$(pgrep -af 'bare serve' || true)"
if [[ -n "$live" ]]; then
  echo "safety: live bare serve process(es) detected:"
  while IFS= read -r line; do
    [[ -n "$line" ]] && echo "  $line"
  done <<<"$live"
  if [[ "$DRY_RUN" == "0" && "$ALLOW_LIVE" == "0" ]]; then
    echo "safety: refusing to touch the GPU while a server is live; stop it or pass --allow-live-serve" >&2
    exit 1
  fi
  if [[ "$DRY_RUN" == "1" && "$ALLOW_LIVE" == "1" ]]; then
    echo "safety: --dry-run --allow-live-serve -> plan printed, nothing executed"
  elif [[ "$DRY_RUN" == "1" ]]; then
    echo "safety: --dry-run -> live server noted, plan printed, nothing executed"
  else
    echo "safety: --allow-live-serve -> continuing over the live server"
  fi
else
  echo "safety: no live bare serve process detected"
fi

run_cmd() {
  local label="$1"
  shift
  echo "== $label =="
  if [[ "$DRY_RUN" == "1" ]]; then
    printf '  [dry-run]'
    printf ' %q' "$@"
    printf '\n'
    return 0
  fi
  echo "  [run] $*"
  flock -x "$LOCK_FILE" "$@"
}

want() {
  [[ "$ONLY" == "all" || "$ONLY" == "$1" ]]
}

# synth: GB10 GPU kernel / CUDA layout tests (#[ignore]d, run serially).
if want synth; then
  run_cmd "synth: bare-cuda nemochonk GPU tests" \
    cargo test -p bare-cuda --lib --locked nemochonk -- --ignored --test-threads=1
  run_cmd "synth: bare-model nemochonk_cuda GPU tests" \
    cargo test -p bare-model --lib --locked nemochonk_cuda -- --ignored --test-threads=1
fi

# real: inspect the real model dir and parse its params.json.
if want real; then
  if [[ "$DRY_RUN" == "1" ]]; then
    run_cmd "real: bare inspect $MODEL_DIR" cargo run -p bare-cli --locked -- inspect "$MODEL_DIR"
    echo "  [dry-run] note: parses_real_params_json_when_present reads /tmp/nemochonk-meta/params.json when present"
  elif [[ -d "$MODEL_DIR" ]]; then
    run_cmd "real: bare inspect $MODEL_DIR" cargo run -p bare-cli --locked -- inspect "$MODEL_DIR"
    echo "  note: parses_real_params_json_when_present reads /tmp/nemochonk-meta/params.json when present"
  else
    echo "== real: skipped (model dir not found: $MODEL_DIR) =="
  fi
fi

# mtp: MTP / speculation GPU tests (#[ignore]d, run serially).
if want mtp; then
  run_cmd "mtp: nemochonk_mtp GPU tests" \
    cargo test -p bare-model --lib --locked nemochonk_mtp -- --ignored --test-threads=1
  run_cmd "mtp: nemochonk_engine_speculation GPU tests" \
    cargo test -p bare-model --lib --locked nemochonk_engine_speculation -- --ignored --test-threads=1
fi

# vmm: VMM KV GPU tests (#[ignore]d, run serially).
if want vmm; then
  run_cmd "vmm: nemochonk_kv GPU tests" \
    cargo test -p bare-model --lib --locked nemochonk_kv::tests::gpu_ -- --ignored --test-threads=1
fi

# checkpoints: NemoChonk engine checkpoint GPU tests (#[ignore]d, run serially).
if want checkpoints; then
  run_cmd "checkpoints: nemochonk_engine_checkpoints GPU tests" \
    cargo test -p bare-model --lib --locked nemochonk_engine_checkpoints -- --ignored --test-threads=1
fi

# serve: smoke-serve the real model with the recommended sampling defaults.
if want serve; then
  if [[ "$DRY_RUN" == "1" ]]; then
    run_cmd "serve: bare serve $MODEL_DIR (recommended defaults)" \
      cargo run -p bare-cli --locked -- serve "$MODEL_DIR" \
        --default-temperature 1.0 --default-top-p 1.0 --default-min-p 0.005
  elif [[ -d "$MODEL_DIR" ]]; then
    run_cmd "serve: bare serve $MODEL_DIR (recommended defaults)" \
      cargo run -p bare-cli --locked -- serve "$MODEL_DIR" \
        --default-temperature 1.0 --default-top-p 1.0 --default-min-p 0.005
  else
    echo "== serve: skipped (model dir not found: $MODEL_DIR) =="
  fi
fi

if [[ "$DRY_RUN" == "1" ]]; then
  echo "dry-run complete: no lock taken, no cargo run"
else
  echo "verify_nemochonk_gpu: all planned checks done"
fi
