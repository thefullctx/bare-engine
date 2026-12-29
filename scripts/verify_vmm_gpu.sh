#!/usr/bin/env bash
# Verification runner for the CUDA VMM demand-paged KV slab tests on GB10.
#
# The GPU tests are `#[ignore]`d, so this runner is the supported way to execute them.
# It mirrors scripts/verify_bssd_v2_gpu.sh and serializes GPU work behind the shared
# flock file documented in CONTRIBUTING.md (`flock /tmp/bare-gpu.lock <cmd>`).
set -euo pipefail
export PATH="$HOME/.cargo/bin:/usr/local/cuda/bin:$PATH"

LOCK_FILE="/tmp/bare-gpu.lock"
DRY_RUN=0
ALLOW_LIVE=0
ONLY="all"
QWEN4_DIR_DEFAULT="/tmp/qwen4-synth"

usage() {
  cat <<'EOF'
USAGE
  scripts/verify_vmm_gpu.sh [--dry-run] [--allow-live-serve]
                            [--only cuda|qwen4|muse|all]
                            [--lock-file <path>]

FLAGS
  --dry-run             Print the planned checks and commands, then exit 0 without
                        taking the lock or running cargo.
  --allow-live-serve    Continue even when a live `bare serve` holds the GPU.
  --only <name>         Run one target: cuda, qwen4, muse, or all (default: all).
  --lock-file <path>    flock file for GPU serialization (default: /tmp/bare-gpu.lock).
  -h, --help            Show this help and exit 0.

ENVIRONMENT
  QWEN4_SYNTH_DIR     Synthetic Qwen4 dir (default /tmp/qwen4-synth).
  MUSE_GLIMMER_DIR    Muse Glimmer model dir (required for the muse target).
  BARE_DISABLE_VMM    Engine kill-switch for the VMM path (truthy: 1, true, yes, on).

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
  cuda|qwen4|muse|all) ;;
  *) die "--only must be one of cuda, qwen4, muse, all (got: $ONLY)" ;;
esac

if [[ "$DRY_RUN" == "1" ]]; then
  echo "mode: dry-run (no lock, no cargo)"
else
  echo "mode: execute (flock -x $LOCK_FILE)"
fi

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
  if [[ "$DRY_RUN" == "1" ]]; then
    printf '  [%s] plan: %s\n' "$label" "$*"
  else
    printf '  [%s] run:  %s\n' "$label" "$*"
    flock -x "$LOCK_FILE" "$@"
  fi
}

skip() {
  printf '  [%s] SKIP: %s\n' "$1" "$2"
}

# --- targets -----------------------------------------------------------------------
target_cuda() {
  echo "target cuda: VMM slab allocator GPU tests"
  run_cmd cuda cargo test -p bare-cuda --lib \
    vmm::tests::vmm_gpu_ --locked -- --ignored --nocapture
}

target_qwen4() {
  echo "target qwen4: Qwen4 hybrid adapter GPU roundtrip (VMM on, then off)"
  local dir="${QWEN4_SYNTH_DIR:-$QWEN4_DIR_DEFAULT}"
  if [[ ! -d "$dir" ]]; then
    skip qwen4 "no model dir at $dir (set QWEN4_SYNTH_DIR)"
    return 0
  fi
  run_cmd qwen4-vmm-on env QWEN4_SYNTH_DIR="$dir" cargo test -p bare-model --lib \
    qwen4_v2::tests::qwen4_hybrid_adapter_gpu_roundtrip --locked -- --ignored --nocapture
  run_cmd qwen4-vmm-off env QWEN4_SYNTH_DIR="$dir" BARE_DISABLE_VMM=1 cargo test -p bare-model --lib \
    qwen4_v2::tests::qwen4_hybrid_adapter_gpu_roundtrip --locked -- --ignored --nocapture
}

target_muse() {
  echo "target muse: Muse Glimmer hybrid adapter GPU roundtrip (VMM on, then off)"
  if [[ -z "${MUSE_GLIMMER_DIR:-}" ]]; then
    skip muse "MUSE_GLIMMER_DIR is not set"
    return 0
  fi
  run_cmd muse-vmm-on cargo test -p bare-model --lib \
    muse_glimmer::v2_adapter::tests::muse_hybrid_adapter_gpu_roundtrip --locked -- --ignored --nocapture
  run_cmd muse-vmm-off env BARE_DISABLE_VMM=1 cargo test -p bare-model --lib \
    muse_glimmer::v2_adapter::tests::muse_hybrid_adapter_gpu_roundtrip --locked -- --ignored --nocapture
}

case "$ONLY" in
  cuda) target_cuda ;;
  qwen4) target_qwen4 ;;
  muse) target_muse ;;
  all)
    target_cuda
    target_qwen4
    target_muse
    ;;
esac

echo "done"
