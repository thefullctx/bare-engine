#!/usr/bin/env bash
# Verification runner for the ignored `.bssd` v2 checkpoint tests on GB10.
#
# The GPU tests are `#[ignore]`d, so this runner is the supported way to execute them.
# It runs nothing but those tests, and it serializes GPU work behind the shared flock
# file documented in CONTRIBUTING.md (`flock /tmp/bare-gpu.lock <cmd>`).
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
  scripts/verify_bssd_v2_gpu.sh [--dry-run] [--allow-live-serve]
                               [--only qwen4|muse|qwen35|inkling2|qwen3_moe|all]
                               [--lock-file <path>]

FLAGS
  --dry-run             Print the planned checks and commands, then exit 0 without
                        taking the lock or running cargo.
  --allow-live-serve    Continue even when a live `bare serve` holds the GPU.
  --only <name>         Run one target: qwen4, muse, qwen35, inkling2, qwen3_moe,
                        or all (default: all).
  --lock-file <path>    flock file for GPU serialization (default: /tmp/bare-gpu.lock).
  -h, --help            Show this help and exit 0.

ENVIRONMENT
  QWEN4_SYNTH_DIR          Synthetic Qwen4 dir (default /tmp/qwen4-synth).
  MUSE_GLIMMER_DIR         Muse Glimmer model dir (required for the muse target).
  MUSE_GLIMMER_ASSISTANT   DFlash-2 drafter dir for the muse end-to-end test.
  BARE_QWEN35_MODEL        Qwen3.5 model dir (alias: QWEN35_DIR).
  BARE_QWEN35_DFLASH2      Optional DFlash-2 drafter dir for Qwen3.5.
  BARE_QWEN35_SOLOSPEC     Optional SoloSpec drafter dir for Qwen3.5.
  BARE_MODEL_DIR           Inkling-2 Loop model dir (alias: INKLING_DIR).
  BARE_QWEN3_MODEL_DIR     Qwen3-MoE model dir (alias: QWEN3_MOE_DIR).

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
  qwen4|muse|qwen35|inkling2|qwen3_moe|all) ;;
  *) die "--only must be one of qwen4, muse, qwen35, inkling2, qwen3_moe, all (got: $ONLY)" ;;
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
target_qwen4() {
  echo "target qwen4: .bssd v2 hybrid adapter GPU roundtrip"
  local dir="${QWEN4_SYNTH_DIR:-$QWEN4_DIR_DEFAULT}"
  if [[ ! -d "$dir" ]]; then
    skip qwen4 "no model dir at $dir (set QWEN4_SYNTH_DIR)"
    return 0
  fi
  run_cmd qwen4 cargo test -p bare-model --lib \
    qwen4_v2::tests::qwen4_hybrid_adapter_gpu_roundtrip --locked -- --ignored --nocapture
}

target_muse() {
  echo "target muse: Muse Glimmer v2 adapter + end-to-end SSD restore"
  if [[ -z "${MUSE_GLIMMER_DIR:-}" ]]; then
    skip muse "MUSE_GLIMMER_DIR is not set"
    return 0
  fi
  run_cmd muse-adapter cargo test -p bare-model --lib \
    muse_glimmer::v2_adapter::tests::muse_hybrid_adapter_gpu_roundtrip --locked -- --ignored --nocapture
  if [[ -z "${MUSE_GLIMMER_ASSISTANT:-}" ]]; then
    skip muse-e2e "MUSE_GLIMMER_ASSISTANT is not set (drafter dir for the end-to-end test)"
  else
    run_cmd muse-e2e cargo test -p bare-cli --bin bare \
      muse_glimmer_cli::tests::muse_glimmer_e2e_tools_json_and_ssd_restore --locked -- --ignored --nocapture
    run_cmd muse-boundary cargo test -p bare-cli --bin bare \
      muse_glimmer_cli::tests::muse_glimmer_e2e_ssd_restart_without_the_reasoning --locked -- --ignored --nocapture
  fi
}

target_qwen35() {
  echo "target qwen35: Qwen3.5 v2 adapter + SSD restart"
  local dir="${BARE_QWEN35_MODEL:-${QWEN35_DIR:-}}"
  if [[ -z "$dir" ]]; then
    skip qwen35 "BARE_QWEN35_MODEL (or QWEN35_DIR) is not set"
    return 0
  fi
  run_cmd qwen35-adapter env BARE_QWEN35_MODEL="$dir" cargo test -p bare-model --lib \
    qwen35::v2_adapter::tests::qwen35_hybrid_adapter_gpu_roundtrip --locked -- --ignored --nocapture
  run_cmd qwen35-ssd-restart env BARE_QWEN35_MODEL="$dir" cargo test -p bare-cli --bin bare \
    qwen35_cli::tests::qwen35_ssd_restart --locked -- --ignored --nocapture
}

target_inkling2() {
  echo "target inkling2: Inkling-2 Loop v2 adapter GPU roundtrip"
  local dir="${BARE_MODEL_DIR:-${INKLING_DIR:-}}"
  if [[ -z "$dir" ]]; then
    skip inkling2 "BARE_MODEL_DIR (or INKLING_DIR) is not set"
    return 0
  fi
  run_cmd inkling2 env BARE_MODEL_DIR="$dir" cargo test -p bare-model --lib \
    inkling2_v2::tests::gpu_roundtrip --locked -- --ignored --nocapture
}

target_qwen3_moe() {
  echo "target qwen3_moe: Qwen3-MoE v2 adapter GPU roundtrip"
  local dir="${BARE_QWEN3_MODEL_DIR:-${QWEN3_MOE_DIR:-}}"
  if [[ -z "$dir" ]]; then
    skip qwen3_moe "BARE_QWEN3_MODEL_DIR (or QWEN3_MOE_DIR) is not set"
    return 0
  fi
  run_cmd qwen3_moe env BARE_QWEN3_MODEL_DIR="$dir" cargo test -p bare-model --lib \
    qwen3_moe_v2::tests::gpu_roundtrip --locked -- --ignored --nocapture
}

case "$ONLY" in
  qwen4) target_qwen4 ;;
  muse) target_muse ;;
  qwen35) target_qwen35 ;;
  inkling2) target_inkling2 ;;
  qwen3_moe) target_qwen3_moe ;;
  all)
    target_qwen4
    target_muse
    target_qwen35
    target_inkling2
    target_qwen3_moe
    ;;
esac

echo "done"
