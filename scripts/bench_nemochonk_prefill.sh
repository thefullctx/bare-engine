#!/usr/bin/env bash
# Prefill / TTFT benchmark for NemoChonk-Nano-95B-A7B-Preview on GB10.
#
# Runs `bare bench` (local, standalone-engine form) once per requested
# prompt length and drafter mode, parses the JSON each run writes with
# --json-out, and prints a summary table. Execute mode serialises behind
# the shared flock file documented in CONTRIBUTING.md, mirroring
# scripts/verify_nemochonk_gpu.sh.
#
# Verified against crates/bare-cli/src/main.rs (bench_output) and
# crates/bare-cli/src/nemochonk_cli.rs (bench_nemochonk):
#   - `bare bench` accepts --prompt <text> and --prompt-file <path> (this
#     script passes --prompt <text> directly). It has NO --raw, NO
#     --max-tokens, and NO token-ID input. Generation length is --tokens <N>.
#     --warmup / --iters, --max-seq-len and --json-out <file> are supported.
#   - Without --chat, bench passes raw: !chat (i.e. raw=true) to
#     render_run_prompt, which does a raw Tekken encode
#     (tok.encode(prompt, true)) with no chat template. Repeated words
#     therefore tokenize deterministically; the authoritative token count
#     is the prompt_tokens field in the JSON output, not the requested
#     length (BPE merges at word boundaries can shift it by a few tokens).
#   - --drafter is parsed by parse_drafter_flag; for NemoChonk,
#     nemochonk_mtp() only accepts "mtp" (MTP on) or "none" (MTP off)
#     (Auto also means MTP on). This script maps --drafter both to two
#     runs, --drafter mtp to --drafter mtp, and --drafter none to
#     --drafter none. Never pass --drafter both to bare.
#   - --vmm-kv / --fp8-trunk exist for `bare bench`, but this script does
#     not forward them; VMM follows the engine default / BARE_DISABLE_VMM.
#   - bench_nemochonk writes a single pretty-printed JSON object via
#     --json-out containing: model, spec, fp8_trunk, prompt_tokens,
#     completion_tokens, cold_load_ms, ttft_ms, prefill_tok_s,
#     decode_tok_s, mtp_mean_accepted, output_hash, vmm_committed_bytes,
#     vmm_reserved_bytes, vmm_peak_committed_bytes, warmup, iters.
#     This script parses those fields with python3 (no jq dependency).
#
# Prompt generation: the requested length N is realised as the word
# "hello " repeated N times, written to a temp file and passed via
# --prompt. The string stays well under the 128 KiB MAX_ARG_STRLEN cap
# for --prompt at the default lengths.
set -euo pipefail
export PATH="$HOME/.cargo/bin:/usr/local/cuda/bin:$PATH"

LOCK_FILE="/tmp/bare-gpu.lock"
DRY_RUN=0
ALLOW_LIVE=0
MODEL_DIR="${NEMOCHONK_MODEL_DIR:-/home/spark/NemoChonk-Nano-95B-A7B-Preview}"
BARE_BIN=""
LENGTHS="30,128,506,2048,4052,8192"
DRAFTER="both"
GEN_TOKENS=64
WARMUP=1
ITERS=1
MAX_SEQ_LEN=16384
JSON_OUT=""

usage() {
  cat <<'EOF'
USAGE
  scripts/bench_nemochonk_prefill.sh [--dry-run] [--allow-live-serve]
                                     [--model-dir <path>] [--bare-bin <path>]
                                     [--lengths <csv>] [--drafter <both|none|mtp>]
                                     [--gen-tokens <n>] [--warmup <n>]
                                     [--iters <n>] [--max-seq-len <n>]
                                     [--json-out <path>] [--lock-file <path>]

FLAGS
  --dry-run             Print the planned commands and exit 0 without
                        taking the lock, running bare/cargo, or requiring
                        the model dir or bare binary to exist.
  --allow-live-serve    Continue even when a live `bare serve` holds the GPU.
  --model-dir <path>    NemoChonk model dir (default: /home/spark/NemoChonk-Nano-95B-A7B-Preview,
                        or $NEMOCHONK_MODEL_DIR).
  --bare-bin <path>     bare binary (default: `bare` in $PATH, else
                        ./target/release/bare).
  --lengths <csv>       Target prompt lengths, comma-separated
                        (default: 30,128,506,2048,4052,8192). Each length
                        is realised as the word "hello " repeated that
                        many times via --prompt; the actual prompt_tokens
                        is taken from the bench JSON output.
  --drafter <mode>      both (default: run --drafter none, then --drafter mtp),
                        none, or mtp. `bare bench` itself only accepts
                        mtp or none for NemoChonk.
  --gen-tokens <n>      Generation length, passed as --tokens (default: 64).
  --warmup <n>          Warmup iterations, passed as --warmup (default: 1).
  --iters <n>           Measured iterations, passed as --iters (default: 1).
  --max-seq-len <n>     Passed as --max-seq-len (default: 16384).
  --json-out <path>     Optional combined JSON array of all run results
                        (each entry is the bare bench --json-out object,
                        plus requested_length and mode).
  --lock-file <path>    flock file for GPU serialization (default: /tmp/bare-gpu.lock).
  -h, --help            Show this help and exit 0.

NOTES
  `bare bench` has no --prompt-file, --raw, --max-tokens, or token-ID
  input; prompts are passed as --prompt text and, without --chat, are
  raw Tekken-encoded. --vmm-kv / --fp8-trunk are not forwarded.
  Results are parsed with python3 (no jq dependency).

EXIT CODES
  0  help, dry-run, or completed run
  1  a live `bare serve` holds the GPU and neither --dry-run nor --allow-live-serve was given,
     or a runtime check (model dir, bare binary, python3, bench run) failed
  2  bad arguments
EOF
}

die() {
  echo "error: $1" >&2
  usage >&2
  exit 2
}

is_positive_int() {
  [[ "$1" =~ ^[0-9]+$ ]] && [[ $((10#$1)) -gt 0 ]]
}

is_nonnegative_int() {
  [[ "$1" =~ ^[0-9]+$ ]]
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) DRY_RUN=1 ;;
    --allow-live-serve) ALLOW_LIVE=1 ;;
    --model-dir)
      [[ $# -ge 2 ]] || die "--model-dir needs a value"
      MODEL_DIR="$2"
      shift
      ;;
    --bare-bin)
      [[ $# -ge 2 ]] || die "--bare-bin needs a value"
      BARE_BIN="$2"
      shift
      ;;
    --lengths)
      [[ $# -ge 2 ]] || die "--lengths needs a value"
      LENGTHS="$2"
      shift
      ;;
    --drafter)
      [[ $# -ge 2 ]] || die "--drafter needs a value"
      DRAFTER="$2"
      shift
      ;;
    --gen-tokens)
      [[ $# -ge 2 ]] || die "--gen-tokens needs a value"
      GEN_TOKENS="$2"
      shift
      ;;
    --warmup)
      [[ $# -ge 2 ]] || die "--warmup needs a value"
      WARMUP="$2"
      shift
      ;;
    --iters)
      [[ $# -ge 2 ]] || die "--iters needs a value"
      ITERS="$2"
      shift
      ;;
    --max-seq-len)
      [[ $# -ge 2 ]] || die "--max-seq-len needs a value"
      MAX_SEQ_LEN="$2"
      shift
      ;;
    --json-out)
      [[ $# -ge 2 ]] || die "--json-out needs a value"
      JSON_OUT="$2"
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

case "$DRAFTER" in
  both|none|mtp) ;;
  *) die "--drafter must be one of both, none, mtp (got: $DRAFTER)" ;;
esac

is_positive_int "$GEN_TOKENS" || die "--gen-tokens must be a positive integer (got: $GEN_TOKENS)"
is_nonnegative_int "$WARMUP" || die "--warmup must be a non-negative integer (got: $WARMUP)"
is_positive_int "$ITERS" || die "--iters must be a positive integer (got: $ITERS)"
is_positive_int "$MAX_SEQ_LEN" || die "--max-seq-len must be a positive integer (got: $MAX_SEQ_LEN)"

# Validate --lengths: non-empty CSV of positive integers.
[[ -n "$LENGTHS" ]] || die "--lengths must not be empty"
IFS=',' read -ra LENGTH_ARR <<<"$LENGTHS"
[[ ${#LENGTH_ARR[@]} -gt 0 ]] || die "--lengths must not be empty"
for len in "${LENGTH_ARR[@]}"; do
  is_positive_int "$len" || die "--lengths entries must be positive integers (got: '$len' in '$LENGTHS')"
done

if [[ -z "$BARE_BIN" ]]; then
  if command -v bare >/dev/null 2>&1; then
    BARE_BIN="bare"
  elif [[ -x ./target/release/bare ]]; then
    BARE_BIN="./target/release/bare"
  else
    BARE_BIN="bare"
  fi
fi

if [[ "$DRAFTER" == "both" ]]; then
  MODES=(none mtp)
else
  MODES=("$DRAFTER")
fi

if [[ "$DRY_RUN" == "1" ]]; then
  echo "mode: dry-run (no lock, no bare, no cargo)"
else
  echo "mode: execute (flock -x $LOCK_FILE)"
fi
echo "model-dir: $MODEL_DIR"
echo "bare-bin: $BARE_BIN"
echo "lengths: $LENGTHS"
echo "drafter: $DRAFTER (modes: ${MODES[*]})"
echo "gen-tokens: $GEN_TOKENS warmup: $WARMUP iters: $ITERS max-seq-len: $MAX_SEQ_LEN"
if [[ -n "$JSON_OUT" ]]; then
  echo "json-out: $JSON_OUT"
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

if [[ "$DRY_RUN" == "1" ]]; then
  echo "note: prompt for length N is the word 'hello ' repeated N times, passed via --prompt"
  echo "note: bare bench has no --prompt-file/--raw/--max-tokens; without --chat the prompt is raw Tekken-encoded"
  echo "note: actual prompt_tokens is reported from the bench JSON output, not assumed equal to N"
  for len in "${LENGTH_ARR[@]}"; do
    for mode in "${MODES[@]}"; do
      echo "== length $len mode $mode =="
      printf '  [dry-run]'
      printf ' %q' "$BARE_BIN" bench "$MODEL_DIR" \
        --prompt "<prompt: 'hello ' x $len>" \
        --tokens "$GEN_TOKENS" --warmup "$WARMUP" --iters "$ITERS" \
        --max-seq-len "$MAX_SEQ_LEN" --drafter "$mode" \
        --json-out "<tmp>/bench-${len}-${mode}.json"
      printf '\n'
    done
  done
  echo "dry-run complete: no lock taken, no bare run"
  exit 0
fi

# --- execute mode -------------------------------------------------------------------
if [[ ! -d "$MODEL_DIR" ]]; then
  echo "error: model dir not found: $MODEL_DIR" >&2
  exit 1
fi
if [[ "$BARE_BIN" == */* ]]; then
  [[ -x "$BARE_BIN" ]] || { echo "error: bare binary not executable: $BARE_BIN" >&2; exit 1; }
else
  command -v "$BARE_BIN" >/dev/null 2>&1 || { echo "error: bare binary not found in PATH: $BARE_BIN" >&2; exit 1; }
fi
command -v python3 >/dev/null 2>&1 || { echo "error: python3 is required to parse bench JSON" >&2; exit 1; }
if [[ -n "$JSON_OUT" ]]; then
  mkdir -p "$(dirname "$JSON_OUT")"
  printf '[]\n' >"$JSON_OUT"
fi

WORKDIR="$(mktemp -d "${TMPDIR:-/tmp}/bench_nemochonk_prefill.XXXXXX")"
trap 'rm -rf "$WORKDIR"' EXIT

SUMMARY_ROWS=()
for len in "${LENGTH_ARR[@]}"; do
  for mode in "${MODES[@]}"; do
    prompt_file="$WORKDIR/prompt-${len}-${mode}.txt"
    tmp_json="$WORKDIR/bench-${len}-${mode}.json"
    # Deterministic synthetic prompt: "hello " repeated N times.
    python3 -c 'import sys; sys.stdout.write("hello " * int(sys.argv[1]))' "$len" >"$prompt_file"
    prompt="$(cat "$prompt_file")"
    echo "== length $len mode $mode =="
    echo "  [run] flock -x $LOCK_FILE $BARE_BIN bench $MODEL_DIR --prompt <'hello ' x $len> --tokens $GEN_TOKENS --warmup $WARMUP --iters $ITERS --max-seq-len $MAX_SEQ_LEN --drafter $mode --json-out $tmp_json"
    flock -x "$LOCK_FILE" "$BARE_BIN" bench "$MODEL_DIR" \
      --prompt "$prompt" \
      --tokens "$GEN_TOKENS" --warmup "$WARMUP" --iters "$ITERS" \
      --max-seq-len "$MAX_SEQ_LEN" --drafter "$mode" \
      --json-out "$tmp_json"
    # Parse the exact bench_nemochonk JSON fields with python3 (no jq).
    # Prints one summary row; also appends an enriched record to the
    # combined --json-out array when requested.
    row="$(python3 - "$tmp_json" "$mode" "$len" "$JSON_OUT" <<'PYEOF'
import json, sys
path, mode, requested, combined = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
with open(path) as fh:
    data = json.load(fh)
for key in ("prompt_tokens", "ttft_ms", "prefill_tok_s", "decode_tok_s",
            "mtp_mean_accepted", "output_hash", "vmm_committed_bytes"):
    if key not in data:
        sys.exit(f"error: bench JSON {path} missing field {key!r}")
print(f"{data['prompt_tokens']} | {mode} | {float(data['ttft_ms']):.2f} | "
      f"{float(data['prefill_tok_s']):.2f} | {float(data['decode_tok_s']):.2f} | "
      f"{float(data['mtp_mean_accepted']):.2f} | {data['output_hash']}")
if combined:
    record = dict(data)
    record["requested_length"] = requested
    record["mode"] = mode
    with open(combined) as fh:
        rows = json.load(fh)
    rows.append(record)
    with open(combined, "w") as fh:
        json.dump(rows, fh, indent=2)
        fh.write("\n")
PYEOF
)"
    SUMMARY_ROWS+=("$row")
  done
done

echo
echo "Prompt | Mode | TTFT (ms) | Prefill (tok/s) | Decode (tok/s) | Acc/Rd | Hash"
for row in "${SUMMARY_ROWS[@]}"; do
  echo "$row"
done
if [[ -n "$JSON_OUT" ]]; then
  echo "combined JSON: $JSON_OUT"
fi
echo "bench_nemochonk_prefill: done"
