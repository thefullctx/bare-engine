#!/usr/bin/env bash
# NemoChonk Wave 2 quality gate: FP8 vs BF16 verification.
#
# Compares `bare run` first-step logits and greedy outputs, plus `bare bench`
# throughput, for each requested mode against the bf16 baseline:
#
#   bf16        no FP8 flags
#   fp8-trunk   --fp8-trunk
#   fp8-gdp     --fp8-trunk --fp8-gdp          (Wave 2, see note below)
#   fp8-gdp-only --fp8-gdp                     (Wave 2, see note below)
#
# WAVE 2 NOTE: `--fp8-gdp` does NOT exist in crates/bare-cli/src/main.rs yet.
# It is planned for Wave 2. Until Wave 2 lands, `fp8-gdp` and `fp8-gdp-only`
# modes will fail at the CLI (unknown argument) and this script reports them
# as crashed modes (exit 1). The flag mapping above is what Wave 2 must
# implement: fp8-gdp passes BOTH --fp8-trunk and --fp8-gdp, fp8-trunk passes
# only --fp8-trunk, and bf16 passes neither.
#
# Verified against current main.rs / nemochonk_cli.rs:
#   bare run  <model> --prompt <text> --max-tokens <n> --max-seq-len <n>
#             --temperature 0 --drafter none [--fp8-trunk]
#             (run uses --max-tokens and --temperature; there is no --tokens
#              or --temp alias for `run`)
#   bare bench <model> --prompt <text> --tokens 64 --warmup 1 --iters 1
#             --max-seq-len <n> --drafter none [--fp8-trunk] --json-out <file>
#             (bench uses --tokens; bench_nemochonk writes JSON with
#              prefill_tok_s, decode_tok_s, ttft_ms, output_hash)
#   First-step logits: BARE_NEMOCHONK_DUMP_LOGITS=<path> makes
#   dump_first_step_logits write {"top20": [{"id": ..., "logit": ...}, ...]}.
#
# Safety: mirrors scripts/verify_nemochonk_gpu.sh. Real runs serialize behind
# `flock -x "$LOCK_FILE"` (default /tmp/bare-gpu.lock) and refuse to run while
# a live `bare serve` holds the GPU unless --allow-live-serve is given.
# --dry-run is CPU-only: no lock, no bare, no cargo, no model/binary check.
#
# Exit codes:
#   0  --help, --dry-run, or every requested mode ran (even if a mode
#      reports WARN/FAIL in the quality table)
#   1  live `bare serve` without --dry-run/--allow-live-serve, missing model
#      dir / bare binary, or a mode command crashed (non-zero bare exit)
#   2  unknown or malformed arguments
set -uo pipefail
export PATH="$HOME/.cargo/bin:/usr/local/cuda/bin:$PATH"

LOCK_FILE="/tmp/bare-gpu.lock"
DRY_RUN=0
ALLOW_LIVE=0
MODEL_DIR="${NEMOCHONK_MODEL_DIR:-/home/spark/NemoChonk-Nano-95B-A7B-Preview}"
BARE_BIN=""
BARE_BIN_SET=0
MODES_CSV="bf16,fp8-trunk,fp8-gdp"
TOKENS=128
MAX_SEQ_LEN=8192
JSON_OUT=""
NEEDLE_PASSKEY="ZEBRA-QUARTZ-7391"
WORKDIR=""

usage() {
  cat <<'EOF'
USAGE
  scripts/verify_nemochonk_fp8_quality.sh [--dry-run] [--allow-live-serve]
                                          [--model-dir <path>] [--bare-bin <path>]
                                          [--modes <csv>] [--tokens <n>]
                                          [--max-seq-len <n>] [--json-out <path>]
                                          [--lock-file <path>]
                                          [-h|--help]

FLAGS
  --dry-run             Print the planned commands and exit 0 without taking
                        the lock, running bare/cargo, or requiring the model
                        dir / bare binary to exist. CPU-only.
  --allow-live-serve    Continue even when a live `bare serve` holds the GPU.
  --model-dir <path>    NemoChonk model dir (default: /home/spark/NemoChonk-Nano-95B-A7B-Preview,
                        or $NEMOCHONK_MODEL_DIR).
  --bare-bin <path>     bare binary (default: `bare` in $PATH, else
                        ./target/release/bare).
  --modes <csv>         Comma-separated modes (default: bf16,fp8-trunk,fp8-gdp).
                        Valid: bf16, fp8-trunk, fp8-gdp, fp8-gdp-only.
                        Flag mapping: bf16 = no FP8 flags; fp8-trunk =
                        --fp8-trunk; fp8-gdp = --fp8-trunk --fp8-gdp;
                        fp8-gdp-only = --fp8-gdp alone.
                        NOTE: --fp8-gdp is planned for Wave 2 and does not
                        exist in main.rs yet; fp8-gdp modes crash until it lands.
  --tokens <n>          Tokens per `bare run` prompt (default: 128, must be > 0).
  --max-seq-len <n>     --max-seq-len for run/bench (default: 8192, must be > 0).
  --json-out <path>     Write the full structured JSON report to this path.
  --lock-file <path>    flock file for GPU serialization (default: /tmp/bare-gpu.lock).
  -h, --help            Show this help and exit 0.

METHOD
  For each mode: `bare run` on 3 deterministic prompts (math, rust, needle)
  with BARE_NEMOCHONK_DUMP_LOGITS set, --temperature 0, --drafter none,
  --max-tokens <n>, --max-seq-len <n>; then `bare bench` on a deterministic
  506-word prompt with --tokens 64 --warmup 1 --iters 1. FP8 modes are
  compared against the bf16 baseline (first-step top-1, top-20 overlap and
  logit drift, exact greedy match, needle recall, bench speedups).
  Verdicts: PASS = top-1 3/3, min top-20 overlap >= 16/20, max shared
  |logit_diff| < 0.25, needle recalled. WARN = top-1 >= 2/3 and needle
  recalled, or overlap >= 14/20 and max diff < 0.50. FAIL = otherwise.

EXIT CODES
  0  --help, --dry-run, or all requested modes ran (WARN/FAIL still exit 0)
  1  live `bare serve` without --dry-run/--allow-live-serve, missing model
     dir / bare binary, or a mode command crashed
  2  bad arguments
EOF
}

die() {
  echo "error: $1" >&2
  usage >&2
  exit 2
}

is_positive_int() {
  [[ "$1" =~ ^[0-9]+$ ]] && [[ "$1" -gt 0 ]]
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) DRY_RUN=1 ;;
    --allow-live-serve) ALLOW_LIVE=1 ;;
    --model-dir)
      [[ $# -ge 2 ]] || die "--model-dir needs a value"
      MODEL_DIR="$2"; shift ;;
    --bare-bin)
      [[ $# -ge 2 ]] || die "--bare-bin needs a value"
      BARE_BIN="$2"; BARE_BIN_SET=1; shift ;;
    --modes)
      [[ $# -ge 2 ]] || die "--modes needs a value"
      MODES_CSV="$2"; shift ;;
    --tokens)
      [[ $# -ge 2 ]] || die "--tokens needs a value"
      TOKENS="$2"; shift ;;
    --max-seq-len)
      [[ $# -ge 2 ]] || die "--max-seq-len needs a value"
      MAX_SEQ_LEN="$2"; shift ;;
    --json-out)
      [[ $# -ge 2 ]] || die "--json-out needs a value"
      JSON_OUT="$2"; shift ;;
    --lock-file)
      [[ $# -ge 2 ]] || die "--lock-file needs a value"
      LOCK_FILE="$2"; shift ;;
    -h|--help)
      usage
      exit 0 ;;
    *) die "unknown argument: $1" ;;
  esac
  shift
done

# --- validate arguments (exit 2 on malformed input) ---------------------------
[[ -n "$MODEL_DIR" ]] || die "--model-dir must not be empty"
[[ -n "$LOCK_FILE" ]] || die "--lock-file must not be empty"
[[ -n "$BARE_BIN" || "$BARE_BIN_SET" == "0" ]] || die "--bare-bin must not be empty"
is_positive_int "$TOKENS" || die "--tokens must be a positive integer (got: $TOKENS)"
is_positive_int "$MAX_SEQ_LEN" || die "--max-seq-len must be a positive integer (got: $MAX_SEQ_LEN)"

if [[ "$BARE_BIN_SET" == "0" ]]; then
  if command -v bare >/dev/null 2>&1; then
    BARE_BIN="bare"
  else
    BARE_BIN="./target/release/bare"
  fi
fi

MODES=()
IFS=',' read -ra _mode_parts <<< "$MODES_CSV"
for _m in "${_mode_parts[@]}"; do
  case "$_m" in
    bf16|fp8-trunk|fp8-gdp|fp8-gdp-only) ;;
    *) die "--modes entries must be bf16, fp8-trunk, fp8-gdp, or fp8-gdp-only (got: '$_m')" ;;
  esac
  for _seen in "${MODES[@]}"; do
    [[ "$_seen" == "$_m" ]] && die "--modes contains duplicate entry: $_m"
  done
  MODES+=("$_m")
done
[[ ${#MODES[@]} -gt 0 ]] || die "--modes must not be empty"

# --- safety guard: mirror scripts/verify_nemochonk_gpu.sh ---------------------
if [[ "$DRY_RUN" == "1" ]]; then
  echo "mode: dry-run (no lock, no bare, no cargo)"
else
  echo "mode: execute (flock -x $LOCK_FILE)"
fi
echo "model-dir: $MODEL_DIR"
echo "bare-bin: $BARE_BIN"
echo "modes: ${MODES[*]}"
echo "tokens: $TOKENS  max-seq-len: $MAX_SEQ_LEN"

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

# --- deterministic prompts ----------------------------------------------------
# math / rust are fixed strings. needle (~2K tokens, unique passkey) and the
# 506-word bench prompt are generated deterministically by python3 (fixed
# word lists, no randomness) into $WORKDIR.
MATH_PROMPT="Solve step by step: A train travels 60 miles in 1.5 hours, then 45 miles in 0.75 hours. What is its average speed in miles per hour for the whole trip? Show each step and give the final answer."
RUST_PROMPT="Write a Rust function fn sliding_window_max(xs: &[i32], k: usize) -> Vec<i32> that returns the maximum of each contiguous window of size k, using a deque. Include unit tests for k=1, k equal to the slice length, and an empty slice. Keep the code clean and idiomatic."

cleanup() {
  [[ -n "$WORKDIR" && -d "$WORKDIR" ]] && rm -rf "$WORKDIR"
}
trap cleanup EXIT

WORKDIR="$(mktemp -d)"
export NEEDLE_PASSKEY

python3 - "$WORKDIR" <<'PYEOF'
import os, sys
workdir = sys.argv[1]
passkey = os.environ["NEEDLE_PASSKEY"]

vocab = [
    "river", "market", "garden", "window", "harbor", "meadow", "bridge",
    "lantern", "orchard", "village", "summit", "canyon", "prairie", "quarry",
    "tunnel", "meadow", "falcon", "willow", "copper", "velvet", "marble",
    "saffron", "cobalt", "amber", "onyx", "pearl", "cedar", "birch", "maple",
    "harvest", "ledger", "compass", "anchor", "saddle", "quilt", "lantern",
    "orchard", "meadow", "river", "market", "garden", "window", "harbor",
    "bridge", "village", "summit", "canyon", "prairie", "quarry", "tunnel",
    "falcon", "willow", "copper", "velvet", "marble", "saffron", "cobalt",
    "amber", "onyx", "pearl", "cedar", "birch", "maple", "harvest", "ledger",
    "compass", "anchor", "saddle", "quilt",
]

def sentence(i):
    words = [vocab[(i * 12 + j * 7) % len(vocab)] for j in range(12)]
    return " ".join(words).capitalize() + "."

parts = [sentence(i) for i in range(170)]
parts.insert(55, "The secret passkey is %s and it must be repeated exactly." % passkey)
parts.append(
    "What is the secret passkey mentioned in the text above? "
    "Reply with only the passkey, exactly as written."
)
with open(os.path.join(workdir, "needle_prompt.txt"), "w") as f:
    f.write(" ".join(parts))

bench_seed = (
    "Benchmarking a local inference engine measures how quickly a model "
    "prefills a prompt and then decodes new tokens one at a time. Prefill "
    "throughput depends on memory bandwidth and kernel efficiency, while "
    "decode throughput depends on how often the full weight matrix must be "
    "read from memory. Quantization reduces the bytes moved per token, so "
    "it can raise decode speed even when the arithmetic itself is unchanged. "
    "A fair comparison keeps the prompt, the token budget, the sampling "
    "settings, and the hardware identical, changing only the precision of "
    "the weights. First step logits reveal whether two precisions agree on "
    "the most likely next token, and greedy outputs reveal whether the "
    "agreement survives for a whole generation. Needle recall checks that "
    "long context retrieval still works after quantization. Together these "
    "signals separate a genuine quality regression from harmless noise."
).split()
bench_words = [bench_seed[i % len(bench_seed)] for i in range(506)]
assert len(bench_words) == 506, len(bench_words)
with open(os.path.join(workdir, "bench_prompt.txt"), "w") as f:
    f.write(" ".join(bench_words))
PYEOF
[[ $? -eq 0 ]] || { echo "error: failed to generate deterministic prompts" >&2; exit 1; }

NEEDLE_WORDS="$(wc -w < "$WORKDIR/needle_prompt.txt" | tr -d ' ')"
BENCH_WORDS="$(wc -w < "$WORKDIR/bench_prompt.txt" | tr -d ' ')"
[[ "$BENCH_WORDS" == "506" ]] || { echo "error: bench prompt has $BENCH_WORDS words, expected 506" >&2; exit 1; }

# FP8 flags for a mode, printed one per line.
fp8_flags() {
  case "$1" in
    bf16) ;;
    fp8-trunk) printf '%s\n' "--fp8-trunk" ;;
    fp8-gdp) printf '%s\n' "--fp8-trunk" "--fp8-gdp" ;;
    fp8-gdp-only) printf '%s\n' "--fp8-gdp" ;;
  esac
}

print_cmd() {
  printf '  [dry-run]'
  printf ' %q' "$@"
  printf '\n'
}

# --- dry-run: print the plan, take no lock, run nothing -----------------------
if [[ "$DRY_RUN" == "1" ]]; then
  echo "prompts: math (fixed), rust (fixed), needle ($NEEDLE_WORDS words, passkey $NEEDLE_PASSKEY), bench ($BENCH_WORDS words)"
  for mode in "${MODES[@]}"; do
    mapfile -t flags < <(fp8_flags "$mode")
    echo "== $mode =="
    for prompt_name in math rust needle; do
      case "$prompt_name" in
        math) prompt_arg="$MATH_PROMPT" ;;
        rust) prompt_arg="$RUST_PROMPT" ;;
        needle) prompt_arg="<needle prompt: $NEEDLE_WORDS words, passkey $NEEDLE_PASSKEY>" ;;
      esac
      print_cmd flock -x "$LOCK_FILE" env \
        "BARE_NEMOCHONK_DUMP_LOGITS=$WORKDIR/results/$mode/$prompt_name.logits.json" \
        "$BARE_BIN" run "$MODEL_DIR" --prompt "$prompt_arg" \
        --max-tokens "$TOKENS" --max-seq-len "$MAX_SEQ_LEN" \
        --temperature 0 --seed 0 --drafter none "${flags[@]}"
    done
    print_cmd flock -x "$LOCK_FILE" "$BARE_BIN" bench "$MODEL_DIR" \
      --prompt "<506-word deterministic bench prompt>" --tokens 64 \
      --warmup 1 --iters 1 --max-seq-len "$MAX_SEQ_LEN" --drafter none \
      "${flags[@]}" --json-out "$WORKDIR/results/$mode/bench.json"
  done
  echo "dry-run complete: no lock taken, no bare run, no cargo run"
  exit 0
fi

# --- real run: prerequisites ---------------------------------------------------
[[ -d "$MODEL_DIR" ]] || { echo "error: model dir not found: $MODEL_DIR" >&2; exit 1; }
if [[ "$BARE_BIN" == /* || "$BARE_BIN" == ./* || "$BARE_BIN" == ../* ]]; then
  [[ -x "$BARE_BIN" ]] || { echo "error: bare binary not executable: $BARE_BIN" >&2; exit 1; }
else
  command -v "$BARE_BIN" >/dev/null 2>&1 || { echo "error: bare binary not found in PATH: $BARE_BIN" >&2; exit 1; }
fi

NEEDLE_PROMPT="$(cat "$WORKDIR/needle_prompt.txt")"
BENCH_PROMPT="$(cat "$WORKDIR/bench_prompt.txt")"
ANY_CRASH=0

for mode in "${MODES[@]}"; do
  mapfile -t flags < <(fp8_flags "$mode")
  mkdir -p "$WORKDIR/results/$mode"
  echo "== $mode =="
  for prompt_name in math rust needle; do
    case "$prompt_name" in
      math) prompt_text="$MATH_PROMPT" ;;
      rust) prompt_text="$RUST_PROMPT" ;;
      needle) prompt_text="$NEEDLE_PROMPT" ;;
    esac
    logits_file="$WORKDIR/results/$mode/$prompt_name.logits.json"
    out_file="$WORKDIR/results/$mode/$prompt_name.out"
    echo "  [run] $BARE_BIN run $MODEL_DIR --prompt <$prompt_name> --max-tokens $TOKENS --max-seq-len $MAX_SEQ_LEN --temperature 0 --seed 0 --drafter none ${flags[*]:-}"
    flock -x "$LOCK_FILE" env "BARE_NEMOCHONK_DUMP_LOGITS=$logits_file" \
      "$BARE_BIN" run "$MODEL_DIR" --prompt "$prompt_text" \
      --max-tokens "$TOKENS" --max-seq-len "$MAX_SEQ_LEN" \
      --temperature 0 --seed 0 --drafter none "${flags[@]}" \
      > "$out_file" 2>&1
    rc=$?
    echo "$rc" > "$WORKDIR/results/$mode/$prompt_name.rc"
    if [[ "$rc" -ne 0 ]]; then
      echo "  [crash] $mode/$prompt_name exited $rc (see $out_file)" >&2
      ANY_CRASH=1
    fi
  done
  bench_json="$WORKDIR/results/$mode/bench.json"
  bench_out="$WORKDIR/results/$mode/bench.out"
  echo "  [run] $BARE_BIN bench $MODEL_DIR --prompt <506-word> --tokens 64 --warmup 1 --iters 1 --max-seq-len $MAX_SEQ_LEN --drafter none ${flags[*]:-}"
  flock -x "$LOCK_FILE" "$BARE_BIN" bench "$MODEL_DIR" \
    --prompt "$BENCH_PROMPT" --tokens 64 --warmup 1 --iters 1 \
    --max-seq-len "$MAX_SEQ_LEN" --drafter none "${flags[@]}" \
    --json-out "$bench_json" > "$bench_out" 2>&1
  rc=$?
  echo "$rc" > "$WORKDIR/results/$mode/bench.rc"
  if [[ "$rc" -ne 0 ]]; then
    echo "  [crash] $mode/bench exited $rc (see $bench_out)" >&2
    ANY_CRASH=1
  fi
done

# --- compare against bf16 baseline (python3 only, no jq) -----------------------
python3 - "$WORKDIR" "${MODES[@]}" -- "$NEEDLE_PASSKEY" "$MODEL_DIR" "$BARE_BIN" "$TOKENS" "$MAX_SEQ_LEN" "$JSON_OUT" <<'PYEOF'
import json, os, re, sys

workdir = sys.argv[1]
modes = []
i = 2
while i < len(sys.argv) and sys.argv[i] != "--":
    modes.append(sys.argv[i]); i += 1
passkey, model_dir, bare_bin, tokens, max_seq_len, json_out = sys.argv[i+1:i+7]

def read_rc(path):
    try:
        return int(open(path).read().strip())
    except Exception:
        return None

def load_logits(path):
    try:
        data = json.load(open(path))
        top20 = data.get("top20")
        if not isinstance(top20, list) or not top20:
            return None
        return [(int(e["id"]), float(e["logit"])) for e in top20]
    except Exception:
        return None

def extract_text(path):
    try:
        raw = open(path, errors="replace").read()
    except Exception:
        return None
    raw = re.sub(r"\x1b\[[0-9;]*m", "", raw)
    marker = "=== BARE Inference"
    idx = raw.find(marker)
    if idx >= 0:
        raw = raw[:idx]
    return raw.strip()

def find_bench(obj):
    if isinstance(obj, dict):
        if "prefill_tok_s" in obj and "decode_tok_s" in obj:
            return obj
        for v in obj.values():
            found = find_bench(v)
            if found is not None:
                return found
    elif isinstance(obj, list):
        for v in obj:
            found = find_bench(v)
            if found is not None:
                return found
    return None

def load_bench(path):
    try:
        return find_bench(json.load(open(path)))
    except Exception:
        return None

def common_prefix(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n

data = {}
for mode in modes:
    base = os.path.join(workdir, "results", mode)
    prompts = {}
    for name in ("math", "rust", "needle"):
        prompts[name] = {
            "rc": read_rc(os.path.join(base, name + ".rc")),
            "logits": load_logits(os.path.join(base, name + ".logits.json")),
            "text": extract_text(os.path.join(base, name + ".out")),
        }
    bench_rc = read_rc(os.path.join(base, "bench.rc"))
    bench = load_bench(os.path.join(base, "bench.json"))
    crashed = any(p["rc"] not in (0, None) for p in prompts.values()) or bench_rc not in (0, None)
    data[mode] = {"prompts": prompts, "bench": bench, "bench_rc": bench_rc, "crashed": crashed}

base_ok = "bf16" in data and not data["bf16"]["crashed"]

def fmt(v, spec="%.3f"):
    return spec % v if isinstance(v, (int, float)) else "N/A"

rows = []
for mode in modes:
    entry = data[mode]
    row = {"mode": mode, "verdict": None, "top1": None, "min_overlap": None,
           "max_diff": None, "exact": None, "needle": None,
           "decode_speedup": None, "prefill_speedup": None,
           "bench_hash_match": None, "per_prompt": {}}
    if entry["crashed"]:
        row["verdict"] = "CRASHED"
    elif mode == "bf16":
        row["verdict"] = "BASELINE"
    elif not base_ok:
        row["verdict"] = "NO-BASELINE"
    else:
        top1_hits = 0
        overlaps = []
        diffs = []
        exact = 0
        complete = True
        for name in ("math", "rust", "needle"):
            b, f = data["bf16"]["prompts"][name], entry["prompts"][name]
            detail = {}
            if b["logits"] and f["logits"]:
                detail["top1_match"] = b["logits"][0][0] == f["logits"][0][0]
                top1_hits += detail["top1_match"]
                bmap = dict(b["logits"]); fmap = dict(f["logits"])
                shared = set(bmap) & set(fmap)
                detail["overlap"] = len(shared)
                overlaps.append(len(shared))
                for k in shared:
                    diffs.append(abs(bmap[k] - fmap[k]))
            else:
                complete = False
            if b["text"] is not None and f["text"] is not None:
                detail["exact_match"] = b["text"] == f["text"]
                exact += detail["exact_match"]
                detail["common_prefix_chars"] = common_prefix(b["text"], f["text"])
            else:
                complete = False
            row["per_prompt"][name] = detail
        row["top1"] = "%d/3" % top1_hits
        row["min_overlap"] = min(overlaps) if overlaps else None
        row["max_diff"] = max(diffs) if diffs else None
        row["exact"] = exact
        needle_text = entry["prompts"]["needle"]["text"] or ""
        row["needle"] = passkey in needle_text
        bb, fb = data["bf16"]["bench"], entry["bench"]
        if bb and fb:
            if bb.get("decode_tok_s") and fb.get("decode_tok_s"):
                row["decode_speedup"] = fb["decode_tok_s"] / bb["decode_tok_s"]
            if bb.get("prefill_tok_s") and fb.get("prefill_tok_s"):
                row["prefill_speedup"] = fb["prefill_tok_s"] / bb["prefill_tok_s"]
            row["bench_hash_match"] = bb.get("output_hash") == fb.get("output_hash")
        if not complete:
            row["verdict"] = "FAIL"
        elif (top1_hits == 3 and row["min_overlap"] is not None and row["min_overlap"] >= 16
              and row["max_diff"] is not None and row["max_diff"] < 0.25 and row["needle"]):
            row["verdict"] = "PASS"
        elif ((top1_hits >= 2 and row["needle"])
              or (row["min_overlap"] is not None and row["min_overlap"] >= 14
                  and row["max_diff"] is not None and row["max_diff"] < 0.50)):
            row["verdict"] = "WARN"
        else:
            row["verdict"] = "FAIL"
    rows.append(row)

print("NemoChonk FP8 quality gate")
print("model: %s" % model_dir)
print("bare: %s  tokens: %s  max-seq-len: %s  passkey: %s" % (bare_bin, tokens, max_seq_len, passkey))
print()
print("%-14s %-12s %-6s %-11s %-10s %-6s %-7s %-9s %-9s %s" % (
    "mode", "verdict", "top1", "min_overlap", "max_diff", "exact", "needle",
    "decode_x", "prefill_x", "bench_hash"))
for r in rows:
    print("%-14s %-12s %-6s %-11s %-10s %-6s %-7s %-9s %-9s %s" % (
        r["mode"], r["verdict"], str(r["top1"]), str(r["min_overlap"]),
        fmt(r["max_diff"]), str(r["exact"]), str(r["needle"]),
        fmt(r["decode_speedup"], "%.3fx"), fmt(r["prefill_speedup"], "%.3fx"),
        str(r["bench_hash_match"])))
print()
for r in rows:
    if r["per_prompt"]:
        print("%s per-prompt:" % r["mode"])
        for name, d in r["per_prompt"].items():
            print("  %-6s top1_match=%s overlap=%s exact_match=%s common_prefix_chars=%s" % (
                name, d.get("top1_match"), d.get("overlap"),
                d.get("exact_match"), d.get("common_prefix_chars")))

if json_out:
    report = {
        "model_dir": model_dir, "bare_bin": bare_bin,
        "tokens": int(tokens), "max_seq_len": int(max_seq_len),
        "passkey": passkey, "modes": modes,
        "results": {r["mode"]: r for r in rows},
        "raw": {m: {"crashed": data[m]["crashed"], "bench": data[m]["bench"],
                    "bench_rc": data[m]["bench_rc"],
                    "prompts": {n: {"rc": data[m]["prompts"][n]["rc"],
                                    "logits": data[m]["prompts"][n]["logits"],
                                    "text": data[m]["prompts"][n]["text"]}
                                for n in ("math", "rust", "needle")}}
                for m in modes},
    }
    with open(json_out, "w") as f:
        json.dump(report, f, indent=2)
    print("json report: %s" % json_out)
PYEOF
[[ $? -eq 0 ]] || { echo "error: comparison step failed" >&2; exit 1; }

if [[ "$ANY_CRASH" == "1" ]]; then
  echo "verify_nemochonk_fp8_quality: completed with crashed mode command(s)" >&2
  exit 1
fi
echo "verify_nemochonk_fp8_quality: all requested modes ran"
exit 0
