#!/usr/bin/env bash
# Concurrent multi-lane HTTP/SSE benchmark and parity check for NemoChonk.
#
# Benchmarks a `bare serve` OpenAI-compatible /v1/chat/completions endpoint
# at concurrencies 1..4, streaming SSE, and checks exact text parity of
# prompts at C=2,3,4 against a sequential C=1 baseline. Either benchmarks
# an existing server via --url, or spawns a temporary
# `bare serve --batch-lanes <N>` behind flock -x /tmp/bare-gpu.lock.
# Mirrors the safety guards of scripts/verify_nemochonk_gpu.sh:
#   --dry-run is CPU-only (no lock, no network, no bare invocation),
#   --url needs no lock, and without --url a live `bare serve` is refused
#   unless --allow-live-serve is passed.
set -euo pipefail
export PATH="$HOME/.cargo/bin:/usr/local/cuda/bin:$PATH"

LOCK_FILE="/tmp/bare-gpu.lock"
DRY_RUN=0
ALLOW_LIVE=0
URL=""
URL_SET=0
MODEL_DIR="${NEMOCHONK_MODEL_DIR:-/home/spark/NemoChonk-Nano-95B-A7B-Preview}"
MODEL_DIR_SET=0
BARE_BIN=""
BARE_BIN_SET=0
BATCH_LANES=4
BATCH_LANES_SET=0
PORT=8080
PORT_SET=0
CONCURRENCIES="1,2,3,4"
MAX_TOKENS=128
TEMPERATURE="0"
SEED=42
JSON_OUT=""
EXTRA_ARGS=()

usage() {
  cat <<'EOF'
USAGE
  scripts/bench_nemochonk_multilane.sh --url <http://host:port>
                                       [--concurrencies <csv>] [--max-tokens <n>]
                                       [--temperature <f>] [--seed <n>]
                                       [--json-out <path>] [--dry-run]
                                       [--allow-live-serve]
  scripts/bench_nemochonk_multilane.sh --model-dir <path> --bare-bin <path>
                                       --batch-lanes <1..=4> --port <N>
                                       [--extra-arg <flag>]...
                                       [--concurrencies <csv>] [--max-tokens <n>]
                                       [--temperature <f>] [--seed <n>]
                                       [--json-out <path>] [--dry-run]
                                       [--allow-live-serve]

FLAGS
  --url <http://host:port>
                        Benchmark an existing server. No lock is taken
                        and no server is spawned.
  --model-dir <path>    Model dir for a spawned `bare serve` (spawn mode).
  --bare-bin <path>     bare binary for a spawned server (spawn mode).
  --batch-lanes <1..=4> --batch-lanes for a spawned server (spawn mode).
  --port <N>            Port for a spawned server (spawn mode).
  --extra-arg <flag>    Extra argument forwarded to a spawned `bare serve`;
                        may be repeated (spawn mode).
  --concurrencies <csv> Comma-separated concurrencies, each 1..=4
                        (default: 1,2,3,4).
  --max-tokens <n>      max_tokens per request (default: 128).
  --temperature <f>     Sampling temperature (default: 0).
  --seed <n>            Sampling seed (default: 42).
  --json-out <path>     Write a structured JSON report to this path.
  --dry-run             Print the plan and exit 0 without taking the lock,
                        touching the network, or invoking bare.
  --allow-live-serve    Continue in spawn mode even when a live `bare serve`
                        holds the GPU.
  -h, --help            Show this help and exit 0.

NOTES
  A sequential C=1 baseline is always run for prompts 0..max(concurrencies)
  to record reference text. Each concurrency C then launches C requests
  simultaneously via ThreadPoolExecutor(max_workers=C) with streaming SSE.
  Parity compares prompt i at C=2,3,4 exactly against its C=1 baseline text.

EXIT CODES
  0  help, dry-run, or completed run
  1  a live `bare serve` holds the GPU and neither --dry-run nor
     --allow-live-serve was given, or a runtime check failed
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
    --url)
      [[ $# -ge 2 ]] || die "--url needs a value"
      [[ -n "$2" ]] || die "--url needs a non-empty value"
      URL="$2"; URL_SET=1; shift ;;
    --url=*)
      URL="${1#--url=}"
      [[ -n "$URL" ]] || die "--url needs a non-empty value"
      URL_SET=1 ;;
    --model-dir)
      [[ $# -ge 2 ]] || die "--model-dir needs a value"
      [[ -n "$2" ]] || die "--model-dir needs a non-empty value"
      MODEL_DIR="$2"; MODEL_DIR_SET=1; shift ;;
    --model-dir=*)
      MODEL_DIR="${1#--model-dir=}"
      [[ -n "$MODEL_DIR" ]] || die "--model-dir needs a non-empty value"
      MODEL_DIR_SET=1 ;;
    --bare-bin)
      [[ $# -ge 2 ]] || die "--bare-bin needs a value"
      [[ -n "$2" ]] || die "--bare-bin needs a non-empty value"
      BARE_BIN="$2"; BARE_BIN_SET=1; shift ;;
    --bare-bin=*)
      BARE_BIN="${1#--bare-bin=}"
      [[ -n "$BARE_BIN" ]] || die "--bare-bin needs a non-empty value"
      BARE_BIN_SET=1 ;;
    --batch-lanes)
      [[ $# -ge 2 ]] || die "--batch-lanes needs a value"
      BATCH_LANES="$2"; BATCH_LANES_SET=1; shift ;;
    --batch-lanes=*)
      BATCH_LANES="${1#--batch-lanes=}" ;;
    --port)
      [[ $# -ge 2 ]] || die "--port needs a value"
      PORT="$2"; PORT_SET=1; shift ;;
    --port=*)
      PORT="${1#--port=}" ;;
    --concurrencies)
      [[ $# -ge 2 ]] || die "--concurrencies needs a value"
      CONCURRENCIES="$2"; shift ;;
    --concurrencies=*)
      CONCURRENCIES="${1#--concurrencies=}" ;;
    --max-tokens)
      [[ $# -ge 2 ]] || die "--max-tokens needs a value"
      MAX_TOKENS="$2"; shift ;;
    --max-tokens=*)
      MAX_TOKENS="${1#--max-tokens=}" ;;
    --temperature)
      [[ $# -ge 2 ]] || die "--temperature needs a value"
      TEMPERATURE="$2"; shift ;;
    --temperature=*)
      TEMPERATURE="${1#--temperature=}" ;;
    --seed)
      [[ $# -ge 2 ]] || die "--seed needs a value"
      SEED="$2"; shift ;;
    --seed=*)
      SEED="${1#--seed=}" ;;
    --json-out)
      [[ $# -ge 2 ]] || die "--json-out needs a value"
      [[ -n "$2" ]] || die "--json-out needs a non-empty value"
      JSON_OUT="$2"; shift ;;
    --json-out=*)
      JSON_OUT="${1#--json-out=}"
      [[ -n "$JSON_OUT" ]] || die "--json-out needs a non-empty value" ;;
    --extra-arg)
      [[ $# -ge 2 ]] || die "--extra-arg needs a value"
      [[ -n "$2" ]] || die "--extra-arg needs a non-empty value"
      EXTRA_ARGS+=("$2"); shift ;;
    --extra-arg=*)
      [[ -n "${1#--extra-arg=}" ]] || die "--extra-arg needs a non-empty value"
      EXTRA_ARGS+=("${1#--extra-arg=}") ;;
    -h|--help)
      usage
      exit 0 ;;
    *) die "unknown argument: $1" ;;
  esac
  shift
done

# --- validation (exit 2 on malformed input) -----------------------------------
[[ -n "$CONCURRENCIES" ]] || die "--concurrencies must not be empty"
IFS=',' read -ra RAW_CONC_ARR <<<"$CONCURRENCIES"
[[ ${#RAW_CONC_ARR[@]} -gt 0 ]] || die "--concurrencies must not be empty"
CONC_ARR=()
for entry in "${RAW_CONC_ARR[@]}"; do
  entry="${entry#"${entry%%[![:space:]]*}"}"
  entry="${entry%"${entry##*[![:space:]]}"}"
  [[ -n "$entry" ]] || die "--concurrencies entries must not be empty (got: '$CONCURRENCIES')"
  [[ "$entry" =~ ^[0-9]+$ ]] || die "--concurrencies entries must be integers 1..=4 (got: '$entry' in '$CONCURRENCIES')"
  v=$((10#$entry))
  [[ $v -ge 1 && $v -le 4 ]] || die "--concurrencies entries must be integers 1..=4 (got: '$entry' in '$CONCURRENCIES')"
  dup=0
  for existing in "${CONC_ARR[@]}"; do
    if [[ "$existing" == "$v" ]]; then dup=1; break; fi
  done
  if [[ $dup -eq 0 ]]; then CONC_ARR+=("$v"); fi
done
CONCURRENCIES="${CONC_ARR[0]}"
for ((i = 1; i < ${#CONC_ARR[@]}; i++)); do
  CONCURRENCIES+=",${CONC_ARR[i]}"
done

is_positive_int "$MAX_TOKENS" || die "--max-tokens must be a positive integer (got: $MAX_TOKENS)"
[[ "$TEMPERATURE" =~ ^-?([0-9]+(\.[0-9]*)?|\.[0-9]+)([eE][-+]?[0-9]+)?$ ]] || die "--temperature must be a finite number (got: $TEMPERATURE)"
is_nonnegative_int "$SEED" || die "--seed must be a non-negative integer (got: $SEED)"
[[ "$BATCH_LANES" =~ ^[0-9]+$ ]] || die "--batch-lanes must be an integer 1..=4 (got: $BATCH_LANES)"
[[ $((10#$BATCH_LANES)) -ge 1 && $((10#$BATCH_LANES)) -le 4 ]] || die "--batch-lanes must be an integer 1..=4 (got: $BATCH_LANES)"
[[ "$PORT" =~ ^[0-9]+$ ]] || die "--port must be an integer 1..=65535 (got: $PORT)"
[[ $((10#$PORT)) -ge 1 && $((10#$PORT)) -le 65535 ]] || die "--port must be an integer 1..=65535 (got: $PORT)"

if [[ $URL_SET -eq 1 ]]; then
  if [[ "$URL" =~ ^https?://([^/:]+)(:([0-9]+))?(/.*)?$ ]]; then
    url_host="${BASH_REMATCH[1]}"
    url_port="${BASH_REMATCH[3]}"
    [[ -n "$url_host" ]] || die "--url must be http://host:port (got: $URL)"
    if [[ -n "$url_port" ]]; then
      [[ $((10#$url_port)) -ge 1 && $((10#$url_port)) -le 65535 ]] || die "--url port must be 1..=65535 (got: $URL)"
    fi
  else
    die "--url must be http://host:port (got: $URL)"
  fi
fi

if [[ -z "$BARE_BIN" ]]; then
  if command -v bare >/dev/null 2>&1; then
    BARE_BIN="bare"
  elif [[ -x ./target/release/bare ]]; then
    BARE_BIN="./target/release/bare"
  else
    BARE_BIN="bare"
  fi
fi

# --- dry-run: CPU-only, no lock, no network, no bare invocation ---------------
if [[ "$DRY_RUN" == "1" ]]; then
  echo "mode: dry-run (no lock, no network, no bare invocation)"
  if [[ $URL_SET -eq 1 ]]; then
    echo "url: $URL"
    echo "mode: existing server (no lock, no spawn)"
  else
    echo "model-dir: $MODEL_DIR"
    echo "bare-bin: $BARE_BIN"
    echo "batch-lanes: $BATCH_LANES"
    echo "port: $PORT"
    if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
      echo "extra-args: ${EXTRA_ARGS[*]}"
    fi
    echo "mode: spawn (flock -x $LOCK_FILE)"
  fi
  echo "concurrencies: $CONCURRENCIES"
  echo "max-tokens: $MAX_TOKENS temperature: $TEMPERATURE seed: $SEED"
  if [[ -n "$JSON_OUT" ]]; then
    echo "json-out: $JSON_OUT"
  fi
  echo "safety: dry-run -> no lock taken, no live-server check, no bare invocation"
  if [[ $URL_SET -eq 1 ]]; then
    echo "  [dry-run] python3 bench against $URL (concurrencies $CONCURRENCIES, max-tokens $MAX_TOKENS, temperature $TEMPERATURE, seed $SEED)"
    for c in "${CONC_ARR[@]}"; do
      echo "  [dry-run] concurrency $c: launch $c streaming request(s) for prompts 0..$((c - 1))"
    done
  else
    printf '  [dry-run] flock -x %s %q serve %q --port %s --batch-lanes %s' "$LOCK_FILE" "$BARE_BIN" "$MODEL_DIR" "$PORT" "$BATCH_LANES"
    for extra in "${EXTRA_ARGS[@]}"; do printf ' %q' "$extra"; done
    printf '\n'
    echo "  [dry-run] wait for http://127.0.0.1:$PORT/health"
    echo "  [dry-run] python3 bench against http://127.0.0.1:$PORT (concurrencies $CONCURRENCIES, max-tokens $MAX_TOKENS, temperature $TEMPERATURE, seed $SEED)"
    echo "  [dry-run] stop spawned bare serve via trap EXIT"
  fi
  echo "dry-run complete: no lock taken, no bare run"
  exit 0
fi

# --- execute mode --------------------------------------------------------------
EFFECTIVE_URL=""
MODE=""

if [[ $URL_SET -eq 0 ]]; then
  missing=""
  [[ $MODEL_DIR_SET -eq 0 ]] && missing+=" --model-dir"
  [[ $BARE_BIN_SET -eq 0 ]] && missing+=" --bare-bin"
  [[ $BATCH_LANES_SET -eq 0 ]] && missing+=" --batch-lanes"
  [[ $PORT_SET -eq 0 ]] && missing+=" --port"
  if [[ -n "$missing" ]]; then
    die "spawn mode requires --model-dir --bare-bin --batch-lanes --port (missing:$missing); or pass --url"
  fi

  # Safety guard: the GPU is single-owner, so a live server means contention.
  live="$(pgrep -af 'bare serve' || true)"
  if [[ -n "$live" ]]; then
    echo "safety: live bare serve process(es) detected:"
    while IFS= read -r line; do
      [[ -n "$line" ]] && echo "  $line"
    done <<<"$live"
    if [[ "$ALLOW_LIVE" == "0" ]]; then
      echo "safety: refusing to touch the GPU while a server is live; stop it or pass --allow-live-serve" >&2
      exit 1
    fi
    echo "safety: --allow-live-serve -> continuing over the live server"
  else
    echo "safety: no live bare serve process detected"
  fi

  [[ -d "$MODEL_DIR" ]] || { echo "error: model dir not found: $MODEL_DIR" >&2; exit 1; }
  if [[ "$BARE_BIN" == */* ]]; then
    [[ -x "$BARE_BIN" ]] || { echo "error: bare binary not executable: $BARE_BIN" >&2; exit 1; }
  else
    command -v "$BARE_BIN" >/dev/null 2>&1 || { echo "error: bare binary not found in PATH: $BARE_BIN" >&2; exit 1; }
  fi
  command -v python3 >/dev/null 2>&1 || { echo "error: python3 is required" >&2; exit 1; }
  command -v flock >/dev/null 2>&1 || { echo "error: flock is required" >&2; exit 1; }

  echo "mode: execute (flock -x $LOCK_FILE)"
  exec 9>"$LOCK_FILE"
  flock -x 9

  WORKDIR="$(mktemp -d "${TMPDIR:-/tmp}/bench_nemochonk_multilane.XXXXXX")"
  SERVER_PID=""
  SERVER_LOG="$WORKDIR/server.log"
  cleanup() {
    if [[ -n "${SERVER_PID:-}" ]] && kill -0 "$SERVER_PID" 2>/dev/null; then
      kill -TERM "$SERVER_PID" 2>/dev/null || true
      for _ in $(seq 1 10); do
        kill -0 "$SERVER_PID" 2>/dev/null || break
        sleep 1
      done
      if kill -0 "$SERVER_PID" 2>/dev/null; then
        kill -KILL "$SERVER_PID" 2>/dev/null || true
      fi
      wait "$SERVER_PID" 2>/dev/null || true
    fi
    if [[ -n "${WORKDIR:-}" && -d "$WORKDIR" ]]; then
      rm -rf "$WORKDIR"
    fi
  }
  trap cleanup EXIT

  echo "starting: $BARE_BIN serve $MODEL_DIR --port $PORT --batch-lanes $BATCH_LANES"
  "$BARE_BIN" serve "$MODEL_DIR" --port "$PORT" --batch-lanes "$BATCH_LANES" "${EXTRA_ARGS[@]}" >"$SERVER_LOG" 2>&1 &
  SERVER_PID=$!
  EFFECTIVE_URL="http://127.0.0.1:$PORT"
  MODE="spawn"

  healthy=0
  for _ in $(seq 1 120); do
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
      echo "error: bare serve exited before becoming healthy" >&2
      cat "$SERVER_LOG" >&2 || true
      exit 1
    fi
    if python3 -c 'import sys, urllib.request; urllib.request.urlopen(sys.argv[1], timeout=2).read()' "$EFFECTIVE_URL/health" 2>/dev/null; then
      healthy=1
      break
    fi
    sleep 1
  done
  if [[ $healthy -ne 1 ]]; then
    echo "error: timed out waiting for $EFFECTIVE_URL/health" >&2
    cat "$SERVER_LOG" >&2 || true
    exit 1
  fi
  echo "server healthy: $EFFECTIVE_URL/health"
else
  EFFECTIVE_URL="$URL"
  MODE="url"
  echo "mode: execute (existing server, no lock)"
  command -v python3 >/dev/null 2>&1 || { echo "error: python3 is required" >&2; exit 1; }
fi

if [[ -n "$JSON_OUT" ]]; then
  json_dir="$(dirname "$JSON_OUT")"
  if [[ -n "$json_dir" && "$json_dir" != "." ]]; then
    mkdir -p "$json_dir"
  fi
fi

python3 - "$EFFECTIVE_URL" "$CONCURRENCIES" "$MAX_TOKENS" "$TEMPERATURE" "$SEED" "$JSON_OUT" "$MODE" "$MODEL_DIR" "$BARE_BIN" "$BATCH_LANES" "$PORT" "${EXTRA_ARGS[@]}" <<'PYEOF'
import json
import math
import os
import statistics
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

PROMPTS = [
    "Write a Python function reverse_words(s) that reverses the order of words in a string, preserving single spaces. Include a docstring and one example call.",
    "Explain, step by step, how to check whether a number is prime, and give Python code for is_prime(n) that handles n < 2 correctly.",
    "Write a SQL query that returns the top 3 customers by total order amount in the last 30 days, given tables customers(id, name) and orders(id, customer_id, amount, created_at).",
    "Reason step by step: a train travels 120 km in 1.5 hours, then 80 km in 1 hour. What is its average speed for the whole trip? Show the calculation and give the final answer in km/h.",
]


def percentile(values, pct):
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = int(math.ceil((pct / 100.0) * len(ordered)))
    index = max(0, min(len(ordered) - 1, rank - 1))
    return float(ordered[index])


def do_request(base_url, prompt_index, prompt_text, max_tokens, temperature, seed):
    start = time.monotonic()
    ttft_ms = None
    parts = []
    delta_count = 0
    usage_tokens = None
    body = {
        "model": "bare",
        "messages": [{"role": "user", "content": prompt_text}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": seed,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        base_url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=300) as resp:
            for raw_line in resp:
                if isinstance(raw_line, bytes):
                    line = raw_line.decode("utf-8", "replace")
                else:
                    line = raw_line
                line = line.strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                if not payload:
                    continue
                try:
                    data = json.loads(payload)
                except ValueError:
                    continue
                usage = data.get("usage")
                if isinstance(usage, dict) and isinstance(usage.get("completion_tokens"), int):
                    usage_tokens = usage["completion_tokens"]
                for choice in data.get("choices", []):
                    delta = choice.get("delta") or {}
                    content = delta.get("content") or ""
                    reasoning = delta.get("reasoning_content") or ""
                    piece = content + reasoning
                    if piece:
                        if ttft_ms is None:
                            ttft_ms = (time.monotonic() - start) * 1000.0
                        parts.append(piece)
                        delta_count += 1
    except urllib.error.HTTPError as exc:
        try:
            detail = exc.read().decode("utf-8", "replace")
        except Exception:
            detail = ""
        raise RuntimeError("HTTP %s from %s: %s" % (exc.code, base_url, detail))
    elapsed = time.monotonic() - start
    if ttft_ms is None:
        ttft_ms = elapsed * 1000.0
    tokens = usage_tokens if usage_tokens is not None else delta_count
    decode_s = elapsed - (ttft_ms / 1000.0)
    if decode_s <= 0:
        decode_s = elapsed
    decode_tok_s = (tokens / decode_s) if decode_s > 0 else 0.0
    return {
        "prompt_index": prompt_index,
        "prompt": prompt_text,
        "text": "".join(parts),
        "ttft_ms": ttft_ms,
        "elapsed_s": elapsed,
        "tokens": tokens,
        "completion_tokens": tokens,
        "delta_count": delta_count,
        "chunk_count": delta_count,
        "decode_tok_s": decode_tok_s,
    }


def run_concurrent(base_url, concurrency, max_tokens, temperature, seed):
    start = time.monotonic()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = [
            pool.submit(do_request, base_url, idx, PROMPTS[idx], max_tokens, temperature, seed)
            for idx in range(concurrency)
        ]
        results = [future.result() for future in futures]
    wall = time.monotonic() - start
    return wall, results


def summarize(concurrency, wall, results, baseline_texts):
    ttfts = [r["ttft_ms"] for r in results]
    per_lane = statistics.mean([r["decode_tok_s"] for r in results]) if results else 0.0
    total_tokens = sum(r["tokens"] for r in results)
    aggregate = (total_tokens / wall) if wall > 0 else 0.0
    if concurrency == 1:
        parity = "baseline"
        parity_ok = True
    elif baseline_texts is None or any(i not in baseline_texts for i in range(concurrency)):
        parity = "SKIP"
        parity_ok = None
    elif all(results[i]["text"] == baseline_texts[i] for i in range(concurrency)):
        parity = "OK"
        parity_ok = True
    else:
        parity = "FAIL"
        parity_ok = False
    return {
        "concurrency": concurrency,
        "wall_s": wall,
        "ttft_p50_ms": percentile(ttfts, 50),
        "ttft_p95_ms": percentile(ttfts, 95),
        "per_lane_tok_s": per_lane,
        "aggregate_tok_s": aggregate,
        "total_tokens": total_tokens,
        "parity": parity,
        "parity_ok": parity_ok,
        "requests": results,
    }


def main():
    if len(sys.argv) < 12:
        sys.stderr.write("error: internal: missing benchmark arguments\n")
        return 2
    base_url = sys.argv[1]
    try:
        concurrencies = [int(part) for part in sys.argv[2].split(",") if part != ""]
        max_tokens = int(sys.argv[3])
        temperature = float(sys.argv[4])
        seed = int(sys.argv[5])
        batch_lanes = int(sys.argv[10])
        port = int(sys.argv[11])
    except ValueError:
        sys.stderr.write("error: malformed numeric benchmark argument\n")
        return 2
    json_out = sys.argv[6]
    mode = sys.argv[7]
    model_dir = sys.argv[8]
    bare_bin = sys.argv[9]
    extra_args = sys.argv[12:]
    if not concurrencies or any(c < 1 or c > 4 for c in concurrencies):
        sys.stderr.write("error: concurrencies must be integers 1..=4\n")
        return 2
    if max_tokens <= 0:
        sys.stderr.write("error: max_tokens must be a positive integer\n")
        return 2
    max_c = max(concurrencies)
    try:
        baseline_start = time.monotonic()
        baseline_results = []
        for idx in range(max_c):
            baseline_results.append(
                do_request(base_url, idx, PROMPTS[idx], max_tokens, temperature, seed)
            )
        baseline_wall = time.monotonic() - baseline_start
        baseline_texts = {}
        for result in baseline_results:
            baseline_texts[result["prompt_index"]] = result["text"]
        summaries = []
        for concurrency in concurrencies:
            if concurrency == 1:
                wall, results = baseline_wall, baseline_results
            else:
                wall, results = run_concurrent(
                    base_url, concurrency, max_tokens, temperature, seed
                )
            summaries.append(summarize(concurrency, wall, results, baseline_texts))
    except (RuntimeError, urllib.error.URLError, OSError) as exc:
        sys.stderr.write("error: benchmark failed: %s\n" % (exc,))
        return 1
    print("Concurrency | Wall (s) | TTFT p50/p95 (ms) | Per-Lane (tok/s) | Aggregate (tok/s) | Parity vs C=1")
    for summary in summaries:
        print(
            "%s | %.3f | %.2f/%.2f | %.2f | %.2f | %s"
            % (
                summary["concurrency"],
                summary["wall_s"],
                summary["ttft_p50_ms"],
                summary["ttft_p95_ms"],
                summary["per_lane_tok_s"],
                summary["aggregate_tok_s"],
                summary["parity"],
            )
        )
    if json_out:
        config = {
            "url": base_url,
            "mode": mode,
            "model_dir": model_dir,
            "bare_bin": bare_bin,
            "batch_lanes": batch_lanes,
            "port": port,
            "concurrencies": concurrencies,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "seed": seed,
            "json_out": json_out,
            "extra_args": extra_args,
        }
        report = {
            "config": config,
            "prompts": PROMPTS,
            "baseline": {"wall_s": baseline_wall, "requests": baseline_results},
            "results": summaries,
            "summaries": summaries,
        }
        parent = os.path.dirname(json_out)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(json_out, "w") as fh:
            json.dump(report, fh, indent=2)
            fh.write("\n")
        print("json-out: %s" % (json_out,))
    return 0


if __name__ == "__main__":
    sys.exit(main())
PYEOF
