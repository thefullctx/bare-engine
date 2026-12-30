#!/usr/bin/env bash
# Long-context HTTP benchmark for a running NemoChonk `bare serve`.
#
# Measures three operator suites against POST /v1/chat/completions:
#   cold   unique-nonce synthetic prompts at each --lengths value
#   strip  Hermes-style reasoning-strip across two turns on a ~16K prompt
#   prose  real prose decode tok/s at short context and after ~32K context
#
# The client is bash plus inline python3 (stdlib only). Execute mode talks
# HTTP to --url and never takes /tmp/bare-gpu.lock, never spawns `bare`,
# and never stops a live server. --dry-run prints the plan and exits 0
# without sending any HTTP request or taking any lock.
set -euo pipefail

URL="http://127.0.0.1:8080"
MODEL="NemoChonk-Nano-95B-A7B-Preview"
LENGTHS="4096,16384,32768,65536"
PROSE_TOKENS=256
SUITE="all"
JSON_OUT=""
DRY_RUN=0

usage() {
  cat <<'EOF'
USAGE
  scripts/bench_nemochonk_longctx.sh [--url <http://127.0.0.1:8080>]
                                     [--model <NemoChonk-Nano-95B-A7B-Preview>]
                                     [--lengths <4096,16384,32768,65536>]
                                     [--prose-tokens <256>]
                                     [--suite <all|cold|strip|prose>]
                                     [--json-out <path>] [--dry-run]

FLAGS
  --url <http://host:port>
                        Existing `bare serve` base URL
                        (default: http://127.0.0.1:8080).
  --model <id>          Model id sent in each chat request
                        (default: NemoChonk-Nano-95B-A7B-Preview).
  --lengths <csv>       Cold-suite target prompt lengths, comma-separated
                        positive integers (default: 4096,16384,32768,65536).
                        Each prompt is unique-nonce synthetic text whose
                        word count approximates the target; the table
                        reports the server's actual prompt_tokens.
  --prose-tokens <n>    max_tokens for the prose suite (default: 256).
  --suite <name>        all (default), cold, strip, or prose.
  --json-out <path>     Write a structured JSON report to this path.
  --dry-run             Print the full execution plan and exit 0 without
                        sending any HTTP request or taking any lock.
  -h, --help            Show this help, flags, and exit codes, then exit 0.

SUITES
  cold    For each --lengths value, POST a unique-nonce synthetic prompt
          with max_tokens=32 and temperature=0. Prints:
            Target Len | Prompt Tok | Cached Tok | TTFT (ms) |
            Prefill (tok/s) | Decode (tok/s)
          Parsed from usage.prompt_tokens, usage.prompt_tokens_details.cached_tokens,
          usage.ttft_ms, and usage.decode_tok_s. Prefill tok/s is
          prompt_tokens / (ttft_ms / 1000).

  strip   Hermes-style reasoning strip on a ~16K-token prompt.
          Turn 1 generates with reasoning enabled. Turn 2 replays the
          exact Turn-1 user prompt plus the stripped assistant answer
          (visible content only, no reasoning) plus a short follow-up.
          Snapshots GET /metrics before Turn 1 and after Turn 2 for
          bare_prefix_cache_hits_total, bare_ssd_spills_total, and
          bare_ssd_restores_total. Reports Turn 1 vs Turn 2 TTFT,
          cached_tokens, and the SSD spill/restore deltas.

  prose   Sends this prompt at temperature=0 with max_tokens=--prose-tokens:
            Write a clear 400-word explanation of how deep-sea hydrothermal
            vents support ecosystems without sunlight.
          once cold/short, and once appended to a ~32K-token context. Prints:
            Context Tok | Out Tok | TTFT (ms) | Decode (tok/s) |
            Acc/Rd | Mean K | Hash

NOTES
  Requests are sequential. The server must already be running with a
  max_seq_len large enough for the longest prompt plus generation.
  This script does not take /tmp/bare-gpu.lock and does not start or
  stop `bare serve`.

EXIT CODES
  0  help, dry-run, or completed run
  1  HTTP, metrics, or parse failure during execute mode
  2  bad arguments (unknown flag, missing value, or invalid value)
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

need_value() {
  local flag="$1"
  local value="${2-}"
  [[ $# -ge 2 ]] || die "$flag needs a value"
  [[ -n "$value" ]] || die "$flag needs a non-empty value"
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) DRY_RUN=1 ;;
    --url)
      need_value --url "${2-}"
      URL="$2"
      shift
      ;;
    --url=*)
      URL="${1#--url=}"
      [[ -n "$URL" ]] || die "--url needs a non-empty value"
      ;;
    --model)
      need_value --model "${2-}"
      MODEL="$2"
      shift
      ;;
    --model=*)
      MODEL="${1#--model=}"
      [[ -n "$MODEL" ]] || die "--model needs a non-empty value"
      ;;
    --lengths)
      need_value --lengths "${2-}"
      LENGTHS="$2"
      shift
      ;;
    --lengths=*)
      LENGTHS="${1#--lengths=}"
      [[ -n "$LENGTHS" ]] || die "--lengths needs a non-empty value"
      ;;
    --prose-tokens)
      need_value --prose-tokens "${2-}"
      PROSE_TOKENS="$2"
      shift
      ;;
    --prose-tokens=*)
      PROSE_TOKENS="${1#--prose-tokens=}"
      [[ -n "$PROSE_TOKENS" ]] || die "--prose-tokens needs a non-empty value"
      ;;
    --suite)
      need_value --suite "${2-}"
      SUITE="$2"
      shift
      ;;
    --suite=*)
      SUITE="${1#--suite=}"
      [[ -n "$SUITE" ]] || die "--suite needs a non-empty value"
      ;;
    --json-out)
      need_value --json-out "${2-}"
      JSON_OUT="$2"
      shift
      ;;
    --json-out=*)
      JSON_OUT="${1#--json-out=}"
      [[ -n "$JSON_OUT" ]] || die "--json-out needs a non-empty value"
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *) die "unknown argument: $1" ;;
  esac
  shift
done

case "$SUITE" in
  all|cold|strip|prose) ;;
  *) die "--suite must be one of all, cold, strip, prose (got: $SUITE)" ;;
esac

is_positive_int "$PROSE_TOKENS" || die "--prose-tokens must be a positive integer (got: $PROSE_TOKENS)"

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

[[ -n "$LENGTHS" ]] || die "--lengths must not be empty"
IFS=',' read -ra RAW_LENGTH_ARR <<<"$LENGTHS"
[[ ${#RAW_LENGTH_ARR[@]} -gt 0 ]] || die "--lengths must not be empty"
LENGTH_ARR=()
for entry in "${RAW_LENGTH_ARR[@]}"; do
  entry="${entry#"${entry%%[![:space:]]*}"}"
  entry="${entry%"${entry##*[![:space:]]}"}"
  [[ -n "$entry" ]] || die "--lengths entries must not be empty (got: '$LENGTHS')"
  is_positive_int "$entry" || die "--lengths entries must be positive integers (got: '$entry' in '$LENGTHS')"
  LENGTH_ARR+=("$((10#$entry))")
done
LENGTHS="${LENGTH_ARR[0]}"
for ((i = 1; i < ${#LENGTH_ARR[@]}; i++)); do
  LENGTHS+=",${LENGTH_ARR[i]}"
done

run_cold=0
run_strip=0
run_prose=0
case "$SUITE" in
  all) run_cold=1; run_strip=1; run_prose=1 ;;
  cold) run_cold=1 ;;
  strip) run_strip=1 ;;
  prose) run_prose=1 ;;
esac

if [[ "$DRY_RUN" == "1" ]]; then
  echo "mode: dry-run (no HTTP, no lock)"
  echo "url: $URL"
  echo "model: $MODEL"
  echo "lengths: $LENGTHS"
  echo "prose-tokens: $PROSE_TOKENS"
  echo "suite: $SUITE"
  if [[ -n "$JSON_OUT" ]]; then
    echo "json-out: $JSON_OUT"
  else
    echo "json-out: (none)"
  fi
  echo "safety: dry-run -> no HTTP requests, no lock taken, no bare invocation"
  echo "plan:"
  echo "  GET $URL/health"
  if [[ $run_cold -eq 1 ]]; then
    echo "  suite cold:"
    echo "    unique-nonce synthetic prompts; word count approximates each target length"
    echo "    POST $URL/v1/chat/completions max_tokens=32 temperature=0 stream=false"
    for len in "${LENGTH_ARR[@]}"; do
      echo "    cold length $len: POST unique-nonce prompt (~$len tokens)"
    done
    echo "    table: Target Len | Prompt Tok | Cached Tok | TTFT (ms) | Prefill (tok/s) | Decode (tok/s)"
  fi
  if [[ $run_strip -eq 1 ]]; then
    echo "  suite strip:"
    echo "    GET $URL/metrics  (bare_prefix_cache_hits_total, bare_ssd_spills_total, bare_ssd_restores_total)"
    echo "    Turn 1: POST ~16384-token unique-nonce prompt, reasoning_effort=high, max_tokens=32, temperature=0"
    echo "    Turn 2: POST exact Turn-1 user prompt + stripped assistant content (no reasoning) + short follow-up"
    echo "    GET $URL/metrics"
    echo "    report: Turn 1 vs Turn 2 TTFT, cached_tokens, SSD spill/restore deltas"
  fi
  if [[ $run_prose -eq 1 ]]; then
    echo "  suite prose:"
    echo "    prompt: Write a clear 400-word explanation of how deep-sea hydrothermal vents support ecosystems without sunlight."
    echo "    POST short/cold prose, temperature=0, max_tokens=$PROSE_TOKENS"
    echo "    POST ~32768-token context + the same prose prompt, temperature=0, max_tokens=$PROSE_TOKENS"
    echo "    table: Context Tok | Out Tok | TTFT (ms) | Decode (tok/s) | Acc/Rd | Mean K | Hash"
  fi
  if [[ -n "$JSON_OUT" ]]; then
    echo "  write JSON report to $JSON_OUT"
  fi
  echo "dry-run complete: no HTTP requests sent, no lock taken"
  exit 0
fi

command -v python3 >/dev/null 2>&1 || { echo "error: python3 is required" >&2; exit 1; }

if [[ -n "$JSON_OUT" ]]; then
  json_dir="$(dirname "$JSON_OUT")"
  if [[ -n "$json_dir" && "$json_dir" != "." ]]; then
    mkdir -p "$json_dir"
  fi
fi

echo "mode: execute (HTTP $URL, no lock)"
echo "model: $MODEL"
echo "lengths: $LENGTHS"
echo "prose-tokens: $PROSE_TOKENS"
echo "suite: $SUITE"

python3 - "$URL" "$MODEL" "$LENGTHS" "$PROSE_TOKENS" "$SUITE" "$JSON_OUT" <<'PYEOF'
import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.request
import uuid

PROSE_PROMPT = (
    "Write a clear 400-word explanation of how deep-sea hydrothermal vents "
    "support ecosystems without sunlight."
)
STRIP_FOLLOWUP = "Summarise the previous answer in one sentence."
WORDS = (
    "amber", "basalt", "cedar", "delta", "ember", "fjord", "garnet", "harbor",
    "ivory", "jasper", "kelp", "lumen", "maple", "nimbus", "onyx", "pebble",
    "quartz", "raven", "sable", "topaz", "umber", "violet", "willow", "xenon",
    "yarrow", "zephyr", "coral", "dune", "elm", "flint", "grove", "heron",
)
METRIC_NAMES = (
    "bare_prefix_cache_hits_total",
    "bare_ssd_spills_total",
    "bare_ssd_restores_total",
)
TIMEOUT_S = 900


def die(msg, code=1):
    sys.stderr.write("error: %s\n" % (msg,))
    sys.exit(code)


def fmt_num(value, digits=2):
    if value is None:
        return "—"
    try:
        return ("%." + str(digits) + "f") % (float(value),)
    except (TypeError, ValueError):
        return "—"


def fmt_int(value):
    if value is None:
        return "—"
    try:
        return str(int(value))
    except (TypeError, ValueError):
        return "—"


def hash_text(text):
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()[:16]


def synthetic_prompt(target_tokens, nonce, tag):
    header = "run-nonce %s suite %s target %d. " % (nonce, tag, target_tokens)
    header_words = max(1, len(header.split()))
    fill = max(1, int(target_tokens) - header_words)
    body = " ".join(WORDS[i % len(WORDS)] for i in range(fill))
    return header + body


def http_json(url, payload, timeout=TIMEOUT_S):
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
    except urllib.error.HTTPError as exc:
        try:
            detail = exc.read().decode("utf-8", "replace")
        except Exception:
            detail = ""
        raise RuntimeError("HTTP %s from %s: %s" % (exc.code, url, detail))
    except urllib.error.URLError as exc:
        raise RuntimeError("request to %s failed: %s" % (url, exc))
    try:
        return json.loads(raw.decode("utf-8"))
    except ValueError as exc:
        raise RuntimeError("invalid JSON from %s: %s" % (url, exc))


def http_get(url, timeout=30):
    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as exc:
        try:
            detail = exc.read().decode("utf-8", "replace")
        except Exception:
            detail = ""
        raise RuntimeError("HTTP %s from %s: %s" % (exc.code, url, detail))
    except urllib.error.URLError as exc:
        raise RuntimeError("request to %s failed: %s" % (url, exc))


def parse_metrics(text):
    found = {name: None for name in METRIC_NAMES}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        name = parts[0]
        if name in found:
            try:
                found[name] = float(parts[1])
            except ValueError:
                found[name] = None
    missing = [name for name, value in found.items() if value is None]
    if missing:
        raise RuntimeError("metrics missing %s" % (", ".join(missing),))
    return found


def usage_fields(payload):
    usage = payload.get("usage") or {}
    details = usage.get("prompt_tokens_details") or {}
    prompt_tokens = usage.get("prompt_tokens")
    cached = details.get("cached_tokens")
    ttft_ms = usage.get("ttft_ms")
    decode_tok_s = usage.get("decode_tok_s")
    completion_tokens = usage.get("completion_tokens")
    acc = usage.get("accepted_per_round")
    if acc is None:
        acc = usage.get("mean_k")
    mean_k = usage.get("mean_k")
    prefill_tok_s = None
    if prompt_tokens is not None and ttft_ms not in (None, 0, 0.0):
        try:
            prefill_tok_s = float(prompt_tokens) / (float(ttft_ms) / 1000.0)
        except (TypeError, ValueError, ZeroDivisionError):
            prefill_tok_s = None
    choice = ((payload.get("choices") or [{}])[0]) or {}
    message = choice.get("message") or {}
    content = message.get("content") or ""
    if content is None:
        content = ""
    reasoning = message.get("reasoning_content") or ""
    return {
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached,
        "ttft_ms": ttft_ms,
        "decode_tok_s": decode_tok_s,
        "completion_tokens": completion_tokens,
        "prefill_tok_s": prefill_tok_s,
        "accepted_per_round": acc,
        "mean_k": mean_k,
        "content": content,
        "reasoning_content": reasoning,
        # Short runs can end inside the reasoning, which leaves `content` empty.
        "hash": hash_text(reasoning + content),
        "usage": usage,
    }


def chat(base, model, messages, max_tokens, temperature, reasoning_effort=None):
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": int(max_tokens),
        "temperature": float(temperature),
        "stream": False,
    }
    if reasoning_effort is not None:
        payload["reasoning_effort"] = reasoning_effort
    started = time.monotonic()
    raw = http_json(base.rstrip("/") + "/v1/chat/completions", payload)
    elapsed_ms = (time.monotonic() - started) * 1000.0
    parsed = usage_fields(raw)
    if parsed["ttft_ms"] is None:
        parsed["ttft_ms"] = elapsed_ms
        if parsed["prompt_tokens"] is not None and elapsed_ms > 0:
            parsed["prefill_tok_s"] = float(parsed["prompt_tokens"]) / (elapsed_ms / 1000.0)
    parsed["elapsed_ms"] = elapsed_ms
    parsed["raw"] = raw
    return parsed


def metric_delta(before, after, name):
    return float(after[name]) - float(before[name])


def main():
    if len(sys.argv) < 7:
        die("internal: missing benchmark arguments", 2)
    base = sys.argv[1]
    model = sys.argv[2]
    lengths = [int(part) for part in sys.argv[3].split(",") if part]
    prose_tokens = int(sys.argv[4])
    suite = sys.argv[5]
    json_out = sys.argv[6]
    nonce = uuid.uuid4().hex
    report = {
        "config": {
            "url": base,
            "model": model,
            "lengths": lengths,
            "prose_tokens": prose_tokens,
            "suite": suite,
            "json_out": json_out or None,
            "nonce": nonce,
        },
        "cold": [],
        "strip": None,
        "prose": [],
    }

    try:
        health = http_get(base.rstrip("/") + "/health")
    except RuntimeError as exc:
        die("health check failed: %s" % (exc,))
    print("health: %s" % (health.strip().splitlines()[0] if health.strip() else "ok",))

    run_cold = suite in ("all", "cold")
    run_strip = suite in ("all", "strip")
    run_prose = suite in ("all", "prose")

    try:
        if run_cold:
            print()
            print("suite cold")
            print("Target Len | Prompt Tok | Cached Tok | TTFT (ms) | Prefill (tok/s) | Decode (tok/s)")
            for length in lengths:
                prompt = synthetic_prompt(length, nonce, "cold-%d" % (length,))
                row = chat(
                    base,
                    model,
                    [{"role": "user", "content": prompt}],
                    max_tokens=32,
                    temperature=0,
                    reasoning_effort="none",
                )
                record = {
                    "target_len": length,
                    "prompt_tokens": row["prompt_tokens"],
                    "cached_tokens": row["cached_tokens"],
                    "ttft_ms": row["ttft_ms"],
                    "prefill_tok_s": row["prefill_tok_s"],
                    "decode_tok_s": row["decode_tok_s"],
                    "completion_tokens": row["completion_tokens"],
                    "hash": row["hash"],
                }
                report["cold"].append(record)
                print(
                    "%s | %s | %s | %s | %s | %s"
                    % (
                        length,
                        fmt_int(row["prompt_tokens"]),
                        fmt_int(row["cached_tokens"]),
                        fmt_num(row["ttft_ms"]),
                        fmt_num(row["prefill_tok_s"]),
                        fmt_num(row["decode_tok_s"]),
                    )
                )

        if run_strip:
            print()
            print("suite strip")
            before = parse_metrics(http_get(base.rstrip("/") + "/metrics"))
            strip_prompt = synthetic_prompt(16384, nonce, "strip")
            turn1 = chat(
                base,
                model,
                [{"role": "user", "content": strip_prompt}],
                max_tokens=32,
                temperature=0,
                reasoning_effort="high",
            )
            stripped = turn1["content"]
            turn2 = chat(
                base,
                model,
                [
                    {"role": "user", "content": strip_prompt},
                    {"role": "assistant", "content": stripped},
                    {"role": "user", "content": STRIP_FOLLOWUP},
                ],
                max_tokens=32,
                temperature=0,
                reasoning_effort="high",
            )
            after = parse_metrics(http_get(base.rstrip("/") + "/metrics"))
            strip = {
                "prompt_tokens_turn1": turn1["prompt_tokens"],
                "turn1_ttft_ms": turn1["ttft_ms"],
                "turn2_ttft_ms": turn2["ttft_ms"],
                "turn1_cached_tokens": turn1["cached_tokens"],
                "turn2_cached_tokens": turn2["cached_tokens"],
                "turn1_decode_tok_s": turn1["decode_tok_s"],
                "turn2_decode_tok_s": turn2["decode_tok_s"],
                "metrics_before": before,
                "metrics_after": after,
                "prefix_cache_hits_delta": metric_delta(before, after, "bare_prefix_cache_hits_total"),
                "ssd_spills_delta": metric_delta(before, after, "bare_ssd_spills_total"),
                "ssd_restores_delta": metric_delta(before, after, "bare_ssd_restores_total"),
                "turn1_hash": turn1["hash"],
                "turn2_hash": turn2["hash"],
                "stripped_chars": len(stripped),
                "reasoning_chars": len(turn1["reasoning_content"] or ""),
            }
            report["strip"] = strip
            print("Turn | Prompt Tok | Cached Tok | TTFT (ms) | Decode (tok/s)")
            print(
                "1 | %s | %s | %s | %s"
                % (
                    fmt_int(turn1["prompt_tokens"]),
                    fmt_int(turn1["cached_tokens"]),
                    fmt_num(turn1["ttft_ms"]),
                    fmt_num(turn1["decode_tok_s"]),
                )
            )
            print(
                "2 | %s | %s | %s | %s"
                % (
                    fmt_int(turn2["prompt_tokens"]),
                    fmt_int(turn2["cached_tokens"]),
                    fmt_num(turn2["ttft_ms"]),
                    fmt_num(turn2["decode_tok_s"]),
                )
            )
            print(
                "metrics delta: prefix_cache_hits=%s ssd_spills=%s ssd_restores=%s"
                % (
                    fmt_num(strip["prefix_cache_hits_delta"], 0),
                    fmt_num(strip["ssd_spills_delta"], 0),
                    fmt_num(strip["ssd_restores_delta"], 0),
                )
            )

        if run_prose:
            print()
            print("suite prose")
            print("Context Tok | Out Tok | TTFT (ms) | Decode (tok/s) | Acc/Rd | Mean K | Hash")
            short = chat(
                base,
                model,
                [{"role": "user", "content": PROSE_PROMPT}],
                max_tokens=prose_tokens,
                temperature=0,
                reasoning_effort="none",
            )
            long_ctx = synthetic_prompt(32768, nonce, "prose-32k")
            long_prompt = long_ctx + "\n\n" + PROSE_PROMPT
            long_row = chat(
                base,
                model,
                [{"role": "user", "content": long_prompt}],
                max_tokens=prose_tokens,
                temperature=0,
                reasoning_effort="none",
            )
            for label, row in (("short", short), ("32k", long_row)):
                record = {
                    "case": label,
                    "prompt_tokens": row["prompt_tokens"],
                    "completion_tokens": row["completion_tokens"],
                    "ttft_ms": row["ttft_ms"],
                    "decode_tok_s": row["decode_tok_s"],
                    "accepted_per_round": row["accepted_per_round"],
                    "mean_k": row["mean_k"],
                    "hash": row["hash"],
                    "cached_tokens": row["cached_tokens"],
                }
                report["prose"].append(record)
                print(
                    "%s | %s | %s | %s | %s | %s | %s"
                    % (
                        fmt_int(row["prompt_tokens"]),
                        fmt_int(row["completion_tokens"]),
                        fmt_num(row["ttft_ms"]),
                        fmt_num(row["decode_tok_s"]),
                        fmt_num(row["accepted_per_round"]),
                        fmt_num(row["mean_k"]),
                        row["hash"],
                    )
                )
    except RuntimeError as exc:
        die(str(exc))

    if json_out:
        parent = os.path.dirname(json_out)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(json_out, "w") as fh:
            json.dump(report, fh, indent=2)
            fh.write("\n")
        print("json-out: %s" % (json_out,))
    print("bench_nemochonk_longctx: done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
PYEOF
