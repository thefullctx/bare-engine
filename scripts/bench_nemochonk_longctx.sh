#!/usr/bin/env bash
# Long-context HTTP benchmark for a running NemoChonk `bare serve`.
#
# Measures operator suites against POST /v1/chat/completions:
#   cold        unique-nonce synthetic prompts at each --lengths value
#   strip       Hermes-style reasoning-strip across two turns on a ~16K prompt
#   prose       real prose decode tok/s at short context and after ~32K context
#   chat_temp1  Hermes-realistic multi-turn chat at temperature=1.0
#   shared_sys  two distinct conversations behind one shared system+tools prefix
#   fast_quality  pass/fail needle, arithmetic, code, and tool-call checks
#   concurrent_c2  two parallel streaming requests (C=2)
#   concurrent_c4  four parallel streaming requests (C=4)
#
# --suite all stays cold+strip+prose. chat_temp1, shared_sys,
# fast_quality, concurrent_c2, and concurrent_c4 are opt-in.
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
CHAT_TEMP="1.0"
CHAT_EFFORT="low"
CHAT_SEED="42"
CHAT_SYS_WORDS="8200"
MIN_ARITHMETIC="10"
API_KEY="${BARE_API_KEY:-}"

usage() {
  cat <<'EOF'
USAGE
  scripts/bench_nemochonk_longctx.sh [--url <http://127.0.0.1:8080>]
                                     [--model <NemoChonk-Nano-95B-A7B-Preview>]
                                     [--lengths <4096,16384,32768,65536>]
                                     [--prose-tokens <256>]
                                     [--suite <all|cold|strip|prose|chat_temp1|shared_sys|fast_quality|concurrent_c2|concurrent_c4>]
                                     [--chat-temp <1.0>]
                                     [--chat-effort <low|high|none>]
                                     [--chat-seed <42>]
                                     [--chat-sys-words <8200>]
                                     [--min-arithmetic <10>]
                                     [--json-out <path>] [--api-key <key>] [--dry-run]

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
  --suite <name>        all (default: cold+strip+prose), cold, strip,
                        prose, chat_temp1, shared_sys, fast_quality,
                        concurrent_c2, or concurrent_c4.
  --chat-temp <float>   Sampling temperature for --suite chat_temp1
                        (default: 1.0). Must be a finite number in 0..=2.
  --chat-effort <name>  reasoning_effort for --suite chat_temp1:
                        low (default), high, or none.
  --chat-seed <int>     Sampling seed for --suite chat_temp1 (default: 42).
                        Non-negative integer.
  --chat-sys-words <n>  Word count of the chat_temp1 and shared_sys system prompt
                        (default: 8200, about 14K tokens, matching
                        Hermes's live system prompt). Positive integer.
  --min-arithmetic <n>  Multiplications of 10 that fast_quality needs right to
                        pass (default: 10; 0..=10). To compare builds, run the
                        baselines with 0 and give their best score here.
  --json-out <path>     Write a structured JSON report to this path.
  --api-key <key>       Bearer token for /metrics and /v1/* requests.
                        Default: $BARE_API_KEY. Empty means no
                        Authorization header. GET /health stays
                        unauthenticated.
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

  chat_temp1
          Hermes-realistic multi-turn chat. Not included in --suite all.
          Uses a unique-nonce system prompt of --chat-sys-words words
          (~14K tokens at the default 8200) so Turn 1 is cold.
          Sampling on every request: temperature=--chat-temp, top_p=1.0,
          min_p=0.005, reasoning_effort=--chat-effort, seed=--chat-seed.
            Turn 1: system prompt + "Hi, how are you?" (max_tokens=512)
            Background (between Turn 1 and Turn 2): short unrelated
              "Generate a 4-word title for a chat greeting."
              (max_tokens=32, no system prompt) to exercise multi-lane
              Lane-1 handling and expose drafter-loss regressions.
            Turn 2: "What can you help me with today?"
            Turn 3: "Give me a quick 3-bullet summary of Rust ownership."
            Turn 4: "Thanks, keep the next answer to one sentence."
          Turns 2-4 replay assistant history with reasoning stripped,
          keeping only visible content (Hermes behavior).
          After every request, including the background title request,
          snapshots GET /metrics and records wall latency (s),
          bare_last_ttft_ms, bare_last_prefill_ms, bare_last_decode_ms,
          bare_last_decode_tok_s, bare_dspark_accept_rate_pct,
          bare_last_mean_k, prompt_tokens, cached_tokens,
          completion_tokens, reasoning_tokens, visible_tokens,
          reasoning_chars, content_chars, and the
          X-Bare-Execution response header. reasoning_tokens is taken from
          usage.completion_tokens_details.reasoning_tokens (0 when missing
          or null); visible_tokens is max(0, completion_tokens -
          reasoning_tokens). Prints a per-request table with reason_tok
          and vis_tok columns plus Turns 2-4 aggregates: mean TTFT ms,
          mean total latency s, mean decode tok/s, mean acceptance %,
          mean mean_k, total cached tokens, total reasoning tokens, and
          mean reasoning tokens. --json-out includes the full structured
          results.

  shared_sys
          Shared system-prompt reuse across two distinct conversations. Not
          included in --suite all. Both requests are single-turn and carry
          the same unique-nonce system prompt of --chat-sys-words words and
          the same tools array (get_weather), so Conversation A is cold and B
          can only reuse the shared system+tools prefix.
            Conversation A: system prompt + "What is the capital of France?"
            Conversation B: same system prompt + "Name three primary colors."
          max_tokens=64, temperature=0, reasoning_effort=none. Prints:
            Conv | Prompt Tok | Cached Tok | TTFT (ms) | Total (ms)
          then the same results as one JSON line. TTFT is usage.ttft_ms and
          Total is the client's wall time. This suite measures only: it does
          not fail when B reports no cached tokens.

  fast_quality
          Pass/fail sanity checks for a server running --mode fast (any mode
          works). Not included in --suite all. temperature=0 and
          reasoning_effort=none. All four checks run even if one fails:
            needle      ZEBRA-QUARTZ-7391 hidden halfway through about
                        16,000 words of filler (about 27K tokens); the
                        answer must contain it
            arithmetic  10 three-digit multiplications, one request each; an
                        answer must contain the product, ignoring commas,
                        whitespace and LaTeX braces. Passes with at least
                        --min-arithmetic right
            code        Rust `pub fn is_palindrome(s: &str) -> bool`; the
                        answer must hold that signature and a complete,
                        non-empty { } body
            tool_call   get_weather tool with a location parameter; the
                        response must call get_weather with Tokyo
          Prints Check | Result | Prompt Tok | TTFT (ms) | Total (ms) | Detail,
          then the same results as one JSON line. Exits 1 if any check fails,
          after writing --json-out.

  concurrent_c2 / concurrent_c4
          Parallel streaming load. Not included in --suite all. Fires 2
          (concurrent_c2) or 4 (concurrent_c4) distinct, non-identical
          prompts at the same time against POST /v1/chat/completions with
          stream=true, stream_options={"include_usage": true},
          temperature=1.0, top_p=1.0, min_p=0.005,
          reasoning_effort="low", and max_tokens=256. The Authorization
          header is sent when --api-key / $BARE_API_KEY is set. Prints
          per-stream TTFT (ms), wall time (s), completion_tokens, and
          decode tok/s, plus the wall-clock aggregate decode tok/s
          (total completion_tokens / max stream wall s) and the sum of
          per-stream decode tok/s. --json-out includes the full results.

NOTES
  Requests are sequential except in concurrent_c2 / concurrent_c4, where
  the N streams run in parallel. The server must already be running with a
  max_seq_len large enough for the longest prompt plus generation.
  This script does not take /tmp/bare-gpu.lock and does not start or
  stop `bare serve`.

EXIT CODES
  0  help, dry-run, or completed run
  1  HTTP, metrics, or parse failure during execute mode, or a failed
     fast_quality check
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

is_nonneg_int() {
  [[ "$1" =~ ^[0-9]+$ ]]
}

is_chat_temp() {
  local value="$1"
  [[ "$value" =~ ^[0-9]+([.][0-9]+)?$ ]] || return 1
  awk -v v="$value" 'BEGIN { if (v + 0 != v) exit 1; if (v < 0 || v > 2) exit 1; exit 0 }'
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
    --chat-temp)
      need_value --chat-temp "${2-}"
      CHAT_TEMP="$2"
      shift
      ;;
    --chat-temp=*)
      CHAT_TEMP="${1#--chat-temp=}"
      [[ -n "$CHAT_TEMP" ]] || die "--chat-temp needs a non-empty value"
      ;;
    --chat-effort)
      need_value --chat-effort "${2-}"
      CHAT_EFFORT="$2"
      shift
      ;;
    --chat-effort=*)
      CHAT_EFFORT="${1#--chat-effort=}"
      [[ -n "$CHAT_EFFORT" ]] || die "--chat-effort needs a non-empty value"
      ;;
    --chat-seed)
      need_value --chat-seed "${2-}"
      CHAT_SEED="$2"
      shift
      ;;
    --chat-seed=*)
      CHAT_SEED="${1#--chat-seed=}"
      [[ -n "$CHAT_SEED" ]] || die "--chat-seed needs a non-empty value"
      ;;
    --chat-sys-words)
      need_value --chat-sys-words "${2-}"
      CHAT_SYS_WORDS="$2"
      shift
      ;;
    --min-arithmetic)
      need_value --min-arithmetic "${2-}"
      MIN_ARITHMETIC="$2"
      shift
      ;;
    --min-arithmetic=*)
      MIN_ARITHMETIC="${1#--min-arithmetic=}"
      [[ -n "$MIN_ARITHMETIC" ]] || die "--min-arithmetic needs a non-empty value"
      ;;
    --chat-sys-words=*)
      CHAT_SYS_WORDS="${1#--chat-sys-words=}"
      [[ -n "$CHAT_SYS_WORDS" ]] || die "--chat-sys-words needs a non-empty value"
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
    --api-key)
      need_value --api-key "${2-}"
      API_KEY="$2"
      shift
      ;;
    --api-key=*)
      API_KEY="${1#--api-key=}"
      [[ -n "$API_KEY" ]] || die "--api-key needs a non-empty value"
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
  all|cold|strip|prose|chat_temp1|shared_sys|fast_quality|concurrent_c2|concurrent_c4) ;;
  *) die "--suite must be one of all, cold, strip, prose, chat_temp1, shared_sys, fast_quality, concurrent_c2, concurrent_c4 (got: $SUITE)" ;;
esac

is_positive_int "$PROSE_TOKENS" || die "--prose-tokens must be a positive integer (got: $PROSE_TOKENS)"
is_chat_temp "$CHAT_TEMP" || die "--chat-temp must be a finite number in 0..=2 (got: $CHAT_TEMP)"
case "$CHAT_EFFORT" in
  low|high|none) ;;
  *) die "--chat-effort must be one of low, high, none (got: $CHAT_EFFORT)" ;;
esac
is_nonneg_int "$CHAT_SEED" || die "--chat-seed must be a non-negative integer (got: $CHAT_SEED)"
is_positive_int "$CHAT_SYS_WORDS" || die "--chat-sys-words must be a positive integer (got: $CHAT_SYS_WORDS)"
is_nonneg_int "$MIN_ARITHMETIC" && [[ $((10#$MIN_ARITHMETIC)) -le 10 ]] || die "--min-arithmetic must be 0..=10 (got: $MIN_ARITHMETIC)"
MIN_ARITHMETIC="$((10#$MIN_ARITHMETIC))"
CHAT_SEED="$((10#$CHAT_SEED))"
CHAT_SYS_WORDS="$((10#$CHAT_SYS_WORDS))"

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
run_chat_temp1=0
run_shared_sys=0
run_fast_quality=0
run_concurrent_c2=0
run_concurrent_c4=0
case "$SUITE" in
  all) run_cold=1; run_strip=1; run_prose=1 ;;
  cold) run_cold=1 ;;
  strip) run_strip=1 ;;
  prose) run_prose=1 ;;
  chat_temp1) run_chat_temp1=1 ;;
  shared_sys) run_shared_sys=1 ;;
  fast_quality) run_fast_quality=1 ;;
  concurrent_c2) run_concurrent_c2=1 ;;
  concurrent_c4) run_concurrent_c4=1 ;;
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
  if [[ $run_chat_temp1 -eq 1 ]]; then
    echo "  suite chat_temp1:"
    echo "    Hermes-realistic multi-turn chat; unique-nonce system prompt of $CHAT_SYS_WORDS words (~14K tokens at 8200)"
    echo "    sampling: temperature=$CHAT_TEMP top_p=1.0 min_p=0.005 reasoning_effort=$CHAT_EFFORT seed=$CHAT_SEED stream=false"
    echo "    Turn 1: POST system prompt + \"Hi, how are you?\" max_tokens=512"
    echo "    GET $URL/metrics"
    echo "    Background: POST \"Generate a 4-word title for a chat greeting.\" max_tokens=32 (no system prompt)"
    echo "    GET $URL/metrics"
    echo "    Turn 2: POST history with stripped Turn-1 assistant content + \"What can you help me with today?\" max_tokens=512"
    echo "    GET $URL/metrics"
    echo "    Turn 3: POST history with stripped assistant content + \"Give me a quick 3-bullet summary of Rust ownership.\" max_tokens=512"
    echo "    GET $URL/metrics"
    echo "    Turn 4: POST history with stripped assistant content + \"Thanks, keep the next answer to one sentence.\" max_tokens=512"
    echo "    GET $URL/metrics"
    echo "    table: Turn | Wall (s) | TTFT (ms) | Prefill (ms) | Decode (ms) | Decode (tok/s) | Acc (%) | Mean K | Prompt Tok | Cached Tok | Out Tok | reason_tok | vis_tok | Reason Chars | Content Chars | X-Bare-Execution"
    echo "    aggregate Turns 2-4: mean TTFT ms, mean total latency s, mean decode tok/s, mean acceptance %, mean mean_k, total cached tokens, total reasoning tokens, mean reasoning tokens"
  fi
  if [[ $run_shared_sys -eq 1 ]]; then
    echo "  suite shared_sys:"
    echo "    one unique-nonce system prompt of $CHAT_SYS_WORDS words (~14K tokens at 8200) and one get_weather tools array, shared by both conversations"
    echo "    sampling: temperature=0 max_tokens=64 reasoning_effort=none stream=false"
    echo "    Conversation A: POST system prompt + tools + \"What is the capital of France?\""
    echo "    Conversation B: POST same system prompt + same tools + \"Name three primary colors.\""
    echo "    table: Conv | Prompt Tok | Cached Tok | TTFT (ms) | Total (ms)"
    echo "    json: one line with the same results"
  fi
  if [[ $run_fast_quality -eq 1 ]]; then
    echo "  suite fast_quality:"
    echo "    sampling: temperature=0 reasoning_effort=none stream=false"
    echo "    needle: POST ~16000 filler words hiding ZEBRA-QUARTZ-7391; answer must contain it"
    echo "    arithmetic: POST 10 three-digit multiplications; at least $MIN_ARITHMETIC answers must contain the product (commas, whitespace and LaTeX braces ignored)"
    echo "    code: POST Rust is_palindrome request; answer must hold the fn signature and a complete body"
    echo "    tool_call: POST get_weather tool + Tokyo question; response must call get_weather with Tokyo"
    echo "    table: Check | Result | Prompt Tok | TTFT (ms) | Total (ms) | Detail"
    echo "    json: one line with the same results"
    echo "    exit 1 if any check fails"
  fi
  if [[ $run_concurrent_c2 -eq 1 || $run_concurrent_c4 -eq 1 ]]; then
    if [[ $run_concurrent_c2 -eq 1 ]]; then
      conc_n=2
    else
      conc_n=4
    fi
    echo "  suite $SUITE:"
    echo "    $conc_n parallel streaming requests against $URL/v1/chat/completions"
    echo "    sampling: stream=true stream_options={\"include_usage\": true} temperature=1.0 top_p=1.0 min_p=0.005 reasoning_effort=low max_tokens=256"
    if [[ -n "$API_KEY" ]]; then
      echo "    auth: Authorization: Bearer <set via --api-key / BARE_API_KEY>"
    else
      echo "    auth: none (no --api-key / BARE_API_KEY set)"
    fi
    echo "    prompts (distinct, non-identical):"
    echo "      1: Explain how a lighthouse works, in three short paragraphs."
    echo "      2: Write a haiku about a train crossing a desert at dawn."
    if [[ $conc_n -eq 4 ]]; then
      echo "      3: Summarise the plot of a classic fairy tale in one paragraph."
      echo "      4: List five tips for packing a small suitcase for a week away."
    fi
    echo "    table: Stream | TTFT (ms) | Wall (s) | Completion Tok | Decode (tok/s)"
    echo "    aggregate: wall-clock aggregate decode tok/s (total completion_tokens / max stream wall s) and sum decode tok/s"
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
if [[ $run_chat_temp1 -eq 1 ]]; then
  echo "chat-temp: $CHAT_TEMP"
  echo "chat-effort: $CHAT_EFFORT"
  echo "chat-seed: $CHAT_SEED"
  echo "chat-sys-words: $CHAT_SYS_WORDS"
fi
if [[ $run_shared_sys -eq 1 ]]; then
  echo "chat-sys-words: $CHAT_SYS_WORDS"
fi

python3 - "$URL" "$MODEL" "$LENGTHS" "$PROSE_TOKENS" "$SUITE" "$JSON_OUT" "$CHAT_TEMP" "$CHAT_EFFORT" "$CHAT_SEED" "$CHAT_SYS_WORDS" "$API_KEY" "$MIN_ARITHMETIC" <<'PYEOF'
import hashlib
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor

PROSE_PROMPT = (
    "Write a clear 400-word explanation of how deep-sea hydrothermal vents "
    "support ecosystems without sunlight."
)
STRIP_FOLLOWUP = "Summarise the previous answer in one sentence."
CHAT_TURN1 = "Hi, how are you?"
CHAT_BACKGROUND = "Generate a 4-word title for a chat greeting."
CHAT_TURN2 = "What can you help me with today?"
CHAT_TURN3 = "Give me a quick 3-bullet summary of Rust ownership."
CHAT_TURN4 = "Thanks, keep the next answer to one sentence."
SHARED_QUESTION_A = "What is the capital of France?"
SHARED_QUESTION_B = "Name three primary colors."
CONCURRENT_PROMPTS = (
    "Explain how a lighthouse works, in three short paragraphs.",
    "Write a haiku about a train crossing a desert at dawn.",
    "Summarise the plot of a classic fairy tale in one paragraph.",
    "List five tips for packing a small suitcase for a week away.",
)
NEEDLE = "ZEBRA-QUARTZ-7391"
NEEDLE_WORDS = 16000
ARITHMETIC_PROMPT = "What is %d * %d? Work it out and give the final number."
ARITHMETIC_PAIRS = (
    (347, 829),
    (412, 763),
    (589, 274),
    (638, 915),
    (721, 346),
    (853, 492),
    (964, 187),
    (275, 638),
    (498, 573),
    (816, 429),
)
CODE_PROMPT = (
    "Write a Rust function with the signature "
    "`pub fn is_palindrome(s: &str) -> bool` that returns whether s reads the "
    "same forwards and backwards. Reply with only the code."
)
CODE_SIGNATURE = re.compile(
    r"\bfn\s+is_palindrome\s*(?:<[^>]*>)?\s*"
    r"\(\s*\w+\s*:\s*&\s*(?:'\w+\s+)?str\s*,?\s*\)\s*->\s*bool\s*\{"
)
WEATHER_PROMPT = "What is the weather in Tokyo right now? Use the get_weather tool."
WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather for a location.",
        "parameters": {
            "type": "object",
            "properties": {
                "location": {"type": "string", "description": "City name"},
            },
            "required": ["location"],
        },
    },
}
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
CHAT_METRIC_NAMES = (
    "bare_last_ttft_ms",
    "bare_last_prefill_ms",
    "bare_last_decode_ms",
    "bare_last_decode_tok_s",
    "bare_dspark_accept_rate_pct",
    "bare_last_mean_k",
)
TIMEOUT_S = 900
API_KEY = ""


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


def chat_system_prompt(sys_words, nonce, tag="chat_temp1"):
    header = "run-nonce %s suite %s. " % (nonce, tag)
    header_words = max(1, len(header.split()))
    fill = max(1, int(sys_words) - header_words)
    body = " ".join(WORDS[i % len(WORDS)] for i in range(fill))
    return header + body


def auth_headers(url, headers=None):
    headers = dict(headers or {})
    path = url.split("?", 1)[0].rstrip("/")
    if API_KEY and not path.endswith("/health"):
        headers["Authorization"] = "Bearer " + API_KEY
    return headers


def http_json(url, payload, timeout=TIMEOUT_S, with_headers=False):
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers=auth_headers(url, {"Content-Type": "application/json"}),
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
            execution = resp.headers.get("X-Bare-Execution")
    except urllib.error.HTTPError as exc:
        try:
            detail = exc.read().decode("utf-8", "replace")
        except Exception:
            detail = ""
        raise RuntimeError("HTTP %s from %s: %s" % (exc.code, url, detail))
    except urllib.error.URLError as exc:
        raise RuntimeError("request to %s failed: %s" % (url, exc))
    try:
        parsed = json.loads(raw.decode("utf-8"))
    except ValueError as exc:
        raise RuntimeError("invalid JSON from %s: %s" % (url, exc))
    if with_headers:
        return parsed, execution
    return parsed


def http_get(url, timeout=30):
    req = urllib.request.Request(url, headers=auth_headers(url), method="GET")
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


def parse_chat_metrics(text):
    found = {name: None for name in CHAT_METRIC_NAMES}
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
    completion_details = usage.get("completion_tokens_details") or {}
    if not isinstance(completion_details, dict):
        completion_details = {}
    reasoning_tokens = completion_details.get("reasoning_tokens")
    if reasoning_tokens is None:
        reasoning_tokens = 0
    try:
        reasoning_tokens = int(reasoning_tokens)
    except (TypeError, ValueError):
        reasoning_tokens = 0
    try:
        completion_int = int(completion_tokens) if completion_tokens is not None else 0
    except (TypeError, ValueError):
        completion_int = 0
    visible_tokens = max(0, completion_int - reasoning_tokens)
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
    if reasoning is None:
        reasoning = ""
    return {
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached,
        "ttft_ms": ttft_ms,
        "decode_tok_s": decode_tok_s,
        "completion_tokens": completion_tokens,
        "reasoning_tokens": reasoning_tokens,
        "visible_tokens": visible_tokens,
        "prefill_tok_s": prefill_tok_s,
        "accepted_per_round": acc,
        "mean_k": mean_k,
        "content": content,
        "reasoning_content": reasoning,
        # Short runs can end inside the reasoning, which leaves `content` empty.
        "hash": hash_text(reasoning + content),
        "usage": usage,
    }


def chat(base, model, messages, max_tokens, temperature, reasoning_effort=None, tools=None):
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": int(max_tokens),
        "temperature": float(temperature),
        "stream": False,
    }
    if reasoning_effort is not None:
        payload["reasoning_effort"] = reasoning_effort
    if tools is not None:
        payload["tools"] = tools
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


def chat_sampled(
    base,
    model,
    messages,
    max_tokens,
    temperature,
    reasoning_effort,
    seed,
):
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": int(max_tokens),
        "temperature": float(temperature),
        "top_p": 1.0,
        "min_p": 0.005,
        "reasoning_effort": reasoning_effort,
        "seed": int(seed),
        "stream": False,
    }
    started = time.monotonic()
    raw, execution = http_json(
        base.rstrip("/") + "/v1/chat/completions",
        payload,
        with_headers=True,
    )
    elapsed_s = time.monotonic() - started
    parsed = usage_fields(raw)
    parsed["elapsed_s"] = elapsed_s
    parsed["elapsed_ms"] = elapsed_s * 1000.0
    parsed["execution"] = execution
    parsed["raw"] = raw
    parsed["reasoning_chars"] = len(parsed["reasoning_content"] or "")
    parsed["content_chars"] = len(parsed["content"] or "")
    return parsed


def snapshot_chat_turn(base, row):
    metrics = parse_chat_metrics(http_get(base.rstrip("/") + "/metrics"))
    return {
        "wall_s": row["elapsed_s"],
        "bare_last_ttft_ms": metrics["bare_last_ttft_ms"],
        "bare_last_prefill_ms": metrics["bare_last_prefill_ms"],
        "bare_last_decode_ms": metrics["bare_last_decode_ms"],
        "bare_last_decode_tok_s": metrics["bare_last_decode_tok_s"],
        "bare_dspark_accept_rate_pct": metrics["bare_dspark_accept_rate_pct"],
        "bare_last_mean_k": metrics["bare_last_mean_k"],
        "prompt_tokens": row["prompt_tokens"],
        "cached_tokens": row["cached_tokens"],
        "completion_tokens": row["completion_tokens"],
        "reasoning_tokens": row.get("reasoning_tokens", 0),
        "visible_tokens": row.get("visible_tokens", 0),
        "reasoning_chars": row["reasoning_chars"],
        "content_chars": row["content_chars"],
        "x_bare_execution": row["execution"],
        "metrics": metrics,
    }


def print_chat_row(label, record):
    print(
        "%s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s"
        % (
            label,
            fmt_num(record["wall_s"], 3),
            fmt_num(record["bare_last_ttft_ms"]),
            fmt_num(record["bare_last_prefill_ms"]),
            fmt_num(record["bare_last_decode_ms"]),
            fmt_num(record["bare_last_decode_tok_s"]),
            fmt_num(record["bare_dspark_accept_rate_pct"]),
            fmt_num(record["bare_last_mean_k"]),
            fmt_int(record["prompt_tokens"]),
            fmt_int(record["cached_tokens"]),
            fmt_int(record["completion_tokens"]),
            fmt_int(record.get("reasoning_tokens", 0)),
            fmt_int(record.get("visible_tokens", 0)),
            fmt_int(record["reasoning_chars"]),
            fmt_int(record["content_chars"]),
            record["x_bare_execution"] or "—",
        )
    )


def mean_or_none(values):
    nums = []
    for value in values:
        if value is None:
            return None
        try:
            nums.append(float(value))
        except (TypeError, ValueError):
            return None
    if not nums:
        return None
    return sum(nums) / float(len(nums))


def metric_delta(before, after, name):
    return float(after[name]) - float(before[name])


def needle_prompt(nonce):
    filler = synthetic_prompt(NEEDLE_WORDS, nonce, "needle").split(" ")
    middle = len(filler) // 2
    return "%s. The secret code is %s. %s.\n\n%s" % (
        " ".join(filler[:middle]),
        NEEDLE,
        " ".join(filler[middle:]),
        "What is the secret code stated in the text above? Reply with only the code.",
    )


def check_needle(row):
    return NEEDLE in row["content"]


def check_arithmetic(row, product):
    """Takes 287,663 and the LaTeX 287{,}663 as well."""
    return str(product) in re.sub(r"[\s,{}]", "", row["content"])


def run_arithmetic(base, model, minimum):
    """One record for all of ARITHMETIC_PAIRS, with the timing of the first."""
    record = {"check": "arithmetic", "minimum": minimum, "of": len(ARITHMETIC_PAIRS), "cases": []}
    for a, b in ARITHMETIC_PAIRS:
        case = {"case": "%d * %d" % (a, b), "passed": False}
        try:
            row = chat(
                base,
                model,
                [{"role": "user", "content": ARITHMETIC_PROMPT % (a, b)}],
                max_tokens=512,
                temperature=0,
                reasoning_effort="none",
            )
        except (RuntimeError, OSError) as exc:
            case["error"] = str(exc)
        else:
            case["passed"] = check_arithmetic(row, a * b)
            case["content"] = row["content"]
            if not record["cases"]:
                record.update(timing_fields(row))
        record["cases"].append(case)
    record["score"] = sum(case["passed"] for case in record["cases"])
    record["passed"] = record["score"] >= minimum
    return record


def check_code(row):
    """The requested signature, followed by a closed and non-empty body."""
    text = row["content"]
    for match in CODE_SIGNATURE.finditer(text):
        depth = 1
        for pos in range(match.end(), len(text)):
            if text[pos] == "{":
                depth += 1
            elif text[pos] == "}":
                depth -= 1
                if depth == 0:
                    if text[match.end():pos].strip():
                        return True
                    break
    return False


def tool_calls(row):
    choice = ((row["raw"].get("choices") or [{}])[0]) or {}
    return (choice.get("message") or {}).get("tool_calls") or []


def check_tool_call(row):
    for call in tool_calls(row):
        function = call.get("function") or {}
        if function.get("name") != "get_weather":
            continue
        try:
            arguments = json.loads(function.get("arguments") or "")
        except (TypeError, ValueError):
            continue
        if isinstance(arguments, dict) and "tokyo" in str(arguments.get("location")).lower():
            return True
    return False


def snippet(text, limit=80):
    text = " ".join(text.split()).replace("|", "/")
    return text if len(text) <= limit else text[:limit] + "..."


def timing_fields(row):
    # chat() substitutes wall time for a missing ttft_ms; keep the two apart here.
    return {
        "prompt_tokens": row["prompt_tokens"],
        "cached_tokens": row["cached_tokens"],
        "completion_tokens": row["completion_tokens"],
        "ttft_ms": row["usage"].get("ttft_ms"),
        "total_ms": row["elapsed_ms"],
    }


def run_shared_sys_suite(base, model, sys_words, nonce):
    print()
    print("suite shared_sys")
    print("Conv | Prompt Tok | Cached Tok | TTFT (ms) | Total (ms)")
    system_prompt = chat_system_prompt(sys_words, nonce, "shared_sys")
    result = {
        "system_prompt_words": len(system_prompt.split()),
        "nonce": nonce,
        "conversations": [],
    }
    for label, question in (("A", SHARED_QUESTION_A), ("B", SHARED_QUESTION_B)):
        row = chat(
            base,
            model,
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": question},
            ],
            max_tokens=64,
            temperature=0,
            reasoning_effort="none",
            tools=[WEATHER_TOOL],
        )
        record = {"id": label, "question": question, "hash": row["hash"]}
        record.update(timing_fields(row))
        result["conversations"].append(record)
        print(
            "%s | %s | %s | %s | %s"
            % (
                label,
                fmt_int(record["prompt_tokens"]),
                fmt_int(record["cached_tokens"]),
                fmt_num(record["ttft_ms"]),
                fmt_num(record["total_ms"]),
            )
        )
    print("json: %s" % (json.dumps({"shared_sys": result}),))
    return result


def run_fast_quality_suite(base, model, nonce, min_arithmetic):
    print()
    print("suite fast_quality")
    print("Check | Result | Prompt Tok | TTFT (ms) | Total (ms) | Detail")
    checks = (
        ("needle", needle_prompt(nonce), 64, None, check_needle),
        ("arithmetic", None, 0, None, None),
        ("code", CODE_PROMPT, 512, None, check_code),
        ("tool_call", WEATHER_PROMPT, 256, [WEATHER_TOOL], check_tool_call),
    )
    records = []
    for name, prompt, max_tokens, tools, check in checks:
        if name == "arithmetic":
            record = run_arithmetic(base, model, min_arithmetic)
            records.append(record)
            wrong = [case["case"] for case in record["cases"] if not case["passed"]]
            print(
                "arithmetic | %s | %s | %s | %s | %d/%d right, needs %d%s"
                % (
                    "PASS" if record["passed"] else "FAIL",
                    fmt_int(record.get("prompt_tokens")),
                    fmt_num(record.get("ttft_ms")),
                    fmt_num(record.get("total_ms")),
                    record["score"],
                    record["of"],
                    min_arithmetic,
                    "; wrong: " + ", ".join(wrong) if wrong else "",
                )
            )
            continue
        record = {"check": name, "passed": False}
        try:
            row = chat(
                base,
                model,
                [{"role": "user", "content": prompt}],
                max_tokens=max_tokens,
                temperature=0,
                reasoning_effort="none",
                tools=tools,
            )
        except (RuntimeError, OSError) as exc:
            record["error"] = str(exc)
            detail = "request failed: %s" % (exc,)
        else:
            record["passed"] = check(row)
            record.update(timing_fields(row))
            record["content"] = row["content"]
            record["tool_calls"] = tool_calls(row)
            detail = row["content"]
            if record["tool_calls"]:
                detail = json.dumps(record["tool_calls"])
        records.append(record)
        print(
            "%s | %s | %s | %s | %s | %s"
            % (
                name,
                "PASS" if record["passed"] else "FAIL",
                fmt_int(record.get("prompt_tokens")),
                fmt_num(record.get("ttft_ms")),
                fmt_num(record.get("total_ms")),
                snippet(detail) or "(empty response)",
            )
        )
    result = {
        "passed": all(record["passed"] for record in records),
        "nonce": nonce,
        "checks": records,
    }
    print("json: %s" % (json.dumps({"fast_quality": result}),))
    return result


def stream_chat(base, model, prompt, index):
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 256,
        "temperature": 1.0,
        "top_p": 1.0,
        "min_p": 0.005,
        "reasoning_effort": "low",
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        base.rstrip("/") + "/v1/chat/completions",
        data=body,
        headers=auth_headers(
            base.rstrip("/") + "/v1/chat/completions",
            {"Content-Type": "application/json"},
        ),
        method="POST",
    )
    started = time.monotonic()
    ttft_ms = None
    usage = {}
    delta_count = 0
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT_S) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if not data or data == "[DONE]":
                    continue
                try:
                    chunk = json.loads(data)
                except ValueError:
                    continue
                if isinstance(chunk.get("usage"), dict):
                    usage = chunk["usage"]
                for choice in chunk.get("choices") or []:
                    delta = choice.get("delta") or {}
                    if delta.get("content") or delta.get("reasoning_content"):
                        delta_count += 1
                        if ttft_ms is None:
                            ttft_ms = (time.monotonic() - started) * 1000.0
    except urllib.error.HTTPError as exc:
        try:
            detail = exc.read().decode("utf-8", "replace")
        except Exception:
            detail = ""
        raise RuntimeError("HTTP %s from %s: %s" % (exc.code, req.full_url, detail))
    except urllib.error.URLError as exc:
        raise RuntimeError("request to %s failed: %s" % (req.full_url, exc))
    wall_s = time.monotonic() - started
    completion_tokens = usage.get("completion_tokens")
    if completion_tokens is None:
        completion_tokens = delta_count if delta_count else None
    decode_tok_s = None
    if completion_tokens is not None and ttft_ms is not None:
        decode_s = wall_s - (ttft_ms / 1000.0)
        if decode_s > 0:
            decode_tok_s = float(completion_tokens) / decode_s
    elif completion_tokens is not None and wall_s > 0:
        decode_tok_s = float(completion_tokens) / wall_s
    return {
        "id": index + 1,
        "prompt": prompt,
        "ttft_ms": ttft_ms,
        "wall_s": wall_s,
        "completion_tokens": completion_tokens,
        "decode_tok_s": decode_tok_s,
        "prompt_tokens": usage.get("prompt_tokens"),
        "usage": usage,
    }


def run_concurrent_suite(base, model, concurrency, nonce):
    print()
    print("suite concurrent_c%d" % (concurrency,))
    print("Stream | TTFT (ms) | Wall (s) | Completion Tok | Decode (tok/s)")
    prompts = list(CONCURRENT_PROMPTS[:concurrency])
    records = [None] * concurrency
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = {
            pool.submit(stream_chat, base, model, prompt, idx): idx
            for idx, prompt in enumerate(prompts)
        }
        for future, idx in futures.items():
            try:
                records[idx] = future.result()
            except (RuntimeError, OSError) as exc:
                records[idx] = {
                    "id": idx + 1,
                    "prompt": prompts[idx],
                    "ttft_ms": None,
                    "wall_s": None,
                    "completion_tokens": None,
                    "decode_tok_s": None,
                    "prompt_tokens": None,
                    "error": str(exc),
                }
    for record in records:
        print(
            "%s | %s | %s | %s | %s"
            % (
                record["id"],
                fmt_num(record.get("ttft_ms")),
                fmt_num(record.get("wall_s"), 3),
                fmt_int(record.get("completion_tokens")),
                fmt_num(record.get("decode_tok_s")),
            )
        )
        if record.get("error"):
            print("  error: %s" % (record["error"],))
    walls = [r["wall_s"] for r in records if r.get("wall_s") is not None]
    max_wall_s = max(walls) if walls else None
    total_completion = sum(
        int(r["completion_tokens"])
        for r in records
        if r.get("completion_tokens") is not None
    )
    aggregate_tok_s = None
    if max_wall_s and total_completion:
        aggregate_tok_s = total_completion / max_wall_s
    decodes = [r["decode_tok_s"] for r in records if r.get("decode_tok_s") is not None]
    sum_decode_tok_s = sum(decodes) if decodes else None
    print(
        "aggregate: total_completion_tokens=%s max_wall_s=%s "
        "wall-clock aggregate decode tok/s=%s sum decode tok/s=%s"
        % (
            fmt_int(total_completion),
            fmt_num(max_wall_s, 3),
            fmt_num(aggregate_tok_s),
            fmt_num(sum_decode_tok_s),
        )
    )
    result = {
        "concurrency": concurrency,
        "nonce": nonce,
        "temperature": 1.0,
        "top_p": 1.0,
        "min_p": 0.005,
        "reasoning_effort": "low",
        "max_tokens": 256,
        "stream": True,
        "stream_options": {"include_usage": True},
        "streams": records,
        "total_completion_tokens": total_completion,
        "max_wall_s": max_wall_s,
        "aggregate_decode_tok_s": aggregate_tok_s,
        "sum_decode_tok_s": sum_decode_tok_s,
    }
    print("json: %s" % (json.dumps({"concurrent_c%d" % (concurrency,): result}),))
    return result


def main():
    if len(sys.argv) < 13:
        die("internal: missing benchmark arguments", 2)
    base = sys.argv[1]
    model = sys.argv[2]
    lengths = [int(part) for part in sys.argv[3].split(",") if part]
    prose_tokens = int(sys.argv[4])
    suite = sys.argv[5]
    json_out = sys.argv[6]
    chat_temp = float(sys.argv[7])
    chat_effort = sys.argv[8]
    chat_seed = int(sys.argv[9])
    chat_sys_words = int(sys.argv[10])
    global API_KEY
    API_KEY = sys.argv[11]
    min_arithmetic = int(sys.argv[12])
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
            "chat_temp": chat_temp,
            "chat_effort": chat_effort,
            "chat_seed": chat_seed,
            "chat_sys_words": chat_sys_words,
            "chat_top_p": 1.0,
            "chat_min_p": 0.005,
        },
        "cold": [],
        "strip": None,
        "prose": [],
        "chat_temp1": None,
        "concurrent_c2": None,
        "concurrent_c4": None,
    }

    try:
        health = http_get(base.rstrip("/") + "/health")
    except RuntimeError as exc:
        die("health check failed: %s" % (exc,))
    print("health: %s" % (health.strip().splitlines()[0] if health.strip() else "ok",))

    run_cold = suite in ("all", "cold")
    run_strip = suite in ("all", "strip")
    run_prose = suite in ("all", "prose")
    run_chat_temp1 = suite == "chat_temp1"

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

        if run_chat_temp1:
            print()
            print("suite chat_temp1")
            system_prompt = chat_system_prompt(chat_sys_words, nonce)
            history = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": CHAT_TURN1},
            ]
            records = []

            def run_chat_request(label, messages, max_tokens):
                row = chat_sampled(
                    base,
                    model,
                    messages,
                    max_tokens=max_tokens,
                    temperature=chat_temp,
                    reasoning_effort=chat_effort,
                    seed=chat_seed,
                )
                record = snapshot_chat_turn(base, row)
                record["id"] = label
                record["max_tokens"] = max_tokens
                record["stripped_assistant"] = row["content"]
                records.append(record)
                print_chat_row(label, record)
                return row

            print(
                "Turn | Wall (s) | TTFT (ms) | Prefill (ms) | Decode (ms) | "
                "Decode (tok/s) | Acc (%) | Mean K | Prompt Tok | Cached Tok | "
                "Out Tok | reason_tok | vis_tok | Reason Chars | Content Chars | X-Bare-Execution"
            )
            turn1 = run_chat_request("1", history, 512)
            history.append({"role": "assistant", "content": turn1["content"]})

            run_chat_request(
                "background",
                [{"role": "user", "content": CHAT_BACKGROUND}],
                32,
            )

            history.append({"role": "user", "content": CHAT_TURN2})
            turn2 = run_chat_request("2", history, 512)
            history.append({"role": "assistant", "content": turn2["content"]})

            history.append({"role": "user", "content": CHAT_TURN3})
            turn3 = run_chat_request("3", history, 512)
            history.append({"role": "assistant", "content": turn3["content"]})

            history.append({"role": "user", "content": CHAT_TURN4})
            run_chat_request("4", history, 512)

            followups = [row for row in records if row["id"] in ("2", "3", "4")]
            cached_total = 0
            cached_ok = True
            for row in followups:
                if row["cached_tokens"] is None:
                    cached_ok = False
                    break
                cached_total += int(row["cached_tokens"])
            aggregate = {
                "mean_ttft_ms": mean_or_none([row["bare_last_ttft_ms"] for row in followups]),
                "mean_total_latency_s": mean_or_none([row["wall_s"] for row in followups]),
                "mean_decode_tok_s": mean_or_none(
                    [row["bare_last_decode_tok_s"] for row in followups]
                ),
                "mean_acceptance_pct": mean_or_none(
                    [row["bare_dspark_accept_rate_pct"] for row in followups]
                ),
                "mean_mean_k": mean_or_none([row["bare_last_mean_k"] for row in followups]),
                "total_cached_tokens": cached_total if cached_ok else None,
                "total_reasoning_tokens": sum(
                    int(row.get("reasoning_tokens") or 0) for row in followups
                ),
                "mean_reasoning_tokens": mean_or_none(
                    [row.get("reasoning_tokens") for row in followups]
                ),
            }
            report["chat_temp1"] = {
                "system_prompt_words": len(system_prompt.split()),
                "system_prompt_chars": len(system_prompt),
                "nonce": nonce,
                "temperature": chat_temp,
                "top_p": 1.0,
                "min_p": 0.005,
                "reasoning_effort": chat_effort,
                "seed": chat_seed,
                "turns": [
                    {key: value for key, value in row.items() if key != "stripped_assistant"}
                    for row in records
                ],
                "aggregate_turns_2_4": aggregate,
            }
            print("Turns 2-4 aggregate:")
            print("  mean TTFT (ms): %s" % (fmt_num(aggregate["mean_ttft_ms"]),))
            print("  mean total latency (s): %s" % (fmt_num(aggregate["mean_total_latency_s"], 3),))
            print("  mean decode tok/s: %s" % (fmt_num(aggregate["mean_decode_tok_s"]),))
            print("  mean acceptance %%: %s" % (fmt_num(aggregate["mean_acceptance_pct"]),))
            print("  mean mean_k: %s" % (fmt_num(aggregate["mean_mean_k"]),))
            print("  total cached tokens: %s" % (fmt_int(aggregate["total_cached_tokens"]),))
            print(
                "  total reasoning tokens: %s"
                % (fmt_int(aggregate["total_reasoning_tokens"]),)
            )
            print(
                "  mean reasoning tokens: %s"
                % (fmt_num(aggregate["mean_reasoning_tokens"]),)
            )

        if suite == "shared_sys":
            report["shared_sys"] = run_shared_sys_suite(base, model, chat_sys_words, nonce)

        if suite == "fast_quality":
            report["fast_quality"] = run_fast_quality_suite(
                base, model, nonce, min_arithmetic
            )

        if suite == "concurrent_c2":
            report["concurrent_c2"] = run_concurrent_suite(base, model, 2, nonce)

        if suite == "concurrent_c4":
            report["concurrent_c4"] = run_concurrent_suite(base, model, 4, nonce)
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
    if suite == "fast_quality" and not report["fast_quality"]["passed"]:
        failed = [row["check"] for row in report["fast_quality"]["checks"] if not row["passed"]]
        die("fast_quality failed: %s" % (", ".join(failed),))
    print("bench_nemochonk_longctx: done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
PYEOF
