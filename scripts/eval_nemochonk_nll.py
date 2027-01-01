#!/usr/bin/env python3
"""Compare ``--mode exact`` vs ``--mode fast`` teacher-forced prefill NLL.

Wave 7 / W7-H1 harness for NemoChonk-Nano-95B. For each of eight domain
prompts the script runs ``bare bench --eval-nll`` twice (once per mode)
under ``flock /tmp/bare-gpu.lock``, parses the ``BARE_BENCH_JSON`` line,
and reports per-domain and token-weighted aggregate NLL deltas, per-token
absolute NLL differences, and top-1 next-token agreement.

Standard library only. CPU-only modes: ``--dry-run`` and ``--self-test``
never spawn a subprocess.
"""

import argparse
import json
import math
import os
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOCK_FILE = "/tmp/bare-gpu.lock"
DEFAULT_MODEL = os.environ.get(
    "NEMOCHONK_MODEL_DIR", "/home/spark/NemoChonk-Nano-95B-A7B-Preview"
)
DEFAULT_BARE = str(ROOT / "target/release/bare")

DOMAIN_ORDER = [
    "rust_code",
    "python_algo",
    "math_proof",
    "tool_transcript",
    "tech_prose",
    "copy_code",
    "cuda_long_8k",
    "cuda_long_24k",
]

FILE_DOMAINS = {
    "copy_code": ROOT / "benchmarks/v0.9-qwen4/copy_prompt.txt",
    "cuda_long_8k": ROOT / "benchmarks/reference/long_8k.txt",
    "cuda_long_24k": ROOT / "benchmarks/reference/long_24k.txt",
}

NLL_REQUIRED_KEYS = (
    "evaluated_tokens",
    "mean_nll",
    "perplexity",
    "target_top1_matches",
    "target_top1_acc",
    "top1_ids",
    "token_nlls",
)


class EvalError(RuntimeError):
    """Loud, user-facing harness failure (bad subprocess output, bad schema)."""


# ---------------------------------------------------------------------------
# Embedded domain prompts (deterministic; no external files)
# ---------------------------------------------------------------------------

RUST_CODE_PROMPT = """\
Review and extend the following Rust module. It implements a bounded ring
buffer for timestamped inference events, a small error taxonomy, and a
cache trait with two implementations. Keep the public API stable, preserve
insertion order on eviction, and add the missing unit tests.

```rust
use std::collections::VecDeque;
use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CacheError {
    CapacityZero,
    KeyNotFound(String),
    BufferFull,
    InvalidTimestamp(u64),
}

impl fmt::Display for CacheError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CacheError::CapacityZero => write!(f, "capacity must be greater than zero"),
            CacheError::KeyNotFound(key) => write!(f, "key not found: {key}"),
            CacheError::BufferFull => write!(f, "ring buffer is full"),
            CacheError::InvalidTimestamp(ts) => write!(f, "invalid timestamp: {ts}"),
        }
    }
}

impl std::error::Error for CacheError {}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Event {
    pub seq: u64,
    pub timestamp_ms: u64,
    pub payload: Vec<u8>,
}

pub trait EventCache {
    fn insert(&mut self, event: Event) -> Result<(), CacheError>;
    fn get(&self, seq: u64) -> Result<&Event, CacheError>;
    fn len(&self) -> usize;
    fn is_empty(&self) -> bool;
    fn clear(&mut self);
}

#[derive(Debug, Clone)]
pub struct RingBufferCache {
    capacity: usize,
    entries: VecDeque<Event>,
}

impl RingBufferCache {
    pub fn new(capacity: usize) -> Result<Self, CacheError> {
        if capacity == 0 {
            return Err(CacheError::CapacityZero);
        }
        Ok(Self { capacity, entries: VecDeque::with_capacity(capacity) })
    }

    pub fn oldest(&self) -> Option<&Event> {
        self.entries.front()
    }

    pub fn newest(&self) -> Option<&Event> {
        self.entries.back()
    }
}

impl EventCache for RingBufferCache {
    fn insert(&mut self, event: Event) -> Result<(), CacheError> {
        if event.timestamp_ms == 0 {
            return Err(CacheError::InvalidTimestamp(event.timestamp_ms));
        }
        if self.entries.len() == self.capacity {
            self.entries.pop_front();
        }
        self.entries.push_back(event);
        Ok(())
    }

    fn get(&self, seq: u64) -> Result<&Event, CacheError> {
        self.entries
            .iter()
            .find(|event| event.seq == seq)
            .ok_or_else(|| CacheError::KeyNotFound(seq.to_string()))
    }

    fn len(&self) -> usize {
        self.entries.len()
    }

    fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    fn clear(&mut self) {
        self.entries.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_zero_capacity() {
        assert!(matches!(RingBufferCache::new(0), Err(CacheError::CapacityZero)));
    }

    #[test]
    fn evicts_oldest_when_full() {
        let mut cache = RingBufferCache::new(2).unwrap();
        for seq in 1..=3u64 {
            cache.insert(Event { seq, timestamp_ms: seq * 10, payload: vec![seq as u8] }).unwrap();
        }
        assert_eq!(cache.len(), 2);
        assert_eq!(cache.oldest().unwrap().seq, 2);
        assert!(matches!(cache.get(1), Err(CacheError::KeyNotFound(_))));
    }
}
```

Extend this module with a second `EventCache` implementation backed by a
hash map plus a recency list, so that `get` refreshes recency and eviction
removes the least recently used entry instead of the oldest inserted one.
Document the difference in eviction policy, keep error handling identical,
and write tests covering capacity eviction, recency refresh on read,
missing-key errors, and clearing. Do not change the `Event` or
`CacheError` definitions, and do not introduce async code or external
crates.
"""

PYTHON_ALGO_PROMPT = '''\
Review and complete the following Python module. It provides Dijkstra and
A* shortest-path search over weighted graphs, interval merging, and a
bounded LRU cache. The public API must stay stable, all functions must be
fully typed, and every public function needs a docstring that states its
time complexity and its behaviour on empty input.

```python
"""Shortest-path search, interval merging, and an LRU cache.

Standard library only. Graphs are represented as adjacency dictionaries
mapping a node to a list of ``(neighbour, weight)`` pairs.
"""

from __future__ import annotations

import heapq
from collections import OrderedDict
from typing import Callable, Hashable, Iterable, TypeVar

Node = Hashable
Weight = float
Graph = dict[Node, list[tuple[Node, Weight]]]
Interval = tuple[int, int]
T = TypeVar("T")


def dijkstra(graph: Graph, start: Node, goal: Node | None = None) -> dict[Node, Weight]:
    """Return the shortest distance from ``start`` to every reachable node.

    Runs in O(E log V) time. Unreachable nodes are omitted from the result.
    An empty graph returns an empty dictionary.
    """
    distances: dict[Node, Weight] = {start: 0.0}
    heap: list[tuple[Weight, Node]] = [(0.0, start)]
    while heap:
        current_dist, node = heapq.heappop(heap)
        if current_dist > distances.get(node, math.inf):
            continue
        if goal is not None and node == goal:
            break
        for neighbour, weight in graph.get(node, []):
            candidate = current_dist + weight
            if candidate < distances.get(neighbour, math.inf):
                distances[neighbour] = candidate
                heapq.heappush(heap, (candidate, neighbour))
    return distances


def astar(graph: Graph, start: Node, goal: Node,
          heuristic: Callable[[Node], Weight]) -> list[Node] | None:
    """Return a shortest path from ``start`` to ``goal`` using A* search.

    The heuristic must be admissible. Returns ``None`` when ``goal`` is
    unreachable. Runs in O(E log V) time for a consistent heuristic.
    """
    raise NotImplementedError


def merge_intervals(intervals: Iterable[Interval]) -> list[Interval]:
    """Merge overlapping or touching closed intervals.

    Returns a new sorted list of disjoint intervals. Empty input returns
    an empty list. Runs in O(n log n) time, dominated by the sort.
    """
    raise NotImplementedError


class LRUCache:
    """A fixed-capacity cache that evicts the least recently used entry."""

    def __init__(self, capacity: int) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self._capacity = capacity
        self._store: OrderedDict[Node, T] = OrderedDict()

    def get(self, key: Node) -> T | None:
        """Return the value for ``key``, or ``None`` when absent."""
        raise NotImplementedError

    def put(self, key: Node, value: T) -> None:
        """Insert or update ``key`` and mark it as most recently used."""
        raise NotImplementedError

    def __len__(self) -> int:
        return len(self._store)
```

Complete `astar`, `merge_intervals`, and both `LRUCache` methods. `astar`
must reconstruct the path from parent pointers, must not expand a node
whose best known cost has already improved, and must handle a start node
that equals the goal. `merge_intervals` must treat intervals that share an
endpoint as overlapping. `LRUCache.get` must refresh recency, and `put`
must evict the least recently used entry when the cache is full. Add
unit tests for a diamond-shaped graph, an unreachable goal, touching
intervals, and eviction after a read refreshes recency.
'''

MATH_PROOF_PROMPT = """\
Prove the following statements rigorously, showing every step. State any
theorems you use, justify each algebraic manipulation, and handle edge
cases explicitly. Do not skip the base case, the induction step, or the
verification that a proposed inverse actually satisfies the defining
equation.

1. By induction on n, prove that the sum of the first n odd positive
integers equals n squared, for every positive integer n. Then use the
result to evaluate the sum of the first 100 odd positive integers, and
explain why the induction hypothesis is applied to n rather than to n + 1
in the step.

2. Prove that if a and b are integers with a congruent to b modulo m,
then a squared is congruent to b squared modulo m, and conversely that
a squared congruent to b squared modulo m does not in general imply
a congruent to b modulo m. Give a concrete counterexample for the
converse with m = 8, and characterise exactly when the converse does
hold for prime moduli.

3. Let A be the 2 by 2 matrix with entries 1, 2 in the first row and
3, 4 in the second row. Compute its characteristic polynomial, find both
eigenvalues in closed form, and verify that each eigenvalue satisfies
the characteristic equation by direct substitution. Then determine
whether A is diagonalisable over the real numbers, and if so exhibit
the diagonalising matrix P and the diagonal matrix D such that A equals
P D P inverse.

4. Count the number of subsets of an n-element set that contain no two
consecutive elements when the elements are arranged in a line. Prove
that this count equals the Fibonacci number F sub n+2, where F sub 1
and F sub 2 both equal 1, by conditioning on whether the first element
is included. Check the formula for n = 0, 1, 2, and 3 by explicit
enumeration, and explain why the recurrence for the count matches the
Fibonacci recurrence term by term.

5. Show that the greatest common divisor of 84 and 120 is 12 using the
Euclidean algorithm, recording every quotient and remainder. Then use
the extended Euclidean algorithm to find integers x and y such that
84 x + 120 y = 12, and verify the identity by direct arithmetic. State
Bezout's identity and explain why the algorithm terminates.
"""

TOOL_TRANSCRIPT_PROMPT = """\
The following is a transcript of an assistant debugging a failing
prefill benchmark on a unified-memory GPU workstation. Read it carefully
and continue the investigation from where it stops. Preserve the tool
call format exactly, do not invent tool results, and state what you
would check next and why.

User: The prefill benchmark on the GB10 is slower than yesterday. The
same 4096-token prompt took 210 milliseconds yesterday and 340
milliseconds today. Nothing in the model changed. Can you find out why?

Assistant: I will check whether the server is still running, what is
listening on the expected port, and whether the GPU is busy with
something else before I touch any configuration.

Assistant tool call:
{"tool": "terminal", "arguments": {"command": "ss -tlnp | grep -E ':8080|:8888' ; nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv"}}

Tool result:
{"exit_code": 0, "stdout": "LISTEN 0 4096 127.0.0.1:8080 0.0.0.0:* users:((\\"bare\\",pid=41207,fd=9))\\nutilization.gpu [%], memory.used [MiB], memory.total [MiB]\\n31 %, 61240 MiB, 137388 MiB\\n"}

Assistant: The server is up and bound to loopback only, and the GPU is
not saturated. The slowdown is probably in the prefill path itself, not
in contention. I will rerun the benchmark with the same flags and
compare the JSON output field by field.

Assistant tool call:
{"tool": "terminal", "arguments": {"command": "flock /tmp/bare-gpu.lock ./target/release/bare bench /home/spark/NemoChonk-Nano-95B-A7B-Preview --tokens 1 --warmup 0 --iters 1 --json --no-color --fp8-trunk --fp8-gdp --max-seq-len 32768 --mode exact --prompt-file /tmp/prefill_4096.txt"}}

Tool result:
{"exit_code": 0, "stdout": "BARE_BENCH_JSON {\\"prefill_tok_s\\": 12041.5, \\"ttft_ms\\": 341.2, \\"decode_tok_s\\": 58.4, \\"output_hash\\": \\"9f2ac41d\\", \\"mode\\": \\"exact\\"}\\n"}

User: Yesterday the same command printed prefill_tok_s 19486.0 and
ttft_ms 210.4. The output hash is identical, so the results are correct,
just slower. What changed?

Assistant: Identical output hash with a slower prefill points at a
kernel or scheduling change rather than a correctness change. I will
check the recent commits, the environment variables that select kernel
variants, and whether the machine is thermally throttled.

Assistant tool call:
{"tool": "terminal", "arguments": {"command": "git log --oneline -5 ; env | grep -i BARE ; nvidia-smi --query-gpu=temperature.gpu,power.draw,clocks.sm --format=csv"}}

Tool result:
{"exit_code": 0, "stdout": "7e7314b Merge pull request #161 from thefullctx/thefullctx/wave-6-gb10-speedup\\nc211ca3 Wave 6: compare fast_quality arithmetic with baselines, record GB10 numbers\\nBARE_PREFILL_CHUNK=256\\ntemperature.gpu, power.draw [W], clocks.sm [MHz]\\n44, 61.2 W, 1830 MHz\\n"}

Assistant: The GPU is cool and running at full clocks, so throttling is
ruled out. The only suspicious difference is BARE_PREFILL_CHUNK=256 in
the environment, which was not set yesterday. A smaller prefill chunk
means more kernel launches and more repeated weight reads for the same
prompt. I will rerun with the variable unset and with it set to 1024 to
confirm the hypothesis before changing any default.

Continue: write the next assistant message and the next tool call you
would make, then state the expected result if the hypothesis is right
and the alternative explanation you would pursue if it is wrong.
"""

TECH_PROSE_PROMPT = """\
Write a technical essay for systems engineers about why prefill and
decode behave so differently on unified-memory accelerators, and what
that implies for serving large sparse mixture-of-experts models.

Start from the memory hierarchy. On a discrete GPU the host and device
have separate memories joined by a bus, so moving weights or activations
across that bus is a first-order cost. On a unified-memory machine such
as a laptop-class GB10 with 128 gigabytes of shared LPDDR5x memory, the
processor and the accelerator read from the same physical memory, which
removes the copy but also means every byte of weight traffic competes
with every byte of activation traffic on a single 237 gigabyte per
second bus. Prefill is compute bound in a way decode is not: a long
prompt is processed as one large matrix multiplication, so arithmetic
intensity is high and the kernels can saturate the tensor cores if the
weights are streamed efficiently. Decode, by contrast, generates one
token at a time, so each step reads the full set of active expert
weights for a single position and the arithmetic intensity collapses.
That asymmetry is why a model can prefill tens of thousands of tokens
per second and still decode at only a few dozen tokens per second.

Then discuss the KV cache. Every attention layer that is not sliding
window must retain keys and values for the whole context, and at 262
thousand tokens that cache can dwarf the weights. Paging the cache in
fixed-size blocks, as in vLLM style block managers, lets the scheduler
share prefixes between requests and reclaim blocks without copying, but
it also introduces indirection: a logical position no longer maps to a
contiguous address, so attention kernels must gather through a block
table. Demand paging the cache to NVMe, as in VMM style designs, trades
latency for capacity, and the trade only pays when the working set of
active blocks fits in device memory and the eviction policy keeps hot
blocks resident. The right question is therefore not how much cache
fits, but how often the hot set is touched relative to the cost of a
page fault.

Finally, cover speculative decoding. A small draft model proposes
several tokens, the large model verifies them in one parallel forward
pass, and accepted tokens are kept while the first rejected token is
replaced by a correction from the target distribution. The win depends
on the acceptance rate: when the draft agrees with the target most of
the time, one verification pass yields several tokens for the price of
one decode step; when it disagrees, the draft work is wasted and the
pass yields a single token. Acceptance is highest on predictable text
such as code and tool transcripts and lowest on open-ended prose, so
the same drafter can be a large win on one workload and a small loss on
another. A serving system should therefore measure acceptance per
workload, adapt the draft length, and fall back to plain decode when
the measured rate falls below break even.
"""


# ---------------------------------------------------------------------------
# Prompt loading
# ---------------------------------------------------------------------------

def load_prompt(name: str) -> str:
    """Return the prompt text for ``name`` (embedded or read from disk)."""
    if name in FILE_DOMAINS:
        path = FILE_DOMAINS[name]
        if not path.is_file():
            raise EvalError(f"domain {name!r}: prompt file not found: {path}")
        try:
            return path.read_text(encoding="utf-8")
        except OSError as exc:
            raise EvalError(f"domain {name!r}: cannot read {path}: {exc}") from exc
    embedded = {
        "rust_code": RUST_CODE_PROMPT,
        "python_algo": PYTHON_ALGO_PROMPT,
        "math_proof": MATH_PROOF_PROMPT,
        "tool_transcript": TOOL_TRANSCRIPT_PROMPT,
        "tech_prose": TECH_PROSE_PROMPT,
    }
    if name not in embedded:
        raise EvalError(f"unknown domain: {name!r}")
    return embedded[name]


def load_prompts(names) -> list:
    """Return ``[(domain, text), ...]`` in the requested order."""
    return [(name, load_prompt(name)) for name in names]


# ---------------------------------------------------------------------------
# Subprocess contract
# ---------------------------------------------------------------------------

def build_command(args, mode: str, prompt_file: str) -> list:
    """Build the exact ``flock ... bare bench ...`` argv for one run."""
    if mode not in ("exact", "fast"):
        raise EvalError(f"invalid mode: {mode!r}")
    cmd = [
        "flock",
        LOCK_FILE,
        args.bare,
        "bench",
        args.model,
        "--eval-nll",
        "--tokens",
        "1",
        "--warmup",
        "0",
        "--iters",
        "1",
        "--json",
        "--no-color",
    ]
    if args.fp8_trunk:
        cmd.append("--fp8-trunk")
    if args.fp8_gdp:
        cmd.append("--fp8-gdp")
    if args.max_seq_len is not None:
        cmd.extend(["--max-seq-len", str(args.max_seq_len)])
    cmd.extend(["--mode", mode])
    cmd.extend(args.extra_flag or [])
    cmd.extend(["--prompt-file", prompt_file])
    return cmd


def parse_bench_json(output: str, context: str) -> dict:
    """Extract and decode the first ``BARE_BENCH_JSON`` line from output."""
    for line in output.splitlines():
        if line.startswith("BARE_BENCH_JSON "):
            try:
                data = json.loads(line[len("BARE_BENCH_JSON "):])
            except json.JSONDecodeError as exc:
                raise EvalError(
                    f"{context}: malformed BARE_BENCH_JSON line: {exc}"
                ) from exc
            if not isinstance(data, dict):
                raise EvalError(f"{context}: BARE_BENCH_JSON payload is not an object")
            return data
    raise EvalError(
        f"{context}: no BARE_BENCH_JSON line in output "
        f"(tail: {output.strip()[-2000:]!r})"
    )


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def validate_nll(nll, domain: str, mode: str) -> dict:
    """Validate one ``nll`` payload against the W7-A0 schema."""
    context = f"domain {domain!r} mode {mode!r}"
    if not isinstance(nll, dict):
        raise EvalError(f"{context}: missing or non-object 'nll' in BARE_BENCH_JSON")
    for key in NLL_REQUIRED_KEYS:
        if key not in nll:
            raise EvalError(f"{context}: 'nll' missing required key {key!r}")
    evaluated = nll["evaluated_tokens"]
    if not isinstance(evaluated, int) or isinstance(evaluated, bool) or evaluated <= 0:
        raise EvalError(
            f"{context}: evaluated_tokens must be a positive int, got {evaluated!r}"
        )
    if not _is_number(nll["mean_nll"]):
        raise EvalError(f"{context}: mean_nll must be numeric, got {nll['mean_nll']!r}")
    if not _is_number(nll["perplexity"]):
        raise EvalError(
            f"{context}: perplexity must be numeric, got {nll['perplexity']!r}"
        )
    if not isinstance(nll["target_top1_matches"], int) or isinstance(
        nll["target_top1_matches"], bool
    ):
        raise EvalError(
            f"{context}: target_top1_matches must be an int, "
            f"got {nll['target_top1_matches']!r}"
        )
    if not _is_number(nll["target_top1_acc"]):
        raise EvalError(
            f"{context}: target_top1_acc must be numeric, got {nll['target_top1_acc']!r}"
        )
    top1_ids = nll["top1_ids"]
    token_nlls = nll["token_nlls"]
    if not isinstance(top1_ids, list) or any(
        not isinstance(v, int) or isinstance(v, bool) for v in top1_ids
    ):
        raise EvalError(f"{context}: top1_ids must be a list of ints")
    if not isinstance(token_nlls, list) or any(not _is_number(v) for v in token_nlls):
        raise EvalError(f"{context}: token_nlls must be a list of numbers")
    if len(top1_ids) != evaluated:
        raise EvalError(
            f"{context}: len(top1_ids)={len(top1_ids)} != evaluated_tokens={evaluated}"
        )
    if len(token_nlls) != evaluated:
        raise EvalError(
            f"{context}: len(token_nlls)={len(token_nlls)} != evaluated_tokens={evaluated}"
        )
    return nll


def run_one(args, domain: str, text: str, mode: str) -> dict:
    """Run one mode for one domain and return its validated ``nll`` dict."""
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", suffix=".txt",
            prefix="eval_nemochonk_nll_", delete=False,
        ) as handle:
            handle.write(text)
            tmp_path = handle.name
        cmd = build_command(args, mode, tmp_path)
        try:
            proc = subprocess.run(
                cmd, capture_output=True, text=True, encoding="utf-8",
                errors="replace", timeout=args.timeout,
            )
        except FileNotFoundError as exc:
            raise EvalError(
                f"domain {domain!r} mode {mode!r}: executable not found: {exc}"
            ) from exc
        except subprocess.TimeoutExpired as exc:
            raise EvalError(
                f"domain {domain!r} mode {mode!r}: timed out after "
                f"{args.timeout}s: {exc}"
            ) from exc
        output = (proc.stdout or "") + (proc.stderr or "")
        if proc.returncode != 0:
            raise EvalError(
                f"domain {domain!r} mode {mode!r}: bare exited with code "
                f"{proc.returncode} (tail: {output.strip()[-2000:]!r})"
            )
        data = parse_bench_json(output, f"domain {domain!r} mode {mode!r}")
        if "nll" not in data:
            raise EvalError(
                f"domain {domain!r} mode {mode!r}: BARE_BENCH_JSON has no 'nll' key"
            )
        return validate_nll(data["nll"], domain, mode)
    finally:
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def p99_nearest_rank(values) -> float:
    """99th percentile by the nearest-rank method (1-indexed rank)."""
    if not values:
        raise EvalError("p99_nearest_rank: empty input")
    ordered = sorted(values)
    rank = math.ceil(0.99 * len(ordered))
    return float(ordered[max(1, rank) - 1])


def ppl_ratio(delta_nll: float) -> float:
    """``exp(delta_nll)`` with clean overflow handling."""
    try:
        return math.exp(delta_nll)
    except OverflowError:
        return float("inf")


def _domain_metrics_with_diffs(domain: str, exact: dict, fast: dict):
    """Return ``(public_metrics, abs_token_nll_diffs)`` for one domain."""
    if exact["evaluated_tokens"] != fast["evaluated_tokens"]:
        raise EvalError(
            f"domain {domain!r}: evaluated_tokens mismatch: "
            f"exact={exact['evaluated_tokens']} fast={fast['evaluated_tokens']}"
        )
    n = exact["evaluated_tokens"]
    diffs = [abs(f - e) for e, f in zip(exact["token_nlls"], fast["token_nlls"])]
    if len(diffs) != n:
        raise EvalError(
            f"domain {domain!r}: token_nlls length {len(diffs)} != evaluated_tokens {n}"
        )
    agree = sum(1 for e, f in zip(exact["top1_ids"], fast["top1_ids"]) if e == f)
    delta = float(fast["mean_nll"]) - float(exact["mean_nll"])
    metrics = {
        "domain": domain,
        "evaluated_tokens": n,
        "exact_mean_nll": float(exact["mean_nll"]),
        "fast_mean_nll": float(fast["mean_nll"]),
        "delta_nll": delta,
        "mean_abs_token_nll_diff": sum(diffs) / len(diffs),
        "p99_abs_token_nll_diff": p99_nearest_rank(diffs),
        "ppl_ratio": ppl_ratio(delta),
        "exact_top1_acc": float(exact["target_top1_acc"]),
        "fast_top1_acc": float(fast["target_top1_acc"]),
        "exact_vs_fast_top1_agree": agree / n,
    }
    return metrics, diffs


def compute_domain_metrics(domain: str, exact: dict, fast: dict) -> dict:
    """Public per-domain metrics; validates the pair first."""
    validate_nll(exact, domain, "exact")
    validate_nll(fast, domain, "fast")
    metrics, _diffs = _domain_metrics_with_diffs(domain, exact, fast)
    return metrics


def aggregate_metrics(entries) -> dict:
    """Token-weighted aggregate over ``[(domain, exact_nll, fast_nll), ...]``."""
    if not entries:
        raise EvalError("aggregate_metrics: no domains evaluated")
    per_domain = []
    pooled_diffs = []
    total_tokens = 0
    for domain, exact, fast in entries:
        metrics, diffs = _domain_metrics_with_diffs(domain, exact, fast)
        per_domain.append(metrics)
        pooled_diffs.extend(diffs)
        total_tokens += metrics["evaluated_tokens"]

    def weighted(key):
        return sum(m[key] * m["evaluated_tokens"] for m in per_domain) / total_tokens

    exact_mean = weighted("exact_mean_nll")
    fast_mean = weighted("fast_mean_nll")
    delta = fast_mean - exact_mean
    return {
        "evaluated_tokens": total_tokens,
        "exact_mean_nll": exact_mean,
        "fast_mean_nll": fast_mean,
        "delta_nll": delta,
        "mean_abs_token_nll_diff": sum(pooled_diffs) / len(pooled_diffs),
        "p99_abs_token_nll_diff": p99_nearest_rank(pooled_diffs),
        "ppl_ratio": ppl_ratio(delta),
        "exact_top1_acc": weighted("exact_top1_acc"),
        "fast_top1_acc": weighted("fast_top1_acc"),
        "exact_vs_fast_top1_agree": weighted("exact_vs_fast_top1_agree"),
    }


def evaluate_gate(aggregate: dict, max_abs_delta_nll: float, min_top1_agree: float) -> dict:
    """Quality gate on the aggregate metrics."""
    passed = (
        abs(aggregate["delta_nll"]) <= max_abs_delta_nll
        and aggregate["exact_vs_fast_top1_agree"] >= min_top1_agree
    )
    return {
        "pass": passed,
        "verdict": "PASS" if passed else "FAIL",
        "max_abs_delta_nll": max_abs_delta_nll,
        "min_top1_agree": min_top1_agree,
        "agg_delta_nll": aggregate["delta_nll"],
        "agg_top1_agree": aggregate["exact_vs_fast_top1_agree"],
    }


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def _fmt(value, digits=6):
    if isinstance(value, float) and math.isinf(value):
        return "inf"
    return f"{value:.{digits}f}"


def render_markdown(domain_metrics, aggregate: dict, gate: dict, args) -> str:
    lines = [
        "# NemoChonk NLL: EXACT vs FAST",
        "",
        f"- Model: `{args.model}`",
        f"- Bare: `{args.bare}`",
        f"- FP8 trunk: {args.fp8_trunk}; FP8 GDP: {args.fp8_gdp}",
        f"- Max seq len: {args.max_seq_len}",
        f"- Gate: |delta_nll| <= {args.max_abs_delta_nll} and "
        f"top1_agree >= {args.min_top1_agree}",
        "",
        "| Domain | Tokens | Exact NLL | Fast NLL | Delta NLL | Mean |abs diff| | "
        "p99 |abs diff| | PPL ratio | Exact top1 | Fast top1 | Top1 agree |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in domain_metrics:
        lines.append(
            f"| {m['domain']} | {m['evaluated_tokens']} | "
            f"{_fmt(m['exact_mean_nll'])} | {_fmt(m['fast_mean_nll'])} | "
            f"{_fmt(m['delta_nll'])} | {_fmt(m['mean_abs_token_nll_diff'])} | "
            f"{_fmt(m['p99_abs_token_nll_diff'])} | {_fmt(m['ppl_ratio'])} | "
            f"{_fmt(m['exact_top1_acc'])} | {_fmt(m['fast_top1_acc'])} | "
            f"{_fmt(m['exact_vs_fast_top1_agree'])} |"
        )
    lines.append(
        f"| **Aggregate** | **{aggregate['evaluated_tokens']}** | "
        f"**{_fmt(aggregate['exact_mean_nll'])}** | "
        f"**{_fmt(aggregate['fast_mean_nll'])}** | "
        f"**{_fmt(aggregate['delta_nll'])}** | "
        f"**{_fmt(aggregate['mean_abs_token_nll_diff'])}** | "
        f"**{_fmt(aggregate['p99_abs_token_nll_diff'])}** | "
        f"**{_fmt(aggregate['ppl_ratio'])}** | "
        f"**{_fmt(aggregate['exact_top1_acc'])}** | "
        f"**{_fmt(aggregate['fast_top1_acc'])}** | "
        f"**{_fmt(aggregate['exact_vs_fast_top1_agree'])}** |"
    )
    lines.append("")
    lines.append(f"**Verdict: {gate['verdict']}**")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Dry run and self-test
# ---------------------------------------------------------------------------

def run_dry_run(args) -> int:
    prompts = load_prompts(DOMAIN_ORDER)
    print("Dry run: no subprocesses will be spawned.")
    print(f"Model: {args.model}")
    print(f"Bare: {args.bare}")
    print(f"FP8 trunk: {args.fp8_trunk}; FP8 GDP: {args.fp8_gdp}; "
          f"max-seq-len: {args.max_seq_len}")
    for name, text in prompts:
        print(f"domain: {name} chars={len(text)} words={len(text.split())}")
        for mode in ("exact", "fast"):
            cmd = build_command(args, mode, "<tmp_path>")
            print(f"  [{mode}] {shlex.join(cmd)}")
    return 0


def _mock_nll(token_nlls, top1_ids, target_top1_matches):
    n = len(token_nlls)
    mean = sum(token_nlls) / n
    return {
        "evaluated_tokens": n,
        "mean_nll": mean,
        "perplexity": math.exp(mean),
        "target_top1_matches": target_top1_matches,
        "target_top1_acc": target_top1_matches / n,
        "top1_ids": list(top1_ids),
        "token_nlls": list(token_nlls),
    }


def _assert_close(actual, expected, label, tol=1e-9):
    if abs(actual - expected) > tol:
        raise AssertionError(f"{label}: got {actual!r}, expected {expected!r}")


def _self_test_passing():
    # Domain A: n=200, exact all 1.0, fast 199 x 1.005 + 1 x 1.0.
    # Domain B: n=100, exact all 2.0, fast all 2.005.
    exact_a = _mock_nll([1.0] * 200, list(range(200)), 160)
    fast_a_ids = list(range(200))
    for idx in range(6):
        fast_a_ids[idx] = 1000 + idx
    fast_a = _mock_nll([1.005] * 199 + [1.0], fast_a_ids, 162)
    exact_b = _mock_nll([2.0] * 100, list(range(100)), 80)
    fast_b_ids = list(range(100))
    for idx in range(3):
        fast_b_ids[idx] = 2000 + idx
    fast_b = _mock_nll([2.005] * 100, fast_b_ids, 81)

    metrics_a = compute_domain_metrics("mock_a", exact_a, fast_a)
    metrics_b = compute_domain_metrics("mock_b", exact_b, fast_b)
    _assert_close(metrics_a["exact_mean_nll"], 1.0, "A exact_mean_nll")
    _assert_close(metrics_a["fast_mean_nll"], 1.004975, "A fast_mean_nll")
    _assert_close(metrics_a["delta_nll"], 0.004975, "A delta_nll")
    _assert_close(metrics_a["mean_abs_token_nll_diff"], 0.004975, "A mean_abs")
    _assert_close(metrics_a["p99_abs_token_nll_diff"], 0.005, "A p99")
    _assert_close(metrics_a["ppl_ratio"], math.exp(0.004975), "A ppl_ratio")
    _assert_close(metrics_a["exact_top1_acc"], 0.8, "A exact_top1_acc")
    _assert_close(metrics_a["fast_top1_acc"], 0.81, "A fast_top1_acc")
    _assert_close(metrics_a["exact_vs_fast_top1_agree"], 0.97, "A agree")

    _assert_close(metrics_b["exact_mean_nll"], 2.0, "B exact_mean_nll")
    _assert_close(metrics_b["fast_mean_nll"], 2.005, "B fast_mean_nll")
    _assert_close(metrics_b["delta_nll"], 0.005, "B delta_nll")
    _assert_close(metrics_b["mean_abs_token_nll_diff"], 0.005, "B mean_abs")
    _assert_close(metrics_b["p99_abs_token_nll_diff"], 0.005, "B p99")
    _assert_close(metrics_b["exact_vs_fast_top1_agree"], 0.97, "B agree")

    agg = aggregate_metrics(
        [("mock_a", exact_a, fast_a), ("mock_b", exact_b, fast_b)]
    )
    if agg["evaluated_tokens"] != 300:
        raise AssertionError(f"agg tokens: got {agg['evaluated_tokens']}, expected 300")
    _assert_close(agg["exact_mean_nll"], 400.0 / 300.0, "agg exact_mean_nll")
    _assert_close(agg["fast_mean_nll"], 401.495 / 300.0, "agg fast_mean_nll")
    _assert_close(agg["delta_nll"], 1.495 / 300.0, "agg delta_nll")
    _assert_close(agg["mean_abs_token_nll_diff"], 1.495 / 300.0, "agg mean_abs")
    _assert_close(agg["p99_abs_token_nll_diff"], 0.005, "agg p99")
    _assert_close(agg["ppl_ratio"], math.exp(1.495 / 300.0), "agg ppl_ratio")
    _assert_close(agg["exact_top1_acc"], 0.8, "agg exact_top1_acc")
    _assert_close(agg["fast_top1_acc"], 0.81, "agg fast_top1_acc")
    _assert_close(agg["exact_vs_fast_top1_agree"], 0.97, "agg agree")

    gate = evaluate_gate(agg, 0.03, 0.94)
    if not gate["pass"] or gate["verdict"] != "PASS":
        raise AssertionError(f"passing mock gate should PASS, got {gate}")
    print("self-test 1 (passing mock): PASS")


def _self_test_negative_control():
    exact = _mock_nll([1.0] * 100, list(range(100)), 80)
    fast_ids = list(range(100))
    for idx in range(15):
        fast_ids[idx] = 3000 + idx
    fast = _mock_nll([1.08] * 100, fast_ids, 80)
    metrics = compute_domain_metrics("mock_negative", exact, fast)
    _assert_close(metrics["delta_nll"], 0.08, "negative delta_nll")
    _assert_close(metrics["exact_vs_fast_top1_agree"], 0.85, "negative agree")
    agg = aggregate_metrics([("mock_negative", exact, fast)])
    gate = evaluate_gate(agg, 0.03, 0.94)
    if gate["pass"] or gate["verdict"] != "FAIL":
        raise AssertionError(f"negative-control gate should FAIL, got {gate}")
    print("self-test 2 (negative control): PASS")


def _self_test_mismatched_tokens():
    exact = _mock_nll([1.0] * 10, list(range(10)), 8)
    fast = _mock_nll([1.0] * 11, list(range(11)), 9)
    try:
        compute_domain_metrics("mock_mismatch", exact, fast)
    except EvalError as exc:
        if "evaluated_tokens mismatch" not in str(exc):
            raise AssertionError(f"unexpected error message: {exc}") from exc
        print("self-test 3 (mismatched evaluated_tokens): PASS")
        return
    raise AssertionError("mismatched evaluated_tokens did not raise EvalError")


def run_self_test() -> int:
    try:
        _self_test_passing()
        _self_test_negative_control()
        _self_test_mismatched_tokens()
    except AssertionError as exc:
        print(f"self-test FAILED: {exc}", file=sys.stderr)
        return 1
    except EvalError as exc:
        print(f"self-test FAILED: unexpected EvalError: {exc}", file=sys.stderr)
        return 1
    print("self-test: all 3 checks passed")
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="eval_nemochonk_nll.py",
        description=(
            "Compare --mode exact vs --mode fast teacher-forced prefill NLL "
            "and top-1 next-token agreement on NemoChonk-Nano-95B across "
            "eight deterministic domain prompts."
        ),
        epilog=(
            "Example: python3 scripts/eval_nemochonk_nll.py "
            "--domain rust_code --domain math_proof --out-md results.md "
            "--out-json results.json"
        ),
    )
    parser.add_argument("--bare", default=DEFAULT_BARE,
                        help=f"path to the bare binary (default: {DEFAULT_BARE})")
    parser.add_argument("--model", default=DEFAULT_MODEL,
                        help=f"model directory (default: {DEFAULT_MODEL})")
    parser.add_argument("--domain", action="append", choices=DOMAIN_ORDER,
                        metavar="NAME",
                        help="domain to evaluate (repeatable; default: all 8)")
    parser.add_argument("--extra-flag", action="append", default=[],
                        metavar="FLAG",
                        help="extra flag passed verbatim to bare bench (repeatable)")
    parser.add_argument("--fp8-trunk", dest="fp8_trunk", action="store_true",
                        default=True, help="pass --fp8-trunk (default)")
    parser.add_argument("--no-fp8-trunk", dest="fp8_trunk", action="store_false",
                        help="do not pass --fp8-trunk")
    parser.add_argument("--fp8-gdp", dest="fp8_gdp", action="store_true",
                        default=True, help="pass --fp8-gdp (default)")
    parser.add_argument("--no-fp8-gdp", dest="fp8_gdp", action="store_false",
                        help="do not pass --fp8-gdp")
    parser.add_argument("--max-seq-len", type=int, default=32768,
                        help="--max-seq-len passed to bare bench (default: 32768)")
    parser.add_argument("--max-abs-delta-nll", type=float, default=0.03,
                        help="quality gate: |aggregate delta_nll| limit (default: 0.03)")
    parser.add_argument("--min-top1-agree", type=float, default=0.94,
                        help="quality gate: aggregate top1 agreement floor (default: 0.94)")
    parser.add_argument("--out-md", metavar="PATH",
                        help="write the Markdown summary table to PATH")
    parser.add_argument("--out-json", metavar="PATH",
                        help="write full structured JSON results to PATH")
    parser.add_argument("--timeout", type=float, default=3600.0,
                        help="per-run subprocess timeout in seconds (default: 3600)")
    parser.add_argument("--dry-run", action="store_true",
                        help="load all 8 prompts, print domains, char lengths "
                             "and commands that would run; spawn no subprocesses")
    parser.add_argument("--self-test", action="store_true",
                        help="run internal mock evaluations (no GPU, no "
                             "subprocesses) and exit 0 iff all checks pass")
    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.max_abs_delta_nll < 0:
        parser.error("--max-abs-delta-nll must be >= 0")
    if not 0.0 <= args.min_top1_agree <= 1.0:
        parser.error("--min-top1-agree must be in [0, 1]")
    if args.max_seq_len is not None and args.max_seq_len <= 0:
        parser.error("--max-seq-len must be positive")
    if args.timeout <= 0:
        parser.error("--timeout must be positive")

    if args.self_test:
        return run_self_test()
    if args.dry_run:
        try:
            return run_dry_run(args)
        except EvalError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1

    domains = args.domain if args.domain else list(DOMAIN_ORDER)
    # Deduplicate while preserving order.
    seen = set()
    unique_domains = []
    for name in domains:
        if name not in seen:
            seen.add(name)
            unique_domains.append(name)

    try:
        prompts = load_prompts(unique_domains)
        entries = []
        domain_metrics = []
        for name, text in prompts:
            exact = run_one(args, name, text, "exact")
            fast = run_one(args, name, text, "fast")
            entries.append((name, exact, fast))
            domain_metrics.append(compute_domain_metrics(name, exact, fast))
        aggregate = aggregate_metrics(entries)
    except EvalError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    gate = evaluate_gate(aggregate, args.max_abs_delta_nll, args.min_top1_agree)
    markdown = render_markdown(domain_metrics, aggregate, gate, args)
    print(markdown, end="")

    if args.out_md:
        try:
            Path(args.out_md).write_text(markdown, encoding="utf-8")
        except OSError as exc:
            print(f"error: cannot write --out-md {args.out_md}: {exc}", file=sys.stderr)
            return 1
    if args.out_json:
        payload = {
            "model": args.model,
            "bare": args.bare,
            "fp8_trunk": args.fp8_trunk,
            "fp8_gdp": args.fp8_gdp,
            "max_seq_len": args.max_seq_len,
            "extra_flag": args.extra_flag,
            "domains": domain_metrics,
            "aggregate": aggregate,
            "gate": gate,
        }
        try:
            Path(args.out_json).write_text(
                json.dumps(payload, indent=2) + "\n", encoding="utf-8"
            )
        except OSError as exc:
            print(f"error: cannot write --out-json {args.out_json}: {exc}", file=sys.stderr)
            return 1
    return 0 if gate["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
