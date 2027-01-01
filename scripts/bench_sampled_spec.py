#!/usr/bin/env python3
"""Interleaved ABBA benchmark for cooled-draft rejection sampling.

Compares ``BARE_DRAFT_TEMP_SCALE`` across scales (default ``1.0,0.85,0.80``)
for two sampled-decoding families:

* ``qwen4``:     temperature=0.4, top_p=0.85, top_k=12
* ``nemochonk``: temperature=1.0, top_p=1.0, min_p=0.005

Runs are interleaved in ABBA order (forward block, then reversed block,
alternating) so thermal / drift effects do not systematically favour one
scale. For ``A,B,C`` with ``--reps 2`` the order is ``A,B,C,C,B,A``.

Modes
-----
``http`` (default)
    POSTs ``/v1/chat/completions`` (non-streaming) to an already-running
    server. ``bare-server`` rejects unknown top-level JSON fields, so
    ``draft_temp_scale`` is only sent when ``--send-draft-temp-field`` is
    explicitly passed, and ``seed`` only when ``--seed`` is given. Before
    and after each call, ``GET <url>/metrics`` is scraped best-effort
    (404 / connection errors ignored) and ``bare_last_decode_tok_s``,
    ``bare_last_ttft_ms``, and the delta of
    ``bare_draft_accepted_tokens_total`` /
    ``bare_draft_proposed_tokens_total`` fill any metric missing from
    ``usage``. ``--url-map`` routes each scale to its own server URL.
    ``bench`` mode is the authoritative path for varying the env var.

``bench``
    Runs ``bare run`` once per scale under ``flock /tmp/bare-gpu.lock``
    with ``BARE_DRAFT_TEMP_SCALE=<scale>`` in the environment, and parses
    throughput / acceptance from stdout (``BARE_BENCH_JSON`` line, a bare
    JSON line, or the human-readable ``Prefill:`` / ``Decode:`` /
    ``DFlash-2:`` text). ``bare bench`` is greedy-only, so sampled runs
    go through ``bare run``.

Metrics are taken from the server / CLI output (``usage.decode_tok_s``,
``usage.ttft_ms``, acceptance fields). Missing metrics are reported as
``null`` / ``n/a``; numbers are never invented. An HTTP error, invalid
JSON, or a response without ``usage`` fails the run with a non-zero exit.

Standard library only.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

GPU_LOCK = "/tmp/bare-gpu.lock"
DEFAULT_URL = "http://127.0.0.1:8080"
DEFAULT_SCALES = "1.0,0.85,0.80"
PROMPT = (
    "Write a detailed technical analysis of speculative decoding in "
    "mixture-of-experts language models, covering draft acceptance, "
    "rejection sampling, and KV-cache bandwidth."
)

FAMILIES = {
    "qwen4": {"temperature": 0.4, "top_p": 0.85, "top_k": 12},
    "nemochonk": {"temperature": 1.0, "top_p": 1.0, "min_p": 0.005},
}

_TOK_S_KEYS = (
    "decode_tok_s", "tok_s", "throughput_tok_s",
    "decode_throughput_tok_s", "tokens_per_second",
)
_ACCEPT_PCT_KEYS = (
    "accept_rate_pct", "acceptance_pct", "accept_pct",
    "acceptance_rate_pct", "draft_accept_rate_pct",
    "bare_dspark_accept_rate_pct",
)
_TTFT_KEYS = ("ttft_ms", "time_to_first_token_ms", "prefill_ms")
_COMPLETION_KEYS = ("completion_tokens", "output_tokens", "tokens")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def format_scale(scale: float) -> str:
    """Render a scale as ``1.0`` / ``0.85`` / ``0.8`` (no trailing zeros)."""
    if float(scale).is_integer():
        return f"{scale:.1f}"
    return repr(float(scale))


def parse_scales(raw: str) -> list[float]:
    scales: list[float] = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        try:
            value = float(part)
        except ValueError:
            raise ValueError(f"invalid scale: {part!r}") from None
        if not (value > 0) or value != value or value in (float("inf"), float("-inf")):
            raise ValueError(f"scale must be a finite positive number: {part!r}")
        scales.append(value)
    if not scales:
        raise ValueError("at least one scale is required")
    if len(set(scales)) != len(scales):
        raise ValueError(f"duplicate scales: {raw!r}")
    return scales


def parse_url_map(raw: str | None) -> dict[float, str]:
    """Parse ``--url-map`` ``scale=url,...`` into ``{scale: url}``."""
    if not raw:
        return {}
    mapping: dict[float, str] = {}
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            raise ValueError(f"invalid --url-map entry (expected scale=url): {part!r}")
        key, url = part.split("=", 1)
        key, url = key.strip(), url.strip()
        if not url:
            raise ValueError(f"invalid --url-map entry (empty url): {part!r}")
        try:
            scale = float(key)
        except ValueError:
            raise ValueError(f"invalid --url-map scale: {key!r}") from None
        if not (scale > 0) or scale != scale or scale in (float("inf"), float("-inf")):
            raise ValueError(f"--url-map scale must be a finite positive number: {key!r}")
        if scale in mapping:
            raise ValueError(f"duplicate --url-map scale: {key!r}")
        mapping[scale] = url
    return mapping


def build_order(scales: list[float], reps: int) -> list[float]:
    """ABBA order: forward block, reversed block, alternating, ``reps`` blocks.

    Each scale appears exactly ``reps`` times. ``[A, B, C]`` with
    ``reps=2`` gives ``[A, B, C, C, B, A]``.
    """
    if reps < 1:
        raise ValueError("reps must be >= 1")
    if not scales:
        raise ValueError("at least one scale is required")
    order: list[float] = []
    for block in range(reps):
        order.extend(scales if block % 2 == 0 else list(reversed(scales)))
    return order


def _first_number(mapping: dict, keys: tuple[str, ...]):
    for key in keys:
        value = mapping.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
    return None


def _accept_pct_from(mapping: dict):
    value = _first_number(mapping, _ACCEPT_PCT_KEYS)
    if value is not None:
        return value
    # Bare fraction keys (0..1) rather than percentages.
    for key in ("accept_rate", "acceptance_rate", "draft_accept_rate"):
        value = mapping.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value) * 100.0 if 0.0 <= value <= 1.0 else float(value)
    return None


def _metrics_from_mapping(mapping: dict) -> dict:
    return {
        "tok_s": _first_number(mapping, _TOK_S_KEYS),
        "accept_pct": _accept_pct_from(mapping),
        "ttft_ms": _first_number(mapping, _TTFT_KEYS),
        "completion_tokens": _first_number(mapping, _COMPLETION_KEYS),
    }


def parse_bench_output(output: str) -> dict:
    """Parse throughput / acceptance / TTFT from ``bare run`` stdout.

    Accepts a ``BARE_BENCH_JSON {...}`` line, any bare JSON object line,
    or the human-readable text emitted by ``bare run``. Missing fields
    stay ``None``.
    """
    for line in output.splitlines():
        stripped = line.strip()
        if stripped.startswith("BARE_BENCH_JSON "):
            try:
                data = json.loads(stripped[len("BARE_BENCH_JSON "):])
            except json.JSONDecodeError:
                continue
            if isinstance(data, dict):
                return _metrics_from_mapping(data)
    for line in output.splitlines():
        stripped = line.strip()
        if stripped.startswith("{") and stripped.endswith("}"):
            try:
                data = json.loads(stripped)
            except json.JSONDecodeError:
                continue
            if isinstance(data, dict) and _first_number(data, _TOK_S_KEYS) is not None:
                return _metrics_from_mapping(data)
    metrics: dict = {
        "tok_s": None, "accept_pct": None, "ttft_ms": None,
        "completion_tokens": None,
    }
    for line in output.splitlines():
        match = re.search(r"Prefill\s*:\s*([0-9.]+)\s*ms", line)
        if match and metrics["ttft_ms"] is None:
            metrics["ttft_ms"] = float(match.group(1))
        match = re.search(
            r"Decode\s*:\s*(\d+)\s+tokens in\s*([0-9.]+)\s*ms\s*\(([0-9.]+)\s*tok/s\)",
            line,
        )
        if match:
            metrics["completion_tokens"] = float(match.group(1))
            metrics["tok_s"] = float(match.group(3))
        match = re.search(
            r"(?:DFlash-2|DFlash|DSpark|MTP|draft)[^\n]*?([0-9.]+)%[^\n]*accepted",
            line, re.IGNORECASE,
        )
        if match and metrics["accept_pct"] is None:
            metrics["accept_pct"] = float(match.group(1))
        match = re.search(r"acceptance[^\n]*?([0-9.]+)%", line, re.IGNORECASE)
        if match and metrics["accept_pct"] is None:
            metrics["accept_pct"] = float(match.group(1))
    if metrics["tok_s"] is None:
        match = re.search(r"([0-9.]+)\s*tok/s", output)
        if match:
            metrics["tok_s"] = float(match.group(1))
    return metrics


def _mean_or_none(values: list) -> float | None:
    present = [v for v in values if isinstance(v, (int, float))]
    return statistics.fmean(present) if present else None


def aggregate(runs: list[dict], scales: list[float]) -> list[dict]:
    """Per-scale means plus ``delta_tok_s_pct`` vs the first scale."""
    summary: list[dict] = []
    baseline_mean: float | None = None
    for scale in scales:
        subset = [r for r in runs if r["scale"] == scale]
        mean_tok_s = _mean_or_none([r.get("tok_s") for r in subset])
        if baseline_mean is None:
            baseline_mean = mean_tok_s
        delta = None
        if mean_tok_s is not None and baseline_mean not in (None, 0.0):
            delta = 100.0 * (mean_tok_s / baseline_mean - 1.0)
        summary.append({
            "scale": scale,
            "reps": len(subset),
            "mean_tok_s": mean_tok_s,
            "mean_accept_pct": _mean_or_none([r.get("accept_pct") for r in subset]),
            "mean_ttft_ms": _mean_or_none([r.get("ttft_ms") for r in subset]),
            "delta_tok_s_pct": delta,
        })
    return summary


def fmt_num(value, spec: str = ".2f") -> str:
    if value is None:
        return "n/a"
    return format(float(value), spec)


def render_markdown(report: dict) -> str:
    lines = [
        f"# Sampled speculative decoding: {report['model_family']} ({report['mode']} mode)",
        "",
        f"- Sampling: `{json.dumps(report['sampling'], sort_keys=True)}`",
        f"- Scales: `{', '.join(format_scale(s) for s in report['scales'])}` "
        f"(reps={report['reps']}, order: "
        f"{', '.join(format_scale(s) for s in report['order'])})",
        f"- max_tokens: {report['max_tokens']}",
        "",
        "| scale | reps | mean_tok_s | mean_accept_pct | mean_ttft_ms | delta_tok_s_pct |",
        "| ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in report["summary"]:
        delta = "n/a" if row["delta_tok_s_pct"] is None else f"{row['delta_tok_s_pct']:+.2f}"
        lines.append(
            f"| {format_scale(row['scale'])} | {row['reps']} | "
            f"{fmt_num(row['mean_tok_s'])} | {fmt_num(row['mean_accept_pct'])} | "
            f"{fmt_num(row['mean_ttft_ms'])} | {delta} |"
        )
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Request / command construction
# ---------------------------------------------------------------------------

def http_payload(family: str, scale: float, max_tokens: int,
                 seed: int | None = None, send_draft_temp_field: bool = False) -> dict:
    sampling = FAMILIES[family]
    payload: dict = {
        "model": "bare",
        "messages": [{"role": "user", "content": PROMPT}],
        "max_tokens": max_tokens,
        "temperature": sampling["temperature"],
        "top_p": sampling["top_p"],
        "stream": False,
    }
    if seed is not None:
        payload["seed"] = seed
    if send_draft_temp_field:
        payload["draft_temp_scale"] = scale
    if "top_k" in sampling:
        payload["top_k"] = sampling["top_k"]
    if "min_p" in sampling:
        payload["min_p"] = sampling["min_p"]
    return payload


def bench_cmd(bare_bin: str, model_dir: str, family: str, max_tokens: int,
             seed: int | None = None, no_default_drafter: bool = False,
             extra_args: list[str] | None = None) -> list[str]:
    sampling = FAMILIES[family]
    cmd = [
        bare_bin, "run", model_dir,
        "--prompt", PROMPT,
        "--max-tokens", str(max_tokens),
        "--temperature", str(sampling["temperature"]),
        "--top-p", str(sampling["top_p"]),
    ]
    if seed is not None:
        cmd.extend(["--seed", str(seed)])
    if "top_k" in sampling:
        cmd.extend(["--top-k", str(sampling["top_k"])])
    if "min_p" in sampling:
        cmd.extend(["--min-p", str(sampling["min_p"])])
    if not no_default_drafter:
        if family == "qwen4":
            cmd.append("--spec")
        elif family == "nemochonk":
            cmd.extend(["--drafter", "mtp"])
    if extra_args:
        cmd.extend(extra_args)
    return cmd


# ---------------------------------------------------------------------------
# Prometheus /metrics scraping (best-effort)
# ---------------------------------------------------------------------------

_PROM_LINE_RE = re.compile(
    r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{[^}]*\})?\s+"
    r"([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)\s*(?:#.*)?$"
)


def parse_prometheus_metrics(text: str) -> dict[str, float]:
    """Parse Prometheus text exposition into ``{metric_name: value}``.

    Labelled samples collapse to their bare metric name (last wins);
    ``# HELP`` / ``# TYPE`` lines are ignored.
    """
    result: dict[str, float] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        match = _PROM_LINE_RE.match(line)
        if match:
            try:
                result[match.group(1)] = float(match.group(2))
            except ValueError:
                continue
    return result


def fetch_metrics(base_url: str, timeout: int = 10) -> dict[str, float] | None:
    """Best-effort ``GET <base_url>/metrics``; ``None`` on any error."""
    try:
        request = urllib.request.Request(
            base_url.rstrip("/") + "/metrics", method="GET"
        )
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read()
    except Exception:
        return None
    try:
        return parse_prometheus_metrics(raw.decode("utf-8", "replace"))
    except Exception:
        return None


def _accept_pct_from_delta(pre: dict | None, post: dict | None):
    if not pre or not post:
        return None
    if "bare_draft_accepted_tokens_total" not in pre \
            or "bare_draft_proposed_tokens_total" not in pre \
            or "bare_draft_accepted_tokens_total" not in post \
            or "bare_draft_proposed_tokens_total" not in post:
        return None
    delta_proposed = post["bare_draft_proposed_tokens_total"] \
        - pre["bare_draft_proposed_tokens_total"]
    if delta_proposed <= 0:
        return None
    delta_accepted = post["bare_draft_accepted_tokens_total"] \
        - pre["bare_draft_accepted_tokens_total"]
    return 100.0 * delta_accepted / delta_proposed


def run_http_once(url: str, payload: dict, timeout: int = 600) -> dict:
    pre_metrics = fetch_metrics(url)
    body = json.dumps(payload).encode()
    request = urllib.request.Request(
        url.rstrip("/") + "/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    started = time.monotonic()
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read()
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode("utf-8", "replace")[:500]
        except Exception:
            pass
        raise RuntimeError(f"HTTP {exc.code} from {url}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"HTTP request to {url} failed: {exc.reason}") from exc
    elapsed = time.monotonic() - started
    post_metrics = fetch_metrics(url)
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"invalid JSON from {url}: {exc}") from exc
    if not isinstance(data, dict) or not isinstance(data.get("usage"), dict):
        raise RuntimeError(f"missing usage in response from {url}")
    metrics = _metrics_from_mapping(data["usage"])
    if post_metrics:
        if metrics["tok_s"] is None and "bare_last_decode_tok_s" in post_metrics:
            metrics["tok_s"] = post_metrics["bare_last_decode_tok_s"]
        if metrics["ttft_ms"] is None and "bare_last_ttft_ms" in post_metrics:
            metrics["ttft_ms"] = post_metrics["bare_last_ttft_ms"]
        if metrics["accept_pct"] is None:
            delta_accept = _accept_pct_from_delta(pre_metrics, post_metrics)
            if delta_accept is not None:
                metrics["accept_pct"] = delta_accept
    if metrics["tok_s"] is None and metrics["completion_tokens"] is not None \
            and elapsed > 0:
        metrics["tok_s"] = metrics["completion_tokens"] / elapsed
    return {**metrics, "elapsed_s": round(elapsed, 6)}


def _default_bench_runner(cmd: list[str], env: dict, timeout: int):
    return subprocess.run(
        cmd, env=env, text=True,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout,
    )


def run_bench_once(cmd: list[str], scale: float, runner=None, timeout: int = 1800) -> dict:
    """Run one ``bare run`` under flock with BARE_DRAFT_TEMP_SCALE set."""
    full_cmd = ["flock", GPU_LOCK, *cmd]
    env = {**os.environ, "BARE_DRAFT_TEMP_SCALE": format_scale(scale)}
    started = time.monotonic()
    try:
        proc = (runner or _default_bench_runner)(full_cmd, env, timeout)
    except FileNotFoundError as exc:
        raise RuntimeError(f"missing executable: {exc}") from exc
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"bench run timed out after {timeout}s") from exc
    elapsed = time.monotonic() - started
    if proc.returncode != 0:
        tail = (proc.stdout or "").strip()[-500:]
        raise RuntimeError(
            f"bench run failed (rc={proc.returncode}) for scale "
            f"{format_scale(scale)}: {tail}"
        )
    metrics = parse_bench_output(proc.stdout or "")
    if metrics["tok_s"] is None:
        raise RuntimeError(
            f"no throughput found in bench output for scale {format_scale(scale)}"
        )
    return {**metrics, "elapsed_s": round(elapsed, 6)}


def run_benchmark(args, bench_runner=None) -> dict:
    scales = parse_scales(args.scales)
    order = build_order(scales, args.reps)
    url_map = parse_url_map(getattr(args, "url_map", None))
    runs: list[dict] = []
    for index, scale in enumerate(order, start=1):
        if args.mode == "http":
            target_url = url_map.get(scale, args.url or DEFAULT_URL)
            result = run_http_once(
                target_url,
                http_payload(args.model_family, scale, args.max_tokens,
                             seed=getattr(args, "seed", None),
                             send_draft_temp_field=getattr(
                                 args, "send_draft_temp_field", False)),
            )
        else:
            result = run_bench_once(
                bench_cmd(args.bare_bin, args.model_dir, args.model_family,
                          args.max_tokens, seed=getattr(args, "seed", None),
                          no_default_drafter=getattr(
                              args, "no_default_drafter", False),
                          extra_args=getattr(args, "extra_arg", None) or []),
                scale, runner=bench_runner,
            )
        runs.append({"index": index, "scale": scale, **result})
        print(
            f"[{index}/{len(order)}] scale={format_scale(scale)} "
            f"tok_s={fmt_num(result.get('tok_s'))} "
            f"accept_pct={fmt_num(result.get('accept_pct'))} "
            f"ttft_ms={fmt_num(result.get('ttft_ms'))}",
            flush=True,
        )
    return {
        "model_family": args.model_family,
        "mode": args.mode,
        "url": args.url if args.mode == "http" else None,
        "url_map": {format_scale(k): v for k, v in url_map.items()}
        if args.mode == "http" else None,
        "seed": getattr(args, "seed", None),
        "send_draft_temp_field": getattr(args, "send_draft_temp_field", False)
        if args.mode == "http" else None,
        "no_default_drafter": getattr(args, "no_default_drafter", False)
        if args.mode == "bench" else None,
        "extra_arg": list(getattr(args, "extra_arg", None) or [])
        if args.mode == "bench" else None,
        "bare_bin": args.bare_bin if args.mode == "bench" else None,
        "model_dir": args.model_dir if args.mode == "bench" else None,
        "sampling": dict(FAMILIES[args.model_family]),
        "prompt": PROMPT,
        "max_tokens": args.max_tokens,
        "scales": scales,
        "reps": args.reps,
        "order": order,
        "runs": runs,
        "summary": aggregate(runs, scales),
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }


def print_dry_run(args, scales: list[float], order: list[float]) -> None:
    url_map = parse_url_map(getattr(args, "url_map", None))
    print(
        f"model_family={args.model_family} mode={args.mode} "
        f"max_tokens={args.max_tokens} reps={args.reps} "
        f"scales={','.join(format_scale(s) for s in scales)} "
        f"order={','.join(format_scale(s) for s in order)}"
    )
    print(f"sampling={json.dumps(FAMILIES[args.model_family], sort_keys=True)}")
    for index, scale in enumerate(order, start=1):
        if args.mode == "http":
            url = url_map.get(scale, args.url or DEFAULT_URL)
            print(
                f"[{index}/{len(order)}] POST {url.rstrip('/')}/v1/chat/completions "
                f"BARE_DRAFT_TEMP_SCALE={format_scale(scale)} "
                f"(draft_temp_scale in payload: "
                f"{'yes' if getattr(args, 'send_draft_temp_field', False) else 'no'})"
            )
            print(json.dumps(http_payload(
                args.model_family, scale, args.max_tokens,
                seed=getattr(args, "seed", None),
                send_draft_temp_field=getattr(
                    args, "send_draft_temp_field", False))))
        else:
            cmd = bench_cmd(
                args.bare_bin or "<bare-bin>", args.model_dir or "<model-dir>",
                args.model_family, args.max_tokens,
                seed=getattr(args, "seed", None),
                no_default_drafter=getattr(args, "no_default_drafter", False),
                extra_args=getattr(args, "extra_arg", None) or [],
            )
            print(
                f"[{index}/{len(order)}] BARE_DRAFT_TEMP_SCALE={format_scale(scale)} "
                + shlex.join(["flock", GPU_LOCK, *cmd])
            )


# ---------------------------------------------------------------------------
# Self-test (loopback HTTP server + mocked subprocess runner only)
# ---------------------------------------------------------------------------

_ALLOWED_HTTP_FIELDS = {
    "model", "messages", "max_tokens", "temperature", "top_p", "top_k",
    "min_p", "seed", "stream",
}


class _MockHandler(BaseHTTPRequestHandler):
    def _send_json(self, code: int, body: dict) -> None:
        encoded = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def do_GET(self):  # noqa: N802 - http.server API
        state = self.server.mock_state
        if self.path.rstrip("/") == "/metrics" and state["mode"] == "metrics":
            text = (
                "# HELP bare_last_decode_tok_s Last decode throughput\n"
                "# TYPE bare_last_decode_tok_s gauge\n"
                "bare_last_decode_tok_s 77.7\n"
                "# TYPE bare_last_ttft_ms gauge\n"
                "bare_last_ttft_ms 33.3\n"
                "# TYPE bare_draft_accepted_tokens_total counter\n"
                f"bare_draft_accepted_tokens_total {state['accepted']}\n"
                "# TYPE bare_draft_proposed_tokens_total counter\n"
                f"bare_draft_proposed_tokens_total {state['proposed']}\n"
            )
            encoded = text.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; version=0.0.4")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)
            return
        self.send_response(404)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_POST(self):  # noqa: N802 - http.server API
        state = self.server.mock_state
        length = int(self.headers.get("Content-Length") or 0)
        payload = json.loads(self.rfile.read(length) or b"{}")
        state["seen"].append(payload)
        unknown = sorted(set(payload) - _ALLOWED_HTTP_FIELDS)
        if unknown:
            self._send_json(400, {"error": f"unknown field(s): {', '.join(unknown)}"})
            return
        if state["mode"] == "500":
            self._send_json(500, {"error": "boom"})
            return
        if state["mode"] == "no_usage":
            self._send_json(200, {"choices": [{"message": {"content": "x"}}]})
            return
        if state["mode"] == "metrics":
            # Each request advances the draft counters by 8 accepted / 10
            # proposed, so the pre/post /metrics delta is 80%.
            state["accepted"] += 8
            state["proposed"] += 10
            self._send_json(200, {
                "choices": [{"message": {"content": "mock"},
                             "finish_reason": "length"}],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": payload.get("max_tokens", 0),
                },
            })
            return
        if state["mode"] == "bare_usage":
            self._send_json(200, {
                "choices": [{"message": {"content": "mock"},
                             "finish_reason": "length"}],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": payload.get("max_tokens", 0),
                },
            })
            return
        self._send_json(200, {
            "choices": [{"message": {"content": "mock"}, "finish_reason": "length"}],
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": payload.get("max_tokens", 0),
                "decode_tok_s": 100.0,
                "ttft_ms": 12.5,
                "accept_rate_pct": 55.0,
            },
        })

    def log_message(self, *args):  # keep self-test output short
        pass


def _start_mock_server(mode: str):
    server = ThreadingHTTPServer(("127.0.0.1", 0), _MockHandler)
    server.mock_state = {
        "mode": mode, "seen": [], "accepted": 100.0, "proposed": 200.0,
    }
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{server.server_address[1]}"


def run_self_test() -> int:
    checks = 0

    def check(condition, message: str) -> None:
        nonlocal checks
        checks += 1
        if not condition:
            raise AssertionError(message)

    # ABBA pairing order.
    check(build_order([1.0, 0.85, 0.80], 2) == [1.0, 0.85, 0.8, 0.8, 0.85, 1.0],
          "ABBA order for reps=2")
    check(build_order([1.0, 0.85, 0.80], 1) == [1.0, 0.85, 0.8], "order for reps=1")
    check(build_order([1.0, 0.85, 0.80], 3).count(0.85) == 3, "each scale appears reps times")
    check(build_order([1.0], 3) == [1.0, 1.0, 1.0], "single scale order")

    # Delta % calculation and null handling.
    runs = [
        {"scale": 1.0, "tok_s": 100.0, "accept_pct": 50.0, "ttft_ms": 10.0},
        {"scale": 1.0, "tok_s": 100.0, "accept_pct": 50.0, "ttft_ms": 10.0},
        {"scale": 0.85, "tok_s": 110.0, "accept_pct": None, "ttft_ms": None},
    ]
    summary = aggregate(runs, [1.0, 0.85])
    check(summary[0]["delta_tok_s_pct"] == 0.0, "baseline delta is 0.0")
    check(summary[1]["delta_tok_s_pct"] is not None
          and abs(summary[1]["delta_tok_s_pct"] - 10.0) < 1e-9, "delta % vs first scale")
    check(summary[1]["mean_accept_pct"] is None, "missing accept stays null")
    check(summary[1]["reps"] == 1, "summary reps count")

    # Bench output parsing: JSON line and human-readable text.
    parsed = parse_bench_output(
        'BARE_BENCH_JSON {"decode_tok_s": 42.5, "ttft_ms": 9.0, "accept_rate_pct": 61.0}\n'
    )
    check(parsed["tok_s"] == 42.5 and parsed["accept_pct"] == 61.0, "BARE_BENCH_JSON parse")
    parsed = parse_bench_output(
        "Prefill : 12.0 ms\nDecode : 256 tokens in 5120.0 ms (50.0 tok/s)\n"
        "DFlash-2 : 33.3% of drafts accepted, 2.1 per round\n"
    )
    check(parsed["tok_s"] == 50.0 and parsed["ttft_ms"] == 12.0
          and parsed["accept_pct"] == 33.3, "text parse")

    # Payload / bench_cmd schema: no seed or draft_temp_scale by default.
    payload = http_payload("qwen4", 0.85, 4)
    check("draft_temp_scale" not in payload and "seed" not in payload,
          "http_payload omits draft_temp_scale and seed by default")
    check(http_payload("qwen4", 0.85, 4, seed=7)["seed"] == 7,
          "http_payload includes seed only when given")
    check(http_payload("qwen4", 0.85, 4, send_draft_temp_field=True)
          ["draft_temp_scale"] == 0.85,
          "http_payload includes draft_temp_scale only with flag")
    qwen_cmd = bench_cmd("/bin/bare", "/tmp/m", "qwen4", 4)
    check("--spec" in qwen_cmd and "--seed" not in qwen_cmd,
          "qwen4 bench_cmd defaults to --spec, no seed")
    chonk_cmd = bench_cmd("/bin/bare", "/tmp/m", "nemochonk", 4,
                          extra_args=["--mode", "fast"])
    check(chonk_cmd[-4:] == ["--drafter", "mtp", "--mode", "fast"],
          "nemochonk bench_cmd defaults to --drafter mtp, extra args last")
    check("--drafter" not in bench_cmd("/bin/bare", "/tmp/m", "nemochonk", 4,
                                       no_default_drafter=True),
          "--no-default-drafter suppresses drafter args")
    check(bench_cmd("/bin/bare", "/tmp/m", "qwen4", 4, seed=3)
          .index("--seed") >= 0, "bench_cmd includes --seed only when given")

    # --url-map parsing and Prometheus parsing.
    check(parse_url_map("1.0=http://a,0.85=http://b")
          == {1.0: "http://a", 0.85: "http://b"}, "parse_url_map")
    check(parse_url_map(None) == {} and parse_url_map("") == {},
          "parse_url_map empty")
    try:
        parse_url_map("bogus")
        check(False, "parse_url_map rejects entry without =")
    except ValueError:
        check(True, "parse_url_map rejects entry without =")
    prom = parse_prometheus_metrics(
        "# HELP x help\n# TYPE x gauge\nbare_last_decode_tok_s 77.7\n"
        "bare_last_ttft_ms 33.3\n"
        'bare_draft_accepted_tokens_total{model="bare"} 108\n'
        "bare_draft_proposed_tokens_total 210\n"
    )
    check(prom == {"bare_last_decode_tok_s": 77.7, "bare_last_ttft_ms": 33.3,
                   "bare_draft_accepted_tokens_total": 108.0,
                   "bare_draft_proposed_tokens_total": 210.0},
          "parse_prometheus_metrics")
    check(_accept_pct_from_delta(
        {"bare_draft_accepted_tokens_total": 100.0,
         "bare_draft_proposed_tokens_total": 200.0},
        {"bare_draft_accepted_tokens_total": 108.0,
         "bare_draft_proposed_tokens_total": 210.0}) == 80.0,
        "accept pct from /metrics delta")
    check(_accept_pct_from_delta(
        {"bare_draft_accepted_tokens_total": 100.0,
         "bare_draft_proposed_tokens_total": 200.0},
        {"bare_draft_accepted_tokens_total": 108.0,
         "bare_draft_proposed_tokens_total": 200.0}) is None,
        "accept pct delta requires proposed > 0")

    # HTTP success path against a loopback server.
    server, url = _start_mock_server("ok")
    try:
        args = build_parser().parse_args([
            "--model-family", "qwen4", "--mode", "http", "--url", url,
            "--scales", "1.0,0.85,0.80", "--reps", "2", "--max-tokens", "4",
        ])
        report = run_benchmark(args)
        check(set(report) >= {"model_family", "mode", "sampling", "scales",
                              "reps", "order", "runs", "summary"}, "report schema")
        check(report["order"] == [1.0, 0.85, 0.8, 0.8, 0.85, 1.0], "report order")
        check(len(report["runs"]) == 6, "run count = scales * reps")
        check(all(set(r) >= {"index", "scale", "tok_s", "accept_pct", "ttft_ms"}
                  for r in report["runs"]), "run schema")
        check(all(set(s) == {"scale", "reps", "mean_tok_s", "mean_accept_pct",
                             "mean_ttft_ms", "delta_tok_s_pct"}
                  for s in report["summary"]), "summary schema")
        check(report["summary"][1]["delta_tok_s_pct"] == 0.0,
              "http delta % (mock returns fixed tok_s)")
        seen = server.mock_state["seen"]
        check(all("draft_temp_scale" not in p and "seed" not in p for p in seen),
              "default run sends no draft_temp_scale or seed")
        check(all(p.get("temperature") == 0.4 and p.get("top_p") == 0.85
                  and p.get("top_k") == 12 for p in seen),
              "qwen4 sampling in payload")
        # Strict schema: draft_temp_scale must be rejected with HTTP 400.
        try:
            run_http_once(url, http_payload("qwen4", 0.85, 4,
                                            send_draft_temp_field=True))
            check(False, "draft_temp_scale rejected with HTTP 400")
        except RuntimeError as exc:
            check("HTTP 400" in str(exc), "draft_temp_scale rejected with HTTP 400")
        # JSON report round-trip.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.json"
            path.write_text(json.dumps(report, indent=2))
            check(json.loads(path.read_text())["summary"][0]["scale"] == 1.0,
                  "json-out round-trip")
    finally:
        server.shutdown()
        server.server_close()

    # /metrics scraping + --url-map routing: each scale hits its own server,
    # and tok_s / ttft_ms / accept_pct come from /metrics, not usage.
    server_a, url_a = _start_mock_server("metrics")
    server_b, url_b = _start_mock_server("metrics")
    try:
        args = build_parser().parse_args([
            "--model-family", "qwen4", "--mode", "http", "--url", url_a,
            "--url-map", f"1.0={url_a},0.85={url_b}",
            "--scales", "1.0,0.85", "--reps", "1", "--max-tokens", "4",
        ])
        report = run_benchmark(args)
        check(len(server_a.mock_state["seen"]) == 1
              and len(server_b.mock_state["seen"]) == 1,
              "--url-map routes each scale to its own server")
        check(all(r["tok_s"] == 77.7 and r["ttft_ms"] == 33.3
                  and r["accept_pct"] == 80.0 for r in report["runs"]),
              "/metrics fills tok_s, ttft_ms, accept_pct delta")
        check(report["url_map"] == {"1.0": url_a, "0.85": url_b},
              "report records url_map")
    finally:
        server_a.shutdown(); server_a.server_close()
        server_b.shutdown(); server_b.server_close()

    # Fallback: no /metrics (404) and no tok_s in usage -> completion/elapsed.
    server, url = _start_mock_server("bare_usage")
    try:
        result = run_http_once(url, http_payload("qwen4", 1.0, 4))
        check(result["tok_s"] is not None and result["tok_s"] > 0
              and result["elapsed_s"] > 0,
              "tok_s falls back to completion_tokens / elapsed_s")
        check(abs(result["tok_s"] * result["elapsed_s"] - 4.0) < 0.05,
              "fallback tok_s matches completion_tokens / elapsed_s")
    finally:
        server.shutdown()
        server.server_close()

    # Bench mode with a mocked subprocess runner.
    calls = []

    def fake_runner(cmd, env, timeout):
        calls.append((cmd, env))
        return SimpleNamespace(
            returncode=0,
            stdout='BARE_BENCH_JSON {"decode_tok_s": 80.0, "ttft_ms": 20.0, '
                   '"accept_rate_pct": 40.0, "completion_tokens": 4}\n',
        )

    args = build_parser().parse_args([
        "--model-family", "nemochonk", "--mode", "bench",
        "--bare-bin", "/bin/echo", "--model-dir", "/tmp/fake",
        "--scales", "1.0,0.85", "--reps", "1", "--max-tokens", "4",
    ])
    report = run_benchmark(args, bench_runner=fake_runner)
    check(len(calls) == 2, "bench runner called once per scale")
    check(all(c[0][:2] == ["flock", GPU_LOCK] for c in calls), "bench runs under flock")
    check([c[1]["BARE_DRAFT_TEMP_SCALE"] for c in calls] == ["1.0", "0.85"],
          "BARE_DRAFT_TEMP_SCALE per run")
    check(report["summary"][0]["mean_tok_s"] == 80.0, "bench parse into summary")
    check("--min-p" in calls[0][0] and "--top-k" not in calls[0][0],
          "nemochonk bench sampling flags")
    check(calls[0][0][-2:] == ["--drafter", "mtp"]
          and "--seed" not in calls[0][0],
          "nemochonk bench defaults to --drafter mtp, no seed")

    # Negative controls: HTTP 500 and missing usage must exit non-zero.
    script = str(Path(__file__).resolve())
    for mode in ("500", "no_usage"):
        server, url = _start_mock_server(mode)
        try:
            proc = subprocess.run(
                [sys.executable, script, "--model-family", "qwen4",
                 "--mode", "http", "--url", url, "--reps", "1", "--max-tokens", "4"],
                capture_output=True, text=True, timeout=60,
            )
            check(proc.returncode != 0, f"negative control {mode} exits non-zero")
            check("error:" in proc.stderr, f"negative control {mode} reports error")
        finally:
            server.shutdown()
            server.server_close()

    print(f"self-test: PASS ({checks} checks)")
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--model-family", choices=sorted(FAMILIES),
                        help="required unless --self-test")
    parser.add_argument("--mode", choices=["http", "bench"], default="http")
    parser.add_argument("--url", default=DEFAULT_URL,
                        help=f"base URL for http mode (default: {DEFAULT_URL})")
    parser.add_argument("--bare-bin", help="bare binary path for bench mode")
    parser.add_argument("--model-dir", help="model directory for bench mode")
    parser.add_argument("--scales", default=DEFAULT_SCALES,
                        help=f"comma-separated scales (default: {DEFAULT_SCALES})")
    parser.add_argument("--reps", type=int, default=2,
                        help="reps per scale, interleaved ABBA (default: 2)")
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--seed", type=int, default=None,
                        help="seed for http payload / bench --seed (default: unset)")
    parser.add_argument("--send-draft-temp-field", action="store_true",
                        help="include draft_temp_scale in http payload "
                             "(rejected by strict bare-server schema)")
    parser.add_argument("--url-map", default=None,
                        help="comma-separated scale=url pairs for http mode "
                             "(falls back to --url)")
    parser.add_argument("--no-default-drafter", action="store_true",
                        help="suppress default bench drafter args "
                             "(--spec for qwen4, --drafter mtp for nemochonk)")
    parser.add_argument("--extra-arg", action="append", default=[],
                        dest="extra_arg",
                        help="extra argument appended to bare run (repeatable)")
    parser.add_argument("--json-out", help="optional JSON report path")
    parser.add_argument("--dry-run", action="store_true",
                        help="print planned commands/requests and exit 0")
    parser.add_argument("--self-test", action="store_true",
                        help="run mock tests (loopback server + mocked runner)")
    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.self_test:
        try:
            return run_self_test()
        except AssertionError as exc:
            print(f"self-test: FAIL: {exc}", file=sys.stderr)
            return 1
    if not args.model_family:
        parser.error("--model-family is required unless --self-test")
    if args.reps < 1:
        parser.error("--reps must be >= 1")
    if args.max_tokens < 1:
        parser.error("--max-tokens must be >= 1")
    try:
        scales = parse_scales(args.scales)
    except ValueError as exc:
        parser.error(str(exc))
    try:
        parse_url_map(args.url_map)
    except ValueError as exc:
        parser.error(str(exc))
    if args.mode == "bench" and not args.dry_run and (not args.bare_bin or not args.model_dir):
        parser.error("--bare-bin and --model-dir are required for bench mode")
    order = build_order(scales, args.reps)
    if args.dry_run:
        print_dry_run(args, scales, order)
        return 0
    try:
        report = run_benchmark(args)
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(render_markdown(report))
    if args.json_out:
        path = Path(args.json_out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2) + "\n")
        print(f"wrote {path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
