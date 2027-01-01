#!/usr/bin/env python3
"""BARE reference hashes: the EXACT gate, FAST pins, A/B speed and lane checks.

Standard library only. Every GPU subprocess runs under ``flock /tmp/bare-gpu.lock``.

    check   Run every case in the manifest and compare greedy output hashes with
            the pinned reference. EXACT must match bit for bit. FAST must match its
            own pins, or the EXACT pins while it has no reordered kernels.
    record  Pin hashes for a mode. EXACT pins are written once, on the reference
            commit; replacing one needs --force and --reason, kept in the manifest.
    ab      Interleaved A B B A speed comparison of two binaries on chosen cases.
            Both arms must produce identical hashes.
    lanes   Start `bare serve --batch-lanes N` and check that each prompt's output
            is the same when it runs alone and alongside the others.

Examples:
    python3 scripts/bare_reference.py check --bare target/release/bare
    python3 scripts/bare_reference.py check --bare target/release/bare --mode fast
    python3 scripts/bare_reference.py ab --baseline /opt/bare-old --candidate target/release/bare \\
        --case base/copy/dflash2 --pairs 4
    python3 scripts/bare_reference.py lanes --bare target/release/bare --lanes 4
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime
import hashlib
import json
import os
import shlex
import signal
import socket
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MANIFEST = ROOT / "benchmarks/reference/qwen4-35b-a3b.json"
GPU_LOCK = "/tmp/bare-gpu.lock"


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def load_manifest(path: Path) -> dict:
    return json.loads(path.read_text())


def save_manifest(path: Path, manifest: dict) -> None:
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")


def prompt_text(manifest: dict, name: str) -> str:
    spec = manifest["prompts"][name]
    if "file" in spec:
        return (ROOT / spec["file"]).read_text() + spec.get("suffix", "")
    return spec["text"]


def adapter_flags(manifest: dict, name: str | None) -> list[str]:
    if not name:
        return []
    spec = manifest["adapters"][name]
    path = os.environ.get(f"BARE_REF_LORA_{name.upper()}") or os.path.expanduser(spec["path"])
    return ["--lora", f"{name}={path}", "--default-lora", name]


def select(manifest: dict, ids: list[str] | None) -> list[dict]:
    cases = manifest["cases"]
    if not ids:
        return cases
    known = {c["id"]: c for c in cases}
    missing = [i for i in ids if i not in known]
    if missing:
        raise SystemExit(f"unknown case(s): {', '.join(missing)}")
    return [known[i] for i in ids]


def case_dense(manifest: dict, case: dict) -> str:
    return case.get("dense", manifest.get("default_dense", "fp8"))


def bench_cmd(bare: str, model: str, manifest: dict, case: dict, mode: str, iters: int) -> list[str]:
    prompt = manifest["prompts"][case["prompt"]]
    cmd = ["flock", GPU_LOCK, bare, "bench", model, *manifest["base_flags"]]
    dense = case_dense(manifest, case)
    fp8_flag = manifest.get("fp8_flag", "--fp8-dense")
    # Empty fp8_flag lets NemoChonk cases pass their own --fp8-trunk/--fp8-gdp.
    if dense == "fp8" and fp8_flag:
        cmd.append(fp8_flag)
    cmd += case.get("flags", [])
    cmd += adapter_flags(manifest, case.get("adapter"))
    if mode != "exact":
        # EXACT is the default, so binaries from before --mode existed can run as baselines.
        cmd += ["--mode", mode]
    cmd += ["--prompt", prompt_text(manifest, case["prompt"]),
            "--tokens", str(prompt["tokens"]), "--warmup", "0", "--iters", str(iters),
            "--json", "--no-color"]
    return cmd


def run_case(bare: str, model: str, manifest: dict, case: dict, mode: str, iters: int = 1) -> dict:
    cmd = bench_cmd(bare, model, manifest, case, mode, iters)
    started = time.monotonic()
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
    out = proc.stdout + proc.stderr
    for line in out.splitlines():
        if line.startswith("BARE_BENCH_JSON "):
            data = json.loads(line[len("BARE_BENCH_JSON "):])
            data["wall_s"] = time.monotonic() - started
            return data
    raise RuntimeError(f"{case['id']}: no BARE_BENCH_JSON (exit {proc.returncode})\n{out[-2000:]}")


def execution_problem(data: dict, mode: str, case: dict, manifest: dict | None = None) -> str | None:
    """The binary must report the mode and dense precision that were asked for."""
    ex = data.get("execution")
    if not isinstance(ex, dict):
        return "binary does not report its execution mode"
    dense = case.get("dense", (manifest or {}).get("default_dense", "fp8"))
    if ex.get("mode") != mode or ex.get("dense") != dense:
        return f"asked for mode={mode} dense={dense}, binary reports {ex}"
    return None


def expected_for(manifest: dict, mode: str, data: dict, case_id: str) -> tuple[str | None, str]:
    pins = manifest["expected"]
    if mode == "exact":
        return pins["exact"].get(case_id), "exact"
    if case_id in pins.get("fast", {}):
        return pins["fast"][case_id], "fast"
    if not data.get("execution", {}).get("reordered_ops"):
        # No reordered kernels in this build: FAST runs EXACT kernels, so it must equal EXACT.
        return pins["exact"].get(case_id), "exact (no reordered ops)"
    return None, "fast"


def group_key(case: dict, manifest: dict | None = None) -> tuple:
    return (case["prompt"], case.get("adapter"), case.get("dense", (manifest or {}).get("default_dense", "fp8")))


def cmd_check(args: argparse.Namespace) -> int:
    manifest = load_manifest(args.manifest)
    cases = select(manifest, args.case)
    rows, failures = [], []
    by_group: dict[tuple, dict[str, str]] = {}
    for case in cases:
        log(f"run {case['id']} ({args.mode})")
        data = run_case(args.bare, args.model, manifest, case, args.mode)
        problem = execution_problem(data, args.mode, case, manifest)
        got = str(data.get("output_hash"))
        want, source = expected_for(manifest, args.mode, data, case["id"])
        if problem:
            status = f"FAIL: {problem}"
        elif want is None:
            status = f"FAIL: no {source} pin"
        elif got != want:
            status = f"FAIL: {got} != pinned {want}"
        else:
            status = "ok"
        if status != "ok":
            failures.append(case["id"])
        by_group.setdefault(group_key(case, manifest), {})[case["id"]] = got
        rows.append(dict(case=case["id"], status=status, hash=got, pinned=want, against=source,
                         tokens=data.get("completion_tokens"), decode_tok_s=data.get("decode_tok_s"),
                         prefill_tok_s=data.get("prefill_tok_s"), execution=data.get("execution")))
        log(f"  {status}  hash {got}  {data.get('decode_tok_s', 0):.1f} tok/s")
    # Within this run, every decoding method of one prompt must give the same output.
    for key, hashes in by_group.items():
        if len(set(hashes.values())) > 1:
            failures.append(f"methods differ for {key}: {hashes}")
            log(f"FAIL: decoding methods differ for {key}: {hashes}")
    report = dict(mode=args.mode, bare=args.bare, model=args.model,
                  date=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
                  rows=rows, failures=failures, passed=not failures)
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2) + "\n")
    print(f"{len(rows) - len([r for r in rows if r['status'] != 'ok'])}/{len(rows)} cases match "
          f"the {args.mode.upper()} reference" + ("" if not failures else f"; FAILED: {failures}"))
    return 1 if failures else 0


def cmd_record(args: argparse.Namespace) -> int:
    manifest = load_manifest(args.manifest)
    pins = manifest["expected"].setdefault(args.mode, {})
    changed = []
    for case in select(manifest, args.case):
        log(f"run {case['id']} ({args.mode})")
        data = run_case(args.bare, args.model, manifest, case, args.mode)
        problem = execution_problem(data, args.mode, case, manifest)
        legacy = args.legacy_binary and args.mode == "exact" and "execution" not in data
        if problem and not legacy:
            raise SystemExit(f"{case['id']}: {problem}")
        got = str(data["output_hash"])
        old = pins.get(case["id"])
        if old is not None and old != got:
            if args.mode == "exact" and not args.force:
                raise SystemExit(f"{case['id']}: EXACT pin {old} would change to {got}; "
                                 "EXACT pins change only with --force --reason")
            changed.append(dict(case=case["id"], old=old, new=got))
        pins[case["id"]] = got
        log(f"  pinned {got}")
    if changed or args.reason:
        if args.mode == "exact" and changed and not args.reason:
            raise SystemExit("--reason is required to replace EXACT pins")
        manifest.setdefault("history", []).append(dict(
            date=datetime.date.today().isoformat(), mode=args.mode, reason=args.reason or "",
            recorded_on=args.recorded_on, changed=changed))
    manifest.setdefault("recorded_on", {})[args.mode] = args.recorded_on
    save_manifest(args.manifest, manifest)
    print(f"wrote {args.manifest}")
    return 0


def cmd_ab(args: argparse.Namespace) -> int:
    manifest = load_manifest(args.manifest)
    cases = select(manifest, args.case)
    status = 0
    for case in cases:
        deltas = {"decode_tok_s": [], "prefill_tok_s": []}
        reference = None
        for pair in range(args.pairs):
            order = [("A", args.baseline), ("B", args.candidate)]
            if pair % 2:
                order.reverse()
            rates = {}
            for arm, binary in order:
                data = run_case(binary, args.model, manifest, case, args.mode, iters=args.iters)
                h = str(data["output_hash"])
                reference = reference or h
                if h != reference:
                    log(f"FAIL {case['id']}: arm {arm} hash {h} != {reference}")
                    return 1
                rates[arm] = data
                log(f"  {case['id']} pair {pair + 1} {arm}: decode {data['decode_tok_s']:.1f} "
                    f"prefill {data['prefill_tok_s']:.0f} tok/s")
            for key in deltas:
                a, b = rates["A"].get(key) or 0, rates["B"].get(key) or 0
                if a > 0:
                    deltas[key].append(100 * (b / a - 1))
        summary = ", ".join(
            f"{k} {statistics.median(v):+.2f}% (range {min(v):+.2f}..{max(v):+.2f})"
            for k, v in deltas.items() if v)
        print(f"{case['id']}: identical output; median paired change: {summary}")
        if args.min_gain is not None and statistics.median(deltas["decode_tok_s"]) < args.min_gain:
            status = 1
    return status


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def chat(url: str, prompt: str, tokens: int, reasoning_effort: str = "off") -> str:
    body = json.dumps({"model": "bare", "messages": [{"role": "user", "content": prompt}],
                       "max_tokens": tokens, "temperature": 0, "reasoning_effort": reasoning_effort,
                       "stream": False}).encode()
    req = urllib.request.Request(url + "/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as resp:
        execution = resp.headers.get("X-Bare-Execution")
        data = json.loads(resp.read())
    text = data["choices"][0]["message"].get("content") or ""
    return json.dumps([execution, text])


def cmd_lanes(args: argparse.Namespace) -> int:
    manifest = load_manifest(args.manifest)
    port = free_port()
    url = f"http://127.0.0.1:{port}"
    cmd = ["flock", GPU_LOCK, args.bare, "serve", args.model, "--port", str(port),
           "--batch-lanes", str(args.lanes), "--mode", args.mode, "--no-color",
           *shlex.split(args.serve_flags)]
    # Own process group: stopping it must stop bare serve too, not just flock, or the GPU lock stays held.
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    try:
        deadline = time.monotonic() + 900
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise SystemExit(f"bare serve exited with {proc.returncode}")
            try:
                with urllib.request.urlopen(url + "/health", timeout=2) as resp:
                    if resp.status == 200:
                        break
            except OSError:
                time.sleep(1)
        names = args.prompt or list(manifest["prompts"])
        prompts = [(n, prompt_text(manifest, n), manifest["prompts"][n]["tokens"]) for n in names]
        reasoning_effort = manifest.get("lanes_reasoning_effort", "off")
        alone = {n: chat(url, p, t, reasoning_effort) for n, p, t in prompts}
        with concurrent.futures.ThreadPoolExecutor(len(prompts)) as pool:
            together = dict(zip(names, pool.map(lambda x: chat(url, x[1], x[2], reasoning_effort), prompts)))
    finally:
        os.killpg(proc.pid, signal.SIGINT)
        try:
            proc.wait(timeout=120)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
    failures = [n for n in names if alone[n] != together[n]]
    for n in names:
        digest = hashlib.sha256(alone[n].encode()).hexdigest()[:16]
        log(f"  {n}: {'same' if n not in failures else 'DIFFERS'} alone and with {len(names) - 1} others ({digest})")
    print(f"{len(names) - len(failures)}/{len(names)} prompts identical alone and concurrent "
          f"({args.lanes} lanes, {args.mode})")
    return 1 if failures else 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    p.add_argument("--model", default=os.path.expanduser("~/Qwen4-35B-A3B"))
    p.add_argument("--mode", choices=["exact", "fast"], default="exact")
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("check", help="compare output hashes with the pinned reference")
    c.add_argument("--bare", default=str(ROOT / "target/release/bare"))
    c.add_argument("--case", action="append", help="case id (repeat); default: all")
    c.add_argument("--out", help="write a JSON report here")

    r = sub.add_parser("record", help="pin output hashes for a mode")
    r.add_argument("--bare", default=str(ROOT / "target/release/bare"))
    r.add_argument("--case", action="append")
    r.add_argument("--recorded-on", required=True, help="commit or release the pins come from")
    r.add_argument("--force", action="store_true", help="allow replacing EXACT pins")
    r.add_argument("--reason", help="why pins change; kept in the manifest history")
    r.add_argument("--legacy-binary", action="store_true",
                   help="allow a reference binary from before --mode (EXACT only)")

    a = sub.add_parser("ab", help="interleaved A B B A speed comparison with identical output")
    a.add_argument("--baseline", required=True)
    a.add_argument("--candidate", required=True)
    a.add_argument("--case", action="append", required=True)
    a.add_argument("--pairs", type=int, default=4)
    a.add_argument("--iters", type=int, default=2)
    a.add_argument("--min-gain", type=float, help="fail unless median decode gain >= this percent")

    lanes = sub.add_parser("lanes", help="outputs alone == outputs alongside other requests")
    lanes.add_argument("--bare", default=str(ROOT / "target/release/bare"))
    lanes.add_argument("--lanes", type=int, default=4)
    lanes.add_argument("--prompt", action="append", help="prompt name (repeat); default: all")
    lanes.add_argument("--serve-flags", default="--fp8-dense --drafter dflash2",
                       help="extra bare serve flags, one string (default: %(default)s)")

    args = p.parse_args()
    if args.cmd == "ab" and args.pairs < 2:
        p.error("ab needs at least two pairs")
    return {"check": cmd_check, "record": cmd_record, "ab": cmd_ab, "lanes": cmd_lanes}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
