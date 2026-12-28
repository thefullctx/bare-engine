#!/usr/bin/env python3
"""Checkpoint client for the bare server.

Talks to the checkpoint routes in crates/bare-server/src/checkpoints.rs:

    GET  /v1/bare/checkpoints
    POST /v1/bare/checkpoints
    POST /v1/bare/checkpoints/restore
    POST /v1/bare/checkpoints/verify
    POST /v1/bare/checkpoints/unpin

Global flags (--url, --api-key, --timeout, --json) may be given before
or after the subcommand. Examples:

    bare_checkpoint.py list
    bare_checkpoint.py --url http://127.0.0.1:8080 save main --tier kv
    bare_checkpoint.py save --url http://127.0.0.1:8080 main --no-pin
    bare_checkpoint.py restore id:3 --min-tier kv
    bare_checkpoint.py verify main
    bare_checkpoint.py unpin id:3

Exit codes: 0 success, 2 client/validation error or HTTP 400/401,
3 HTTP 404, 4 HTTP 409, 5 HTTP 422/500/501, other HTTP status, or
transport/decode error.
"""

import argparse
import json
import os
import sys
import urllib.error
import urllib.request

MAX_TAG_BYTES = 47

TIER_MAP = {
    "bitwise": "bitwise_continuation",
    "bitwise_continuation": "bitwise_continuation",
    "kv": "kv_restore",
    "kv_restore": "kv_restore",
    "context": "context_only",
    "context_only": "context_only",
}

TIER_CHOICES = ["bitwise", "bitwise_continuation", "kv", "kv_restore", "context", "context_only"]

SHORT_TIER = {
    "bitwise_continuation": "bitwise",
    "kv_restore": "kv",
    "context_only": "context",
}


def normalize_url(raw):
    if not raw or not raw.startswith("http://"):
        raise ValueError("invalid --url %r: only http:// URLs are supported" % (raw,))
    url = raw
    while url.endswith("/"):
        url = url[:-1]
    if url.endswith("/v1"):
        url = url[:-3]
        while url.endswith("/"):
            url = url[:-1]
    if not url.startswith("http://") or len(url) <= len("http://"):
        raise ValueError("invalid --url %r: only http:// URLs are supported" % (raw,))
    return url


def validate_tag(tag):
    if tag == "":
        raise ValueError("tag is empty")
    if len(tag.encode("utf-8")) > MAX_TAG_BYTES:
        raise ValueError("tag is longer than 47 bytes")
    if "/" in tag:
        raise ValueError("tag contains '/'")
    if "\0" in tag:
        raise ValueError("tag contains a NUL byte")
    if ".." in tag:
        raise ValueError('tag contains ".."')
    if tag.strip() != tag:
        raise ValueError("tag has leading or trailing whitespace")


def parse_selector(arg):
    if arg.startswith("id:"):
        rest = arg[3:]
        if rest == "":
            raise ValueError("empty checkpoint id after 'id:'")
        if not all("0" <= ch <= "9" for ch in rest):
            raise ValueError("invalid checkpoint id '%s'" % (rest,))
        value = int(rest)
        if value < 1:
            raise ValueError("checkpoint id must be >= 1")
        if value > 18446744073709551615:
            raise ValueError("invalid checkpoint id '%s'" % (rest,))
        return {"id": value}
    if arg == "":
        raise ValueError("empty selector")
    validate_tag(arg)
    return {"tag": arg}


def parse_tier(value):
    try:
        return TIER_MAP[value]
    except KeyError:
        raise ValueError("unknown tier '%s'; use bitwise, kv or context" % (value,))


def short_tier(long_tier):
    return SHORT_TIER.get(long_tier, long_tier)


def format_list(data):
    items = data["checkpoints"]
    if not items:
        return "No checkpoints found."
    lines = []
    for item in items:
        parent_id = item.get("parent_id")
        parent = "root" if parent_id is None else "parent=%s" % (parent_id,)
        tag = item.get("tag") or "-"
        pin = "pinned" if item.get("pinned") else "unpinned"
        lines.append(
            "#%s %s tag=%s tier=%s tokens=%s bytes=%s %s"
            % (
                item["id"],
                parent,
                tag,
                short_tier(item["tier"]),
                item["committed_tokens"],
                item["stored_bytes"],
                pin,
            )
        )
    return "\n".join(lines)


def format_save(data):
    ckpt = data["checkpoint"]
    tag = ckpt.get("tag")
    tag_part = " tag=%s" % (tag,) if tag is not None else ""
    pin = "pinned" if ckpt.get("pinned") else "unpinned"
    return "Saved checkpoint #%s%s tier=%s tokens=%s wrote %s bytes (%s)" % (
        ckpt["id"],
        tag_part,
        short_tier(ckpt["tier"]),
        ckpt["committed_tokens"],
        data["written_bytes"],
        pin,
    )


def format_restore(data):
    return "Restored checkpoint #%s at tier=%s (%s tokens restored, %s to prefill)" % (
        data["id"],
        short_tier(data["tier"]),
        data["restored_tokens"],
        data["reprefill_tokens"],
    )


def format_verify(data):
    if data["valid"]:
        return "Checkpoint #%s is valid (%s pages, %s bytes checked)" % (
            data["id"],
            data["pages_checked"],
            data["bytes_checked"],
        )
    reason = data.get("error") or "unknown failure"
    return "Checkpoint #%s is invalid: %s" % (data["id"], reason)


def format_unpin(selector, data):
    if "id" in selector:
        name = "#%s" % (selector["id"],)
    else:
        name = "'%s'" % (selector["tag"],)
    if data["unpinned"]:
        return "Unpinned checkpoint %s" % (name,)
    return "Checkpoint %s was not pinned" % (name,)


def extract_error_message(body):
    try:
        data = json.loads(body.decode("utf-8"))
    except Exception:
        try:
            text = body.decode("utf-8", errors="replace").strip()
        except Exception:
            return None
        return text or None
    if isinstance(data, dict):
        err = data.get("error")
        if isinstance(err, dict):
            if err.get("message"):
                return str(err["message"])
            if err.get("code"):
                return str(err["code"])
            return None
        if isinstance(err, str) and err:
            return err
        if data.get("message"):
            return str(data["message"])
    return None


def status_to_exit_code(status):
    if status in (400, 401):
        return 2
    if status == 404:
        return 3
    if status == 409:
        return 4
    return 5


def fetch(method, path, payload, expected_status, base_url, api_key, timeout, json_output):
    url = base_url + path
    headers = {}
    data = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            status = response.status
            body = response.read()
    except urllib.error.HTTPError as exc:
        try:
            body = exc.read()
        except Exception:
            body = b""
        status = exc.code
    except (urllib.error.URLError, OSError) as exc:
        print("error: %s" % (exc,), file=sys.stderr)
        return 5, None
    if status != expected_status:
        message = extract_error_message(body)
        if message:
            print("error: HTTP %s: %s" % (status, message), file=sys.stderr)
        else:
            print("error: HTTP %s" % (status,), file=sys.stderr)
        return status_to_exit_code(status), None
    try:
        parsed = json.loads(body.decode("utf-8"))
    except Exception:
        print("error: invalid JSON response", file=sys.stderr)
        return 5, None
    if not isinstance(parsed, dict):
        print("error: invalid JSON response", file=sys.stderr)
        return 5, None
    if json_output:
        print(json.dumps(parsed))
    return 0, parsed


def add_global_arguments(parser, suppress_defaults):
    if suppress_defaults:
        url_default = argparse.SUPPRESS
        key_default = argparse.SUPPRESS
        timeout_default = argparse.SUPPRESS
        json_default = argparse.SUPPRESS
    else:
        url_default = os.environ.get("BARE_URL", "http://127.0.0.1:8080")
        key_default = os.environ.get("BARE_API_KEY", "")
        timeout_default = 65.0
        json_default = False
    parser.add_argument(
        "--url",
        default=url_default,
        help="Base URL (default: $BARE_URL or http://127.0.0.1:8080). "
        "Trailing '/' and '/v1' are stripped. May be given before or after the subcommand.",
    )
    parser.add_argument(
        "--api-key",
        default=key_default,
        help="API key sent as a Bearer token when non-empty (default: $BARE_API_KEY). "
        "May be given before or after the subcommand.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=timeout_default,
        help="Request timeout in seconds (default: 65.0). May be given before or after the subcommand.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        default=json_default,
        dest="json_output",
        help="Print the raw JSON response object to stdout. May be given before or after the subcommand.",
    )


def build_parser():
    parser = argparse.ArgumentParser(
        prog="bare_checkpoint.py",
        description="Checkpoint client for the bare server.",
        epilog="Global flags --url, --api-key, --timeout and --json may be given "
        "before or after the subcommand. Exit codes: 0 success, 2 client/validation "
        "error or HTTP 400/401, 3 HTTP 404, 4 HTTP 409, 5 HTTP 422/500/501, other "
        "HTTP status, or transport/decode error.",
    )
    add_global_arguments(parser, suppress_defaults=False)
    subparsers = parser.add_subparsers(dest="command", required=True, metavar="command")

    list_parser = subparsers.add_parser("list", help="List checkpoints")
    add_global_arguments(list_parser, suppress_defaults=True)

    save_parser = subparsers.add_parser("save", help="Save a checkpoint")
    add_global_arguments(save_parser, suppress_defaults=True)
    save_parser.add_argument("tag", nargs="?", default=None, help="Optional checkpoint tag")
    save_parser.add_argument(
        "--tier",
        default="bitwise_continuation",
        choices=TIER_CHOICES,
        help="Tier: bitwise|kv|context (long spellings also accepted; default: bitwise_continuation)",
    )
    save_parser.add_argument("--no-pin", action="store_true", help="Do not pin the checkpoint (default: pinned)")

    restore_parser = subparsers.add_parser("restore", help="Restore a checkpoint")
    add_global_arguments(restore_parser, suppress_defaults=True)
    restore_parser.add_argument("selector", help="Checkpoint selector: id:<n> or <tag>")
    restore_parser.add_argument(
        "--min-tier",
        default="kv_restore",
        choices=TIER_CHOICES,
        help="Minimum tier: bitwise|kv|context (long spellings also accepted; default: kv_restore)",
    )
    restore_parser.add_argument(
        "--allow-context-fallback",
        action="store_true",
        help="Allow falling back to context_only (not allowed with --min-tier bitwise)",
    )

    verify_parser = subparsers.add_parser("verify", help="Verify a checkpoint")
    add_global_arguments(verify_parser, suppress_defaults=True)
    verify_parser.add_argument("selector", help="Checkpoint selector: id:<n> or <tag>")

    unpin_parser = subparsers.add_parser("unpin", help="Unpin a checkpoint")
    add_global_arguments(unpin_parser, suppress_defaults=True)
    unpin_parser.add_argument("selector", help="Checkpoint selector: id:<n> or <tag>")

    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        base_url = normalize_url(args.url)
    except ValueError as exc:
        print("error: %s" % (exc,), file=sys.stderr)
        return 2

    api_key = args.api_key or ""
    timeout = args.timeout
    json_output = args.json_output

    if args.command == "list":
        code, data = fetch(
            "GET", "/v1/bare/checkpoints", None, 200, base_url, api_key, timeout, json_output
        )
        if code != 0:
            return code
        if json_output:
            return 0
        try:
            print(format_list(data))
        except (KeyError, TypeError, ValueError) as exc:
            print("error: invalid response: %s" % (exc,), file=sys.stderr)
            return 5
        return 0

    if args.command == "save":
        if args.tag is not None:
            try:
                validate_tag(args.tag)
            except ValueError as exc:
                print("error: %s" % (exc,), file=sys.stderr)
                return 2
        try:
            tier = parse_tier(args.tier)
        except ValueError as exc:
            print("error: %s" % (exc,), file=sys.stderr)
            return 2
        payload = {"tier": tier, "pin": not args.no_pin}
        if args.tag is not None:
            payload["tag"] = args.tag
        code, data = fetch(
            "POST", "/v1/bare/checkpoints", payload, 201, base_url, api_key, timeout, json_output
        )
        if code != 0:
            return code
        if json_output:
            return 0
        try:
            print(format_save(data))
        except (KeyError, TypeError, ValueError) as exc:
            print("error: invalid response: %s" % (exc,), file=sys.stderr)
            return 5
        return 0

    if args.command == "restore":
        try:
            selector = parse_selector(args.selector)
        except ValueError as exc:
            print("error: %s" % (exc,), file=sys.stderr)
            return 2
        try:
            min_tier = parse_tier(args.min_tier)
        except ValueError as exc:
            print("error: %s" % (exc,), file=sys.stderr)
            return 2
        if args.allow_context_fallback and min_tier == "bitwise_continuation":
            print(
                "error: --allow-context-fallback cannot be combined with --min-tier bitwise",
                file=sys.stderr,
            )
            return 2
        payload = {
            "selector": selector,
            "min_tier": min_tier,
            "allow_context_fallback": args.allow_context_fallback,
        }
        code, data = fetch(
            "POST",
            "/v1/bare/checkpoints/restore",
            payload,
            200,
            base_url,
            api_key,
            timeout,
            json_output,
        )
        if code != 0:
            return code
        if json_output:
            return 0
        try:
            print(format_restore(data))
        except (KeyError, TypeError, ValueError) as exc:
            print("error: invalid response: %s" % (exc,), file=sys.stderr)
            return 5
        return 0

    if args.command == "verify":
        try:
            selector = parse_selector(args.selector)
        except ValueError as exc:
            print("error: %s" % (exc,), file=sys.stderr)
            return 2
        code, data = fetch(
            "POST",
            "/v1/bare/checkpoints/verify",
            {"selector": selector},
            200,
            base_url,
            api_key,
            timeout,
            json_output,
        )
        if code != 0:
            return code
        if json_output:
            return 0
        try:
            print(format_verify(data))
        except (KeyError, TypeError, ValueError) as exc:
            print("error: invalid response: %s" % (exc,), file=sys.stderr)
            return 5
        return 0

    if args.command == "unpin":
        try:
            selector = parse_selector(args.selector)
        except ValueError as exc:
            print("error: %s" % (exc,), file=sys.stderr)
            return 2
        code, data = fetch(
            "POST",
            "/v1/bare/checkpoints/unpin",
            {"selector": selector},
            200,
            base_url,
            api_key,
            timeout,
            json_output,
        )
        if code != 0:
            return code
        if json_output:
            return 0
        try:
            print(format_unpin(selector, data))
        except (KeyError, TypeError, ValueError) as exc:
            print("error: invalid response: %s" % (exc,), file=sys.stderr)
            return 5
        return 0

    parser.error("unknown command: %s" % (args.command,))
    return 2


if __name__ == "__main__":
    sys.exit(main())
