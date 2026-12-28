"""CPU-only tests for scripts/bare_checkpoint.py against a mock server."""

import json
import os
import subprocess
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent / "bare_checkpoint.py"


def summary(**overrides):
    data = {
        "id": 1,
        "parent_id": None,
        "tag": "main",
        "tier": "kv_restore",
        "created_unix_ms": 1700000000000,
        "committed_tokens": 133,
        "stored_bytes": 8192,
        "pinned": True,
    }
    data.update(overrides)
    return data


class MockHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        self._handle()

    def do_POST(self):
        self._handle()

    def _handle(self):
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b""
        parsed = None
        if raw:
            try:
                parsed = json.loads(raw.decode("utf-8"))
            except Exception:
                parsed = None
        self.server.requests.append(
            {
                "method": self.command,
                "path": self.path,
                "headers": dict(self.headers.items()),
                "body": parsed,
                "raw_body": raw,
            }
        )
        if callable(self.server.responder):
            status, payload = self.server.responder(self.command, self.path, parsed)
        else:
            status, payload = self.server.responder
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


class BareCheckpointTest(unittest.TestCase):
    def setUp(self):
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), MockHandler)
        self.server.requests = []
        self.server.responder = (200, {"checkpoints": []})
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.port = self.server.server_address[1]
        self.base = "http://127.0.0.1:%d" % self.port

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)

    def run_cli(self, args, env_extra=None):
        env = dict(os.environ)
        env.pop("BARE_URL", None)
        env.pop("BARE_API_KEY", None)
        if env_extra:
            env.update(env_extra)
        return subprocess.run(
            [sys.executable, str(SCRIPT)] + args,
            capture_output=True,
            text=True,
            timeout=15,
            env=env,
        )

    def last_request(self):
        self.assertEqual(len(self.server.requests), 1)
        return self.server.requests[0]

    def header(self, request, name):
        for key, value in request["headers"].items():
            if key.lower() == name.lower():
                return value
        return None

    # 1. All five routes

    def test_list(self):
        self.server.responder = (
            200,
            {
                "checkpoints": [
                    summary(id=1, parent_id=None, tag="main", tier="kv_restore", pinned=True),
                    summary(
                        id=2,
                        parent_id=1,
                        tag=None,
                        tier="bitwise_continuation",
                        committed_tokens=200,
                        stored_bytes=16384,
                        pinned=False,
                    ),
                ]
            },
        )
        result = self.run_cli(["--url", self.base, "--api-key", "test-key", "list"])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            result.stdout,
            "#1 root tag=main tier=kv tokens=133 bytes=8192 pinned\n"
            "#2 parent=1 tag=- tier=bitwise tokens=200 bytes=16384 unpinned\n",
        )
        req = self.last_request()
        self.assertEqual(req["method"], "GET")
        self.assertEqual(req["path"], "/v1/bare/checkpoints")
        self.assertEqual(self.header(req, "Authorization"), "Bearer test-key")
        self.assertIsNone(req["body"])

    def test_list_no_auth_header_when_key_empty(self):
        result = self.run_cli(["--url", self.base, "list"])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIsNone(self.header(self.last_request(), "Authorization"))

    def test_save_defaults(self):
        self.server.responder = (
            201,
            {"checkpoint": summary(id=3, parent_id=2, tag="main", tier="kv_restore"), "written_bytes": 4096},
        )
        result = self.run_cli(["--url", self.base, "--api-key", "k", "save", "main"])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            result.stdout,
            "Saved checkpoint #3 tag=main tier=kv tokens=133 wrote 4096 bytes (pinned)\n",
        )
        req = self.last_request()
        self.assertEqual(req["method"], "POST")
        self.assertEqual(req["path"], "/v1/bare/checkpoints")
        self.assertEqual(self.header(req, "Authorization"), "Bearer k")
        self.assertEqual(req["body"], {"tier": "bitwise_continuation", "pin": True, "tag": "main"})

    def test_save_no_tag_short_tier_no_pin(self):
        self.server.responder = (
            201,
            {
                "checkpoint": summary(id=4, tag=None, tier="context_only", pinned=False),
                "written_bytes": 512,
            },
        )
        result = self.run_cli(
            ["--url", self.base, "save", "--tier", "context", "--no-pin"]
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            result.stdout,
            "Saved checkpoint #4 tier=context tokens=133 wrote 512 bytes (unpinned)\n",
        )
        req = self.last_request()
        self.assertEqual(req["body"], {"tier": "context_only", "pin": False})
        self.assertNotIn("tag", req["body"])

    def test_save_long_tier_spelling(self):
        self.server.responder = (
            201,
            {"checkpoint": summary(id=5, tag="x", tier="kv_restore"), "written_bytes": 1},
        )
        result = self.run_cli(["--url", self.base, "save", "x", "--tier", "kv_restore"])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.last_request()["body"]["tier"], "kv_restore")

    def test_restore_defaults_and_explicit(self):
        self.server.responder = (
            200,
            {"id": 3, "tier": "kv_restore", "restored_tokens": 128, "reprefill_tokens": 5},
        )
        result = self.run_cli(["--url", self.base, "--api-key", "k", "restore", "id:3"])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            result.stdout,
            "Restored checkpoint #3 at tier=kv (128 tokens restored, 5 to prefill)\n",
        )
        req = self.last_request()
        self.assertEqual(req["method"], "POST")
        self.assertEqual(req["path"], "/v1/bare/checkpoints/restore")
        self.assertEqual(self.header(req, "Authorization"), "Bearer k")
        self.assertEqual(
            req["body"],
            {"selector": {"id": 3}, "min_tier": "kv_restore", "allow_context_fallback": False},
        )

        self.server.requests.clear()
        self.server.responder = (
            200,
            {"id": 3, "tier": "context_only", "restored_tokens": 0, "reprefill_tokens": 99},
        )
        result = self.run_cli(
            [
                "--url",
                self.base,
                "restore",
                "main",
                "--min-tier",
                "context",
                "--allow-context-fallback",
            ]
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            result.stdout,
            "Restored checkpoint #3 at tier=context (0 tokens restored, 99 to prefill)\n",
        )
        self.assertEqual(
            self.last_request()["body"],
            {"selector": {"tag": "main"}, "min_tier": "context_only", "allow_context_fallback": True},
        )

    def test_verify(self):
        self.server.responder = (
            200,
            {"id": 3, "valid": True, "pages_checked": 2, "bytes_checked": 8192},
        )
        result = self.run_cli(["--url", self.base, "--api-key", "k", "verify", "id:3"])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, "Checkpoint #3 is valid (2 pages, 8192 bytes checked)\n")
        req = self.last_request()
        self.assertEqual(req["method"], "POST")
        self.assertEqual(req["path"], "/v1/bare/checkpoints/verify")
        self.assertEqual(self.header(req, "Authorization"), "Bearer k")
        self.assertEqual(req["body"], {"selector": {"id": 3}})

    def test_unpin_tag_and_id_not_pinned(self):
        self.server.responder = (200, {"unpinned": True})
        result = self.run_cli(["--url", self.base, "--api-key", "k", "unpin", "main"])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, "Unpinned checkpoint 'main'\n")
        req = self.last_request()
        self.assertEqual(req["method"], "POST")
        self.assertEqual(req["path"], "/v1/bare/checkpoints/unpin")
        self.assertEqual(self.header(req, "Authorization"), "Bearer k")
        self.assertEqual(req["body"], {"selector": {"tag": "main"}})

        self.server.requests.clear()
        self.server.responder = (200, {"unpinned": False})
        result = self.run_cli(["--url", self.base, "unpin", "id:3"])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, "Checkpoint #3 was not pinned\n")
        self.assertEqual(self.last_request()["body"], {"selector": {"id": 3}})

    # 2. --json and URL normalization

    def test_json_output(self):
        payload = {"checkpoints": [summary()]}
        self.server.responder = (200, payload)
        result = self.run_cli(["--url", self.base, "--json", "list"])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout), payload)

    def test_json_output_after_subcommand(self):
        payload = {"id": 3, "valid": True, "pages_checked": 1, "bytes_checked": 10}
        self.server.responder = (200, payload)
        result = self.run_cli(["verify", "id:3", "--url", self.base, "--json"])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout), payload)

    def test_url_normalization(self):
        for suffix in ["", "/", "/v1", "/v1/"]:
            self.server.requests.clear()
            self.server.responder = (200, {"checkpoints": []})
            result = self.run_cli(["--url", self.base + suffix, "list"])
            self.assertEqual(result.returncode, 0, (suffix, result.stderr))
            self.assertEqual(self.last_request()["path"], "/v1/bare/checkpoints")

    def test_global_flags_after_subcommand(self):
        self.server.responder = (200, {"checkpoints": []})
        result = self.run_cli(["list", "--url", self.base, "--api-key", "after-key"])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.header(self.last_request(), "Authorization"), "Bearer after-key")

    # 3. Client-side validation (exit 2, no request sent)

    def test_bad_tags_exit_2(self):
        for bad in ["a/b", "..", "x" * 48, " a", "a ", ""]:
            self.server.requests.clear()
            result = self.run_cli(["--url", self.base, "save", bad])
            self.assertEqual(result.returncode, 2, (bad, result.stdout, result.stderr))
            self.assertEqual(self.server.requests, [], bad)
            self.assertTrue(result.stderr.strip())

    def test_bad_tags_via_selector_exit_2(self):
        for bad in ["a/b", "..", "x" * 48]:
            self.server.requests.clear()
            result = self.run_cli(["--url", self.base, "verify", bad])
            self.assertEqual(result.returncode, 2, (bad, result.stderr))
            self.assertEqual(self.server.requests, [], bad)

    def test_bad_ids_exit_2(self):
        for bad in ["id:0", "id:abc", "id:0x10", "id:", "id:-1"]:
            self.server.requests.clear()
            result = self.run_cli(["--url", self.base, "verify", bad])
            self.assertEqual(result.returncode, 2, (bad, result.stderr))
            self.assertEqual(self.server.requests, [], bad)

    def test_allow_context_fallback_with_bitwise_exit_2(self):
        for tier in ["bitwise", "bitwise_continuation"]:
            self.server.requests.clear()
            result = self.run_cli(
                [
                    "--url",
                    self.base,
                    "restore",
                    "id:3",
                    "--min-tier",
                    tier,
                    "--allow-context-fallback",
                ]
            )
            self.assertEqual(result.returncode, 2, (tier, result.stderr))
            self.assertEqual(self.server.requests, [], tier)

    def test_non_http_scheme_exit_2(self):
        for url in ["https://127.0.0.1:%d" % self.port, "ftp://127.0.0.1:%d" % self.port]:
            result = self.run_cli(["--url", url, "list"])
            self.assertEqual(result.returncode, 2, (url, result.stderr))
            self.assertTrue(result.stderr.strip())

    # 4. Server / transport exit codes

    def test_http_status_exit_codes(self):
        cases = [
            (400, 2),
            (401, 2),
            (404, 3),
            (409, 4),
            (422, 5),
            (500, 5),
            (501, 5),
            (418, 5),
        ]
        for status, expected in cases:
            self.server.responder = (status, {"error": {"code": "x", "message": "boom"}})
            result = self.run_cli(["--url", self.base, "list"])
            self.assertEqual(result.returncode, expected, (status, result.stdout, result.stderr))
            self.assertTrue(result.stderr.strip())

    def test_wrong_success_status_exit_5(self):
        self.server.responder = (201, {"checkpoints": []})
        result = self.run_cli(["--url", self.base, "list"])
        self.assertEqual(result.returncode, 5, result.stderr)

        self.server.responder = (200, {"checkpoint": summary(), "written_bytes": 1})
        result = self.run_cli(["--url", self.base, "save", "main"])
        self.assertEqual(result.returncode, 5, result.stderr)

    def test_connection_refused_exit_5(self):
        result = self.run_cli(["--url", "http://127.0.0.1:1", "--timeout", "2", "list"])
        self.assertEqual(result.returncode, 5, result.stderr)
        self.assertTrue(result.stderr.strip())

    # 5. Empty list and invalid verify

    def test_empty_list(self):
        self.server.responder = (200, {"checkpoints": []})
        result = self.run_cli(["--url", self.base, "list"])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, "No checkpoints found.\n")

    def test_invalid_verify(self):
        self.server.responder = (
            200,
            {
                "id": 3,
                "valid": False,
                "pages_checked": 1,
                "bytes_checked": 4096,
                "error": "crc mismatch at page 1",
            },
        )
        result = self.run_cli(["--url", self.base, "verify", "id:3"])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, "Checkpoint #3 is invalid: crc mismatch at page 1\n")

    def test_invalid_verify_without_error(self):
        self.server.responder = (
            200,
            {"id": 3, "valid": False, "pages_checked": 1, "bytes_checked": 4096},
        )
        result = self.run_cli(["--url", self.base, "verify", "id:3"])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, "Checkpoint #3 is invalid: unknown failure\n")


if __name__ == "__main__":
    unittest.main()
