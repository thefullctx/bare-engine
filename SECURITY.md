# Security policy

## Report a vulnerability

Use **Security → Report a vulnerability** on [thefullctx/bare-engine](https://github.com/thefullctx/bare-engine/security/advisories/new). Keep unpatched vulnerabilities out of public issues and pull requests. We aim to acknowledge private reports within three days.

## Supported versions

Security fixes target the latest `0.10.x` release on `master`.

## In scope

- The `bare serve` HTTP parser and resource caps, including the 8 KiB request line, 64 headers and 64 KiB header block, 64 MiB body limit (checked before allocation on `Content-Length` and incrementally on `Transfer-Encoding: chunked`), rejection of non-chunked or stacked `Transfer-Encoding` (`501`), and rejection of combined `Transfer-Encoding` + `Content-Length` (`400`).
- Constant-time API-key verification with `--api-key` or `BARE_API_KEY` on `/v1/*`, `/metrics`, `/telemetry/v1`, and `/xray/v1/stream` when configured.
- The default `127.0.0.1` bind and opt-in `--cors-origin` validation against header injection.
- `.bssd` NVMe prefix-cache header, token, and payload checksums and bounds checking for memory-mapped safetensors.
- Mandatory SHA-256 archive verification by `install.sh`.

## Out of scope

- Model-generated text and prompt injection in user or agent prompts and tool outputs.
- Load exhaustion from valid authenticated requests.
- Deliberate unauthenticated LAN exposure via `--host 0.0.0.0` with no API key.
