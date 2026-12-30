#!/usr/bin/env bash
set -euo pipefail

VERSION="${BARE_VERSION:-v0.14.0}"
DEFAULT_URL="https://github.com/thefullctx/bare-engine/releases/download/${VERSION}/bare-${VERSION}-linux-aarch64-gb10.tar.gz"
LOCAL_TARBALL=""
PREFIX=""

usage() {
  cat <<USAGE
Usage: install.sh [--local <tarball.tar.gz>] [--prefix <bin_dir>]

  --local <tarball>   Install from a local release tarball. Its checksum must sit next
                      to it as <tarball>.sha256.
  --prefix <bin_dir>  Install directory (default: /usr/local/bin if writable, else ~/.local/bin).

Environment: BARE_VERSION (default ${VERSION}), BARE_RELEASE_URL (override the download URL).
USAGE
}

need_value() {
  if [[ $# -lt 2 || -z "$2" || "$2" == --* ]]; then
    echo "error: $1 needs a value." >&2
    usage >&2
    exit 1
  fi
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --local)
      need_value "$@"
      LOCAL_TARBALL="$2"
      shift 2
      ;;
    --prefix)
      need_value "$@"
      PREFIX="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "error: unknown option: $1" >&2
      usage >&2
      exit 1
      ;;
  esac
done

OS="$(uname -s)"
ARCH="$(uname -m)"
if [[ "$OS" != "Linux" || "$ARCH" != "aarch64" ]]; then
  echo "error: BARE requires Linux aarch64 (NVIDIA GB10). Detected ${OS} ${ARCH}." >&2
  exit 1
fi

ldconfig_bin="$(command -v ldconfig || { [ -x /sbin/ldconfig ] && echo /sbin/ldconfig; } || true)"
if { [[ -z "$ldconfig_bin" ]] || ! "$ldconfig_bin" -p 2>/dev/null | grep -q "libcuda\.so\.1"; } && [[ ! -e /usr/lib/aarch64-linux-gnu/libcuda.so.1 ]]; then
  echo "error: libcuda.so.1 not found. Please install the NVIDIA CUDA driver." >&2
  exit 1
fi

if [[ -z "$PREFIX" ]]; then
  if [[ -w /usr/local/bin ]]; then
    PREFIX="/usr/local/bin"
  else
    PREFIX="${HOME}/.local/bin"
  fi
fi

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

if [[ -n "$LOCAL_TARBALL" ]]; then
  TARBALL="$(cd "$(dirname "$LOCAL_TARBALL")" && pwd)/$(basename "$LOCAL_TARBALL")"
  SHA_FILE="${TARBALL}.sha256"
else
  URL="${BARE_RELEASE_URL:-$DEFAULT_URL}"
  TARBALL="${TMP_DIR}/bare.tar.gz"
  SHA_FILE="${TMP_DIR}/bare.tar.gz.sha256"
  echo "Downloading ${URL}..."
  curl -fL --progress-bar -o "$TARBALL" "$URL"
  if ! curl -fsSL -o "$SHA_FILE" "${URL}.sha256"; then
    echo "error: could not download ${URL}.sha256; refusing to install an unverified tarball." >&2
    exit 1
  fi
fi

if [[ ! -f "$TARBALL" ]]; then
  echo "error: tarball not found: ${TARBALL}" >&2
  exit 1
fi

if [[ ! -s "$SHA_FILE" ]]; then
  echo "error: checksum file ${SHA_FILE} is missing or empty; refusing to install." >&2
  exit 1
fi
EXPECTED="$(awk 'NR==1 {print tolower($1)}' "$SHA_FILE")"
if [[ ! "$EXPECTED" =~ ^[0-9a-f]{64}$ ]]; then
  echo "error: ${SHA_FILE} does not contain a SHA256 digest." >&2
  exit 1
fi
ACTUAL="$(sha256sum "$TARBALL" | awk '{print $1}')"
if [[ "$EXPECTED" != "$ACTUAL" ]]; then
  echo "error: SHA256 mismatch for ${TARBALL} (expected ${EXPECTED}, got ${ACTUAL})" >&2
  exit 1
fi
echo "SHA256 verified: ${ACTUAL}"

tar -C "$TMP_DIR" -xzf "$TARBALL"
BIN_SRC="$(find "$TMP_DIR" -maxdepth 2 -type f -name bare | head -n 1)"
if [[ -z "$BIN_SRC" ]]; then
  echo "error: 'bare' binary not found in archive" >&2
  exit 1
fi

mkdir -p "$PREFIX"
# Keep the release notices with the installed binary, including on offline installs.
DOC_DIR="${PREFIX}/bare-licenses"
for doc in LICENSE LICENSE-APACHE NOTICE THIRD_PARTY_NOTICES.md; do
  src="$(dirname "$BIN_SRC")/$doc"
  if [[ -f "$src" ]]; then
    install -Dm 0644 "$src" "$DOC_DIR/$doc"
  fi
done
if [[ -f "$(dirname "$BIN_SRC")/LICENSE" ]]; then
  echo "License and notices installed in $DOC_DIR"
fi
install -m 0755 "$BIN_SRC" "${PREFIX}/bare"
echo "Installed bare to ${PREFIX}/bare"
if [[ ":${PATH}:" != *":${PREFIX}:"* ]]; then
  echo "Note: add ${PREFIX} to your PATH: export PATH=\"${PREFIX}:\$PATH\""
fi

if ! "${PREFIX}/bare" diag; then
  echo "warning: ${PREFIX}/bare diag exited non-zero; install is complete" >&2
fi

# A running background server keeps the old binary until it restarts.
if command -v systemctl >/dev/null 2>&1; then
  RUNNING="$(systemctl --user list-units --type=service --state=running --no-legend 'bare*.service' 2>/dev/null | awk '{print $1}' || true)"
  for UNIT in $RUNNING; do
    if systemctl --user show -p ExecStart --value "$UNIT" 2>/dev/null | grep -qF "${PREFIX}/bare "; then
      echo "Note: ${UNIT} is still running the previous bare. Run: bare service restart --unit ${UNIT}"
    fi
  done
fi
