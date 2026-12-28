#!/usr/bin/env bash
set -euo pipefail

export PATH="$HOME/.cargo/bin:/usr/local/cuda/bin:$PATH"

VERSION="${BARE_VERSION:-v0.12.0}"
PKG_NAME="bare-${VERSION}-linux-aarch64-gb10"
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DIST_DIR="${ROOT_DIR}/dist"
STAGE_DIR="$(mktemp -d)"
trap 'rm -rf "$STAGE_DIR"' EXIT

cd "$ROOT_DIR"
echo "Building bare (release, locked)..."
cargo build --release --locked

PKG_DIR="${STAGE_DIR}/${PKG_NAME}"
mkdir -p "${PKG_DIR}/deploy"
cp target/release/bare "${PKG_DIR}/bare"
if command -v strip >/dev/null 2>&1; then
  strip --strip-unneeded "${PKG_DIR}/bare" || true
fi
chmod 0755 "${PKG_DIR}/bare"
cp LICENSE LICENSE-APACHE NOTICE THIRD_PARTY_NOTICES.md SECURITY.md README.md "${PKG_DIR}/"
cp deploy/bare.service "${PKG_DIR}/deploy/bare.service"

mkdir -p "$DIST_DIR"
TARBALL="${DIST_DIR}/${PKG_NAME}.tar.gz"
tar -C "$STAGE_DIR" -czf "$TARBALL" "$PKG_NAME"
(cd "$DIST_DIR" && sha256sum "${PKG_NAME}.tar.gz" > "${PKG_NAME}.tar.gz.sha256")

BIN_MB=$(awk "BEGIN {printf \"%.2f\", $(stat -c%s "${PKG_DIR}/bare") / (1024*1024)}")
TAR_MB=$(awk "BEGIN {printf \"%.2f\", $(stat -c%s "${TARBALL}") / (1024*1024)}")
echo "Packaged: ${TARBALL} (${TAR_MB} MB)"
echo "Binary  : ${BIN_MB} MB (stripped)"
echo "SHA256  : $(cat "${TARBALL}.sha256")"
