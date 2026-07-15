#!/usr/bin/env bash
# Build a shareable tarball of this harness.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NAME="inference-perf-slurm"
VERSION="${1:-0.1.0}"
OUT_DIR="${SCRIPT_DIR}/dist"
ARCHIVE="${OUT_DIR}/${NAME}-${VERSION}.tar.gz"

mkdir -p "$OUT_DIR"

tar -czf "$ARCHIVE" \
  --exclude='./dist' \
  --exclude='./.git' \
  --exclude='./.env' \
  -C "$(dirname "$SCRIPT_DIR")" \
  "$(basename "$SCRIPT_DIR")"

echo "Created: $ARCHIVE"
echo "Share: scp $ARCHIVE coworker@host:~/"
echo "Extract: tar -xzf ${NAME}-${VERSION}.tar.gz"

# Optional checksum
if command -v sha256sum >/dev/null 2>&1; then
  sha256sum "$ARCHIVE" | tee "${ARCHIVE}.sha256"
fi
