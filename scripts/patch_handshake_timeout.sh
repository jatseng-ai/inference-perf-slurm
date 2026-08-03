#!/usr/bin/env bash
# Make vLLM honour VLLM_HANDSHAKE_TIMEOUT_MINS, then commit the result to a new tag.
#
# vllm/v1/engine/core.py hardcodes HANDSHAKE_TIMEOUT_MINS = 5 and never reads the
# env var the launch scripts already export. On a cold AITER JIT cache a decode
# CHILD node takes >5 min to compile, misses the front-end handshake, and the
# engine core dies -- the DP rendezvous then hangs as a "Waiting for nodes" zombie.
# Recipe 9 hit this on 2P2D+; any topology with more than one decode node is
# exposed, which includes 1P2D.
#
# Recipe 9 applied this by hand via docker commit (its own TODO says to fold it
# into the Dockerfile). This does the same thing idempotently, per node.
#
# Usage: patch_handshake_timeout.sh <source_image> <patched_image_tag>
set -euo pipefail

SRC="${1:?usage: patch_handshake_timeout.sh <source_image> <patched_tag>}"
DST="${2:?usage: patch_handshake_timeout.sh <source_image> <patched_tag>}"
HOST="$(hostname -s)"

if [[ -n "$(docker images -q "$DST" 2>/dev/null)" ]]; then
  echo "[${HOST}] patched image ${DST} already present"
  exit 0
fi

if [[ -z "$(docker images -q "$SRC" 2>/dev/null)" ]]; then
  echo "[${HOST}] ERROR: source image ${SRC} not present" >&2
  exit 1
fi

NAME="hspatch_$$_${RANDOM}"
docker rm -f "$NAME" >/dev/null 2>&1 || true

# Exits 0 having patched, or 0 with "ALREADY" if the image already reads the env.
if ! docker run --name "$NAME" --entrypoint bash "$SRC" -c '
  set -e
  p=$(python -c "import vllm, os, sys; sys.stdout.write(os.path.join(os.path.dirname(vllm.__file__), \"v1/engine/core.py\"))")
  if [ ! -f "$p" ]; then echo "MISSING:$p"; exit 3; fi
  if grep -q "VLLM_HANDSHAKE_TIMEOUT_MINS" "$p"; then echo "ALREADY"; exit 0; fi
  if ! grep -qE "^HANDSHAKE_TIMEOUT_MINS[[:space:]]*=[[:space:]]*5" "$p"; then
    echo "ANCHOR-MISS"; grep -n "HANDSHAKE_TIMEOUT_MINS" "$p" || true; exit 4
  fi
  sed -i -E "s|^HANDSHAKE_TIMEOUT_MINS[[:space:]]*=[[:space:]]*5|HANDSHAKE_TIMEOUT_MINS = int(__import__(\"os\").environ.get(\"VLLM_HANDSHAKE_TIMEOUT_MINS\", \"5\"))|" "$p"
  grep -n "^HANDSHAKE_TIMEOUT_MINS" "$p"
  python -c "import ast,sys; ast.parse(open(\"$p\").read())" && echo "PATCHED-OK"
'; then
  echo "[${HOST}] ERROR: handshake patch failed inside container" >&2
  docker rm -f "$NAME" >/dev/null 2>&1 || true
  exit 1
fi

docker commit "$NAME" "$DST" >/dev/null
docker rm -f "$NAME" >/dev/null 2>&1 || true
echo "[${HOST}] committed patched image ${DST} ($(docker images -q "$DST" | head -c12))"
