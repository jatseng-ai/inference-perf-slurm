#!/usr/bin/env bash
# Print the model id the server actually serves.
#
# The id is deployment-dependent and easy to get wrong: the xPyD launcher probes
# node-local /mnt/m2m_nobackup/models_blog first and falls back to
# /shared_inference/models_blog, so it is not knowable until the server is up.
# A mismatch is not a soft failure -- every request 404s and the run is wasted.
#
# Two sources, in order:
#   1. GET /v1/models. Works for a plain vLLM server.
#   2. served_model_name= in the worker logs. Required for MoRIIO disagg: the
#      Rust vllm-router proxies /v1/completions but does NOT implement
#      /v1/models, so source 1 returns non-2xx there.
set -euo pipefail

SERVER_BASE_URL="${SERVER_BASE_URL:?SERVER_BASE_URL is required}"
SERVER_BASE_URL="${SERVER_BASE_URL%/}"
SERVER_BASE_URL="${SERVER_BASE_URL%/v1}"
SERVER_LOG_DIR="${SERVER_LOG_DIR:-}"

log() { echo "[discover_model] $*" >&2; }

# ---- source 1: /v1/models ----------------------------------------------------
body="$(curl -sf --noproxy '*' -m 30 "${SERVER_BASE_URL}/v1/models" 2>/dev/null || true)"
if [[ -n "$body" ]]; then
  ids=$(printf '%s' "$body" \
    | tr '{' '\n' \
    | grep -o '"id"[[:space:]]*:[[:space:]]*"[^"]*"' \
    | sed 's/.*"\([^"]*\)"$/\1/' || true)
  count=$(printf '%s' "$ids" | grep -c . || true)
  if [[ "$count" -gt 1 ]]; then
    log "server advertises ${count} models; using the first. Set MODEL_NAME explicitly to pick:"
    printf '  %s\n' $ids >&2
  fi
  if [[ "$count" -ge 1 ]]; then
    printf '%s\n' "$ids" | head -1
    exit 0
  fi
fi
log "/v1/models unavailable or empty (expected for the MoRIIO vllm-router); trying worker logs"

# ---- source 2: served_model_name= in the worker logs -------------------------
if [[ -z "$SERVER_LOG_DIR" ]]; then
  log "ERROR: /v1/models gave nothing and SERVER_LOG_DIR is unset, so the served id"
  log "       cannot be determined. Set SERVER_LOG_DIR to the job's log directory."
  exit 1
fi

served=""
for _ in $(seq 1 30); do
  served=$(grep -h -oE "served_model_name=[^,[:space:]]+" \
             "$SERVER_LOG_DIR"/prefill_NODE*.log \
             "$SERVER_LOG_DIR"/decode_NODE*.log 2>/dev/null \
           | head -1 | cut -d= -f2- || true)
  [[ -n "$served" ]] && break
  sleep 10
done

if [[ -z "$served" ]]; then
  log "ERROR: no served_model_name= found in ${SERVER_LOG_DIR}/{prefill,decode}_NODE*.log"
  exit 1
fi

log "resolved from worker logs: ${served}"
printf '%s\n' "$served"
