#!/usr/bin/env bash
set -euo pipefail

SERVER_BASE_URL="${SERVER_BASE_URL:?SERVER_BASE_URL is required}"
MAX_WAIT_SECS="${MAX_WAIT_SECS:-3600}"
POLL_INTERVAL_SECS="${POLL_INTERVAL_SECS:-10}"

# Strip trailing slash for consistent URL joining.
SERVER_BASE_URL="${SERVER_BASE_URL%/}"
HEALTH_URL="${SERVER_BASE_URL}/health"
MODELS_URL="${SERVER_BASE_URL}/v1/models"

log() { echo "[$(date +%T)] $*"; }

log "Waiting for inference server at ${SERVER_BASE_URL} (timeout ${MAX_WAIT_SECS}s)"

elapsed=0
while (( elapsed < MAX_WAIT_SECS )); do
  if curl -sf "$HEALTH_URL" >/dev/null 2>&1 || curl -sf "$MODELS_URL" >/dev/null 2>&1; then
    log "Server is ready after ${elapsed}s"
    curl -sf "$MODELS_URL" | head -c 500 || true
    echo
    exit 0
  fi
  sleep "$POLL_INTERVAL_SECS"
  elapsed=$((elapsed + POLL_INTERVAL_SECS))
  if (( elapsed % 60 == 0 )); then
    log "Still waiting (${elapsed}s elapsed)..."
  fi
done

log "ERROR: server did not become ready within ${MAX_WAIT_SECS}s"
exit 1
