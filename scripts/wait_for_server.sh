#!/usr/bin/env bash
set -euo pipefail

SERVER_BASE_URL="${SERVER_BASE_URL:?SERVER_BASE_URL is required}"
# Disagg bring-up (image staging, weight load, AITER JIT warmup) can take
# 40-60 min from cold, so the default here is deliberately generous.
MAX_WAIT_SECS="${MAX_WAIT_SECS:-5400}"
POLL_INTERVAL_SECS="${POLL_INTERVAL_SECS:-15}"
# Note the `-` rather than `:-`: an explicitly empty PROBE_MODEL means "caller is
# about to discover the id, don't assert against it", and must not fall back.
PROBE_MODEL="${PROBE_MODEL-${MODEL_NAME:-}}"
# A router can answer /v1/models before any worker can actually serve a token.
# Probing a real completion is the only reliable readiness signal.
PROBE_COMPLETION="${PROBE_COMPLETION:-true}"

SERVER_BASE_URL="${SERVER_BASE_URL%/}"
# inference-perf appends /v1/... to base_url, so a base_url ending in /v1 would
# produce /v1/v1/completions. Normalize and warn rather than fail late.
if [[ "$SERVER_BASE_URL" == */v1 ]]; then
  echo "WARNING: SERVER_BASE_URL ends in /v1; inference-perf appends /v1 itself. Stripping it." >&2
  SERVER_BASE_URL="${SERVER_BASE_URL%/v1}"
fi

HEALTH_URL="${SERVER_BASE_URL}/health"
MODELS_URL="${SERVER_BASE_URL}/v1/models"
COMPLETIONS_URL="${SERVER_BASE_URL}/v1/completions"

log() { echo "[$(date +%T)] $*"; }

log "Waiting for inference server at ${SERVER_BASE_URL} (timeout ${MAX_WAIT_SECS}s)"

http_up=0
elapsed=0
while (( elapsed < MAX_WAIT_SECS )); do
  if curl -sf --noproxy '*' -m 30 "$HEALTH_URL" >/dev/null 2>&1 \
     || curl -sf --noproxy '*' -m 30 "$MODELS_URL" >/dev/null 2>&1; then
    http_up=1
    log "HTTP endpoint responding after ${elapsed}s"
    break
  fi
  sleep "$POLL_INTERVAL_SECS"
  elapsed=$((elapsed + POLL_INTERVAL_SECS))
  if (( elapsed % 60 == 0 )); then
    log "Still waiting for HTTP (${elapsed}s elapsed)..."
  fi
done

if (( http_up == 0 )); then
  log "ERROR: server did not respond within ${MAX_WAIT_SECS}s"
  exit 1
fi

# Resolve the served id through the same multi-source path the benchmark uses,
# so a router without /v1/models still yields an id (from the worker logs).
served="$("$(dirname "${BASH_SOURCE[0]}")/discover_model.sh" 2>/dev/null || true)"
if [[ -n "$served" ]]; then
  log "Server reports model id: ${served}"
  if [[ -n "$PROBE_MODEL" && "$PROBE_MODEL" != "$served" ]]; then
    log "ERROR: MODEL_NAME '${PROBE_MODEL}' does not match served id '${served}'."
    log "       inference-perf would get 404s for every request. Fix MODEL_NAME."
    exit 1
  fi
fi

if [[ "$PROBE_COMPLETION" != "true" ]]; then
  log "Skipping completion probe (PROBE_COMPLETION=false)"
  exit 0
fi

probe_model="${PROBE_MODEL:-$served}"
if [[ -z "$probe_model" ]]; then
  # Previously this returned 0 and the caller marched on into a run where every
  # request 404s. If we cannot name the model we cannot benchmark it -- fail here.
  log "ERROR: could not determine a model id from /v1/models or the worker logs."
  log "       Set SERVER_LOG_DIR (for disagg) or MODEL_NAME explicitly."
  exit 1
fi

log "Probing a real completion against ${COMPLETIONS_URL} (model=${probe_model})"
while (( elapsed < MAX_WAIT_SECS )); do
  code=$(curl -s --noproxy '*' -o /tmp/ip_probe.$$ -w '%{http_code}' -m 120 \
    "$COMPLETIONS_URL" -H 'Content-Type: application/json' \
    -d "{\"model\":\"${probe_model}\",\"prompt\":\"Ready?\",\"max_tokens\":8,\"temperature\":0}" 2>/dev/null || true)
  if [[ "$code" == "200" ]] && grep -q '"choices"' "/tmp/ip_probe.$$" 2>/dev/null; then
    log "Server served a completion after ${elapsed}s — ready"
    rm -f "/tmp/ip_probe.$$"
    exit 0
  fi
  sleep "$POLL_INTERVAL_SECS"
  elapsed=$((elapsed + POLL_INTERVAL_SECS))
  if (( elapsed % 60 == 0 )); then
    log "Still waiting for a servable completion (${elapsed}s, last http=${code})..."
  fi
done

log "ERROR: server never served a completion within ${MAX_WAIT_SECS}s"
[[ -f "/tmp/ip_probe.$$" ]] && tail -c 500 "/tmp/ip_probe.$$" >&2
rm -f "/tmp/ip_probe.$$"
exit 1
