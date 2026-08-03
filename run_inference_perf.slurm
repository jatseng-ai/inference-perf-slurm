#!/bin/bash
#SBATCH --job-name=inference-perf
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output="/shared_inference/%u/inference-perf/slurm-%j.out"
#SBATCH --error="/shared_inference/%u/inference-perf/slurm-%j.err"

# Slurm harness for kubernetes-sigs/inference-perf workloads.
# Converts Cohere llm-d K8s profiles (AUTO placeholders) to bare-metal/Slurm runs.
#
# Typical client-only run (GLM-5.1-FP8 vLLM already up on this node or reachable):
#   export WORKLOAD=llm-d-comp
#   export MODEL_NAME="zai-org/GLM-5.1-FP8"
#   export SERVER_BASE_URL="http://127.0.0.1:8100"
#   sbatch run_inference_perf.slurm
#
# Long-context rate sweep (~2+ hours of staged load):
#   export WORKLOAD=rl-sim-rate
#   export MODEL_NAME="zai-org/GLM-5.1-FP8"
#   export SERVER_BASE_URL="http://<server-host>:8100"
#   sbatch --time=12:00:00 run_inference_perf.slurm
#
# Optional: chain after a vLLM server job
#   sbatch --dependency=afterok:<server_job_id> run_inference_perf.slurm

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIGS_DIR="${SCRIPT_DIR}/configs"
SCRIPTS_DIR="${SCRIPT_DIR}/scripts"

WORKLOAD="${WORKLOAD:-llm-d-comp}"
MODEL_NAME="${MODEL_NAME:-}"
SERVER_BASE_URL="${SERVER_BASE_URL:-http://127.0.0.1:8000}"
TOKENIZER_PATH="${TOKENIZER_PATH:-}"
# /home/amd-shared-home does not exist on this cluster; default to the user cache.
# Only consulted when TOKENIZER_PATH is an HF id rather than a local directory.
HF_HOME="${HF_HOME:-${HOME}/.cache/huggingface}"
RESULTS_BASE="${RESULTS_BASE:-/shared_inference/${USER}/inference-perf}"
RUN_MODE="${RUN_MODE:-docker}"   # docker | pip
INFERENCE_PERF_IMAGE="${INFERENCE_PERF_IMAGE:-quay.io/inference-perf/inference-perf:latest}"
WAIT_FOR_SERVER="${WAIT_FOR_SERVER:-true}"
MAX_WAIT_SECS="${MAX_WAIT_SECS:-3600}"

declare -A WORKLOAD_FILES=(
  ["llm-d-comp"]="llm-d-comp.yaml.in"
  ["rl-sim-rate"]="rl-sim-rate.yaml.in"
  ["rl-sim-rate-3stage"]="rl-sim-rate-3stage.yaml.in"
)

log() { echo "[$(date +%T)] $*"; }

if [[ -z "$MODEL_NAME" ]]; then
  log "ERROR: MODEL_NAME is required (use AUTO to discover it from GET /v1/models)"
  exit 1
fi

if [[ -z "${WORKLOAD_FILES[$WORKLOAD]+x}" ]]; then
  log "ERROR: unknown WORKLOAD='$WORKLOAD' (valid: ${!WORKLOAD_FILES[*]})"
  exit 1
fi

RESULTS_DIR="${RESULTS_DIR:-${RESULTS_BASE}/${WORKLOAD}_job${SLURM_JOB_ID:-local}}"
mkdir -p "$RESULTS_DIR" "$(dirname "${SLURM_SUBMIT_DIR:-$SCRIPT_DIR}")" 2>/dev/null || true
mkdir -p "/shared_inference/${USER}/inference-perf" 2>/dev/null || true

# NOT config.yaml: inference-perf saves its own report by that name into
# RESULTS_DIR, and we bind-mount this file read-only, so sharing the name makes
# that save die with "Read-only file system" after the run has already finished.
RENDERED_CONFIG="${RESULTS_DIR}/rendered_config.yaml"
export MODEL_NAME SERVER_BASE_URL TOKENIZER_PATH RESULTS_DIR REQUEST_TIMEOUT

log "=== inference-perf Slurm harness ==="
log "UTC:  $(TZ=UTC date '+%Y-%m-%d %H:%M:%S %Z')"
log "Host: $(hostname)"
log "Workload:     $WORKLOAD"
log "Model:        $MODEL_NAME"
log "Endpoint:     $SERVER_BASE_URL"
log "Results dir:  $RESULTS_DIR"
log "Run mode:     $RUN_MODE"

# Readiness and model-id discovery both have to happen before the config is
# rendered, since the served id is baked into it.
export SERVER_BASE_URL MAX_WAIT_SECS
if [[ "$WAIT_FOR_SERVER" == "true" ]]; then
  # Don't assert MODEL_NAME against the served id when we're about to discover it.
  if [[ "$MODEL_NAME" == "AUTO" ]]; then
    PROBE_MODEL="" "${SCRIPTS_DIR}/wait_for_server.sh"
  else
    "${SCRIPTS_DIR}/wait_for_server.sh"
  fi
fi

if [[ "$MODEL_NAME" == "AUTO" ]]; then
  log "MODEL_NAME=AUTO — discovering served model id from ${SERVER_BASE_URL}/v1/models"
  MODEL_NAME="$("${SCRIPTS_DIR}/discover_model.sh")"
  log "Discovered served model id: ${MODEL_NAME}"
  export MODEL_NAME
fi

# The tokenizer is a separate decision from the served id: the id may be an
# opaque name like "glm-5-1-fp8" that is not loadable as a tokenizer, so only
# fall back to it when TOKENIZER_PATH was left unset.
if [[ -z "$TOKENIZER_PATH" ]]; then
  TOKENIZER_PATH="$MODEL_NAME"
  export TOKENIZER_PATH
  log "TOKENIZER_PATH unset; defaulting to model id: ${TOKENIZER_PATH}"
fi

"${SCRIPTS_DIR}/render_config.sh" \
  "${CONFIGS_DIR}/${WORKLOAD_FILES[$WORKLOAD]}" \
  "$RENDERED_CONFIG"

run_inference_perf_pip() {
  if ! command -v inference-perf >/dev/null 2>&1; then
    log "Installing inference-perf via pip..."
    pip install --user -q inference-perf
    export PATH="${HOME}/.local/bin:${PATH}"
  fi
  inference-perf --config_file "$RENDERED_CONFIG" \
    2>&1 | tee "${RESULTS_DIR}/stdout.log"
}

run_inference_perf_docker() {
  docker pull "$INFERENCE_PERF_IMAGE" >/dev/null 2>&1 || true

  local mounts=(
    -v "${RENDERED_CONFIG}:${RENDERED_CONFIG}:ro"
    -v "${RESULTS_DIR}:${RESULTS_DIR}"
  )

  # The tokenizer is loaded inside the container. When it is a filesystem path
  # (our disagg deployments serve the model under its path, not an HF id) it has
  # to be mounted or the run dies during token accounting, after the load has
  # already been applied.
  local tok="${TOKENIZER_PATH:-$MODEL_NAME}"
  if [[ -d "$tok" ]]; then
    mounts+=(-v "${tok}:${tok}:ro")
    log "Mounting local tokenizer: ${tok}"
  else
    log "Tokenizer '${tok}' is not a local dir; will resolve via HF hub (needs HF_TOKEN if gated)"
  fi

  if [[ -d "$HF_HOME" ]]; then
    mounts+=(-v "${HF_HOME}:${HF_HOME}")
  else
    log "HF_HOME '${HF_HOME}' does not exist; skipping mount"
  fi

  docker run --rm \
    --network host \
    --cpus="${SLURM_CPUS_PER_TASK:-16}" \
    "${mounts[@]}" \
    -e HF_HOME \
    -e HF_TOKEN \
    -e HUGGING_FACE_HUB_TOKEN="${HF_TOKEN:-}" \
    "$INFERENCE_PERF_IMAGE" \
    inference-perf --config_file "$RENDERED_CONFIG" \
    2>&1 | tee "${RESULTS_DIR}/stdout.log"
}

start_ts=$(date +%s)
case "$RUN_MODE" in
  pip)    run_inference_perf_pip ;;
  docker) run_inference_perf_docker ;;
  *)
    log "ERROR: RUN_MODE must be 'pip' or 'docker', got '$RUN_MODE'"
    exit 1
    ;;
esac
end_ts=$(date +%s)

cat > "${RESULTS_DIR}/run_metadata.yaml" <<EOF
workload: ${WORKLOAD}
model_name: ${MODEL_NAME}
server_base_url: ${SERVER_BASE_URL}
tokenizer_path: ${TOKENIZER_PATH:-$MODEL_NAME}
results_dir: ${RESULTS_DIR}
slurm_job_id: ${SLURM_JOB_ID:-local}
hostname: $(hostname)
started_at: $(date -d "@${start_ts}" --iso-8601=seconds 2>/dev/null || date -r "${start_ts}" --iso-8601=seconds)
finished_at: $(date -d "@${end_ts}" --iso-8601=seconds 2>/dev/null || date -r "${end_ts}" --iso-8601=seconds)
duration_seconds: $((end_ts - start_ts))
run_mode: ${RUN_MODE}
inference_perf_image: ${INFERENCE_PERF_IMAGE}
inference_perf_image_digest: $(docker image inspect --format '{{index .RepoDigests 0}}' "$INFERENCE_PERF_IMAGE" 2>/dev/null || echo "n/a")
EOF

log "Benchmark complete. Results in ${RESULTS_DIR}"
log "  config:   ${RENDERED_CONFIG}"
log "  stdout:   ${RESULTS_DIR}/stdout.log"
log "  metadata: ${RESULTS_DIR}/run_metadata.yaml"
