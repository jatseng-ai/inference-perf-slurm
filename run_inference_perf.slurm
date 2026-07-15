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
# Typical client-only run (vLLM already up on this node or reachable):
#   export WORKLOAD=llm-d-comp
#   export MODEL_NAME="CohereLabs/c4ai-command-r7b-12-2024"
#   export SERVER_BASE_URL="http://127.0.0.1:8000"
#   sbatch run_inference_perf.slurm
#
# Long-context rate sweep (~2+ hours of staged load):
#   export WORKLOAD=rl-sim-rate
#   export MODEL_NAME="CohereLabs/command-a-plus-05-2026-fp8"
#   export SERVER_BASE_URL="http://<server-host>:8200"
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
HF_HOME="${HF_HOME:-/home/amd-shared-home/.cache/huggingface}"
RESULTS_BASE="${RESULTS_BASE:-/shared_inference/${USER}/inference-perf}"
RUN_MODE="${RUN_MODE:-docker}"   # docker | pip
INFERENCE_PERF_IMAGE="${INFERENCE_PERF_IMAGE:-quay.io/inference-perf/inference-perf:latest}"
WAIT_FOR_SERVER="${WAIT_FOR_SERVER:-true}"
MAX_WAIT_SECS="${MAX_WAIT_SECS:-3600}"

declare -A WORKLOAD_FILES=(
  ["llm-d-comp"]="llm-d-comp.yaml.in"
  ["rl-sim-rate"]="rl-sim-rate.yaml.in"
)

log() { echo "[$(date +%T)] $*"; }

if [[ -z "$MODEL_NAME" ]]; then
  log "ERROR: MODEL_NAME is required"
  exit 1
fi

if [[ -z "${WORKLOAD_FILES[$WORKLOAD]+x}" ]]; then
  log "ERROR: unknown WORKLOAD='$WORKLOAD' (valid: ${!WORKLOAD_FILES[*]})"
  exit 1
fi

RESULTS_DIR="${RESULTS_DIR:-${RESULTS_BASE}/${WORKLOAD}_job${SLURM_JOB_ID:-local}}"
mkdir -p "$RESULTS_DIR" "$(dirname "${SLURM_SUBMIT_DIR:-$SCRIPT_DIR}")" 2>/dev/null || true
mkdir -p "/shared_inference/${USER}/inference-perf" 2>/dev/null || true

RENDERED_CONFIG="${RESULTS_DIR}/config.yaml"
export MODEL_NAME SERVER_BASE_URL TOKENIZER_PATH RESULTS_DIR

log "=== inference-perf Slurm harness ==="
log "UTC:  $(TZ=UTC date '+%Y-%m-%d %H:%M:%S %Z')"
log "Host: $(hostname)"
log "Workload:     $WORKLOAD"
log "Model:        $MODEL_NAME"
log "Endpoint:     $SERVER_BASE_URL"
log "Results dir:  $RESULTS_DIR"
log "Run mode:     $RUN_MODE"

"${SCRIPTS_DIR}/render_config.sh" \
  "${CONFIGS_DIR}/${WORKLOAD_FILES[$WORKLOAD]}" \
  "$RENDERED_CONFIG"

if [[ "$WAIT_FOR_SERVER" == "true" ]]; then
  export SERVER_BASE_URL MAX_WAIT_SECS
  "${SCRIPTS_DIR}/wait_for_server.sh"
fi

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

  docker run --rm \
    --network host \
    --cpus="${SLURM_CPUS_PER_TASK:-16}" \
    -v "${RENDERED_CONFIG}:${RENDERED_CONFIG}:ro" \
    -v "${RESULTS_DIR}:${RESULTS_DIR}" \
    -v "${HF_HOME}:${HF_HOME}" \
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
EOF

log "Benchmark complete. Results in ${RESULTS_DIR}"
log "  config:   ${RENDERED_CONFIG}"
log "  stdout:   ${RESULTS_DIR}/stdout.log"
log "  metadata: ${RESULTS_DIR}/run_metadata.yaml"
