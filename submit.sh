#!/usr/bin/env bash
# Convenience wrapper to submit inference-perf Slurm jobs.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

usage() {
  cat <<'EOF'
Submit an inference-perf benchmark on Slurm.

Usage:
  ./submit.sh --workload <llm-d-comp|rl-sim-rate> --model <name> [options]

Options:
  --endpoint URL     vLLM base URL (default: http://127.0.0.1:8000)
  --tokenizer PATH   Tokenizer path/id (default: same as --model)
  --results DIR      Override results directory
  --dependency ID    Slurm job id to wait for (e.g. vLLM server job)
  --time HH:MM:SS    Slurm wall time (default: 08:00:00; rl-sim-rate uses 12:00:00)
  --run-mode MODE    docker (default) or pip
  --no-wait          Skip server health check

Examples:
  ./submit.sh --workload llm-d-comp --model zai-org/GLM-5.1-FP8 --endpoint http://127.0.0.1:8100
  ./submit.sh --workload rl-sim-rate --model zai-org/GLM-5.1-FP8 \
    --endpoint http://node001:8100 --time 12:00:00
  ./submit.sh --workload llm-d-comp --model zai-org/GLM-5.1-FP8 --dependency 12345
EOF
}

WORKLOAD=""
MODEL_NAME=""
SERVER_BASE_URL="http://127.0.0.1:8000"
TOKENIZER_PATH=""
RESULTS_DIR=""
DEPENDENCY=""
SLURM_TIME="08:00:00"
RUN_MODE="docker"
WAIT_FOR_SERVER="true"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --workload) WORKLOAD="$2"; shift 2 ;;
    --model) MODEL_NAME="$2"; shift 2 ;;
    --endpoint) SERVER_BASE_URL="$2"; shift 2 ;;
    --tokenizer) TOKENIZER_PATH="$2"; shift 2 ;;
    --results) RESULTS_DIR="$2"; shift 2 ;;
    --dependency) DEPENDENCY="$2"; shift 2 ;;
    --time) SLURM_TIME="$2"; shift 2 ;;
    --run-mode) RUN_MODE="$2"; shift 2 ;;
    --no-wait) WAIT_FOR_SERVER="false"; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown arg: $1"; usage; exit 1 ;;
  esac
done

if [[ -z "$WORKLOAD" || -z "$MODEL_NAME" ]]; then
  usage
  exit 1
fi

if [[ "$WORKLOAD" == "rl-sim-rate" && "$SLURM_TIME" == "08:00:00" ]]; then
  SLURM_TIME="12:00:00"
fi

export WORKLOAD MODEL_NAME SERVER_BASE_URL TOKENIZER_PATH RESULTS_DIR RUN_MODE WAIT_FOR_SERVER

DEP_ARGS=()
if [[ -n "$DEPENDENCY" ]]; then
  DEP_ARGS=(--dependency="afterok:${DEPENDENCY}")
fi

sbatch \
  "${DEP_ARGS[@]}" \
  --time="$SLURM_TIME" \
  --export=ALL,WORKLOAD,MODEL_NAME,SERVER_BASE_URL,TOKENIZER_PATH,RESULTS_DIR,RUN_MODE,WAIT_FOR_SERVER \
  "${SCRIPT_DIR}/run_inference_perf.slurm"
