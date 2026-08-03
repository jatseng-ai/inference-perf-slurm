#!/usr/bin/env bash
# Convenience wrapper to submit inference-perf Slurm jobs.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

usage() {
  cat <<'EOF'
Submit an inference-perf benchmark on Slurm.

Usage:
  ./submit.sh --workload <llm-d-comp|rl-sim-rate|rl-sim-rate-3stage> --model <name> [options]

Options:
  --endpoint URL     vLLM base URL (default: http://127.0.0.1:8000)
  --tokenizer PATH   Tokenizer path/id (default: same as --model)
  --results DIR      Override results directory
  --dependency ID    Slurm job to wait for (e.g. vLLM server job). A bare job id
                     becomes "after:<id>" so the client starts alongside a
                     long-running server. Pass "type:id" to override.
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

if [[ "$WORKLOAD" == rl-sim-rate* && "$SLURM_TIME" == "08:00:00" ]]; then
  SLURM_TIME="12:00:00"
fi

export WORKLOAD MODEL_NAME SERVER_BASE_URL TOKENIZER_PATH RESULTS_DIR RUN_MODE WAIT_FOR_SERVER

DEP_ARGS=()
if [[ -n "$DEPENDENCY" ]]; then
  # A vLLM server job stays running for the whole serving window, so `afterok`
  # (wait for successful completion) would hold the client until the server is
  # already gone. `after` starts the client once the server job begins;
  # wait_for_server.sh then blocks until the endpoint actually answers.
  if [[ "$DEPENDENCY" == *:* ]]; then
    DEP_ARGS=(--dependency="$DEPENDENCY")   # caller supplied an explicit type
  else
    DEP_ARGS=(--dependency="after:${DEPENDENCY}")
  fi
fi

# Slurm will not create the --output/--error directory itself; if it is missing
# the job fails at launch with no log to explain why.
mkdir -p "${RESULTS_BASE:-/shared_inference/${USER}/inference-perf}"

sbatch \
  "${DEP_ARGS[@]}" \
  --time="$SLURM_TIME" \
  --export=ALL,WORKLOAD,MODEL_NAME,SERVER_BASE_URL,TOKENIZER_PATH,RESULTS_DIR,RUN_MODE,WAIT_FOR_SERVER \
  "${SCRIPT_DIR}/run_inference_perf.slurm"
