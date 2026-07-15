#!/usr/bin/env bash
# Render an inference-perf *.yaml.in template for Slurm runs.
# Replaces K8s/llm-d "AUTO" and ${VAR} placeholders with runtime values.
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: render_config.sh <template.yaml.in> <output.yaml>

Required environment variables:
  MODEL_NAME          HuggingFace model id or local model path
  SERVER_BASE_URL     OpenAI-compatible endpoint (e.g. http://127.0.0.1:8000)

Optional environment variables:
  TOKENIZER_PATH      Defaults to MODEL_NAME
  RESULTS_DIR         Defaults to ./results

Example:
  export MODEL_NAME="CohereLabs/c4ai-command-r7b-12-2024"
  export SERVER_BASE_URL="http://127.0.0.1:8000"
  export RESULTS_DIR="/shared_inference/$USER/inference-perf/job123"
  ./render_config.sh configs/llm-d-comp.yaml.in /tmp/llm-d-comp.yaml
EOF
}

if [[ $# -ne 2 ]]; then
  usage
  exit 1
fi

TEMPLATE="$1"
OUTPUT="$2"

: "${MODEL_NAME:?MODEL_NAME is required}"
: "${SERVER_BASE_URL:?SERVER_BASE_URL is required}"

export TOKENIZER_PATH="${TOKENIZER_PATH:-$MODEL_NAME}"
export RESULTS_DIR="${RESULTS_DIR:-./results}"

mkdir -p "$RESULTS_DIR"

sed \
  -e "s|\${MODEL_NAME}|${MODEL_NAME}|g" \
  -e "s|\${SERVER_BASE_URL}|${SERVER_BASE_URL}|g" \
  -e "s|\${TOKENIZER_PATH}|${TOKENIZER_PATH}|g" \
  -e "s|\${RESULTS_DIR}|${RESULTS_DIR}|g" \
  "$TEMPLATE" > "$OUTPUT"

echo "Rendered config: $OUTPUT"
echo "  model:      $MODEL_NAME"
echo "  endpoint:   $SERVER_BASE_URL"
echo "  tokenizer:  $TOKENIZER_PATH"
echo "  results:    $RESULTS_DIR"
