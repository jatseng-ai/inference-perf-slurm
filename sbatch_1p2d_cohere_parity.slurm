#!/bin/bash
# =============================================================================
# Cohere-parity inference-perf runs against a 1P2D GLM-5.1-FP8 disagg deployment
# on the Recipe 9 (AITER v0.1.17-longctx / good-CK) image.
#
# The load generator runs INSIDE this job rather than as a chained second job:
# it is CPU-only, sits on the router node, and this removes both the cross-job
# --dependency ordering problem and any cross-node reachability concern.
#
# Topology: 3 nodes = 1 prefill + 2 decode, 8 GPUs each = 24 GPUs.
#   This is TP=1 / DP=8 / EP=8 per role (wideEP), NOT tensor parallel. Cohere's
#   1P2D is 12 GPUs at TP=4, so this matches their prefill:decode RATIO only --
#   per-GPU normalisation is required before comparing any number to theirs.
#
# Workloads (both byte-parity with the customer configs, verified against the
# upstream pydantic schema):
#   1. llm-d-comp          15 QPS x 120s, 8000/1000
#   2. rl-sim-rate-3stage  0.03/0.06/0.09 QPS x 900s each, 96000/32000
#      (first 3 stages only = the window Cohere actually shared)
#
# Submit:
#   sbatch /home/jatseng/inference-perf-slurm/sbatch_1p2d_cohere_parity.slurm
# =============================================================================
#SBATCH --job-name=glm_1p2d_cohere_parity
#SBATCH --partition=amd-rccl
#SBATCH --nodes=3
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:8
#SBATCH --switches=1
#SBATCH --time=16:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --exclude=useocpm2m-097-095,useocpm2m-097-099,useocpm2m-097-114,useocpm2m-097-119,useocpm2m-097-135,useocpm2m-097-142
#SBATCH --output=/shared_inference/jatseng/inference-perf/sbatch-%j.out
#SBATCH --error=/shared_inference/jatseng/inference-perf/sbatch-%j.err

set -u
HARNESS=/home/jatseng/inference-perf-slurm
SCRIPT_DIR=/shared_inference/jatseng/model_blog_logs/glm-4p4d/scripts
OVERLAY=/shared_inference/jatseng/model_blog_logs/glm-4p4d/mad_overlay
cd "$OVERLAY" || { echo "cannot cd to $OVERLAY"; exit 1; }

# ---- Recipe 9 image (own copy; mdeopuja's tar is mode 600) ------------------
BASE_IMAGE=glm5.1-fp8-disagg:mi300x-fromscratch-aiter017
export IMAGE_TAR=/shared_inference/jatseng/model_blog_logs/docker_images/glm5.1-fp8-disagg-mi300x-recipe9.tar
# Recipe 9 ships 837f39d260d8 = as-built b40790c86736 + the handshake fix. Prefer
# the shipped id when a node already has it: re-deriving it ourselves via docker
# commit yields a DIFFERENT image id per node and needless provenance drift.
# Fall back to as-built + our own patch only where the shipped id is absent.
SHIPPED_IMAGE_ID=837f39d260d8
export WANT_IMAGE_ID="${WANT_IMAGE_ID:-b40790c86736}"
PATCHED_IMAGE=glm5.1-fp8-disagg:mi300x-fromscratch-aiter017-hs
export VLLM_HANDSHAKE_TIMEOUT_MINS=30

export GLM_SKIP_PATCHERS=1
export SKIP_RUNTIME_PATCH=1
export PROXY_TYPE=vllm_router
export VLLM_GCN_ARCH=gfx942
export AITER_BATON_TIMEOUT=1800
export LOG_WAIT_TIMEOUT_SECONDS=9000
export MODEL_LOCAL_DIR=/shared_inference/models_blog
export MORIIO_DEFER_TIMEOUT="${MORIIO_DEFER_TIMEOUT:-7200}"
export VLLM_MORIIO_DEFERRED_TIMEOUT_S="${VLLM_MORIIO_DEFERRED_TIMEOUT_S:-7200}"
export VLLM_MORIIO_TRANSFER_TIMEOUT_S="${VLLM_MORIIO_TRANSFER_TIMEOUT_S:-7200}"
# 16 GiB. Restating the models.yaml/moriio.sh default explicitly, NOT a tuning
# change -- keep it equal to the default so this stays comparable to Recipe 9.
export MORI_SHMEM_HEAP_SIZE="${MORI_SHMEM_HEAP_SIZE:-17179869184}"

# Hold the deployment open across: ~60 min cold bring-up + 2 min llm-d-comp load
# + 45 min of staged rl-sim-rate load + a tail bounded by the 1800 s timeout.
export KEEPALIVE_MINS="${KEEPALIVE_MINS:-600}"

LOGDIR=/shared_inference/jatseng/inference-perf/${SLURM_JOB_ID}
RESULTS_ROOT="$LOGDIR"
export LOG_PATH=/shared_inference/jatseng/inference-perf
mkdir -p "$LOGDIR"

ENDPOINT="http://127.0.0.1:30000"
TAG="cohere_parity_1p2d"

echo "=== staging Recipe 9 image on all 3 nodes (job $SLURM_JOB_ID) ==="
srun --overlap --ntasks-per-node=1 bash -c '
  have=$(docker images -q "'"$BASE_IMAGE"'" 2>/dev/null | head -c12)
  if [ "$have" = "'"$SHIPPED_IMAGE_ID"'" ]; then
    echo "[$(hostname -s)] image ok ('"$SHIPPED_IMAGE_ID"' = Recipe 9 shipped, handshake fix included)"
    exit 0
  fi
  if [ "$have" != "'"$WANT_IMAGE_ID"'" ]; then
    echo "[$(hostname -s)] have=[$have] want='"$WANT_IMAGE_ID"'; loading from tar..."
    docker load -i "'"$IMAGE_TAR"'" >/dev/null 2>&1 || echo "[$(hostname -s)] LOAD_FAILED"
  fi
  got=$(docker images -q "'"$BASE_IMAGE"'" 2>/dev/null | head -c12)
  if [ "$got" = "'"$WANT_IMAGE_ID"'" ]; then echo "[$(hostname -s)] image ok ($got)";
  else echo "[$(hostname -s)] IMAGE-MISMATCH: got ${got:-<none>} want '"$WANT_IMAGE_ID"'"; fi' \
  2>&1 | tee "$LOGDIR/image_provenance.log"

if grep -q "IMAGE-MISMATCH\|LOAD_FAILED" "$LOGDIR/image_provenance.log"; then
  echo "ERROR: image staging failed on at least one node; aborting." >&2
  exit 1
fi

# Only re-derive the patch where the shipped image is absent. If every node has
# 837f39d260d8 we run the Recipe 9 artifact itself, with no provenance drift.
if grep -q "Recipe 9 shipped" "$LOGDIR/image_provenance.log" \
   && ! grep -q "want=" "$LOGDIR/image_provenance.log"; then
  echo "=== all nodes carry the shipped Recipe 9 image; skipping handshake patch ==="
  export DOCKER_IMAGE_NAME="$BASE_IMAGE"
else
  echo "=== applying handshake-timeout patch on all nodes (job $SLURM_JOB_ID) ==="
  srun --overlap --ntasks-per-node=1 \
    bash "${HARNESS}/scripts/patch_handshake_timeout.sh" "$BASE_IMAGE" "$PATCHED_IMAGE" \
    2>&1 | tee "$LOGDIR/handshake_patch.log"

  if grep -q "ERROR" "$LOGDIR/handshake_patch.log"; then
    echo "ERROR: handshake patch failed; aborting rather than risking a DP-rendezvous hang." >&2
    exit 1
  fi
  export DOCKER_IMAGE_NAME="$PATCHED_IMAGE"
fi
echo "=== serving image: ${DOCKER_IMAGE_NAME} ==="
export IMAGE="$DOCKER_IMAGE_NAME"

echo "=== pre-launch cleanup (job $SLURM_JOB_ID) ==="
srun --overlap --ntasks-per-node=1 bash -c '
  ids=$(docker ps -aq --filter name=container_GLM-5.1-FP8 2>/dev/null); [ -n "$ids" ] && docker rm -f $ids >/dev/null 2>&1
  ids=$(docker ps -aq --filter name=glm_'"$TAG"' 2>/dev/null); [ -n "$ids" ] && docker rm -f $ids >/dev/null 2>&1
  for p in 36473 36367 13345 8405 61005 61555 9711 30000; do fuser -k -n tcp "$p" >/dev/null 2>&1 || true; done
  docker run --rm -v /tmp:/tmp --entrypoint bash "'"$IMAGE"'" -c "rm -f /tmp/vllm_cache*/aiter_jit/build/lock_* /tmp/vllm_cache*/*/aiter_jit/build/lock_* 2>/dev/null; true" >/dev/null 2>&1 || true
  echo "[$(hostname -s)] cleanup done"'

echo "=== launching 1P2D keepalive hold (job $SLURM_JOB_ID) ==="
bash "${SCRIPT_DIR}/run_one_config_overlay.sh" 1 2 "$TAG" keepalive &
KA_PID=$!
echo "keepalive launcher pid=$KA_PID"

teardown() {
  echo "=== teardown (job $SLURM_JOB_ID) ==="
  kill "$KA_PID" >/dev/null 2>&1 || true
  srun --overlap --ntasks-per-node=1 bash -c '
    for n in glm_'"$TAG"' container_GLM-5.1-FP8; do
      ids=$(docker ps -aq --filter name=$n 2>/dev/null); [ -n "$ids" ] && docker rm -f $ids >/dev/null 2>&1; done
    true' >/dev/null 2>&1 || true
}
trap teardown EXIT

# ---- wait until the router serves a real completion -------------------------
# /v1/models answers long before any worker can emit a token, so the probe
# insists on an actual completion. Cold bring-up runs 40-60 min.
echo "=== waiting for ${ENDPOINT} readiness (job $SLURM_JOB_ID) ==="
export SERVER_BASE_URL="$ENDPOINT"
export MAX_WAIT_SECS=7200
# The vllm-router proxies /v1/completions but does not implement /v1/models, so
# the served id has to come from served_model_name= in the worker logs instead.
export SERVER_LOG_DIR="$LOGDIR"
if ! PROBE_MODEL="" "${HARNESS}/scripts/wait_for_server.sh"; then
  echo "SERVER NOT READY -- tailing bring-up logs:" >&2
  tail -40 "$LOGDIR"/prefill_NODE0.log "$LOGDIR"/decode_NODE1.log "$LOGDIR"/decode_NODE2.log 2>/dev/null
  exit 1
fi

SERVED="$("${HARNESS}/scripts/discover_model.sh")"
echo "=== served model id: ${SERVED} ==="

# ---- benchmark env ----------------------------------------------------------
# MODEL_NAME stays AUTO: the launcher prefers node-local /mnt/m2m_nobackup over
# /shared_inference, so the served id is not knowable until the server is up.
export MODEL_NAME=AUTO
# 3600s, up from Cohere's 1800. A 32000-token generation needs ~2970 s at Recipe
# 9's 92-95 ms/tok, so 1800 aborts every 96k/32k request before it can finish and
# reports 0% completion regardless of load. This is a KNOWN, deliberate parity
# break -- record it alongside any number produced from these runs.
export REQUEST_TIMEOUT=3600
export TOKENIZER_PATH=/shared_inference/jatseng/inference-perf/tokenizer-glm51
export HF_HOME="${HOME}/.cache/huggingface"
export RUN_MODE=docker
export INFERENCE_PERF_IMAGE="quay.io/inference-perf/inference-perf@sha256:9864833154382871ca34acc271749915937f91d6e0f17e487385a596321a79be"
export WAIT_FOR_SERVER=false   # proven ready above

run_workload() {
  local wl="$1"
  echo ""
  echo "############################################################"
  echo "### inference-perf workload: ${wl}  ($(date -u '+%F %T UTC'))"
  echo "############################################################"
  WORKLOAD="$wl" RESULTS_DIR="${RESULTS_ROOT}/${wl}" \
    bash "${HARNESS}/run_inference_perf.slurm" || echo "WARNING: ${wl} exited rc=$?"
}

# MODE=diag measures what a timed-out sweep cannot tell us: whether 96k output is
# even coherent on this image, the true ms/token at 96k, and how decode degrades
# with concurrency. ~15 min, versus 3 h for a sweep that may again report 0%.
if [[ "${MODE:-sweep}" == "diag" ]]; then
  echo ""
  echo "############################################################"
  echo "### long-context diagnostic  ($(date -u '+%F %T UTC'))"
  echo "############################################################"
  mkdir -p "${RESULTS_ROOT}/diag"
  docker run --rm --network host \
    --cpus="${SLURM_CPUS_PER_TASK:-16}" \
    -v "${HARNESS}/scripts/diag_longctx.py:/diag.py:ro" \
    -v "${TOKENIZER_PATH}:${TOKENIZER_PATH}:ro" \
    -v "${RESULTS_ROOT}/diag:/out" \
    --entrypoint python3 "$INFERENCE_PERF_IMAGE" /diag.py \
      --base-url "$ENDPOINT" \
      --model "$SERVED" \
      --tokenizer "$TOKENIZER_PATH" \
      --ctx 96000 \
      --timeout "$REQUEST_TIMEOUT" \
      --out /out/diag_results.json \
    2>&1 | tee "${RESULTS_ROOT}/diag/diag.log"
else
  run_workload llm-d-comp
  run_workload rl-sim-rate-3stage
fi

echo ""
echo "=== ALL BENCHMARKS COMPLETE (job $SLURM_JOB_ID) ==="
echo "Results root: ${RESULTS_ROOT}"
find "$RESULTS_ROOT" \( -name '*.json' -o -name 'config.yaml' -o -name 'run_metadata.yaml' -o -name 'stdout.log' \) 2>/dev/null | sort
