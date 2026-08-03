# inference-perf Slurm Harness

Slurm-ready packaging of [kubernetes-sigs/inference-perf](https://github.com/kubernetes-sigs/inference-perf) workloads originally written for Kubernetes / llm-d (Cohere validation profiles).

The core harness is **client-only**: it runs the inference-perf load generator against an
already-running vLLM (or OpenAI-compatible) endpoint. The one exception is
`sbatch_1p2d_cohere_parity.slurm`, which also brings up a disaggregated server — see
[Site-specific job](#site-specific-job).

## What was converted

| K8s / llm-d concept | Slurm equivalent |
|---|---|
| `AUTO` model / URL / tokenizer / storage | `MODEL_NAME`, `SERVER_BASE_URL`, `TOKENIZER_PATH`, `RESULTS_DIR` |
| Helm ConfigMap | `scripts/render_config.sh` |
| inference-perf K8s Job | `run_inference_perf.slurm` |
| In-cluster service DNS | `http://<host>:<port>` |

## Layout

```
inference-perf-slurm/
├── README.md
├── submit.sh                       # convenience sbatch wrapper
├── run_inference_perf.slurm        # main Slurm job (client-only)
├── sbatch_1p2d_cohere_parity.slurm # site-specific: 1P2D server + both workloads
├── configs/
│   ├── llm-d-comp.yaml.in          # 15 QPS × 120s, 8k in / 1k out
│   ├── rl-sim-rate.yaml.in         # 0.03→0.15 QPS sweep, 96k in / 32k out
│   └── rl-sim-rate-3stage.yaml.in  # first 3 stages only (0.03/0.06/0.09)
├── scripts/
│   ├── render_config.sh            # ${VAR} substitution into a workload template
│   ├── wait_for_server.sh          # waits for a real completion, not just a health 200
│   ├── discover_model.sh           # resolves the served model id (two sources)
│   ├── make_tokenizer_shim.sh      # transformers-v4-compatible GLM-5.1 tokenizer
│   ├── patch_handshake_timeout.sh  # per-node vLLM handshake-timeout patch
│   └── diag_longctx.py             # long-context correctness / TPOT / concurrency probe
├── examples/
│   └── env.example
└── originals/                      # source K8s YAML for reference
    ├── llm-d-comp.yaml
    └── rl-sim-rate.yaml
```

## Prerequisites

- Slurm cluster with `sbatch`
- A running inference server (vLLM, llm-d router, etc.)
- **Docker** (default `RUN_MODE=docker`) or **pip** (`RUN_MODE=pip`)
- For gated hub models: `HF_TOKEN` in environment (not needed for local model paths)
- Shared path for logs (default: `/shared_inference/$USER/inference-perf`)

## Quick start

```bash
cd inference-perf-slurm
cp examples/env.example .env   # edit paths/token as needed
source .env

# Sanity benchmark (short) — server must already be up
./submit.sh \
  --workload llm-d-comp \
  --model AUTO \
  --endpoint "http://127.0.0.1:30000"

# Long-context rate sweep (allow 12h+ wall time)
./submit.sh \
  --workload rl-sim-rate \
  --model AUTO \
  --endpoint "http://<server-host>:30000" \
  --time 12:00:00
```

## Model id resolution

`MODEL_NAME` must **byte-match** what the server serves, or every request 404s. Set
`MODEL_NAME=AUTO` to resolve it at runtime; `scripts/discover_model.sh` tries two sources
in order:

1. `GET /v1/models` — works for a plain vLLM server.
2. `served_model_name=` in the worker logs — **required for MoRIIO disaggregation**, whose
   Rust `vllm-router` proxies `/v1/completions` but does *not* implement `/v1/models`.
   Source 2 needs `SERVER_LOG_DIR` pointing at the directory holding
   `prefill_NODE*.log` / `decode_NODE*.log`.

Disagg launchers typically serve the model under its filesystem path (e.g.
`/mnt/m2m_nobackup/models_blog/GLM-5.1-FP8`), while single-node launchers pass
`--served-model-name`. Don't hardcode either; use `AUTO`.

## Chaining after a vLLM server job

```bash
SERVER_JOB=$(sbatch --parsable /path/to/your/vllm_server.slurm)
./submit.sh \
  --workload llm-d-comp \
  --model AUTO \
  --endpoint "http://${SERVER_HOST}:30000" \
  --dependency "$SERVER_JOB"
```

Note the dependency is `after:`, not `afterok:` — a serving job never completes, so
`afterok` would block the client forever.

## Workloads

### `llm-d-comp`
- Constant rate **15 QPS** for **120s** (1800 requests)
- Tokens: **8000** input, **1000** output (fixed)
- Quick sanity / regression check

### `rl-sim-rate`
- Constant-rate sweep **0.03 → 0.15 QPS**, ~65 minutes of staged load
- Tokens: **96000** input, **32000** output (fixed)

### `rl-sim-rate-3stage`
- First three stages only (**0.03 / 0.06 / 0.09 QPS**, 900s each, 162 requests)
- Same `base_seed: 42`, so it draws the identical request stream as the full sweep and
  stays directly comparable to it

All three are **open-loop** and **non-streaming** (matching the customer configs), so
TTFT and ITL are `null` in the results — only end-to-end latency is observable.

## Environment variables

| Variable | Default | Description |
|---|---|---|
| `WORKLOAD` | `llm-d-comp` | `llm-d-comp`, `rl-sim-rate`, `rl-sim-rate-3stage` |
| `MODEL_NAME` | *(required)* | Model id, local path, or `AUTO` to discover at runtime |
| `SERVER_BASE_URL` | `http://127.0.0.1:8000` | Root URL; inference-perf appends `/v1/...` |
| `SERVER_LOG_DIR` | — | Worker-log dir; needed for `AUTO` behind a router without `/v1/models` |
| `TOKENIZER_PATH` | same as model | Local dirs are auto-mounted into the container |
| `REQUEST_TIMEOUT` | `1800` | Client-side abort, seconds. 1800 = Cohere parity |
| `RESULTS_DIR` | auto under `RESULTS_BASE` | Output directory |
| `RESULTS_BASE` | `/shared_inference/$USER/inference-perf` | Base results path |
| `HF_HOME` | `${HOME}/.cache/huggingface` | HF cache mount |
| `HF_TOKEN` | — | Gated hub models only |
| `RUN_MODE` | `docker` | `docker` or `pip` |
| `INFERENCE_PERF_IMAGE` | `quay.io/inference-perf/inference-perf:latest` | Pin by digest for reproducibility |
| `WAIT_FOR_SERVER` | `true` | Probe a real completion before load |
| `MAX_WAIT_SECS` | `5400` | Disagg cold bring-up can take 40–60 min |

## Results

Each run writes to `$RESULTS_DIR`:

- `rendered_config.yaml` — the config this harness rendered and passed to inference-perf
- `config.yaml` — inference-perf's own config dump (it writes this itself)
- `stdout.log` — benchmark output
- `run_metadata.yaml` — job metadata, including the resolved image digest
- `summary_lifecycle_metrics.json`, `stage_N_lifecycle_metrics.json`,
  `per_request_lifecycle_metrics.json`

The rendered config is deliberately **not** named `config.yaml`: it is bind-mounted
read-only, and inference-perf saves a report under that name, so sharing the name makes
the save fail with `Read-only file system` after the run has already finished.

## Gotchas worth knowing

- **`request_timeout` is a client-side abort.** The server keeps generating; the client
  just stops waiting. Failed requests report `prompt_len = 0` and contribute zero tokens
  to throughput even though they consumed real GPU work.
- **`achieved_rate` is a dispatch rate, not a completion rate.** In an open-loop test it
  can report 15.29 QPS on a run that actually retired 0.85 req/s. Use
  `successes.throughput.requests_per_sec` for the retired rate.
- **`total_tokens_per_sec` divides by the full benchmark window**, including the drain
  tail, so it is very sensitive to `request_timeout`. Don't compare throughput across
  different timeout settings without renormalizing from the per-request data.
- **`ignore_eos: true` on random-token input means the benchmark cannot detect wrong
  output.** Verify correctness separately — `scripts/diag_longctx.py` does needle
  retrieval for this reason.

## Long-context diagnostic

`scripts/diag_longctx.py` answers what a timed-out sweep cannot:

```bash
python3 scripts/diag_longctx.py \
  --base-url http://127.0.0.1:30000 \
  --model "$(SERVER_LOG_DIR=/path/to/logs SERVER_BASE_URL=http://127.0.0.1:30000 scripts/discover_model.sh)" \
  --tokenizer /path/to/tokenizer \
  --ctx 96000 --out diag.json
```

Three sections: needle retrieval across a context ladder (correctness), decode rate
measured by **slope** across two output lengths so fixed prefill cost cancels, and
concurrency scaling. Runs in ~15 min against a warm server.

## Site-specific job

`sbatch_1p2d_cohere_parity.slurm` brings up a 1P2D disaggregated GLM-5.1-FP8 deployment
and runs both workloads against it, with the load generator inside the same job to avoid
cross-job dependency and cross-node reachability problems. Set `MODE=diag` to run the
long-context diagnostic instead of the sweep.

It depends on cluster-local paths that are **not** in this repo (an xPyD launcher overlay,
a staged Recipe 9 image tar, and a model directory), so treat it as a worked example
rather than something portable.

## Local test (no Slurm)

```bash
export MODEL_NAME="test-model"
export SERVER_BASE_URL="http://127.0.0.1:8000"
export RESULTS_DIR="/tmp/inference-perf-test"
export WAIT_FOR_SERVER=false

./scripts/render_config.sh configs/llm-d-comp.yaml.in /tmp/rendered_config.yaml
# docker or pip run inference-perf --config_file /tmp/rendered_config.yaml
```

## Adding a new workload

1. Copy a template: `configs/my-workload.yaml.in`
2. Use `${MODEL_NAME}`, `${SERVER_BASE_URL}`, `${TOKENIZER_PATH}`, `${RESULTS_DIR}`,
   `${REQUEST_TIMEOUT}`
3. Register in `run_inference_perf.slurm` → `WORKLOAD_FILES` map
4. Add to `submit.sh` usage text

## References

- [inference-perf](https://github.com/kubernetes-sigs/inference-perf)
- [inference-perf config docs](https://github.com/kubernetes-sigs/inference-perf/blob/main/docs/config.md)
- [llm-d-benchmark workload profiles](https://github.com/llm-d/llm-d-benchmark/tree/main/workload/profiles/inference-perf)

## License

Harness scripts: internal AMD use. inference-perf upstream is Apache-2.0.
