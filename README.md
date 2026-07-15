# inference-perf Slurm Harness

Slurm-ready packaging of [kubernetes-sigs/inference-perf](https://github.com/kubernetes-sigs/inference-perf) workloads originally written for Kubernetes / llm-d (Cohere validation profiles).

This repo is **client-only**: it runs the inference-perf load generator against an already-running vLLM (or OpenAI-compatible) endpoint. It does not deploy model servers.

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
├── submit.sh                  # convenience sbatch wrapper
├── run_inference_perf.slurm   # main Slurm job
├── configs/
│   ├── llm-d-comp.yaml.in     # 15 QPS × 120s, 8k in / 1k out
│   └── rl-sim-rate.yaml.in    # 0.03→0.15 QPS sweep, 96k in / 32k out
├── scripts/
│   ├── render_config.sh
│   └── wait_for_server.sh
├── examples/
│   └── env.example
└── originals/                 # source K8s YAML for reference
    ├── llm-d-comp.yaml
    └── rl-sim-rate.yaml
```

## Prerequisites

- Slurm cluster with `sbatch`
- A running inference server (vLLM, llm-d router, etc.)
- **Docker** (default `RUN_MODE=docker`) or **pip** (`RUN_MODE=pip`)
- For gated models: `HF_TOKEN` in environment
- Shared path for logs (default: `/shared_inference/$USER/inference-perf`)

## Quick start

```bash
cd inference-perf-slurm
cp examples/env.example .env   # edit paths/token as needed
source .env

# Sanity benchmark (short) — GLM-5.1-FP8 server must already be up
./submit.sh \
  --workload llm-d-comp \
  --model "zai-org/GLM-5.1-FP8" \
  --endpoint "http://127.0.0.1:8100"

# Long-context rate sweep (allow ~12h wall time)
./submit.sh \
  --workload rl-sim-rate \
  --model "zai-org/GLM-5.1-FP8" \
  --endpoint "http://<server-host>:8100" \
  --time 12:00:00
```

## Chaining after a vLLM server job

```bash
SERVER_JOB=$(sbatch --parsable /path/to/your/vllm_server.slurm)
./submit.sh \
  --workload llm-d-comp \
  --model "$MODEL_NAME" \
  --endpoint "http://${SERVER_HOST}:8000" \
  --dependency "$SERVER_JOB"
```

## Workloads

### `llm-d-comp`

- Constant rate: **15 QPS** for **120s**
- Tokens: **8000** input, **1000** output (fixed)
- Good for quick sanity / regression checks

### `rl-sim-rate`

- Constant rate sweep: **0.03 → 0.15 QPS** over ~65 minutes of staged load
- Tokens: **96000** input, **32000** output (fixed)
- `request_timeout: 1800s` per request
- Plan **12+ hours** Slurm wall time including long requests

## Environment variables

| Variable | Default | Description |
|---|---|---|
| `WORKLOAD` | `llm-d-comp` | `llm-d-comp` or `rl-sim-rate` |
| `MODEL_NAME` | *(required)* | HF model id or local path |
| `SERVER_BASE_URL` | `http://127.0.0.1:8000` | OpenAI-compatible base URL |
| `TOKENIZER_PATH` | same as model | Tokenizer for metrics |
| `RESULTS_DIR` | auto under `RESULTS_BASE` | Output directory |
| `RESULTS_BASE` | `/shared_inference/$USER/inference-perf` | Base results path |
| `HF_HOME` | `/home/amd-shared-home/.cache/huggingface` | HF cache mount |
| `HF_TOKEN` | — | For gated models |
| `RUN_MODE` | `docker` | `docker` or `pip` |
| `INFERENCE_PERF_IMAGE` | `quay.io/inference-perf/inference-perf:latest` | Docker image |
| `WAIT_FOR_SERVER` | `true` | Health-check before benchmark |

## Results

Each run writes to `$RESULTS_DIR`:

- `config.yaml` — rendered inference-perf config
- `stdout.log` — benchmark output
- `run_metadata.yaml` — job metadata
- JSON lifecycle reports from inference-perf (under storage path)

## Local test (no Slurm)

```bash
export MODEL_NAME="test-model"
export SERVER_BASE_URL="http://127.0.0.1:8000"
export RESULTS_DIR="/tmp/inference-perf-test"
export WAIT_FOR_SERVER=false

./scripts/render_config.sh configs/llm-d-comp.yaml.in /tmp/config.yaml
# docker or pip run inference-perf --config_file /tmp/config.yaml
```

## Adding a new workload

1. Copy a template: `configs/my-workload.yaml.in`
2. Use `${MODEL_NAME}`, `${SERVER_BASE_URL}`, `${TOKENIZER_PATH}`, `${RESULTS_DIR}`
3. Register in `run_inference_perf.slurm` → `WORKLOAD_FILES` map
4. Add to `submit.sh` usage text

## References

- [inference-perf](https://github.com/kubernetes-sigs/inference-perf)
- [inference-perf config docs](https://github.com/kubernetes-sigs/inference-perf/blob/main/docs/config.md)
- [llm-d-benchmark workload profiles](https://github.com/llm-d/llm-d-benchmark/tree/main/workload/profiles/inference-perf)

## License

Harness scripts: internal AMD use. inference-perf upstream is Apache-2.0.
