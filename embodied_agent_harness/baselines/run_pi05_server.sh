#!/usr/bin/env bash
set -euo pipefail
RUA_ROOT="${RUA_PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "$RUA_ROOT"
export CUDA_VISIBLE_DEVICES="${RUA_GPU:-0}"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.30
export OMP_NUM_THREADS=4
export OPENPI_DATA_HOME="${OPENPI_DATA_HOME:-$RUA_ROOT/.cache/openpi}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
exec "$RUA_ROOT/.venv-pi05/bin/python" -u -m embodied_agent_harness.baselines.pi05_server \
  --source-root "$RUA_ROOT/vendor/openpi-robocasa" "$@"
