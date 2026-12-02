#!/usr/bin/env bash
set -euo pipefail
RUA_ROOT="${RUA_PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "$RUA_ROOT"
if [[ -f .env ]]; then
  set -a
  source .env
  set +a
fi
if [[ -n "${RUA_GPU:-}" ]]; then
  export CUDA_VISIBLE_DEVICES="$RUA_GPU"
  export MUJOCO_EGL_DEVICE_ID="$RUA_GPU"
fi
source "$RUA_ROOT/embodied_agent_harness/scripts/env.sh"
export HF_HUB_OFFLINE=1
if [[ -n "${RUA_SOURCE_ROOT:-}" ]]; then
  exec "$RUA_ROOT/.venv/bin/python" -u -c 'import os, sys; sys.path.insert(0, os.environ["RUA_SOURCE_ROOT"]); from embodied_agent_harness.evaluation.evaluate import main; main()' "$@"
fi
exec "$RUA_ROOT/.venv/bin/python" -u -m embodied_agent_harness.evaluation.evaluate "$@"
