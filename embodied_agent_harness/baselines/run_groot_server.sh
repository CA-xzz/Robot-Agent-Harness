#!/usr/bin/env bash
set -euo pipefail
RUA_ROOT="${RUA_PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "$RUA_ROOT"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 NO_ALBUMENTATIONS_UPDATE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" TOKENIZERS_PARALLELISM=false
if [[ -n "${RUA_GPU:-}" ]]; then
  export CUDA_VISIBLE_DEVICES="$RUA_GPU"
fi
exec "$RUA_ROOT/.venv-groot/bin/python" -u -m embodied_agent_harness.baselines.groot_server \
  --source-root "$RUA_ROOT/vendor/Isaac-GR00T" "$@"
