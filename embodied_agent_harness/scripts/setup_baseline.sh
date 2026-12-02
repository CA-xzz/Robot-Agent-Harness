#!/usr/bin/env bash
set -euo pipefail
RUA_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$RUA_ROOT"
RUA_BACKEND="${1:?Usage: setup_baseline.sh groot|pi05}"
case "$RUA_BACKEND" in groot|pi05) ;; *) echo "Choose groot or pi05" >&2; exit 2 ;; esac
RUA_PYTHON="${RUA_PYTHON:-python3.11}"
RUA_ENV=".venv-$RUA_BACKEND"
"$RUA_PYTHON" -m venv "$RUA_ENV"
"$RUA_ENV/bin/python" -m pip install --no-deps -r "requirements/$RUA_BACKEND-linux-cu126.txt"
if [[ "$RUA_BACKEND" == groot ]]; then
  MAX_JOBS="${MAX_JOBS:-4}" "$RUA_ENV/bin/python" -m pip install --no-deps --no-build-isolation flash-attn==2.7.4.post1
fi
.venv/bin/python -m embodied_agent_harness.scripts.setup_sources --include-baselines
