#!/usr/bin/env bash
set -euo pipefail
RUA_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$RUA_ROOT"
RUA_PYTHON="${RUA_PYTHON:-python3.11}"
"$RUA_PYTHON" -c 'import sys, platform; assert sys.version_info[:2] == (3, 11) and sys.platform == "linux" and platform.machine() == "x86_64", "Use Linux x86_64 and Python 3.11 for the pinned CUDA environment"'
if [[ ! -x .venv/bin/python ]]; then
  "$RUA_PYTHON" -m venv .venv
fi
.venv/bin/python -m pip install --no-deps -r requirements/runtime-linux-cu126.txt
.venv/bin/python -m embodied_agent_harness.scripts.setup_sources
.venv/bin/python -m pip install --no-deps --no-build-isolation -e vendor/robosuite -e vendor/robocasa -e .
source embodied_agent_harness/scripts/env.sh
.venv/bin/python -m embodied_agent_harness.scripts.check_environment
