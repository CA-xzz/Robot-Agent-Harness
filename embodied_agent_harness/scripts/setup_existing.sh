#!/usr/bin/env bash
# Create a project-only overlay; do not install into the existing environment.
set -euo pipefail
RUA_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RUA_BASE_PYTHON="${RUA_BASE_PYTHON:?Set RUA_BASE_PYTHON to an existing compatible Python interpreter}"
RUA_UV="${RUA_UV:-uv}"
cd "$RUA_ROOT"
if [[ ! -x .venv/bin/python ]]; then
  "$RUA_UV" venv --python "$RUA_BASE_PYTHON" .venv
fi
RUA_BASE_SITE="$($RUA_BASE_PYTHON -c 'import sysconfig; print(sysconfig.get_path("purelib"))')"
RUA_PROJECT_SITE="$(.venv/bin/python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')"
printf '%s\n' "$RUA_BASE_SITE" > "$RUA_PROJECT_SITE/rua_shared_runtime.pth"
mkdir -p vendor models logs
if [[ ! -d vendor/robocasa/.git ]]; then
  git clone https://github.com/robocasa/robocasa.git vendor/robocasa
  git -C vendor/robocasa checkout 7bfc60c9d26c02506d4265cbe0e86b35e6e25d42
fi
if [[ ! -d vendor/robosuite/.git ]]; then
  git clone https://github.com/ARISE-Initiative/robosuite.git vendor/robosuite
  git -C vendor/robosuite checkout 5ce6643f3092639d08f7b0f90ed1c6a84f50552c
fi
printf '%s\n' "$RUA_ROOT/vendor/robosuite" "$RUA_ROOT/vendor/robocasa" > "$RUA_PROJECT_SITE/000_rua_sources.pth"
"$RUA_UV" pip install --python .venv/bin/python --no-deps wheel numpy==2.2.5 mujoco==3.3.1 qpsolvers==4.13.0 quadprog==0.1.14 pygame==2.6.1 hidapi==0.15.0
"$RUA_UV" pip install --python .venv/bin/python --no-deps --no-build-isolation -e vendor/robosuite -e vendor/robocasa
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
.venv/bin/python -m unittest discover -s embodied_agent_harness/tests -v
