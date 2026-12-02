#!/usr/bin/env bash
set -euo pipefail
RUA_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$RUA_ROOT"
exec "$RUA_ROOT/.venv/bin/python" -u -m embodied_agent_harness.scripts.download_assets --robocasa "$RUA_ROOT/vendor/robocasa" "$@"
