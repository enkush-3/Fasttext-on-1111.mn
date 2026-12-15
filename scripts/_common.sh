#!/usr/bin/env bash
# Resolve PYTHON_BIN once for all FastText pipeline scripts.

if [[ -z "${PROJECT_ROOT:-}" ]]; then
  PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
fi
cd "$PROJECT_ROOT"

if [[ -n "${PYTHON_BIN:-}" ]]; then
  python_bin="$PYTHON_BIN"
elif [[ -n "${VIRTUAL_ENV:-}" && -x "${VIRTUAL_ENV}/bin/python" ]]; then
  python_bin="${VIRTUAL_ENV}/bin/python"
elif [[ -x /mnt/e/.venv/v3.13/bin/python ]]; then
  python_bin="/mnt/e/.venv/v3.13/bin/python"
elif [[ -x .venv/bin/python ]]; then
  python_bin=".venv/bin/python"
else
  python_bin="python3"
fi
export PYTHON_BIN="$python_bin"
export PYTHONUTF8=1
