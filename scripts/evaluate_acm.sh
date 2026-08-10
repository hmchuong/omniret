#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="${VENV:-$ROOT_DIR/.venv}"
PYTHON="${PYTHON:-$VENV/bin/python}"
if [[ ! -x "$PYTHON" ]]; then
  echo "Environment not found at $VENV. Run: bash scripts/setup_env.sh" >&2
  exit 1
fi
ARGS=("$@")
if [[ -n "${GPUS:-}" ]]; then
  ARGS=(--gpus "$GPUS" "$@")
fi
cd "$ROOT_DIR"
exec "$PYTHON" -m omniret.evaluate_acm "${ARGS[@]}"
