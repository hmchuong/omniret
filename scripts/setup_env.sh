#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="${VENV:-$ROOT_DIR/.venv}"
PYTHON_VERSION="${PYTHON_VERSION:-3.10.20}"
PYTORCH_INDEX="${PYTORCH_INDEX:-https://download.pytorch.org/whl/cu128}"
FLASH_ATTN_CUDA_ARCHS="${FLASH_ATTN_CUDA_ARCHS:-80}"

command -v uv >/dev/null || { echo "uv is required." >&2; exit 1; }

cd "$ROOT_DIR"
uv python install "$PYTHON_VERSION"
uv venv --clear --python "$PYTHON_VERSION" "$VENV"
uv pip install --python "$VENV/bin/python" --index-url "$PYTORCH_INDEX" \
  "torch==2.9.1+cu128" \
  "torchvision==0.24.1+cu128" \
  "torchcodec==0.9.1+cu128"
uv pip install --python "$VENV/bin/python" --editable ".[train]"
FLASH_ATTN_CUDA_ARCHS="$FLASH_ATTN_CUDA_ARCHS" \
  uv pip install --python "$VENV/bin/python" "flash-attn==2.8.3.post1" --no-build-isolation

env -u LD_LIBRARY_PATH "$VENV/bin/python" - <<'PY'
import sys

import accelerate
import deepspeed
import flash_attn
import flash_attn_2_cuda  # noqa: F401
import peft
import torch
import transformers
import torchvision

print("python", sys.version.split()[0])
print("torch", torch.__version__, "cuda", torch.version.cuda, "devices", torch.cuda.device_count())
print("torchvision", torchvision.__version__)
print("transformers", transformers.__version__)
print("accelerate", accelerate.__version__)
print("peft", peft.__version__)
print("deepspeed", deepspeed.__version__)
print("flash_attn", flash_attn.__version__)
if not torch.cuda.is_available():
    raise SystemExit("CUDA is not available from the training environment.")
PY

if ! command -v ffmpeg >/dev/null; then
  echo "warning: ffmpeg is not on PATH; torchcodec raw video decoding may need system FFmpeg shared libraries." >&2
fi
