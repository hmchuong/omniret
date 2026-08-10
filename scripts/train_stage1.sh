#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="${VENV:-$ROOT_DIR/.venv}"
TORCHRUN="${TORCHRUN:-$VENV/bin/torchrun}"
DATA_ROOT="${OMNIRET_HOME:-$ROOT_DIR/data}"
TRAIN_DATA_DIR="${TRAIN_DATA_DIR:-$DATA_ROOT/OmniRet-train-data}"
OUTPUT_DIR="${OUTPUT_DIR:-$ROOT_DIR/outputs/stage1}"
REPORT_TO="${REPORT_TO:-}"

GPUS="${GPUS:-4}"
TARGET_GLOBAL_BATCH="${TARGET_GLOBAL_BATCH:-2048}"
PER_DEVICE_BATCH="${PER_DEVICE_BATCH:-16}"
SUBBATCH_SIZE="${SUBBATCH_SIZE:-12}"
GRAD_ACCUM_STEPS="${GRAD_ACCUM_STEPS:-}"
SAVE_STEPS="${SAVE_STEPS:-100}"
ATTN_IMPLEMENTATION="${ATTN_IMPLEMENTATION:-flash_attention_2}"
DEEPSPEED_CONFIG="${DEEPSPEED_CONFIG:-$ROOT_DIR/configs/deepspeed_zero3_bf16.json}"

if [[ ! -x "$TORCHRUN" || ! -x "$VENV/bin/python" ]]; then
  echo "Training environment not found at ${VENV}. Run: bash scripts/setup_env.sh" >&2
  exit 1
fi
for name in train_pairs.jsonl candidate_index.sqlite media_index.sqlite; do
  required_path="$TRAIN_DATA_DIR/metadata/$name"
  if [[ ! -s "$required_path" ]]; then
    echo "Missing required Stage-1 data file: ${required_path}" >&2
    echo "Run: bash scripts/download.sh train" >&2
    exit 1
  fi
done

if command -v nvidia-smi >/dev/null; then
  LOCAL_GPUS="$(nvidia-smi --list-gpus | wc -l)"
  if (( LOCAL_GPUS < GPUS )); then
    echo "Need ${GPUS} GPUs, found ${LOCAL_GPUS}." >&2
    exit 1
  fi
fi
if [[ -z "$GRAD_ACCUM_STEPS" ]]; then
  denom=$((GPUS * PER_DEVICE_BATCH))
  if (( TARGET_GLOBAL_BATCH % denom != 0 )); then
    echo "TARGET_GLOBAL_BATCH must be divisible by GPUS * PER_DEVICE_BATCH." >&2
    exit 1
  fi
  GRAD_ACCUM_STEPS=$((TARGET_GLOBAL_BATCH / denom))
fi
if [[ -z "${MASTER_PORT:-}" ]]; then
  MASTER_PORT="$("$VENV/bin/python" - <<'PY'
import socket

with socket.socket() as sock:
    sock.bind(("", 0))
    print(sock.getsockname()[1])
PY
)"
fi

RUN_NAME="${RUN_NAME:-omniret-stage1-$(date -u +%Y%m%d-%H%M%S)}"
REPORT_ARGS=()
if [[ -n "$REPORT_TO" ]]; then
  REPORT_ARGS+=(--report-to "$REPORT_TO")
fi

cd "$ROOT_DIR"
exec "$TORCHRUN" --nproc_per_node="$GPUS" --master_port="$MASTER_PORT" -m omniret.train \
  --model-backend full \
  --stage 1 \
  --data-root "$DATA_ROOT" \
  --train-samples 0 \
  --max-steps -1 \
  --save-steps "$SAVE_STEPS" \
  --num-train-epochs "${NUM_TRAIN_EPOCHS:-1}" \
  --per-device-train-batch-size "$PER_DEVICE_BATCH" \
  --subbatch-size "$SUBBATCH_SIZE" \
  --gradient-accumulation-steps "$GRAD_ACCUM_STEPS" \
  --output-dir "$OUTPUT_DIR" \
  --run-name "$RUN_NAME" \
  --bf16 \
  --tf32 \
  --attn-implementation "$ATTN_IMPLEMENTATION" \
  --deepspeed "$DEEPSPEED_CONFIG" \
  "${REPORT_ARGS[@]}" \
  "$@"
