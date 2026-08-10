#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="${VENV:-$ROOT_DIR/.venv}"
TORCHRUN="${TORCHRUN:-$VENV/bin/torchrun}"
DATA_ROOT="${OMNIRET_HOME:-$ROOT_DIR/data}"
TRAIN_DATA_DIR="${TRAIN_DATA_DIR:-$DATA_ROOT/OmniRet-train-data}"
OUTPUT_DIR="${OUTPUT_DIR:-$ROOT_DIR/outputs/stage2}"
REPORT_TO="${REPORT_TO:-}"
STAGE1_CHECKPOINT="${STAGE1_CHECKPOINT:-}"

GPUS="${GPUS:-8}"
TARGET_GLOBAL_BATCH="${TARGET_GLOBAL_BATCH:-3072}"
PER_DEVICE_BATCH="${PER_DEVICE_BATCH:-192}"
SUBBATCH_SIZE="${SUBBATCH_SIZE:-48}"
GRAD_ACCUM_STEPS="${GRAD_ACCUM_STEPS:-}"
MAX_STEPS="${MAX_STEPS:-6000}"
SAVE_STEPS="${SAVE_STEPS:-100}"
ATTN_IMPLEMENTATION="${ATTN_IMPLEMENTATION:-flash_attention_2}"
DEEPSPEED_CONFIG="${DEEPSPEED_CONFIG:-$ROOT_DIR/configs/deepspeed_zero3_bf16.json}"

ARGS=("$@")
for ((i = 0; i < ${#ARGS[@]}; i++)); do
  case "${ARGS[$i]}" in
    --stage1-checkpoint)
      if ((i + 1 >= ${#ARGS[@]})); then
        echo "--stage1-checkpoint requires a value." >&2
        exit 1
      fi
      STAGE1_CHECKPOINT="${ARGS[$((i + 1))]}"
      ;;
    --stage1-checkpoint=*) STAGE1_CHECKPOINT="${ARGS[$i]#--stage1-checkpoint=}" ;;
  esac
done
if [[ -z "$STAGE1_CHECKPOINT" ]]; then
  echo "Stage 2 requires --stage1-checkpoint PATH." >&2
  exit 1
fi
if [[ ! -x "$TORCHRUN" || ! -x "$VENV/bin/python" ]]; then
  echo "Training environment not found at ${VENV}. Run: bash scripts/setup_env.sh" >&2
  exit 1
fi
for name in train_pairs.jsonl candidate_index.sqlite media_index.sqlite; do
  required_path="$TRAIN_DATA_DIR/metadata/$name"
  if [[ ! -s "$required_path" ]]; then
    echo "Missing required Stage-2 data file: ${required_path}" >&2
    echo "Run: bash scripts/download.sh train" >&2
    exit 1
  fi
done
if ! find "$TRAIN_DATA_DIR" -path '*/media_shard_*/*.parquet' -type f -print -quit | grep -q .; then
  echo "Missing OmniRet media parquet files under ${TRAIN_DATA_DIR}." >&2
  exit 1
fi

CHECKPOINT_WEIGHT=""
if [[ -f "$STAGE1_CHECKPOINT" && -s "$STAGE1_CHECKPOINT" ]]; then
  case "$(basename "$STAGE1_CHECKPOINT")" in
    model.safetensors|pytorch_model.bin|omniret.pt) CHECKPOINT_WEIGHT="$STAGE1_CHECKPOINT" ;;
  esac
elif [[ -d "$STAGE1_CHECKPOINT" ]]; then
  CHECKPOINT_WEIGHT="$(find "$STAGE1_CHECKPOINT" -maxdepth 1 -type f \
    \( -name model.safetensors -o -name pytorch_model.bin -o -name omniret.pt \) \
    -size +0c -print -quit)"
fi
if [[ -z "$CHECKPOINT_WEIGHT" ]]; then
  echo "Missing Stage-1 model checkpoint in: ${STAGE1_CHECKPOINT}" >&2
  exit 1
fi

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

RUN_NAME="${RUN_NAME:-omniret-stage2-$(date -u +%Y%m%d-%H%M%S)}"
REPORT_ARGS=()
if [[ -n "$REPORT_TO" ]]; then
  REPORT_ARGS+=(--report-to "$REPORT_TO")
fi

cd "$ROOT_DIR"
exec "$TORCHRUN" --nproc_per_node="$GPUS" --master_port="$MASTER_PORT" -m omniret.train \
  --model-backend full \
  --stage 2 \
  --stage1-checkpoint "$STAGE1_CHECKPOINT" \
  --data-root "$DATA_ROOT" \
  --train-samples 0 \
  --max-steps "$MAX_STEPS" \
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
