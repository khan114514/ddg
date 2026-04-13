#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT_DIR"
export PYTHONNOUSERSITE=${PYTHONNOUSERSITE:-1}
export PYTHONPATH="$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING=${TORCH_NCCL_ASYNC_ERROR_HANDLING:-1}
export TORCH_NCCL_BLOCKING_WAIT=${TORCH_NCCL_BLOCKING_WAIT:-1}
export NCCL_TIMEOUT=${NCCL_TIMEOUT:-1800}

NUM_GPUS=${NUM_GPUS:-4}
BATCH_SIZE=${BATCH_SIZE:-4}
EPOCHS=${EPOCHS:-40}
EXP_NAME=${EXP_NAME:-ddg_platinum_mdrdb_tki}
RESUME=${RESUME:-false}
DATASETS=${DATASETS:-"Platinum,MdrDB,TKI-ABL1"}
SPLITS_DIR=${SPLITS_DIR:-data/splits}

CMD=(
  accelerate launch --multi_gpu --num_processes "$NUM_GPUS" \
    src/train/train_ddg.py \
      --csv_dir data/raw \
      --datasets "$DATASETS" \
      --splits_dir "$SPLITS_DIR" \
      --cache_dir data/cache \
      --output_dir "results/$EXP_NAME" \
      --batch_size "$BATCH_SIZE" \
      --epochs "$EPOCHS"
)

if [[ -f "results/$EXP_NAME/metrics.json" ]]; then
  echo "Found results/$EXP_NAME/metrics.json, skipping."
  exit 0
fi

IFS=',' read -ra DS_ARR <<< "$DATASETS"
for ds in "${DS_ARR[@]}"; do
  ds_trim=$(echo "$ds" | xargs)
  if [[ ! -f "$SPLITS_DIR/${ds_trim}_train.csv" || ! -f "$SPLITS_DIR/${ds_trim}_val.csv" ]]; then
    ds_lower=$(echo "$ds_trim" | tr '[:upper:]' '[:lower:]')
    if [[ ! -f "$SPLITS_DIR/${ds_lower}_train.csv" || ! -f "$SPLITS_DIR/${ds_lower}_val.csv" ]]; then
      echo "Missing split CSVs for $ds_trim in $SPLITS_DIR. Run scripts/make_ddg_splits.py first." >&2
      exit 1
    fi
  fi
done

if [[ "$RESUME" == "true" ]]; then
  CMD+=(--resume)
fi

echo "Running: ${CMD[*]}"
"${CMD[@]}"
