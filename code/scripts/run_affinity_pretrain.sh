#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT_DIR"
export PYTHONNOUSERSITE=${PYTHONNOUSERSITE:-1}
export PYTHONPATH="$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}"

NUM_GPUS=${NUM_GPUS:-4}
BATCH_SIZE=${BATCH_SIZE:-8}
EPOCHS=${EPOCHS:-30}
EXP_NAME=${EXP_NAME:-affinity_lp_pdbbind}
RESUME=${RESUME:-false}

resolve_csv() {
  python - <<"PY"
import glob
import sys
patterns = sys.argv[1:]
files = []
for pat in patterns:
    files += glob.glob(pat)
if not files:
    print("")
    sys.exit(0)
files = sorted(files)
print(files[0])
PY "$@"
}

TRAIN_CSV=${TRAIN_CSV:-$(resolve_csv "data/raw/*LP-PDBBind*Train*.csv" "data/raw/*lp-pdbbind*train*.csv")}
VAL_CSV=${VAL_CSV:-$(resolve_csv "data/raw/*LP-PDBBind*Validation*.csv" "data/raw/*lp-pdbbind*val*.csv")}
TEST_CSV=${TEST_CSV:-$(resolve_csv "data/raw/*LP-PDBBind*Test*.csv" "data/raw/*lp-pdbbind*test*.csv")}

if [[ -z "$TRAIN_CSV" || -z "$VAL_CSV" || -z "$TEST_CSV" ]]; then
  echo "Could not resolve LP-PDBBind CSVs. Set TRAIN_CSV/VAL_CSV/TEST_CSV manually." >&2
  exit 1
fi

if [[ -f "results/$EXP_NAME/metrics.json" ]]; then
  echo "Found results/$EXP_NAME/metrics.json, skipping."
  exit 0
fi

CMD=(
  accelerate launch --multi_gpu --num_processes "$NUM_GPUS" \
    src/train/train_affinity.py \
      --train_csv "$TRAIN_CSV" \
      --val_csv "$VAL_CSV" \
      --test_csv "$TEST_CSV" \
      --cache_dir data/cache \
      --output_dir "results/$EXP_NAME" \
      --batch_size "$BATCH_SIZE" \
      --epochs "$EPOCHS"
)

if [[ "$RESUME" == "true" ]]; then
  CMD+=(--resume)
fi

echo "Running: ${CMD[*]}"
"${CMD[@]}"
