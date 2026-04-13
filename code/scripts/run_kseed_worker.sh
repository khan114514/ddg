#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 2 ]]; then
  echo "Usage: $0 <worker_id> <gpu_id>" >&2
  exit 1
fi

WORKER_ID="$1"
GPU_ID="$2"

ROOT_DIR=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT_DIR"

export PYTHONNOUSERSITE=1
export PATH=/home/cc/miniforge/envs/lp_ddg/bin:$PATH
export CUDA_VISIBLE_DEVICES="$GPU_ID"
export PROTENIX_EXTRA_ARGS="${PROTENIX_EXTRA_ARGS:---model_name protenix_tiny_default_v0.5.0 --use_default_params true --sample 1}"

PYTHON_BIN=/home/cc/miniforge/envs/lp_ddg/bin/python
FILTER_FILE="data/tmp_pending/worker${WORKER_ID}.txt"

if [[ ! -f "$FILTER_FILE" ]]; then
  echo "Missing filter file: $FILTER_FILE" >&2
  exit 1
fi

$PYTHON_BIN scripts/build_kseed_cache.py \
  --csv_path data/splits/MdrDB_test.csv \
  --backend protenix \
  --k 8 \
  --input_json_dir data/inputs/protenix \
  --out_dir data/cache_kseed_true \
  --resume \
  --only_sample_ids_file "$FILTER_FILE"

$PYTHON_BIN scripts/build_kseed_cache.py \
  --csv_path data/splits/TKI-ABL1_from_MdrDB_test.csv \
  --backend protenix \
  --k 8 \
  --input_json_dir data/inputs/protenix \
  --out_dir data/cache_kseed_true \
  --resume \
  --only_sample_ids_file "$FILTER_FILE"
