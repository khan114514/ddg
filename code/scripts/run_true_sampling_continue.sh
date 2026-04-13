#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT_DIR"

export PYTHONNOUSERSITE=1
export PATH=/home/cc/miniforge/envs/lp_ddg/bin:$PATH
export PROTENIX_EXTRA_ARGS="${PROTENIX_EXTRA_ARGS:---model_name protenix_tiny_default_v0.5.0 --use_default_params true --sample 1}"

PYTHON_BIN=/home/cc/miniforge/envs/lp_ddg/bin/python

echo "[continue] build protenix inputs for MdrDB_test"
$PYTHON_BIN scripts/build_protenix_inputs.py --csv_path data/splits/MdrDB_test.csv --out_dir data/inputs/protenix --resume || true

echo "[continue] build kseed cache for MdrDB_test"
$PYTHON_BIN scripts/build_kseed_cache.py --csv_path data/splits/MdrDB_test.csv --backend protenix --k 8 --input_json_dir data/inputs/protenix --out_dir data/cache_kseed_true --resume || true

echo "[continue] build protenix inputs for TKI_test"
$PYTHON_BIN scripts/build_protenix_inputs.py --csv_path data/splits/TKI-ABL1_from_MdrDB_test.csv --out_dir data/inputs/protenix --resume || true

echo "[continue] build kseed cache for TKI_test"
$PYTHON_BIN scripts/build_kseed_cache.py --csv_path data/splits/TKI-ABL1_from_MdrDB_test.csv --backend protenix --k 8 --input_json_dir data/inputs/protenix --out_dir data/cache_kseed_true --resume || true

echo "[continue] run eval true_sampling_k8"
bash scripts/eval_true_sampling_k8.sh

