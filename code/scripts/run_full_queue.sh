#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT_DIR"
export PYTHONNOUSERSITE=${PYTHONNOUSERSITE:-1}
export PYTHONPATH="$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}"

PYTHON_BIN=${PYTHON_BIN:-""}
if [[ -z "$PYTHON_BIN" ]]; then
  if command -v python >/dev/null 2>&1; then
    PYTHON_BIN=$(command -v python)
  elif [[ -x "$ROOT_DIR/.conda/bin/python" ]]; then
    PYTHON_BIN="$ROOT_DIR/.conda/bin/python"
  elif [[ -x "$HOME/miniforge/envs/lp_ddg/bin/python" ]]; then
    PYTHON_BIN="$HOME/miniforge/envs/lp_ddg/bin/python"
  elif [[ -x "$HOME/miniforge3/envs/lp_ddg/bin/python" ]]; then
    PYTHON_BIN="$HOME/miniforge3/envs/lp_ddg/bin/python"
  elif [[ -x "$HOME/miniconda3/envs/lp_ddg/bin/python" ]]; then
    PYTHON_BIN="$HOME/miniconda3/envs/lp_ddg/bin/python"
  fi
fi

if [[ -z "$PYTHON_BIN" ]]; then
  echo "Python not found. Activate your env or set PYTHON_BIN." >&2
  exit 1
fi

BIN_DIR=$(dirname "$PYTHON_BIN")
export PATH="$BIN_DIR:$PATH"

DATASETS=${DATASETS:-"Platinum,MdrDB,TKI-ABL1_from_MdrDB"}
KSEED_K=${KSEED_K:-1}
KSEED_BACKEND=${KSEED_BACKEND:-cache}
TEACHER_BACKEND=${TEACHER_BACKEND:-proxy}

mkdir -p results

log_step () {
  local msg=$1
  printf "\n[%s] %s\n" "$(date -Iseconds)" "$msg" | tee -a results/full_queue.log
}

IFS=',' read -ra DS_ARR <<< "$DATASETS"

log_step "Step 1: Build Boltz WT/Mut inputs"
for ds in "${DS_ARR[@]}"; do
  ds_trim=$(echo "$ds" | xargs)
  "$PYTHON_BIN" scripts/build_boltz_inputs.py --dataset "$ds_trim" --resume --use_templates \
    2>&1 | tee -a results/full_queue.log
done

if [[ "$KSEED_BACKEND" == "protenix" ]]; then
  log_step "Step 1b: Build Protenix inputs"
  for ds in "${DS_ARR[@]}"; do
    ds_trim=$(echo "$ds" | xargs)
    "$PYTHON_BIN" scripts/build_protenix_inputs.py --dataset "$ds_trim" --resume \
      2>&1 | tee -a results/full_queue.log
  done
fi

log_step "Step 2: Build K-seed cache (backend=$KSEED_BACKEND, k=$KSEED_K)"
KSEED_INPUT_DIR="data/inputs/wt"
if [[ "$KSEED_BACKEND" == "protenix" ]]; then
  KSEED_INPUT_DIR="data/inputs/protenix"
fi
for ds in "${DS_ARR[@]}"; do
  ds_trim=$(echo "$ds" | xargs)
  "$PYTHON_BIN" scripts/build_kseed_cache.py --dataset "$ds_trim" --backend "$KSEED_BACKEND" \
    --k "$KSEED_K" --input_json_dir "$KSEED_INPUT_DIR" --cache_dir data/cache --resume \
    2>&1 | tee -a results/full_queue.log
done

log_step "Step 3: Generate Boltz teacher predictions"
for ds in "${DS_ARR[@]}"; do
  ds_trim=$(echo "$ds" | xargs)
  "$PYTHON_BIN" scripts/gen_teacher_boltz.py --dataset "$ds_trim" \
    --wt_input_dir data/inputs/wt --mut_input_dir data/inputs/mut --backend "$TEACHER_BACKEND" --resume \
    2>&1 | tee -a results/full_queue.log
done

log_step "Step 4: Run ablation queue"
NUM_GPUS=${NUM_GPUS:-4} BATCH_SIZE=${BATCH_SIZE:-4} EPOCHS=${EPOCHS:-20} DATASETS="$DATASETS" \
  KSEED_BACKEND="$KSEED_BACKEND" TEACHER_BACKEND="$TEACHER_BACKEND" \
  bash scripts/run_ablation_queue.sh 2>&1 | tee -a results/full_queue.log

log_step "Step 5: Post-run summary"
"$PYTHON_BIN" -m src.eval.report --results_dir results --out_csv results/ablation_full.csv --format long \
  --summary_csv results/ablation_summary.csv --top_configs_json results/top_configs.json \
  2>&1 | tee -a results/full_queue.log
