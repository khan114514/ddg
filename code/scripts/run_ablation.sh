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
EPOCHS=${EPOCHS:-20}
DATASETS=${DATASETS:-"Platinum,MdrDB,TKI-ABL1"}
SPLITS_DIR=${SPLITS_DIR:-data/splits}
KSEED_BACKEND=${KSEED_BACKEND:-cache}
TEACHER_BACKEND=${TEACHER_BACKEND:-proxy}
PYTHON_BIN=${PYTHON_BIN:-python}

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

HAS_PB=0
if command -v bust >/dev/null 2>&1; then
  HAS_PB=1
fi
if [[ "$HAS_PB" -eq 1 ]]; then
  PB_READY=$("$PYTHON_BIN" - <<'PY'
from pathlib import Path
import torch

cache_dir = Path("data/cache")
if not cache_dir.exists():
    print(0)
    raise SystemExit
total = 0
ready = 0
for p in cache_dir.glob("*.pt"):
    try:
        payload = torch.load(p, map_location="cpu")
        meta = (payload.get("graph") or {}).get("meta", {})
    except Exception:
        continue
    total += 1
    sp = meta.get("protein_path")
    lp = meta.get("ligand_path")
    src = (meta.get("ligand_pose_source") or "").lower()
    # Ignore synthetic fallback poses for PB readiness.
    if src.startswith("rdkit_"):
        continue
    if sp and lp and Path(str(sp)).exists() and Path(str(lp)).exists():
        ready += 1
ratio = (ready / total) if total else 0.0
print(1 if ratio >= 0.01 else 0)
PY
)
  if [[ "$PB_READY" != "1" ]]; then
    HAS_PB=0
    echo "PoseBusters auto-disabled: usable (protein_path, ligand_path) ratio in data/cache is <1%." >&2
  fi
fi

run_exp () {
  local base_name=$1
  shift
  local args=("$@")
  local kseed_val=1
  local kseed_agg=mean
  local pose_mode=off
  for ((i=0; i<${#args[@]}; i++)); do
    if [[ "${args[$i]}" == "--kseed" && $((i+1)) -lt ${#args[@]} ]]; then
      kseed_val="${args[$((i+1))]}"
    fi
    if [[ "${args[$i]}" == "--kseed_agg" && $((i+1)) -lt ${#args[@]} ]]; then
      kseed_agg="${args[$((i+1))]}"
    fi
    if [[ "${args[$i]}" == "--posebusters_mode" && $((i+1)) -lt ${#args[@]} ]]; then
      pose_mode="${args[$((i+1))]}"
    fi
  done
  local kseed_tag="kseed_off"
  local teacher_tag="teacher_off"
  local pb_tag="pb_${pose_mode}"
  if printf '%s\n' "${args[@]}" | grep -q -- "--use_kseed_cache" || [[ "$kseed_val" -gt 1 ]]; then
    kseed_tag="kseed_${KSEED_BACKEND}K${kseed_val}_${kseed_agg}"
  fi
  if printf '%s\n' "${args[@]}" | grep -q -- "--use_teacher"; then
    teacher_tag="teacher_${TEACHER_BACKEND}"
  fi
  local name="${base_name}__${kseed_tag}__${teacher_tag}__${pb_tag}"

  echo "=== Running $name ==="
  if [[ -f "results/$name/metrics.json" ]]; then
    echo "Found results/$name/metrics.json, skipping."
    return 0
  fi
  accelerate launch --multi_gpu --num_processes "$NUM_GPUS" \
    src/train/train_ddg.py \
      --csv_dir data/raw \
      --datasets "$DATASETS" \
      --splits_dir "$SPLITS_DIR" \
      --cache_dir data/cache \
      --output_dir "results/$name" \
      --exp_name "$name" \
      --exp_key "$name" \
      --batch_size "$BATCH_SIZE" \
      --epochs "$EPOCHS" \
      --kseed_backend "$KSEED_BACKEND" \
      --teacher_backend "$TEACHER_BACKEND" \
      "$@"
}

# 8-way ablation
run_exp ddg_base
run_exp ddg_kseed --kseed 4 --kseed_agg mean --use_kseed_cache --kseed_cache_dir data/cache_kseed
run_exp ddg_teacher --use_teacher --teacher_path data/teacher --teacher_weight 0.2
if [[ "$HAS_PB" -eq 1 ]]; then
  run_exp ddg_pose_hard --posebusters_mode hard
  run_exp ddg_pose_soft --posebusters_mode soft --posebusters_weight 0.1
fi
run_exp ddg_kseed_teacher --kseed 4 --kseed_agg mean --use_kseed_cache --kseed_cache_dir data/cache_kseed --use_teacher --teacher_path data/teacher --teacher_weight 0.2
if [[ "$HAS_PB" -eq 1 ]]; then
  run_exp ddg_kseed_pose --kseed 4 --kseed_agg mean --use_kseed_cache --kseed_cache_dir data/cache_kseed --posebusters_mode hard
  run_exp ddg_all --kseed 4 --kseed_agg mean --use_kseed_cache --kseed_cache_dir data/cache_kseed --use_teacher --teacher_path data/teacher --teacher_weight 0.2 --posebusters_mode soft --posebusters_weight 0.1
else
  run_exp ddg_all --kseed 4 --kseed_agg mean --use_kseed_cache --kseed_cache_dir data/cache_kseed --use_teacher --teacher_path data/teacher --teacher_weight 0.2
fi

python -m src.eval.report --results_dir results --out_csv results/ablation.csv
