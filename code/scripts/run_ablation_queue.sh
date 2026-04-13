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
DATASETS=${DATASETS:-"Platinum,MdrDB,TKI-ABL1_from_MdrDB"}
SPLITS_DIR=${SPLITS_DIR:-data/splits}
QUEUE_LOG=${QUEUE_LOG:-results/ablation_queue.jsonl}
KSEED_BACKEND=${KSEED_BACKEND:-cache}
TEACHER_BACKEND=${TEACHER_BACKEND:-proxy}
ONLY_EXPS=${ONLY_EXPS:-""}

mkdir -p results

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

ACCELERATE_CMD=("$PYTHON_BIN" -m accelerate.commands.launch)

log_event () {
  local name=$1
  local status=$2
  local reason=${3:-""}
  local ts
  ts=$(date -Iseconds)
  printf '{"ts":"%s","name":"%s","status":"%s","reason":"%s"}\n' "$ts" "$name" "$status" "$reason" >> "$QUEUE_LOG"
}

ONLY_EXPS_LIST=()
if [[ -n "$ONLY_EXPS" ]]; then
  IFS=',' read -ra ONLY_EXPS_LIST <<< "$ONLY_EXPS"
fi

is_in_only () {
  local name=$1
  if [[ -z "$ONLY_EXPS" ]]; then
    return 0
  fi
  for item in "${ONLY_EXPS_LIST[@]}"; do
    if [[ "$item" == "$name" ]]; then
      return 0
    fi
  done
  return 1
}

has_arg () {
  local target=$1
  shift
  for arg in "$@"; do
    if [[ "$arg" == "$target" ]]; then
      return 0
    fi
  done
  return 1
}

get_arg_value () {
  local target=$1
  shift
  local arr=("$@")
  for ((i=0; i<${#arr[@]}; i++)); do
    if [[ "${arr[$i]}" == "$target" && $((i+1)) -lt ${#arr[@]} ]]; then
      echo "${arr[$((i+1))]}"
      return 0
    fi
  done
  return 1
}

# split checks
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

run_exp () {
  local base_name=$1
  shift
  local args=("$@")
  if ! is_in_only "$base_name"; then
    echo "[queue] skipping $base_name (not in ONLY_EXPS)"
    log_event "$base_name" "skipped" "not_in_only_exps"
    return 0
  fi
  local kseed_val
  kseed_val=$(get_arg_value --kseed "${args[@]}" || echo "1")
  local kseed_agg
  kseed_agg=$(get_arg_value --kseed_agg "${args[@]}" || echo "mean")
  local pose_mode
  pose_mode=$(get_arg_value --posebusters_mode "${args[@]}" || echo "off")
  local kseed_tag="kseed_off"
  local teacher_tag="teacher_off"
  local pb_tag="pb_${pose_mode}"

  if has_arg --use_kseed_cache "${args[@]}" || [[ "$kseed_val" -gt 1 ]]; then
    kseed_tag="kseed_${KSEED_BACKEND}K${kseed_val}_${kseed_agg}"
  fi
  if has_arg --use_teacher "${args[@]}"; then
    teacher_tag="teacher_${TEACHER_BACKEND}"
  fi

  local name="${base_name}__${kseed_tag}__${teacher_tag}__${pb_tag}"
  local out_dir="results/$name"
  local log_file="$out_dir/train.log"
  local teacher_path="data/teacher"
  local kseed_cache="data/cache_kseed"

  # infer teacher/kseed paths from args if provided
  for ((i=0; i<${#args[@]}; i++)); do
    if [[ "${args[$i]}" == "--teacher_path" && $((i+1)) -lt ${#args[@]} ]]; then
      teacher_path="${args[$((i+1))]}"
    fi
    if [[ "${args[$i]}" == "--kseed_cache_dir" && $((i+1)) -lt ${#args[@]} ]]; then
      kseed_cache="${args[$((i+1))]}"
    fi
  done

  if [[ -f "$out_dir/metrics.json" ]]; then
    echo "Found $out_dir/metrics.json, skipping."
    log_event "$name" "skipped" "metrics_exists"
    return 0
  fi

  if has_arg --use_teacher "${args[@]}"; then
    if [[ ! -e "$teacher_path" ]]; then
      echo "[queue] missing teacher path: $teacher_path (skipping $name)"
      log_event "$name" "skipped" "missing_teacher_path"
      return 0
    fi
  fi

  if has_arg --use_kseed_cache "${args[@]}"; then
    if [[ ! -d "$kseed_cache" ]]; then
      echo "[queue] missing kseed cache: $kseed_cache (skipping $name)"
      log_event "$name" "skipped" "missing_kseed_cache"
      return 0
    fi
  fi

  mkdir -p "$out_dir"
  log_event "$name" "start" ""
  echo "=== Running $name ===" | tee -a "$log_file"

  set +e
  "${ACCELERATE_CMD[@]}" --multi_gpu --num_processes "$NUM_GPUS" \
    src/train/train_ddg.py \
      --csv_dir data/raw \
      --datasets "$DATASETS" \
      --splits_dir "$SPLITS_DIR" \
      --cache_dir data/cache \
      --output_dir "$out_dir" \
      --exp_name "$name" \
      --exp_key "$name" \
      --batch_size "$BATCH_SIZE" \
      --epochs "$EPOCHS" \
      --kseed_backend "$KSEED_BACKEND" \
      --teacher_backend "$TEACHER_BACKEND" \
      "${args[@]}" 2>&1 | tee -a "$log_file"
  local rc=${PIPESTATUS[0]}
  set -e

  if [[ $rc -ne 0 ]]; then
    echo "[queue] $name failed with exit code $rc" | tee -a "$log_file"
    log_event "$name" "failed" "exit_$rc"
    return $rc
  fi

  log_event "$name" "done" ""
  return 0
}

# 8-way ablation queue
run_exp ddg_base
run_exp ddg_kseed --kseed 4 --kseed_agg mean --use_kseed_cache --kseed_cache_dir data/cache_kseed
run_exp ddg_teacher --use_teacher --teacher_path data/teacher --teacher_weight 0.2
run_exp ddg_pose_hard --posebusters_mode hard
run_exp ddg_pose_soft --posebusters_mode soft --posebusters_weight 0.1
run_exp ddg_kseed_teacher --kseed 4 --kseed_agg mean --use_kseed_cache --kseed_cache_dir data/cache_kseed --use_teacher --teacher_path data/teacher --teacher_weight 0.2
run_exp ddg_kseed_pose --kseed 4 --kseed_agg mean --use_kseed_cache --kseed_cache_dir data/cache_kseed --posebusters_mode hard
run_exp ddg_all --kseed 4 --kseed_agg mean --use_kseed_cache --kseed_cache_dir data/cache_kseed --use_teacher --teacher_path data/teacher --teacher_weight 0.2 --posebusters_mode soft --posebusters_weight 0.1

"$PYTHON_BIN" -m src.eval.report --results_dir results --out_csv results/ablation.csv
