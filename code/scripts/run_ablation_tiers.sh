#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT_DIR"

# Tier definitions (override via env or CLI)
TIER1_EXPS=${TIER1_EXPS:-"ddg_kseed,ddg_kseed_teacher,ddg_kseed_pose,ddg_all"}
TIER2_EXPS=${TIER2_EXPS:-"ddg_teacher,ddg_pose_soft,ddg_pose_hard"}
RUN_TRUE_SAMPLING=${RUN_TRUE_SAMPLING:-1}
RUN_MDR_FIX=${RUN_MDR_FIX:-0}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --tier1_exps)
      TIER1_EXPS="$2"
      shift 2
      ;;
    --tier2_exps)
      TIER2_EXPS="$2"
      shift 2
      ;;
    --run_true_sampling)
      RUN_TRUE_SAMPLING="$2"
      shift 2
      ;;
    --run_mdr_fix)
      RUN_MDR_FIX="$2"
      shift 2
      ;;
    *)
      echo "Unknown arg: $1" >&2
      exit 1
      ;;
  esac
done

export PYTHONNOUSERSITE=${PYTHONNOUSERSITE:-1}
export PYTHONPATH="$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}"

echo "[tier1] rerun core kseed-related ablations: $TIER1_EXPS"
ONLY_EXPS="$TIER1_EXPS" bash scripts/run_ablation_queue.sh

echo "[tier2] rerun teacher/pose ablations: $TIER2_EXPS"
ONLY_EXPS="$TIER2_EXPS" bash scripts/run_ablation_queue.sh

if [[ "$RUN_MDR_FIX" == "1" ]]; then
  echo "[tier2b] mdr_fix group"
  bash scripts/run_ablation_full.sh --groups mdr_fix
fi

if [[ "$RUN_TRUE_SAMPLING" == "1" ]]; then
  echo "[tier3] true_sampling eval-only rerun"
  bash scripts/rerun_true_sampling.sh
fi
