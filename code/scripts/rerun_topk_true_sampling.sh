#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT_DIR"
export PYTHONNOUSERSITE=${PYTHONNOUSERSITE:-1}
export PYTHONPATH="${PYTHONPATH:-$ROOT_DIR}"

TOP_JSON=${TOP_JSON:-results/top_configs.json}
RESULTS_DIR=${RESULTS_DIR:-results}
OUT_DIR=${OUT_DIR:-results/true_sampling}
TRUE_KSEED_BACKEND=${TRUE_KSEED_BACKEND:-protenix}
TRUE_KSEED_CACHE_DIR=${TRUE_KSEED_CACHE_DIR:-data/cache_kseed_true}
TEACHER_BACKEND=${TEACHER_BACKEND:-boltz}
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

if [[ ! -f "$TOP_JSON" ]]; then
  echo "Missing $TOP_JSON. Run run_full_queue.sh first." >&2
  exit 1
fi

mkdir -p "$OUT_DIR"

TASKS=$("$PYTHON_BIN" - <<'PY'
import json
import os
from pathlib import Path
import yaml

results_dir = Path(os.environ.get("RESULTS_DIR", "results"))
top_json = Path(os.environ.get("TOP_JSON", "results/top_configs.json"))

top_keys = []
if top_json.exists():
    top = json.loads(top_json.read_text())
    if top:
        top_keys.append(top[0]["exp_key"])

base_key = None
for cfg_path in results_dir.rglob("config.yaml"):
    try:
        cfg = yaml.safe_load(cfg_path.read_text()) or {}
    except Exception:
        continue
    exp_key = cfg.get("exp_key") or cfg_path.parent.name
    if base_key is None and "base" in str(exp_key):
        base_key = exp_key

if base_key and base_key not in top_keys:
    top_keys.append(base_key)

for exp_key in top_keys:
    exp_dir = None
    cfg = None
    for cfg_path in results_dir.rglob("config.yaml"):
        try:
            _cfg = yaml.safe_load(cfg_path.read_text()) or {}
        except Exception:
            continue
        _key = _cfg.get("exp_key") or cfg_path.parent.name
        if _key == exp_key:
            exp_dir = cfg_path.parent
            cfg = _cfg
            break
    if exp_dir is None or cfg is None:
        continue
    ckpt = exp_dir / "best.pt"
    if not ckpt.exists():
        ckpt = exp_dir / "last.pt"
    if not ckpt.exists():
        continue
    train_csvs = ",".join(cfg.get("train_csvs", []))
    val_csvs = ",".join(cfg.get("val_csvs", []))
    test_csvs = ",".join(cfg.get("test_csvs", []))
    test_names = ",".join(cfg.get("test_names", []))
    dataset_col = cfg.get("dataset_col")
    kseed = cfg.get("kseed", 1)
    kseed_agg = cfg.get("kseed_agg", "mean")
    use_kseed_cache = bool(cfg.get("use_kseed_cache", False))
    dataset_token = bool(cfg.get("dataset_token", False))
    per_dataset_zscore = bool(cfg.get("per_dataset_label_zscore", False))
    dataset_weights = cfg.get("dataset_weights") or ""
    line = [
        exp_key,
        str(exp_dir),
        str(ckpt),
        train_csvs,
        val_csvs,
        test_csvs,
        test_names,
        dataset_col or "",
        str(kseed),
        kseed_agg,
        "1" if use_kseed_cache else "0",
        "1" if dataset_token else "0",
        "1" if per_dataset_zscore else "0",
        dataset_weights,
    ]
    print("|".join(line))
PY
)

if [[ -z "$TASKS" ]]; then
  echo "No runnable top configs found." >&2
  exit 0
fi

while IFS='|' read -r EXP_KEY EXP_DIR CKPT TRAIN_CSVS VAL_CSVS TEST_CSVS TEST_NAMES DATASET_COL KSEED KSEED_AGG USE_KSEED_CACHE USE_DATASET_TOKEN USE_ZSCORE DATASET_WEIGHTS; do
  [[ -z "$EXP_KEY" ]] && continue
  OUT_EXP="${OUT_DIR}/${EXP_KEY}"
  if [[ -f "${OUT_EXP}/metrics.json" ]]; then
    echo "Found ${OUT_EXP}/metrics.json, skipping ${EXP_KEY}."
    continue
  fi

  EXTRA_ARGS=()
  if [[ -n "$TRAIN_CSVS" ]]; then
    EXTRA_ARGS+=(--train_csv "$TRAIN_CSVS")
  fi
  if [[ -n "$VAL_CSVS" ]]; then
    EXTRA_ARGS+=(--val_csv "$VAL_CSVS")
  fi
  if [[ -n "$TEST_CSVS" ]]; then
    EXTRA_ARGS+=(--test_csvs "$TEST_CSVS")
  fi
  if [[ -n "$TEST_NAMES" ]]; then
    EXTRA_ARGS+=(--test_names "$TEST_NAMES")
  fi
  if [[ -n "$DATASET_COL" ]]; then
    EXTRA_ARGS+=(--dataset_col "$DATASET_COL")
  fi
  if [[ "$USE_DATASET_TOKEN" == "1" ]]; then
    EXTRA_ARGS+=(--dataset_token)
  fi
  if [[ "$USE_ZSCORE" == "1" ]]; then
    EXTRA_ARGS+=(--per_dataset_label_zscore)
  fi
  if [[ -n "$DATASET_WEIGHTS" ]]; then
    EXTRA_ARGS+=(--dataset_weights "$DATASET_WEIGHTS")
  fi

  if [[ "$USE_KSEED_CACHE" == "1" && "$KSEED" -gt 1 ]]; then
    if [[ ! -d "$TRUE_KSEED_CACHE_DIR" ]]; then
      echo "Missing true kseed cache dir $TRUE_KSEED_CACHE_DIR; skipping ${EXP_KEY}." >&2
      continue
    fi
    EXTRA_ARGS+=(--use_kseed_cache --kseed_cache_dir "$TRUE_KSEED_CACHE_DIR" --kseed "$KSEED" --kseed_agg "$KSEED_AGG")
  else
    EXTRA_ARGS+=(--kseed "$KSEED" --kseed_agg "$KSEED_AGG")
  fi

  echo "[true_sampling] Evaluating ${EXP_KEY} -> ${OUT_EXP}"
  "$PYTHON_BIN" -m src.train.train_ddg \
    --eval_only \
    --eval_ckpt "$CKPT" \
    --cache_dir data/cache \
    --output_dir "$OUT_EXP" \
    --exp_name "true_sampling__${EXP_KEY}" \
    --exp_key "true_sampling__${EXP_KEY}" \
    --kseed_backend "$TRUE_KSEED_BACKEND" \
    --teacher_backend "$TEACHER_BACKEND" \
    "${EXTRA_ARGS[@]}" \
    2>&1 | tee "$OUT_EXP/train.log"
done <<< "$TASKS"

"$PYTHON_BIN" -m src.eval.report --results_dir "$OUT_DIR" --out_csv results/ablation_true_sampling.csv --format long
