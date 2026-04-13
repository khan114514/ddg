#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT_DIR"

export PYTHONNOUSERSITE=${PYTHONNOUSERSITE:-1}
export PYTHONPATH="$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}"

RESULTS_DIR=${RESULTS_DIR:-results}
OUT_DIR=${OUT_DIR:-results/true_sampling}
TRUE_KSEED_BACKEND=${TRUE_KSEED_BACKEND:-protenix}
TRUE_KSEED_CACHE_DIR=${TRUE_KSEED_CACHE_DIR:-data/cache_kseed_true}
INPUT_JSON_DIR=${INPUT_JSON_DIR:-}
K_LIST=${K_LIST:-"4,8"}
EXP_KEY=${EXP_KEY:-""}
CKPT=${CKPT:-""}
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

mkdir -p "$OUT_DIR"

TASK=$("$PYTHON_BIN" - <<'PY'
import os
from pathlib import Path
import yaml

results_dir = Path(os.environ.get("RESULTS_DIR", "results"))
exp_key = os.environ.get("EXP_KEY", "")
ckpt_override = os.environ.get("CKPT", "")

cfg = None
ckpt = None

if ckpt_override:
    ckpt = Path(ckpt_override)
    if not ckpt.exists():
        print("")
        raise SystemExit

for cfg_path in results_dir.rglob("config.yaml"):
    try:
        _cfg = yaml.safe_load(cfg_path.read_text()) or {}
    except Exception:
        continue
    _key = _cfg.get("exp_key") or cfg_path.parent.name
    if exp_key:
        if _key == exp_key:
            cfg = _cfg
            if ckpt is None:
                ckpt = cfg_path.parent / "best.pt"
                if not ckpt.exists():
                    ckpt = cfg_path.parent / "last.pt"
            break
    else:
        if "base" in str(_key):
            cfg = _cfg
            if ckpt is None:
                ckpt = cfg_path.parent / "best.pt"
                if not ckpt.exists():
                    ckpt = cfg_path.parent / "last.pt"
            break

if cfg is None or ckpt is None or not ckpt.exists():
    print("")
    raise SystemExit

train_csvs = ",".join(cfg.get("train_csvs", []))
val_csvs = ",".join(cfg.get("val_csvs", []))
test_csvs = ",".join(cfg.get("test_csvs", []))
test_names = ",".join(cfg.get("test_names", []))

fields = [
    str(ckpt),
    train_csvs,
    val_csvs,
    test_csvs,
    test_names,
    cfg.get("dataset_col") or "",
    cfg.get("kseed_agg", "mean"),
    "1" if cfg.get("dataset_token") else "0",
    "1" if cfg.get("per_dataset_label_zscore") else "0",
    cfg.get("dataset_weights") or "",
]
print("|".join(fields))
PY
)

if [[ -z "$TASK" ]]; then
  echo "No base experiment config found. Provide CKPT or EXP_KEY." >&2
  exit 0
fi

IFS='|' read -r CKPT_PATH TRAIN_CSVS VAL_CSVS TEST_CSVS TEST_NAMES DATASET_COL KSEED_AGG USE_DATASET_TOKEN USE_ZSCORE DATASET_WEIGHTS <<< "$TASK"

if [[ -z "$TEST_CSVS" ]]; then
  echo "No test CSVs found in config; skipping true sampling." >&2
  exit 0
fi

if [[ -z "$INPUT_JSON_DIR" ]]; then
  if [[ "$TRUE_KSEED_BACKEND" == "protenix" ]]; then
    INPUT_JSON_DIR="data/inputs/protenix"
  else
    INPUT_JSON_DIR="data/inputs/wt"
  fi
fi

IFS=',' read -ra K_ARRAY <<< "$K_LIST"
MAX_K=0
for k in "${K_ARRAY[@]}"; do
  if [[ "$k" -gt "$MAX_K" ]]; then
    MAX_K="$k"
  fi
done

if [[ "$TRUE_KSEED_BACKEND" != "protenix" ]]; then
  echo "true_sampling expects protenix backend; got $TRUE_KSEED_BACKEND" >&2
fi

# Build true kseed cache for test CSVs (only once, max K)
IFS=',' read -ra TEST_ARR <<< "$TEST_CSVS"
if [[ "$TRUE_KSEED_BACKEND" == "protenix" ]]; then
  for test_csv in "${TEST_ARR[@]}"; do
    if [[ ! -f "$test_csv" ]]; then
      echo "Missing test CSV $test_csv; skipping protenix input build." >&2
      continue
    fi
    echo "[true_sampling] Build Protenix inputs for $test_csv"
    "$PYTHON_BIN" scripts/build_protenix_inputs.py --csv_path "$test_csv" --out_dir "$INPUT_JSON_DIR" --resume \
      || echo "[true_sampling] protenix input build failed for $test_csv; continuing." >&2
  done
fi

for test_csv in "${TEST_ARR[@]}"; do
  if [[ ! -f "$test_csv" ]]; then
    echo "Missing test CSV $test_csv; skipping cache build." >&2
    continue
  fi
  echo "[true_sampling] Build K-seed cache for $test_csv (K=$MAX_K)"
  "$PYTHON_BIN" scripts/build_kseed_cache.py \
    --csv_path "$test_csv" \
    --backend "$TRUE_KSEED_BACKEND" \
    --k "$MAX_K" \
    --input_json_dir "$INPUT_JSON_DIR" \
    --out_dir "$TRUE_KSEED_CACHE_DIR" \
    --resume \
    || echo "[true_sampling] cache build failed for $test_csv; continuing." >&2
done

for k in "${K_ARRAY[@]}"; do
  OUT_EXP="$OUT_DIR/k${k}"
  mkdir -p "$OUT_EXP"
  if [[ -f "$OUT_EXP/metrics.json" ]]; then
    echo "Found $OUT_EXP/metrics.json, skipping K=$k."
    continue
  fi
  EXTRA_ARGS=(--kseed "$k" --kseed_agg "$KSEED_AGG" --use_kseed_cache --kseed_cache_dir "$TRUE_KSEED_CACHE_DIR")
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

  echo "[true_sampling] Eval K=$k -> $OUT_EXP"
  "$PYTHON_BIN" -m src.train.train_ddg \
    --eval_only \
    --eval_ckpt "$CKPT_PATH" \
    --cache_dir data/cache \
    --output_dir "$OUT_EXP" \
    --exp_name "true_sampling_k${k}" \
    --exp_key "true_sampling_k${k}" \
    --kseed_backend "$TRUE_KSEED_BACKEND" \
    "${EXTRA_ARGS[@]}" \
    2>&1 | tee "$OUT_EXP/train.log"
done

"$PYTHON_BIN" -m src.eval.report --results_dir "$OUT_DIR" --out_csv results/ablation_true_sampling.csv --format long
