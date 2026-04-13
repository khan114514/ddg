#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT_DIR"

# 1) Syntax check
PY_FILES=$(find scripts src -type f -name "*.py")
python -m py_compile $PY_FILES

# 2) Minimal data-driven checks (only if data is present)
if compgen -G "data/raw/*.csv" > /dev/null; then
  FIRST_CSV=$(ls data/raw/*.csv | head -n 1)
  DATASET=$(basename "$FIRST_CSV" .csv)
  echo "Using dataset: $DATASET"

  python scripts/make_ddg_splits.py --csv_dir data/raw --datasets "$DATASET" --out_dir data/splits
  python scripts/prepare_cache.py --csv_dir data/raw --dataset "$DATASET" --limit 5 --out_dir data/cache_smoke

  if [[ -d data/inputs ]]; then
    python scripts/build_kseed_cache.py --csv_path "$FIRST_CSV" --limit 1 --backend protenix --k 1 --input_json_dir data/inputs || true
  fi

  if [[ -d data/inputs/wt && -d data/inputs/mut ]]; then
    python scripts/gen_teacher_boltz.py --csv_path "$FIRST_CSV" --limit 1 --wt_input_dir data/inputs/wt --mut_input_dir data/inputs/mut || true
  fi
else
  echo "No CSVs under data/raw; skipping data-driven smoke tests."
fi
