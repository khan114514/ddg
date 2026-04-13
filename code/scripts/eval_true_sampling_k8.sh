#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT_DIR"
export PYTHONNOUSERSITE=1
PYTHON_BIN=/home/cc/miniforge/envs/lp_ddg/bin/python

CKPT=$($PYTHON_BIN - <<"PY"
import yaml, pathlib
root=pathlib.Path("results")
ckpt=None
for cfg_path in root.rglob("config.yaml"):
    try:
        cfg=yaml.safe_load(cfg_path.read_text()) or {}
    except Exception:
        continue
    key=str(cfg.get("exp_key") or cfg_path.parent.name)
    if "base" in key:
        cand=cfg_path.parent/"best.pt"
        if not cand.exists():
            cand=cfg_path.parent/"last.pt"
        if cand.exists():
            ckpt=cand
            break
print(ckpt or "")
PY
)

if [[ -z "$CKPT" ]]; then
  echo "No checkpoint found for eval_only." >&2
  exit 1
fi

$PYTHON_BIN -m src.train.train_ddg \
  --eval_only \
  --eval_ckpt "$CKPT" \
  --splits_dir data/splits \
  --datasets platinum,MdrDB,TKI-ABL1_from_MdrDB \
  --cache_dir data/cache \
  --output_dir results/true_sampling \
  --exp_name true_sampling_k8 \
  --exp_key true_sampling_k8 \
  --kseed_backend protenix \
  --kseed 8 \
  --kseed_agg mean \
  --use_kseed_cache \
  --kseed_cache_dir data/cache_kseed_true \
  --test_csvs data/splits/platinum_test.csv,data/splits/MdrDB_test.csv,data/splits/TKI-ABL1_from_MdrDB_test.csv \
  --test_names Platinum,MdrDB,TKI-ABL1_from_MdrDB

$PYTHON_BIN -m src.eval.report --results_dir results/true_sampling --out_csv results/ablation_true_sampling.csv --format long
