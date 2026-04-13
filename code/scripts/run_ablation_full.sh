#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT_DIR"

GROUP_LIST="all"
EPOCHS_SHORT=10
EPOCHS_PB=5
EPOCHS_LONG=40
SEEDS_SHORT="0"
SEEDS_LONG="0,1,2,3,4"
EPOCHS_PAPER_SHORT=20
SEEDS_PAPER_SHORT="0,1,2"
PAPER_TOPK=2
GPUS=4
KSEED_BACKEND=${KSEED_BACKEND:-cache}
TEACHER_BACKEND=${TEACHER_BACKEND:-proxy}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --groups)
      GROUP_LIST="$2"
      shift 2
      ;;
    --epochs_short)
      EPOCHS_SHORT="$2"
      shift 2
      ;;
    --epochs_pb)
      EPOCHS_PB="$2"
      shift 2
      ;;
    --epochs_long)
      EPOCHS_LONG="$2"
      shift 2
      ;;
    --epochs_paper_short)
      EPOCHS_PAPER_SHORT="$2"
      shift 2
      ;;
    --seeds_short)
      SEEDS_SHORT="$2"
      shift 2
      ;;
    --seeds_long)
      SEEDS_LONG="$2"
      shift 2
      ;;
    --seeds_paper_short)
      SEEDS_PAPER_SHORT="$2"
      shift 2
      ;;
    --paper_topk)
      PAPER_TOPK="$2"
      shift 2
      ;;
    --gpus)
      GPUS="$2"
      shift 2
      ;;
    *)
      echo "Unknown arg: $1" >&2
      exit 1
      ;;
  esac
done

export PYTHONNOUSERSITE=1
export PYTHONPATH="$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}"

PYTHON_BIN="${PYTHON_BIN:-python3}"
if ! "$PYTHON_BIN" - <<'PY' >/dev/null 2>&1
import pandas, numpy, torch  # noqa: F401
PY
then
  for cand in ".pixi/envs/default/bin/python" "$HOME/miniforge/envs/lp_ddg/bin/python"; do
    if [[ -x "$cand" ]]; then
      PYTHON_BIN="$cand"
      break
    fi
  done
fi

if ! "$PYTHON_BIN" - <<'PY' >/dev/null 2>&1
import pandas, numpy, torch  # noqa: F401
PY
then
  echo "Python with pandas/numpy/torch is required. Set PYTHON_BIN or activate your env." >&2
  exit 1
fi

TORCHRUN_CMD=()
PYTHON_BIN_DIR=$(dirname "$PYTHON_BIN")
if [[ -x "$PYTHON_BIN_DIR/torchrun" ]]; then
  TORCHRUN_CMD=("$PYTHON_BIN_DIR/torchrun" --nproc_per_node "$GPUS")
elif command -v torchrun >/dev/null 2>&1; then
  TORCHRUN_CMD=(torchrun --nproc_per_node "$GPUS")
else
  TORCHRUN_CMD=("$PYTHON_BIN" -m torch.distributed.run --nproc_per_node "$GPUS")
fi

resolve_split() {
  local ds="$1"
  local split="$2"
  local path="data/splits/${ds}_${split}.csv"
  if [[ -f "$path" ]]; then
    echo "$path"
    return
  fi
  local ds_lower
  ds_lower=$(echo "$ds" | tr '[:upper:]' '[:lower:]')
  path="data/splits/${ds_lower}_${split}.csv"
  if [[ -f "$path" ]]; then
    echo "$path"
    return
  fi
  echo ""
}

ensure_splits() {
  local ds="$1"
  local train
  local val
  local test
  train=$(resolve_split "$ds" train)
  val=$(resolve_split "$ds" val)
  test=$(resolve_split "$ds" test)
  if [[ -z "$train" || -z "$val" || -z "$test" ]]; then
    echo "Missing splits for $ds; generating..." >&2
    "$PYTHON_BIN" scripts/make_ddg_splits.py --csv_dir data/raw --datasets "$ds" --out_dir data/splits 1>&2
    train=$(resolve_split "$ds" train)
    val=$(resolve_split "$ds" val)
    test=$(resolve_split "$ds" test)
  fi
  if [[ -z "$train" || -z "$val" || -z "$test" ]]; then
    echo "Failed to resolve splits for $ds in data/splits" >&2
    exit 1
  fi
  local needs_regen=0
  for split_path in "$train" "$val" "$test"; do
    if ! head -n1 "$split_path" | grep -q "_orig_index"; then
      needs_regen=1
      break
    fi
  done
  if [[ "$needs_regen" -eq 1 ]]; then
    echo "Split for $ds missing _orig_index; regenerating..." >&2
    "$PYTHON_BIN" scripts/make_ddg_splits.py --csv_dir data/raw --datasets "$ds" --out_dir data/splits 1>&2
    train=$(resolve_split "$ds" train)
    val=$(resolve_split "$ds" val)
    test=$(resolve_split "$ds" test)
  fi
  echo "$train|$val|$test"
}

IFS='|' read -r PLAT_TRAIN PLAT_VAL PLAT_TEST <<< "$(ensure_splits Platinum)"
IFS='|' read -r MDR_TRAIN MDR_VAL MDR_TEST <<< "$(ensure_splits MdrDB)"

TKI_TEST=""
if [[ -f "data/raw/TKI-ABL1_from_MdrDB.csv" ]]; then
  IFS='|' read -r TKI_TRAIN TKI_VAL TKI_TEST <<< "$(ensure_splits TKI-ABL1_from_MdrDB)"
fi

MIX_TRAIN="data/splits/MIX_train.csv"
MIX_VAL="data/splits/MIX_val.csv"
MIX_TEST="data/splits/MIX_test.csv"
if [[ ! -f "$MIX_TRAIN" || ! -f "$MIX_VAL" || ! -f "$MIX_TEST" ]]; then
  echo "Generating MIX splits..." >&2
  PLAT_KEY=$(basename "$PLAT_TRAIN" | sed 's/_train\.csv$//')
  MDR_KEY=$(basename "$MDR_TRAIN" | sed 's/_train\.csv$//')
  "$PYTHON_BIN" - <<PY
import pandas as pd
from pathlib import Path
import numpy as np

def load(path, source):
    df = pd.read_csv(path)
    if "_orig_index" not in df.columns:
        if "orig_index" in df.columns:
            df["_orig_index"] = df["orig_index"]
        elif "source_index" in df.columns:
            df["_orig_index"] = df["source_index"]
        else:
            df["_orig_index"] = df.index
    if df["_orig_index"].isna().any():
        df["_orig_index"] = df["_orig_index"].fillna(df.index)
    df["source_dataset"] = source
    return df

plat_train = load("$PLAT_TRAIN", "$PLAT_KEY")
plat_val = load("$PLAT_VAL", "$PLAT_KEY")
plat_test = load("$PLAT_TEST", "$PLAT_KEY")

mdr_train = load("$MDR_TRAIN", "$MDR_KEY")
mdr_val = load("$MDR_VAL", "$MDR_KEY")
mdr_test = load("$MDR_TEST", "$MDR_KEY")

def mix(a, b, seed):
    df = pd.concat([a, b], ignore_index=True)
    return df.sample(frac=1.0, random_state=seed).reset_index(drop=True)

Path("data/splits").mkdir(parents=True, exist_ok=True)
mix(plat_train, mdr_train, 42).to_csv("$MIX_TRAIN", index=False)
mix(plat_val, mdr_val, 43).to_csv("$MIX_VAL", index=False)
mix(plat_test, mdr_test, 44).to_csv("$MIX_TEST", index=False)
print("Wrote MIX splits.")
PY
fi

if ! head -n1 "$MIX_TRAIN" | grep -q "source_dataset"; then
  echo "MIX splits missing source_dataset column; regenerating..." >&2
  rm -f "$MIX_TRAIN" "$MIX_VAL" "$MIX_TEST"
  exec "$0" \
    --groups "$GROUP_LIST" \
    --epochs_short "$EPOCHS_SHORT" \
    --epochs_pb "$EPOCHS_PB" \
    --epochs_long "$EPOCHS_LONG" \
    --epochs_paper_short "$EPOCHS_PAPER_SHORT" \
    --seeds_short "$SEEDS_SHORT" \
    --seeds_long "$SEEDS_LONG" \
    --seeds_paper_short "$SEEDS_PAPER_SHORT" \
    --paper_topk "$PAPER_TOPK" \
    --gpus "$GPUS"
fi

TEST_CSVS=("$PLAT_TEST" "$MDR_TEST")
TEST_NAMES=("Platinum" "MdrDB")
if [[ -n "$TKI_TEST" ]]; then
  TEST_CSVS+=("$TKI_TEST")
  TEST_NAMES+=("TKI-ABL1_from_MdrDB")
fi

TEST_CSVS_CSV=$(IFS=,; echo "${TEST_CSVS[*]}")
TEST_NAMES_CSV=$(IFS=,; echo "${TEST_NAMES[*]}")

HAS_TEACHER=0
if [[ -d "data/teacher" ]]; then
  if ls data/teacher/*.parquet >/dev/null 2>&1 || ls data/teacher/*.csv >/dev/null 2>&1; then
    HAS_TEACHER=1
  fi
fi

HAS_KSEED=0
if [[ -d "data/cache_kseed" ]]; then
  if find data/cache_kseed -name "*.pt" -print -quit 2>/dev/null | grep -q .; then
    HAS_KSEED=1
  fi
fi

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

run_exp() {
  local group="$1"
  local exp_key="$2"
  local train_csv="$3"
  local val_csv="$4"
  local test_csvs_csv="$5"
  local test_names_csv="$6"
  local epochs="$7"
  local seeds="$8"
  shift 8
  local extra_args=("$@")

  IFS=',' read -ra SEED_ARR <<< "$seeds"
  for seed in "${SEED_ARR[@]}"; do
    local kseed_val=1
    local kseed_agg=mean
    local pose_mode=off
    for ((i=0; i<${#extra_args[@]}; i++)); do
      if [[ "${extra_args[$i]}" == "--kseed" && $((i+1)) -lt ${#extra_args[@]} ]]; then
        kseed_val="${extra_args[$((i+1))]}"
      fi
      if [[ "${extra_args[$i]}" == "--kseed_agg" && $((i+1)) -lt ${#extra_args[@]} ]]; then
        kseed_agg="${extra_args[$((i+1))]}"
      fi
      if [[ "${extra_args[$i]}" == "--posebusters_mode" && $((i+1)) -lt ${#extra_args[@]} ]]; then
        pose_mode="${extra_args[$((i+1))]}"
      fi
    done
    local kseed_tag="kseed_off"
    local teacher_tag="teacher_off"
    local pb_tag="pb_${pose_mode}"
    if printf '%s\n' "${extra_args[@]}" | grep -q -- "--use_kseed_cache" || [[ "$kseed_val" -gt 1 ]]; then
      kseed_tag="kseed_${KSEED_BACKEND}K${kseed_val}_${kseed_agg}"
    fi
    if printf '%s\n' "${extra_args[@]}" | grep -q -- "--use_teacher"; then
      teacher_tag="teacher_${TEACHER_BACKEND}"
    fi
    local exp_key_full="${exp_key}__${kseed_tag}__${teacher_tag}__${pb_tag}"
    local exp_name="${group}_${exp_key_full}_s${seed}"
    local out_dir="results/${exp_name}"
    if [[ -f "$out_dir/metrics.json" ]]; then
      echo "Found $out_dir/metrics.json, skipping."
      continue
    fi
    mkdir -p "$out_dir"
    local cmd=("${TORCHRUN_CMD[@]}" -m src.train.train_ddg
      --train_csv "$train_csv"
      --val_csv "$val_csv"
      --test_csvs "$test_csvs_csv"
      --test_names "$test_names_csv"
      --cache_dir data/cache
      --output_dir "$out_dir"
      --epochs "$epochs"
      --seed "$seed"
      --group "$group"
      --exp_name "$exp_name"
      --exp_key "$exp_key_full"
      --dataset_col "source_dataset"
      --kseed_backend "$KSEED_BACKEND"
      --teacher_backend "$TEACHER_BACKEND"
    )
    cmd+=("${extra_args[@]}")
    echo "Running: ${cmd[*]}"
    "${cmd[@]}" 2>&1 | tee "$out_dir/train.log"
  done
}

run_paper_main_variant() {
  local phase_group="$1"
  local base_key="$2"
  local epochs="$3"
  local seeds="$4"

  case "$base_key" in
    base_mix)
      run_exp "$phase_group" "$base_key" "$MIX_TRAIN" "$MIX_VAL" "$TEST_CSVS_CSV" "$TEST_NAMES_CSV" "$epochs" "$seeds"
      ;;
    reweight_1to2)
      run_exp "$phase_group" "$base_key" "$MIX_TRAIN" "$MIX_VAL" "$TEST_CSVS_CSV" "$TEST_NAMES_CSV" "$epochs" "$seeds" \
        --dataset_weights "Platinum=1,MdrDB=2"
      ;;
    dataset_token)
      run_exp "$phase_group" "$base_key" "$MIX_TRAIN" "$MIX_VAL" "$TEST_CSVS_CSV" "$TEST_NAMES_CSV" "$epochs" "$seeds" \
        --dataset_token
      ;;
    reweight_1to2__dataset_token)
      run_exp "$phase_group" "$base_key" "$MIX_TRAIN" "$MIX_VAL" "$TEST_CSVS_CSV" "$TEST_NAMES_CSV" "$epochs" "$seeds" \
        --dataset_weights "Platinum=1,MdrDB=2" --dataset_token
      ;;
    reweight_1to2__teacher_rank_w0.3)
      if [[ "$HAS_TEACHER" -ne 1 ]]; then
        echo "Skipping ${phase_group}:${base_key} because teacher data is unavailable." >&2
        return
      fi
      run_exp "$phase_group" "$base_key" "$MIX_TRAIN" "$MIX_VAL" "$TEST_CSVS_CSV" "$TEST_NAMES_CSV" "$epochs" "$seeds" \
        --dataset_weights "Platinum=1,MdrDB=2" \
        --use_teacher --teacher_path data/teacher --teacher_loss ranking --teacher_weight 0.3
      ;;
    reweight_1to2__dataset_token__teacher_rank_w0.3)
      if [[ "$HAS_TEACHER" -ne 1 ]]; then
        echo "Skipping ${phase_group}:${base_key} because teacher data is unavailable." >&2
        return
      fi
      run_exp "$phase_group" "$base_key" "$MIX_TRAIN" "$MIX_VAL" "$TEST_CSVS_CSV" "$TEST_NAMES_CSV" "$epochs" "$seeds" \
        --dataset_weights "Platinum=1,MdrDB=2" --dataset_token \
        --use_teacher --teacher_path data/teacher --teacher_loss ranking --teacher_weight 0.3
      ;;
    *)
      echo "Unknown paper_main variant: $base_key" >&2
      return 1
      ;;
  esac
}

refresh_ablation_tables() {
  if ! find results -name "metrics.json" -print -quit 2>/dev/null | grep -q .; then
    echo "No metrics.json found under results; skipping summary." >&2
    return
  fi

  "$PYTHON_BIN" scripts/ablation_summary.py --results_dir results \
    --out_full results/ablation_full.csv \
    --out_summary results/ablation_summary.csv

  "$PYTHON_BIN" - <<'PY'
import json
from pathlib import Path

import pandas as pd

summary_path = Path("results/ablation_summary.csv")
if not summary_path.exists():
    raise SystemExit

df = pd.read_csv(summary_path)
if df.empty:
    Path("results/top_configs.json").write_text("[]\n")
    raise SystemExit

mask = df["train_set"].astype(str).str.contains("mix", case=False, na=False)
mix_df = df[mask].copy() if mask.any() else df.copy()

rows = []
for exp_key, g in mix_df.groupby("exp_key"):
    g2 = (
        g.groupby("test_set", as_index=False)["test_spearman_mean"]
        .mean()
        .set_index("test_set")
    )
    if "Platinum" not in g2.index or "MdrDB" not in g2.index:
        continue
    plat = float(g2.loc["Platinum", "test_spearman_mean"])
    mdr = float(g2.loc["MdrDB", "test_spearman_mean"])
    row = {
        "exp_key": exp_key,
        "macro_pm_spearman": 0.5 * (plat + mdr),
        "platinum_spearman": plat,
        "mdrdb_spearman": mdr,
    }
    if "TKI-ABL1_from_MdrDB" in g2.index:
        row["tki_abl1_spearman"] = float(g2.loc["TKI-ABL1_from_MdrDB", "test_spearman_mean"])
        row["macro_all3_spearman"] = (plat + mdr + row["tki_abl1_spearman"]) / 3.0
    rows.append(row)

rows.sort(key=lambda x: x["macro_pm_spearman"], reverse=True)
Path("results/top_configs.json").write_text(json.dumps(rows[:3], indent=2))
PY
}

select_paper_main_top2() {
  "$PYTHON_BIN" - <<PY
import json
from pathlib import Path

import pandas as pd

full_path = Path("results/ablation_full.csv")
out_path = Path("results/paper_main_top2.json")
topk = int("${PAPER_TOPK}")

if not full_path.exists():
    out_path.write_text("[]\n")
    raise SystemExit

df = pd.read_csv(full_path)
df = df[df["group"] == "paper_main_short"].copy()
if df.empty:
    out_path.write_text("[]\n")
    raise SystemExit

agg = (
    df.groupby(["exp_key", "test_set"], as_index=False)["test_spearman"]
    .mean()
    .pivot(index="exp_key", columns="test_set", values="test_spearman")
    .reset_index()
)
for col in ("Platinum", "MdrDB"):
    if col not in agg.columns:
        agg[col] = float("nan")

agg["macro_pm_spearman"] = 0.5 * (agg["Platinum"] + agg["MdrDB"])
if "TKI-ABL1_from_MdrDB" in agg.columns:
    agg["macro_all3_spearman"] = (agg["Platinum"] + agg["MdrDB"] + agg["TKI-ABL1_from_MdrDB"]) / 3.0

agg = agg.sort_values("macro_pm_spearman", ascending=False)
rows = []
for _, row in agg.head(topk).iterrows():
    exp_key = str(row["exp_key"])
    base_key = exp_key.split("__kseed_", 1)[0]
    item = {
        "exp_key": exp_key,
        "base_key": base_key,
        "macro_pm_spearman": float(row["macro_pm_spearman"]),
        "platinum_spearman": float(row.get("Platinum", float("nan"))),
        "mdrdb_spearman": float(row.get("MdrDB", float("nan"))),
    }
    if "TKI-ABL1_from_MdrDB" in agg.columns:
        item["tki_abl1_spearman"] = float(row.get("TKI-ABL1_from_MdrDB", float("nan")))
        item["macro_all3_spearman"] = float(row.get("macro_all3_spearman", float("nan")))
    rows.append(item)

out_path.write_text(json.dumps(rows, indent=2))
print(f"Wrote {out_path} with {len(rows)} rows")
PY
}

write_paper_main_summary() {
  "$PYTHON_BIN" - <<'PY'
import json
from pathlib import Path

import pandas as pd

full_path = Path("results/ablation_full.csv")
out_path = Path("results/paper_main_summary.csv")
if not full_path.exists():
    raise SystemExit

df = pd.read_csv(full_path)
df = df[df["group"].isin(["paper_main_short", "paper_main_long"])].copy()
if df.empty:
    out_path.write_text("")
    raise SystemExit

rows = []
for (group, exp_key), g in df.groupby(["group", "exp_key"]):
    row = {"group": group, "exp_key": exp_key, "n": int(g["seed"].nunique())}
    per_set = g.groupby("test_set")[["test_spearman", "test_rmse"]].agg(["mean", "std"])
    for test_set in ("Platinum", "MdrDB", "TKI-ABL1_from_MdrDB"):
        if test_set in per_set.index:
            row[f"{test_set}_spearman_mean"] = float(per_set.loc[test_set, ("test_spearman", "mean")])
            row[f"{test_set}_spearman_std"] = float(per_set.loc[test_set, ("test_spearman", "std")])
            row[f"{test_set}_rmse_mean"] = float(per_set.loc[test_set, ("test_rmse", "mean")])
            row[f"{test_set}_rmse_std"] = float(per_set.loc[test_set, ("test_rmse", "std")])
    plat = row.get("Platinum_spearman_mean")
    mdr = row.get("MdrDB_spearman_mean")
    if plat is not None and mdr is not None:
        row["macro_pm_spearman_mean"] = 0.5 * (plat + mdr)
    plat_rmse = row.get("Platinum_rmse_mean")
    mdr_rmse = row.get("MdrDB_rmse_mean")
    if plat_rmse is not None and mdr_rmse is not None:
        row["macro_pm_rmse_mean"] = 0.5 * (plat_rmse + mdr_rmse)
    tki = row.get("TKI-ABL1_from_MdrDB_spearman_mean")
    if plat is not None and mdr is not None and tki is not None:
        row["macro_all3_spearman_mean"] = (plat + mdr + tki) / 3.0
    tki_rmse = row.get("TKI-ABL1_from_MdrDB_rmse_mean")
    if plat_rmse is not None and mdr_rmse is not None and tki_rmse is not None:
        row["macro_all3_rmse_mean"] = (plat_rmse + mdr_rmse + tki_rmse) / 3.0
    rows.append(row)

out = pd.DataFrame(rows).sort_values(["group", "macro_pm_spearman_mean"], ascending=[True, False])
out.to_csv(out_path, index=False)
print(f"Wrote {out_path}")
PY
}

ORDERED_GROUPS=(data core mdr_fix pb_diag kseed teacher pose paper_main final true_sampling)
if [[ "$GROUP_LIST" != "all" ]]; then
  IFS=',' read -ra ORDERED_GROUPS <<< "$GROUP_LIST"
fi

for group in "${ORDERED_GROUPS[@]}"; do
  if [[ "$group" == "final" ]]; then
    epochs="$EPOCHS_LONG"
    seeds="$SEEDS_LONG"
  elif [[ "$group" == "pb_diag" ]]; then
    epochs="$EPOCHS_PB"
    seeds="$SEEDS_SHORT"
  else
    epochs="$EPOCHS_SHORT"
    seeds="$SEEDS_SHORT"
  fi

  case "$group" in
    data)
      run_exp data train_platinum "$PLAT_TRAIN" "$PLAT_VAL" "$TEST_CSVS_CSV" "$TEST_NAMES_CSV" "$epochs" "$seeds"
      run_exp data train_mdrdb "$MDR_TRAIN" "$MDR_VAL" "$TEST_CSVS_CSV" "$TEST_NAMES_CSV" "$epochs" "$seeds"
      run_exp data train_mix "$MIX_TRAIN" "$MIX_VAL" "$TEST_CSVS_CSV" "$TEST_NAMES_CSV" "$epochs" "$seeds"
      ;;
    core)
      run_exp core base "$MIX_TRAIN" "$MIX_VAL" "$TEST_CSVS_CSV" "$TEST_NAMES_CSV" "$epochs" "$seeds"
      if [[ "$HAS_KSEED" -eq 1 ]]; then
        run_exp core kseed_k4_meanvar "$MIX_TRAIN" "$MIX_VAL" "$TEST_CSVS_CSV" "$TEST_NAMES_CSV" "$epochs" "$seeds" \
          --kseed 4 --kseed_agg meanvar --use_kseed_cache --kseed_cache_dir data/cache_kseed
      else
        echo "Skipping core kseed variants: data/cache_kseed missing." >&2
      fi
      if [[ "$HAS_TEACHER" -eq 1 ]]; then
        run_exp core teacher_rank_w0.3 "$MIX_TRAIN" "$MIX_VAL" "$TEST_CSVS_CSV" "$TEST_NAMES_CSV" "$epochs" "$seeds" \
          --use_teacher --teacher_path data/teacher --teacher_loss ranking --teacher_weight 0.3
      else
        echo "Skipping core teacher variants: data/teacher missing." >&2
      fi
      if [[ "$HAS_PB" -eq 1 ]]; then
        run_exp core pb_hard "$MIX_TRAIN" "$MIX_VAL" "$TEST_CSVS_CSV" "$TEST_NAMES_CSV" "$epochs" "$seeds" \
          --posebusters_mode hard
      else
        echo "Skipping core PoseBusters variants: bust not found." >&2
      fi

      if [[ "$HAS_KSEED" -eq 1 && "$HAS_TEACHER" -eq 1 ]]; then
        run_exp core kseed_k4_meanvar_teacher_rank_w0.3 "$MIX_TRAIN" "$MIX_VAL" "$TEST_CSVS_CSV" "$TEST_NAMES_CSV" "$epochs" "$seeds" \
          --kseed 4 --kseed_agg meanvar --use_kseed_cache --kseed_cache_dir data/cache_kseed \
          --use_teacher --teacher_path data/teacher --teacher_loss ranking --teacher_weight 0.3
      fi
      if [[ "$HAS_KSEED" -eq 1 && "$HAS_PB" -eq 1 ]]; then
        run_exp core kseed_k4_meanvar_pb_hard "$MIX_TRAIN" "$MIX_VAL" "$TEST_CSVS_CSV" "$TEST_NAMES_CSV" "$epochs" "$seeds" \
          --kseed 4 --kseed_agg meanvar --use_kseed_cache --kseed_cache_dir data/cache_kseed \
          --posebusters_mode hard
      fi
      if [[ "$HAS_TEACHER" -eq 1 && "$HAS_PB" -eq 1 ]]; then
        run_exp core teacher_rank_w0.3_pb_hard "$MIX_TRAIN" "$MIX_VAL" "$TEST_CSVS_CSV" "$TEST_NAMES_CSV" "$epochs" "$seeds" \
          --use_teacher --teacher_path data/teacher --teacher_loss ranking --teacher_weight 0.3 \
          --posebusters_mode hard
      fi
      if [[ "$HAS_KSEED" -eq 1 && "$HAS_TEACHER" -eq 1 && "$HAS_PB" -eq 1 ]]; then
        run_exp core kseed_k4_meanvar_teacher_rank_w0.3_pb_hard "$MIX_TRAIN" "$MIX_VAL" "$TEST_CSVS_CSV" "$TEST_NAMES_CSV" "$epochs" "$seeds" \
          --kseed 4 --kseed_agg meanvar --use_kseed_cache --kseed_cache_dir data/cache_kseed \
          --use_teacher --teacher_path data/teacher --teacher_loss ranking --teacher_weight 0.3 \
          --posebusters_mode hard
      fi
      ;;
    mdr_fix)
      run_exp mdr_fix base_mix "$MIX_TRAIN" "$MIX_VAL" "$TEST_CSVS_CSV" "$TEST_NAMES_CSV" "$epochs" "$seeds"
      run_exp mdr_fix dataset_token "$MIX_TRAIN" "$MIX_VAL" "$TEST_CSVS_CSV" "$TEST_NAMES_CSV" "$epochs" "$seeds" \
        --dataset_token
      run_exp mdr_fix label_zscore "$MIX_TRAIN" "$MIX_VAL" "$TEST_CSVS_CSV" "$TEST_NAMES_CSV" "$epochs" "$seeds" \
        --per_dataset_label_zscore
      run_exp mdr_fix reweight_p1_m2 "$MIX_TRAIN" "$MIX_VAL" "$TEST_CSVS_CSV" "$TEST_NAMES_CSV" "$epochs" "$seeds" \
        --dataset_weights "Platinum=1,MdrDB=2"
      run_exp mdr_fix dataset_token_reweight_p1_m2 "$MIX_TRAIN" "$MIX_VAL" "$TEST_CSVS_CSV" "$TEST_NAMES_CSV" "$epochs" "$seeds" \
        --dataset_token --dataset_weights "Platinum=1,MdrDB=2"
      ;;
    pb_diag)
      if [[ "$HAS_PB" -ne 1 ]]; then
        echo "Skipping pb_diag group: bust not found." >&2
        continue
      fi
      run_exp pb_diag hard_complete "$MIX_TRAIN" "$MIX_VAL" "$TEST_CSVS_CSV" "$TEST_NAMES_CSV" "$epochs" "$seeds" \
        --posebusters_mode hard
      run_exp pb_diag soft_w0.05 "$MIX_TRAIN" "$MIX_VAL" "$TEST_CSVS_CSV" "$TEST_NAMES_CSV" "$epochs" "$seeds" \
        --posebusters_mode soft --posebusters_weight 0.05
      ;;
    kseed)
      if [[ "$HAS_KSEED" -ne 1 ]]; then
        echo "Skipping kseed group: data/cache_kseed missing." >&2
        continue
      fi
      for k in 1 4 8; do
        for agg in mean meanvar attn; do
          exp_key="k${k}_${agg}"
          if [[ "$k" -eq 1 ]]; then
            run_exp kseed "$exp_key" "$MIX_TRAIN" "$MIX_VAL" "$TEST_CSVS_CSV" "$TEST_NAMES_CSV" "$epochs" "$seeds" \
              --kseed "$k" --kseed_agg "$agg"
          else
            run_exp kseed "$exp_key" "$MIX_TRAIN" "$MIX_VAL" "$TEST_CSVS_CSV" "$TEST_NAMES_CSV" "$epochs" "$seeds" \
              --kseed "$k" --kseed_agg "$agg" --use_kseed_cache --kseed_cache_dir data/cache_kseed
          fi
        done
      done
      ;;
    teacher)
      if [[ "$HAS_TEACHER" -ne 1 ]]; then
        echo "Skipping teacher group: data/teacher missing." >&2
        continue
      fi
      for loss in ranking reg; do
        for weight in 0.1 0.3 1.0; do
          exp_key="loss_${loss}_w${weight}"
          run_exp teacher "$exp_key" "$MIX_TRAIN" "$MIX_VAL" "$TEST_CSVS_CSV" "$TEST_NAMES_CSV" "$epochs" "$seeds" \
            --use_teacher --teacher_path data/teacher --teacher_loss "$loss" --teacher_weight "$weight"
        done
      done
      ;;
    pose)
      if [[ "$HAS_PB" -ne 1 ]]; then
        echo "Skipping pose group: bust not found." >&2
        continue
      fi
      run_exp pose hard "$MIX_TRAIN" "$MIX_VAL" "$TEST_CSVS_CSV" "$TEST_NAMES_CSV" "$epochs" "$seeds" \
        --posebusters_mode hard
      run_exp pose soft_w0.1 "$MIX_TRAIN" "$MIX_VAL" "$TEST_CSVS_CSV" "$TEST_NAMES_CSV" "$epochs" "$seeds" \
        --posebusters_mode soft --posebusters_weight 0.1
      run_exp pose soft_w0.3 "$MIX_TRAIN" "$MIX_VAL" "$TEST_CSVS_CSV" "$TEST_NAMES_CSV" "$epochs" "$seeds" \
        --posebusters_mode soft --posebusters_weight 0.3
      ;;
    paper_main)
      paper_short_group="paper_main_short"
      paper_long_group="paper_main_long"
      paper_epochs_short="$EPOCHS_PAPER_SHORT"
      paper_seeds_short="$SEEDS_PAPER_SHORT"

      run_paper_main_variant "$paper_short_group" base_mix "$paper_epochs_short" "$paper_seeds_short"
      run_paper_main_variant "$paper_short_group" reweight_1to2 "$paper_epochs_short" "$paper_seeds_short"
      run_paper_main_variant "$paper_short_group" dataset_token "$paper_epochs_short" "$paper_seeds_short"
      run_paper_main_variant "$paper_short_group" reweight_1to2__dataset_token "$paper_epochs_short" "$paper_seeds_short"
      run_paper_main_variant "$paper_short_group" reweight_1to2__teacher_rank_w0.3 "$paper_epochs_short" "$paper_seeds_short"
      run_paper_main_variant "$paper_short_group" reweight_1to2__dataset_token__teacher_rank_w0.3 "$paper_epochs_short" "$paper_seeds_short"

      refresh_ablation_tables
      select_paper_main_top2

      TOP2_KEYS=$("$PYTHON_BIN" - <<'PY'
import json
from pathlib import Path

path = Path("results/paper_main_top2.json")
if not path.exists():
    print("")
    raise SystemExit
rows = json.loads(path.read_text() or "[]")
keys = []
for row in rows:
    key = str(row.get("base_key", "")).strip()
    if key:
        keys.append(key)
print(",".join(keys))
PY
)
      declare -A SELECTED=()
      SELECTED["base_mix"]=1
      if [[ -n "${TOP2_KEYS}" ]]; then
        IFS=',' read -ra CANDS <<< "${TOP2_KEYS}"
        for cand in "${CANDS[@]}"; do
          [[ -n "$cand" ]] && SELECTED["$cand"]=1
        done
      fi

      for cand in base_mix reweight_1to2 dataset_token reweight_1to2__dataset_token \
        reweight_1to2__teacher_rank_w0.3 reweight_1to2__dataset_token__teacher_rank_w0.3; do
        if [[ -n "${SELECTED[$cand]:-}" ]]; then
          run_paper_main_variant "$paper_long_group" "$cand" "$EPOCHS_LONG" "$SEEDS_LONG"
        fi
      done

      refresh_ablation_tables
      write_paper_main_summary
      ;;
    final)
      run_exp final base "$MIX_TRAIN" "$MIX_VAL" "$TEST_CSVS_CSV" "$TEST_NAMES_CSV" "$epochs" "$seeds"
      if [[ "$HAS_KSEED" -eq 1 && "$HAS_TEACHER" -eq 1 && "$HAS_PB" -eq 1 ]]; then
        run_exp final best "$MIX_TRAIN" "$MIX_VAL" "$TEST_CSVS_CSV" "$TEST_NAMES_CSV" "$epochs" "$seeds" \
          --kseed 4 --kseed_agg meanvar --use_kseed_cache --kseed_cache_dir data/cache_kseed \
          --use_teacher --teacher_path data/teacher --teacher_loss ranking --teacher_weight 0.3 \
          --posebusters_mode hard
        run_exp final best_k8 "$MIX_TRAIN" "$MIX_VAL" "$TEST_CSVS_CSV" "$TEST_NAMES_CSV" "$epochs" "$seeds" \
          --kseed 8 --kseed_agg meanvar --use_kseed_cache --kseed_cache_dir data/cache_kseed \
          --use_teacher --teacher_path data/teacher --teacher_loss ranking --teacher_weight 0.3 \
          --posebusters_mode hard
      else
        echo "Skipping final best configs: require kseed cache, teacher, and bust." >&2
      fi
      ;;
    true_sampling)
      if [[ -x "scripts/rerun_true_sampling.sh" ]]; then
        bash scripts/rerun_true_sampling.sh || echo "true_sampling rerun failed; continuing." >&2
      else
        echo "Missing scripts/rerun_true_sampling.sh; skipping true_sampling." >&2
      fi
      ;;
    *)
      echo "Unknown group: $group" >&2
      exit 1
      ;;
  esac
done

refresh_ablation_tables
if find results -maxdepth 2 -type d -name "paper_main_*" -print -quit 2>/dev/null | grep -q .; then
  write_paper_main_summary
fi
