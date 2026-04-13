#!/usr/bin/env python
"""Create train/val/test splits for ΔΔG datasets."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.ddmuffin_csv import infer_columns, _norm


SPLIT_TOKENS = {
    "train": {"train", "training", "tr"},
    "val": {"val", "valid", "validation", "dev"},
    "test": {"test", "testing", "te"},
}


def infer_split_column(columns) -> Optional[str]:
    norm_cols = {_norm(c): c for c in columns}
    for key in ["split", "subset", "set", "dataset_split"]:
        if key in norm_cols:
            return norm_cols[key]
    return None


def normalize_split(val: str) -> Optional[str]:
    if not isinstance(val, str):
        return None
    v = val.strip().lower()
    for split, tokens in SPLIT_TOKENS.items():
        if v in tokens:
            return split
    return None


def group_split(df: pd.DataFrame, groups, train_frac: float, val_frac: float, test_frac: float, seed: int):
    if abs(train_frac + val_frac + test_frac - 1.0) > 1e-6:
        raise ValueError("train/val/test fractions must sum to 1")

    gss = GroupShuffleSplit(n_splits=1, test_size=test_frac, random_state=seed)
    train_val_idx, test_idx = next(gss.split(df, groups=groups))
    df_train_val = df.iloc[train_val_idx]
    groups_train_val = groups.iloc[train_val_idx]

    if val_frac <= 0:
        return df_train_val, df.iloc[[]], df.iloc[test_idx]

    val_frac_adj = val_frac / (train_frac + val_frac)
    gss2 = GroupShuffleSplit(n_splits=1, test_size=val_frac_adj, random_state=seed)
    train_idx, val_idx = next(gss2.split(df_train_val, groups=groups_train_val))

    return df_train_val.iloc[train_idx], df_train_val.iloc[val_idx], df.iloc[test_idx]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv_dir", default="data/raw")
    parser.add_argument("--datasets", default="Platinum,MdrDB,TKI-ABL1")
    parser.add_argument("--out_dir", default="data/splits")
    parser.add_argument("--train_frac", type=float, default=0.8)
    parser.add_argument("--val_frac", type=float, default=0.1)
    parser.add_argument("--test_frac", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--group_key", default=None, help="Override group key column")
    args = parser.parse_args()

    csv_dir = Path(args.csv_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    for name in datasets:
        key = _norm(name)
        candidates = sorted([p for p in csv_dir.glob("*.csv") if key in _norm(p.stem)])
        if not candidates:
            raise FileNotFoundError(f"CSV for {name} not found in {csv_dir}")
        csv_path = candidates[0]
        df = pd.read_csv(csv_path)
        if "_orig_index" not in df.columns:
            if "orig_index" in df.columns:
                df["_orig_index"] = df["orig_index"]
            elif "source_index" in df.columns:
                df["_orig_index"] = df["source_index"]
            else:
                df["_orig_index"] = df.index
        if df["_orig_index"].isna().any():
            df["_orig_index"] = df["_orig_index"].fillna(df.index)
        mapping = infer_columns(df)

        split_col = infer_split_column(df.columns)
        if split_col:
            split_vals = df[split_col].apply(normalize_split)
            if split_vals.isna().any():
                raise ValueError(f"Unrecognized split values in {csv_path}: {df[split_col].unique()}")
            train_df = df[split_vals == "train"]
            val_df = df[split_vals == "val"]
            test_df = df[split_vals == "test"]
        else:
            if args.group_key:
                if args.group_key not in df.columns:
                    raise ValueError(f"group_key {args.group_key} not in columns")
                groups = df[args.group_key].astype(str)
            elif mapping.complex_id:
                groups = df[mapping.complex_id].astype(str)
            elif mapping.pdb_id and mapping.ligand_id:
                groups = df[mapping.pdb_id].astype(str) + "_" + df[mapping.ligand_id].astype(str)
            elif mapping.pdb_id:
                groups = df[mapping.pdb_id].astype(str)
            else:
                groups = df.index.astype(str)

            train_df, val_df, test_df = group_split(
                df,
                groups=groups,
                train_frac=args.train_frac,
                val_frac=args.val_frac,
                test_frac=args.test_frac,
                seed=args.seed,
            )

        train_path = out_dir / f"{csv_path.stem}_train.csv"
        val_path = out_dir / f"{csv_path.stem}_val.csv"
        test_path = out_dir / f"{csv_path.stem}_test.csv"

        train_df.to_csv(train_path, index=False)
        val_df.to_csv(val_path, index=False)
        test_df.to_csv(test_path, index=False)

        print(f"Wrote splits for {csv_path.stem}: {train_path}, {val_path}, {test_path}")


if __name__ == "__main__":
    main()
