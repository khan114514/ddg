#!/usr/bin/env python
"""Summarize ablation metrics into full + aggregated CSV tables."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd


def _dataset_from_csv(path: str) -> str:
    stem = Path(path).stem
    for suffix in ("_train", "_val", "_test"):
        if stem.endswith(suffix):
            return stem[: -len(suffix)]
    return stem


def _numeric_only(d: Dict) -> Dict[str, float]:
    out = {}
    for k, v in (d or {}).items():
        if isinstance(v, (int, float)):
            out[k] = float(v)
    return out


def _train_set_name(train_csvs: List[str]) -> str:
    if not train_csvs:
        return ""
    names = sorted({_dataset_from_csv(p) for p in train_csvs})
    return "+".join(names)


def _normalize_test_set(name: str) -> str:
    n = str(name).lower()
    if "platinum" in n:
        return "platinum"
    if "tki" in n and "abl1" in n:
        return "tki_abl1"
    if "mdrdb" in n:
        return "mdrdb"
    return ""


def _attach_macro_columns(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    if "test_spearman" not in df.columns and "test_rmse" not in df.columns:
        return df

    key_cols = ["group", "exp_key", "train_set", "seed"]
    macro_cols = [
        "macro_pm_spearman",
        "macro_pm_rmse",
        "macro_all3_spearman",
        "macro_all3_rmse",
    ]
    for c in macro_cols:
        if c not in df.columns:
            df[c] = pd.NA

    for _, g in df.groupby(key_cols, dropna=False):
        idx = g.index
        rows = {}
        for i, test_set in g["test_set"].items():
            key = _normalize_test_set(test_set)
            if key and key not in rows:
                rows[key] = i

        plat_idx = rows.get("platinum")
        mdr_idx = rows.get("mdrdb")
        tki_idx = rows.get("tki_abl1")

        if plat_idx is not None and mdr_idx is not None:
            if "test_spearman" in df.columns:
                plat_sp = pd.to_numeric(df.at[plat_idx, "test_spearman"], errors="coerce")
                mdr_sp = pd.to_numeric(df.at[mdr_idx, "test_spearman"], errors="coerce")
                if pd.notna(plat_sp) and pd.notna(mdr_sp):
                    df.loc[idx, "macro_pm_spearman"] = float((plat_sp + mdr_sp) / 2.0)
            if "test_rmse" in df.columns:
                plat_rmse = pd.to_numeric(df.at[plat_idx, "test_rmse"], errors="coerce")
                mdr_rmse = pd.to_numeric(df.at[mdr_idx, "test_rmse"], errors="coerce")
                if pd.notna(plat_rmse) and pd.notna(mdr_rmse):
                    df.loc[idx, "macro_pm_rmse"] = float((plat_rmse + mdr_rmse) / 2.0)

        if plat_idx is not None and mdr_idx is not None and tki_idx is not None:
            if "test_spearman" in df.columns:
                plat_sp = pd.to_numeric(df.at[plat_idx, "test_spearman"], errors="coerce")
                mdr_sp = pd.to_numeric(df.at[mdr_idx, "test_spearman"], errors="coerce")
                tki_sp = pd.to_numeric(df.at[tki_idx, "test_spearman"], errors="coerce")
                if pd.notna(plat_sp) and pd.notna(mdr_sp) and pd.notna(tki_sp):
                    df.loc[idx, "macro_all3_spearman"] = float((plat_sp + mdr_sp + tki_sp) / 3.0)
            if "test_rmse" in df.columns:
                plat_rmse = pd.to_numeric(df.at[plat_idx, "test_rmse"], errors="coerce")
                mdr_rmse = pd.to_numeric(df.at[mdr_idx, "test_rmse"], errors="coerce")
                tki_rmse = pd.to_numeric(df.at[tki_idx, "test_rmse"], errors="coerce")
                if pd.notna(plat_rmse) and pd.notna(mdr_rmse) and pd.notna(tki_rmse):
                    df.loc[idx, "macro_all3_rmse"] = float((plat_rmse + mdr_rmse + tki_rmse) / 3.0)

    for c in macro_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", default="results")
    parser.add_argument("--out_full", default="results/ablation_full.csv")
    parser.add_argument("--out_summary", default="results/ablation_summary.csv")
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    rows = []

    for metrics_path in results_dir.rglob("metrics.json"):
        try:
            data = json.loads(metrics_path.read_text())
        except Exception:
            continue

        metrics = data.get("metrics", {})
        config = data.get("config", {})
        exp_name = config.get("exp_name", metrics_path.parent.name)
        exp_key = config.get("exp_key", exp_name)
        group = config.get("group", "")
        seed = config.get("seed")
        train_csvs = config.get("train_csvs", [])
        train_set = _train_set_name(train_csvs)

        best = metrics.get("best", {}) or {}
        best_epoch = best.get("epoch")
        best_val_rmse = best.get("val_rmse")

        val_metrics = _numeric_only(metrics.get("val", {}))

        test_sets = metrics.get("test_sets")
        if isinstance(test_sets, dict) and test_sets:
            for test_name, test_metrics in test_sets.items():
                row = {
                    "group": group,
                    "exp_name": exp_name,
                    "exp_key": exp_key,
                    "seed": seed,
                    "train_set": train_set,
                    "test_set": test_name,
                    "best_epoch": best_epoch,
                    "best_val_rmse": best_val_rmse,
                }
                for k, v in val_metrics.items():
                    row[f"val_{k}"] = v
                for k, v in _numeric_only(test_metrics).items():
                    row[f"test_{k}"] = v
                rows.append(row)
        else:
            test_metrics = _numeric_only(metrics.get("test", {}))
            if test_metrics:
                row = {
                    "group": group,
                    "exp_name": exp_name,
                    "exp_key": exp_key,
                    "seed": seed,
                    "train_set": train_set,
                    "test_set": "test",
                    "best_epoch": best_epoch,
                    "best_val_rmse": best_val_rmse,
                }
                for k, v in val_metrics.items():
                    row[f"val_{k}"] = v
                for k, v in test_metrics.items():
                    row[f"test_{k}"] = v
                rows.append(row)

    if not rows:
        raise SystemExit(f"No metrics.json found under {results_dir}")

    df = pd.DataFrame(rows)
    df = _attach_macro_columns(df)
    out_full = Path(args.out_full)
    out_full.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_full, index=False)

    group_cols = ["group", "exp_key", "train_set", "test_set"]
    num_cols = [c for c in df.columns if c not in group_cols + ["exp_name", "seed"]]

    summary_rows = []
    for keys, group_df in df.groupby(group_cols):
        row = dict(zip(group_cols, keys))
        row["n"] = int(group_df.shape[0])
        for col in num_cols:
            if pd.api.types.is_numeric_dtype(group_df[col]):
                row[f"{col}_mean"] = float(group_df[col].mean())
                row[f"{col}_std"] = float(group_df[col].std(ddof=0))
        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)
    out_summary = Path(args.out_summary)
    out_summary.parent.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(out_summary, index=False)
    print(f"Wrote {out_full} and {out_summary}")


if __name__ == "__main__":
    main()
