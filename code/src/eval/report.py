"""Experiment reporting helpers and ablation aggregation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Optional

import pandas as pd


def write_metrics(exp_dir: str, metrics: Dict, extra: Optional[Dict] = None) -> Path:
    exp_dir = Path(exp_dir)
    exp_dir.mkdir(parents=True, exist_ok=True)
    payload = {"metrics": metrics}
    if extra:
        payload.update(extra)
    path = exp_dir / "metrics.json"
    path.write_text(json.dumps(payload, indent=2))
    return path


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


def _train_set_name(train_csvs: list) -> str:
    if not train_csvs:
        return ""
    names = sorted({_dataset_from_csv(p) for p in train_csvs})
    return "+".join(names)


def aggregate_wide(results_dir: str, out_csv: str) -> Path:
    results_dir = Path(results_dir)
    rows = []
    for metrics_path in results_dir.rglob("metrics.json"):
        try:
            data = json.loads(metrics_path.read_text())
        except Exception:
            continue
        metrics = data.get("metrics", {})
        config = data.get("config", {})
        row = {"exp": metrics_path.parent.name}
        # flatten metrics dict
        for k, v in metrics.items():
            if isinstance(v, dict):
                for kk, vv in v.items():
                    row[f"{k}_{kk}"] = vv
            else:
                row[k] = v
        for k, v in config.items():
            if isinstance(v, (str, int, float, bool)):
                row[f"cfg_{k}"] = v
        rows.append(row)
    if not rows:
        raise RuntimeError(f"No metrics.json found under {results_dir}")
    df = pd.DataFrame(rows)
    out_path = Path(out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    return out_path


def aggregate_long(results_dir: str) -> pd.DataFrame:
    results_dir = Path(results_dir)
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
        train_set = _train_set_name(train_csvs) or config.get("datasets", "")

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
        raise RuntimeError(f"No metrics.json found under {results_dir}")

    return pd.DataFrame(rows)


def summarize_long(df: pd.DataFrame) -> pd.DataFrame:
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
    return pd.DataFrame(summary_rows)


def _find_metric_column(df: pd.DataFrame, base: str) -> Optional[str]:
    for cand in (f"{base}_mean", base):
        if cand in df.columns:
            return cand
    return None


def top_configs(summary_df: pd.DataFrame, top_k: int = 3) -> list:
    if summary_df.empty:
        return []
    mix_df = summary_df
    if "train_set" in summary_df.columns:
        mask = summary_df["train_set"].astype(str).str.contains("mix", case=False, na=False)
        if mask.any():
            mix_df = summary_df[mask].copy()

    spearman_col = _find_metric_column(mix_df, "test_spearman")
    if spearman_col is None:
        return []

    def match_test(name: str, key: str) -> bool:
        return key in str(name).lower()

    rows = []
    for exp_key, exp_df in mix_df.groupby("exp_key"):
        plat = exp_df[exp_df["test_set"].apply(lambda x: match_test(x, "platinum"))]
        mdr = exp_df[exp_df["test_set"].apply(lambda x: match_test(x, "mdrdb"))]
        if plat.empty or mdr.empty:
            continue
        plat_score = float(plat[spearman_col].mean())
        mdr_score = float(mdr[spearman_col].mean())
        score = (plat_score + mdr_score) / 2.0
        rows.append({
            "exp_key": exp_key,
            "score": score,
            "platinum_spearman": plat_score,
            "mdrdb_spearman": mdr_score,
        })

    rows.sort(key=lambda x: x["score"], reverse=True)
    return rows[:top_k]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", default="results")
    parser.add_argument("--out_csv", default="results/ablation.csv")
    parser.add_argument("--format", choices=["wide", "long"], default="wide")
    parser.add_argument("--summary_csv", default=None)
    parser.add_argument("--top_configs_json", default=None)
    parser.add_argument("--top_k", type=int, default=3)
    args = parser.parse_args()

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    long_df = None
    if args.format == "wide":
        path = aggregate_wide(args.results_dir, args.out_csv)
    else:
        long_df = aggregate_long(args.results_dir)
        long_df.to_csv(out_csv, index=False)
        path = out_csv

    if args.summary_csv or args.top_configs_json:
        if long_df is None:
            long_df = aggregate_long(args.results_dir)
        summary_df = summarize_long(long_df)
        if args.summary_csv:
            summary_path = Path(args.summary_csv)
            summary_path.parent.mkdir(parents=True, exist_ok=True)
            summary_df.to_csv(summary_path, index=False)
        if args.top_configs_json:
            topk = top_configs(summary_df, top_k=args.top_k)
            top_path = Path(args.top_configs_json)
            top_path.parent.mkdir(parents=True, exist_ok=True)
            top_path.write_text(json.dumps(topk, indent=2))

    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
