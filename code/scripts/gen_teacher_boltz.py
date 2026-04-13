#!/usr/bin/env python
"""Generate Boltz teacher affinity predictions for WT/Mut pairs."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.ddmuffin_csv import infer_columns, _norm
from src.tools.boltz_runner import BoltzRunner


def infer_input_columns(columns: List[str]):
    def match(keys):
        norm_cols = {_norm(c): c for c in columns}
        for k in keys:
            if _norm(k) in norm_cols:
                return norm_cols[_norm(k)]
        return None

    wt_col = match(["wt_input", "wt_input_json", "input_json", "boltz_input", "protenix_input"])
    mut_col = match(["mut_input", "mut_input_json", "mutant_input", "mt_input", "mut_input_file"])
    return wt_col, mut_col


def resolve_input_path(row: pd.Series, col: Optional[str], input_dir: Optional[Path], sample_id: str) -> Optional[Path]:
    if col:
        val = row.get(col)
        if isinstance(val, str) and val:
            p = Path(val)
            if p.is_file():
                return p
            if input_dir:
                p2 = input_dir / val
                if p2.is_file():
                    return p2
    if input_dir:
        for suffix in [".json", ".input.json", ".yaml", ".yml"]:
            p = input_dir / f"{sample_id}{suffix}"
            if p.is_file():
                return p
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv_path", default=None)
    parser.add_argument("--csv_dir", default="data/raw")
    parser.add_argument("--dataset", default=None)
    parser.add_argument("--out_dir", default="data/teacher")
    parser.add_argument("--wt_input_dir", default=None)
    parser.add_argument("--mut_input_dir", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--backend", default="boltz", choices=["boltz", "proxy"])
    args = parser.parse_args()

    if args.csv_path is None:
        if not args.dataset:
            raise ValueError("Provide --csv_path or --dataset")
        key = _norm(args.dataset)
        all_csv = sorted(Path(args.csv_dir).glob("*.csv"))
        candidates = []
        for p in all_csv:
            stem = p.stem
            for suffix in ("_train", "_val", "_test"):
                if stem.endswith(suffix):
                    stem = stem[: -len(suffix)]
                    break
            if _norm(stem) == key:
                candidates.append(p)
        if not candidates:
            candidates = [p for p in all_csv if key in _norm(p.stem)]
        if not candidates:
            raise FileNotFoundError(f"CSV for {args.dataset} not found in {args.csv_dir}")
        csv_path = candidates[0]
    else:
        csv_path = Path(args.csv_path)

    df = pd.read_csv(csv_path)
    mapping = infer_columns(df)
    wt_col, mut_col = infer_input_columns(list(df.columns))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{csv_path.stem}.parquet"
    err_path = out_dir / "errors.jsonl"

    existing = None
    if args.resume and out_path.exists():
        existing = pd.read_parquet(out_path)
        existing_ids = set(existing["sample_id"].astype(str).tolist())
    else:
        existing_ids = set()

    wt_dir = Path(args.wt_input_dir) if args.wt_input_dir else None
    mut_dir = Path(args.mut_input_dir) if args.mut_input_dir else None

    def proxy_delta(row: pd.Series) -> Optional[float]:
        # Prefer direct vina column, else average of vina1..vinaN if present.
        if "vina" in df.columns:
            val = row.get("vina")
            if val is not None and not pd.isna(val):
                return float(val)
        vina_cols = [c for c in df.columns if _norm(c).startswith("vina") and c.lower() != "vina"]
        vals = []
        for c in vina_cols:
            v = row.get(c)
            if v is not None and not pd.isna(v):
                vals.append(float(v))
        if vals:
            return float(sum(vals) / len(vals))
        return None

    rows = []
    errors = []
    for i, row in df.iterrows():
        if args.limit is not None and i >= args.limit:
            break
        sample_id = f"{csv_path.stem}_{i}"
        if sample_id in existing_ids:
            continue

        if args.backend == "proxy":
            delta = proxy_delta(row)
            if delta is None:
                rows.append({
                    "sample_id": sample_id,
                    "dataset": csv_path.stem,
                    "index": i,
                    "aff_wt": 0.0,
                    "aff_mut": 0.0,
                    "delta_aff": 0.0,
                    "teacher_conf": 0.0,
                })
                continue
            rows.append({
                "sample_id": sample_id,
                "dataset": csv_path.stem,
                "index": i,
                "aff_wt": 0.0,
                "aff_mut": float(delta),
                "delta_aff": float(delta),
                "teacher_conf": 1.0,
            })
            continue

        wt_input = resolve_input_path(row, wt_col, wt_dir, sample_id)
        mut_input = resolve_input_path(row, mut_col, mut_dir, sample_id)
        if not wt_input or not mut_input:
            errors.append({"sample_id": sample_id, "error": "missing_input_json"})
            continue

        try:
            runner = BoltzRunner(extra_args=["--seed", str(args.seed)] if args.seed is not None else None)
            wt_out = runner.predict(str(wt_input), str(out_dir / sample_id / "wt"))
            mut_out = runner.predict(str(mut_input), str(out_dir / sample_id / "mut"))
            aff_wt = runner.parse_affinity(str(wt_out))
            aff_mut = runner.parse_affinity(str(mut_out))
            rows.append({
                "sample_id": sample_id,
                "dataset": csv_path.stem,
                "index": i,
                "aff_wt": aff_wt,
                "aff_mut": aff_mut,
                "delta_aff": aff_mut - aff_wt,
                "teacher_conf": 1.0,
            })
            print(f"Teacher {sample_id}: {aff_wt:.3f} -> {aff_mut:.3f}")
        except Exception as e:
            errors.append({"sample_id": sample_id, "error": str(e)})

    if rows:
        df_out = pd.DataFrame(rows)
        if existing is not None and not existing.empty:
            df_out = pd.concat([existing, df_out], ignore_index=True)
        df_out.to_parquet(out_path, index=False)
        print(f"Wrote {out_path}")

    if errors:
        with open(err_path, "w") as f:
            for err in errors:
                f.write(json.dumps(err) + "\n")
        print(f"Wrote errors to {err_path}")


if __name__ == "__main__":
    main()
