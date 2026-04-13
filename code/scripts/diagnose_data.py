#!/usr/bin/env python
"""Dataset diagnostics for DDMuffin splits."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Dict, Optional, Tuple
import shutil

import pandas as pd

try:
    from rdkit import Chem
    from rdkit.Chem.Scaffolds import MurckoScaffold
except Exception:  # pragma: no cover
    Chem = None
    MurckoScaffold = None

from src.data.ddmuffin_csv import infer_columns
from src.tools.posebusters_filter import run_posebusters


TARGET_PATTERNS = [
    r"uniprot",
    r"gene",
    r"target",
    r"protein",
    r"pdb",
]


def infer_target_col(columns) -> Optional[str]:
    for pat in TARGET_PATTERNS:
        for c in columns:
            if re.search(pat, c, re.IGNORECASE):
                return c
    return None


def infer_smiles_col(columns) -> Optional[str]:
    for c in columns:
        if re.search(r"smiles", c, re.IGNORECASE):
            return c
    return None


def murcko_scaffold(smiles: str) -> Optional[str]:
    if Chem is None or MurckoScaffold is None:
        return None
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        scaffold = MurckoScaffold.GetScaffoldForMol(mol)
        return Chem.MolToSmiles(scaffold) if scaffold is not None else None
    except Exception:
        return None


def load_split(splits_dir: Path, dataset: str, split: str) -> Optional[Path]:
    path = splits_dir / f"{dataset}_{split}.csv"
    if path.exists():
        return path
    low = dataset.lower()
    alt = splits_dir / f"{low}_{split}.csv"
    if alt.exists():
        return alt
    return None


def resolve_raw_csv(raw_dir: Path, dataset: str) -> Optional[Path]:
    key = re.sub(r"[^a-z0-9]", "", dataset.lower())
    for p in raw_dir.glob("*.csv"):
        stem = re.sub(r"[^a-z0-9]", "", p.stem.lower())
        if key in stem:
            return p
    return None


def compute_label_stats(df: pd.DataFrame, ddg_col: str) -> Dict[str, float]:
    values = pd.to_numeric(df[ddg_col], errors="coerce")
    values = values.dropna()
    missing_rate = 1.0 - float(values.size) / float(len(df)) if len(df) else 1.0
    if values.empty:
        return {
            "label_col": ddg_col,
            "n": 0,
            "min": float("nan"),
            "mean": float("nan"),
            "max": float("nan"),
            "std": float("nan"),
            "missing_rate": missing_rate,
        }
    return {
        "label_col": ddg_col,
        "n": int(values.size),
        "min": float(values.min()),
        "mean": float(values.mean()),
        "max": float(values.max()),
        "std": float(values.std()),
        "missing_rate": missing_rate,
    }


def compute_pb_passrate(df: pd.DataFrame, mapping, limit: int = 0) -> Tuple[int, int, int]:
    used = 0
    passed = 0
    total = 0
    for idx, row in df.iterrows():
        if limit and total >= limit:
            break
        total += 1
        sp = None
        lp = None
        if mapping.structure_path:
            sp = row.get(mapping.structure_path)
        if mapping.protein_path and not sp:
            sp = row.get(mapping.protein_path)
        if mapping.ligand_path:
            lp = row.get(mapping.ligand_path)
        if not sp or not lp:
            continue
        used += 1
        try:
            res = run_posebusters(lp, protein=sp, mol_true=None)
            if res.score > 0.999:
                passed += 1
        except Exception:
            continue
    return used, passed, total


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw_dir", default="data/raw")
    parser.add_argument("--splits_dir", default="data/splits")
    parser.add_argument("--out_dir", default="results/diag")
    parser.add_argument("--recompute_pb", action="store_true")
    parser.add_argument("--pb_limit", type=int, default=0)
    args = parser.parse_args()

    raw_dir = Path(args.raw_dir)
    splits_dir = Path(args.splits_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    datasets = sorted({p.stem.replace("_train", "") for p in splits_dir.glob("*_train.csv")})
    if not datasets:
        raise SystemExit(f"No *_train.csv found in {splits_dir}")

    if args.recompute_pb and shutil.which("bust") is None:
        print("PoseBusters CLI (bust) not found; skipping recompute_pb.")
        args.recompute_pb = False

    dataset_rows = []
    label_rows = []
    pb_rows = []

    for ds in datasets:
        train_path = load_split(splits_dir, ds, "train")
        val_path = load_split(splits_dir, ds, "val")
        test_path = load_split(splits_dir, ds, "test")

        n_train = n_val = n_test = 0
        combined = []
        for path, name in ((train_path, "train"), (val_path, "val"), (test_path, "test")):
            if path and path.exists():
                df = pd.read_csv(path)
                if name == "train":
                    n_train = len(df)
                elif name == "val":
                    n_val = len(df)
                else:
                    n_test = len(df)
                combined.append(df)

        if combined:
            all_df = pd.concat(combined, ignore_index=True)
        else:
            all_df = pd.DataFrame()

        target_col = infer_target_col(list(all_df.columns)) if not all_df.empty else None
        mapping = infer_columns(all_df) if not all_df.empty else None
        if target_col is None and mapping is not None:
            target_col = mapping.pdb_id or mapping.sequence

        smiles_col = infer_smiles_col(list(all_df.columns)) if not all_df.empty else None
        if smiles_col is None and mapping is not None:
            smiles_col = mapping.smiles or mapping.ligand_id

        if target_col and target_col in all_df.columns:
            unique_targets = all_df[target_col].astype(str).nunique(dropna=True)
        else:
            unique_targets = float("nan")

        unique_scaffolds = float("nan")
        if smiles_col and smiles_col in all_df.columns:
            if Chem is not None and MurckoScaffold is not None:
                scaffolds = []
                for smi in all_df[smiles_col].dropna().astype(str).tolist():
                    scaf = murcko_scaffold(smi)
                    if scaf:
                        scaffolds.append(scaf)
                unique_scaffolds = len(set(scaffolds)) if scaffolds else float("nan")
            else:
                unique_scaffolds = all_df[smiles_col].astype(str).nunique(dropna=True)

        dataset_rows.append({
            "dataset": ds,
            "n_train": n_train,
            "n_val": n_val,
            "n_test": n_test,
            "unique_targets": unique_targets,
            "unique_ligand_scaffolds": unique_scaffolds,
        })

        raw_csv = resolve_raw_csv(raw_dir, ds)
        if raw_csv and raw_csv.exists():
            raw_df = pd.read_csv(raw_csv)
            mapping_raw = infer_columns(raw_df)
            ddg_col = mapping_raw.ddg
            if ddg_col:
                stats = compute_label_stats(raw_df, ddg_col)
                stats["dataset"] = ds
                label_rows.append(stats)
            else:
                label_rows.append({"dataset": ds, "label_col": "", "n": 0})
        else:
            label_rows.append({"dataset": ds, "label_col": "", "n": 0})

        pb_entry = {"dataset": ds, "used": 0, "total": 0, "pass_rate": float("nan"), "note": "not_computed"}
        if args.recompute_pb and test_path and test_path.exists():
            test_df = pd.read_csv(test_path)
            mapping_test = infer_columns(test_df)
            used, passed, total = compute_pb_passrate(test_df, mapping_test, limit=args.pb_limit)
            pb_entry = {
                "dataset": ds,
                "used": used,
                "total": total,
                "pass_rate": passed / max(1, used),
                "note": "computed" if used else "no_structures",
            }
        pb_rows.append(pb_entry)

    dataset_df = pd.DataFrame(dataset_rows)
    label_df = pd.DataFrame(label_rows)
    pb_df = pd.DataFrame(pb_rows)

    dataset_df.to_csv(out_dir / "dataset_stats.csv", index=False)
    label_df.to_csv(out_dir / "label_stats.csv", index=False)
    pb_df.to_csv(out_dir / "pb_passrate.csv", index=False)
    def _df_markdown(df: pd.DataFrame) -> str:
        try:
            return df.to_markdown(index=False)
        except Exception:
            return df.to_csv(index=False)

    report_lines = ["# Dataset diagnostics", "", "## Split sizes", _df_markdown(dataset_df), ""]
    report_lines += ["## Label stats", _df_markdown(label_df), ""]
    report_lines += ["## PoseBusters pass rate", _df_markdown(pb_df), ""]
    (out_dir / "diag_report.md").write_text("\n".join(report_lines))

    print(f"Wrote diagnostics to {out_dir}")


if __name__ == "__main__":
    main()
