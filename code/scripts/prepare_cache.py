#!/usr/bin/env python
"""Prepare cached interface graphs/features from DDMuffin CSVs."""
from __future__ import annotations

import argparse
import json
import os
import sys
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, Optional

import torch
import requests

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.ddmuffin_csv import iter_rows
from src.data.graph_builder import build_interface_graph


RCSB_MMCIF = "https://files.rcsb.org/download/{pdb_id}.cif"
RCSB_PDB = "https://files.rcsb.org/download/{pdb_id}.pdb"


def download_pdb(pdb_id: str, out_dir: Path) -> Optional[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    pdb_id = pdb_id.upper()
    cif_path = out_dir / f"{pdb_id}.cif"
    if cif_path.exists():
        return cif_path
    for url_tmpl, path in [(RCSB_MMCIF, cif_path), (RCSB_PDB, out_dir / f"{pdb_id}.pdb")]:
        url = url_tmpl.format(pdb_id=pdb_id)
        try:
            r = requests.get(url, timeout=30)
            if r.status_code == 200 and len(r.content) > 0:
                path.write_bytes(r.content)
                return path
        except Exception:
            continue
    return None


def _resolve_path(path_value: Optional[str], base_dir: Path) -> Optional[str]:
    if not path_value or not isinstance(path_value, str):
        return None
    p = Path(path_value)
    if p.is_file():
        return str(p)
    # try relative to base dir
    p2 = base_dir / path_value
    if p2.is_file():
        return str(p2)
    return None


def build_one(row: Dict, dataset_name: str, out_dir: Path, structure_dir: Path, overwrite: bool) -> Optional[Path]:
    idx = row.get("_index")
    sample_id = f"{dataset_name}_{idx}"
    out_path = out_dir / f"{sample_id}.pt"
    if out_path.exists() and not overwrite:
        return out_path

    pdb_id = row.get("pdb_id")
    structure_path = row.get("structure_path") or row.get("protein_path")
    ligand_path = row.get("ligand_path")
    base_dir = Path(row.get("_csv_dir", "."))

    structure_path = _resolve_path(structure_path, base_dir)
    ligand_path = _resolve_path(ligand_path, base_dir)

    if not structure_path and pdb_id:
        downloaded = download_pdb(str(pdb_id), structure_dir)
        structure_path = str(downloaded) if downloaded else None

    graph = build_interface_graph(
        sequence=row.get("sequence"),
        smiles=row.get("smiles"),
        protein_path=structure_path,
        ligand_path=ligand_path,
        ligand_id=row.get("ligand_id"),
    )

    payload = {
        "id": sample_id,
        "graph": graph,
        "labels": {
            "ddg": row.get("ddg"),
            "affinity": row.get("affinity"),
        },
        "meta": {
            "pdb_id": pdb_id,
            "mutation": row.get("mutation"),
            "dataset": row.get("dataset") or dataset_name,
            "structure_path": structure_path,
            "ligand_path": ligand_path,
        },
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out_path)
    return out_path


def _norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def _base_dataset_name(path: Path) -> str:
    stem = path.stem
    for suffix in ("_train", "_val", "_test"):
        if stem.endswith(suffix):
            return stem[: -len(suffix)]
    return stem


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv_dir", default="data/raw")
    parser.add_argument("--out_dir", default="data/cache")
    parser.add_argument("--structure_dir", default="data/structures")
    parser.add_argument("--dataset", default=None, help="Only process CSVs matching this name/substring")
    parser.add_argument("--task", default="all", choices=["all", "affinity", "ddg"])
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Skip cached samples (default behavior)")
    parser.add_argument("--max_rows", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None, help="Alias of --max_rows")
    args = parser.parse_args()

    csv_dir = Path(args.csv_dir)
    out_dir = Path(args.out_dir)
    structure_dir = Path(args.structure_dir)

    csv_files = sorted(csv_dir.glob("*.csv"))
    if args.dataset:
        key = _norm(args.dataset)
        exact = [p for p in csv_files if _norm(_base_dataset_name(p)) == key]
        if exact:
            csv_files = exact
        else:
            # Fallback to substring matching if no exact normalized hit.
            csv_files = [p for p in csv_files if key in _norm(p.stem)]
    if not csv_files:
        raise RuntimeError(f"No CSV files found in {csv_dir}")
    if args.limit is not None:
        args.max_rows = args.limit

    errors = []
    futures = {}
    if args.overwrite and args.resume:
        print("Both --overwrite and --resume were set; proceeding with overwrite.")
    overwrite = bool(args.overwrite)
    with ThreadPoolExecutor(max_workers=args.num_workers) as ex:
        for csv_path in csv_files:
            dataset_name = csv_path.stem
            task = None
            if args.task == "affinity":
                task = "affinity"
            elif args.task == "ddg":
                task = "ddg"
            for i, row in enumerate(iter_rows(csv_path, task=task)):
                if args.max_rows and i >= args.max_rows:
                    break
                row["_csv_dir"] = str(csv_path.parent)
                sample_id = f"{dataset_name}_{row.get('_index')}"
                futures[ex.submit(build_one, row, dataset_name, out_dir, structure_dir, overwrite)] = sample_id

        for fut in as_completed(futures):
            sample_id = futures[fut]
            try:
                result = fut.result()
                if result:
                    print(f"Cached: {result}")
            except Exception as e:
                errors.append({"sample_id": sample_id, "error": str(e)})
                print(f"Error: {sample_id} {e}")

    if errors:
        err_path = out_dir / "errors.jsonl"
        with open(err_path, "w") as f:
            for err in errors:
                f.write(json.dumps(err) + "\n")
        print(f"Wrote errors to {err_path}")


if __name__ == "__main__":
    main()
