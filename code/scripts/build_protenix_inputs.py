#!/usr/bin/env python
"""Build Protenix JSON inputs from cached graphs + CSV metadata."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.ddmuffin_csv import infer_columns, _norm


ION_RESNAMES = {
    "NA", "CL", "K", "CA", "MG", "ZN", "MN", "FE", "CU", "CO", "NI", "CD", "HG", "BR", "IOD",
    "SO4", "PO4", "NO3",
}
WATER_RESNAMES = {"HOH", "WAT", "H2O"}


def _base_dataset_name(csv_path: Path) -> str:
    stem = csv_path.stem
    for suffix in ("_train", "_val", "_test"):
        if stem.endswith(suffix):
            return stem[: -len(suffix)]
    return stem


def _resolve_index(row: pd.Series, idx: int) -> int:
    for col in ("_orig_index", "orig_index", "source_index"):
        if col in row and pd.notna(row[col]):
            try:
                return int(row[col])
            except Exception:
                break
    return int(idx)


def find_structure_path(cache_meta: dict, structures_dir: Path, pdb_id: Optional[str]) -> Optional[Path]:
    if cache_meta.get("protein_path"):
        p = Path(cache_meta["protein_path"])
        if p.is_file():
            return p
    if pdb_id:
        for ext in (".cif", ".mmcif", ".pdb"):
            cand = structures_dir / f"{pdb_id}{ext}"
            if cand.is_file():
                return cand
    return None


def infer_ligand_ccd(struct_path: Path, drug_name: Optional[str] = None) -> Optional[str]:
    try:
        from Bio.PDB import PDBParser, MMCIFParser
    except Exception:
        return None
    parser = MMCIFParser(QUIET=True) if struct_path.suffix in {".cif", ".mmcif"} else PDBParser(QUIET=True)
    try:
        structure = parser.get_structure("struct", str(struct_path))
    except Exception:
        return None
    best = None
    best_atoms = 0
    for model in structure:
        for chain in model:
            for residue in chain:
                hetflag, _, _ = residue.id
                if hetflag.strip() == "" or hetflag.startswith("W"):
                    continue
                resname = residue.resname.strip()
                if resname in WATER_RESNAMES or resname in ION_RESNAMES:
                    continue
                atom_count = len(list(residue.get_atoms()))
                if drug_name and resname.upper() == str(drug_name).upper():
                    return resname
                if atom_count > best_atoms:
                    best_atoms = atom_count
                    best = resname
    return best


def _normalize_ccd(ccd: str) -> str:
    if not ccd:
        return ccd
    ccd = ccd.strip()
    if ccd.upper().startswith("CCD_"):
        return ccd
    return f"CCD_{ccd}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv_path", default=None)
    parser.add_argument("--csv_dir", default="data/raw")
    parser.add_argument("--dataset", default=None)
    parser.add_argument("--cache_dir", default="data/cache")
    parser.add_argument("--structures_dir", default="data/structures")
    parser.add_argument("--out_dir", default="data/inputs/protenix")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    if args.csv_path is None:
        if not args.dataset:
            raise ValueError("Provide --csv_path or --dataset")
        key = _norm(args.dataset)
        candidates = sorted([p for p in Path(args.csv_dir).glob("*.csv") if key in _norm(p.stem)])
        if not candidates:
            raise FileNotFoundError(f"CSV for {args.dataset} not found in {args.csv_dir}")
        csv_path = candidates[0]
    else:
        csv_path = Path(args.csv_path)

    df = pd.read_csv(csv_path)
    dataset_name = _base_dataset_name(csv_path)
    mapping = infer_columns(df)

    cache_dir = Path(args.cache_dir)
    structures_dir = Path(args.structures_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    err_path = out_dir / "errors.jsonl"

    errors = []
    for i, row in df.iterrows():
        if args.limit is not None and i >= args.limit:
            break
        orig_index = _resolve_index(row, i)
        sample_id = f"{dataset_name}_{orig_index}"
        out_path = out_dir / f"{sample_id}.json"
        if args.resume and out_path.exists():
            continue

        cache_path = cache_dir / f"{sample_id}.pt"
        if not cache_path.exists():
            errors.append({"sample_id": sample_id, "error": "cache_missing"})
            continue
        try:
            payload = torch.load(cache_path)
            meta = payload.get("graph", {}).get("meta", {})
        except Exception as e:
            errors.append({"sample_id": sample_id, "error": f"cache_load_failed:{e}"})
            continue

        seq = None
        if mapping.sequence:
            val = row.get(mapping.sequence)
            if isinstance(val, str) and val.strip():
                seq = val.strip()
        if not seq:
            seq = meta.get("protein_sequence") or ""
        if not seq:
            errors.append({"sample_id": sample_id, "error": "missing_sequence"})
            continue

        smiles = None
        if mapping.smiles:
            val = row.get(mapping.smiles)
            if isinstance(val, str) and val.strip():
                smiles = val.strip()
        if not smiles:
            smiles = meta.get("ligand_smiles")

        ligand_value = None
        if smiles:
            ligand_value = smiles
        else:
            ligand_path = None
            if mapping.ligand_path:
                lp = row.get(mapping.ligand_path)
                if isinstance(lp, str) and lp.strip() and Path(lp).is_file():
                    ligand_path = lp.strip()
            if not ligand_path:
                ligand_path = meta.get("ligand_path")
                if isinstance(ligand_path, str) and not Path(ligand_path).is_file():
                    ligand_path = None
            if ligand_path:
                ligand_value = f"FILE_{ligand_path}"
            else:
                pdb_id = None
                if mapping.pdb_id:
                    val = row.get(mapping.pdb_id)
                    if isinstance(val, str) and val.strip():
                        pdb_id = val.strip()
                struct_path = find_structure_path(meta, structures_dir, pdb_id)
                drug_name = row.get(mapping.ligand_id) if mapping.ligand_id else row.get("DRUG")
                ccd = infer_ligand_ccd(struct_path, drug_name=str(drug_name) if drug_name else None) if struct_path else None
                if ccd:
                    ligand_value = _normalize_ccd(ccd)

        if not ligand_value:
            errors.append({"sample_id": sample_id, "error": "missing_ligand"})
            continue

        doc = [
            {
                "name": sample_id,
                "covalent_bonds": [],
                "sequences": [
                    {
                        "proteinChain": {
                            "sequence": seq,
                            "count": 1,
                            "modifications": [],
                        }
                    },
                    {
                        "ligand": {
                            "ligand": ligand_value,
                            "count": 1,
                        }
                    },
                ],
            }
        ]

        try:
            out_path.write_text(json.dumps(doc, indent=2))
        except Exception as e:
            errors.append({"sample_id": sample_id, "error": f"json_write_failed:{e}"})

    if errors:
        with open(err_path, "w") as f:
            for err in errors:
                f.write(json.dumps(err) + "\n")
        print(f"Wrote errors to {err_path}")


if __name__ == "__main__":
    main()
