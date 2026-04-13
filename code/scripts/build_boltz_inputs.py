#!/usr/bin/env python
"""Build Boltz YAML inputs (WT/Mut) from cached graphs + CSV metadata."""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Optional

import torch
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.ddmuffin_csv import infer_columns, _norm


MUT_RE = re.compile(r"([A-Z])(\d+)([A-Z])")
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


def parse_mutations(mutation_str: Optional[str]):
    if not mutation_str or not isinstance(mutation_str, str):
        return []
    muts = []
    for token in re.split(r"[;,/ ]+", mutation_str.strip()):
        if not token:
            continue
        m = MUT_RE.match(token)
        if not m:
            continue
        wt, pos, mt = m.group(1), int(m.group(2)), m.group(3)
        muts.append((pos, wt, mt))
    return muts


def apply_mutations(sequence: str, mutations):
    if not sequence:
        return sequence
    seq = list(sequence)
    for pos, wt, mt in mutations:
        idx = pos - 1
        if idx < 0 or idx >= len(seq):
            continue
        seq[idx] = mt
    return "".join(seq)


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
                hetflag, resseq, _ = residue.id
                if hetflag.strip() == "" or hetflag.startswith("W"):
                    continue
                resname = residue.resname.strip()
                if resname in WATER_RESNAMES or resname in ION_RESNAMES:
                    continue
                atom_count = len(list(residue.get_atoms()))
                if drug_name and resname.upper() == drug_name.upper():
                    return resname
                if atom_count > best_atoms:
                    best_atoms = atom_count
                    best = resname
    return best


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv_path", default=None)
    parser.add_argument("--csv_dir", default="data/raw")
    parser.add_argument("--dataset", default=None)
    parser.add_argument("--cache_dir", default="data/cache")
    parser.add_argument("--structures_dir", default="data/structures")
    parser.add_argument("--out_dir_wt", default="data/inputs/wt")
    parser.add_argument("--out_dir_mut", default="data/inputs/mut")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--use_templates", action="store_true")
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
    out_wt = Path(args.out_dir_wt)
    out_mut = Path(args.out_dir_mut)
    out_wt.mkdir(parents=True, exist_ok=True)
    out_mut.mkdir(parents=True, exist_ok=True)
    err_path = out_wt.parent / "errors.jsonl"

    errors = []
    for i, row in df.iterrows():
        if args.limit is not None and i >= args.limit:
            break
        orig_index = _resolve_index(row, i)
        sample_id = f"{dataset_name}_{orig_index}"
        wt_path = out_wt / f"{sample_id}.yaml"
        mut_path = out_mut / f"{sample_id}.yaml"
        wt_json = out_wt / f"{sample_id}.json"
        mut_json = out_mut / f"{sample_id}.json"
        if args.resume and wt_json.exists() and mut_json.exists():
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

        seq = meta.get("protein_sequence") or ""
        if not seq:
            errors.append({"sample_id": sample_id, "error": "missing_sequence"})
            continue

        muts = parse_mutations(row.get(mapping.mutation) if mapping.mutation else row.get("MUTATION"))
        mut_seq = apply_mutations(seq, muts)

        smiles = None
        if mapping.smiles:
            val = row.get(mapping.smiles)
            if isinstance(val, str) and val.strip():
                smiles = val.strip()
        if not smiles:
            smiles = meta.get("ligand_smiles")

        pdb_id = None
        if mapping.pdb_id:
            val = row.get(mapping.pdb_id)
            if isinstance(val, str) and val.strip():
                pdb_id = val.strip()
        struct_path = find_structure_path(meta, structures_dir, pdb_id)

        ligand_spec = {}
        if smiles:
            ligand_spec["smiles"] = smiles
        else:
            ccd = None
            drug_name = row.get(mapping.ligand_id) if mapping.ligand_id else row.get("DRUG")
            if struct_path:
                ccd = infer_ligand_ccd(struct_path, drug_name=str(drug_name) if drug_name else None)
            if not ccd:
                errors.append({"sample_id": sample_id, "error": "missing_ligand"})
                continue
            ligand_spec["ccd"] = ccd

        def build_doc(sequence: str):
            doc = {
                "version": 1,
                "sequences": [
                    {"protein": {"id": "A", "sequence": sequence, "msa": "empty"}},
                    {"ligand": {"id": "L", **ligand_spec}},
                ],
                "properties": [{"affinity": {"binder": "L"}}],
            }
            if args.use_templates and struct_path:
                doc["templates"] = [{"pdb": str(struct_path)}]
            return doc

        try:
            wt_doc = build_doc(seq)
            mut_doc = build_doc(mut_seq)
            wt_path.write_text(yaml.safe_dump(wt_doc, sort_keys=False))
            mut_path.write_text(yaml.safe_dump(mut_doc, sort_keys=False))
            wt_json.write_text(json.dumps(wt_doc, indent=2))
            mut_json.write_text(json.dumps(mut_doc, indent=2))
        except Exception as e:
            errors.append({"sample_id": sample_id, "error": f"yaml_write_failed:{e}"})

    if errors:
        with open(err_path, "w") as f:
            for err in errors:
                f.write(json.dumps(err) + "\n")
        print(f"Wrote errors to {err_path}")


if __name__ == "__main__":
    main()
