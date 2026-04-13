#!/usr/bin/env python
"""Backfill ligand_path in cache by extracting ligand pose from structure files.

For each cached sample:
1) Read structure path from cache meta.
2) Extract the largest non-water/non-ion hetero residue as ligand pose.
3) Save ligand pose to data/ligand_poses/<dataset>/<sample_id>.pdb
4) Update both payload["meta"]["ligand_path"] and payload["graph"]["meta"]["ligand_path"].
"""
from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import torch

try:
    from Bio.PDB import MMCIFParser, PDBIO, PDBParser, Select
except Exception as exc:  # pragma: no cover
    raise RuntimeError("BioPython is required for ligand extraction.") from exc


WATER_RESNAMES = {"HOH", "WAT", "DOD", "H2O"}
ION_RESNAMES = {
    "NA",
    "CL",
    "K",
    "CA",
    "MG",
    "ZN",
    "MN",
    "FE",
    "CU",
    "CO",
    "NI",
    "CD",
    "HG",
    "BR",
    "IOD",
    "SO4",
    "PO4",
    "NO3",
}


@dataclass
class LigandResidue:
    model_id: int
    chain_id: str
    residue_id: Tuple[str, int, str]
    resname: str
    atom_count: int


class SingleResidueSelect(Select):
    def __init__(self, model_id: int, chain_id: str, residue_id: Tuple[str, int, str]):
        super().__init__()
        self.model_id = model_id
        self.chain_id = chain_id
        self.residue_id = residue_id

    def accept_model(self, model) -> int:
        return 1 if int(model.id) == int(self.model_id) else 0

    def accept_chain(self, chain) -> int:
        return 1 if chain.id == self.chain_id else 0

    def accept_residue(self, residue) -> int:
        return 1 if residue.id == self.residue_id else 0


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (s or "").lower())


def _pick_ligand_residue(structure_path: Path, ligand_hint: Optional[str] = None) -> Optional[LigandResidue]:
    suffix = structure_path.suffix.lower()
    parser = MMCIFParser(QUIET=True) if suffix in {".cif", ".mmcif"} else PDBParser(QUIET=True)
    structure = parser.get_structure("complex", str(structure_path))

    candidates: List[LigandResidue] = []
    ligand_hint_n = _norm(ligand_hint or "")
    for model in structure:
        for chain in model:
            for residue in chain:
                hetflag, _, _ = residue.id
                if hetflag == " ":
                    continue
                resname = residue.get_resname().strip().upper()
                if resname in WATER_RESNAMES or resname in ION_RESNAMES:
                    continue
                atom_count = len(list(residue.get_atoms()))
                if atom_count <= 0:
                    continue
                candidates.append(
                    LigandResidue(
                        model_id=int(model.id),
                        chain_id=chain.id,
                        residue_id=residue.id,
                        resname=resname,
                        atom_count=atom_count,
                    )
                )

    if not candidates:
        return None

    # Prefer explicit 3-letter matching if hint exists (e.g., "STI").
    if ligand_hint_n:
        exact = [c for c in candidates if _norm(c.resname) == ligand_hint_n]
        if exact:
            return max(exact, key=lambda x: x.atom_count)

    # Fallback: largest hetero residue.
    return max(candidates, key=lambda x: x.atom_count)


def _extract_one(cache_path: Path, out_root: Path, overwrite: bool = False) -> Tuple[str, str, Optional[str]]:
    payload = torch.load(cache_path, map_location="cpu")
    sample_id = payload.get("id", cache_path.stem)

    meta = payload.setdefault("meta", {})
    graph = payload.setdefault("graph", {})
    graph_meta = graph.setdefault("meta", {})

    dataset = meta.get("dataset")
    if not dataset:
        # sample_id is typically "<dataset>_<index>"
        dataset = sample_id.rsplit("_", 1)[0] if "_" in sample_id else "unknown"
    dataset = str(dataset)

    current_lp = meta.get("ligand_path") or graph_meta.get("ligand_path")
    if current_lp and Path(str(current_lp)).is_file() and not overwrite:
        return sample_id, "skip_existing", str(current_lp)

    structure_path = meta.get("structure_path") or graph_meta.get("protein_path")
    if not structure_path:
        return sample_id, "missing_structure_path", None
    structure_file = Path(str(structure_path))
    if not structure_file.is_file():
        return sample_id, "structure_not_found", None

    ligand_hint = meta.get("ligand_id") or graph_meta.get("ligand_id")
    ligand_res = _pick_ligand_residue(structure_file, ligand_hint=ligand_hint)
    if ligand_res is None:
        return sample_id, "no_ligand_residue", None

    suffix = structure_file.suffix.lower()
    parser = MMCIFParser(QUIET=True) if suffix in {".cif", ".mmcif"} else PDBParser(QUIET=True)
    structure = parser.get_structure("complex", str(structure_file))

    out_dir = out_root / dataset
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{sample_id}.pdb"

    io = PDBIO()
    io.set_structure(structure)
    selector = SingleResidueSelect(ligand_res.model_id, ligand_res.chain_id, ligand_res.residue_id)
    io.save(str(out_path), selector)

    if not out_path.is_file() or out_path.stat().st_size == 0:
        return sample_id, "ligand_export_failed", None

    lp = str(out_path)
    meta["ligand_path"] = lp
    graph_meta["ligand_path"] = lp
    meta["ligand_pose_source"] = "structure_extract"
    graph_meta["ligand_pose_source"] = "structure_extract"
    meta["ligand_resname"] = ligand_res.resname
    meta["ligand_chain"] = ligand_res.chain_id
    meta["ligand_resseq"] = int(ligand_res.residue_id[1])

    torch.save(payload, cache_path)
    return sample_id, "ok", lp


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache_dir", default="data/cache")
    parser.add_argument("--out_dir", default="data/ligand_poses")
    parser.add_argument("--dataset", default=None, help="Only process cache files with this dataset prefix")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Skip samples already containing valid ligand_path")
    parser.add_argument("--errors_path", default="data/ligand_poses/errors.jsonl")
    parser.add_argument("--manifest_path", default="data/ligand_poses/manifest.jsonl")
    args = parser.parse_args()

    cache_dir = Path(args.cache_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(cache_dir.glob("*.pt"))
    if args.dataset:
        key = _norm(args.dataset)
        files = [p for p in files if _norm(p.stem).startswith(key)]

    if args.limit is not None:
        files = files[: args.limit]

    manifest = Path(args.manifest_path)
    errors = Path(args.errors_path)
    manifest.parent.mkdir(parents=True, exist_ok=True)
    errors.parent.mkdir(parents=True, exist_ok=True)

    stats = {"ok": 0, "skip_existing": 0, "missing_structure_path": 0, "structure_not_found": 0, "no_ligand_residue": 0, "ligand_export_failed": 0}
    with manifest.open("a", encoding="utf-8") as mf, errors.open("a", encoding="utf-8") as ef:
        for idx, cache_path in enumerate(files, start=1):
            try:
                # For resume mode, quickly skip if valid ligand path already present.
                if args.resume and not args.overwrite:
                    payload = torch.load(cache_path, map_location="cpu")
                    meta = payload.get("meta", {})
                    graph_meta = payload.get("graph", {}).get("meta", {})
                    existing = meta.get("ligand_path") or graph_meta.get("ligand_path")
                    if existing and Path(str(existing)).is_file():
                        sid = payload.get("id", cache_path.stem)
                        stats["skip_existing"] += 1
                        mf.write(json.dumps({"sample_id": sid, "status": "skip_existing", "ligand_path": str(existing)}) + "\n")
                        continue

                sample_id, status, ligand_path = _extract_one(cache_path, out_dir, overwrite=args.overwrite)
                if status in stats:
                    stats[status] += 1
                else:
                    stats[status] = 1
                rec = {"sample_id": sample_id, "status": status}
                if ligand_path:
                    rec["ligand_path"] = ligand_path
                if status == "ok":
                    mf.write(json.dumps(rec) + "\n")
                else:
                    ef.write(json.dumps(rec) + "\n")
            except Exception as exc:
                sid = cache_path.stem
                stats["unexpected_error"] = stats.get("unexpected_error", 0) + 1
                ef.write(json.dumps({"sample_id": sid, "status": "unexpected_error", "error": str(exc)}) + "\n")

            if idx % 200 == 0:
                print(f"[{idx}/{len(files)}] {stats}")

    print("Done.")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
