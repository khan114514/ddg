#!/usr/bin/env python
"""Backfill missing ligand_path using docking (preferred) or optional RDKit fallback.

Default behavior (`--backend auto`, no `--allow_rdkit_pose`):
- Requires `smina` binary.
- Uses sample `structure_path` as receptor and sample `smiles` as ligand.
- Writes docked ligand pose to: data/ligand_poses_docked/<dataset>/<sample_id>.sdf
- Updates cache fields: meta.ligand_path, graph.meta.ligand_path.

If `--allow_rdkit_pose` is enabled and docking backend is unavailable/fails:
- Generates a centered RDKit conformer as non-docking fallback.
- Marks source as `rdkit_centered` for downstream filtering.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch

try:
    from rdkit import Chem
    from rdkit.Chem import AllChem
except Exception as exc:  # pragma: no cover
    raise RuntimeError("RDKit is required.") from exc

try:
    from Bio.PDB import MMCIFParser, PDBIO, PDBParser
except Exception as exc:  # pragma: no cover
    raise RuntimeError("BioPython is required.") from exc


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (s or "").lower())


@dataclass
class DockConfig:
    backend: str
    box_size: float
    exhaustiveness: int
    seed: int
    cpu: int
    timeout_sec: int
    allow_rdkit_pose: bool


def _has_smina() -> bool:
    return shutil.which("smina") is not None


def _has_vina() -> bool:
    return shutil.which("vina") is not None


def _has_obabel() -> bool:
    return shutil.which("obabel") is not None


def _prepare_ligand_sdf(smiles: str, out_sdf: Path) -> None:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")
    mol = Chem.AddHs(mol)
    # ETKDG + UFF gives a reasonable 3D initialization before docking.
    if AllChem.EmbedMolecule(mol, AllChem.ETKDGv3()) != 0:
        raise RuntimeError("RDKit embed failed.")
    try:
        AllChem.UFFOptimizeMolecule(mol, maxIters=500)
    except Exception:
        pass
    writer = Chem.SDWriter(str(out_sdf))
    writer.write(mol)
    writer.close()
    if not out_sdf.is_file() or out_sdf.stat().st_size == 0:
        raise RuntimeError(f"Failed to write ligand SDF: {out_sdf}")


def _structure_to_pdb(structure_path: Path, out_pdb: Path) -> Path:
    suffix = structure_path.suffix.lower()
    if suffix == ".pdb":
        return structure_path
    parser = MMCIFParser(QUIET=True) if suffix in {".cif", ".mmcif"} else PDBParser(QUIET=True)
    structure = parser.get_structure("complex", str(structure_path))
    io = PDBIO()
    io.set_structure(structure)
    io.save(str(out_pdb))
    if not out_pdb.is_file() or out_pdb.stat().st_size == 0:
        raise RuntimeError(f"Failed to convert structure to PDB: {structure_path}")
    return out_pdb


def _protein_center(structure_path: Path) -> Tuple[float, float, float]:
    suffix = structure_path.suffix.lower()
    parser = MMCIFParser(QUIET=True) if suffix in {".cif", ".mmcif"} else PDBParser(QUIET=True)
    structure = parser.get_structure("complex", str(structure_path))

    ca_coords = []
    all_coords = []
    for model in structure:
        for chain in model:
            for residue in chain:
                hetflag = residue.id[0]
                if hetflag != " ":
                    continue
                for atom in residue.get_atoms():
                    coord = atom.get_coord().astype(np.float32)
                    all_coords.append(coord)
                if "CA" in residue:
                    ca_coords.append(residue["CA"].get_coord().astype(np.float32))

    coords = ca_coords if ca_coords else all_coords
    if not coords:
        raise RuntimeError("No protein coordinates available to define docking box center.")
    center = np.mean(np.stack(coords, axis=0), axis=0)
    return float(center[0]), float(center[1]), float(center[2])


def _dock_with_smina(
    receptor_pdb: Path,
    ligand_in_sdf: Path,
    ligand_out_sdf: Path,
    center: Tuple[float, float, float],
    cfg: DockConfig,
) -> None:
    cx, cy, cz = center
    cmd = [
        "smina",
        "--receptor",
        str(receptor_pdb),
        "--ligand",
        str(ligand_in_sdf),
        "--center_x",
        f"{cx:.4f}",
        "--center_y",
        f"{cy:.4f}",
        "--center_z",
        f"{cz:.4f}",
        "--size_x",
        f"{cfg.box_size:.2f}",
        "--size_y",
        f"{cfg.box_size:.2f}",
        "--size_z",
        f"{cfg.box_size:.2f}",
        "--exhaustiveness",
        str(cfg.exhaustiveness),
        "--seed",
        str(cfg.seed),
        "--num_modes",
        "1",
        "--cpu",
        str(cfg.cpu),
        "--out",
        str(ligand_out_sdf),
    ]
    env = os.environ.copy()
    env["PYTHONNOUSERSITE"] = "1"
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=cfg.timeout_sec)
    if proc.returncode != 0:
        raise RuntimeError(f"smina failed: {proc.stderr.strip()[:400]}")
    if not ligand_out_sdf.is_file() or ligand_out_sdf.stat().st_size == 0:
        raise RuntimeError("smina produced no output ligand pose.")


def _obabel_convert(in_path: Path, out_path: Path, extra_args: Optional[list[str]] = None, timeout_sec: int = 180) -> None:
    cmd = ["obabel", str(in_path), "-O", str(out_path)]
    if extra_args:
        cmd.extend(extra_args)
    env = os.environ.copy()
    env["PYTHONNOUSERSITE"] = "1"
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=timeout_sec)
    if proc.returncode != 0:
        raise RuntimeError(f"obabel convert failed ({in_path} -> {out_path}): {proc.stderr.strip()[:400]}")
    if not out_path.is_file() or out_path.stat().st_size == 0:
        raise RuntimeError(f"obabel output missing: {out_path}")


def _dock_with_vina(
    receptor_pdb: Path,
    ligand_in_sdf: Path,
    ligand_out_sdf: Path,
    center: Tuple[float, float, float],
    cfg: DockConfig,
    work_dir: Path,
) -> None:
    receptor_pdbqt = work_dir / "receptor.pdbqt"
    ligand_pdbqt = work_dir / "ligand_in.pdbqt"
    out_pdbqt = work_dir / "ligand_out.pdbqt"

    # Convert receptor/ligand to pdbqt
    # Receptor must be rigid PDBQT for vina.
    _obabel_convert(receptor_pdb, receptor_pdbqt, extra_args=["-xr"], timeout_sec=cfg.timeout_sec)
    _obabel_convert(ligand_in_sdf, ligand_pdbqt, timeout_sec=cfg.timeout_sec)

    cx, cy, cz = center
    cmd = [
        "vina",
        "--receptor",
        str(receptor_pdbqt),
        "--ligand",
        str(ligand_pdbqt),
        "--center_x",
        f"{cx:.4f}",
        "--center_y",
        f"{cy:.4f}",
        "--center_z",
        f"{cz:.4f}",
        "--size_x",
        f"{cfg.box_size:.2f}",
        "--size_y",
        f"{cfg.box_size:.2f}",
        "--size_z",
        f"{cfg.box_size:.2f}",
        "--exhaustiveness",
        str(cfg.exhaustiveness),
        "--seed",
        str(cfg.seed),
        "--cpu",
        str(cfg.cpu),
        "--num_modes",
        "1",
        "--out",
        str(out_pdbqt),
    ]
    env = os.environ.copy()
    env["PYTHONNOUSERSITE"] = "1"
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=cfg.timeout_sec)
    if proc.returncode != 0:
        raise RuntimeError(f"vina failed: {proc.stderr.strip()[:400]}")
    if not out_pdbqt.is_file() or out_pdbqt.stat().st_size == 0:
        raise RuntimeError("vina produced no docked pose.")

    # Convert docked pdbqt back to sdf for downstream RDKit/PoseBusters parsing.
    _obabel_convert(out_pdbqt, ligand_out_sdf, timeout_sec=cfg.timeout_sec)


def _center_rdkit_pose(ligand_in_sdf: Path, ligand_out_sdf: Path, center: Tuple[float, float, float]) -> None:
    suppl = Chem.SDMolSupplier(str(ligand_in_sdf), removeHs=False)
    mol = next((m for m in suppl if m is not None), None)
    if mol is None or mol.GetNumConformers() == 0:
        raise RuntimeError("Failed to load embedded ligand for RDKit fallback.")
    conf = mol.GetConformer()
    pts = np.array([list(conf.GetAtomPosition(i)) for i in range(mol.GetNumAtoms())], dtype=np.float32)
    ligand_center = pts.mean(axis=0)
    target_center = np.array(center, dtype=np.float32)
    shift = target_center - ligand_center
    for i in range(mol.GetNumAtoms()):
        p = conf.GetAtomPosition(i)
        conf.SetAtomPosition(i, (float(p.x + shift[0]), float(p.y + shift[1]), float(p.z + shift[2])))
    writer = Chem.SDWriter(str(ligand_out_sdf))
    writer.write(mol)
    writer.close()
    if not ligand_out_sdf.is_file() or ligand_out_sdf.stat().st_size == 0:
        raise RuntimeError("Failed to write RDKit fallback pose.")


def _select_backend(name: str) -> Optional[str]:
    if name == "smina":
        return "smina" if _has_smina() else None
    if name == "vina":
        return "vina" if (_has_vina() and _has_obabel()) else None
    if name == "auto":
        if _has_smina():
            return "smina"
        if _has_vina() and _has_obabel():
            return "vina"
        return None
    return None


def _process_one(cache_path: Path, out_root: Path, work_root: Path, cfg: DockConfig, overwrite: bool) -> Tuple[str, str, Optional[str]]:
    payload = torch.load(cache_path, map_location="cpu")
    sample_id = payload.get("id", cache_path.stem)

    meta = payload.setdefault("meta", {})
    graph = payload.setdefault("graph", {})
    graph_meta = graph.setdefault("meta", {})

    dataset = meta.get("dataset") or (sample_id.rsplit("_", 1)[0] if "_" in sample_id else "unknown")
    dataset = str(dataset)

    existing_lp = meta.get("ligand_path") or graph_meta.get("ligand_path")
    if existing_lp and Path(str(existing_lp)).is_file() and not overwrite:
        return sample_id, "skip_existing", str(existing_lp)

    structure_path = meta.get("structure_path") or graph_meta.get("protein_path")
    smiles = graph_meta.get("ligand_smiles") or meta.get("smiles")
    if not structure_path:
        return sample_id, "missing_structure_path", None
    if not smiles:
        return sample_id, "missing_smiles", None
    structure_file = Path(str(structure_path))
    if not structure_file.is_file():
        return sample_id, "structure_not_found", None

    sample_work = work_root / dataset / sample_id
    sample_work.mkdir(parents=True, exist_ok=True)
    ligand_in = sample_work / "ligand_in.sdf"
    receptor_pdb = sample_work / "receptor.pdb"
    _prepare_ligand_sdf(str(smiles), ligand_in)
    receptor = _structure_to_pdb(structure_file, receptor_pdb)
    center = _protein_center(receptor)

    out_dir = out_root / dataset
    out_dir.mkdir(parents=True, exist_ok=True)
    ligand_out = out_dir / f"{sample_id}.sdf"

    backend = _select_backend(cfg.backend)
    if backend is None:
        if not cfg.allow_rdkit_pose:
            return sample_id, "backend_unavailable", None
        _center_rdkit_pose(ligand_in, ligand_out, center)
        source = "rdkit_centered"
    else:
        if backend == "smina":
            _dock_with_smina(receptor, ligand_in, ligand_out, center, cfg)
            source = "docking_smina"
        elif backend == "vina":
            _dock_with_vina(receptor, ligand_in, ligand_out, center, cfg, sample_work)
            source = "docking_vina"
        else:
            return sample_id, "backend_unavailable", None

    lp = str(ligand_out)
    meta["ligand_path"] = lp
    graph_meta["ligand_path"] = lp
    meta["ligand_pose_source"] = source
    graph_meta["ligand_pose_source"] = source
    torch.save(payload, cache_path)
    return sample_id, "ok", lp


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache_dir", default="data/cache")
    parser.add_argument("--out_dir", default="data/ligand_poses_docked")
    parser.add_argument("--work_dir", default="data/docking_work")
    parser.add_argument("--dataset", default=None, help="Only process cache files with this dataset prefix")
    parser.add_argument("--backend", default="auto", choices=["auto", "smina", "vina"])
    parser.add_argument("--box_size", type=float, default=24.0)
    parser.add_argument("--exhaustiveness", type=int, default=16)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--cpu", type=int, default=4)
    parser.add_argument("--timeout_sec", type=int, default=600)
    parser.add_argument("--num_workers", type=int, default=1, help="Parallel workers for docking/extraction.")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--allow_rdkit_pose", action="store_true")
    parser.add_argument("--errors_path", default="data/ligand_poses_docked/errors.jsonl")
    parser.add_argument("--manifest_path", default="data/ligand_poses_docked/manifest.jsonl")
    args = parser.parse_args()

    cfg = DockConfig(
        backend=args.backend,
        box_size=float(args.box_size),
        exhaustiveness=int(args.exhaustiveness),
        seed=int(args.seed),
        cpu=int(args.cpu),
        timeout_sec=int(args.timeout_sec),
        allow_rdkit_pose=bool(args.allow_rdkit_pose),
    )

    cache_dir = Path(args.cache_dir)
    out_root = Path(args.out_dir)
    work_root = Path(args.work_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    work_root.mkdir(parents=True, exist_ok=True)

    files = sorted(cache_dir.glob("*.pt"))
    if args.dataset:
        key = _norm(args.dataset)
        files = [p for p in files if _norm(p.stem).startswith(key)]
    if args.limit is not None:
        files = files[: args.limit]

    errors = Path(args.errors_path)
    manifest = Path(args.manifest_path)
    errors.parent.mkdir(parents=True, exist_ok=True)
    manifest.parent.mkdir(parents=True, exist_ok=True)

    stats = {
        "ok": 0,
        "skip_existing": 0,
        "missing_structure_path": 0,
        "missing_smiles": 0,
        "structure_not_found": 0,
        "backend_unavailable": 0,
    }

    files_to_process = []
    with manifest.open("a", encoding="utf-8") as mf, errors.open("a", encoding="utf-8") as ef:
        for cache_path in files:
            if args.resume and not args.overwrite:
                try:
                    payload = torch.load(cache_path, map_location="cpu")
                    meta = payload.get("meta", {})
                    graph_meta = payload.get("graph", {}).get("meta", {})
                    lp = meta.get("ligand_path") or graph_meta.get("ligand_path")
                    if lp and Path(str(lp)).is_file():
                        sid = payload.get("id", cache_path.stem)
                        stats["skip_existing"] += 1
                        mf.write(json.dumps({"sample_id": sid, "status": "skip_existing", "ligand_path": str(lp)}) + "\n")
                        continue
                except Exception:
                    # Let worker handle malformed cache entries.
                    pass
            files_to_process.append(cache_path)

        if args.num_workers <= 1:
            for idx, cache_path in enumerate(files_to_process, start=1):
                try:
                    sid, status, lp = _process_one(cache_path, out_root, work_root, cfg, overwrite=args.overwrite)
                    if status in stats:
                        stats[status] += 1
                    else:
                        stats[status] = stats.get(status, 0) + 1
                    rec = {"sample_id": sid, "status": status}
                    if lp:
                        rec["ligand_path"] = lp
                    if status == "ok":
                        mf.write(json.dumps(rec) + "\n")
                    else:
                        ef.write(json.dumps(rec) + "\n")
                except Exception as exc:
                    sid = cache_path.stem
                    stats["unexpected_error"] = stats.get("unexpected_error", 0) + 1
                    ef.write(json.dumps({"sample_id": sid, "status": "unexpected_error", "error": str(exc)}) + "\n")

                if idx % 100 == 0:
                    print(f"[{idx}/{len(files_to_process)}] {stats}")
        else:
            with ThreadPoolExecutor(max_workers=args.num_workers) as ex:
                futs = {ex.submit(_process_one, p, out_root, work_root, cfg, args.overwrite): p for p in files_to_process}
                for idx, fut in enumerate(as_completed(futs), start=1):
                    cache_path = futs[fut]
                    try:
                        sid, status, lp = fut.result()
                        if status in stats:
                            stats[status] += 1
                        else:
                            stats[status] = stats.get(status, 0) + 1
                        rec = {"sample_id": sid, "status": status}
                        if lp:
                            rec["ligand_path"] = lp
                        if status == "ok":
                            mf.write(json.dumps(rec) + "\n")
                        else:
                            ef.write(json.dumps(rec) + "\n")
                    except Exception as exc:
                        sid = cache_path.stem
                        stats["unexpected_error"] = stats.get("unexpected_error", 0) + 1
                        ef.write(json.dumps({"sample_id": sid, "status": "unexpected_error", "error": str(exc)}) + "\n")

                    if idx % 100 == 0:
                        print(f"[{idx}/{len(files_to_process)}] {stats}")

    print("Done.")
    print(json.dumps(stats, indent=2))
    if cfg.backend == "auto" and (_has_smina() is False and (_has_vina() is False or _has_obabel() is False)):
        print("NOTE: no docking backend is available. Install smina, or install vina+obabel.")


if __name__ == "__main__":
    main()
