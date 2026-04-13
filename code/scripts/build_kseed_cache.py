#!/usr/bin/env python
"""Build K-seed structure cache for ΔΔG datasets using Protenix/Boltz."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.ddmuffin_csv import infer_columns, _norm
from src.data.graph_builder import build_interface_graph
from src.tools.protenix_runner import ProtenixRunner
from src.tools.boltz_runner import BoltzRunner


STRUCT_EXTS = (".pdb", ".cif", ".mmcif")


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


def find_structure_file(out_dir: Path) -> Optional[Path]:
    for ext in STRUCT_EXTS:
        files = list(out_dir.rglob(f"*{ext}"))
        if files:
            return sorted(files)[0]
    return None


def infer_input_column(columns: List[str]) -> Optional[str]:
    candidates = ["input_json", "protenix_input", "boltz_input", "input_file", "input_path"]
    norm_cols = {_norm(c): c for c in columns}
    for cand in candidates:
        if _norm(cand) in norm_cols:
            return norm_cols[_norm(cand)]
    return None


def resolve_input_path(
    row: pd.Series,
    input_col: Optional[str],
    input_dir: Optional[Path],
    sample_id: str,
    pdb_id: Optional[str],
) -> Optional[Path]:
    if input_col:
        val = row.get(input_col)
        if isinstance(val, str) and val:
            p = Path(val)
            if p.is_file():
                return p
            if input_dir:
                p2 = input_dir / val
                if p2.is_file():
                    return p2
    if input_dir:
        candidates = [
            input_dir / f"{sample_id}.json",
            input_dir / f"{sample_id}.input.json",
            input_dir / f"{sample_id}.yaml",
            input_dir / f"{sample_id}.yml",
        ]
        if pdb_id:
            candidates += [
                input_dir / f"{pdb_id}.json",
                input_dir / f"{pdb_id}.input.json",
                input_dir / f"{pdb_id}.yaml",
                input_dir / f"{pdb_id}.yml",
            ]
        for c in candidates:
            if c.is_file():
                return c
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv_path", default=None, help="Path to a ddG CSV")
    parser.add_argument("--csv_dir", default="data/raw")
    parser.add_argument("--dataset", default=None, help="Dataset name (used to find CSV in csv_dir)")
    parser.add_argument("--out_dir", default="data/cache_kseed")
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--seeds", default=None, help="Comma-separated seeds (overrides --k)")
    parser.add_argument("--backend", default="protenix", choices=["protenix", "boltz", "cache"])
    parser.add_argument("--agg", default="mean", choices=["mean", "meanvar", "attn"])
    parser.add_argument("--cache_dir", default="data/cache", help="Used by backend=cache")
    parser.add_argument("--input_json_dir", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seed_flag", default="--seed", help="Seed flag for boltz (if supported)")
    parser.add_argument("--only_sample_ids", default=None, help="Comma-separated sample_ids to process")
    parser.add_argument("--only_sample_ids_file", default=None, help="Path to file with one sample_id per line")
    args = parser.parse_args()

    if args.csv_path is None:
        if not args.dataset:
            raise ValueError("Provide --csv_path or --dataset")
        key = _norm(args.dataset)
        all_csv = sorted(Path(args.csv_dir).glob("*.csv"))
        candidates = [p for p in all_csv if _norm(_base_dataset_name(p)) == key]
        if not candidates:
            candidates = [p for p in all_csv if key in _norm(p.stem)]
        if not candidates:
            raise FileNotFoundError(f"CSV for {args.dataset} not found in {args.csv_dir}")
        csv_path = candidates[0]
    else:
        csv_path = Path(args.csv_path)

    df = pd.read_csv(csv_path)
    mapping = infer_columns(df)
    input_col = infer_input_column(list(df.columns))

    dataset_name = _base_dataset_name(csv_path)
    out_dir = Path(args.out_dir) / dataset_name
    out_dir.mkdir(parents=True, exist_ok=True)
    err_path = out_dir / "errors.jsonl"

    input_dir = Path(args.input_json_dir) if args.input_json_dir else None

    if args.seeds:
        seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    else:
        seeds = list(range(args.k))

    protenix = ProtenixRunner() if args.backend == "protenix" else None
    boltz = BoltzRunner() if args.backend == "boltz" else None
    cache_dir = Path(args.cache_dir) if args.backend == "cache" else None

    only_sample_ids = set()
    if args.only_sample_ids:
        only_sample_ids.update([s.strip() for s in args.only_sample_ids.split(",") if s.strip()])
    if args.only_sample_ids_file:
        p = Path(args.only_sample_ids_file)
        if not p.exists():
            raise FileNotFoundError(f"only_sample_ids_file not found: {p}")
        with p.open() as f:
            for line in f:
                sid = line.strip()
                if sid:
                    only_sample_ids.add(sid)

    errors = []
    for i, row in df.iterrows():
        if args.limit is not None and i >= args.limit:
            break
        pdb_id = row.get(mapping.pdb_id) if mapping.pdb_id else None
        orig_index = _resolve_index(row, i)
        sample_id = f"{dataset_name}_{orig_index}"
        if only_sample_ids and sample_id not in only_sample_ids:
            continue
        out_path = out_dir / f"{sample_id}.pt"
        if out_path.exists() and args.resume:
            continue

        input_path = resolve_input_path(row, input_col, input_dir, sample_id, pdb_id)
        graphs = []
        failed_seeds = []
        try:
            if args.backend == "cache":
                if cache_dir is None:
                    raise RuntimeError("cache_dir not set for backend=cache")
                base_cache = cache_dir / f"{sample_id}.pt"
                if not base_cache.exists():
                    raise RuntimeError("cache_graph_missing")
                payload = torch.load(base_cache)
                base_graph = payload.get("graph")
                if base_graph is None:
                    raise RuntimeError("cache_graph_invalid")
                graphs = [base_graph for _ in seeds]
            else:
                if not input_path:
                    errors.append({"sample_id": sample_id, "error": "input_json_not_found"})
                    continue
                if args.backend == "protenix":
                    for seed in seeds:
                        try:
                            seed_dir = out_dir / sample_id / f"seed_{seed}"
                            struct_file = find_structure_file(seed_dir) if seed_dir.exists() else None
                            if struct_file is None:
                                seed_dirs = protenix.sample_k(
                                    str(input_path),
                                    str(out_dir / sample_id),
                                    [seed],
                                )
                                seed_dir = Path(seed_dirs[0])
                                struct_file = find_structure_file(seed_dir)
                            else:
                                seed_dir.mkdir(parents=True, exist_ok=True)
                            struct_file = find_structure_file(seed_dir)
                            if not struct_file:
                                raise RuntimeError(f"No structure file in {seed_dir}")
                            graph = build_interface_graph(
                                sequence=row.get(mapping.sequence) if mapping.sequence else None,
                                smiles=row.get(mapping.smiles) if mapping.smiles else None,
                                protein_path=str(struct_file),
                                ligand_path=row.get(mapping.ligand_path) if mapping.ligand_path else None,
                                ligand_id=row.get(mapping.ligand_id) if mapping.ligand_id else None,
                            )
                            graphs.append(graph)
                        except Exception as seed_error:
                            error_msg = str(seed_error)
                            failed_seeds.append(
                                {
                                    "seed": int(seed),
                                    "error": error_msg[:2000],
                                }
                            )
                            if (not graphs) or ("out of memory" in error_msg.lower()):
                                break
                else:
                    for seed in seeds:
                        seed_out = out_dir / sample_id / f"seed_{seed}"
                        seed_out.mkdir(parents=True, exist_ok=True)
                        try:
                            runner = BoltzRunner(extra_args=[args.seed_flag, str(seed)] if args.seed_flag else None)
                            runner.predict(str(input_path), str(seed_out))
                            struct_file = find_structure_file(seed_out)
                            if not struct_file:
                                raise RuntimeError(f"No structure file in {seed_out}")
                            graph = build_interface_graph(
                                sequence=row.get(mapping.sequence) if mapping.sequence else None,
                                smiles=row.get(mapping.smiles) if mapping.smiles else None,
                                protein_path=str(struct_file),
                                ligand_path=row.get(mapping.ligand_path) if mapping.ligand_path else None,
                                ligand_id=row.get(mapping.ligand_id) if mapping.ligand_id else None,
                            )
                            graphs.append(graph)
                        except Exception as seed_error:
                            error_msg = str(seed_error)
                            failed_seeds.append(
                                {
                                    "seed": int(seed),
                                    "error": error_msg[:2000],
                                }
                            )
                            if (not graphs) or ("out of memory" in error_msg.lower()):
                                break

            if not graphs:
                if failed_seeds:
                    raise RuntimeError(f"No graphs built; all seeds failed (first={failed_seeds[0]})")
                raise RuntimeError("No graphs built")
            payload = {
                "sample_id": sample_id,
                "graphs": graphs,
                "meta": {
                    "backend": args.backend,
                    "input_json": str(input_path),
                    "requested_seeds": seeds,
                    "built_seeds": len(graphs),
                    "failed_seeds": failed_seeds,
                    "agg": args.agg,
                    "dataset": dataset_name,
                    "index": orig_index,
                },
            }
            torch.save(payload, out_path)
            if failed_seeds:
                print(f"Saved {out_path} with partial seeds ({len(graphs)}/{len(seeds)})")
            else:
                print(f"Saved {out_path}")
        except Exception as e:
            errors.append({"sample_id": sample_id, "error": str(e)})

    if errors:
        with open(err_path, "w") as f:
            for err in errors:
                f.write(json.dumps(err) + "\n")
        print(f"Wrote errors to {err_path}")


if __name__ == "__main__":
    main()
