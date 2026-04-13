#!/usr/bin/env python
"""Precompute PoseBusters score for cached samples and store in cache graph meta.

This avoids calling `bust` repeatedly during every training epoch.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Optional, Tuple

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.tools.posebusters_filter import run_posebusters


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (s or "").lower())


def _process_one(cache_path: Path, overwrite: bool = False) -> Tuple[str, str, Optional[float], Optional[int], Optional[str]]:
    payload = torch.load(cache_path, map_location="cpu")
    sample_id = payload.get("id", cache_path.stem)
    graph = payload.get("graph", {})
    graph_meta = graph.get("meta", {}) if isinstance(graph, dict) else {}
    top_meta = payload.get("meta", {}) if isinstance(payload, dict) else {}

    if not isinstance(graph_meta, dict):
        graph_meta = {}
    if not isinstance(top_meta, dict):
        top_meta = {}

    if (not overwrite) and ("posebusters_score" in graph_meta) and ("posebusters_used" in graph_meta):
        return sample_id, "skip_existing", float(graph_meta.get("posebusters_score", 1.0)), int(graph_meta.get("posebusters_used", 0)), None

    sp = top_meta.get("structure_path") or graph_meta.get("protein_path")
    lp = top_meta.get("ligand_path") or graph_meta.get("ligand_path")

    if sp and lp and Path(str(sp)).is_file() and Path(str(lp)).is_file():
        try:
            res = run_posebusters(str(lp), protein=str(sp), mol_true=None)
            score = float(res.score)
            used = 1
            err = None
        except Exception as exc:
            score = 0.0
            used = 1
            err = str(exc)
            status = "posebusters_error"
        else:
            status = "ok"
    else:
        score = 1.0
        used = 0
        err = None
        status = "missing_inputs"

    graph_meta["posebusters_score"] = float(score)
    graph_meta["posebusters_used"] = int(used)
    graph_meta["posebusters_pass"] = bool(score > 0.999) if used else None
    if err:
        graph_meta["posebusters_error"] = err[:500]
    else:
        graph_meta.pop("posebusters_error", None)

    # Keep top-level meta mirrored for easier inspection/debug.
    top_meta["posebusters_score"] = float(score)
    top_meta["posebusters_used"] = int(used)
    top_meta["posebusters_pass"] = bool(score > 0.999) if used else None
    if err:
        top_meta["posebusters_error"] = err[:500]
    else:
        top_meta.pop("posebusters_error", None)

    payload["graph"]["meta"] = graph_meta
    payload["meta"] = top_meta
    torch.save(payload, cache_path)
    return sample_id, status, float(score), int(used), err


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache_dir", default="data/cache")
    parser.add_argument("--dataset", default=None, help="Only process cache files with this dataset prefix")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--manifest_path", default="data/posebusters/manifest.jsonl")
    parser.add_argument("--errors_path", default="data/posebusters/errors.jsonl")
    args = parser.parse_args()

    cache_dir = Path(args.cache_dir)
    files = sorted(cache_dir.glob("*.pt"))
    if args.dataset:
        key = _norm(args.dataset)
        files = [p for p in files if _norm(p.stem).startswith(key)]
    if args.limit is not None:
        files = files[: args.limit]

    manifest_path = Path(args.manifest_path)
    errors_path = Path(args.errors_path)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    errors_path.parent.mkdir(parents=True, exist_ok=True)

    stats = {"ok": 0, "skip_existing": 0, "missing_inputs": 0, "posebusters_error": 0, "unexpected_error": 0}

    with manifest_path.open("a", encoding="utf-8") as mf, errors_path.open("a", encoding="utf-8") as ef:
        with ProcessPoolExecutor(max_workers=max(1, int(args.num_workers))) as ex:
            futs = {ex.submit(_process_one, p, bool(args.overwrite)): p for p in files}
            for idx, fut in enumerate(as_completed(futs), start=1):
                cache_path = futs[fut]
                try:
                    sid, status, score, used, err = fut.result()
                    stats[status] = stats.get(status, 0) + 1
                    rec = {"sample_id": sid, "status": status, "score": score, "used": used}
                    if err:
                        rec["error"] = err[:500]
                    if status in {"ok", "skip_existing", "missing_inputs"}:
                        mf.write(json.dumps(rec) + "\n")
                    else:
                        ef.write(json.dumps(rec) + "\n")
                except Exception as exc:
                    stats["unexpected_error"] += 1
                    ef.write(json.dumps({"sample_id": cache_path.stem, "status": "unexpected_error", "error": str(exc)[:500]}) + "\n")

                if idx % 200 == 0:
                    print(f"[{idx}/{len(files)}] {stats}")

    print("Done.")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
