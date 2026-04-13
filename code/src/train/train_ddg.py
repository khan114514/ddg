#!/usr/bin/env python
"""Train ΔΔG model on DDMuffin mutation datasets."""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import subprocess
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from accelerate import Accelerator, DistributedDataParallelKwargs
import yaml

from src.data.ddmuffin_csv import iter_rows
from src.data.graph_builder import build_interface_graph, aa_feature
from src.models.encoder_interface_gnn import InterfaceGNN
from src.models.ddg_head import DDGHead
from src.eval.metrics import compute_all
from src.eval.report import write_metrics
from src.tools.posebusters_filter import run_posebusters


MUT_RE = re.compile(r"^([A-Z])(\d+)([A-Z])$")
MUT_CHAIN_PREFIX_RE = re.compile(r"^([A-Za-z0-9])[:_\\-]([A-Z]\\d+[A-Z])$")


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return "unknown"


def load_runtime_pose_cache(cache_dir: Optional[str]) -> Dict[str, Tuple[float, int]]:
    if not cache_dir:
        return {}
    root = Path(cache_dir)
    if not root.exists():
        return {}
    merged: Dict[str, Tuple[float, int]] = {}
    for path in sorted(root.glob("rank*.json")):
        try:
            data = json.loads(path.read_text())
        except Exception:
            continue
        if not isinstance(data, dict):
            continue
        for sid, val in data.items():
            try:
                score, used = float(val[0]), int(val[1])
            except Exception:
                continue
            merged[str(sid)] = (score, used)
    return merged


def save_runtime_pose_cache(cache_dir: Optional[str], rank: int, cache_map: Dict[str, Tuple[float, int]]) -> None:
    if not cache_dir:
        return
    root = Path(cache_dir)
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"rank{rank}.json"
    payload = {sid: [float(v[0]), int(v[1])] for sid, v in cache_map.items()}
    path.write_text(json.dumps(payload))


def parse_mutations(
    mutation_str: Optional[str],
    default_chain: Optional[str] = None,
) -> List[Tuple[int, str, str, Optional[str]]]:
    if not mutation_str or not isinstance(mutation_str, str):
        return []
    default_chain = (default_chain or "").strip() or None
    muts: List[Tuple[int, str, str, Optional[str]]] = []
    for token in re.split(r"[;,/ ]+", mutation_str.strip()):
        if not token:
            continue
        chain = default_chain
        m_chain = MUT_CHAIN_PREFIX_RE.match(token)
        if m_chain:
            chain = m_chain.group(1)
            token = m_chain.group(2)
        m = MUT_RE.match(token)
        if not m:
            continue
        wt, pos, mt = m.group(1), int(m.group(2)), m.group(3)
        muts.append((pos, wt, mt, chain))
    return muts


def apply_mutations(sequence: str, mutations: List[Tuple[int, str, str, Optional[str]]]) -> str:
    if not sequence:
        return sequence
    seq = list(sequence)
    for pos, wt, mt, _ in mutations:
        idx = pos - 1
        if idx < 0 or idx >= len(seq):
            continue
        if seq[idx] != wt:
            # keep going but overwrite
            pass
        seq[idx] = mt
    return "".join(seq)


def parse_csv_list(value: Optional[str]) -> List[Path]:
    if not value:
        return []
    parts = [v.strip() for v in value.split(",") if v.strip()]
    return [Path(p) for p in parts]


def _base_dataset_name(csv_path: Path) -> str:
    stem = csv_path.stem
    for suffix in ("_train", "_val", "_test"):
        if stem.endswith(suffix):
            return stem[: -len(suffix)]
    return stem


def parse_dataset_weights(value: Optional[str]) -> Dict[str, float]:
    weights = {}
    if not value:
        return weights
    for token in value.split(","):
        token = token.strip()
        if not token:
            continue
        if "=" not in token:
            raise ValueError(f"Invalid dataset weight token: {token}")
        name, w = token.split("=", 1)
        weights[name.strip()] = float(w)
    return weights


def compute_label_stats(rows: List[Dict]) -> Dict[str, Tuple[float, float]]:
    per_ds: Dict[str, List[float]] = {}
    for row in rows:
        ds = row.get("_dataset") or "unknown"
        val = row.get("ddg")
        if val is None or pd.isna(val):
            continue
        try:
            fv = float(val)
        except Exception:
            continue
        per_ds.setdefault(ds, []).append(fv)
    stats = {}
    for ds, vals in per_ds.items():
        arr = np.asarray(vals, dtype=np.float32)
        mean = float(arr.mean()) if arr.size else 0.0
        std = float(arr.std()) if arr.size else 1.0
        if std < 1e-6:
            std = 1.0
        stats[ds] = (mean, std)
    return stats


def batch_graphs(graphs: List[Dict]) -> Dict[str, torch.Tensor]:
    node_feats = []
    node_types = []
    edge_index = []
    edge_attr = []
    batch = []
    node_offset = 0
    for i, g in enumerate(graphs):
        device = g["node_feats"].device
        n = g["node_feats"].shape[0]
        if n == 0:
            feat_dim = g["node_feats"].shape[1] if g["node_feats"].ndim == 2 else 1
            node_feats.append(torch.zeros((1, feat_dim), dtype=g["node_feats"].dtype, device=device))
            node_types.append(torch.tensor([1], dtype=torch.long, device=device))
            batch.append(torch.full((1,), i, dtype=torch.long, device=device))
            n = 1
        else:
            node_feats.append(g["node_feats"])
            node_types.append(g["node_types"])
            batch.append(torch.full((n,), i, dtype=torch.long, device=device))
        if g["edge_index"].numel() > 0:
            ei = g["edge_index"] + node_offset
            edge_index.append(ei)
            edge_attr.append(g["edge_attr"])
        node_offset += n
    if node_feats:
        node_feats = torch.cat(node_feats, dim=0)
        node_types = torch.cat(node_types, dim=0)
        batch = torch.cat(batch, dim=0)
    else:
        node_feats = torch.zeros((0, 1))
        node_types = torch.zeros((0,), dtype=torch.long)
        batch = torch.zeros((0,), dtype=torch.long)
    if edge_index:
        edge_index = torch.cat(edge_index, dim=1)
        edge_attr = torch.cat(edge_attr, dim=0)
    else:
        edge_index = torch.zeros((2, 0), dtype=torch.long)
        edge_attr = torch.zeros((0, 2), dtype=torch.float32)
    return {
        "node_feats": node_feats,
        "node_types": node_types,
        "edge_index": edge_index,
        "edge_attr": edge_attr,
        "batch": batch,
    }


def unwrap_module(module: nn.Module) -> nn.Module:
    """Unwrap DDP/DataParallel modules without importing deepspeed."""
    while hasattr(module, "module"):
        module = module.module  # type: ignore[assignment]
    return module


def mutate_graph(
    graph: Dict,
    mutated_sequence: str,
    mutations: Optional[List[Tuple[int, str, str, Optional[str]]]] = None,
) -> Dict:
    """Update protein node features based on mutation annotations.

    Priority:
    1) PDB residue numbering + chain IDs (if present in cached graph meta).
    2) 1-based sequential index into protein sequence (fallback).
    """
    node_feats = graph["node_feats"].clone()
    node_types = graph["node_types"]
    meta = graph.get("meta", {})
    protein_res_index = meta.get("protein_res_index", [])
    protein_pdb_resseq = meta.get("protein_pdb_resseq", []) or []
    protein_chain_ids = meta.get("protein_chain_ids", []) or []

    ligand_count = int((node_types == 0).sum().item())

    # First pass: map mutations by native residue numbering when available.
    applied = False
    if mutations and protein_pdb_resseq:
        for pos, _wt, mt, chain in mutations:
            for i, resseq in enumerate(protein_pdb_resseq):
                if int(resseq) != int(pos):
                    continue
                if chain and protein_chain_ids:
                    if i >= len(protein_chain_ids):
                        continue
                    if str(protein_chain_ids[i]).strip() != str(chain).strip():
                        continue
                node_feats[ligand_count + i] = aa_feature(mt)
                applied = True

    # Fallback pass: sequential mapping.
    if not applied:
        for i, pos in enumerate(protein_res_index):
            if pos - 1 < len(mutated_sequence):
                aa = mutated_sequence[pos - 1]
                node_feats[ligand_count + i] = aa_feature(aa)

    new_graph = dict(graph)
    new_graph["node_feats"] = node_feats
    return new_graph


class DdgDataset(Dataset):
    def __init__(
        self,
        csv_paths: List[Path],
        cache_dir: str,
        kseed: int = 1,
        use_kseed_cache: bool = False,
        kseed_cache_dir: Optional[str] = None,
        dataset_col: Optional[str] = None,
        dataset_to_id: Optional[Dict[str, int]] = None,
    ):
        self.cache_dir = Path(cache_dir)
        self.kseed = kseed
        self.use_kseed_cache = use_kseed_cache
        self.kseed_cache_dir = Path(kseed_cache_dir) if kseed_cache_dir else None
        self.dataset_col = dataset_col
        self.dataset_to_id = dataset_to_id

        self.rows = []
        for csv_path in csv_paths:
            for row in iter_rows(csv_path, task="ddg"):
                if self.dataset_col:
                    ds_val = row.get(self.dataset_col)
                    if ds_val is not None and not pd.isna(ds_val):
                        ds_str = str(ds_val).strip()
                        row["_dataset"] = ds_str if ds_str else _base_dataset_name(Path(csv_path))
                    else:
                        row["_dataset"] = _base_dataset_name(Path(csv_path))
                else:
                    row["_dataset"] = _base_dataset_name(Path(csv_path))
                row["_sample_id"] = f"{row['_dataset']}_{row['_index']}"
                self.rows.append(row)

        self.dataset_names = sorted({row.get("_dataset") for row in self.rows if row.get("_dataset")})
        if self.dataset_to_id is None:
            self.dataset_to_id = {name: idx for idx, name in enumerate(self.dataset_names)}

    def set_dataset_to_id(self, dataset_to_id: Dict[str, int]):
        self.dataset_to_id = dataset_to_id

    def __len__(self):
        return len(self.rows)

    def _cache_path(self, row) -> Path:
        return self.cache_dir / f"{row['_sample_id']}.pt"

    def _load_graph(self, row) -> Dict:
        cache_path = self._cache_path(row)
        if cache_path.exists():
            payload = torch.load(cache_path)
            return payload["graph"]
        return build_interface_graph(
            sequence=row.get("sequence"),
            smiles=row.get("smiles"),
            protein_path=row.get("structure_path") or row.get("protein_path"),
            ligand_path=row.get("ligand_path"),
            ligand_id=row.get("ligand_id"),
        )

    def _load_kseed_graphs(self, row, base_graph: Dict) -> List[Dict]:
        if self.kseed <= 1:
            return [base_graph]
        graphs = []
        if self.use_kseed_cache and self.kseed_cache_dir:
            sample_id = row["_sample_id"]
            seed_path = self.kseed_cache_dir / row["_dataset"] / f"{sample_id}.pt"
            if seed_path.exists():
                try:
                    payload = torch.load(seed_path)
                    graphs = payload.get("graphs") if isinstance(payload, dict) else None
                except Exception:
                    graphs = []
        if not graphs:
            graphs = [base_graph]
        if len(graphs) < self.kseed:
            graphs = graphs + [graphs[-1]] * (self.kseed - len(graphs))
        return graphs[: self.kseed]

    def __getitem__(self, idx: int):
        row = self.rows[idx]
        base_graph = self._load_graph(row)
        default_chain = row.get("mut_chain")
        if default_chain is not None and pd.isna(default_chain):
            default_chain = None
        if default_chain is not None and not isinstance(default_chain, str):
            default_chain = str(default_chain)
        muts = parse_mutations(row.get("mutation"), default_chain=default_chain)
        seq = row.get("sequence")
        if isinstance(seq, str):
            seq = seq.strip()
        else:
            seq = ""
        if not seq:
            seq = base_graph.get("meta", {}).get("protein_sequence", "") or ""
        mutated_sequence = apply_mutations(seq, muts)

        graphs_wt = self._load_kseed_graphs(row, base_graph)
        graphs_mut = [mutate_graph(g, mutated_sequence, muts) for g in graphs_wt]

        ddg = row.get("ddg")
        if ddg is None or pd.isna(ddg):
            raise ValueError(f"Missing ddG at row {idx}")

        ds_name = row.get("_dataset") or ""
        ds_id = self.dataset_to_id.get(ds_name, 0) if self.dataset_to_id else 0
        graph_meta = base_graph.get("meta", {}) if isinstance(base_graph, dict) else {}
        structure_path = row.get("structure_path") or row.get("protein_path") or graph_meta.get("protein_path")
        ligand_path = row.get("ligand_path") or graph_meta.get("ligand_path")
        pb_score = graph_meta.get("posebusters_score")
        pb_used = graph_meta.get("posebusters_used")
        return {
            "graphs_wt": graphs_wt,
            "graphs_mut": graphs_mut,
            "ddg": torch.tensor(float(ddg), dtype=torch.float32),
            "dataset_id": int(ds_id),
            "meta": {
                "sample_id": row["_sample_id"],
                "structure_path": structure_path,
                "ligand_path": ligand_path,
                "dataset": row.get("_dataset"),
                "index": row.get("_index"),
                "posebusters_score": pb_score,
                "posebusters_used": pb_used,
            },
        }


def collate_fn(batch):
    return batch


def aggregate_embeddings(emb: torch.Tensor, k: int, mode: str, attn: Optional[nn.Module] = None) -> torch.Tensor:
    # emb shape: [B*K, D]
    if k == 1:
        return emb
    b = emb.shape[0] // k
    emb = emb.view(b, k, -1)
    if mode == "mean":
        return emb.mean(dim=1)
    if mode == "meanvar":
        mean = emb.mean(dim=1)
        var = emb.var(dim=1, unbiased=False)
        return torch.cat([mean, var], dim=-1)
    if mode == "attention":
        if attn is None:
            raise ValueError("Attention aggregator requires attn module")
        scores = attn(emb).squeeze(-1)  # [B, K]
        weights = torch.softmax(scores, dim=1).unsqueeze(-1)
        return (emb * weights).sum(dim=1)
    raise ValueError(f"Unknown aggregation mode: {mode}")


def evaluate_local(
    model,
    head,
    loader,
    device: torch.device,
    kseed: int,
    kseed_agg: str,
    attn: Optional[nn.Module],
    dataset_embed: Optional[nn.Module] = None,
    label_stats: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
):
    model.eval()
    head.eval()
    if dataset_embed is not None:
        dataset_embed.eval()
    preds = []
    labels = []
    if loader is None:
        return {}
    for batch in loader:
        graphs_wt = [g for item in batch for g in item["graphs_wt"]]
        graphs_mut = [g for item in batch for g in item["graphs_mut"]]
        y = torch.stack([item["ddg"] for item in batch]).to(device)
        dataset_ids = torch.tensor([item.get("dataset_id", 0) for item in batch], device=device)

        with torch.no_grad():
            wt_batch = batch_graphs(graphs_wt)
            mut_batch = batch_graphs(graphs_mut)
            wt_batch = {k: v.to(device) for k, v in wt_batch.items()}
            mut_batch = {k: v.to(device) for k, v in mut_batch.items()}

            emb_wt = model(
                wt_batch["node_feats"],
                wt_batch["edge_index"],
                wt_batch["edge_attr"],
                wt_batch["node_types"],
                wt_batch["batch"],
            )
            emb_mut = model(
                mut_batch["node_feats"],
                mut_batch["edge_index"],
                mut_batch["edge_attr"],
                mut_batch["node_types"],
                mut_batch["batch"],
            )
            emb_wt = aggregate_embeddings(emb_wt, kseed, kseed_agg, attn)
            emb_mut = aggregate_embeddings(emb_mut, kseed, kseed_agg, attn)

            if dataset_embed is not None:
                ds_emb = dataset_embed(dataset_ids)
                emb_wt = emb_wt + ds_emb
                emb_mut = emb_mut + ds_emb

            ddg_pred = head(torch.cat([emb_wt, emb_mut], dim=-1))["ddg"]
            if label_stats is not None:
                mean, std = label_stats
                mean = mean[dataset_ids]
                std = std[dataset_ids]
                ddg_pred = ddg_pred * std + mean
            preds.append(ddg_pred.detach().cpu())
            labels.append(y.detach().cpu())

    if preds:
        preds = torch.cat(preds).numpy()
        labels = torch.cat(labels).numpy()
        return compute_all(labels, preds)
    return {}


def load_teacher_table(path: Optional[str]) -> Dict[str, Dict[str, float]]:
    if not path:
        return {}
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Teacher file not found: {path}")
    if path.is_dir():
        dfs = []
        for p in sorted(path.glob("*.parquet")):
            dfs.append(pd.read_parquet(p))
        for p in sorted(path.glob("*.csv")):
            dfs.append(pd.read_csv(p))
        if not dfs:
            raise ValueError(f"No teacher files found in {path}")
        df = pd.concat(dfs, ignore_index=True)
    elif path.suffix == ".parquet":
        df = pd.read_parquet(path)
    elif path.suffix == ".csv":
        df = pd.read_csv(path)
    else:
        df = pd.read_json(path)

    if "sample_id" not in df.columns:
        raise ValueError("Teacher file must contain sample_id column")
    if "delta_aff" not in df.columns:
        if "aff_wt" in df.columns and "aff_mut" in df.columns:
            df["delta_aff"] = df["aff_mut"] - df["aff_wt"]
        else:
            raise ValueError("Teacher file must contain delta_aff or aff_wt/aff_mut")

    conf_col = None
    for cand in ("teacher_conf", "confidence", "conf"):
        if cand in df.columns:
            conf_col = cand
            break

    teacher_map = {}
    for _, row in df.iterrows():
        sid = str(row["sample_id"])
        teacher_map[sid] = {
            "delta": float(row["delta_aff"]),
            "conf": float(row[conf_col]) if conf_col else 1.0,
        }
    return teacher_map


def _find_split_path(splits_dir: Path, dataset: str, split: str) -> Optional[Path]:
    exact = splits_dir / f"{dataset}_{split}.csv"
    if exact.exists():
        return exact
    key = f"{dataset}_{split}".lower()
    for cand in splits_dir.glob(f"*_{split}.csv"):
        if cand.stem.lower() == key:
            return cand
    return None


def resolve_split_csvs(args) -> Tuple[List[Path], List[Path], List[Path]]:
    if args.train_csv and args.val_csv:
        train = parse_csv_list(args.train_csv)
        val = parse_csv_list(args.val_csv)
        test = parse_csv_list(args.test_csv)
        return train, val, test

    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    if not args.splits_dir:
        raise ValueError("Provide --splits_dir or explicit --train_csv/--val_csv")

    splits_dir = Path(args.splits_dir)
    train, val, test = [], [], []
    for d in datasets:
        train_path = _find_split_path(splits_dir, d, "train")
        val_path = _find_split_path(splits_dir, d, "val")
        test_path = _find_split_path(splits_dir, d, "test")
        if not train_path or not val_path:
            raise FileNotFoundError(f"Missing split CSVs for {d} in {splits_dir}")
        train.append(train_path)
        val.append(val_path)
        if test_path and test_path.exists():
            test.append(test_path)
    return train, val, test


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv_dir", default="data/raw")
    parser.add_argument("--datasets", default="Platinum,MdrDB,TKI-ABL1")
    parser.add_argument("--splits_dir", default=None)
    parser.add_argument("--train_csv", default=None)
    parser.add_argument("--val_csv", default=None)
    parser.add_argument("--test_csv", default=None)
    parser.add_argument("--test_csvs", default=None, help="Comma-separated list of test CSVs")
    parser.add_argument("--test_names", default=None, help="Comma-separated names aligned with --test_csvs")
    parser.add_argument("--cache_dir", default="data/cache")
    parser.add_argument("--output_dir", default="results/ddg")
    parser.add_argument("--exp_name", default=None)
    parser.add_argument("--exp_key", default=None)
    parser.add_argument("--group", default=None)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--num_layers", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--eval_only", action="store_true", help="Only run evaluation with a checkpoint.")
    parser.add_argument("--eval_ckpt", default=None, help="Checkpoint path for eval_only.")

    # K-seed
    parser.add_argument("--kseed", type=int, default=1)
    parser.add_argument("--k", type=int, default=None, help="Alias for --kseed")
    parser.add_argument("--kseed_agg", default="mean", choices=["mean", "meanvar", "attention", "attn"])
    parser.add_argument("--kseed_backend", default="protenix", choices=["protenix", "boltz", "cache"])
    parser.add_argument("--use_kseed_cache", action="store_true")
    parser.add_argument("--kseed_cache_dir", default="data/cache_kseed")

    # Teacher distillation
    parser.add_argument("--use_teacher", action="store_true")
    parser.add_argument("--teacher_path", default=None)
    parser.add_argument("--teacher_loss", default="ranking", choices=["ranking", "reg"])
    parser.add_argument("--teacher_weight", type=float, default=0.2)
    parser.add_argument("--teacher_margin", type=float, default=0.0)
    parser.add_argument("--teacher_backend", default="boltz", choices=["boltz", "proxy"])

    # PoseBusters
    parser.add_argument("--posebusters_mode", default="off", choices=["off", "hard", "soft"])
    parser.add_argument("--posebusters_weight", type=float, default=0.1)
    parser.add_argument("--posebusters_hard_threshold", type=float, default=0.7)
    parser.add_argument("--posebusters_cache_dir", default="data/posebusters/runtime_cache")
    parser.add_argument("--posebusters", action="store_true")  # deprecated
    parser.add_argument("--pose_mode", default=None, choices=["hard", "soft"])  # deprecated
    parser.add_argument("--pose_weight", type=float, default=None)  # deprecated
    parser.add_argument("--dataset_col", default=None, help="Use this column as dataset name for cache keys")
    parser.add_argument("--dataset_token", action="store_true", help="Add dataset embedding token to graph embeddings")
    parser.add_argument("--per_dataset_label_zscore", action="store_true", help="Z-score labels per dataset using train stats")
    parser.add_argument("--dataset_weights", default=None, help="Comma-separated dataset=weight pairs")

    args = parser.parse_args()
    if args.kseed_agg == "attn":
        args.kseed_agg = "attention"
    if args.k is not None:
        args.kseed = args.k

    if args.exp_name and args.output_dir == "results/ddg":
        args.output_dir = str(Path("results") / args.exp_name)

    ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=False)
    accelerator = Accelerator(kwargs_handlers=[ddp_kwargs])
    set_seed(args.seed)

    if accelerator.is_main_process and args.kseed_backend == "cache" and args.kseed > 1:
        print(
            "WARNING: kseed_backend=cache replicates identical samples; "
            "meanvar variance is expected ~0; do not interpret as true sampling."
        )

    train_csvs, val_csvs, test_csvs = resolve_split_csvs(args)
    extra_test_csvs = parse_csv_list(args.test_csvs)
    if extra_test_csvs:
        test_csvs = extra_test_csvs

    test_names = []
    if args.test_names:
        test_names = [t.strip() for t in args.test_names.split(",") if t.strip()]
    if test_csvs and test_names and len(test_names) != len(test_csvs):
        raise ValueError("--test_names must match length of --test_csvs")
    train_ds = DdgDataset(
        train_csvs,
        args.cache_dir,
        kseed=args.kseed,
        use_kseed_cache=args.use_kseed_cache,
        kseed_cache_dir=args.kseed_cache_dir,
        dataset_col=args.dataset_col,
    )
    val_ds = DdgDataset(
        val_csvs,
        args.cache_dir,
        kseed=args.kseed,
        use_kseed_cache=args.use_kseed_cache,
        kseed_cache_dir=args.kseed_cache_dir,
        dataset_col=args.dataset_col,
    )
    test_ds = (
        DdgDataset(
            test_csvs,
            args.cache_dir,
            kseed=args.kseed,
            use_kseed_cache=args.use_kseed_cache,
            kseed_cache_dir=args.kseed_cache_dir,
            dataset_col=args.dataset_col,
        )
        if test_csvs
        else None
    )

    dataset_names = set(train_ds.dataset_names + val_ds.dataset_names)
    if test_ds is not None:
        dataset_names.update(test_ds.dataset_names)
    if dataset_names:
        dataset_names_list = sorted(dataset_names)
        dataset_to_id = {name: idx for idx, name in enumerate(dataset_names_list)}
    else:
        dataset_names_list = ["unknown"]
        dataset_to_id = {"unknown": 0}

    train_ds.set_dataset_to_id(dataset_to_id)
    val_ds.set_dataset_to_id(dataset_to_id)
    if test_ds is not None:
        test_ds.set_dataset_to_id(dataset_to_id)

    label_stats = None
    label_mean = None
    label_std = None
    if args.per_dataset_label_zscore:
        stats = compute_label_stats(train_ds.rows)
        means = []
        stds = []
        for name in dataset_names_list:
            mean, std = stats.get(name, (0.0, 1.0))
            means.append(mean)
            stds.append(std)
        label_stats = stats
        label_mean = torch.tensor(means, device=accelerator.device, dtype=torch.float32)
        label_std = torch.tensor(stds, device=accelerator.device, dtype=torch.float32)

    dataset_weight_tensor = None
    dataset_weight_map = parse_dataset_weights(args.dataset_weights)
    if dataset_weight_map:
        weights = []
        for name in dataset_names_list:
            w = None
            if name in dataset_weight_map:
                w = dataset_weight_map[name]
            elif name.lower() in dataset_weight_map:
                w = dataset_weight_map[name.lower()]
            elif name.upper() in dataset_weight_map:
                w = dataset_weight_map[name.upper()]
            weights.append(float(w) if w is not None else 1.0)
        dataset_weight_tensor = torch.tensor(weights, device=accelerator.device, dtype=torch.float32)

    test_sets = []
    for idx, csv_path in enumerate(test_csvs):
        name = test_names[idx] if idx < len(test_names) else Path(csv_path).stem
        test_sets.append((name, [csv_path]))

    loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, collate_fn=collate_fn)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, collate_fn=collate_fn) if test_ds else None
    test_loaders = {}
    for name, csv_list in test_sets:
        ds = DdgDataset(
            csv_list,
            args.cache_dir,
            kseed=args.kseed,
            use_kseed_cache=args.use_kseed_cache,
            kseed_cache_dir=args.kseed_cache_dir,
            dataset_col=args.dataset_col,
            dataset_to_id=dataset_to_id,
        )
        test_loaders[name] = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, collate_fn=collate_fn)

    sample = train_ds[0]
    node_dim = sample["graphs_wt"][0]["node_feats"].shape[1]
    model = InterfaceGNN(node_dim=node_dim, hidden_dim=args.hidden_dim, num_layers=args.num_layers, dropout=args.dropout)

    emb_dim = args.hidden_dim * 2
    if args.kseed > 1 and args.kseed_agg == "meanvar":
        emb_dim = emb_dim * 2
    head = DDGHead(input_dim=emb_dim * 2, hidden_dim=args.hidden_dim * 2, dropout=args.dropout, with_cls=False)

    attn = None
    if args.kseed > 1 and args.kseed_agg == "attention":
        attn = nn.Sequential(nn.Linear(emb_dim, emb_dim // 2), nn.ReLU(), nn.Linear(emb_dim // 2, 1))

    dataset_embed = None
    if args.dataset_token:
        dataset_embed = nn.Embedding(len(dataset_to_id), emb_dim)

    optimizer_params = list(model.parameters()) + list(head.parameters())
    if attn is not None:
        optimizer_params += list(attn.parameters())
    if dataset_embed is not None:
        optimizer_params += list(dataset_embed.parameters())
    optimizer = torch.optim.AdamW(optimizer_params, lr=args.lr)

    model, head, optimizer, loader = accelerator.prepare(model, head, optimizer, loader)
    if attn is not None:
        attn = accelerator.prepare(attn)
    if dataset_embed is not None:
        dataset_embed = accelerator.prepare(dataset_embed)

    teacher_map = load_teacher_table(args.teacher_path) if args.use_teacher else {}

    pose_mode = args.posebusters_mode
    pose_weight = args.posebusters_weight
    pose_hard_threshold = args.posebusters_hard_threshold
    if args.posebusters:
        pose_mode = args.pose_mode or "hard"
        pose_weight = args.pose_weight if args.pose_weight is not None else pose_weight

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "last.pt"
    start_epoch = 0
    best_val = float("inf")
    best_epoch = -1
    best_val_metrics = None
    # Cache PoseBusters results per sample within one run to avoid repeated bust calls each epoch.
    # Also preload caches dumped by previous runs/ranks to reduce repeated bust calls across experiments.
    pose_score_cache = load_runtime_pose_cache(args.posebusters_cache_dir)

    if args.resume and ckpt_path.exists():
        state = torch.load(ckpt_path, map_location="cpu")
        model.load_state_dict(state["model"])
        head.load_state_dict(state["head"])
        if attn is not None and "attn" in state:
            attn.load_state_dict(state["attn"])
        if dataset_embed is not None and "dataset_embed" in state:
            dataset_embed.load_state_dict(state["dataset_embed"])
        optimizer.load_state_dict(state["optimizer"])
        start_epoch = state.get("epoch", 0) + 1

    if args.eval_only:
        eval_ckpt = Path(args.eval_ckpt) if args.eval_ckpt else None
        if eval_ckpt is None:
            if (out_dir / "best.pt").exists():
                eval_ckpt = out_dir / "best.pt"
            elif (out_dir / "last.pt").exists():
                eval_ckpt = out_dir / "last.pt"
        if eval_ckpt is None or not eval_ckpt.exists():
            raise FileNotFoundError("eval_only requires --eval_ckpt or a checkpoint in output_dir")
        state = torch.load(eval_ckpt, map_location="cpu")
        model.load_state_dict(state["model"])
        head.load_state_dict(state["head"])
        if attn is not None and "attn" in state:
            attn.load_state_dict(state["attn"])
        if dataset_embed is not None and "dataset_embed" in state:
            dataset_embed.load_state_dict(state["dataset_embed"])

        val_metrics = {}
        test_metrics = None
        test_metrics_by_name = {}
        if accelerator.is_main_process:
            val_metrics = evaluate_local(
                model,
                head,
                val_loader,
                accelerator.device,
                args.kseed,
                args.kseed_agg,
                attn,
                dataset_embed=dataset_embed,
                label_stats=(label_mean, label_std) if label_mean is not None else None,
            )
            test_metrics = (
                evaluate_local(
                    model,
                    head,
                    test_loader,
                    accelerator.device,
                    args.kseed,
                    args.kseed_agg,
                    attn,
                    dataset_embed=dataset_embed,
                    label_stats=(label_mean, label_std) if label_mean is not None else None,
                )
                if test_loader
                else None
            )
            for name, tl in test_loaders.items():
                test_metrics_by_name[name] = evaluate_local(
                    model,
                    head,
                    tl,
                    accelerator.device,
                    args.kseed,
                    args.kseed_agg,
                    attn,
                    dataset_embed=dataset_embed,
                    label_stats=(label_mean, label_std) if label_mean is not None else None,
                )
        if pose_mode != "off":
            save_runtime_pose_cache(args.posebusters_cache_dir, accelerator.process_index, pose_score_cache)
        accelerator.wait_for_everyone()

        if accelerator.is_main_process:
            config = vars(args)
            config["kseed_replicate"] = bool(args.kseed_backend == "cache" and args.kseed > 1)
            config.update({
                "git_commit": get_git_commit(),
                "cmd": " ".join(os.sys.argv),
                "torch_version": str(torch.__version__),
                "train_csvs": [str(p) for p in train_csvs],
                "val_csvs": [str(p) for p in val_csvs],
                "test_csvs": [str(p) for p in test_csvs],
                "test_names": [name for name, _ in test_sets],
                "eval_ckpt": str(eval_ckpt),
                "dataset_names": list(dataset_to_id.keys()),
                "dataset_weights": dataset_weight_map or {},
                "label_stats": label_stats or {},
            })
            (out_dir / "config.yaml").write_text(yaml.safe_dump(config))

            metrics_payload = {
                "val": val_metrics,
                "epoch": state.get("epoch"),
                "best": {
                    "val_rmse": float(val_metrics.get("rmse", float("inf"))),
                    "epoch": state.get("epoch"),
                    "val_metrics": val_metrics,
                },
            }
            if test_metrics:
                metrics_payload["test"] = test_metrics
            if test_metrics_by_name:
                metrics_payload["test_sets"] = test_metrics_by_name
            write_metrics(out_dir, metrics_payload, extra={"config": config})
            print(f"Eval-only metrics written to {out_dir}")
        return

    for epoch in range(start_epoch, args.epochs):
        model.train()
        head.train()
        if attn is not None:
            attn.train()
        total_loss = 0.0
        teacher_used_count = 0
        teacher_total_count = 0
        pose_used_count = 0
        pose_total_count = 0
        pose_pass_count = 0

        for batch in loader:
            graphs_wt = [g for item in batch for g in item["graphs_wt"]]
            graphs_mut = [g for item in batch for g in item["graphs_mut"]]
            y = torch.stack([item["ddg"] for item in batch]).to(accelerator.device)
            dataset_ids = torch.tensor([item.get("dataset_id", 0) for item in batch], device=accelerator.device)

            wt_batch = batch_graphs(graphs_wt)
            mut_batch = batch_graphs(graphs_mut)
            wt_batch = {k: v.to(accelerator.device) for k, v in wt_batch.items()}
            mut_batch = {k: v.to(accelerator.device) for k, v in mut_batch.items()}

            emb_wt = model(
                wt_batch["node_feats"],
                wt_batch["edge_index"],
                wt_batch["edge_attr"],
                wt_batch["node_types"],
                wt_batch["batch"],
            )
            emb_mut = model(
                mut_batch["node_feats"],
                mut_batch["edge_index"],
                mut_batch["edge_attr"],
                mut_batch["node_types"],
                mut_batch["batch"],
            )
            emb_wt = aggregate_embeddings(emb_wt, args.kseed, args.kseed_agg, attn)
            emb_mut = aggregate_embeddings(emb_mut, args.kseed, args.kseed_agg, attn)

            if dataset_embed is not None:
                ds_emb = dataset_embed(dataset_ids)
                emb_wt = emb_wt + ds_emb
                emb_mut = emb_mut + ds_emb

            ddg_pred = head(torch.cat([emb_wt, emb_mut], dim=-1))["ddg"]
            if label_mean is not None and label_std is not None:
                mean = label_mean[dataset_ids]
                std = label_std[dataset_ids]
                y_scaled = (y - mean) / std
            else:
                mean = None
                std = None
                y_scaled = y
            loss = nn.functional.mse_loss(ddg_pred, y_scaled, reduction="none")

            if dataset_weight_tensor is not None:
                weights = dataset_weight_tensor[dataset_ids]
                loss = loss * weights

            if pose_mode != "off":
                pose_scores = []
                pose_used_flags = []
                for item in batch:
                    sid = item["meta"].get("sample_id")
                    if sid in pose_score_cache:
                        cached_score, cached_used = pose_score_cache[sid]
                        pose_scores.append(cached_score)
                        pose_used_flags.append(cached_used)
                        continue
                    pre_score = item["meta"].get("posebusters_score")
                    pre_used = item["meta"].get("posebusters_used")
                    if pre_score is not None and pre_used is not None:
                        score = float(pre_score)
                        used_flag = int(pre_used)
                        if sid:
                            pose_score_cache[sid] = (score, used_flag)
                        pose_scores.append(score)
                        pose_used_flags.append(used_flag)
                        continue
                    sp = item["meta"].get("structure_path")
                    lp = item["meta"].get("ligand_path")
                    if sp and lp:
                        try:
                            res = run_posebusters(lp, protein=sp, mol_true=None)
                            score = float(res.score)
                            used_flag = 1
                        except Exception:
                            score = 0.0
                            used_flag = 1
                    else:
                        score = 1.0
                        used_flag = 0
                    if sid:
                        pose_score_cache[sid] = (score, used_flag)
                    pose_scores.append(score)
                    pose_used_flags.append(used_flag)
                pose_scores = torch.tensor(pose_scores, device=ddg_pred.device)
                pose_used_count += int(sum(pose_used_flags))
                pose_total_count += int(len(pose_used_flags))
                pose_pass_count += int(
                    sum(1 for score, used in zip(pose_scores.tolist(), pose_used_flags) if used and score >= pose_hard_threshold)
                )
                if pose_mode == "hard":
                    mask = pose_scores >= pose_hard_threshold
                    if mask.any():
                        loss = loss * mask.float()
                        loss = loss.sum() / mask.float().sum().clamp(min=1.0)
                    else:
                        loss = loss.mean()
                else:
                    loss = loss.mean() + pose_weight * (1.0 - pose_scores).mean()
            else:
                loss = loss.mean()

            if args.use_teacher and teacher_map:
                if mean is not None and std is not None:
                    ddg_pred_unscaled = ddg_pred * std + mean
                else:
                    ddg_pred_unscaled = ddg_pred
                teacher_deltas = []
                teacher_weights = []
                for item in batch:
                    sid = item["meta"]["sample_id"]
                    info = teacher_map.get(sid)
                    if info is None:
                        teacher_deltas.append(0.0)
                        teacher_weights.append(0.0)
                    else:
                        teacher_deltas.append(info["delta"])
                        teacher_weights.append(info["conf"])
                teacher_deltas = torch.tensor(teacher_deltas, device=ddg_pred.device)
                teacher_weights = torch.tensor(teacher_weights, device=ddg_pred.device)
                teacher_used_count += int((teacher_weights > 0).sum().item())
                teacher_total_count += int(teacher_weights.numel())
                if teacher_weights.sum() > 0:
                    if args.teacher_loss == "ranking":
                        target = torch.sign(teacher_deltas)
                        target[target == 0] = 1.0
                        pred_delta = ddg_pred_unscaled
                        t_loss = F.softplus(-target * (pred_delta - args.teacher_margin))
                        t_loss = (t_loss * teacher_weights).sum() / teacher_weights.sum().clamp(min=1.0)
                    else:
                        t_loss = nn.functional.mse_loss(ddg_pred_unscaled, teacher_deltas, reduction="none")
                        t_loss = (t_loss * teacher_weights).sum() / teacher_weights.sum().clamp(min=1.0)
                    loss = loss + args.teacher_weight * t_loss

            accelerator.backward(loss)
            optimizer.step()
            optimizer.zero_grad()
            total_loss += loss.item()

        accelerator.wait_for_everyone()
        val_metrics = {}
        test_metrics = None
        test_metrics_by_name = {}
        if accelerator.is_main_process:
            val_metrics = evaluate_local(
                model,
                head,
                val_loader,
                accelerator.device,
                args.kseed,
                args.kseed_agg,
                attn,
                dataset_embed=dataset_embed,
                label_stats=(label_mean, label_std) if label_mean is not None else None,
            )
            test_metrics = (
                evaluate_local(
                    model,
                    head,
                    test_loader,
                    accelerator.device,
                    args.kseed,
                    args.kseed_agg,
                    attn,
                    dataset_embed=dataset_embed,
                    label_stats=(label_mean, label_std) if label_mean is not None else None,
                )
                if test_loader
                else None
            )
            for name, tl in test_loaders.items():
                test_metrics_by_name[name] = evaluate_local(
                    model,
                    head,
                    tl,
                    accelerator.device,
                    args.kseed,
                    args.kseed_agg,
                    attn,
                    dataset_embed=dataset_embed,
                    label_stats=(label_mean, label_std) if label_mean is not None else None,
                )

        accelerator.wait_for_everyone()
        teacher_used = None
        if args.use_teacher and teacher_map:
            teacher_used = torch.tensor([float(teacher_used_count), float(teacher_total_count)], device=accelerator.device)
            try:
                teacher_used = accelerator.reduce(teacher_used, reduction="sum")
            except Exception:
                # Fallback to local counts if reduce is unavailable.
                teacher_used = teacher_used

        pose_stats = None
        if pose_mode != "off":
            pose_stats = torch.tensor(
                [float(pose_used_count), float(pose_total_count), float(pose_pass_count)],
                device=accelerator.device,
            )
            try:
                pose_stats = accelerator.reduce(pose_stats, reduction="sum")
            except Exception:
                pose_stats = pose_stats

        if accelerator.is_main_process:
            val_rmse = val_metrics.get("rmse", float("inf"))

            state = {
                "model": unwrap_module(model).state_dict(),
                "head": unwrap_module(head).state_dict(),
                "optimizer": optimizer.state_dict(),
                "epoch": epoch,
            }
            if attn is not None:
                state["attn"] = unwrap_module(attn).state_dict()
            if dataset_embed is not None:
                state["dataset_embed"] = unwrap_module(dataset_embed).state_dict()
            torch.save(state, ckpt_path)
            if val_rmse < best_val:
                best_val = val_rmse
                best_epoch = epoch
                best_val_metrics = val_metrics
                torch.save(state, out_dir / "best.pt")

            config = vars(args)
            config["kseed_replicate"] = bool(args.kseed_backend == "cache" and args.kseed > 1)
            config.update({
                "git_commit": get_git_commit(),
                "cmd": " ".join(os.sys.argv),
                "torch_version": str(torch.__version__),
                "train_csvs": [str(p) for p in train_csvs],
                "val_csvs": [str(p) for p in val_csvs],
                "test_csvs": [str(p) for p in test_csvs],
                "test_names": [name for name, _ in test_sets],
                "dataset_names": list(dataset_to_id.keys()),
                "dataset_weights": dataset_weight_map or {},
                "label_stats": label_stats or {},
            })
            (out_dir / "config.yaml").write_text(yaml.safe_dump(config))

            metrics_payload = {
                "val": val_metrics,
                "epoch": epoch,
                "best": {
                    "val_rmse": float(best_val),
                    "epoch": int(best_epoch) if best_epoch >= 0 else None,
                    "val_metrics": best_val_metrics,
                },
            }
            if test_metrics:
                metrics_payload["test"] = test_metrics
            if test_metrics_by_name:
                metrics_payload["test_sets"] = test_metrics_by_name
            if pose_stats is not None:
                used = int(pose_stats[0].item()) if isinstance(pose_stats, torch.Tensor) else 0
                total = int(pose_stats[1].item()) if isinstance(pose_stats, torch.Tensor) else 0
                passed = int(pose_stats[2].item()) if isinstance(pose_stats, torch.Tensor) else 0
                pass_rate = passed / max(1, used)
                filtered_rate = 1.0 - pass_rate
                enabled_ratio = used / max(1, total)
                metrics_payload["posebusters"] = {
                    "used": used,
                    "total": total,
                    "pass_rate": pass_rate,
                    "filtered_rate": filtered_rate,
                    "enabled_ratio": enabled_ratio,
                }
                if used == 0:
                    print(
                        "WARNING: PoseBusters enabled but no usable "
                        "(structure_path, ligand_path) pairs were found in this epoch. "
                        "Current PoseBusters setting is effectively a no-op."
                    )
            write_metrics(out_dir, metrics_payload, extra={"config": config})
            if args.use_teacher and teacher_map:
                used = int(teacher_used[0].item()) if isinstance(teacher_used, torch.Tensor) else 0
                total = int(teacher_used[1].item()) if isinstance(teacher_used, torch.Tensor) else 0
                print(f"Epoch {epoch} loss={total_loss/len(loader):.4f} val_rmse={val_rmse:.4f} teacher_used={used}/{total}")
            else:
                print(f"Epoch {epoch} loss={total_loss/len(loader):.4f} val_rmse={val_rmse:.4f}")


if __name__ == "__main__":
    main()
