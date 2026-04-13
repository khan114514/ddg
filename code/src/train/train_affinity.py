#!/usr/bin/env python
"""Train affinity model on LP-PDBBind splits."""
from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from accelerate import Accelerator, DistributedDataParallelKwargs
import yaml

from src.data.ddmuffin_csv import iter_rows
from src.data.graph_builder import build_interface_graph
from src.models.encoder_interface_gnn import InterfaceGNN
from src.models.ddg_head import RegressionHead
from src.eval.metrics import compute_all
from src.eval.report import write_metrics


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def unwrap_module(module: nn.Module) -> nn.Module:
    """Unwrap DDP/DataParallel modules without importing deepspeed."""
    while hasattr(module, "module"):
        module = module.module  # type: ignore[assignment]
    return module


def get_git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return "unknown"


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


def collate_fn(batch):
    graphs = [b[0] for b in batch]
    labels = torch.stack([b[1] for b in batch])
    return graphs, labels

class GraphDataset(Dataset):
    def __init__(self, csv_path: str, cache_dir: str, task: str = "affinity"):
        self.csv_path = Path(csv_path)
        self.dataset_name = self.csv_path.stem
        self.cache_dir = Path(cache_dir)
        self.rows = list(iter_rows(csv_path, task=task))

    def __len__(self):
        return len(self.rows)

    def _cache_path(self, row) -> Path:
        return self.cache_dir / f"{self.dataset_name}_{row['_index']}.pt"

    def __getitem__(self, idx: int):
        row = self.rows[idx]
        cache_path = self._cache_path(row)
        if cache_path.exists():
            payload = torch.load(cache_path)
            graph = payload["graph"]
        else:
            graph = build_interface_graph(
                sequence=row.get("sequence"),
                smiles=row.get("smiles"),
                protein_path=row.get("structure_path") or row.get("protein_path"),
                ligand_path=row.get("ligand_path"),
                ligand_id=row.get("ligand_id"),
            )
        affinity = row.get("affinity")
        if affinity is None or (isinstance(affinity, float) and np.isnan(affinity)):
            raise ValueError(f"Missing affinity at row {idx} in {self.csv_path}")
        return graph, torch.tensor(float(affinity), dtype=torch.float32)


def evaluate(model, head, loader, accelerator: Accelerator):
    model.eval()
    head.eval()
    preds = []
    labels = []
    for graphs, y in loader:
        with torch.no_grad():
            batch = batch_graphs(graphs)
            batch = {k: v.to(accelerator.device) for k, v in batch.items()}
            y = y.to(accelerator.device)
            emb = model(
                batch["node_feats"],
                batch["edge_index"],
                batch["edge_attr"],
                batch["node_types"],
                batch["batch"],
            )
            pred = head(emb)
            preds.append(accelerator.gather_for_metrics(pred.detach()))
            labels.append(accelerator.gather_for_metrics(y.detach()))
    if preds:
        preds = torch.cat(preds).cpu().numpy()
        labels = torch.cat(labels).cpu().numpy()
    else:
        preds = np.array([])
        labels = np.array([])
    return compute_all(labels, preds)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_csv", required=True)
    parser.add_argument("--val_csv", required=True)
    parser.add_argument("--test_csv", required=True)
    parser.add_argument("--cache_dir", default="data/cache")
    parser.add_argument("--output_dir", default="results/affinity")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--num_layers", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
    accelerator = Accelerator(kwargs_handlers=[ddp_kwargs])
    set_seed(args.seed)

    train_ds = GraphDataset(args.train_csv, args.cache_dir, task="affinity")
    val_ds = GraphDataset(args.val_csv, args.cache_dir, task="affinity")
    test_ds = GraphDataset(args.test_csv, args.cache_dir, task="affinity")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, collate_fn=collate_fn)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, collate_fn=collate_fn)

    sample_graph, _ = train_ds[0]
    node_dim = sample_graph["node_feats"].shape[1]
    model = InterfaceGNN(node_dim=node_dim, hidden_dim=args.hidden_dim, num_layers=args.num_layers, dropout=args.dropout)
    head = RegressionHead(input_dim=args.hidden_dim * 2, hidden_dim=args.hidden_dim * 2, dropout=args.dropout)

    optimizer = torch.optim.AdamW(list(model.parameters()) + list(head.parameters()), lr=args.lr)

    model, head, optimizer, train_loader, val_loader, test_loader = accelerator.prepare(
        model, head, optimizer, train_loader, val_loader, test_loader
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_val = float("inf")
    start_epoch = 0

    ckpt_path = out_dir / "last.pt"
    if args.resume and ckpt_path.exists():
        state = torch.load(ckpt_path, map_location="cpu")
        model.load_state_dict(state["model"])
        head.load_state_dict(state["head"])
        optimizer.load_state_dict(state["optimizer"])
        start_epoch = state.get("epoch", 0) + 1

    for epoch in range(start_epoch, args.epochs):
        model.train()
        head.train()
        total_loss = 0.0
        for graphs, y in train_loader:
            batch = batch_graphs(graphs)
            batch = {k: v.to(accelerator.device) for k, v in batch.items()}
            y = y.to(accelerator.device)
            emb = model(
                batch["node_feats"],
                batch["edge_index"],
                batch["edge_attr"],
                batch["node_types"],
                batch["batch"],
            )
            pred = head(emb)
            loss = nn.functional.mse_loss(pred, y)
            accelerator.backward(loss)
            optimizer.step()
            optimizer.zero_grad()
            total_loss += loss.item()

        if accelerator.is_main_process:
            val_metrics = evaluate(model, head, val_loader, accelerator)
            test_metrics = evaluate(model, head, test_loader, accelerator)
            val_rmse = val_metrics.get("rmse", float("inf"))

            state = {
                "model": unwrap_module(model).state_dict(),
                "head": unwrap_module(head).state_dict(),
                "optimizer": optimizer.state_dict(),
                "epoch": epoch,
            }
            torch.save(state, ckpt_path)
            if val_rmse < best_val:
                best_val = val_rmse
                torch.save(state, out_dir / "best.pt")

            config = vars(args)
            config.update({
                "git_commit": get_git_commit(),
                "cmd": " ".join(os.sys.argv),
                "torch_version": str(torch.__version__),
            })
            (out_dir / "config.yaml").write_text(yaml.safe_dump(config))
            write_metrics(out_dir, {"val": val_metrics, "test": test_metrics}, extra={"config": config})
            print(f"Epoch {epoch} loss={total_loss/len(train_loader):.4f} val_rmse={val_rmse:.4f}")


if __name__ == "__main__":
    main()
