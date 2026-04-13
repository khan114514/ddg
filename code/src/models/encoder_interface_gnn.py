"""Interface graph encoder (simple invariant GNN)."""
from __future__ import annotations

from typing import Optional
import torch
from torch import nn


def scatter_sum(src: torch.Tensor, index: torch.Tensor, dim_size: int) -> torch.Tensor:
    out = torch.zeros((dim_size, src.size(-1)), device=src.device, dtype=src.dtype)
    out.index_add_(0, index, src)
    return out


def scatter_mean(src: torch.Tensor, index: torch.Tensor, dim_size: int) -> torch.Tensor:
    out = scatter_sum(src, index, dim_size)
    count = torch.zeros((dim_size, 1), device=src.device, dtype=src.dtype)
    ones = torch.ones((src.size(0), 1), device=src.device, dtype=src.dtype)
    count.index_add_(0, index, ones)
    count = torch.clamp(count, min=1.0)
    return out / count


class MessagePassingLayer(nn.Module):
    def __init__(self, hidden_dim: int, edge_dim: int, dropout: float = 0.1):
        super().__init__()
        self.edge_mlp = nn.Sequential(
            nn.Linear(edge_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.msg_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2 + hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.norm = nn.LayerNorm(hidden_dim)
        self.act = nn.ReLU()

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        if edge_index.numel() == 0:
            return x
        src, dst = edge_index
        e = self.edge_mlp(edge_attr)
        m_in = torch.cat([x[src], x[dst], e], dim=-1)
        m = self.msg_mlp(m_in)
        agg = scatter_sum(m, dst, x.size(0))
        x = self.norm(x + agg)
        return self.act(x)


class InterfaceGNN(nn.Module):
    def __init__(
        self,
        node_dim: int,
        edge_dim: int = 2,
        hidden_dim: int = 128,
        num_layers: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.node_proj = nn.Linear(node_dim, hidden_dim)
        self.layers = nn.ModuleList(
            [MessagePassingLayer(hidden_dim, edge_dim, dropout=dropout) for _ in range(num_layers)]
        )
        self.out_norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        node_feats: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        node_types: torch.Tensor,
        batch: torch.Tensor,
    ) -> torch.Tensor:
        x = self.node_proj(node_feats)
        for layer in self.layers:
            x = layer(x, edge_index, edge_attr)
        x = self.out_norm(x)

        num_graphs = int(batch.max().item()) + 1 if batch.numel() > 0 else 1
        ligand_mask = node_types == 0
        protein_mask = node_types == 1

        ligand_pool = scatter_mean(x[ligand_mask], batch[ligand_mask], num_graphs) if ligand_mask.any() else torch.zeros((num_graphs, x.size(-1)), device=x.device)
        protein_pool = scatter_mean(x[protein_mask], batch[protein_mask], num_graphs) if protein_mask.any() else torch.zeros((num_graphs, x.size(-1)), device=x.device)

        return torch.cat([protein_pool, ligand_pool], dim=-1)
