"""ΔΔG regression head and optional classification head."""
from __future__ import annotations

import torch
from torch import nn


class RegressionHead(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 256, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class DDGHead(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 256, dropout: float = 0.1, with_cls: bool = False):
        super().__init__()
        self.reg = RegressionHead(input_dim, hidden_dim=hidden_dim, dropout=dropout)
        self.with_cls = with_cls
        if with_cls:
            self.cls = nn.Sequential(
                nn.Linear(input_dim, hidden_dim // 2),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim // 2, 1),
            )
        else:
            self.cls = None

    def forward(self, x: torch.Tensor):
        out = {"ddg": self.reg(x)}
        if self.with_cls:
            out["ddg_logit"] = self.cls(x).squeeze(-1)
        return out
