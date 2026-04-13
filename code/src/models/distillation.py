"""Boltz teacher ranking distillation loss."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def pairwise_ranking_loss(
    pred_wt: torch.Tensor,
    pred_mut: torch.Tensor,
    teacher_wt: torch.Tensor,
    teacher_mut: torch.Tensor,
    margin: float = 0.0,
    weight_by_teacher: bool = True,
) -> torch.Tensor:
    """Pairwise ranking loss encouraging pred order to match teacher order.

    Returns mean loss over valid pairs.
    """
    with torch.no_grad():
        teacher_delta = teacher_mut - teacher_wt
        target = torch.sign(teacher_delta)
        target[target == 0] = 1.0
        weights = torch.abs(teacher_delta) if weight_by_teacher else torch.ones_like(teacher_delta)

    pred_delta = pred_mut - pred_wt
    # Softplus-based pairwise loss: log(1+exp(-y*(pred_delta - margin)))
    loss = F.softplus(-target * (pred_delta - margin))
    loss = loss * weights
    return loss.mean()
