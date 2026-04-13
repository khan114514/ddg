"""Evaluation metrics for affinity/ΔΔG."""
from __future__ import annotations

from typing import Dict, Optional
import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score


def rmse(y_true, y_pred) -> float:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mae(y_true, y_pred) -> float:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return float(np.mean(np.abs(y_true - y_pred)))


def pearson(y_true, y_pred) -> float:
    if len(y_true) < 2:
        return float("nan")
    if np.std(y_true) == 0 or np.std(y_pred) == 0:
        return float("nan")
    return float(stats.pearsonr(y_true, y_pred)[0])


def spearman(y_true, y_pred) -> float:
    if len(y_true) < 2:
        return float("nan")
    if np.std(y_true) == 0 or np.std(y_pred) == 0:
        return float("nan")
    return float(stats.spearmanr(y_true, y_pred)[0])


def sign_auc(y_true, y_pred) -> Optional[float]:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    labels = (y_true > 0).astype(int)
    if labels.min() == labels.max():
        return None
    try:
        return float(roc_auc_score(labels, y_pred))
    except Exception:
        return None


def compute_all(y_true, y_pred) -> Dict[str, float]:
    metrics = {
        "rmse": rmse(y_true, y_pred),
        "mae": mae(y_true, y_pred),
        "pearson": pearson(y_true, y_pred),
        "spearman": spearman(y_true, y_pred),
    }
    auc = sign_auc(y_true, y_pred)
    if auc is not None:
        metrics["sign_auc"] = auc
    return metrics
