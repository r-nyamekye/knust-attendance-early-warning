"""The one scorer. Every metric for every method comes from here, computed from logged components.

No other script computes its own metric. tests/test_scorer.py checks that.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


def top_k_mask(p: np.ndarray, k: int, tiebreak: np.ndarray | None = None) -> np.ndarray:
    """Boolean mask of the k highest scores. Ties are broken by `tiebreak` (higher first), then by order.

    A fixed K always flags exactly k students, even when many scores are tied (a rule with few values).
    """
    p = np.asarray(p, dtype=float)
    k = int(max(0, min(k, len(p))))
    tb = np.zeros_like(p) if tiebreak is None else np.asarray(tiebreak, dtype=float)
    order = np.lexsort((np.arange(len(p)), -tb, -p))  # primary -p, then -tiebreak, then index
    mask = np.zeros(len(p), dtype=bool)
    mask[order[:k]] = True
    return mask


def at_k(y: np.ndarray, p: np.ndarray, k: int, tiebreak: np.ndarray | None = None) -> dict:
    y = np.asarray(y, dtype=int)
    m = top_k_mask(p, k, tiebreak)
    tp = int(y[m].sum())
    events = int(y.sum())
    return {
        "k": int(m.sum()),
        "tp_at_k": tp,
        "recall_at_k": tp / events if events else float("nan"),
        "precision_at_k": tp / m.sum() if m.sum() else float("nan"),
        "events": events,
    }


def flagged_calibration_gap(y: np.ndarray, p: np.ndarray, k: int) -> float:
    """Observed failure rate minus mean predicted risk among the k flagged students.

    A positive gap means the model under-states risk where the advisor acts.
    """
    m = top_k_mask(p, k)
    if m.sum() == 0:
        return float("nan")
    return float(np.mean(np.asarray(y)[m]) - np.mean(np.asarray(p)[m]))


def ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    """Expected calibration error with equal-count bins."""
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    groups = np.array_split(order, bins)
    total = 0.0
    for g in groups:
        if len(g):
            total += len(g) / len(p) * abs(y[g].mean() - p[g].mean())
    return float(total)


def score(y, p, k: int, tiebreak=None, is_probability: bool = True) -> dict:
    """All metrics for one method on one set of instances."""
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    out = at_k(y, p, k, tiebreak)
    both = len(np.unique(y)) == 2
    out["auc"] = float(roc_auc_score(y, p)) if both else float("nan")
    out["ap"] = float(average_precision_score(y, p)) if both else float("nan")
    if is_probability:
        out["brier"] = float(brier_score_loss(y, np.clip(p, 0, 1)))
        out["ece"] = ece(y, p)
        out["flagged_gap"] = flagged_calibration_gap(y, p, k)
    else:  # rule scores are rankings, not probabilities
        out["brier"] = out["ece"] = out["flagged_gap"] = float("nan")
    out["n"] = int(len(y))
    out["prevalence"] = float(y.mean()) if len(y) else float("nan")
    return out
