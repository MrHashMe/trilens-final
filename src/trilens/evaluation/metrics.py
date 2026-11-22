"""Shared scalar evaluation metrics for ablations, robustness, efficiency, and comparison modules."""

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score

from trilens.data.dataset import UNKNOWN


def known_macro_f1(y: np.ndarray, probs: np.ndarray, n_classes: int) -> float:
    """Macro-F1 over known-class windows (``y >= 0``)."""
    mask = y >= 0
    if not mask.any():
        return float("nan")
    pred = probs[mask].argmax(axis=1)
    present = sorted(set(y[mask].tolist()))
    return float(f1_score(y[mask], pred, labels=present, average="macro", zero_division=0))


def unknown_to_normal_leakage(y: np.ndarray, verdict: np.ndarray) -> float:
    """Fraction of held-out unseen-family windows (``y == UNKNOWN``) mis-triaged as ``normal``."""
    mask = y == UNKNOWN
    if not mask.any():
        return float("nan")
    return float((verdict[mask] == "normal").mean())


def benign_false_escalation(y: np.ndarray, verdict: np.ndarray) -> float:
    """Fraction of benign windows (``y == 0``) escalated to ``anomalous`` or ``malicious``."""
    mask = y == 0
    if not mask.any():
        return float("nan")
    return float((verdict[mask] != "normal").mean())


def abstention_rate(verdict: np.ndarray) -> float:
    """Fraction of windows assigned the ``anomalous`` abstention verdict."""
    if len(verdict) == 0:
        return float("nan")
    return float((verdict == "anomalous").mean())


def ood_auroc(y: np.ndarray, scores: np.ndarray) -> float:
    """AUROC separating held-out unseen attacks (``y == UNKNOWN``) from known windows (``y >= 0``)."""
    valid = np.isfinite(scores)
    pos = (y == UNKNOWN) & valid
    neg = (y >= 0) & valid
    if not pos.any() or not neg.any():
        return float("nan")
    keep = pos | neg
    return float(roc_auc_score(pos[keep].astype(np.int64), scores[keep]))
