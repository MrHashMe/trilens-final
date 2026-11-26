"""Shared scalar evaluation metrics for ablations, robustness, efficiency, and comparison modules.

Explicitly distinguishes:
- ``macro_f1_all_classes`` (fixed denominator over all ``0..n_classes-1`` known classes) vs
  ``macro_f1_present_classes`` (only classes with support > 0 in the slice, backward-compatible
  with ``known_macro_f1``).
- ``ood_auroc_vs_all_known`` (``y == UNKNOWN`` vs all known windows ``y >= 0``, incl. known attacks)
  vs ``ood_auroc_vs_benign`` (``y == UNKNOWN`` vs benign windows ``y == 0`` only).
- Undefined estimates return ``float("nan")`` (scalar) or ``None`` (serialized interval/dict),
  NEVER ``0.0 [0.0, 0.0]``.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score

from trilens.data.dataset import UNKNOWN


def _to_pred_indices(probs_or_pred: np.ndarray) -> np.ndarray:
    arr = np.asarray(probs_or_pred)
    if arr.ndim == 2:
        return arr.argmax(axis=1).astype(np.int64)
    return arr.astype(np.int64)


def macro_f1_present_classes(y: np.ndarray, probs: np.ndarray, n_classes: int | None = None) -> float:
    """Macro-F1 over known-class windows (``y >= 0``), averaging strictly over classes present in ``y[y >= 0]``."""
    _ = n_classes
    y_arr = np.asarray(y)
    mask = y_arr >= 0
    if not mask.any():
        return float("nan")
    pred = _to_pred_indices(probs)[mask]
    present = sorted(set(y_arr[mask].tolist()))
    return float(f1_score(y_arr[mask], pred, labels=present, average="macro", zero_division=0))


def macro_f1_all_classes(y: np.ndarray, probs: np.ndarray, n_classes: int) -> float:
    """Macro-F1 over known-class windows (``y >= 0``), averaging across ALL ``0..n_classes-1`` classes."""
    y_arr = np.asarray(y)
    mask = y_arr >= 0
    if not mask.any() or n_classes <= 0:
        return float("nan")
    pred = _to_pred_indices(probs)[mask]
    return float(f1_score(y_arr[mask], pred, labels=list(range(n_classes)), average="macro", zero_division=0))


def macro_f1_breakdown(
    y: np.ndarray,
    probs: np.ndarray,
    n_classes: int,
    class_names: list[str] | tuple[str, ...] | None = None,
    *,
    digits: int | None = 6,
) -> dict[str, object]:
    """Explicit Macro-F1 breakdown reporting both all-class and present-class variants with exact class support."""
    y_arr = np.asarray(y, dtype=np.int64)
    mask = y_arr >= 0
    names = list(class_names) if class_names is not None else [str(i) for i in range(n_classes)]
    support = {names[c]: int((y_arr[mask] == c).sum()) for c in range(n_classes)}
    present_ids = [c for c in range(n_classes) if support[names[c]] > 0]
    absent_ids = [c for c in range(n_classes) if support[names[c]] == 0]

    def _fmt(v: float) -> float | None:
        if not np.isfinite(v):
            return None
        return round(float(v), digits) if digits is not None else float(v)

    f1_all = _fmt(macro_f1_all_classes(y_arr, probs, n_classes))
    f1_pres = _fmt(macro_f1_present_classes(y_arr, probs, n_classes))
    out: dict[str, object] = {
        "macro_f1_all_classes": f1_all,
        "macro_f1_present_classes": f1_pres,
        "n_known_windows": int(mask.sum()),
        "n_classes_total": int(n_classes),
        "n_classes_present": int(len(present_ids)),
        "present_classes": [names[c] for c in present_ids],
        "absent_classes": [names[c] for c in absent_ids],
        "class_support": support,
    }
    if n_classes == 6:
        out["macro_f1_all_6_classes"] = f1_all
    return out


def known_macro_f1(y: np.ndarray, probs: np.ndarray, n_classes: int) -> float:
    """Backward-compatible alias for :func:`macro_f1_present_classes` over known-class windows (``y >= 0``)."""
    return macro_f1_present_classes(y, probs, n_classes)


def unknown_to_normal_leakage(y: np.ndarray, verdict: np.ndarray) -> float:
    """Fraction of held-out unseen-family windows (``y == UNKNOWN``) mis-triaged as ``normal``."""
    mask = np.asarray(y) == UNKNOWN
    if not mask.any():
        return float("nan")
    return float((np.asarray(verdict)[mask] == "normal").mean())


def benign_false_escalation(y: np.ndarray, verdict: np.ndarray) -> float:
    """Fraction of benign windows (``y == 0``) escalated to ``anomalous`` or ``malicious``."""
    mask = np.asarray(y) == 0
    if not mask.any():
        return float("nan")
    return float((np.asarray(verdict)[mask] != "normal").mean())


def abstention_rate(verdict: np.ndarray) -> float:
    """Fraction of windows assigned the ``anomalous`` abstention verdict."""
    v = np.asarray(verdict)
    if len(v) == 0:
        return float("nan")
    return float((v == "anomalous").mean())


def ood_auroc_vs_all_known(y: np.ndarray, scores: np.ndarray) -> float:
    """AUROC separating held-out unseen attacks (``y == UNKNOWN``) from ALL known windows (``y >= 0``)."""
    y_arr = np.asarray(y)
    s_arr = np.asarray(scores, dtype=np.float64)
    valid = np.isfinite(s_arr)
    pos = (y_arr == UNKNOWN) & valid
    neg = (y_arr >= 0) & valid
    if not pos.any() or not neg.any():
        return float("nan")
    keep = pos | neg
    return float(roc_auc_score(pos[keep].astype(np.int64), s_arr[keep]))


def ood_auroc_vs_benign(y: np.ndarray, scores: np.ndarray) -> float:
    """AUROC separating held-out unseen attacks (``y == UNKNOWN``) from benign windows (``y == 0``) only."""
    y_arr = np.asarray(y)
    s_arr = np.asarray(scores, dtype=np.float64)
    valid = np.isfinite(s_arr)
    pos = (y_arr == UNKNOWN) & valid
    neg = (y_arr == 0) & valid
    if not pos.any() or not neg.any():
        return float("nan")
    keep = pos | neg
    return float(roc_auc_score(pos[keep].astype(np.int64), s_arr[keep]))


def ood_auroc(y: np.ndarray, scores: np.ndarray) -> float:
    """Backward-compatible alias for :func:`ood_auroc_vs_all_known`."""
    return ood_auroc_vs_all_known(y, scores)


def ood_auroc_comparators(
    y: np.ndarray,
    scores: np.ndarray,
    *,
    digits: int | None = 6,
) -> dict[str, object]:
    """Return both explicit OOD AUROC comparators with exact ``n_pos`` and ``n_neg`` denominators."""
    y_arr = np.asarray(y)
    s_arr = np.asarray(scores, dtype=np.float64)
    valid = np.isfinite(s_arr)
    n_pos = int(((y_arr == UNKNOWN) & valid).sum())
    n_neg_known = int(((y_arr >= 0) & valid).sum())
    n_neg_ben = int(((y_arr == 0) & valid).sum())

    def _fmt(v: float) -> float | None:
        if not np.isfinite(v):
            return None
        return round(float(v), digits) if digits is not None else float(v)

    return {
        "ood_auroc_vs_all_known": _fmt(ood_auroc_vs_all_known(y_arr, s_arr)),
        "ood_auroc_vs_all_known_n_pos": n_pos,
        "ood_auroc_vs_all_known_n_neg": n_neg_known,
        "ood_auroc_vs_benign": _fmt(ood_auroc_vs_benign(y_arr, s_arr)),
        "ood_auroc_vs_benign_n_pos": n_pos,
        "ood_auroc_vs_benign_n_neg": n_neg_ben,
    }


def safe_ci_dict(
    point: float,
    ci_low: float,
    ci_high: float,
    *,
    digits: int | None = 6,
    value_key: str = "value",
) -> dict[str, float] | None:
    """Format a bootstrap interval dict or return ``None`` (unavailable) when ``point`` is non-finite.

    Never encodes undefined/empty-slice estimates as ``0.0 [0.0, 0.0]``.
    """
    if not np.isfinite(point):
        return None
    p = float(point)
    lo = float(ci_low) if np.isfinite(ci_low) else p
    hi = float(ci_high) if np.isfinite(ci_high) else p
    if lo > hi:
        lo, hi = hi, lo
    if digits is None:
        return {value_key: p, "ci_low": lo, "ci_high": hi}
    return {value_key: round(p, digits), "ci_low": round(lo, digits), "ci_high": round(hi, digits)}


def _known_attack_outcome(y_true: int, verdict: str, family_pred: int) -> str:
    """Categorize final-action attribution outcome on one known-attack window (``y_true > 0``)."""
    if verdict == "normal":
        return "missed_as_normal"
    if verdict == "anomalous":
        return "abstained_anomalous"
    if verdict == "malicious":
        if family_pred == y_true:
            return "correct_family"
        if family_pred < 0:
            return "rule_malicious_no_family"
        return "wrong_family"
    return "other"


def paired_known_attack_attribution(
    y: np.ndarray,
    verdict_a: np.ndarray,
    family_a: np.ndarray,
    verdict_b: np.ndarray,
    family_b: np.ndarray,
    class_names: list[str] | tuple[str, ...],
    *,
    label_a: str = "TriLens",
    label_b: str = "Connection-only",
) -> dict[str, object]:
    """Paired known-attack final-action family attribution table (exact 2x2 + per-family error breakdown).

    Evaluates strictly over known-attack windows (``(y > 0) & (y != UNKNOWN)``). A window counts as
    correctly attributed iff ``verdict == "malicious"`` AND ``family == y``.
    """
    y_arr = np.asarray(y, dtype=np.int64)
    va = np.asarray(verdict_a, dtype=object)
    fa = np.asarray(family_a, dtype=np.int64)
    vb = np.asarray(verdict_b, dtype=object)
    fb = np.asarray(family_b, dtype=np.int64)

    mask = (y_arr > 0) & (y_arr != UNKNOWN)
    idx = np.flatnonzero(mask)
    n_ka = int(len(idx))
    if n_ka == 0:
        return {
            "label_a": label_a,
            "label_b": label_b,
            "n_known_attack": 0,
            "correct_a": 0,
            "correct_b": 0,
            "rate_a": None,
            "rate_b": None,
            "net_diff_a_minus_b": 0,
            "paired_2x2": {"both_correct": 0, "only_a_correct": 0, "only_b_correct": 0, "both_wrong": 0},
            "outcome_breakdown_a": {},
            "outcome_breakdown_b": {},
            "by_family": {},
            "paired_outcome_transitions": {},
        }

    ok_a = (va[idx] == "malicious") & (fa[idx] == y_arr[idx])
    ok_b = (vb[idx] == "malicious") & (fb[idx] == y_arr[idx])
    out_a = [_known_attack_outcome(int(y_arr[i]), str(va[i]), int(fa[i])) for i in idx.tolist()]
    out_b = [_known_attack_outcome(int(y_arr[i]), str(vb[i]), int(fb[i])) for i in idx.tolist()]

    outcome_keys = (
        "correct_family",
        "abstained_anomalous",
        "wrong_family",
        "missed_as_normal",
        "rule_malicious_no_family",
    )

    def _count_outcomes(seq: list[str]) -> dict[str, int]:
        return {k: int(sum(1 for x in seq if x == k)) for k in outcome_keys}

    transitions: dict[str, int] = {}
    for oa, ob in zip(out_a, out_b, strict=True):
        if oa != ob:
            tk = f"{label_a}:{oa} | {label_b}:{ob}"
            transitions[tk] = transitions.get(tk, 0) + 1

    by_family: dict[str, dict[str, object]] = {}
    present_fams = sorted(set(y_arr[idx].tolist()))
    for cls_i in present_fams:
        fname = str(class_names[cls_i]) if 0 <= cls_i < len(class_names) else f"class_{cls_i}"
        fm = y_arr[idx] == cls_i
        f_ok_a = ok_a[fm]
        f_ok_b = ok_b[fm]
        f_out_a = [o for o, keep in zip(out_a, fm.tolist(), strict=True) if keep]
        f_out_b = [o for o, keep in zip(out_b, fm.tolist(), strict=True) if keep]
        nf = int(fm.sum())
        ca_f = int(f_ok_a.sum())
        cb_f = int(f_ok_b.sum())
        by_family[fname] = {
            "n_windows": nf,
            "correct_a": ca_f,
            "correct_b": cb_f,
            "rate_a": round(ca_f / nf, 6),
            "rate_b": round(cb_f / nf, 6),
            "net_diff_a_minus_b": ca_f - cb_f,
            "paired_2x2": {
                "both_correct": int((f_ok_a & f_ok_b).sum()),
                "only_a_correct": int((f_ok_a & ~f_ok_b).sum()),
                "only_b_correct": int((~f_ok_a & f_ok_b).sum()),
                "both_wrong": int((~f_ok_a & ~f_ok_b).sum()),
            },
            "outcome_breakdown_a": _count_outcomes(f_out_a),
            "outcome_breakdown_b": _count_outcomes(f_out_b),
        }

    ca = int(ok_a.sum())
    cb = int(ok_b.sum())
    return {
        "label_a": label_a,
        "label_b": label_b,
        "n_known_attack": n_ka,
        "correct_a": ca,
        "correct_b": cb,
        "rate_a": round(ca / n_ka, 6),
        "rate_b": round(cb / n_ka, 6),
        "net_diff_a_minus_b": ca - cb,
        "paired_2x2": {
            "both_correct": int((ok_a & ok_b).sum()),
            "only_a_correct": int((ok_a & ~ok_b).sum()),
            "only_b_correct": int((~ok_a & ok_b).sum()),
            "both_wrong": int((~ok_a & ~ok_b).sum()),
        },
        "outcome_breakdown_a": _count_outcomes(out_a),
        "outcome_breakdown_b": _count_outcomes(out_b),
        "by_family": by_family,
        "paired_outcome_transitions": dict(sorted(transitions.items(), key=lambda kv: (-kv[1], kv[0]))),
    }
