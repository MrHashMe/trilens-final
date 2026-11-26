"""Calibration: sign-verified prior-shift recovery, L2 Bias+Temperature scaling, 5-fold CV gate, ECE & plots.

Implements Spec §5.2 and Red-Team C1:
- Exact analytical prior-shift recovery: ``z_adj = z + tau_la * log(pi) - log(w)``, asserting ``w == 1``
  whenever ``tau_la > 0``.
- L2-regularised Bias-Corrected Temperature Scaling fit on known-class validation logits with zero-sum bias.
- Mandatory 5-fold host x hour cluster-CV validation gate rejecting any calibrator whose CV-val ECE regresses
  by > ``max_ece_regression`` (0.002) or whose CV-val NLL increases.
- Binary ``(T_text, b_text)`` calibration for ``ModernBERT+LoRA`` on ``strings val``.
- Both 15-bin equal-width and 15-bin equal-mass ECE tables and reliability diagrams.
"""

from pathlib import Path
from typing import Literal

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  (backend must be chosen first)
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import torch  # noqa: E402
from loguru import logger  # noqa: E402
from pydantic import Field  # noqa: E402

from trilens.utils.config import StrictModel  # noqa: E402


class CalibrationFit(StrictModel):
    """Fitted and CV-validated multi-class calibrator stored inside configs/thresholds.json."""

    method: Literal["bias_temperature", "temperature_only", "prior_only_identity"]
    accepted: bool
    temperature: float = Field(gt=0.0)
    bias: list[float]
    tau_la: float = Field(ge=0.0)
    log_prior: list[float] | None = None
    class_weights: list[float] | None = None
    cv_folds: int = Field(ge=2)
    val_nll_raw: float = Field(ge=0.0)
    val_nll_before: float = Field(ge=0.0)
    val_nll_after: float = Field(ge=0.0)
    val_ece_width_raw: float = Field(ge=0.0, le=1.0)
    val_ece_width_before: float = Field(ge=0.0, le=1.0)
    val_ece_width_after: float = Field(ge=0.0, le=1.0)
    val_ece_mass_before: float = Field(ge=0.0, le=1.0)
    val_ece_mass_after: float = Field(ge=0.0, le=1.0)


class BinaryCalibrationFit(StrictModel):
    """Fitted binary calibrator ``sigmoid(z / T + b)`` for Modality 2 strings."""

    temperature: float = Field(gt=0.0)
    bias: float
    accepted: bool
    val_nll_before: float = Field(ge=0.0)
    val_nll_after: float = Field(ge=0.0)
    val_ece_width_before: float = Field(ge=0.0, le=1.0)
    val_ece_width_after: float = Field(ge=0.0, le=1.0)


def recover_unshifted_logits(
    logits: np.ndarray,
    *,
    log_prior: np.ndarray | list[float] | None = None,
    tau_la: float = 0.0,
    class_weights: np.ndarray | list[float] | None = None,
) -> np.ndarray:
    """Recover unshifted posterior log-odds from Logit-Adjusted or class-weighted training logits.

    Exact sign-verified equation (Spec §5.2, Red-Team C1):
        ``z_adj = z + tau_la * log(pi) - log(w)``

    Enforces ``w == 1`` whenever ``tau_la > 0`` so prior adjustment is never double-counted.

    Args:
        logits: Raw model logits of shape ``(N, K)``.
        log_prior: Training class log-priors ``log(pi)`` of shape ``(K,)`` (required if ``tau_la > 0``).
        tau_la: Logit-Adjustment temperature used during training (``>= 0``).
        class_weights: Per-class CE weights ``w`` of shape ``(K,)`` (must be all ones if ``tau_la > 0``).

    Returns:
        Unshifted logits ``z_adj`` of shape ``(N, K)`` in ``float64``.
    """
    z = np.asarray(logits, dtype=np.float64).copy()
    if z.ndim != 2:
        raise ValueError(f"logits must be 2D (N, K), got shape {z.shape}")
    k = z.shape[1]
    if tau_la < 0.0:
        raise ValueError(f"tau_la must be >= 0, got {tau_la}")

    w = None if class_weights is None else np.asarray(class_weights, dtype=np.float64)
    if w is not None:
        if w.shape != (k,) or not np.all(w > 0):
            raise ValueError(f"class_weights must have shape ({k},) and be strictly positive")

    if tau_la > 0.0:
        if w is not None and not np.allclose(w, 1.0, atol=1e-6):
            raise ValueError(
                "class_weights must be 1.0 whenever tau_la > 0 (do not combine LA-CE with weights)"
            )
        if log_prior is None:
            raise ValueError("log_prior is required when tau_la > 0")
        lp = np.asarray(log_prior, dtype=np.float64)
        if lp.shape != (k,):
            raise ValueError(f"log_prior must have shape ({k},), got {lp.shape}")
        z = z + float(tau_la) * lp[None, :]
    elif w is not None:
        z = z - np.log(w)[None, :]
    return z


def softmax(
    logits: np.ndarray, temperature: float = 1.0, bias: np.ndarray | list[float] | None = None
) -> np.ndarray:
    """Row-wise softmax of ``logits / T + b``."""
    z = np.asarray(logits, dtype=np.float64) / float(temperature)
    if bias is not None:
        z = z + np.asarray(bias, dtype=np.float64)[None, :]
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def nll_score(probs: np.ndarray, y: np.ndarray) -> float:
    """Mean negative log-likelihood on integer labels ``y`` (returns ``0.0`` on empty inputs)."""
    y_arr = np.asarray(y, dtype=np.int64)
    if y_arr.size == 0:
        return 0.0
    p = np.clip(probs[np.arange(len(y_arr)), y_arr], 1e-12, 1.0)
    return float(-np.log(p).mean())


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    """Single temperature minimising validation NLL (L-BFGS on log T, so T stays positive)."""
    lt = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    x = torch.from_numpy(np.asarray(logits, dtype=np.float64))
    t = torch.from_numpy(np.asarray(y, dtype=np.int64))
    opt = torch.optim.LBFGS([lt], lr=0.1, max_iter=200)

    def closure() -> torch.Tensor:
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(x / lt.exp(), t)
        loss.backward()
        return loss

    opt.step(closure)
    return float(lt.exp().item())


def fit_bias_temperature(
    logits: np.ndarray,
    y: np.ndarray,
    *,
    l2_bias: float = 1e-2,
) -> tuple[float, np.ndarray]:
    """Fit L2-regularised Bias-Corrected Temperature Scaling ``softmax(z / T + b)`` with ``sum(b) == 0``.

    Args:
        logits: Unshifted validation logits ``z_adj`` of shape ``(N, K)``.
        y: Known-class integer labels of shape ``(N,)``.
        l2_bias: L2 penalty weight ``lambda_b`` on centered bias ``||b||_2^2`` (default ``1e-2``).

    Returns:
        ``(T, b)`` with ``T > 0`` and ``b.sum() == 0``.
    """
    x = torch.from_numpy(np.asarray(logits, dtype=np.float64))
    t = torch.from_numpy(np.asarray(y, dtype=np.int64))
    k = x.shape[1]
    lt = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    b_raw = torch.zeros(k, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([lt, b_raw], lr=0.2, max_iter=300, line_search_fn="strong_wolfe")

    def closure() -> torch.Tensor:
        opt.zero_grad()
        b = b_raw - b_raw.mean()
        scaled = x / lt.exp().clamp(min=1e-3, max=100.0) + b
        loss = torch.nn.functional.cross_entropy(scaled, t) + float(l2_bias) * (b * b).sum()
        loss.backward()
        return loss

    opt.step(closure)
    temp = float(lt.exp().clamp(min=1e-3, max=100.0).item())
    b_np = (b_raw - b_raw.mean()).detach().cpu().numpy().astype(np.float64)
    b_np -= b_np.mean()
    return temp, b_np


def _cluster_folds(clusters: np.ndarray | None, n: int, k_folds: int) -> list[np.ndarray]:
    """Deterministic balanced assignment of clusters into ``k_folds`` validation folds."""
    if clusters is None:
        return [np.arange(f, n, k_folds) for f in range(k_folds)]
    uniq, inv = np.unique(clusters, return_inverse=True)
    if len(uniq) < k_folds:
        return [np.arange(f, n, k_folds) for f in range(k_folds)]
    # Sort clusters by size descending, then name for deterministic greedy load-balancing across folds.
    counts = np.bincount(inv)
    order = sorted(range(len(uniq)), key=lambda idx: (-int(counts[idx]), str(uniq[idx])))
    fold_sizes = [0] * k_folds
    cluster_to_fold = np.zeros(len(uniq), dtype=np.int64)
    for c_idx in order:
        f = int(np.argmin(fold_sizes))
        cluster_to_fold[c_idx] = f
        fold_sizes[f] += int(counts[c_idx])
    fold_id = cluster_to_fold[inv]
    return [np.flatnonzero(fold_id == f) for f in range(k_folds)]


def fit_validated_calibrator(
    logits: np.ndarray,
    y: np.ndarray,
    *,
    clusters: np.ndarray | None = None,
    log_prior: np.ndarray | list[float] | None = None,
    tau_la: float = 0.0,
    class_weights: np.ndarray | list[float] | None = None,
    l2_bias: float = 1e-2,
    cv_folds: int = 5,
    ece_bins: int = 15,
    max_ece_regression: float = 0.002,
) -> CalibrationFit:
    """Apply sign-verified prior-shift recovery, fit Bias+Temp scaling, and enforce 5-fold cluster-CV gate.

    Evaluates out-of-fold 5-fold cluster-CV val NLL and val ECE (equal-width & equal-mass). Rejects any
    calibrator whose CV-val ECE regresses by > ``max_ece_regression`` or whose CV-val NLL increases,
    falling back from ``bias_temperature`` -> ``temperature_only`` -> ``prior_only_identity`` (T=1, b=0).
    """
    z_raw = np.asarray(logits, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.int64)
    k = z_raw.shape[1]
    z_adj = recover_unshifted_logits(z_raw, log_prior=log_prior, tau_la=tau_la, class_weights=class_weights)

    p_raw = softmax(z_raw, 1.0)
    nll_raw = nll_score(p_raw, y_arr)
    ece_w_raw, _ = ece_table(p_raw.max(1), p_raw.argmax(1) == y_arr, ece_bins, "width")

    p_before = softmax(z_adj, 1.0)
    nll_before = nll_score(p_before, y_arr)
    ece_w_before, _ = ece_table(p_before.max(1), p_before.argmax(1) == y_arr, ece_bins, "width")
    ece_m_before, _ = ece_table(p_before.max(1), p_before.argmax(1) == y_arr, ece_bins, "mass")

    folds = _cluster_folds(clusters, len(y_arr), cv_folds)
    oof_bt = np.zeros_like(p_before)
    oof_t = np.zeros_like(p_before)
    for val_idx in folds:
        if len(val_idx) == 0:
            continue
        mask = np.ones(len(y_arr), dtype=bool)
        mask[val_idx] = False
        tr_idx = np.flatnonzero(mask)
        t_bt, b_bt = fit_bias_temperature(z_adj[tr_idx], y_arr[tr_idx], l2_bias=l2_bias)
        oof_bt[val_idx] = softmax(z_adj[val_idx], t_bt, b_bt)
        t_only = fit_temperature(z_adj[tr_idx], y_arr[tr_idx])
        oof_t[val_idx] = softmax(z_adj[val_idx], t_only)

    def _eval_oof(probs: np.ndarray) -> tuple[float, float, float]:
        nll = nll_score(probs, y_arr)
        ew, _ = ece_table(probs.max(1), probs.argmax(1) == y_arr, ece_bins, "width")
        em, _ = ece_table(probs.max(1), probs.argmax(1) == y_arr, ece_bins, "mass")
        return nll, ew, em

    nll_bt, ew_bt, em_bt = _eval_oof(oof_bt)
    nll_t, ew_t, em_t = _eval_oof(oof_t)

    bt_ok = (nll_bt <= nll_before + 1e-12) and (ew_bt <= ece_w_before + max_ece_regression)
    t_ok = (nll_t <= nll_before + 1e-12) and (ew_t <= ece_w_before + max_ece_regression)

    method: Literal["bias_temperature", "temperature_only", "prior_only_identity"]
    if bt_ok and (not t_ok or nll_bt <= nll_t + 1e-6):
        temp, bias = fit_bias_temperature(z_adj, y_arr, l2_bias=l2_bias)
        method = "bias_temperature"
        accepted = True
        nll_after, ew_after, em_after = nll_bt, ew_bt, em_bt
    elif t_ok:
        temp = fit_temperature(z_adj, y_arr)
        bias = np.zeros(k, dtype=np.float64)
        method = "temperature_only"
        accepted = True
        nll_after, ew_after, em_after = nll_t, ew_t, em_t
    else:
        temp = 1.0
        bias = np.zeros(k, dtype=np.float64)
        method = "prior_only_identity"
        accepted = False
        nll_after, ew_after, em_after = nll_before, ece_w_before, ece_m_before
        logger.bind(
            nll_before=round(nll_before, 5),
            nll_bt=round(nll_bt, 5),
            ece_before=round(ece_w_before, 5),
            ece_bt=round(ew_bt, 5),
        ).warning("CV calibration gate rejected post-hoc scaling; retaining prior-adjusted identity")

    fit = CalibrationFit(
        method=method,
        accepted=accepted,
        temperature=float(temp),
        bias=[float(x) for x in bias],
        tau_la=float(tau_la),
        log_prior=None if log_prior is None else [float(x) for x in log_prior],
        class_weights=None if class_weights is None else [float(x) for x in class_weights],
        cv_folds=cv_folds,
        val_nll_raw=float(nll_raw),
        val_nll_before=float(nll_before),
        val_nll_after=float(nll_after),
        val_ece_width_raw=float(ece_w_raw),
        val_ece_width_before=float(ece_w_before),
        val_ece_width_after=float(ew_after),
        val_ece_mass_before=float(ece_m_before),
        val_ece_mass_after=float(em_after),
    )
    logger.bind(
        method=fit.method,
        accepted=fit.accepted,
        T=round(fit.temperature, 4),
        val_ece_before=round(fit.val_ece_width_before, 4),
        val_ece_after=round(fit.val_ece_width_after, 4),
        val_nll_before=round(fit.val_nll_before, 4),
        val_nll_after=round(fit.val_nll_after, 4),
    ).info("multi-class calibrator fitted with cluster-CV gate")
    return fit


def apply_calibration(logits: np.ndarray, fit: CalibrationFit) -> np.ndarray:
    """Apply prior-shift recovery + fitted ``(T, b)`` to raw model logits -> calibrated probabilities."""
    z_adj = recover_unshifted_logits(
        logits,
        log_prior=fit.log_prior,
        tau_la=fit.tau_la,
        class_weights=fit.class_weights,
    )
    return softmax(z_adj, fit.temperature, fit.bias)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def fit_binary_calibration(
    logits: np.ndarray,
    y: np.ndarray,
    *,
    l2_bias: float = 1e-2,
    ece_bins: int = 15,
    max_ece_regression: float = 0.002,
) -> BinaryCalibrationFit:
    """Fit scalar ``(T_text, b_text)`` for binary string logits ``sigmoid(z / T + b)`` on ``strings val``."""
    z = np.asarray(logits, dtype=np.float64).reshape(-1)
    y_arr = np.asarray(y, dtype=np.float64).reshape(-1)
    x = torch.from_numpy(z)
    t = torch.from_numpy(y_arr)
    lt = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    b = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([lt, b], lr=0.2, max_iter=200, line_search_fn="strong_wolfe")

    def closure() -> torch.Tensor:
        opt.zero_grad()
        scaled = x / lt.exp().clamp(min=1e-3, max=100.0) + b
        loss = (
            torch.nn.functional.binary_cross_entropy_with_logits(scaled, t) + float(l2_bias) * (b * b).sum()
        )
        loss.backward()
        return loss

    opt.step(closure)
    temp = float(lt.exp().clamp(min=1e-3, max=100.0).item())
    bias = float(b.item())

    p_before = _sigmoid(z)
    p_after = _sigmoid(z / temp + bias)
    nll_before = float(
        -(
            y_arr * np.log(np.clip(p_before, 1e-12, 1.0))
            + (1 - y_arr) * np.log(np.clip(1 - p_before, 1e-12, 1.0))
        ).mean()
    )
    nll_after = float(
        -(
            y_arr * np.log(np.clip(p_after, 1e-12, 1.0))
            + (1 - y_arr) * np.log(np.clip(1 - p_after, 1e-12, 1.0))
        ).mean()
    )
    conf_b = np.maximum(p_before, 1.0 - p_before)
    corr_b = (p_before >= 0.5) == (y_arr >= 0.5)
    conf_a = np.maximum(p_after, 1.0 - p_after)
    corr_a = (p_after >= 0.5) == (y_arr >= 0.5)
    ece_b, _ = ece_table(conf_b, corr_b, ece_bins, "width")
    ece_a, _ = ece_table(conf_a, corr_a, ece_bins, "width")
    accepted = (nll_after <= nll_before + 1e-12) and (ece_a <= ece_b + max_ece_regression)
    if not accepted:
        temp, bias, nll_after, ece_a = 1.0, 0.0, nll_before, ece_b
    return BinaryCalibrationFit(
        temperature=temp,
        bias=bias,
        accepted=accepted,
        val_nll_before=nll_before,
        val_nll_after=nll_after,
        val_ece_width_before=ece_b,
        val_ece_width_after=ece_a,
    )


def apply_binary_calibration(logits: np.ndarray, fit: BinaryCalibrationFit) -> np.ndarray:
    """Return calibrated binary probabilities ``sigmoid(z / T + b)``."""
    return _sigmoid(np.asarray(logits, dtype=np.float64) / fit.temperature + fit.bias)


def prior_adjust_binary_prob(q_text: np.ndarray | float, pi_str: float, pi_win: float) -> np.ndarray:
    """Adjust binary text probability from strings-val prior ``pi_str`` to window attack prior ``pi_win`` (Spec §3.3)."""
    if not (np.isfinite(pi_str) and np.isfinite(pi_win)):
        raise ValueError("pi_str and pi_win must be finite")
    pi_s = float(np.clip(pi_str, 1e-7, 1.0 - 1e-7))
    pi_w = float(np.clip(pi_win, 1e-7, 1.0 - 1e-7))
    q = np.clip(np.asarray(q_text, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    logit = np.log(q / (1.0 - q))
    shift = np.log((pi_w * (1.0 - pi_s)) / ((1.0 - pi_w) * pi_s))
    return _sigmoid(logit + shift)


def ece_table(
    conf: np.ndarray, correct: np.ndarray, bins: int, scheme: str = "width"
) -> tuple[float, pl.DataFrame]:
    """Expected calibration error of top-label confidence, with the per-bin table it is computed from.

    Args:
        conf: Top-label confidence per item.
        correct: Whether the top label was right.
        bins: Number of bins.
        scheme: ``width`` (equal-width bins on [0,1]) or ``mass`` (equal-count bins).
    """
    conf = np.asarray(conf, dtype=np.float64)
    correct = np.asarray(correct, dtype=np.float64)
    schema = {
        "bin": pl.Int32,
        "lo": pl.Float64,
        "hi": pl.Float64,
        "count": pl.Int64,
        "confidence": pl.Float64,
        "accuracy": pl.Float64,
    }
    if conf.size == 0:
        edges = np.linspace(0.0, 1.0, bins + 1) if scheme == "width" else np.array([0.0, 1.0])
        rows = [
            (b, float(edges[b]), float(edges[b + 1]), 0, float("nan"), float("nan"))
            for b in range(len(edges) - 1)
        ]
        return 0.0, pl.DataFrame(rows, schema=schema, orient="row")
    if scheme == "width":
        edges = np.linspace(0.0, 1.0, bins + 1)
    else:
        edges = np.unique(np.quantile(conf, np.linspace(0, 1, bins + 1)))
        if len(edges) < 2:
            edges = np.array([0.0, 1.0])
        else:
            edges[0], edges[-1] = 0.0, 1.0
    idx = np.clip(np.searchsorted(edges, conf, side="right") - 1, 0, len(edges) - 2)
    rows, ece = [], 0.0
    for b in range(len(edges) - 1):
        m = idx == b
        n = int(m.sum())
        c = float(conf[m].mean()) if n else float("nan")
        a = float(correct[m].mean()) if n else float("nan")
        if n:
            ece += n / len(conf) * abs(a - c)
        rows.append((b, float(edges[b]), float(edges[b + 1]), n, c, a))
    table = pl.DataFrame(rows, schema=schema, orient="row")
    return float(ece), table


def brier_score_multiclass(probs: np.ndarray, y: np.ndarray) -> float:
    """Multiclass Brier score ``mean_i sum_k (p_{ik} - 1[y_i == k])^2`` (0.0 on empty inputs)."""
    y_arr = np.asarray(y, dtype=np.int64)
    if y_arr.size == 0:
        return 0.0
    p = np.asarray(probs, dtype=np.float64)
    oh = np.zeros_like(p)
    oh[np.arange(len(y_arr)), y_arr] = 1.0
    return float(np.mean(np.sum((p - oh) ** 2, axis=1)))


def brier_score_binary(probs: np.ndarray, y: np.ndarray) -> float:
    """Binary Brier score ``mean_i (p_i - y_i)^2`` (0.0 on empty inputs)."""
    y_arr = np.asarray(y, dtype=np.float64).reshape(-1)
    if y_arr.size == 0:
        return 0.0
    p = np.asarray(probs, dtype=np.float64).reshape(-1)
    return float(np.mean((p - y_arr) ** 2))


def sweep_ece(conf: np.ndarray, correct: np.ndarray, max_bins: int = 50) -> tuple[float, int]:
    """Monotonic-sweep equal-mass ECE (Roelofs et al., AISTATS 2022).

    Sweeps equal-mass bin counts ``b = 1..max_bins`` and selects the largest ``b`` for which empirical
    bin accuracies remain monotonically non-decreasing with bin confidence, reducing binning bias when
    confidences concentrate near 1.0.
    """
    c = np.asarray(conf, dtype=np.float64).reshape(-1)
    y = np.asarray(correct, dtype=np.float64).reshape(-1)
    n = len(c)
    if n == 0:
        return 0.0, 1
    order = np.argsort(c, kind="mergesort")
    c_s = c[order]
    y_s = y[order]

    best_b = 1
    best_ece = float(abs(y_s.mean() - c_s.mean()))
    upper = min(int(max_bins), n)
    for b in range(2, upper + 1):
        chunks_c = np.array_split(c_s, b)
        chunks_y = np.array_split(y_s, b)
        accs = [float(ch.mean()) for ch in chunks_y if len(ch) > 0]
        confs = [float(ch.mean()) for ch in chunks_c if len(ch) > 0]
        if all(accs[i] <= accs[i + 1] + 1e-12 for i in range(len(accs) - 1)):
            ece_b = sum((len(ch) / n) * abs(a - cf) for ch, a, cf in zip(chunks_c, accs, confs, strict=True))
            best_b = b
            best_ece = float(ece_b)
        else:
            break
    return best_ece, best_b


def classwise_ece(
    probs: np.ndarray,
    y: np.ndarray,
    *,
    bins: int = 15,
    scheme: str = "width",
) -> tuple[float, dict[int, float]]:
    """Class-wise ECE (Kull et al. 2019): mean over classes ``k`` of one-vs-rest ECE on ``p[:, k]``."""
    p = np.asarray(probs, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.int64)
    if p.ndim != 2 or len(y_arr) == 0:
        return 0.0, {}
    per_cls: dict[int, float] = {}
    for k in range(p.shape[1]):
        ece_k, _ = ece_table(p[:, k], (y_arr == k).astype(np.float64), bins, scheme)
        per_cls[k] = float(ece_k)
    return float(np.mean(list(per_cls.values()))), per_cls


def reliability_diagram(tables: dict[str, pl.DataFrame], path: Path, title: str) -> None:
    """Accuracy vs confidence per bin for each labelled table, bar width = bin, with per-bin counts annotated."""
    fig, axes = plt.subplots(1, len(tables), figsize=(4.0 * len(tables), 2.6), squeeze=False)
    for ax, (name, t) in zip(axes[0], tables.items(), strict=True):
        t = t.filter(pl.col("count") > 0)
        ax.bar(
            t["lo"],
            t["accuracy"],
            width=t["hi"] - t["lo"],
            align="edge",
            alpha=0.75,
            edgecolor="black",
            label="accuracy",
        )
        ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfect calibration")
        # Gap bars (Guo et al. 2017): red above a bar = over-confident in that bin, red inside it = under-confident.
        ax.bar(
            t["lo"],
            t["confidence"] - t["accuracy"],
            bottom=t["accuracy"],
            width=t["hi"] - t["lo"],
            align="edge",
            color="tab:red",
            alpha=0.35,
            edgecolor="tab:red",
            hatch="//",
            label="gap to bin mean confidence",
        )
        for lo, hi, acc, n in t.select("lo", "hi", "accuracy", "count").iter_rows():
            ax.text((lo + hi) / 2, min(acc + 0.03, 1.02), str(n), ha="center", fontsize=5.5)
        ax.set(xlim=(0, 1), ylim=(0, 1.08), xlabel="confidence (top label)", ylabel="accuracy", title=name)
    fig.legend(*axes[0][0].get_legend_handles_labels(), loc="lower center", ncol=3, fontsize=7)
    fig.suptitle(title, fontsize=9)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def reliability_diagram_all_views(
    views: list[tuple[str, dict[str, tuple[float, pl.DataFrame]]]],
    path: Path,
    title: str,
) -> None:
    """2x2 reliability diagram across all 4 TriLens views (Conn, Image, Text, Fusion) with per-bin counts."""
    n = len(views)
    if n == 0:
        return
    ncols = 2 if n > 1 else 1
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.8 * ncols, 3.6 * nrows), squeeze=False)
    styles = [
        ("Raw", "#d62728", "o", ":"),
        ("Prior-only", "#ff7f0e", "^", "--"),
        ("Prior+Bias/T", "#1f77b4", "s", "-"),
    ]
    for idx, (view_title, stages) in enumerate(views):
        ax = axes[idx // ncols][idx % ncols]
        ax.plot([0, 1], [0, 1], "k--", lw=1.0, alpha=0.6, label="Perfect")
        after_tbl: pl.DataFrame | None = None
        for stage_key, color, marker, ls in styles:
            if stage_key not in stages:
                continue
            ece_val, tbl = stages[stage_key]
            nonempty = tbl.filter(pl.col("count") > 0)
            if nonempty.height > 0:
                ax.plot(
                    nonempty["confidence"].to_list(),
                    nonempty["accuracy"].to_list(),
                    marker=marker,
                    ms=4.0,
                    lw=1.6,
                    ls=ls,
                    color=color,
                    label=f"{stage_key} (ECE={ece_val:.4f})",
                    zorder=4,
                )
            if stage_key == "Prior+Bias/T":
                after_tbl = nonempty
        if after_tbl is not None and after_tbl.height > 0:
            ax2 = ax.twinx()
            ax2.spines["top"].set_visible(False)
            ax2.grid(False)
            centers = [0.5 * (float(lo) + float(hi)) for lo, hi in after_tbl.select("lo", "hi").iter_rows()]
            counts = [int(c) for c in after_tbl["count"].to_list()]
            ax2.bar(centers, counts, width=0.055, color="#90caf9", alpha=0.40, label="Bin n (log)", zorder=1)
            ax2.set_yscale("log")
            ax2.set_ylim(0.8, max(counts) * 5.0)
            ax2.set_ylabel("Bin n (log)", color="#1976d2", fontsize=8.5)
            ax2.tick_params(axis="y", labelcolor="#1976d2", labelsize=8)
            ax.set_zorder(ax2.get_zorder() + 1)
            ax.patch.set_visible(False)
        ax.set(xlim=(0.0, 1.03), ylim=(0.0, 1.05), xlabel="Predicted confidence", ylabel="Empirical accuracy")
        ax.set_title(view_title, fontsize=9.5, fontweight="bold")
        ax.tick_params(labelsize=8.5)
        ax.grid(alpha=0.25)
        ax.spines["top"].set_visible(False)
        ax.legend(loc="upper left", fontsize=7.5, frameon=True)
    for idx in range(n, nrows * ncols):
        axes[idx // ncols][idx % ncols].axis("off")
    fig.suptitle(title, fontsize=10.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)
