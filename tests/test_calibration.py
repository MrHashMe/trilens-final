"""Unit tests for sign-verified prior-shift recovery, Bias+Temp calibration, and 5-fold cluster-CV gate."""

import numpy as np
import pytest
import torch

from trilens.evaluation.calibration import (
    apply_binary_calibration,
    apply_calibration,
    ece_table,
    fit_bias_temperature,
    fit_binary_calibration,
    fit_validated_calibrator,
    prior_adjust_binary_prob,
    recover_unshifted_logits,
    softmax,
)


def _synthetic_imbalanced_dataset(
    n: int = 25_000, seed: int = 42
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate a 3-class Gaussian mixture with 50:1 class imbalance and exact Bayes posterior log-odds.

    Class priors pi = [50/52, 1/52, 1/52] (~50:1 imbalance). Equal spherical covariance I means the exact
    Bayes log-posterior is linear in x: log P(y=k | x) = mu_k^T x - 0.5 ||mu_k||^2 + log(pi_k) + C(x).
    """
    rng = np.random.default_rng(seed)
    pi = np.array([50.0, 1.0, 1.0], dtype=np.float64)
    pi /= pi.sum()
    means = np.array([[0.0, 0.0], [1.4, 0.0], [0.0, 1.4]], dtype=np.float64)
    y = rng.choice(len(pi), size=n, p=pi)
    x = rng.normal(size=(n, 2)) + means[y]
    true_log_post = x @ means.T - 0.5 * np.sum(means**2, axis=1)[None, :] + np.log(pi)[None, :]
    return x, y, pi, true_log_post


def _train_linear_head(
    x: np.ndarray,
    y: np.ndarray,
    *,
    log_prior: np.ndarray,
    tau_la: float,
    class_weights: np.ndarray | None,
) -> np.ndarray:
    """Fit a convex linear classifier with L-BFGS to the exact Bayes-optimal solution under LA-CE or weighted CE."""
    xt = torch.from_numpy(x.astype(np.float64))
    yt = torch.from_numpy(y.astype(np.int64))
    lp = torch.from_numpy(log_prior.astype(np.float64))
    wt = None if class_weights is None else torch.from_numpy(class_weights.astype(np.float64))

    w = torch.zeros((x.shape[1], len(log_prior)), dtype=torch.float64, requires_grad=True)
    b = torch.zeros(len(log_prior), dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], lr=0.5, max_iter=300, line_search_fn="strong_wolfe")

    def closure() -> torch.Tensor:
        opt.zero_grad()
        logits = xt @ w + b
        if tau_la > 0.0:
            loss = torch.nn.functional.cross_entropy(logits + tau_la * lp, yt)
        else:
            loss = torch.nn.functional.cross_entropy(logits, yt, weight=wt)
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        return (xt @ w + b).numpy()


def test_bayes_optimal_prior_shift_recovery_la_ce_and_weighted_ce():
    """Mandatory sign-verification test (Spec §5.2, Red-Team C1): ECE < 0.02 under both LA-CE and weighted CE."""
    x, y, pi, true_log_post = _synthetic_imbalanced_dataset(n=25_000, seed=7)
    log_prior = np.log(pi)
    true_probs = softmax(true_log_post, 1.0)

    # (a) Trained with Logit-Adjusted CE (tau_la = 1.0, w = 1)
    logits_la = _train_linear_head(x, y, log_prior=log_prior, tau_la=1.0, class_weights=None)
    p_la_raw = softmax(logits_la, 1.0)
    ece_la_raw, _ = ece_table(p_la_raw.max(1), p_la_raw.argmax(1) == y, 15, "width")
    assert ece_la_raw > 0.05  # raw LA logits are strongly prior-shifted

    z_la_adj = recover_unshifted_logits(logits_la, log_prior=log_prior, tau_la=1.0, class_weights=np.ones(3))
    p_la_adj = softmax(z_la_adj, 1.0)
    ece_la_w, _ = ece_table(p_la_adj.max(1), p_la_adj.argmax(1) == y, 15, "width")
    ece_la_m, _ = ece_table(p_la_adj.max(1), p_la_adj.argmax(1) == y, 15, "mass")
    assert ece_la_w < 0.02 and ece_la_m < 0.02
    assert np.abs(p_la_adj - true_probs).mean() < 0.01

    # Guard against Red-Team C1 sign inversion: subtracting tau_la * log(pi) doubles bias instead of cancelling it.
    p_la_wrong_sign = softmax(logits_la - log_prior[None, :], 1.0)
    ece_wrong, _ = ece_table(p_la_wrong_sign.max(1), p_la_wrong_sign.argmax(1) == y, 15, "width")
    assert ece_wrong > 0.30

    # (b) Trained with inverse-frequency weighted CE (tau_la = 0.0, w_k = N / (K * c_k))
    counts = np.bincount(y, minlength=3).astype(np.float64)
    inv_w = len(y) / (3.0 * counts)
    logits_w = _train_linear_head(x, y, log_prior=log_prior, tau_la=0.0, class_weights=inv_w)
    p_w_raw = softmax(logits_w, 1.0)
    ece_w_raw, _ = ece_table(p_w_raw.max(1), p_w_raw.argmax(1) == y, 15, "width")
    assert ece_w_raw > 0.05  # raw weighted logits depress P(majority)

    z_w_adj = recover_unshifted_logits(logits_w, tau_la=0.0, class_weights=inv_w)
    p_w_adj = softmax(z_w_adj, 1.0)
    ece_w_w, _ = ece_table(p_w_adj.max(1), p_w_adj.argmax(1) == y, 15, "width")
    ece_w_m, _ = ece_table(p_w_adj.max(1), p_w_adj.argmax(1) == y, 15, "mass")
    assert ece_w_w < 0.02 and ece_w_m < 0.02
    assert np.abs(p_w_adj - true_probs).mean() < 0.01


def test_recover_unshifted_logits_rejects_mixed_tau_la_and_nonunit_weights():
    logits = np.zeros((10, 3), dtype=np.float64)
    lp = np.log(np.array([0.8, 0.1, 0.1]))
    with pytest.raises(ValueError, match="class_weights must be 1.0"):
        recover_unshifted_logits(logits, log_prior=lp, tau_la=1.0, class_weights=np.array([1.0, 5.0, 5.0]))
    with pytest.raises(ValueError, match="log_prior is required"):
        recover_unshifted_logits(logits, log_prior=None, tau_la=0.5)


def test_bias_temperature_scaling_and_cv_gate():
    rng = np.random.default_rng(19)
    n = 4000
    true_logits = rng.normal(scale=2.0, size=(n, 4))
    y = np.array([rng.choice(4, p=p) for p in softmax(true_logits, 1.0)], dtype=np.int64)
    # Over-confident and class-biased logits
    distorted = true_logits * 2.2 + np.array([-0.8, 0.4, 0.2, 0.2])[None, :]
    clusters = np.array([f"h{i % 40}|0" for i in range(n)])

    t_fit, b_fit = fit_bias_temperature(distorted, y, l2_bias=1e-2)
    assert t_fit == pytest.approx(2.2, rel=0.15)
    assert abs(float(b_fit.sum())) < 1e-8

    fit = fit_validated_calibrator(distorted, y, clusters=clusters, l2_bias=1e-2, cv_folds=5, ece_bins=15)
    assert fit.accepted is True
    assert fit.method == "bias_temperature"
    assert fit.val_nll_after < fit.val_nll_before
    assert fit.val_ece_width_after < fit.val_ece_width_before
    probs = apply_calibration(distorted, fit)
    ece_after, _ = ece_table(probs.max(1), probs.argmax(1) == y, 15, "width")
    assert ece_after < 0.025


def test_cv_gate_rejects_regressing_calibrator_on_already_perfect_logits():
    rng = np.random.default_rng(101)
    n = 200
    logits = rng.normal(scale=1.5, size=(n, 3))
    y = np.array([rng.choice(3, p=p) for p in softmax(logits, 1.0)], dtype=np.int64)
    clusters = np.array([f"h{i % 20}|0" for i in range(n)])
    # On small perfectly-calibrated data, overfitting T/b raises CV-val NLL -> gate must reject or stay safe
    fit = fit_validated_calibrator(
        logits, y, clusters=clusters, l2_bias=1e-2, cv_folds=5, max_ece_regression=0.002
    )
    assert fit.val_nll_after <= fit.val_nll_before + 1e-12
    assert fit.val_ece_width_after <= fit.val_ece_width_before + 0.002


def test_binary_calibration_and_prior_adjustment():
    rng = np.random.default_rng(7)
    n = 3000
    z_true = rng.normal(scale=2.0, size=n)
    p_true = 1.0 / (1.0 + np.exp(-z_true))
    y = (rng.random(n) < p_true).astype(np.int64)
    z_distorted = z_true * 2.5 - 0.6
    bfit = fit_binary_calibration(z_distorted, y)
    assert bfit.accepted is True
    assert bfit.val_nll_after < bfit.val_nll_before
    p_cal = apply_binary_calibration(z_distorted, bfit)
    ece, _ = ece_table(np.maximum(p_cal, 1.0 - p_cal), (p_cal >= 0.5) == (y == 1), 15, "width")
    assert ece < 0.03

    # Prior adjustment moves a 0.5 string-val probability (pi_str=0.41) down when window attack prior is 0.15
    q_adj = float(prior_adjust_binary_prob(0.5, pi_str=0.41, pi_win=0.15))
    assert 0.15 < q_adj < 0.30


def test_calibration_boundary_inputs_r4_m2():
    """R4-M2: boundary priors (0.0/1.0) never divide by zero, and empty arrays return clean finite outputs."""
    from trilens.evaluation.calibration import nll_score

    for pi_str, pi_win in ((0.0, 0.5), (1.0, 0.5), (0.5, 0.0), (0.5, 1.0), (0.0, 1.0)):
        out = prior_adjust_binary_prob(np.array([0.0, 0.5, 1.0]), pi_str=pi_str, pi_win=pi_win)
        assert np.all(np.isfinite(out))
        assert np.all((out >= 0.0) & (out <= 1.0))
    with pytest.raises(ValueError, match="finite"):
        prior_adjust_binary_prob(0.5, pi_str=float("nan"), pi_win=0.2)

    assert nll_score(np.zeros((0, 3), dtype=np.float64), np.zeros((0,), dtype=np.int64)) == 0.0

    for scheme in ("width", "mass"):
        ece, tbl = ece_table(np.array([], dtype=np.float64), np.array([], dtype=np.float64), 15, scheme)
        assert ece == 0.0
        assert tbl.height >= 1
        assert int(tbl["count"].sum()) == 0


def test_calibrated_hgb_recovers_balanced_prior_shift_and_all_views_plot(tmp_path):
    """v1.1.0 T1-2/T1-5: Calibrated HGB fixes class_weight='balanced' skew & 4-view reliability diagram renders."""
    from trilens.evaluation import baselines as bl
    from trilens.evaluation.calibration import reliability_diagram_all_views

    x, y, _, _ = _synthetic_imbalanced_dataset(n=4000, seed=11)
    x_tr, y_tr = x[:2500], y[:2500]
    x_va, y_va = x[2500:3250], y[2500:3250]
    x_te, y_te = x[3250:], y[3250:]

    model = bl.fit_hgb(x_tr, y_tr, seed=7)
    p_raw = bl.proba_full(model, x_te, 3)
    cal = bl.calibrate_hgb(model, x_va, y_va, y_tr, 3, cv_folds=5, ece_bins=15)
    p_cal = bl.calibrated_hgb_proba(model, x_te, 3, cal)

    ece_raw, tw_raw = ece_table(p_raw.max(1), p_raw.argmax(1) == y_te, 15, "width")
    ece_cal, tw_cal = ece_table(p_cal.max(1), p_cal.argmax(1) == y_te, 15, "width")
    assert ece_cal < ece_raw and ece_cal < 0.08
    assert float((p_cal.argmax(1) == y_te).mean()) > float((p_raw.argmax(1) == y_te).mean())

    out_png = tmp_path / "reliability_all_views.png"
    views = [
        ("Conn", {"Raw": (ece_raw, tw_raw), "Prior+Bias/T": (ece_cal, tw_cal)}),
        ("Image", {"Raw": (ece_raw, tw_raw), "Prior+Bias/T": (ece_cal, tw_cal)}),
        ("Text", {"Raw": (ece_raw, tw_raw), "Prior+Bias/T": (ece_cal, tw_cal)}),
        ("Fusion", {"Raw": (ece_raw, tw_raw), "Prior+Bias/T": (ece_cal, tw_cal)}),
    ]
    reliability_diagram_all_views(views, out_png, "Synthetic 4-view calibration test")
    assert out_png.is_file() and out_png.stat().st_size > 2000


def test_h6_brier_sweep_ece_and_classwise_ece():
    """H6 deeper calibration metrics: Brier, Roelofs sweep-ECE, and Kull class-wise ECE."""
    from trilens.evaluation.calibration import (
        brier_score_binary,
        brier_score_multiclass,
        classwise_ece,
        sweep_ece,
    )

    # Empty inputs return safe zeros
    assert brier_score_multiclass(np.zeros((0, 3)), np.zeros((0,), dtype=np.int64)) == 0.0
    assert brier_score_binary(np.zeros((0,)), np.zeros((0,))) == 0.0
    assert sweep_ece(np.array([]), np.array([])) == (0.0, 1)
    assert classwise_ece(np.zeros((0, 3)), np.zeros((0,), dtype=np.int64)) == (0.0, {})

    # Perfect predictions give zero Brier; worst binary predictions give 1.0
    p_perf = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    y_perf = np.array([0, 1, 2])
    assert brier_score_multiclass(p_perf, y_perf) == pytest.approx(0.0)
    assert brier_score_binary(np.array([1.0, 0.0]), np.array([0.0, 1.0])) == pytest.approx(1.0)
    assert brier_score_binary(np.array([0.5, 0.5]), np.array([1.0, 0.0])) == pytest.approx(0.25)

    # Well-calibrated synthetic probabilities have low sweep-ECE and low class-wise ECE
    rng = np.random.default_rng(42)
    n = 12_000
    logits = rng.normal(scale=1.8, size=(n, 3))
    probs = softmax(logits, 1.0)
    y = np.array([rng.choice(3, p=row) for row in probs], dtype=np.int64)
    sw_val, n_bins = sweep_ece(probs.max(1), (probs.argmax(1) == y).astype(np.float64), max_bins=30)
    assert n_bins >= 2 and sw_val < 0.02

    cw_val, per_cls = classwise_ece(probs, y, bins=15, scheme="width")
    assert set(per_cls.keys()) == {0, 1, 2}
    assert cw_val < 0.02

    # Distorted overconfident probabilities inflate both Brier and class-wise ECE
    probs_over = softmax(logits * 3.0, 1.0)
    cw_over, _ = classwise_ece(probs_over, y, bins=15, scheme="width")
    assert brier_score_multiclass(probs_over, y) > brier_score_multiclass(probs, y)
    assert cw_over > cw_val + 0.02
