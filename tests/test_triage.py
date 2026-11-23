import numpy as np
import pytest

from trilens.data.dataset import UNKNOWN
from trilens.data.windows import CONTEXT, event_feature_names
from trilens.models.fusion import DecoupledFusionModule
from trilens.models.image import TrafficImageCNN
from trilens.models.tier1 import Tier1MLP
from trilens.pipeline import stages
from trilens.pipeline.triage import (
    COST_SCENARIOS,
    NO_FAMILY,
    OFF,
    apply_calibrated_logits,
    decide,
    dissenting_view_for_window,
    optimize_thresholds_lofo,
    prior_adjust_binary_prob,
    rule_family_hint,
    text_disagreement,
    traffic_disagreement,
    window_costs,
)


def _p(*rows):
    return np.array(rows, dtype=float)


def test_hard_abstention_override_fixes_ransomware_loophole():
    """OOD distance and pre-fusion view disagreement MUST override high P_fused(normal) >= theta."""
    probs = _p([0.95, 0.03, 0.02], [0.95, 0.03, 0.02], [0.95, 0.03, 0.02], [0.95, 0.03, 0.02])
    s = np.array([np.nan, np.nan, 0.99, np.nan])
    ood = np.array([0.85, 0.10, 0.10, 0.10])
    d_tr = np.array([0.05, 0.70, 0.05, 0.05])
    d_tx = np.array([np.nan, np.nan, 0.65, np.nan])
    q_tx_adj = np.array([np.nan, np.nan, 0.92, np.nan])
    q_tr = np.array([0.05, 0.05, 0.05, 0.05])
    v, r, f = decide(
        probs, s, [[], [], [], []], theta=0.5, tau_m=0.7, tau_s=OFF,
        ood_distance=ood, lambda_ood=0.5,
        d_traffic=d_tr, delta_traffic=0.5,
        d_text=d_tx, delta_text=0.5, q_text_adj=q_tx_adj, q_traffic=q_tr,
    )
    assert list(v) == ["anomalous", "anomalous", "anomalous", "normal"]
    assert list(r) == ["ood_knn", "views_disagree", "views_disagree", "normal_above_theta"]
    assert list(f) == [NO_FAMILY, NO_FAMILY, NO_FAMILY, NO_FAMILY]


def test_pre_fusion_split_disagreement_math_and_directionality():
    # Identical distributions -> D_traffic == 0; opposite distributions -> D_traffic == 1.
    p_a = _p([0.99, 0.005, 0.005], [0.99, 0.005, 0.005])
    p_b = _p([0.99, 0.005, 0.005], [0.005, 0.99, 0.005])
    d_tr = traffic_disagreement(p_a, p_b)
    assert d_tr[0] == pytest.approx(0.0, abs=1e-6)
    assert d_tr[1] > 0.9

    # Prior adjustment: q_text=0.5 under balanced pi_str=0.5 maps cleanly to pi_win=0.15!
    adj = prior_adjust_binary_prob(np.array([0.5, np.nan]), pi_str=0.5, pi_win=0.15)
    assert adj[0] == pytest.approx(0.15, abs=1e-6) and np.isnan(adj[1])

    # Directional text disagreement: benign strings NEVER suppress a high-confidence traffic attack!
    probs = _p([0.02, 0.95, 0.03], [0.98, 0.01, 0.01])
    q_tr = 1.0 - probs[:, 0]
    q_tx = np.array([0.01, 0.999])
    d_tx, q_adj = text_disagreement(q_tx, q_tr, pi_str=0.5, pi_win=0.15)
    v, r, f = decide(
        probs, q_tx, [[], []], theta=0.5, tau_m=0.7, tau_s=OFF,
        d_text=d_tx, delta_text=0.3, q_text_adj=q_adj, q_traffic=q_tr,
    )
    assert list(v) == ["malicious", "anomalous"]
    assert list(r) == ["attack_above_tau_m", "views_disagree"]
    assert f[0] == 1 and f[1] == NO_FAMILY

    assert dissenting_view_for_window(0.8, 0.5, None, 0.5, 0.05, 0.95, None, 0.05) == "image"
    assert dissenting_view_for_window(0.1, 0.5, 0.7, 0.5, 0.05, 0.05, 0.9, 0.05) == "strings"


def test_tier0_preserves_family_hint_and_overrides_tier1():
    names = ["normal", "scanning", "dos", "ddos", "password", "xss"]
    probs = _p([0.99, 0.002, 0.002, 0.002, 0.002, 0.002])
    probs = np.repeat(probs, 3, axis=0)
    rules = [["R002:malicious:password"], ["R003:malicious:injection"], []]
    t1_filt = np.array([True, False, True])  # Tier-0 MUST override Tier-1!
    v, r, f = decide(probs, np.full(3, np.nan), rules, theta=0.5, tau_m=0.8, tau_s=OFF,
                     tier1_filtered=t1_filt, class_names=names)
    assert list(v) == ["malicious", "malicious", "normal"]
    assert list(r) == ["tier0_rule", "tier0_rule", "tier1_filtered"]
    assert f[0] == names.index("password")  # preserved, NOT wiped to NO_FAMILY!
    assert f[1] == NO_FAMILY  # unseen family index is NO_FAMILY, while rule_family_hint preserves "injection"
    assert rule_family_hint(rules[1]) == "injection"


def test_d_cost_v2_s1_fixes_s0_inversion():
    y = np.array([0, 0, 1, 1, UNKNOWN])
    v_anom = np.array(["anomalous", "normal", "anomalous", "normal", "anomalous"], dtype=object)
    v_mal = np.array(["malicious", "normal", "malicious", "normal", "malicious"], dtype=object)
    f_mal = np.array([1, NO_FAMILY, 2, NO_FAMILY, 1])

    c_s1_anom = window_costs(COST_SCENARIOS["S1"], y, v_anom, np.full(5, NO_FAMILY))
    c_s1_mal = window_costs(COST_SCENARIOS["S1"], y, v_mal, f_mal)
    # Under S1: benign->anomalous (1.0) is strictly cheaper than benign->malicious (3.0)!
    assert c_s1_anom[0] == 1.0 and c_s1_mal[0] == 3.0
    assert c_s1_mal[2] == 1.0  # wrong_family_attack
    assert c_s1_anom[3] == 50.0  # missed_attack
    assert c_s1_anom[4] == 0.5  # attack_to_anomalous

    # Under S0 (proposal literal): benign->anomalous (2.0) > benign->malicious (1.0) preserved for side-by-side reporting.
    c_s0_anom = window_costs(COST_SCENARIOS["S0"], y, v_anom, np.full(5, NO_FAMILY))
    c_s0_mal = window_costs(COST_SCENARIOS["S0"], y, v_mal, f_mal)
    assert c_s0_anom[0] == 2.0 and c_s0_mal[0] == 1.0


def test_apply_calibrated_logits_prior_recovery():
    # Simulate Bayes-optimal logits trained with tau_la=1.0: z = log P(y|x) - log(pi).
    true_p = np.array([[0.90, 0.05, 0.05], [0.10, 0.80, 0.10]])
    log_prior = np.log(np.array([0.85, 0.10, 0.05]))
    z = np.log(true_p) - log_prior[None, :]
    recovered = apply_calibrated_logits(z, {"tau_la": 1.0, "log_prior": log_prior.tolist(), "temperature": 1.0})
    np.testing.assert_allclose(recovered, true_p, atol=1e-6)


def test_lofo_cluster_bootstrap_threshold_optimizer():
    rng = np.random.default_rng(7)
    n_ben, n_kn, n_unk = 400, 80, 60
    y = np.r_[np.zeros(n_ben, int), rng.integers(1, 3, n_kn), np.full(n_unk, UNKNOWN)]
    n = len(y)
    clusters = np.array([f"h{i % 25}|0" for i in range(n)])
    logits = rng.normal(scale=0.3, size=(n, 3))
    logits[y == 0, 0] += 4.0
    logits[y == 1, 1] += 4.0
    logits[y == 2, 2] += 4.0
    logits[y == UNKNOWN, 0] += 3.5  # deceptive unknowns that OOD distance catches!
    e = np.exp(logits - logits.max(1, keepdims=True))
    probs = e / e.sum(1, keepdims=True)
    ood = np.where(y == UNKNOWN, rng.uniform(0.7, 0.95, n), rng.uniform(0.02, 0.20, n))
    d_tr = np.where(y == UNKNOWN, rng.uniform(0.6, 0.9, n), rng.uniform(0.01, 0.15, n))
    q_tx = np.full(n, np.nan)
    q_tx[:20] = 0.05
    q_tx[-20:] = 0.99
    t1_p = np.where(y == 0, rng.uniform(0.0, 0.2, n), rng.uniform(0.7, 1.0, n))

    params, cis = optimize_thresholds_lofo(
        probs, y, clusters, ood, d_tr, {0.0: q_tx, 0.5: q_tx}, 1.0 - probs[:, 0],
        [[] for _ in range(n)], tier1_probs=t1_p, budget=0.02, seed=7,
    )
    assert 0.0 <= params["theta"] <= 1.0 and params["lambda_ood"] < 1.0
    assert len(cis["theta"]) == 2 and cis["theta"][0] <= params["theta"] <= cis["theta"][1]
    assert len(cis["lambda_ood"]) == 2 and cis["lambda_ood"][0] <= params["lambda_ood"] <= cis["lambda_ood"][1]

    d_tx, q_adj = text_disagreement(q_tx, 1.0 - probs[:, 0])
    v, _, _ = decide(
        probs, q_tx, [[] for _ in range(n)], params["theta"], params["tau_m"], OFF,
        ood_distance=ood, lambda_ood=params["lambda_ood"],
        d_traffic=d_tr, delta_traffic=params["delta_traffic"],
        d_text=d_tx, delta_text=params["delta_text"], q_text_adj=q_adj, q_traffic=1.0 - probs[:, 0],
    )
    assert float((v[y == 0] != "normal").mean()) <= 0.02
    assert float((v[y == UNKNOWN] == "normal").mean()) < 0.05


def test_stages_wired_end_to_end():
    rng = np.random.default_rng(0)
    n_f, n_c = len(event_feature_names()), len(CONTEXT)
    ev = [rng.random((5, n_f), dtype=np.float32) for _ in range(3)]
    ctx = rng.random((3, n_c), dtype=np.float32)
    peaks = np.array([0.1, 0.5, 0.1], dtype=np.float32)

    p_t1, esc, trig = stages.tier1_gate(Tier1MLP().eval(), ev, ctx, peaks, [[], [], []], gamma_t1=0.99)
    assert p_t1.shape == (3,) and esc[1] and trig[1] == "periodicity_peak"

    im_lg, im_z = stages.image_view(
        TrafficImageCNN(n_classes=6).eval(),
        rng.random((3, 3, 60, 32), dtype=np.float32),
        rng.random((3, 2, 300), dtype=np.float32),
    )
    assert im_lg.shape == (3, 6) and im_z.shape == (3, 256)

    f_lg, f_z = stages.fuse(
        DecoupledFusionModule(n_classes=6).eval(),
        rng.normal(size=(3, 256)).astype(np.float32),
        np.zeros((3, 768), dtype=np.float32),
        im_z,
        np.array([[True, False, True]] * 3),
    )
    assert f_lg.shape == (3, 6) and f_z.shape == (3, 256)
    d_ood = stages.knn_ood(f_z, f_z, k=2)
    assert d_ood.shape == (3,) and np.all(d_ood >= 0.0)


def test_r4_hardening_pickle_free_oof_nested_nonfinite_and_prior_bounds():
    """R4-H1, R4-M1, R4-M2, R4-M3: pickle-free OOF, nested NaN rejection, safe prior clamping, logged filter fallback."""
    from pathlib import Path

    import pytest
    from pydantic import ValidationError

    from trilens.pipeline.triage import Thresholds, _filter_strings_for_text, load_thresholds

    # R4-H1: committed lofo_oof_seed7.npz must load with allow_pickle=False (0 object arrays).
    oof = Path("outputs/eval/lofo_oof_seed7.npz")
    if oof.is_file():
        with np.load(oof, allow_pickle=False) as z:
            assert "probs_fused" in z.files and "clusters" in z.files and "rules_json" in z.files
            for k in z.files:
                assert z[k].dtype != object

    # R4-M1: Thresholds rejects nested NaN/Inf in provenance & calibrators, while configs/thresholds.json loads cleanly.
    base_kw = {
        "temperature": 1.2, "theta": 0.5, "tau_m": 0.8, "tau_s": 1.01,
        "budget": 0.02, "string_extra_budget": 0.005,
        "validation": {"benign_false_escalation": 0.01},
        "provenance": {"seed": 7},
    }
    assert Thresholds(**base_kw).theta == 0.5
    with pytest.raises(ValidationError):
        Thresholds(**{**base_kw, "provenance": {"nested": [1.0, float("nan")]}})
    with pytest.raises(ValidationError):
        Thresholds(**{**base_kw, "calibrators": {"conn": {"temperature": float("inf")}}})
    th_file = Path("configs/thresholds.json")
    if th_file.is_file():
        assert load_thresholds(th_file).theta >= 0.0

    # R4-M2: prior_adjust_binary_prob clamps 0.0/1.0 priors safely (no ZeroDivisionError) & rejects non-finite priors.
    q = np.array([0.0, 0.5, 1.0, np.nan])
    for pi_s, pi_w in ((0.0, 0.15), (1.0, 0.15), (0.5, 0.0), (0.5, 1.0)):
        adj = prior_adjust_binary_prob(q, pi_str=pi_s, pi_win=pi_w)
        assert np.all(np.isfinite(adj[:3])) and np.all((adj[:3] >= 0.0) & (adj[:3] <= 1.0)) and np.isnan(adj[3])
    with pytest.raises(ValueError, match="non-finite"):
        prior_adjust_binary_prob(q, pi_str=float("nan"), pi_win=0.15)

    # R4-M3: _filter_strings_for_text falls back gracefully without crashing on invalid rules object.
    assert _filter_strings_for_text(None, ["[dns] example.com"]) == ["[dns] example.com"]  # type: ignore[arg-type]
