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
    energy_score,
    optimize_thresholds_lofo,
    prior_adjust_binary_prob,
    prior_adjusted_logits,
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
        probs,
        s,
        [[], [], [], []],
        theta=0.5,
        tau_m=0.7,
        tau_s=OFF,
        ood_distance=ood,
        lambda_ood=0.5,
        d_traffic=d_tr,
        delta_traffic=0.5,
        d_text=d_tx,
        delta_text=0.5,
        q_text_adj=q_tx_adj,
        q_traffic=q_tr,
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
        probs,
        q_tx,
        [[], []],
        theta=0.5,
        tau_m=0.7,
        tau_s=OFF,
        d_text=d_tx,
        delta_text=0.3,
        q_text_adj=q_adj,
        q_traffic=q_tr,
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
    v, r, f = decide(
        probs,
        np.full(3, np.nan),
        rules,
        theta=0.5,
        tau_m=0.8,
        tau_s=OFF,
        tier1_filtered=t1_filt,
        class_names=names,
    )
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
    recovered = apply_calibrated_logits(
        z, {"tau_la": 1.0, "log_prior": log_prior.tolist(), "temperature": 1.0}
    )
    np.testing.assert_allclose(recovered, true_p, atol=1e-6)


def test_prior_adjusted_energy_score_prevents_la_ood_inversion():
    """Prior-adjusting LA-CE logits before energy_score() prevents OOD AUROC inversion under heavy imbalance."""
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(7)
    log_prior = np.log(np.array([0.85, 0.03, 0.025, 0.05, 0.03, 0.015], dtype=np.float64))
    cal = {"tau_la": 1.0, "log_prior": log_prior.tolist(), "temperature": 0.85}

    # Confident in-distribution normals (true log-post peak at class 0) vs uncertain OOD unknowns (flat logits).
    n_id, n_ood = 200, 60
    z_true_id = rng.normal(scale=0.15, size=(n_id, 6)) + np.array([3.2, -1.5, -1.5, -1.5, -1.5, -1.5])
    z_true_ood = rng.normal(scale=0.25, size=(n_ood, 6)) + np.array([0.4, 0.1, 0.1, 0.1, 0.1, 0.1])
    z_true = np.vstack([z_true_id, z_true_ood])
    y_ood = np.r_[np.zeros(n_id, dtype=int), np.ones(n_ood, dtype=int)]

    # Raw LA-CE logits subtract tau_la * log_prior, inflating minority logits on flat OOD rows and inverting Energy!
    z_raw_la = z_true - log_prior[None, :]
    auroc_raw = float(roc_auc_score(y_ood, energy_score(z_raw_la, 0.85)))
    assert auroc_raw < 0.25

    z_adj = prior_adjusted_logits(z_raw_la, cal)
    np.testing.assert_allclose(z_adj, z_true, atol=1e-12)
    auroc_adj = float(roc_auc_score(y_ood, energy_score(z_adj, 0.85)))
    assert auroc_adj > 0.99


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
        probs,
        y,
        clusters,
        ood,
        d_tr,
        {0.0: q_tx, 0.5: q_tx},
        1.0 - probs[:, 0],
        [[] for _ in range(n)],
        tier1_probs=t1_p,
        budget=0.02,
        seed=7,
    )
    assert 0.0 <= params["theta"] <= 1.0 and params["lambda_ood"] < 1.0
    assert len(cis["theta"]) == 2 and cis["theta"][0] <= params["theta"] <= cis["theta"][1]
    assert (
        len(cis["lambda_ood"]) == 2 and cis["lambda_ood"][0] <= params["lambda_ood"] <= cis["lambda_ood"][1]
    )

    d_tx, q_adj = text_disagreement(q_tx, 1.0 - probs[:, 0])
    v, _, _ = decide(
        probs,
        q_tx,
        [[] for _ in range(n)],
        params["theta"],
        params["tau_m"],
        OFF,
        ood_distance=ood,
        lambda_ood=params["lambda_ood"],
        d_traffic=d_tr,
        delta_traffic=params["delta_traffic"],
        d_text=d_tx,
        delta_text=params["delta_text"],
        q_text_adj=q_adj,
        q_traffic=1.0 - probs[:, 0],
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
        z_c := rng.normal(size=(3, 256)).astype(np.float32),
        np.zeros((3, 384), dtype=np.float32),
        im_z,
        np.array([[True, False, True]] * 3),
    )
    assert f_lg.shape == (3, 6) and f_z.shape == (3, 256)
    d_ood = stages.knn_ood(f_z, f_z, k=2)
    assert d_ood.shape == (3,) and np.all(d_ood >= 0.0)
    d_s1 = stages.knn_ood(z_c, z_c, z_img_query=im_z, z_img_reference=im_z, k=2)
    assert d_s1.shape == (3,) and np.all(d_s1 >= 0.0)


def test_v11_monotonic_decide_r2h2_u5_and_high_text_override():
    """v1.1 T2-5: require_normal_argmax blocks R2-H2/U5 argmax inversions; tau_text_high keeps text escalation monotonic."""
    # 1. R2-H2 / U5 argmax inversion: P(normal)=0.225 >= theta=0.187, but P(attack)=0.571 > P(normal)!
    probs = _p([0.225, 0.571, 0.08, 0.05, 0.04, 0.034])
    v, r, f = decide(
        probs,
        np.array([np.nan]),
        [[]],
        theta=0.187,
        tau_m=0.80,
        tau_s=OFF,
        require_normal_argmax=True,
    )
    assert v[0] == "anomalous" and r[0] == "low_confidence" and f[0] == NO_FAMILY

    # 2. Monotonic high-confidence text override: 0.94-malicious URI must NEVER downgrade to normal as q_traffic rises!
    q_tr_sweep = np.array([0.02, 0.25, 0.50, 0.70, 0.90], dtype=float)
    probs_sweep = np.column_stack([1.0 - q_tr_sweep, q_tr_sweep * 0.8, q_tr_sweep * 0.2])
    q_tx_raw = np.full(5, 0.99, dtype=float)
    q_tx_adj = np.full(5, 0.94, dtype=float)
    d_tx = np.maximum(0.0, q_tx_adj - q_tr_sweep)
    v_m, r_m, _ = decide(
        probs_sweep,
        q_tx_raw,
        [[] for _ in range(5)],
        theta=0.40,
        tau_m=0.85,
        tau_s=OFF,
        d_text=d_tx,
        delta_text=0.50,
        q_text_adj=q_tx_adj,
        q_traffic=q_tr_sweep,
        tau_text_high=0.75,
        require_normal_argmax=True,
    )
    assert all(ver != "normal" for ver in v_m), f"Non-monotonic downgrade to normal observed: {v_m} ({r_m})"
    assert (
        dissenting_view_for_window(0.05, 0.5, 0.1, 0.5, 0.45, 0.45, 0.94, 0.45, tau_text_high=0.75)
        == "strings"
    )

    # 3. Benign string below tau_text_high with benign traffic stays normal.
    v_b, r_b, _ = decide(
        _p([0.95, 0.03, 0.02]),
        np.array([0.05]),
        [[]],
        theta=0.50,
        tau_m=0.85,
        tau_s=OFF,
        d_text=np.array([0.0]),
        delta_text=0.50,
        q_text_adj=np.array([0.05]),
        q_traffic=np.array([0.05]),
        tau_text_high=0.75,
        require_normal_argmax=True,
    )
    assert v_b[0] == "normal" and r_b[0] == "normal_above_theta"

    # 4. v1.2.0 raw-space tau_text_high escalates P2 (0.962) & R2-H2 (0.972) even when prior-shifted q_tilde < 0.92!
    p_norm_hi = _p([0.995, 0.002, 0.003], [0.990, 0.005, 0.005])
    q_raw = np.array([0.962, 0.972])
    q_adj_low = prior_adjust_binary_prob(q_raw, pi_str=0.41, pi_win=0.147)  # ~0.861, ~0.896 < 0.92
    v_raw, r_raw, _ = decide(
        p_norm_hi,
        q_raw,
        [[], []],
        theta=0.50,
        tau_m=0.90,
        tau_s=OFF,
        d_text=np.array([0.695, 0.739]),
        delta_text=OFF,
        q_text_adj=q_adj_low,
        q_traffic=np.array([0.005, 0.01]),
        tau_text_high=0.90,
        tau_text_high_space="raw",
        require_normal_argmax=True,
    )
    assert list(v_raw) == ["anomalous", "anomalous"] and list(r_raw) == ["views_disagree", "views_disagree"]
    assert (
        dissenting_view_for_window(
            0.0,
            0.25,
            0.695,
            OFF,
            0.005,
            0.005,
            float(q_adj_low[0]),
            0.005,
            tau_text_high=0.90,
            q_text_raw=0.962,
            tau_text_high_space="raw",
        )
        == "strings"
    )


def test_v11_true_tier1_compute_short_circuit(cfg):
    """v1.1 T1-5: Tier-1 filtered windows MUST NOT run Tier-2 encoders; outbound_upload_nodns bypasses Tier-1."""
    import polars as pl

    from trilens.data.dataset import WindowSet
    from trilens.pipeline.triage import Scorer, Thresholds

    n = 6
    n_f, n_c = len(event_feature_names()), len(CONTEXT)
    fnames = event_feature_names()
    rng = np.random.default_rng(11)
    events = [np.zeros((4, n_f), dtype=np.float32) for _ in range(n)]
    # Window 4: direct-IP outbound 20MB upload without DNS -> MUST trigger outbound_upload_nodns bypass!
    events[4][:, fnames.index("log_orig_bytes")] = float(np.log1p(5_000_000.0))
    events[4][:, fnames.index("log_resp_bytes")] = float(np.log1p(500.0))
    events[4][:, fnames.index("resp_private")] = 0.0
    events[4][:, fnames.index("has_dns")] = 0.0

    rasters = rng.random((n, 3, 60, 32), dtype=np.float32)
    series = rng.random((n, 2, 300), dtype=np.float32)
    ws = WindowSet(
        meta=pl.DataFrame(
            {
                "window_id": [f"w{i}" for i in range(n)],
                "orig_h": ["192.168.1.10"] * n,
                "strings": [[] for _ in range(n)],
                "periodicity_peak": np.zeros(n, dtype=np.float32),
            }
        ),
        events=events,
        context=rng.normal(size=(n, n_c)).astype(np.float32),
        y=np.zeros(n, dtype=np.int64),
        rasters=rasters,
        series=series,
        periodicity_peak=np.zeros(n, dtype=np.float32),
    )

    th = Thresholds(
        temperature=1.0,
        theta=0.5,
        tau_m=0.8,
        tau_s=OFF,
        gamma_t1=0.5,
        lambda_ood=0.8,
        delta_traffic=0.8,
        delta_text=0.8,
        tau_text_high=0.85,
        require_normal_argmax=True,
        ood_space="stage1_concat",
        budget=0.02,
        string_extra_budget=0.005,
        validation={"benign_false_escalation": 0.01},
        provenance={"seed": 7},
    )

    calls = {"conn": [], "img": [], "text": [], "fuse": [], "ood": []}
    scorer = object.__new__(Scorer)
    scorer.cfg = cfg
    scorer.rules = None
    scorer.tier1 = object()
    scorer.image = object()
    scorer.text = object()
    scorer.fusion = object()
    scorer.knn = object()
    scorer.text_embed_dim = 384

    # Only window 1 exceeds gamma_t1=0.5; window 4 triggers outbound_upload_nodns -> exactly 2 active windows!
    scorer.tier1_scores = lambda w, p=None: np.array([0.01, 0.90, 0.02, 0.01, 0.01, 0.01], dtype=np.float32)

    def fake_conn(w):
        calls["conn"].append(len(w))
        return np.tile(np.array([[3.0, 0.0, 0.0, 0.0, 0.0, 0.0]], np.float32), (len(w), 1)), np.zeros(
            (len(w), 256), np.float32
        )

    def fake_img(r, s):
        calls["img"].append(len(r))
        return np.tile(np.array([[3.0, 0.0, 0.0, 0.0, 0.0, 0.0]], np.float32), (len(r), 1)), np.zeros(
            (len(r), 256), np.float32
        )

    def fake_text(s_lists, temperature=1.0, bias=0.0, beta=0.0):
        calls["text"].append(len(s_lists))
        k = len(s_lists)
        return np.full(k, np.nan), np.full(k, np.nan), np.zeros((k, 384), np.float32)

    def fake_fuse(zc, zt, zi, pres):
        calls["fuse"].append(len(zc))
        return np.tile(np.array([[3.0, 0.0, 0.0, 0.0, 0.0, 0.0]], np.float32), (len(zc), 1)), np.zeros(
            (len(zc), 256), np.float32
        )

    def fake_ood(zf, *, z_conn=None, z_img=None):
        calls["ood"].append(len(zf))
        return np.zeros(len(zf), np.float32)

    scorer.conn_logits_and_embed = fake_conn
    scorer.image_logits_and_embed = fake_img
    scorer.string_scores_and_embed = fake_text
    scorer.fusion_logits_and_embed = fake_fuse
    scorer.ood_distances = fake_ood

    res = scorer.score_windows(ws, th, use_tier0=False, use_tier1=True)
    assert calls["conn"] == [2] and calls["img"] == [2] and calls["text"] == [2]
    assert calls["fuse"] == [2] and calls["ood"] == [2]
    assert res["tier1_filtered"].tolist() == [True, False, True, True, False, True]
    assert res["tier1_trigger"][1] == "tier1_score"
    assert res["tier1_trigger"][4] == "outbound_upload_nodns"
    assert res["reason"][0] == "tier1_filtered" and res["verdict"][0] == "normal"

    # When 100% of windows are filtered by Tier-1, Tier-2 encoders must run ZERO times!
    ws_all_benign = WindowSet(
        meta=ws.meta.slice(0, 3),
        events=events[:3],
        context=ws.context[:3],
        y=ws.y[:3],
        rasters=rasters[:3],
        series=series[:3],
        periodicity_peak=np.zeros(3, dtype=np.float32),
    )
    scorer.tier1_scores = lambda w, p=None: np.zeros(len(w), dtype=np.float32)
    calls_before = sum(len(v) for v in calls.values())
    res0 = scorer.score_windows(ws_all_benign, th, use_tier0=False, use_tier1=True)
    assert sum(len(v) for v in calls.values()) == calls_before
    assert all(r == "tier1_filtered" for r in res0["reason"])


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
        "temperature": 1.2,
        "theta": 0.5,
        "tau_m": 0.8,
        "tau_s": 1.01,
        "budget": 0.02,
        "string_extra_budget": 0.005,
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
        assert (
            np.all(np.isfinite(adj[:3])) and np.all((adj[:3] >= 0.0) & (adj[:3] <= 1.0)) and np.isnan(adj[3])
        )
    with pytest.raises(ValueError, match="non-finite"):
        prior_adjust_binary_prob(q, pi_str=float("nan"), pi_win=0.15)

    # R4-M3: _filter_strings_for_text falls back gracefully without crashing on invalid rules object.
    assert _filter_strings_for_text(None, ["[dns] example.com"]) == ["[dns] example.com"]  # type: ignore[arg-type]
    # v1.2.0: non-IOC transport [weird] notices, single-label dotless [dns] probes, and RFC reverse-DNS/mDNS
    # (.in-addr.arpa, .ip6.arpa, .local) are stripped, while qualified external IOC domains, URIs, UAs, and TLS pass through.
    filtered = _filter_strings_for_text(
        None,  # type: ignore[arg-type]
        [
            "[dns] ahpyggdpfzitaoi",
            "[dns] desktop-p3kklkq",
            "[dns] desktop-p3kklkq.local",
            "[dns] 1.1.168.192.in-addr.arpa",
            "[dns] 2.0.0.0.1.0.0.0.0.0.0.0.0.0.0.0.0.0.0.0.0.0.0.0.0.0.0.0.2.0.f.f.ip6.arpa",
            "[weird] connection_originator_SYN_ack",
            "[dns] a8f3k9m2p1q7x4.duckdns.org",
            "[dns] x7k9p2m4q8v1z3.top",
            "[uri] /download?file=../../etc/passwd",
            "[ua] sqlmap/1.7",
            "[tls] CN=bad.xyz",
        ],
    )
    assert filtered == [
        "[dns] a8f3k9m2p1q7x4.duckdns.org",
        "[dns] x7k9p2m4q8v1z3.top",
        "[uri] /download?file=../../etc/passwd",
        "[ua] sqlmap/1.7",
        "[tls] CN=bad.xyz",
    ]


def test_asymmetric_no_suppression_guard_in_decide():
    """Spec §3.3 / X4: benign strings pulling fused P(normal) >= theta cannot suppress a Stage-1 traffic attack."""
    probs_fused = np.array([[0.65, 0.20, 0.15]], dtype=np.float64)
    q_text = np.array([0.01], dtype=np.float64)
    q_traffic = np.array([0.70], dtype=np.float64)  # Stage-1 traffic P(normal)=0.30 < theta=0.50
    v, r, _ = decide(
        probs_fused,
        q_text,
        [[]],
        theta=0.50,
        tau_m=0.80,
        tau_s=OFF,
        q_traffic=q_traffic,
        require_normal_argmax=True,
    )
    assert v[0] == "anomalous" and r[0] == "low_confidence"
    # When Stage-1 traffic also agrees benign (1 - q_traffic = 0.90 >= min(theta, 0.5)), verdict stays normal,
    # even at a high theta=0.95 (benign traffic q_traffic=0.05 is NOT a Stage-1 attack).
    v_ben, r_ben, _ = decide(
        np.array([[0.97, 0.02, 0.01]], dtype=np.float64),
        q_text,
        [[]],
        theta=0.95,
        tau_m=0.80,
        tau_s=OFF,
        q_traffic=np.array([0.10], dtype=np.float64),
        require_normal_argmax=True,
    )
    assert v_ben[0] == "normal" and r_ben[0] == "normal_above_theta"
