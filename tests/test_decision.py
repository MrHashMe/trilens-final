from pathlib import Path

import numpy as np
import polars as pl
import pytest
from loguru import logger

from trilens.data.dataset import UNKNOWN
from trilens.evaluation.bootstrap import cluster_bootstrap, paired_difference
from trilens.evaluation.calibration import ece_table, fit_temperature, softmax
from trilens.evaluation.evaluate import (
    _auroc,
    _macro_f1,
    _max_prob_rule,
    _rate,
    _released_epoch,
    log_headline,
)
from trilens.evaluation.results import EvaluationResult
from trilens.pipeline.triage import NO_FAMILY, OFF, _largest_threshold, decide, operating_point, window_costs
from trilens.utils.provenance import ReleaseManifest


def P(*rows):
    return np.array(rows, dtype=float)


NAN = np.nan


def test_decide_branches():
    probs = P([0.97, 0.01, 0.02], [0.40, 0.35, 0.25], [0.05, 0.93, 0.02], [0.96, 0.02, 0.02], [0.10, 0.85, 0.05])
    s = np.array([NAN, NAN, 0.99, 0.99, NAN])
    rules = [[], [], [], [], ["R001:malicious"]]
    v, r, f = decide(probs, s, rules, theta=0.5, tau_m=0.6, tau_s=0.9)
    assert list(v) == ["normal", "anomalous", "malicious", "anomalous", "malicious"]
    assert list(r) == ["normal_above_theta", "low_confidence", "attack_above_tau_m", "views_disagree", "tier0_rule"]
    assert list(f) == [NO_FAMILY, NO_FAMILY, 1, NO_FAMILY, NO_FAMILY]  # rules name no family


def test_theta_is_on_p_normal_not_argmax():
    v, r, _ = decide(P([0.30, 0.70]), np.array([NAN]), [[]], theta=0.25, tau_m=0.5, tau_s=OFF)
    assert (v[0], r[0]) == ("normal", "normal_above_theta")


def test_rules_override_and_allowlist():
    v, r, _ = decide(P([0.1, 0.9]), np.array([0.99]), [["A001:normal", "R001:malicious"]], 0.5, 0.5, 0.5)
    assert (v[0], r[0]) == ("normal", "tier0_rule")


def test_string_view_disabled_by_off_threshold():
    v, _, _ = decide(P([0.99, 0.01]), np.array([1.0]), [[]], theta=0.5, tau_m=0.5, tau_s=OFF)
    assert v[0] == "normal"


def test_window_costs_follow_the_cost_model(cfg):
    c = cfg.evaluation.costs
    y = np.array([0, 0, 0, 1, 1, 1, 1, 1, UNKNOWN, UNKNOWN])
    v = np.array(["normal", "anomalous", "malicious", "normal", "anomalous", "malicious", "malicious", "malicious",
                  "malicious", "anomalous"], dtype=object)
    f = np.array([NO_FAMILY, NO_FAMILY, 1, NO_FAMILY, NO_FAMILY, 1, 2, NO_FAMILY, 1, NO_FAMILY])
    expected = [0, c["benign_to_anomalous"], c["false_malicious"], c["missed_attack"], c["attack_to_anomalous"], 0,
                c["false_malicious"], 0, c["false_malicious"], c["attack_to_anomalous"]]
    assert window_costs(c, y, v, f).tolist() == expected


@pytest.mark.parametrize("allowed", [0, 1, 5, 99, 150])
def test_largest_threshold_respects_allowance(allowed):
    x = np.random.default_rng(0).uniform(0.3, 1.0, 100)
    t = _largest_threshold(x, allowed)
    assert (x < t).sum() <= max(allowed, 0)
    if 0 < allowed < 100:
        assert (x < np.nextafter(t, 2)).sum() > allowed  # largest such threshold


def test_operating_point_keeps_budget_and_minimises_cost(cfg):
    rng = np.random.default_rng(0)
    y = np.r_[np.zeros(1000, int), rng.integers(1, 3, 200), np.full(100, UNKNOWN)]
    logits = rng.normal(size=(len(y), 3))
    logits[y == 0, 0] += 2.0
    logits[np.flatnonzero(y > 0), y[y > 0]] += 3.0
    probs = softmax(logits, 1.0)
    s = np.where(rng.random(len(y)) < 0.5, rng.random(len(y)), NAN)
    rules = [["R001:malicious"] if i in (3, 1003) else [] for i in range(len(y))]
    theta, tau_m, tau_s = operating_point(probs, y, s, rules, 0.02, 0.005, cfg.evaluation)
    v, _, _ = decide(probs, s, rules, theta, tau_m, tau_s)
    assert (v[y == 0] != "normal").mean() <= 0.02 and 0 < theta < 1 and tau_s <= OFF

    def cost(t: float) -> float:
        return window_costs(cfg.evaluation.costs, y, *decide(probs, s, rules, theta, t, tau_s)[::2]).sum()

    assert all(cost(tau_m) <= cost(t) for t in (0.0, 0.3, 0.5, 0.7, 0.9, OFF))


def test_temperature_recovers_scale():
    rng = np.random.default_rng(0)
    logits = rng.normal(size=(4000, 4)) * 3
    y = np.array([rng.choice(4, p=p) for p in softmax(logits, 1.0)])
    assert fit_temperature(logits * 2.5, y) == pytest.approx(2.5, rel=0.1)


def test_ece_table_counts_and_perfect_calibration():
    rng = np.random.default_rng(0)
    conf = rng.uniform(0.5, 1.0, 20000)
    correct = rng.random(20000) < conf
    for scheme in ("width", "mass"):
        ece, table = ece_table(conf, correct, 15, scheme)
        assert table["count"].sum() == 20000 and ece < 0.02
    ece, _ = ece_table(conf, np.ones_like(correct), 15)
    assert ece > 0.2


def test_cluster_bootstrap_interval():
    rng = np.random.default_rng(0)
    clusters = np.repeat(np.arange(50), 20)
    x = rng.normal(size=1000) + np.repeat(rng.normal(size=50), 20)
    point, lo, hi = cluster_bootstrap(lambda i: float(x[i].mean()), clusters, 500, 0, 0.95)
    assert lo < point < hi and point == pytest.approx(x.mean())
    _, lo_naive, hi_naive = cluster_bootstrap(lambda i: float(x[i].mean()), np.arange(1000), 500, 0, 0.95)
    assert hi - lo > hi_naive - lo_naive  # correlated clusters widen the interval
    d = paired_difference(lambda i: float(x[i].mean()), lambda i: float(x[i].mean()), clusters, 200, 0, 0.95)
    assert d == (0.0, 0.0, 0.0)


def test_rate_is_hit_share_inside_mask():
    unknown = np.array([True, True, True, False, False])
    as_normal = np.array([True, False, False, True, True])  # leakage = unknown windows passed as normal
    f = _rate(unknown, as_normal)
    assert f(np.arange(5)) == pytest.approx(1 / 3)
    assert f(np.array([0, 0, 1, 3])) == pytest.approx(2 / 3)  # bootstrap indices repeat
    assert np.isnan(f(np.array([3, 4])))


def test_macro_f1_excludes_unknown_windows():
    y = np.array([0, 0, 1, 2, UNKNOWN, UNKNOWN])
    f = _macro_f1(y, np.array([0, 1, 1, 2, 0, 0]), 3)
    assert f(np.arange(6)) == pytest.approx(7 / 9)  # per class 2/3, 2/3, 1; counting the unknowns gives ~0.689
    assert np.isnan(f(np.array([4, 5])))


def test_auroc_scores_only_pos_and_neg_windows():
    pos = np.array([True, True, False, False, False])
    neg = np.array([False, False, True, True, False])
    f = _auroc(pos, neg, np.array([0.9, 0.6, 0.7, 0.1, 5.0]))  # row 4 is in neither set
    assert f(np.arange(5)) == pytest.approx(0.75)  # 3 of 4 (pos, neg) pairs ranked correctly
    assert np.isnan(f(np.array([0, 1, 4])))


def test_max_prob_rule_abstains_below_tau_within_budget(cfg):
    m = np.linspace(0.5, 0.99, 100)
    p_va, y_va = np.c_[m, (1 - m) / 2, (1 - m) / 2], np.zeros(100, int)
    allowed = int(np.floor(cfg.pipeline.benign_false_escalation_budget * 100))
    v, _ = _max_prob_rule(cfg, p_va, y_va, p_va)
    assert (v != "normal").sum() == allowed and (v[:allowed] == "anomalous").all()
    v, f = _max_prob_rule(cfg, p_va, y_va, P([0.9, 0.05, 0.05], [0.05, 0.9, 0.05], [0.4, 0.35, 0.25]))
    assert list(v) == ["normal", "malicious", "anomalous"] and list(f) == [NO_FAMILY, 1, NO_FAMILY]
    p_va[: allowed + 3] = [0.2, 0.7, 0.1]  # argmax errors alone exceed the budget: no tau can meet it
    v, _ = _max_prob_rule(cfg, p_va, y_va, p_va)
    assert not (v == "anomalous").any() and (v != "normal").sum() == allowed + 3


def test_log_headline_binds_committed_metrics():
    r = EvaluationResult.model_validate_json(Path("outputs/eval/metrics.json").read_text(encoding="utf-8"))
    seen = []
    sink = logger.add(lambda msg: seen.append(msg.record["extra"]), level="INFO")
    try:
        log_headline(r)
    finally:
        logger.remove(sink)
    rows = [e for e in seen if "system" in e]
    assert [(e["system"], e["known_macro_f1"], e["leakage"], e["cost_per_1000"]) for e in rows] == [
        (s.system, s.known_macro_f1.value, s.unknown_to_normal_leakage.value, s.cost_per_1000.value) for s in r.systems]
    assert [(e["calibration"], e["ece_equal_width"], e["ece_equal_mass"]) for e in seen if "calibration" in e] == [
        (k, c.ece_equal_width, c.ece_equal_mass) for k, c in r.calibration.items()]


def test_released_epoch_matches_manifest(cfg):
    man = ReleaseManifest.model_validate_json(
        (cfg.paths.checkpoints / "release" / "manifest.json").read_text(encoding="utf-8"))
    for name in ("conn", "text"):
        df = pl.read_csv(cfg.paths.outputs / "training" / f"{name}_epochs.csv")
        row = df.filter(pl.col("epoch") == _released_epoch(cfg, name, df))
        for key, value in getattr(man, name).validation.items():  # the CSV rounds to 6 decimals
            assert row[key].to_list() == pytest.approx([value], abs=1e-6)


def test_cost_model_v2_fixes_s0_inversion_and_sweeps_s0_s4(cfg):
    from trilens.evaluation.costs import (
        cost_sensitivity_rows,
        naive_baseline_decisions,
        selective_risk_coverage_sweep,
        window_costs_v2,
    )

    y = np.array([0, 0, 1, 1, 1, UNKNOWN, UNKNOWN])
    v = np.array(["anomalous", "malicious", "normal", "malicious", "malicious", "anomalous", "malicious"], dtype=object)
    f = np.array([NO_FAMILY, 1, NO_FAMILY, 1, 2, NO_FAMILY, 1])

    # S1 fixes S0 inversion: benign_to_anomalous (1.0) < benign_to_malicious (3.0)
    c_s1 = window_costs_v2(cfg.cost_scenarios.S1, y, v, f).tolist()
    assert c_s1 == [1.0, 3.0, 50.0, 0.0, 1.0, 0.5, 1.0]
    c_s0 = window_costs_v2(cfg.cost_scenarios.S0, y, v, f).tolist()
    assert c_s0 == [2.0, 1.0, 50.0, 0.0, 1.0, 0.5, 1.0]

    rows = cost_sensitivity_rows(cfg.cost_scenarios, "TriLens", y, v, f)
    assert [r["scenario"] for r in rows] == ["S0", "S1", "S2", "S3", "S4"]
    assert sum(1 for r in rows if r["is_primary"]) == 1

    probs = P([0.9, 0.05, 0.05], [0.4, 0.3, 0.3], [0.05, 0.9, 0.05], [0.1, 0.8, 0.1],
              [0.1, 0.2, 0.7], [0.45, 0.3, 0.25], [0.1, 0.7, 0.2])
    naives = naive_baseline_decisions(probs)
    assert set(naives) == {"Always-Normal (naive)", "Always-Anomalous (naive)", "Argmax @ 0.5 (naive)"}

    rng = np.random.default_rng(7)
    y_val = np.r_[np.zeros(200, int), np.ones(40, int), np.full(20, UNKNOWN)]
    p_val = softmax(rng.normal(size=(len(y_val), 3)) + np.where(y_val[:, None] == 0, [2.0, 0, 0], [0, 2.0, 0]), 1.0)
    rc = selective_risk_coverage_sweep(y_val, p_val, y_val, p_val, cfg.cost_scenarios)
    assert rc.height == 5 and (rc["coverage"] >= 0.0).all() and (rc["coverage"] <= 1.0).all()


def test_lofo_bootstrap_threshold_and_hybrid_kill_gate():
    from trilens.evaluation.lofo import LofoSummary, bootstrap_upper_fpr_threshold, evaluate_hybrid_kill_gate

    rng = np.random.default_rng(7)
    scores = rng.uniform(0.1, 1.0, 500)
    clusters = np.repeat(np.arange(50), 10)
    theta, pt_fpr, ub_fpr = bootstrap_upper_fpr_threshold(scores, clusters, budget=0.02, quantile=0.90, n_resamples=300)
    assert 0.0 <= pt_fpr <= ub_fpr <= 0.02 + 1e-12
    assert 0.0 <= theta <= 1.0

    def _mk(name: str, f1: float, leak: float, fpr: float = 0.015) -> LofoSummary:
        return LofoSummary(
            system=name, seeds=[7, 19, 42, 73, 101], known_macro_f1_mean=f1, known_macro_f1_std=0.01,
            macro_lofo_leakage_mean=leak, macro_lofo_leakage_std=0.02, macro_lofo_ood_auroc_mean=0.94,
            macro_lofo_ood_auroc_std=0.01, benign_false_escalation_mean=fpr, cost_s1_mean=500.0, cost_s0_mean=510.0,
            n_unseen_pooled=332, per_family_leakage={"scanning": leak}, per_family_ood_auroc={"scanning": 0.94},
        )

    # Pure neural passes when F1 within 0.025 and leakage improves >= 5 pp
    ok = evaluate_hybrid_kill_gate(_mk("Neural", 0.945, 0.15), _mk("HGB", 0.955, 0.25))
    assert ok.decision == "PASS_PURE_NEURAL" and ok.activate_hybrid is False

    # Triggers D-HYBRID when F1 lags > 0.025 or leakage gain < 5 pp (matches T3 fixture in execution prompt!)
    trig = evaluate_hybrid_kill_gate(_mk("Neural", 0.918, 0.26), _mk("HGB", 0.951, 0.28))
    assert trig.decision == "ACTIVATE_D_HYBRID" and trig.activate_hybrid is True
    assert not trig.f1_gate_passed and not trig.leakage_gate_passed
