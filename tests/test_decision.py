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


# ---------------------------------------------------------------- full evaluation engine end-to-end (offline synthetic)


def _make_synthetic_eval_fixture(tmp_path, cfg):
    """Build a small deterministic WindowSet + real lightweight tri-modal Scorer for offline eval-engine tests."""
    import polars as pl
    import torch

    from trilens.data.dataset import UNKNOWN, classes, window_set
    from trilens.data.schema import CANONICAL
    from trilens.data.windows import CONTEXT, build_windows_with_images, event_feature_names
    from trilens.models.conn import ConnTransformer
    from trilens.models.fusion import DecoupledFusionModule
    from trilens.models.image import TrafficImageCNN
    from trilens.models.ood import DeepKNN
    from trilens.models.text import StringLRUCache
    from trilens.models.tier1 import TIER1_N_IN, Tier1MLP
    from trilens.pipeline.rules import RuleSet
    from trilens.pipeline.triage import Scorer, Thresholds

    torch.manual_seed(7)
    rng = np.random.default_rng(7)
    names = classes(cfg)
    n_cls = len(names)
    w_sec = cfg.data.window_seconds
    base_slot = 5_180_000

    rows: list[dict[str, object]] = []
    # 12 windows: 4 benign, 6 known attacks (across scanning/dos/ddos/password/xss), 2 unseen (ransomware/backdoor)
    specs = [
        ("192.168.1.10", 0, 0, None, "dns", 53, 80, 120, "google.com"),
        ("192.168.1.11", 1, 0, None, "http", 80, 120, 400, "example.org"),
        ("192.168.1.12", 2, 0, None, "ssl", 443, 200, 300, "cdn.cloudflare.com"),
        ("192.168.1.13", 3, 0, None, "dns", 53, 70, 110, None),
        ("192.168.1.20", 4, 1, "scanning", "http", 80, 50, 0, None),
        ("192.168.1.21", 5, 1, "dos", "http", 80, 5000, 100, None),
        ("192.168.1.22", 6, 1, "ddos", "http", 80, 9000, 50, None),
        ("192.168.1.23", 7, 1, "password", "ssh", 22, 300, 300, None),
        ("192.168.1.24", 8, 1, "xss", "http", 80, 400, 200, "bad-xss.biz"),
        ("192.168.1.25", 9, 1, "scanning", "http", 80, 60, 0, None),
        ("192.168.1.30", 10, 1, "ransomware", "smb", 445, 8000, 4000, "qxjzvkwm.xyz"),
        ("192.168.1.31", 11, 1, "backdoor", "ssl", 443, 220, 180, None),
    ]
    uid_i = 0
    for host, s_off, lbl, fam, svc, rp, ob, rb, dns_q in specs:
        slot = base_slot + s_off
        for ev_k in range(4):
            r = dict.fromkeys(CANONICAL, None)
            r.update(
                {
                    "ts": float(slot * w_sec + 10 + ev_k * 20),
                    "uid": f"u{uid_i}",
                    "orig_h": host,
                    "orig_p": 50_000 + uid_i,
                    "resp_h": "8.8.8.8" if lbl == 0 else "192.168.1.99",
                    "resp_p": rp,
                    "proto": "udp" if svc == "dns" else "tcp",
                    "service": svc,
                    "duration": 0.2,
                    "orig_bytes": ob,
                    "resp_bytes": rb,
                    "conn_state": "SF" if lbl == 0 else "S0",
                    "missed_bytes": 0,
                    "orig_pkts": 3,
                    "orig_ip_bytes": ob + 120,
                    "resp_pkts": 2,
                    "resp_ip_bytes": rb + 80,
                    "local_orig": True,
                    "local_resp": lbl == 1,
                    "has_dns": dns_q is not None,
                    "dns_query": dns_q if ev_k == 0 else None,
                    "has_http": svc == "http",
                    "has_ssl": svc == "ssl",
                    "has_weird": False,
                    "label": lbl,
                    "family": fam,
                }
            )
            rows.append(r)
            uid_i += 1

    ev_raw = pl.DataFrame(rows, schema=CANONICAL)
    w, ev, imgs = build_windows_with_images(ev_raw, cfg.data)
    y = np.array(
        [
            names.index(f) if c == "attack" and f in names else (0 if c == "normal" else UNKNOWN)
            for c, f in w.select("category", "family").iter_rows()
        ],
        dtype=np.int64,
    )
    ws = window_set(
        w,
        ev,
        cfg.data.local_networks,
        y,
        rasters=imgs.rasters,
        series=imgs.series,
        periodicity_peak=imgs.periodicity_peak,
    )
    ev_with_wid = ev_raw.with_columns(
        slot=(pl.col("ts") // w_sec).cast(pl.Int64),
    ).with_columns(
        window_id=pl.col("orig_h") + "|" + pl.col("slot").cast(pl.String),
    ).select(["window_id", *CANONICAL])

    proc = tmp_path / "proc"
    proc.mkdir(parents=True, exist_ok=True)
    w.with_columns(pl.lit("val").alias("split")).write_parquet(proc / "windows.parquet")
    ev_with_wid.write_parquet(proc / "events.parquet")

    n_ev = len(event_feature_names())
    n_ctx = len(CONTEXT)
    conn = ConnTransformer(
        n_ev, n_ctx, n_cls, d_model=32, n_layers=1, n_heads=4, ffn=64, dropout=0.0, max_events=cfg.data.max_events,
    ).eval()
    img = TrafficImageCNN(n_classes=n_cls, d_model=32, dropout=0.0).eval()
    fusion = DecoupledFusionModule(
        d_conn=32, d_text_raw=768, d_img=32, d_model=32, n_layers=1, n_heads=4, ffn=64, n_classes=n_cls, dropout=0.0,
    ).eval()
    tier1 = Tier1MLP(n_in=TIER1_N_IN, hidden1=16, hidden2=8, dropout=0.0).eval()
    knn = DeepKNN(k=3, metric="cosine").fit(rng.normal(size=(16, 32)).astype(np.float32))

    tcfg = cfg.model_copy(
        update={
            "paths": cfg.paths.model_copy(
                update={
                    "processed": proc,
                    "checkpoints": tmp_path / "checkpoints",
                    "outputs": tmp_path / "outputs",
                    "logs": tmp_path / "logs",
                }
            )
        }
    )
    scorer = object.__new__(Scorer)
    scorer.cfg = tcfg
    scorer.conn = conn
    scorer.conn_meta = None
    scorer.conn_sha = None
    scorer.text = None
    scorer.tok = None
    scorer.text_sha = None
    scorer.tier1 = tier1
    scorer.tier1_sha = None
    scorer.image = img
    scorer.image_meta = None
    scorer.image_sha = None
    scorer.fusion = fusion
    scorer.fusion_meta = None
    scorer.fusion_sha = None
    scorer.knn = knn
    scorer.rules = RuleSet(rules=[])
    scorer.lru_cache = StringLRUCache(maxsize=1024)
    scorer.cache = {}
    th = Thresholds(
        temperature=1.0,
        theta=0.6,
        tau_m=0.5,
        tau_s=0.8,
        budget=0.02,
        string_extra_budget=0.005,
        validation={"benign_false_escalation": 0.01},
        provenance={"seed": 7},
        gamma_t1=0.05,
        lambda_ood=1.5,
        delta_traffic=0.5,
        delta_text=0.5,
    )
    return tcfg, scorer, th, ws, ev_with_wid


def test_eval_engine_end_to_end_offline(tmp_path, cfg):
    """Exercise scoring, ablations, robustness, probes, efficiency, failure_taxonomy, compare & figures offline."""
    import json

    from trilens.evaluation.ablations import run_ablations
    from trilens.evaluation.compare import run_compare
    from trilens.evaluation.efficiency import run_efficiency
    from trilens.evaluation.failure_analysis import run_failure_taxonomy
    from trilens.evaluation.failures import run_failure_taxonomy as run_failure_alias
    from trilens.evaluation.figures import render_all_figures
    from trilens.evaluation.probes import run_probes
    from trilens.evaluation.robustness import run_robustness
    from trilens.evaluation.scoring import score_window_set

    assert run_failure_alias is run_failure_taxonomy
    tcfg, scorer, th, ws, ev_df = _make_synthetic_eval_fixture(tmp_path, cfg)

    # 1. Unified tri-modal scoring & ablation toggles
    sb = score_window_set(scorer, ws, th, tcfg)
    assert sb.probs_fused.shape == (len(ws), 6) and sb.verdict.shape == (len(ws),)
    sb_no_img = score_window_set(scorer, ws, th, tcfg, use_image=False)
    assert sb_no_img.probs_img is None and np.all(sb_no_img.d_traffic == 0.0)

    # 2. Ablations A0-A10 + A6 OOD comparators
    ab = run_ablations(tcfg, scorer=scorer, th=th, tr=ws, va=ws, te=ws)
    ab_ids = {r["ablation_id"] for r in ab["rows"]}  # type: ignore[index]
    assert {"A0", "A1", "A2", "A3", "A5", "A6a", "A6b", "A6c", "A6d", "A6e", "A9", "A10"}.issubset(ab_ids)
    assert (tcfg.paths.outputs / "eval" / "ablations.csv").is_file()

    # 3. Robustness R1-R6 asserting R6 0.0% flips
    rob = run_robustness(tcfg, scorer=scorer, th=th, va=ws, te=ws, base_ev=ev_df)
    assert rob["r6_max_flip_rate"] == 0.0 and rob["r6_zero_flip_passed"] is True
    assert (tcfg.paths.outputs / "eval" / "robustness.csv").is_file()

    # 4. Controlled Probes X1-X6 asserting X2 beacon separation, X4 0% suppression & X6 0% flips
    pr = run_probes(tcfg, scorer=scorer, th=th, va=ws, base_ev=ev_df)
    assert set(pr["probes"].keys()) == {"X1", "X2", "X3", "X4", "X5", "X6"}  # type: ignore[union-attr]
    assert pr["probes"]["X2"]["metrics"]["periodicity_peak_auroc"] >= 0.80  # type: ignore[index]
    assert pr["probes"]["X2"]["metrics"]["lag90_band_auroc"] >= 0.90  # type: ignore[index]
    assert pr["probes"]["X4"]["metrics"]["attack_suppression_rate"] == 0.0  # type: ignore[index]
    assert pr["probes"]["X6"]["metrics"]["verdict_flip_rate"] == 0.0  # type: ignore[index]
    assert (tcfg.paths.outputs / "eval" / "probes.json").is_file()

    # 5. Efficiency E1-E6 replay benchmark
    eff = run_efficiency(tcfg, scorer=scorer, th=th, te=ws, n_windows=8)
    assert {r["lever"] for r in eff["rows"]} == {  # type: ignore[index]
        "E1_baseline_fp32", "E2_lru_cache", "E3_tier1_skip", "E4_max_len_32", "E5_minilm_text", "E6_dynamic_int8_probe",
    }
    assert (tcfg.paths.outputs / "eval" / "efficiency.csv").is_file()

    # 6. Failure taxonomy 100% coverage per split
    ft = run_failure_taxonomy(tcfg, scorer=scorer, th=th, va=ws, te=ws)
    for split_name, summ in ft["split_summaries"].items():  # type: ignore[union-attr]
        cat_sum = sum(r["count"] for r in ft["rows"] if r["split"] == split_name)  # type: ignore[index]
        assert cat_sum == summ["total_errors"]
    assert (tcfg.paths.outputs / "eval" / "failure_taxonomy.csv").is_file()

    # 7. Compare summary + generalization gap (with valid synthetic metrics.json + calibration + risk_coverage)
    import polars as pl

    from trilens.evaluation.calibration import ece_table
    from trilens.evaluation.costs import selective_risk_coverage_sweep
    from trilens.evaluation.results import (
        CalibrationResult,
        EvaluationResult,
        Interval,
        LatencyResult,
        Percentiles,
        StringsResult,
        StringSystemResult,
        SystemResult,
    )

    iv = lambda v: Interval(value=v, ci_low=max(0.0, v - 0.01), ci_high=min(1.0, v + 0.01))  # noqa: E731
    civ = lambda v: Interval(value=v, ci_low=max(0.0, v - 10.0), ci_high=v + 10.0)  # noqa: E731
    sys_tri = SystemResult(
        system="TriLens (tri-modal + Tier 0/1)",
        known_macro_f1=iv(0.93), unknown_to_normal_leakage=iv(0.08), benign_false_escalation=iv(0.015),
        heldout_service_false_escalation=iv(0.01), known_attack_missed=iv(0.02),
        unknown_named_as_known_family=iv(0.10), known_attack_named_correctly=iv(0.91),
        cost_per_1000=civ(220.0), cost_s1_per_1000=civ(220.0), cost_s0_per_1000=civ(240.0),
        escalations_per_1000=civ(180.0), ood_auroc_heldout=iv(0.92),
        verdicts={"normal": 8, "malicious": 2, "anomalous": 2},
    )
    sys_hgb = SystemResult(
        system="HGB on window aggregates (same procedure)",
        known_macro_f1=iv(0.88), unknown_to_normal_leakage=iv(0.35), benign_false_escalation=iv(0.018),
        heldout_service_false_escalation=iv(0.02), known_attack_missed=iv(0.05),
        unknown_named_as_known_family=iv(0.20), known_attack_named_correctly=iv(0.85),
        cost_per_1000=civ(620.0), cost_s1_per_1000=civ(620.0), cost_s0_per_1000=civ(640.0),
        escalations_per_1000=civ(140.0), ood_auroc_heldout=iv(0.78),
        verdicts={"normal": 9, "malicious": 2, "anomalous": 1},
    )
    ev_res = EvaluationResult(
        git_sha="deadbeef", config_hash="01234567", seed=7, python="3.14.7", platform="test",
        libs={"torch": "2.14"}, utc="2026-11-23T00:00:00+00:00", split="report_test", windows=len(ws),
        thresholds=th, systems=[sys_tri, sys_hgb], paired={"leakage_diff": Interval(value=-0.27, ci_low=-0.35, ci_high=-0.19)},
        calibration={
            "before calibration (raw)": CalibrationResult(ece_equal_width=0.06, ece_equal_mass=0.05, items=10),
            "after calibration (T=1.000)": CalibrationResult(ece_equal_width=0.02, ece_equal_mass=0.02, items=10),
        },
        strings=StringsResult(
            items=100, train_items=2500, dga_test_families_heldout=True,
            systems={"ModernBERT + LoRA": StringSystemResult(auroc=iv(0.96), f1_at_0_5=iv(0.92), precision_at_0_5=0.93, recall_at_0_5=0.91, accuracy_by_source={"dns": 0.94})},
        ),
        latency=LatencyResult(
            windows=12, conn_ms=Percentiles(p50=1.0, p95=2.0, max=3.0),
            strings_ms=Percentiles(p50=2.0, p95=4.0, max=5.0),
            window_total_ms=Percentiles(p50=3.0, p95=6.0, max=8.0),
            threads=4, machine="test", peak_rss_mb=128.0, note="synthetic",
        ),
        seconds=0.1,
    )
    eval_dir = tcfg.paths.outputs / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    (eval_dir / "metrics.json").write_text(ev_res.model_dump_json(indent=1), encoding="utf-8")
    _, tb = ece_table(np.linspace(0.2, 0.95, 10), np.array([0, 0, 1, 0, 1, 1, 1, 1, 1, 1]), 5, "width")
    tb.with_columns(pl.lit("before").alias("which"), pl.lit("width").alias("scheme")).write_csv(eval_dir / "calibration_bins_before.csv")
    tb.with_columns(pl.lit("after").alias("which"), pl.lit("width").alias("scheme")).write_csv(eval_dir / "calibration_bins_after.csv")
    selective_risk_coverage_sweep(ws.y, sb.probs_fused, ws.y, sb.probs_fused, tcfg.cost_scenarios).write_csv(eval_dir / "risk_coverage.csv")

    comp = run_compare(tcfg)
    assert "targets" in comp and (eval_dir / "comparison_summary.json").is_file()
    assert (eval_dir / "generalization_gap.csv").is_file()

    # 8. Publication figures rendered from real outputs
    figs = render_all_figures(tcfg)
    for key in ("fig2_trust_calibration_cost", "fig3_robustness_monitoring", "fig4_beacon_conflict_probes"):
        p = tmp_path / "outputs" / "figures" / f"{key}.png"
        assert p.is_file() and p.stat().st_size > 2000, (key, figs[key])
    assert json.loads((tcfg.paths.outputs / "eval" / "probes.json").read_text(encoding="utf-8"))["total_probes"] == 6
