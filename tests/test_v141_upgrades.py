"""Regression and edge-case tests for all TriLens v1.4.1 zero-unseal audit upgrades."""

from __future__ import annotations

import inspect
import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from trilens.data.dataset import UNKNOWN, WindowSet
from trilens.data.windows import CONTEXT
from trilens.evaluation import evaluate as eval_mod
from trilens.evaluation import failure_analysis, fair_comparison
from trilens.evaluation.robustness import (
    _build_order_preserving_ip_map,
    _recompute_context_from_perturbed_events,
)
from trilens.evaluation.workbook_experiments import simulate_analyst_queue
from trilens.monitoring.monitor import RUNBOOK_ACTIONS, calibrate_site_from_verdicts, run_drift_simulation
from trilens.pipeline.demo import (
    _LazyRetriever,
    _scrub_ips_in_text,
    pseudonymize_host_ip,
    pseudonymize_verdict,
)
from trilens.pipeline.feedback import (
    FeedbackRecord,
    FeedbackRetrainReport,
    _stratified_cv_logistic_head,
    simulate_retrain,
)
from trilens.pipeline.rules import Rule, RuleSet, load_rules, match
from trilens.pipeline.verdict import Evidence, PerViewScores, Provenance, Verdict, Views, cannot_assess
from trilens.retrieval.evidence import BENCHMARK_25_WINDOWS, render_counterfactual_hint
from trilens.ui.app import build_host_hour_rollup, evaluate_monitoring_status

PROV = Provenance(config_hash="404bae16586b59c3", git_sha="0000000")


def _make_verdict(
    *,
    wid: str = "192.168.10.42|5800000",
    host: str = "192.168.10.42",
    verdict: str = "anomalous",
    reason: str = "views_disagree",
    prio: float = 0.85,
    vid: str = "11111111-2222-4333-8444-555555555555",
) -> Verdict:
    probs = {"normal": 0.90, "scanning": 0.10}
    return Verdict(
        verdict_id=vid,
        severity_id=3 if verdict == "anomalous" else (4 if verdict == "malicious" else 1),
        window_id=wid,
        host=host,
        start_time=1_740_000_000.0,
        end_time=1_740_000_300.0,
        verdict=verdict,  # type: ignore[arg-type]
        reasons=[reason],  # type: ignore[list-item]
        family="scanning" if verdict == "malicious" else None,
        tactic="TA0043 Reconnaissance" if verdict == "malicious" else None,
        confidence=prio if verdict != "normal" else 0.90,
        class_probability=0.90
        if (verdict == "normal" or (verdict == "malicious" and reason == "attack_above_tau_m"))
        else None,
        review_priority=prio if verdict == "anomalous" else None,
        views=Views(conn=True, strings=True, image=True),
        evidence=Evidence(
            class_probs=probs,
            per_view=PerViewScores(
                conn_probs=probs,
                text_malicious_prob=0.96,
                disagreement_traffic=0.04,
                disagreement_text=0.85,
                disagreement_score=0.85,
                dissenting_view="strings",
            ),
            ood_knn_distance=0.22,
            ood_energy=-1.8,
            tier_reached=2,
            string_score=0.96,
            top_strings=["[dns] xq9k2m7v4p1n.biz"],
            n_events=45,
            n_events_scored=45,
            distinct_peers=4,
            summary=f"Host {host} escalated due to string disagreement.",
            counterfactual_hint=f"Removing suspicious string for {host} lowers disagreement.",
        ),
        provenance=PROV,
    )


def test_tier0_token_boundary_blocks_hydrasync_fp_and_preserves_true_tools():
    """[NEW-1]: Token-boundary matching stops HydraSync-BackupAgent FP while preserving real scanner/exploit UAs."""
    rules = load_rules()
    benign_uas = [
        "[ua] HydraSync-BackupAgent/2.1",
        "[ua] MyHydra/1.0",
        "[ua] SuperMedusaBackup/3.0",
        "[ua] PatatorClientX/1.0",
        "[ua] niktoviewer/2.0",
        "[ua] sqlmapper-docs/1.0",
        "[ua] Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
    ]
    for ua in benign_uas:
        assert match(rules, [ua], "192.168.10.20") == [], f"Unexpected FP on benign UA: {ua}"

    positive_cases = [
        ("[ua] Hydra/9.4", "R002", "password", "TA0006 Credential Access"),
        ("[ua] THC-Hydra", "R002", "password", "TA0006 Credential Access"),
        ("[ua] Hydra v9.1", "R002", "password", "TA0006 Credential Access"),
        ("[ua] sqlmap/1.7", "R003", "injection", "TA0001 Initial Access"),
        ("[ua] sqlmap_v1.4", "R003", "injection", "TA0001 Initial Access"),
        ("[ua] Nikto/2.1.6", "R001", "scanning", "TA0043 Reconnaissance"),
        ("[ua] Mozilla/5.0 (compatible; Nmap Scripting Engine)", "R001", "scanning", "TA0043 Reconnaissance"),
        ("[ua] w3af.org", "R003", "injection", "TA0001 Initial Access"),
    ]
    for ua, exp_id, exp_fam, exp_tac in positive_cases:
        hits = match(rules, [ua], "192.168.10.20")
        assert [r.id for r in hits] == [exp_id], f"Failed match for {ua}: {hits}"
        assert hits[0].family_hint == exp_fam and hits[0].tactic == exp_tac

    by_id = {r.id: r for r in rules.rules}
    assert "proactive scanner-ua rule" in by_id["R001"].rationale.lower()


def test_tier0_severity_ordering_prevents_nikto_plus_sqlmap_downgrade():
    """[NEW-3]: Compound Nikto + sqlmap reports injection (TA0001) first; R004 > R003 > R002 > R001; A001 overrides all."""
    rules = load_rules()
    hits_ns = match(rules, ["[ua] Nikto/2.1.6", "[ua] sqlmap/1.7"], "192.168.10.20")
    assert [r.id for r in hits_ns] == ["R003", "R001"]
    assert hits_ns[0].family_hint == "injection" and hits_ns[0].tactic == "TA0001 Initial Access"

    hits_nh = match(rules, ["[ua] Nikto/2.1.6", "[ua] Hydra/9.4"], "192.168.10.20")
    assert [r.id for r in hits_nh] == ["R002", "R001"]
    assert hits_nh[0].family_hint == "password"

    hits_all = match(
        rules,
        ["[ua] Nikto/2.1.6", "[ua] Hydra/9.4", "[ua] sqlmap/1.7", "[uri] /api?x=%00"],
        "192.168.10.20",
    )
    assert [r.id for r in hits_all] == ["R004", "R003", "R002", "R001"]

    # Allowlist host rule ALWAYS sorts before every malicious rule
    custom = RuleSet(
        rules=[
            *rules.rules[:-2],
            Rule(
                id="A001",
                action="normal",
                field="host",
                match_mode="exact",
                contains=["192.168.10.20"],
                rationale="vetted",
            ),
        ]
    )
    hits_allow = match(custom, ["[ua] sqlmap/1.7", "[uri] /api?x=%00"], "192.168.10.20")
    assert hits_allow[0].id == "A001" and hits_allow[0].action == "normal"


def test_failure_taxonomy_default_never_reads_sealed_test_and_reuses_committed(tmp_path, cfg, monkeypatch):
    """Default run_failure_taxonomy(include_sealed=False) must NEVER call load_windows for sealed_test."""
    eval_dir = tmp_path / "eval"
    eval_dir.mkdir(parents=True)
    # Seed a fake sealed_receipt + committed failure_taxonomy.json with sealed_test rows
    (eval_dir / "sealed_receipt.json").write_text("{}", encoding="utf-8")
    committed = {
        "rows": [
            {
                "split": "sealed_test",
                "category": "ood_knn_fp",
                "count": 93,
                "share_of_errors": 0.45,
                "share_of_split": 0.025,
                "linked_action": "site onboarding",
            }
        ],
        "split_summaries": {"sealed_test": {"total_errors": 93, "total_windows": 3604}},
    }
    (eval_dir / "failure_taxonomy.json").write_text(json.dumps(committed), encoding="utf-8")

    def _forbid_sealed(_cfg, split_names, **_kw):
        if "sealed_test" in split_names:
            raise AssertionError("sealed_test must NEVER be loaded when include_sealed=False!")
        raise RuntimeError("unexpected load_windows call")

    monkeypatch.setattr(failure_analysis, "load_windows", _forbid_sealed)
    monkeypatch.setattr(
        failure_analysis,
        "score_window_set",
        lambda *_a, **_kw: None,
    )
    monkeypatch.setattr(
        failure_analysis,
        "categorize_split_errors",
        lambda split_name, ws, _sb, _th: ([], {"total_errors": 0, "total_windows": len(ws)}),
    )

    dummy_meta = pl.DataFrame({"window_id": ["h1|1"], "orig_h": ["192.168.1.1"], "slot": [1]})
    dummy_ws = WindowSet(
        meta=dummy_meta,
        events=[np.zeros((1, 96), dtype=np.float32)],
        context=np.zeros((1, 6), dtype=np.float32),
        y=np.array([0]),
    )
    tcfg = cfg.model_copy(
        update={"paths": cfg.paths.model_copy(update={"outputs": tmp_path, "processed": tmp_path})}
    )
    res = failure_analysis.run_failure_taxonomy(
        tcfg,
        scorer=object(),  # type: ignore[arg-type]
        th=object(),  # type: ignore[arg-type]
        va=dummy_ws,
        te=dummy_ws,
        include_sealed=False,
    )
    assert res["sealed_status"] == "reused_committed_sealed"
    assert res["sealed_test_touched"] is False
    assert "sealed_test" in res["split_summaries"]  # type: ignore[operator]
    assert any(r["split"] == "sealed_test" and r["count"] == 93 for r in res["rows"])  # type: ignore[union-attr]


def test_exp3_reserved_unknown_lane_prevents_all_escalated_starvation():
    """Exp #3: 50% reserved-unknown-lane rescues anomalous unknown episodes starved by high-priority malicious alerts."""
    n_mal = 25
    n_unk = 10
    n = n_mal + n_unk
    meta = pl.DataFrame(
        {
            "window_id": [f"10.0.0.{i}|{1000 + i * 20}" for i in range(n)],
            "orig_h": [f"10.0.0.{i}" for i in range(n)],
            "slot": [1000 + i * 20 for i in range(n)],
        }
    )
    y = np.array([1] * n_mal + [UNKNOWN] * n_unk, dtype=np.int64)
    verdicts = np.array(["malicious"] * n_mal + ["anomalous"] * n_unk, dtype=object)
    # All malicious alerts outrank anomalous deferrals (1.0 vs 0.85)
    priorities = np.array([1.0] * n_mal + [0.85] * n_unk, dtype=np.float64)
    ws = WindowSet(
        meta=meta,
        events=[np.zeros((1, 96), dtype=np.float32) for _ in range(n)],
        context=np.zeros((n, 6), dtype=np.float32),
        y=y,
    )
    res = simulate_analyst_queue(ws, verdicts, priorities, capacities=(20,), queue_scope="all_escalated")
    k20 = res["by_capacity"]["K_20"]  # type: ignore[index]
    assert k20["host_hour_episode_priority"]["unique_unknown_episodes_caught"] == 0
    assert k20["reserved_unknown_lane_episode_priority"]["unique_unknown_episodes_caught"] == 10
    assert k20["reserved_unknown_lane_window_priority"]["unique_unknown_episodes_caught"] == 10


def test_retrieval_benchmark_no_anomalous_leakage_and_qualified_counterfactuals():
    """W17/W18 anomalous cases must not leak ground-truth family/tactic; counterfactuals qualify contributory gates."""
    anomalous_cases = [c for c in BENCHMARK_25_WINDOWS if c.verdict == "anomalous"]
    assert len(anomalous_cases) >= 8
    for c in anomalous_cases:
        assert c.family is None, f"Anomalous benchmark case {c.case_id} leaked family={c.family}"
        assert c.tactic is None, f"Anomalous benchmark case {c.case_id} leaked tactic={c.tactic}"

    cf_ood = render_counterfactual_hint(
        verdict="anomalous",
        reasons=["ood_knn"],
        family=None,
        p_normal=0.12,
        theta=0.5,
        tau_m=0.95,
        ood_knn_distance=0.45,
        lambda_ood=0.26,
        disagreement_score=0.05,
        dissenting_view=None,
        top_strings=[],
        rule_ids=[],
    )
    assert "contributory" in cf_ood.lower() and len(cf_ood) <= 300

    cf_multi = render_counterfactual_hint(
        verdict="anomalous",
        reasons=["views_disagree"],
        family=None,
        p_normal=0.95,
        theta=0.5,
        tau_m=0.95,
        ood_knn_distance=0.10,
        lambda_ood=0.26,
        disagreement_score=0.88,
        dissenting_view="strings",
        top_strings=["[dns] bad1.biz", "[dns] bad2.biz"],
        rule_ids=[],
    )
    assert "contributory" in cf_multi.lower() and "other strings" in cf_multi.lower() and len(cf_multi) <= 300


def test_robustness_recompute_all_6_context_columns_zero_cliff(cfg):
    """R1/R5 context helper recomputes all 6 CONTEXT columns accurately without L0->L1 cliff."""
    base_ev = pl.DataFrame(
        {
            "window_id": ["h1|1"] * 4,
            "ts": [100.0, 110.0, 130.0, 160.0],
            "orig_h": ["192.168.1.5"] * 4,
            "resp_h": ["1.1.1.1", "2.2.2.2", "3.3.3.3", "4.4.4.4"],
            "resp_p": [80, 443, 53, 8080],
            "orig_p": [50001, 50002, 50003, 50004],
            "dns_query": ["a.example.com", "b.example.com", None, None],
            "http_uri": [None, None, "/index", None],
            "http_host": [None, None, None, None],
            "http_user_agent": [None, None, None, "Mozilla/5.0"],
            "ssl_server_name": [None, None, None, None],
            "ssl_subject": [None, None, None, None],
            "weird_name": [None, None, None, None],
        }
    )
    orig_ctx = np.log1p(np.array([[4.0, 4.0, 4.0, 4.0, 60.0, 4.0]], dtype=np.float32))
    te = WindowSet(
        meta=pl.DataFrame({"window_id": ["h1|1"]}),
        events=[np.zeros((4, 96), dtype=np.float32)],
        context=orig_ctx,
        y=np.array([0]),
    )
    # 0% perturbation -> exact identity across all 6 columns
    ctx_same = _recompute_context_from_perturbed_events(base_ev, base_ev, te, cfg)
    assert ctx_same.shape == (1, len(CONTEXT))
    assert np.allclose(ctx_same, orig_ctx, atol=1e-5)

    # 50% dropout (keep first 2 rows) -> all 6 columns drop cleanly!
    sub = base_ev.head(2)
    ctx_drop = _recompute_context_from_perturbed_events(sub, base_ev, te, cfg)
    expected = np.log1p(np.array([[2.0, 2.0, 2.0, 2.0, 10.0, 2.0]], dtype=np.float32))
    assert np.allclose(ctx_drop, expected, atol=1e-5)


def test_monitoring_runbook_and_feedback_cv_gate():
    """Runbook drops stale MiniLM/INT8 advice; stratified CV handles normal + tiny edge cases cleanly."""
    rb = RUNBOOK_ACTIONS["tier2_latency_p95_ms"].lower()
    assert "minilm" not in rb and "int8" not in rb
    assert "--disable-text" in rb and "max_events" in rb

    # Linearly separable synthetic embeddings -> 3-fold CV lowers OOF loss and hits high accuracy
    rng = np.random.default_rng(7)
    x_pos = rng.normal(loc=1.5, scale=0.3, size=(9, 8))
    x_neg = rng.normal(loc=-1.5, scale=0.3, size=(12, 8))
    x = np.vstack([x_pos, x_neg])
    y = np.array([1.0] * 9 + [0.0] * 12)
    cv = _stratified_cv_logistic_head(x, y, n_splits=3, seed=7)
    assert cv["cv_folds"] == 3
    assert cv["cv_oof_loss_after"] < cv["cv_oof_loss_before"]  # type: ignore[operator]
    assert cv["cv_oof_accuracy"] >= 0.90  # type: ignore[operator]

    # Tiny edge case (only 1 positive -> cv_folds=0, no crash)
    cv_tiny = _stratified_cv_logistic_head(x[:10], np.array([1.0] + [0.0] * 9), n_splits=3, seed=7)
    assert cv_tiny["cv_folds"] == 0 and cv_tiny["cv_oof_loss_after"] is None

    # Validate FeedbackRetrainReport accepts new CV & benign-FPR regression gate fields
    rep = FeedbackRetrainReport(
        simulated_utc="2026-11-25T00:00:00+00:00",
        feedback_records_seen=10,
        reservoir_capacity=400,
        reservoir_selected=10,
        used_synthetic_demo_records=False,
        simulated_ledger_total=9060,
        ledger_cap=10000,
        ledger_compliant=True,
        release_checkpoints_mutated=False,
        action_counts={"confirm": 5},
        label_counts={"benign": 5},
        simulated_head_loss_before=0.6931,
        simulated_head_loss_after=0.2552,
        cv_folds=3,
        cv_oof_loss_before=0.6931,
        cv_oof_loss_after=0.3100,
        cv_oof_accuracy=0.92,
        benign_fpr_gate_n_windows=200,
        benign_fpr_before=0.015,
        benign_fpr_after=0.015,
        benign_fpr_delta=0.0,
        benign_fpr_gate_max_delta=0.005,
        benign_fpr_gate_passed=True,
        shadow_promotion_allowed=True,
        note="ok",
    )
    assert rep.benign_fpr_gate_passed is True and rep.shadow_promotion_allowed is True


def test_pseudonymize_ips_zero_model_impact_and_lazy_retriever(cfg, monkeypatch):
    """Display IP pseudonymization is deterministic with zero score change; _LazyRetriever defers load."""
    v = _make_verdict()
    p1 = pseudonymize_verdict(v)
    p2 = pseudonymize_verdict(v)
    exp_pseudo = pseudonymize_host_ip("192.168.10.42")
    assert exp_pseudo.startswith("host-") and len(exp_pseudo) == 13
    assert p1.host == exp_pseudo and p2.host == exp_pseudo
    assert p1.window_id == f"{exp_pseudo}|5800000"
    assert "192.168.10.42" not in (p1.evidence.summary if p1.evidence else "")
    assert "192.168.10.42" not in (p1.evidence.counterfactual_hint or "" if p1.evidence else "")
    # Zero model/score impact
    assert p1.verdict == v.verdict and p1.reasons == v.reasons and p1.confidence == v.confidence
    assert p1.review_priority == v.review_priority
    assert p1.evidence is not None and v.evidence is not None
    assert p1.evidence.ood_knn_distance == v.evidence.ood_knn_distance
    assert p1.evidence.class_probs == v.evidence.class_probs

    # Cannot-assess verdict without host passes through unchanged
    ca = cannot_assess("malformed_input", "truncated", PROV)
    assert pseudonymize_verdict(ca) == ca

    # _LazyRetriever does not instantiate until retrieve_for_window is called
    calls = {"n": 0}

    class _DummyRet:
        def retrieve_for_window(self, **_kw):
            return ["HIT"]

    def _fake_load(_cfg):
        calls["n"] += 1
        return _DummyRet()

    monkeypatch.setattr("trilens.pipeline.demo._try_load_retriever", _fake_load)
    lazy = _LazyRetriever(cfg)
    assert calls["n"] == 0 and lazy.is_loaded is False
    assert lazy.retrieve_for_window(k=3) == ["HIT"]
    assert calls["n"] == 1 and lazy.is_loaded is True
    assert lazy.retrieve_for_window(k=3) == ["HIT"]
    assert calls["n"] == 1  # cached!


def test_ui_host_hour_rollup_and_real_latency_monitoring(tmp_path, cfg):
    """Host x hour rollup groups repeated escalated windows; monitoring observes real per-window latencies."""
    v1 = _make_verdict(
        wid="192.168.10.42|5800000",
        host="192.168.10.42",
        verdict="anomalous",
        prio=0.72,
        vid="11111111-1111-4111-8111-111111111111",
    )
    v2 = _make_verdict(
        wid="192.168.10.42|5800003",
        host="192.168.10.42",
        verdict="malicious",
        reason="tier0_rule",
        prio=1.0,
        vid="22222222-2222-4222-8222-222222222222",
    )
    v3 = _make_verdict(
        wid="192.168.10.99|5800001",
        host="192.168.10.99",
        verdict="normal",
        reason="normal_above_theta",
        prio=0.99,
        vid="33333333-3333-4333-8333-333333333333",
    )
    rollup = build_host_hour_rollup([v1, v2, v3], window_seconds=300)
    assert len(rollup) == 1
    assert rollup[0]["host"] == "192.168.10.42"
    assert rollup[0]["windows"] == 2 and rollup[0]["malicious"] == 1 and rollup[0]["anomalous"] == 1
    assert rollup[0]["top_verdict"] == "malicious"

    # Real latencies passed into evaluate_monitoring_status populate tier2_latency_p95_ms
    bl_path = tmp_path / "site_baseline.json"
    batch_25 = [
        _make_verdict(
            wid=f"192.168.10.5|{5800000 + i}",
            host="192.168.10.5",
            verdict="normal",
            reason="normal_above_theta",
            vid=f"{i:08x}-1111-4111-8111-111111111111",
        )
        for i in range(25)
    ]
    calibrate_site_from_verdicts(batch_25, bl_path, "clinic", latencies_ms=[15.0] * 25)
    tcfg = cfg.model_copy(
        update={
            "monitoring": cfg.monitoring.model_copy(update={"baseline_file": bl_path}),
            "paths": cfg.paths.model_copy(update={"outputs": tmp_path}),
        }
    )
    rep = evaluate_monitoring_status(tcfg, batch_25, latencies_ms=[42.5] * 25)
    assert rep is not None
    sig6 = next(s for s in rep.signals if s.signal == "tier2_latency_p95_ms")
    assert sig6.value == pytest.approx(42.5, abs=0.1)


def test_fair_comparison_and_fill_structural_guards():
    """Verify Selective Switch enforces disagreement pool & summary gate, and fill.py uses exact specificity key."""
    fc_src = inspect.getsource(fair_comparison)
    assert "allow_disagreement_fallback=False" in fc_src
    assert "selective_switch_preserves_beacons" in fc_src

    fill_src = Path("tools/report/fill.py").read_text(encoding="utf-8")
    assert "specificity_verdict_unchanged_when_reason_absent" in fill_src
    assert "specificity_verdict_unchanged_when_absent" not in fill_src
    assert "conn_s*_epochs.csv" in fill_src
    assert "0.053" not in fill_src
    assert "(11/12; 1 inv: `ua_hydra`" not in fill_src
    assert "supp=0.0%" not in fill_src
    assert "flips=0.0%" not in fill_src


def test_r6_order_preserving_ip_map_bijective_and_lexically_monotone():
    """R6 IP renumbering must be strictly bijective (0 collisions) and lexically order-preserving at scale."""
    import ipaddress

    local_nets = ["10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16"]
    priv_ips = [f"192.168.{i // 254}.{(i % 254) + 1}" for i in range(600)]
    pub_ips = [f"8.{8 + (i // 60000)}.{(i // 254) % 250}.{(i % 254) + 1}" for i in range(2500)]
    all_ips = sorted(set(priv_ips + pub_ips))

    mapping = _build_order_preserving_ip_map(all_ips, local_nets)
    assert len(mapping) == len(all_ips)
    assert len(set(mapping.values())) == len(all_ips), "IP renumbering map had collisions!"

    parsed_nets = [ipaddress.ip_network(n, strict=False) for n in local_nets]
    priv_mapped = [mapping[ip] for ip in sorted(set(priv_ips))]
    pub_mapped = [mapping[ip] for ip in sorted(set(pub_ips))]
    # Strict lexical ordering preserved within private and public partitions
    assert priv_mapped == sorted(priv_mapped)
    assert pub_mapped == sorted(pub_mapped)
    # Valid IPv4 + private/public partition strictly preserved
    assert all(any(ipaddress.ip_address(m) in net for net in parsed_nets) for m in priv_mapped)
    assert all(not any(ipaddress.ip_address(m) in net for net in parsed_nets) for m in pub_mapped)


def test_pseudonymize_ips_scrubs_cannot_assess_top_strings_ipv6_and_custom_salt(monkeypatch):
    """--pseudonymize-ips scrubs raw IPs across top_strings, companion_warnings, cannot_assess detail, and IPv6."""
    # 1. top_strings & companion_warnings containing raw IPv4 host & peer IPs
    v = _make_verdict(wid="192.168.10.42|5800000", host="192.168.10.42")
    assert v.evidence is not None
    v_with_ips = v.model_copy(
        update={
            "evidence": v.evidence.model_copy(
                update={
                    "top_strings": [
                        "[uri] 192.168.10.42/login?src=192.168.10.42&peer=10.20.30.40",
                        "[ua] Nikto/2.1.6",
                    ],
                    "companion_warnings": ["http.log row from 192.168.10.42 truncated"],
                }
            )
        }
    )
    pv = pseudonymize_verdict(v_with_ips)
    dumped = pv.model_dump_json()
    assert "192.168.10.42" not in dumped
    assert "10.20.30.40" not in dumped
    assert "Nikto/2.1.6" in dumped  # version numbers must NOT be mangled

    # 2. cannot_assess no_local_hosts scrubs observed public CIDR while preserving static RFC1918 guidance
    ca = cannot_assess(
        "no_local_hosts",
        "pub: 0% local host coverage — observed e.g. 143.88.0.0/16; 0/5 matched ['10.0.0.0/8', '192.168.0.0/16']",
        PROV,
    )
    pca = pseudonymize_verdict(ca)
    assert pca.detail is not None
    assert "143.88.0.0/16" not in pca.detail
    assert "net-" in pca.detail
    assert "10.0.0.0/8" in pca.detail and "192.168.0.0/16" in pca.detail

    # 3. IPv6 local host scrubbed cleanly
    v6 = _make_verdict(wid="fd12:3456:789a::42|5800000", host="fd12:3456:789a::42")
    pv6 = pseudonymize_verdict(v6)
    assert "fd12:3456" not in pv6.model_dump_json()
    assert pv6.host is not None and pv6.host.startswith("host-")

    # 4. TRILENS_PSEUDONYM_SALT env var customizes pseudonym deterministically
    default_p = pseudonymize_host_ip("192.168.10.42")
    monkeypatch.setenv("TRILENS_PSEUDONYM_SALT", "clinic-secret-salt-2026")
    salted_p = pseudonymize_host_ip("192.168.10.42")
    assert salted_p != default_p and salted_p.startswith("host-")
    assert _scrub_ips_in_text(
        "host 192.168.10.42 at 2026-11-25T19:23:11+00:00", "clinic-secret-salt-2026"
    ).endswith("2026-11-25T19:23:11+00:00")


def test_feedback_benign_fpr_gate_is_apples_to_apples_and_catches_new_fp(tmp_path, cfg, monkeypatch):
    """Shadow benign-FPR gate compares base vs (base | shadow_head), catching new FPs even if base had a different FP."""
    fb_file = tmp_path / "feedback.jsonl"
    recs = [
        FeedbackRecord(
            verdict_id=f"vid-0000000{i}",
            window_id=f"10.0.0.1|{100 + i}",
            analyst_action="confirm" if i < 4 else "reject",
            corrected_label="benign" if i >= 4 else "scanning",
            timestamp_utc="2026-11-25T00:00:00+00:00",
        )
        for i in range(8)
    ]
    fb_file.write_text("\n".join(r.model_dump_json() for r in recs) + "\n", encoding="utf-8")

    # 8 training vectors (4 pos near +2, 4 neg near -2)
    rng = np.random.default_rng(7)
    x_tr = np.vstack([rng.normal(2.0, 0.1, size=(4, 4)), rng.normal(-2.0, 0.1, size=(4, 4))])
    y_tr = np.array([1.0] * 4 + [0.0] * 4)

    # 200 gate benign windows: window 0 already escalated by frozen baseline (0.5%),
    # while windows 1 & 2 look positive (+2.0) to the shadow head -> combined FPR jumps 0.5% -> 1.5% (+1.0% > +0.5% FAIL!)
    gate_emb = rng.normal(-2.0, 0.1, size=(200, 4))
    gate_emb[1] = np.array([2.0, 2.0, 2.0, 2.0])
    gate_emb[2] = np.array([2.0, 2.0, 2.0, 2.0])
    gate_base_esc = np.zeros(200, dtype=bool)
    gate_base_esc[0] = True

    monkeypatch.setattr(
        "trilens.pipeline.feedback._extract_frozen_feedback_embeddings",
        lambda *_a, **_kw: (x_tr, y_tr, "mock_z_fused", 8, 0, gate_emb, gate_base_esc),
    )
    tcfg = cfg.model_copy(update={"paths": cfg.paths.model_copy(update={"outputs": tmp_path})})
    rep = simulate_retrain(tcfg, feedback_path=fb_file, out_path=tmp_path / "retrain.json", scorer=object())
    assert rep.benign_fpr_before == pytest.approx(0.005, abs=1e-4)
    assert rep.shadow_head_benign_fpr == pytest.approx(0.01, abs=1e-4)
    assert rep.benign_fpr_after == pytest.approx(0.015, abs=1e-4)  # union of idx 0, 1, 2 -> 3/200
    assert rep.benign_fpr_delta == pytest.approx(0.01, abs=1e-4)
    assert rep.benign_fpr_gate_passed is False
    assert rep.shadow_promotion_allowed is False


def test_monitor_drift_sim_exercises_both_signal5_and_signal6_probes(tmp_path, cfg):
    """run_drift_simulation verifies BOTH Signal #5 (feedback_override_rate) and Signal #6 (tier2_latency_p95_ms)."""
    if (
        not (cfg.paths.processed / "windows.parquet").is_file()
        or not (cfg.paths.checkpoints / "release" / "manifest.json").is_file()
    ):
        pytest.skip("processed data or release checkpoints absent")
    tcfg = cfg.model_copy(update={"paths": cfg.paths.model_copy(update={"outputs": tmp_path})})
    res = run_drift_simulation(tcfg, out_dir=tmp_path, seed=7)
    assert res.passed_sla is True
    assert res.false_alerts_regime1 == 0
    assert res.latency_spike_probe is not None and res.latency_spike_probe["passed"] is True
    assert res.latency_spike_probe["clean_level"] == "ok"
    assert res.latency_spike_probe["warn_level"] == "warning"
    assert res.latency_spike_probe["crit_level"] == "critical"
    assert res.feedback_override_probe is not None and res.feedback_override_probe["passed"] is True
    assert res.feedback_override_probe["clean_level"] == "ok"
    assert res.feedback_override_probe["warn_level"] == "warning"
    assert res.feedback_override_probe["crit_level"] == "critical"


def test_evaluate_all_default_never_touches_sealed_or_uwf():
    """Verify evaluate_all defaults repro_sealed=False and propagates it to evaluate() and run_failure_taxonomy()."""
    sig = inspect.signature(eval_mod.evaluate_all)
    assert sig.parameters["repro_sealed"].default is False
    src = inspect.getsource(eval_mod.evaluate_all)
    assert "refresh_sealed=repro_sealed" in src
    assert "include_sealed=repro_sealed" in src
    assert 'load_windows(cfg, ("sealed_test",)' not in src
    assert "scan_uwf(" not in src
