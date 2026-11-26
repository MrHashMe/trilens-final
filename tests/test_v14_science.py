"""Unit and scientific invariant tests for TriLens v1.4 Stage-B1 evaluation fixes and Workbook Experiments.

Covers every P0/P1 math & audit fix from v1.4 plus all 4 non-sealed Workbook Experiments (#9, #3, #8, #12),
LF newline discipline on evaluation CSVs, and strict zero-sealed-contamination invariants.
"""

from __future__ import annotations

import csv
import hashlib
import inspect
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from trilens.data.dataset import UNKNOWN, WindowSet, verify_sealed_receipt
from trilens.evaluation import evaluate as eval_mod
from trilens.evaluation.evaluate import _max_prob_rule, _run_efficiency_subprocess, evaluate, evaluate_all
from trilens.evaluation.fair_comparison import empirical_mixture_quantiles
from trilens.evaluation.multiseed_eval import MULTISEED_CSV_COLUMNS
from trilens.evaluation.workbook_experiments import (
    causal_same_host_history_features,
    cost_ratio_frontier_grid,
    shuffle_strings_within_prefix_length_matched,
    simulate_analyst_queue,
)
from trilens.pipeline.triage import _largest_threshold
from trilens.utils.config import load_config

EXPECTED_TEST_ACCESS_LINES = 50
EXPECTED_TEST_ACCESS_SHA256 = "C399443B25EA0F16DDFD3BFD1277EF5D6B0A29DE465F94A5F52B9050108238C8"


def _eval_dir() -> Path:
    return load_config().paths.outputs / "eval"


# ---------------------------------------------------------------- 1. Hard Sealed-Split Invariants


def test_sealed_receipt_and_test_access_log_untouched() -> None:
    cfg = load_config()
    ok, receipt = verify_sealed_receipt(cfg)
    assert ok is True
    assert receipt is not None

    log_path = cfg.paths.outputs / "test_access.jsonl"
    assert log_path.is_file()
    raw = log_path.read_bytes()
    lines = raw.decode("utf-8").splitlines()
    assert len(lines) == EXPECTED_TEST_ACCESS_LINES
    sha = hashlib.sha256(raw).hexdigest().upper()
    assert sha == EXPECTED_TEST_ACCESS_SHA256


# ---------------------------------------------------------------- 2. Pure Math & Logic Unit Tests


def test_empirical_mixture_quantiles_bimodal_exact() -> None:
    """Bimodal mixture p50/p95 must use exact mixture CDF (never linear median interpolation or quantile addition)."""
    conn = np.full(100, 1.0, dtype=np.float64)
    full = np.full(100, 100.0, dtype=np.float64)
    # 25% routed to full (100 ms), 75% to conn (1 ms): true mixture median is 1.0 ms (NOT 25.75 ms!), p95 is 100.0 ms
    q = empirical_mixture_quantiles(full, conn, routed_full_frac=0.25)
    assert q["weighted_mixture_p50_ms"] == pytest.approx(1.0, abs=1e-6)
    assert q["weighted_mixture_p95_ms"] == pytest.approx(100.0, abs=1e-6)
    assert q["p50_ms"] == pytest.approx(1.0, abs=1e-6)
    assert q["p95_ms"] == pytest.approx(100.0, abs=1e-6)

    # Matched-window routing mask check
    mask = np.zeros(100, dtype=bool)
    mask[:25] = True
    qm = empirical_mixture_quantiles(full, conn, routed_full_frac=0.25, matched_route_mask=mask)
    assert qm["matched_window_p50_ms"] == pytest.approx(1.0, abs=1e-6)
    assert qm["matched_window_p95_ms"] == pytest.approx(100.0, abs=1e-6)

    # Zero-routed -> pure conn-only; 100%-routed -> pure full
    assert empirical_mixture_quantiles(full, conn, 0.0)["p95_ms"] == pytest.approx(1.0, abs=1e-6)
    assert empirical_mixture_quantiles(full, conn, 1.0)["p50_ms"] == pytest.approx(100.0, abs=1e-6)


def test_max_prob_literal_unification_matches_evaluate_rule() -> None:
    """Verify matched_budget's proposal-literal max-prob calculation matches evaluate.py::_max_prob_rule identically."""
    cfg = load_config()
    rng = np.random.default_rng(123)
    n_va, n_te, n_cls = 400, 250, 6
    p_va = rng.dirichlet(np.ones(n_cls), size=n_va)
    p_te = rng.dirichlet(np.ones(n_cls), size=n_te)
    # Make benign windows biased toward class 0
    y_va = np.where(rng.random(n_va) < 0.75, 0, rng.integers(1, n_cls, size=n_va))
    p_va[y_va == 0, 0] += 3.0
    p_va /= p_va.sum(axis=1, keepdims=True)
    p_te[:180, 0] += 3.0
    p_te /= p_te.sum(axis=1, keepdims=True)

    v_eval, f_eval = _max_prob_rule(cfg, p_va, y_va, p_te)

    # Reconstruct exact logic used by matched_budget.py's raw_hgb_max_prob_literal
    cap = float(cfg.pipeline.benign_false_escalation_budget)
    ben_va = y_va == 0
    top_va = p_va.argmax(1)
    max_p_va = p_va.max(1)
    base_mp_va = top_va != 0
    n_ben = int(ben_va.sum())
    allowed_mp = max(int(cap * n_ben) - int((ben_va & base_mp_va).sum()), 0)
    t_mp = _largest_threshold(max_p_va[ben_va & ~base_mp_va], allowed_mp)
    top_te = p_te.argmax(1)
    max_p_te = p_te.max(1)
    v_mb = np.where(max_p_te < t_mp, "anomalous", np.where(top_te == 0, "normal", "malicious"))
    f_mb = np.where(v_mb == "malicious", top_te, -1)

    assert np.array_equal(v_eval, v_mb)
    assert np.array_equal(f_eval, f_mb)


def test_evaluate_all_signature_and_no_cfg_multiseed_bug() -> None:
    """Ensure evaluate_all uses cfg.scratch_seeds (no cfg.multiseed), subprocess efficiency, and render_figures."""
    src = inspect.getsource(evaluate_all)
    assert "cfg.multiseed" not in src
    assert "cfg.scratch_seeds" in src
    assert "_run_efficiency_subprocess" in src
    assert "run_efficiency(" not in src
    assert "render_figures" in inspect.signature(evaluate_all).parameters
    assert "render_figures" in inspect.signature(evaluate).parameters


def test_evaluate_all_efficiency_subprocess_helper(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """_run_efficiency_subprocess invokes python -m trilens.cli efficiency in a clean child process and loads JSON."""
    cfg = load_config()
    fake_out = tmp_path / "outputs"
    eff_path = fake_out / "eval" / "efficiency.json"
    eff_path.parent.mkdir(parents=True, exist_ok=True)
    calls: list[dict[str, object]] = []

    def _fake_run(cmd: list[str], *, cwd: Path, env: dict[str, str], check: bool) -> SimpleNamespace:
        calls.append({"cmd": list(cmd), "cwd": Path(cwd), "env": dict(env), "check": check})
        eff_path.write_text(
            json.dumps(
                {"best_throughput_conn_s": 12345.0, "memory_scoping": {"process_os_peak_rss_mb": 2400.0}}
            ),
            encoding="utf-8",
        )
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(eval_mod.subprocess, "run", _fake_run)
    cfg_tmp = cfg.model_copy(update={"paths": cfg.paths.model_copy(update={"outputs": fake_out})})
    res = _run_efficiency_subprocess(cfg_tmp)

    assert len(calls) == 1
    assert calls[0]["cmd"] == [sys.executable, "-m", "trilens.cli", "efficiency"]
    assert calls[0]["check"] is True
    assert Path(calls[0]["cwd"]).is_dir()  # type: ignore[arg-type]
    assert res["best_throughput_conn_s"] == pytest.approx(12345.0)
    assert res["memory_scoping"]["process_os_peak_rss_mb"] == pytest.approx(2400.0)  # type: ignore[index]


def test_shuffle_strings_preserves_counts_prefixes_and_multiset() -> None:
    """Exp #9 helper must preserve exact window counts, prefix multisets, and global string multiset."""
    per_win = [
        ["[dns] a.com", "[dns] verylongdomainname12345.example.org"],
        ["[tls] cert-one.net"],
        [],
        ["[dns] b.net", "[uri] /admin/login.php", "[ua] Mozilla/5.0"],
        ["[dns] c.org", "[dns] anotherlongdomainname67890.example.com"],
        ["[tls] cert-two.org", "[uri] /index.html"],
    ]
    shuf = shuffle_strings_within_prefix_length_matched(per_win, seed=42, n_length_bins=2)
    assert len(shuf) == len(per_win)
    # Exact per-window string count and per-window prefix bucket multiset preserved
    for orig_w, shuf_w in zip(per_win, shuf, strict=True):
        assert len(orig_w) == len(shuf_w)
        orig_pf = sorted(s.split("]")[0] for s in orig_w)
        shuf_pf = sorted(s.split("]")[0] for s in shuf_w)

        # Note: [ua] and [uri] share the ua_uri bucket
        def _norm(xs: list[str]) -> list[str]:
            return sorted("ua_uri" if x in ("[ua", "[uri") else x for x in xs)

        assert _norm(orig_pf) == _norm(shuf_pf)
    # Global multiset preserved exactly
    assert sorted(s for w in per_win for s in w) == sorted(s for w in shuf for s in w)


def test_simulate_analyst_queue_invariants() -> None:
    """Exp #3 queue simulation must obey reviewed <= K, overflow math, priority ordering, and episode dedup."""
    n = 10
    meta = pl.DataFrame(
        {
            "window_id": [f"w{i:02d}" for i in range(n)],
            "orig_h": ["10.0.0.1"] * 4 + ["10.0.0.2"] * 4 + ["10.0.0.3"] * 2,
            "slot": [100, 101, 102, 103, 200, 201, 202, 203, 300, 301],
        }
    )
    events = [np.zeros((1, 19), dtype=np.float32) for _ in range(n)]
    # Bypass WindowSet event-width validation by matching actual event_feature_names()
    from trilens.data.windows import CONTEXT, event_feature_names

    events = [np.zeros((1, len(event_feature_names())), dtype=np.float32) for _ in range(n)]
    ws = WindowSet(
        meta=meta,
        events=events,
        context=np.zeros((n, len(CONTEXT)), dtype=np.float32),
        y=np.array([0, 0, 0, 0, UNKNOWN, UNKNOWN, UNKNOWN, UNKNOWN, 1, 0], dtype=np.int64),
    )
    verdict = np.array(["anomalous"] * 9 + ["normal"], dtype=object)
    # Put highest priority on the unknown windows (indices 4..7)
    prio = np.array([0.2, 0.2, 0.2, 0.2, 0.99, 0.95, 0.90, 0.85, 0.70, 0.0], dtype=np.float64)
    res = simulate_analyst_queue(ws, verdict, prio, window_seconds=300, capacities=(2, 5))
    k2 = res["by_capacity"]["K_2"]  # type: ignore[index]
    # FIFO reviews w00, w01 (both benign) -> 0 unknown episodes caught, 2 benign FPs
    assert k2["fifo_chronological"]["reviewed_items"] == 2
    assert k2["fifo_chronological"]["overflow_items"] == 7
    assert k2["fifo_chronological"]["benign_fp_reviews_in_K"] == 2
    assert k2["fifo_chronological"]["unique_unknown_episodes_caught"] == 0
    # Priority queue reviews w04, w05 (both unknown) -> 1 unknown episode caught, 0 benign FPs, 2 min TTFR
    assert k2["review_priority_ranked"]["benign_fp_reviews_in_K"] == 0
    assert k2["review_priority_ranked"]["unique_unknown_episodes_caught"] == 1
    assert k2["review_priority_ranked"]["time_to_first_unknown_review_min"] == pytest.approx(2.0)
    # Host-hour grouping collapses 9 escalated windows into 3 host-hour episodes -> overflow == 1 at K=2
    assert k2["host_hour_episode_priority"]["total_queue_items"] == 3
    assert k2["host_hour_episode_priority"]["overflow_items"] == 1
    assert k2["host_hour_episode_priority"]["unique_attack_episodes_caught"] == 2


def test_causal_same_host_history_strictly_causal() -> None:
    """Exp #8 history lookup MUST strictly enforce prior_slot < cur_slot and respect lookback_slots."""
    hosts = np.array(["h1", "h1", "h1", "h2"], dtype=str)
    slots = np.array([10, 20, 30, 15], dtype=np.int64)
    nev = np.array([5, 1, 1, 5], dtype=np.int64)
    esc = np.array([True, False, True, True], dtype=bool)
    ood = np.array([0.8, 0.1, 0.9, 0.95], dtype=np.float64)

    # Lookback 6 slots (30m): slot 20 has NO prior within 6 slots (slot 10 is 10 slots earlier); slot 10 has NO prior
    f6 = causal_same_host_history_features(hosts, slots, hosts, slots, nev, esc, ood, lookback_slots=6)
    assert not f6["has_any_prior"].any()

    # Lookback 15 slots: slot 20 sees ONLY slot 10 (NOT slot 20 itself, NOT future slot 30, NOT host h2!)
    f15 = causal_same_host_history_features(hosts, slots, hosts, slots, nev, esc, ood, lookback_slots=15)
    assert bool(f15["has_any_prior"][0]) is False
    assert bool(f15["has_any_prior"][1]) is True
    assert int(f15["prior_count"][1]) == 1
    assert float(f15["max_prior_ood"][1]) == pytest.approx(0.8)
    assert bool(f15["has_prior_escalated"][1]) is True
    # Slot 30 sees slot 20 (10 slots earlier, ood=0.1, not escalated), NOT slot 10 (20 slots earlier)
    assert int(f15["prior_count"][2]) == 1
    assert float(f15["max_prior_ood"][2]) == pytest.approx(0.1)
    assert bool(f15["has_prior_escalated"][2]) is False


def test_cost_ratio_frontier_respects_feasibility() -> None:
    """Exp #12 frontier grid must never crown an infeasible (>2% FPR) model as best_feasible_system."""
    y = np.array([0, 0, 0, 0, UNKNOWN, UNKNOWN], dtype=np.int64)
    systems = {
        "trilens_shipped": {
            "label": "TriLens",
            "verdict": np.array(
                ["normal", "normal", "normal", "normal", "anomalous", "normal"], dtype=object
            ),
            "family": np.full(6, -1, dtype=np.int64),
            "benign_fpr": 0.0,
            "feasible_at_2pct_cap": True,
        },
        "infeasible_all_alarm": {
            "label": "All-Alarm",
            "verdict": np.array(["anomalous"] * 6, dtype=object),
            "family": np.full(6, -1, dtype=np.int64),
            "benign_fpr": 1.0,
            "feasible_at_2pct_cap": False,
        },
    }
    res = cost_ratio_frontier_grid(y, systems, c_miss_grid=(10.0, 500.0), c_wrong_fam_grid=(1.0, 5.0))
    assert res["n_grid_cells"] == 4
    for cell in res["grid_cells"]:  # type: ignore[union-attr]
        assert cell["best_feasible_system"] == "trilens_shipped"
    assert res["trilens_feasible_win_share"] == pytest.approx(1.0)


# ---------------------------------------------------------------- 3. Generated Artifact Invariant Tests


def test_efficiency_and_compare_latency_reconciled() -> None:
    ev = _eval_dir()
    eff = json.loads((ev / "efficiency.json").read_text(encoding="utf-8"))
    comp = json.loads((ev / "comparison_summary.json").read_text(encoding="utf-8"))

    full_n = int(eff["warm_batch1_full_path"]["n_windows"])
    conn_n = int(eff["warm_batch1_conn_only_path"]["n_windows"])
    assert full_n == conn_n == 200
    assert eff["per_stage_latency_n_windows"] == 200
    assert eff["per_stage_latency_ms"]["total_pipeline_ms"] == eff["per_stage_latency_ms"]["total_tier2_ms"]
    pw = eff["per_window_latency_ms"]
    assert len(pw["shipped_full_ms"]) == len(pw["full_neural_ms"]) == len(pw["conn_only_ms"]) == 200
    # Standalone subprocess efficiency must NOT inherit full-eval 9+ GB OS peak RSS
    mem = eff["memory_scoping"]
    assert float(mem["streaming_inference_working_set_mb"]) < 2500.0
    assert float(mem["process_os_peak_rss_mb"]) < 4096.0

    # compare.py latency target must report the real full-path p95 from efficiency.json (never 18.6 ms)
    lat_target = next(t for t in comp["targets"] if "latency" in str(t["metric"]).lower())
    assert lat_target["observed"] == pytest.approx(eff["warm_batch1_full_path"]["p95_ms"], abs=0.05)

    # Generalization gap must use 2-seed LOFO and include H2 full-system TriLens
    gg = comp["generalization_gap"]
    regimes = [str(r["regime"]) for r in gg]
    assert any("2-seed" in r for r in regimes)
    assert any("H2 Full TriLens" in r for r in regimes)


def test_fair_comparison_invariants() -> None:
    ev = _eval_dir()
    fc = json.loads((ev / "fair_fusion_and_switch.json").read_text(encoding="utf-8"))
    assert fc["bootstrap_resamples"] == 2000
    assert "train_only_stacker_overfit_audit" in fc["supervision_ledger"]
    b2 = fc["by_val_fpr_cap"]["2.0%"]
    assert "oracle_upper_bound" in b2
    assert "oracle_3way_full_conn_avg" in b2["oracle_upper_bound"]
    # Fixed Logit Average 0-param and 1-param temp-scaled are cleanly separated
    models = b2["models"]
    names = [str(m["model"]) for m in models]
    assert any("0-param" in n for n in names)
    assert any("temp-scaled" in n for n in names)
    # Every model has a11_beacon_recall and positive empirical latency
    for m in models:
        assert "a11_beacon_recall" in m
        assert m["modeled_p50_ms"] > 0.0
        assert m["modeled_p95_ms"] >= m["modeled_p50_ms"]
    # Joint val-cap-tuned Selective Switch respects <= 2.0% val FPR
    sw = next(m for m in models if str(m["model"]).startswith("Selective Switch"))
    assert sw["achieved_val_fpr"] <= 0.02 + 1e-9
    # Paired host-clustered 95% CIs cover all 4 required metrics across key pairs
    paired = b2["paired_differences_host_bootstrap"]
    for pair_prefix in ("full_minus_conn", "switch_minus_conn", "switch_minus_full"):
        for suffix in ("_s1", "_leakage", "_fpr", "_unknown_named"):
            assert f"{pair_prefix}{suffix}" in paired


def test_matched_budget_and_cost_decomposition_invariants() -> None:
    ev = _eval_dir()
    mw = json.loads((ev / "matched_workload.json").read_text(encoding="utf-8"))
    cd = json.loads((ev / "cost_decomposition.json").read_text(encoding="utf-8"))

    # Distinct labels for literal vs t=0 argmax floor max-prob rules
    b2_models = {str(r["system"]): r for r in mw["rows"] if abs(float(r["target_val_fpr_cap"]) - 0.02) < 1e-6}
    assert "Raw HGB + max-probability (proposal literal)" in b2_models
    assert "Raw HGB + max-probability (t=0 argmax floor)" in b2_models
    assert "operating_point_reconciliation" in mw

    # Cost decomposition includes S0, S1, and S2 with exact additive identities
    assert {"S0", "S1", "S2"}.issubset(set(cd["by_scenario"].keys()))
    for sc_name in ("S0", "S1", "S2"):
        blk = cd["by_scenario"][sc_name]
        all_entries = [blk["trilens_shipped"], *blk["comparators"].values()]
        for sys_entry in all_entries:
            assert float(sys_entry["exact_additive_check_diff"]) < 1e-5


def test_forensic_audits_and_multiseed_invariants() -> None:
    ev = _eval_dir()
    fa = json.loads((ev / "forensic_audits.json").read_text(encoding="utf-8"))
    nd = json.loads((ev / "near_duplicate_audit.json").read_text(encoding="utf-8"))
    ms = json.loads((ev / "multiseed_pipeline.json").read_text(encoding="utf-8"))

    # H1: brand-new hosts have 0 known attack windows -> known_macro_f1 must be None
    bn = fa["H1_seen_vs_new_hosts_and_host_cis"]["brand_new_hosts"]
    assert bn["known_attack_windows"] == 0
    assert bn["known_macro_f1"] is None
    assert isinstance(bn["benign_only_f1"], float)

    # H7: exact weighted sealed TPR 480/539 = 0.890538
    sealed_ref = fa["H7_base_rate_and_host_hour_grouping"]["base_rate_precision"][
        "sealed_v12_stored_reference"
    ]
    assert sealed_ref["approx_tpr"] == pytest.approx(480.0 / 539.0, abs=1e-5)

    # H7: CIC host-hour disjoint bucket identity
    cic_hh = fa["H7_base_rate_and_host_hour_grouping"]["cic2017_host_hour_dedup"]
    assert cic_hh["disjoint_bucket_identity_ok"] is True
    assert (
        cic_hh["dedup_host_hour_attack_only"]
        + cic_hh["dedup_host_hour_benign_only"]
        + cic_hh["mixed_attack_and_benign_buckets"]
        == cic_hh["dedup_host_hour_alerts_total"]
    )

    # Sparse discount ablation: val-retuned + 2-stratum both satisfy <= 2% val FPR
    sp_ab = fa["sparse_discount_ablation"]
    assert sp_ab["tier1_filtered_consistent"] is True
    val_sp = sp_ab["splits"]["val"]
    assert val_sp["sparse_discount_off_val_retuned_2pct"]["benign_total_fpr"] <= 0.02 + 1e-9
    assert val_sp["two_stratum_ood_val_tuned_2pct"]["benign_total_fpr"] <= 0.02 + 1e-9

    # Clinic prevalence CIs
    cp_rows = fa["clinic_prevalence_sensitivity"]["prevalence_grid"]
    assert len(cp_rows) > 0
    for r in cp_rows:
        assert r["expected_s1_ci_low"] <= r["expected_s1_per_1000"] + 1e-2
        assert r["expected_s1_per_1000"] <= r["expected_s1_ci_high"] + 1e-2

    # Near-duplicate per-class retention
    assert "per_class_retention_under_feat_sim_lt_0_999" in nd

    # Multiseed CSV cleanly splits ood_auroc_heldout, attack_vs_benign_auroc, ood_knn_auroc
    assert {"ood_auroc_heldout", "attack_vs_benign_auroc", "ood_knn_auroc"}.issubset(
        set(MULTISEED_CSV_COLUMNS)
    )
    assert "ood_knn_task_definition_note" in ms["host_disjoint_full_system_h2"]
    with (ev / "multiseed_pipeline.csv").open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        assert reader.fieldnames == MULTISEED_CSV_COLUMNS
        h2_rows = [r for r in reader if r["regime"] == "host_disjoint_3fold_0pct_overlap"]
    assert len(h2_rows) > 0
    for r in h2_rows:
        assert r["ood_auroc_heldout"] == ""
        assert float(r["attack_vs_benign_auroc"]) > 0.85
        if "trilens_full" in r["system"]:
            assert r["ood_knn_auroc"] != ""
        else:
            assert r["ood_knn_auroc"] == ""


def test_workbook_experiments_and_build_manifest_and_lf_csvs() -> None:
    ev = _eval_dir()
    wb = json.loads((ev / "workbook_experiments.json").read_text(encoding="utf-8"))
    bm = json.loads((ev / "build_manifest.json").read_text(encoding="utf-8"))

    assert wb["sealed_test_touched"] is False
    # Exp #9
    e9 = wb["exp9_natural_text_counterfactuals_and_hard_neg"]
    assert e9["natural_text_counterfactuals"]["report_test"][
        "replay_exact_match_rate_vs_shipped"
    ] == pytest.approx(1.0)
    assert e9["strings_parquet_hard_neg_audit"]["non_hard_neg_all_single_label"] is True
    assert e9["strings_parquet_hard_neg_audit"]["hard_neg_only_test"]["n"] == 230
    # Exp #3
    e3 = wb["exp3_analyst_queue_simulation"]
    assert "K_30" in e3["report_test"]["all_escalated"]["by_capacity"]
    assert "cic2017" in e3
    # Exp #8
    e8 = wb["exp8_causal_same_host_sparse_history"]
    assert e8["strictly_causal"] is True
    assert {"30m", "2h", "24h", "any_prior"}.issubset(set(e8["by_lookback"].keys()))
    # Exp #12
    e12 = wb["exp12_explanation_faithfulness_and_cost_frontier"]
    assert e12["cost_ratio_sensitivity_frontier"]["n_grid_cells"] == 42
    for row in e12["explanation_faithfulness_audit"]["reason_x_counterfactual_matrix"].values():
        for cf in row["counterfactuals"].values():
            assert 0.0 <= float(cf["verdict_flip_to_normal_rate"]) <= 1.0
            assert 0.0 <= float(cf["reason_change_rate"]) <= 1.0

    # build_manifest tracks ALL headline artifacts & fixed producer string
    art = {str(a["artifact"]): a for a in bm["artifacts"]}
    for req_art in (
        "text_audit.json",
        "risk_coverage.csv",
        "cost_sensitivity.csv",
        "ambiguous_label_sensitivity.json",
        "cic2017_eval.json",
        "clinic_prevalence_sensitivity.csv",
        "fair_fusion_and_switch.json",
        "fair_fusion_and_switch.csv",
        "workbook_experiments.json",
    ):
        assert req_art in art, f"missing {req_art} in build_manifest.json"
    assert (
        art["sealed_metrics.json"]["producer"]
        == "trilens evaluate-all --repro-sealed (just evaluate-repro-sealed, frozen receipt)"
    )

    # Every generated/updated CSV under outputs/eval/ must use LF-only line endings (no CRLF)
    for csv_name in (
        "fair_fusion_and_switch.csv",
        "matched_workload.csv",
        "clinic_prevalence_sensitivity.csv",
        "multiseed_pipeline.csv",
        "generalization_gap.csv",
        "efficiency.csv",
        "risk_coverage.csv",
        "cost_sensitivity.csv",
    ):
        p = ev / csv_name
        if p.is_file():
            assert b"\r\n" not in p.read_bytes(), f"CRLF detected in {p}"
