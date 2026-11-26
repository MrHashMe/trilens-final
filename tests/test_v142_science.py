"""Unit, reference, and artifact invariant tests for TriLens v1.4.2 Stage-1 ML Science upgrades.

Covers:
1. Three explicit tiny metric reference examples (PDF Rec #6):
   (a) Known attack as OOD reference (1.0 vs benign vs 0.5 vs all-known)
   (b) Absent classes in slice (1.0 present-only vs 0.333 all-6)
   (c) Zero positives -> None / unavailable (never 0.0 [0.0, 0.0])
2. Chronological arrival-stream multi-shift queue replay causality, backlog carryover,
   true arrival-to-review delay, and reserved unknown lane vs priority starvation (PDF Findings 7-8 / Rec #7).
3. Protocol-split hard-negative AP table & cross-prefix calibration reversal (PDF Finding 4 / Rec #8).
4. Paired known-attack family attribution table (215/230 vs 207/230 = +8) & route conditional reliability
   (218 fast-exit vs 2,677 full-neural) & staffing ceiling algebra (PDF Findings 5, 6, 7, 9).
5. Retrieval leave-one-case-out family-frequency comparator (12/13 vs 12/13 supplied; 10/12 vs 6/12 absent;
   22/25 vs 18/25 overall) & ConfirmedCaseRetriever disposition filtering (PDF Finding 11 / Rec #12).
6. Cold-start vs history-rich host-history breakdown & later-block benign site-onboarding causality (PDF Rec #14).
7. Non-sealed rebuild prerequisite validation (PDF Rec #10) & zero sealed-split contamination invariants.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from trilens.data.dataset import UNKNOWN, WindowSet, verify_sealed_receipt
from trilens.data.windows import CONTEXT, event_feature_names
from trilens.evaluation.evaluate import _ci_or_none, check_non_sealed_prerequisites, evaluate_all
from trilens.evaluation.fair_comparison import _ci_dict as fair_ci_dict
from trilens.evaluation.fair_comparison import _paired_ci as fair_paired_ci
from trilens.evaluation.forensic_audits import _ci_dict as forensic_ci_dict
from trilens.evaluation.metrics import (
    macro_f1_all_classes,
    macro_f1_breakdown,
    macro_f1_present_classes,
    ood_auroc_comparators,
    ood_auroc_vs_all_known,
    ood_auroc_vs_benign,
    paired_known_attack_attribution,
    safe_ci_dict,
    unknown_to_normal_leakage,
)
from trilens.evaluation.workbook_experiments import (
    build_protocol_split_hard_neg_table,
    simulate_chronological_shift_queue,
)
from trilens.retrieval.evidence import (
    BENCHMARK_25_WINDOWS,
    EvidenceRetriever,
    _extract_confirmed_attack_label,
    evaluate_loco_family_frequency_comparator,
)
from trilens.utils.config import load_config

EXPECTED_TEST_ACCESS_LINES = 50
EXPECTED_TEST_ACCESS_SHA256 = "C399443B25EA0F16DDFD3BFD1277EF5D6B0A29DE465F94A5F52B9050108238C8"


def _eval_dir() -> Path:
    return load_config().paths.outputs / "eval"


def _make_tiny_ws(
    *,
    hosts: list[str],
    slots: list[int],
    y: list[int],
) -> WindowSet:
    n = len(y)
    meta = pl.DataFrame(
        {
            "window_id": [f"w{i:02d}" for i in range(n)],
            "orig_h": hosts,
            "slot": slots,
        }
    )
    n_ev_f = len(event_feature_names())
    events = [np.zeros((1, n_ev_f), dtype=np.float32) for _ in range(n)]
    return WindowSet(
        meta=meta,
        events=events,
        context=np.zeros((n, len(CONTEXT)), dtype=np.float32),
        y=np.asarray(y, dtype=np.int64),
    )


# ---------------------------------------------------------------- 1. Three Explicit Metric Reference Examples (Rec #6)


def test_metric_ref_a_known_attack_as_ood_negative() -> None:
    """Ref (a): Known attack scoring above unknown gives OOD AUROC 1.0 vs benign but 0.5 vs all-known."""
    y = np.array([0, 1, UNKNOWN], dtype=np.int64)
    scores = np.array([0.1, 0.9, 0.5], dtype=np.float64)

    assert ood_auroc_vs_benign(y, scores) == pytest.approx(1.0)
    assert ood_auroc_vs_all_known(y, scores) == pytest.approx(0.5)

    comp = ood_auroc_comparators(y, scores, digits=6)
    assert comp["ood_auroc_vs_benign"] == pytest.approx(1.0)
    assert comp["ood_auroc_vs_benign_n_pos"] == 1
    assert comp["ood_auroc_vs_benign_n_neg"] == 1
    assert comp["ood_auroc_vs_all_known"] == pytest.approx(0.5)
    assert comp["ood_auroc_vs_all_known_n_pos"] == 1
    assert comp["ood_auroc_vs_all_known_n_neg"] == 2


def test_metric_ref_b_absent_classes_in_slice() -> None:
    """Ref (b): Perfect predictions on 2 present classes of 6 give 1.0 present-only vs 1/3 (0.333) all-6."""
    y = np.array([0, 0, 1, 1], dtype=np.int64)
    pred = np.array([0, 0, 1, 1], dtype=np.int64)
    names = ["normal", "scanning", "dos", "ddos", "password", "xss"]

    assert macro_f1_present_classes(y, pred, n_classes=6) == pytest.approx(1.0)
    assert macro_f1_all_classes(y, pred, n_classes=6) == pytest.approx(2.0 / 6.0)

    bd = macro_f1_breakdown(y, pred, n_classes=6, class_names=names, digits=6)
    assert bd["macro_f1_present_classes"] == pytest.approx(1.0)
    assert bd["macro_f1_all_6_classes"] == pytest.approx(1.0 / 3.0, abs=1e-6)
    assert bd["n_classes_present"] == 2
    assert bd["n_classes_total"] == 6
    assert bd["class_support"] == {"normal": 2, "scanning": 2, "dos": 0, "ddos": 0, "password": 0, "xss": 0}
    assert bd["absent_classes"] == ["dos", "ddos", "password", "xss"]


def test_metric_ref_c_zero_positives_returns_none_never_zero_ci() -> None:
    """Ref (c): Zero positives must produce NaN / None (unavailable), NEVER 0.0 [0.0, 0.0]."""
    y = np.array([0, 0, 1, 1], dtype=np.int64)
    scores = np.array([0.1, 0.2, 0.8, 0.9], dtype=np.float64)
    verdict = np.array(["normal", "normal", "malicious", "malicious"], dtype=object)
    clusters = np.array(["h1", "h2", "h3", "h4"], dtype=str)

    assert np.isnan(ood_auroc_vs_all_known(y, scores))
    assert np.isnan(ood_auroc_vs_benign(y, scores))
    assert np.isnan(unknown_to_normal_leakage(y, verdict))

    comp = ood_auroc_comparators(y, scores)
    assert comp["ood_auroc_vs_all_known"] is None
    assert comp["ood_auroc_vs_benign"] is None
    assert comp["ood_auroc_vs_all_known_n_pos"] == 0

    assert safe_ci_dict(float("nan"), float("nan"), float("nan")) is None

    nan_fn = lambda _idx: float("nan")  # noqa: E731
    assert _ci_or_none(nan_fn, clusters, 50, 7, 0.95) is None
    assert fair_ci_dict(nan_fn, clusters, 50, 7, 0.95) is None
    assert fair_paired_ci(nan_fn, nan_fn, clusters, 50, 7, 0.95) is None
    assert forensic_ci_dict(nan_fn, clusters, 50, 7, 0.95) is None


# ---------------------------------------------------------------- 2. Chronological Multi-Shift Queue Replay (Rec #7)


def test_chronological_queue_causality_backlog_delay_and_reserved_lane() -> None:
    """Verify strict arrival causality, backlog carryover across shifts, real delay, and reserved unknown lane."""
    # Day 0: slot 0 -> arrival 300s (benign FP, prio 0.5); slot 1 -> arrival 600s (malicious, prio 0.99)
    # Day 1: slot 300 -> arrival 90300s (unknown anomalous, prio 0.70, on a future shift!)
    ws = _make_tiny_ws(
        hosts=["10.0.0.1", "10.0.0.2", "10.0.0.3"],
        slots=[0, 1, 300],
        y=[0, 1, UNKNOWN],
    )
    verdict = np.array(["anomalous", "malicious", "anomalous"], dtype=object)
    prio = np.array([0.50, 0.99, 0.70], dtype=np.float64)

    # Shift 0 at t=1200s (20 min): ONLY slots 0 (300s) and 1 (600s) have arrived; slot 300 (90300s) is in the FUTURE!
    # Shift 1 at t=93900s: slot 300 (90300s) has arrived (60 min before shift 1!) plus carried backlog from Shift 0!
    res = simulate_chronological_shift_queue(
        ws,
        verdict,
        prio,
        window_seconds=300,
        capacities=(1,),
        minutes_per_review=2.0,
        shift_start_times=[1200.0, 93900.0],
    )
    k1 = res["by_capacity"]["K_1"]  # type: ignore[index]

    # 1. Strict causality: Shift 0 NEVER sees slot 300 (unknown at 90300s)
    for pol in (
        "fifo",
        "host_hour_episode_fifo",
        "host_hour_episode_priority",
        "reserved_unknown_lane_episode",
    ):
        p_res = k1[pol]
        assert p_res["strictly_causal"] is True
        assert p_res["causality_violations"] == 0
        assert p_res["per_shift"][0]["new_unknown_episodes_caught"] == 0
        # Shift 0 had 2 arrived items and K=1 -> 1 carried into Shift 1
        assert p_res["per_shift"][0]["closing_backlog"] == 1
        assert p_res["per_shift"][1]["opening_backlog"] == 1

    # 2. Exact timestamp-based arrival-to-review delay (NOT rank*2!):
    # Under FIFO at K=1: Shift 0 (1200s) reviews w00 (arrived 300s) -> delay = (1200-300)/60 = 15.0 min!
    # Shift 1 (93900s) reviews carried w01 (arrived 600s) -> delay = (93900-600)/60 = 1555.0 min!
    fifo_res = k1["fifo"]
    assert fifo_res["per_shift"][0]["median_delay_min"] == pytest.approx(15.0)
    assert fifo_res["per_shift"][1]["median_delay_min"] == pytest.approx(1555.0)
    assert fifo_res["unknown_episodes_caught"] == 0
    assert fifo_res["closing_carried_backlog"] == 1

    # 3. Under host_hour_episode_priority at K=1: Shift 0 picks w01 (prio 0.99, delay = (1200-600)/60 = 10.0 min);
    # Shift 1 picks w02 (prio 0.70 > carried w00 prio 0.50, delay = (93900-90300)/60 = 60.0 min)!
    ep_prio = k1["host_hour_episode_priority"]
    assert ep_prio["per_shift"][0]["median_delay_min"] == pytest.approx(10.0)
    assert ep_prio["unknown_episodes_caught"] == 1
    assert ep_prio["arrival_to_review_delay_min_unknown_episodes"]["median"] == pytest.approx(60.0)
    assert ep_prio["all_episode_unknown_recall"] == pytest.approx(1.0)
    assert ep_prio["eligible_episode_unknown_recall"] == pytest.approx(1.0)

    # 4. Reserved unknown lane prevents malicious-priority starvation on bursty shift:
    ws_starve = _make_tiny_ws(
        hosts=["10.0.0.1", "10.0.0.2", "10.0.0.3", "10.0.0.4"],
        slots=[0, 0, 0, 0],
        y=[1, 1, UNKNOWN, UNKNOWN],
    )
    v_st = np.array(["malicious", "malicious", "anomalous", "anomalous"], dtype=object)
    p_st = np.array([0.99, 0.98, 0.70, 0.65], dtype=np.float64)
    res_st = simulate_chronological_shift_queue(
        ws_starve, v_st, p_st, window_seconds=300, capacities=(2,), shift_start_times=[600.0]
    )
    k2_st = res_st["by_capacity"]["K_2"]  # type: ignore[index]
    assert k2_st["host_hour_episode_priority"]["unknown_episodes_caught"] == 0
    assert k2_st["reserved_unknown_lane_episode"]["unknown_episodes_caught"] == 1


# ---------------------------------------------------------------- 3. Per-Prefix Hard-Negative AP & Cross-Prefix Reversal


def test_protocol_split_hard_neg_table_per_prefix_and_zero_pos() -> None:
    """Verify per-prefix AP structure, cross-prefix reversal transparency, and None on 0-pos prefixes."""
    # Construct tiny dataset where char_ngram wins DNS and URI individually, but mis-calibrates TLS/UA negatives
    # above DNS positives so MiniLM wins pooled AP!
    te_pfx = np.array(["dns", "dns", "dns", "uri", "uri", "uri", "tls", "tls", "ua", "ua"], dtype=str)
    te_y = np.array([1, 0, 0, 1, 0, 0, 0, 0, 0, 0], dtype=np.int64)
    hneg = np.ones(len(te_y), dtype=bool)
    # MiniLM: decent in DNS/URI, very low scores on TLS/UA negatives
    p_ml = np.array([0.60, 0.70, 0.10, 0.75, 0.80, 0.10, 0.01, 0.02, 0.01, 0.02], dtype=np.float64)
    # Char n-gram: PERFECT within DNS (0.40 > 0.20, 0.10) and within URI (0.70 > 0.50, 0.20),
    # BUT assigns higher scores (0.85..0.95) to TLS/UA negatives, crushing pooled AP!
    p_ng = np.array([0.40, 0.20, 0.10, 0.70, 0.50, 0.20, 0.90, 0.85, 0.95, 0.88], dtype=np.float64)
    p_sh = np.full(len(te_y), 0.5, dtype=np.float64)

    tbl = build_protocol_split_hard_neg_table(te_y, te_pfx, hneg, p_ml, p_ng, p_sh, n_boot=100, seed=7)
    by_p = tbl["by_prefix"]  # type: ignore[index]
    assert [r["prefix_key"] for r in tbl["rows"]] == ["all", "dns", "uri", "tls", "ua"]  # type: ignore[index]
    assert by_p["dns"]["char_ngram_ap"] > by_p["dns"]["minilm_ap"]
    assert by_p["uri"]["char_ngram_ap"] > by_p["uri"]["minilm_ap"]
    assert by_p["all"]["minilm_ap"] > by_p["all"]["char_ngram_ap"]
    # Zero-positive prefixes return None (never 0.0!)
    for zero_p in ("tls", "ua"):
        assert by_p[zero_p]["n_pos"] == 0
        assert by_p[zero_p]["minilm_ap"] is None
        assert by_p[zero_p]["char_ngram_ap"] is None
        assert by_p[zero_p]["minilm_auroc"] is None
        assert by_p[zero_p]["minilm_minus_char_ngram_ap_95ci"] is None


# ---------------------------------------------------------------- 4. Paired Known-Attack Family Attribution


def test_paired_known_attack_attribution_2x2_and_outcomes() -> None:
    """Verify exact 2x2 counts, net diff, and per-family error breakdown on known-attack windows."""
    names = ["normal", "scanning", "dos"]
    # 5 windows: 1 benign (ignored), 2 scanning, 2 dos, 1 unknown (ignored)
    y = np.array([0, 1, 1, 2, 2, UNKNOWN], dtype=np.int64)
    va = np.array(["normal", "malicious", "malicious", "malicious", "anomalous", "anomalous"], dtype=object)
    fa = np.array([-1, 1, 1, 2, -1, -1], dtype=np.int64)  # 3/4 correct
    vb = np.array(["normal", "malicious", "anomalous", "malicious", "normal", "anomalous"], dtype=object)
    fb = np.array(
        [-1, 1, -1, 1, -1, -1], dtype=np.int64
    )  # 1/4 correct (w3 wrong_family=1, w4 missed_as_normal)

    res = paired_known_attack_attribution(y, va, fa, vb, fb, names, label_a="TriLens", label_b="Conn-only")
    assert res["n_known_attack"] == 4
    assert res["correct_a"] == 3
    assert res["correct_b"] == 1
    assert res["net_diff_a_minus_b"] == 2
    p22 = res["paired_2x2"]  # type: ignore[index]
    assert p22 == {"both_correct": 1, "only_a_correct": 2, "only_b_correct": 0, "both_wrong": 1}
    assert sum(p22.values()) == res["n_known_attack"]
    assert res["outcome_breakdown_a"]["abstained_anomalous"] == 1
    assert res["outcome_breakdown_b"]["abstained_anomalous"] == 1
    assert res["outcome_breakdown_b"]["wrong_family"] == 1
    assert res["outcome_breakdown_b"]["missed_as_normal"] == 1


# ---------------------------------------------------------------- 5. Retrieval LOCO & ConfirmedCaseRetriever Filtering


def test_retrieval_loco_family_frequency_comparator_exact() -> None:
    """Verify exact LOCO family-frequency baseline on BENCHMARK_25_WINDOWS (12/13 supplied, 6/12 absent, 18/25 overall)."""
    loco = evaluate_loco_family_frequency_comparator(BENCHMARK_25_WINDOWS, k=3)
    assert loco["family_supplied"]["n_cases"] == 13
    assert loco["family_supplied"]["hits"] == 12
    assert loco["family_absent"]["n_cases"] == 12
    assert loco["family_absent"]["hits"] == 6
    assert loco["overall"]["n_cases"] == 25
    assert loco["overall"]["hits"] == 18
    assert loco["overall"]["hit_at_k"] == pytest.approx(0.72)


def test_confirmed_case_retriever_disposition_filtering(tmp_path: Path) -> None:
    """Verify ConfirmedCaseRetriever accepts ONLY confirmed/corrected attack families and excludes benign/unresolved/ambiguous."""
    # Pure disposition contract checks
    assert (
        _extract_confirmed_attack_label(
            {
                "analyst_action": "confirm",
                "disposition": "confirmed_malicious_family",
                "corrected_label": "scanning",
            }
        )
        == "scanning"
    )
    assert (
        _extract_confirmed_attack_label(
            {
                "analyst_action": "confirm",
                "disposition": "confirmed_malicious_family",
                "original_family": "dos",
            }
        )
        == "dos"
    )
    assert (
        _extract_confirmed_attack_label(
            {
                "analyst_action": "relabel",
                "disposition": "corrected_attack_family",
                "corrected_label": "backdoor",
            }
        )
        == "backdoor"
    )
    # Legacy explicit non-benign corrected_label still accepted
    assert (
        _extract_confirmed_attack_label({"analyst_action": "confirm", "corrected_label": "ransomware"})
        == "ransomware"
    )
    assert (
        _extract_confirmed_attack_label({"analyst_action": "relabel", "corrected_label": "password"})
        == "password"
    )

    # Strictly EXCLUDED dispositions & ambiguous legacy rows
    for excluded in (
        {"analyst_action": "confirm", "disposition": "confirmed_benign", "original_verdict": "normal"},
        {"analyst_action": "relabel", "disposition": "corrected_benign", "corrected_label": "benign"},
        {
            "analyst_action": "confirm",
            "disposition": "appropriate_referral_unresolved",
            "original_verdict": "anomalous",
        },
        {"analyst_action": "confirm", "corrected_label": None, "disposition": ""},
        {"analyst_action": "confirm", "family": "scanning"},  # legacy unlabeled confirm (no corrected_label)
        {"analyst_action": "confirm", "corrected_label": "benign"},
        {"analyst_action": "reject", "corrected_label": "backdoor"},
    ):
        assert _extract_confirmed_attack_label(excluded) is None, f"Should be excluded: {excluded}"

    # Verify _append_confirmed_cases end-to-end with a lightweight fake encoder (zero MiniLM load needed)
    fb_file = tmp_path / "feedback.jsonl"
    rows = [
        {
            "verdict_id": "11111111-aaaa",
            "analyst_action": "confirm",
            "disposition": "confirmed_malicious_family",
            "original_family": "scanning",
            "reason_text": "Verified nmap scan",
        },
        {
            "verdict_id": "22222222-bbbb",
            "analyst_action": "relabel",
            "disposition": "corrected_attack_family",
            "corrected_label": "backdoor",
            "reason_text": "Verified C2 beacon",
        },
        {
            "verdict_id": "33333333-cccc",
            "analyst_action": "confirm",
            "disposition": "confirmed_benign",
            "reason_text": "Normal printer",
        },
        {
            "verdict_id": "44444444-dddd",
            "analyst_action": "confirm",
            "disposition": "appropriate_referral_unresolved",
            "reason_text": "Ticket open",
        },
        {
            "verdict_id": "55555555-eeee",
            "analyst_action": "confirm",
            "corrected_label": None,
            "reason_text": "Legacy ambiguous confirm",
        },
        {
            "verdict_id": "66666666-ffff",
            "analyst_action": "confirm",
            "corrected_label": "ransomware",
            "reason_text": "Legacy labeled confirm",
        },
    ]
    fb_file.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    class _FakeEncoder:
        def encode(self, texts: list[str]) -> np.ndarray:
            return np.ones((len(texts), 4), dtype=np.float32) * 0.5

    ret = object.__new__(EvidenceRetriever)
    ret.encoder = _FakeEncoder()  # type: ignore[assignment]
    ret.embeddings = np.zeros((1, 4), dtype=np.float32)
    ret.ref_ids = ["T1595"]
    ret.titles = ["Active Scanning"]
    ret.tactics = ["TA0043"]
    ret.all_tactics = [["TA0043"]]
    ret.snippets = ["Active scanning"]
    ret.sources = ["attack_v19.2"]
    ret._append_confirmed_cases(fb_file)

    added_ids = [rid for rid, src in zip(ret.ref_ids, ret.sources, strict=True) if src == "confirmed_case"]
    assert added_ids == ["CASE-11111111-aaa", "CASE-22222222-bbb", "CASE-66666666-fff"]


# ---------------------------------------------------------------- 6. Non-Sealed Rebuild Prerequisites Check (Rec #10)


def test_non_sealed_prerequisites_fail_cleanly_without_touching_sealed(tmp_path: Path) -> None:
    """evaluate_all(cfg, repro_sealed=False) must fail cleanly naming missing dev files, never silently skipping."""
    cfg = load_config()
    cfg_missing = cfg.model_copy(
        update={
            "paths": cfg.paths.model_copy(
                update={
                    "processed": tmp_path / "empty_proc",
                    "outputs": tmp_path / "empty_out",
                    "checkpoints": tmp_path / "empty_ckpt",
                }
            ),
            "pipeline": cfg.pipeline.model_copy(
                update={"thresholds_file": tmp_path / "missing_thresholds.json"}
            ),
        }
    )
    with pytest.raises(FileNotFoundError) as exc_info:
        check_non_sealed_prerequisites(cfg_missing)
    msg = str(exc_info.value)
    assert "windows.parquet" in msg
    assert "strings.parquet" in msg
    assert "thresholds" in msg
    assert "sealed_test" not in msg.lower()

    with pytest.raises(FileNotFoundError):
        evaluate_all(cfg_missing, repro_sealed=False)


# ---------------------------------------------------------------- 7. Regenerated Artifact Invariants & Hard Sealed Guard


def test_v142_generated_science_artifacts_and_sealed_invariants() -> None:
    """Verify all new v1.4.2 scientific artifacts & zero sealed-split contamination."""
    cfg = load_config()
    ev = _eval_dir()

    # Hard sealed invariants
    ok, _ = verify_sealed_receipt(cfg)
    assert ok is True
    raw_access = (cfg.paths.outputs / "test_access.jsonl").read_bytes()
    assert len(raw_access.decode("utf-8").splitlines()) == EXPECTED_TEST_ACCESS_LINES
    assert hashlib.sha256(raw_access).hexdigest().upper() == EXPECTED_TEST_ACCESS_SHA256

    # 1. fair_fusion_and_switch.json: explicit OOD comparators, 215 vs 207 paired attribution, conn_only_policy_thresholds
    fc = json.loads((ev / "fair_fusion_and_switch.json").read_text(encoding="utf-8"))
    assert fc["sealed_test_touched"] is False
    cp = fc["conn_only_policy_thresholds"]
    assert cp["ood_space"] == "conn_256d"
    assert cp["val_fpr_cap"] == pytest.approx(0.02)
    assert cp["theta"] >= 0.0 and cp["tau_m"] > 0.0
    ship_ka = fc["shipped_known_attack_family_attribution"]
    assert ship_ka["n_known_attack"] == 230
    assert ship_ka["correct_a"] == 215
    assert ship_ka["correct_b"] == 207
    assert ship_ka["net_diff_a_minus_b"] == 8
    m_full_20 = next(
        m for m in fc["by_val_fpr_cap"]["2.0%"]["models"] if str(m["model"]).startswith("Full TriLens")
    )
    assert m_full_20["ood_auroc_vs_all_known_n_pos"] == 238
    assert m_full_20["ood_auroc_vs_all_known_n_neg"] == 2657
    assert m_full_20["ood_auroc_vs_benign_n_pos"] == 238
    assert m_full_20["ood_auroc_vs_benign_n_neg"] == 2427
    assert "macro_f1_all_6_classes" in m_full_20 and "macro_f1_present_classes" in m_full_20

    # 2. forensic_audits.json: route reliability (218 vs 2,677), 215 vs 207 attribution, staffing ceiling algebra
    fa = json.loads((ev / "forensic_audits.json").read_text(encoding="utf-8"))
    assert fa["sealed_test_touched"] is False
    rr = fa["route_conditional_reliability_report_test"]
    assert rr["route_count_identity_ok"] is True
    assert rr["tier1_fast_exit"]["n_windows"] == 218
    assert rr["tier1_fast_exit"]["benign_windows"] == 217
    assert rr["tier1_fast_exit"]["known_attack_windows"] == 1
    assert rr["tier2_full_neural"]["n_windows"] == 2677
    assert fa["paired_known_attack_family_attribution"]["correct_a"] == 215
    assert fa["paired_known_attack_family_attribution"]["correct_b"] == 207
    sca = fa["clinic_prevalence_sensitivity"]["staffing_ceiling_algebra"]
    assert sca["at_0_1pct_prevalence_60min_30_slots"]["max_benign_fpr_pct"] == pytest.approx(0.163, abs=0.005)
    assert sca["true_referral_only_saturation_prevalence_30_slots_pct"] == pytest.approx(0.286, abs=0.005)
    assert sca["all_paired_prevalence_cis_cross_zero"] is True
    assert sca["paired_prevalence_cis_total_count"] == 10

    # 3. workbook_experiments.json: chronological queue replay, per-prefix hard_neg table, cold-start & later-block onboarding
    wb = json.loads((ev / "workbook_experiments.json").read_text(encoding="utf-8"))
    assert wb["sealed_test_touched"] is False
    cr_ton = wb["exp3_analyst_queue_simulation"]["chronological_shift_replay"]["report_test"]
    assert cr_ton["strictly_causal"] is True
    assert cr_ton["all_unknown_episodes_in_split"] == 47
    assert cr_ton["eligible_unknown_episodes_escalated"] == 27
    for k_lbl in ("K_15", "K_30"):
        assert k_lbl in cr_ton["by_capacity"]
        for pol in ("fifo", "host_hour_episode_priority", "reserved_unknown_lane_episode"):
            p_blk = cr_ton["by_capacity"][k_lbl][pol]
            assert p_blk["strictly_causal"] is True
            assert "all_episode_unknown_recall" in p_blk
            assert "eligible_episode_unknown_recall" in p_blk
            assert "arrival_to_review_delay_min_all_reviewed" in p_blk
            assert "quiet_vs_bursty_summary" in p_blk
    assert "cic2017" in wb["exp3_analyst_queue_simulation"]["chronological_shift_replay"]

    ps_tbl = wb["exp9_natural_text_counterfactuals_and_hard_neg"]["strings_parquet_hard_neg_audit"][
        "protocol_split_hard_neg_table"
    ]["by_prefix"]
    assert ps_tbl["all"]["n_strings"] == 230
    assert ps_tbl["dns"]["char_ngram_ap"] > ps_tbl["dns"]["minilm_ap"]
    assert ps_tbl["uri"]["char_ngram_ap"] > ps_tbl["uri"]["minilm_ap"]
    assert ps_tbl["all"]["minilm_ap"] > ps_tbl["all"]["char_ngram_ap"]
    assert ps_tbl["tls"]["minilm_ap"] is None and ps_tbl["ua"]["minilm_ap"] is None

    cs_aud = wb["exp8_causal_same_host_sparse_history"]["cold_start_vs_history_rich_24h_audit"]
    assert cs_aud["cold_start_0_prior_in_24h"]["recovered_sparse_unknowns"] == 0
    assert cs_aud["n_recovered_hosts"] == 2

    onb = wb["site_onboarding_later_block_audit"]
    assert onb["strictly_causal"] is True
    for ds_key in ("report_test_benign", "cic2017_benign"):
        ds_blk = onb["datasets"][ds_key]["splits"]
        for sp_key in ("early_30_late_70", "early_50_late_50"):
            assert ds_blk[sp_key]["strictly_chronological_causal"] is True
            assert ds_blk[sp_key]["early_slot_range"][1] <= ds_blk[sp_key]["late_slot_range"][0]

    # 4. retrieval_eval.json: LOCO comparator breakdown
    ret = json.loads((ev / "retrieval_eval.json").read_text(encoding="utf-8"))
    bfa = ret["by_family_availability"]
    assert bfa["family_supplied"]["retriever_hits"] == 12
    assert bfa["family_supplied"]["loco_comparator_hits"] == 12
    assert bfa["family_absent"]["retriever_hits"] == 10
    assert bfa["family_absent"]["loco_comparator_hits"] == 6
    assert bfa["overall"]["retriever_hits"] == 22
    assert bfa["overall"]["loco_comparator_hits"] == 18
