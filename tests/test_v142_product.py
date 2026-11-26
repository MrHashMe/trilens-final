"""Comprehensive unit & integration tests for TriLens v1.4.2 product core, trust, privacy & policy upgrades."""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
from conftest import needs_data, needs_release, rows
from loguru import logger

from trilens.cli import build_parser, main
from trilens.data.dataset import UNKNOWN, WindowSet, classes, load_windows
from trilens.data.zeek import write_zeek
from trilens.monitoring.monitor import DriftMonitor, SiteBaseline, calibrate_site_from_verdicts
from trilens.pipeline.demo import (
    assess,
    pseudonymize_host_ip,
    run_predict,
)
from trilens.pipeline.feedback import (
    CV_REFERENCE_NOTE,
    FeedbackRecord,
    FeedbackReservoir,
    _binary_target,
    _one_sided_binomial_upper_bound,
    load_feedback,
    simulate_retrain,
)
from trilens.pipeline.feedback import (
    record as record_feedback,
)
from trilens.pipeline.rules import format_rule_hit, load_rules, match
from trilens.pipeline.triage import (
    Scorer,
    Thresholds,
    load_conn_only_thresholds,
    load_thresholds,
)
from trilens.pipeline.verdict import (
    Evidence,
    PerViewScores,
    Provenance,
    Verdict,
    Views,
    cannot_assess,
    make_verdict_id,
)
from trilens.retrieval.evidence import _extract_confirmed_attack_label
from trilens.ui.app import (
    build_detail_evidence_payload,
    build_host_hour_rollup,
    compute_window_visual_arrays,
    format_decision_signal,
    format_queue_rows,
    submit_ui_feedback,
)

PROV = Provenance(config_hash="404bae16586b59c3", git_sha="v142test")


def _make_verdict(
    *,
    verdict: str = "normal",
    reason: str = "normal_above_theta",
    family: str | None = None,
    tactic: str | None = None,
    score_origin: str = "tier2_neural",
    routing_reason: str = "tier2_full_neural",
    tier2_skipped: bool = False,
    sensor_id: str = "default",
    capture_id: str = "cap-001122334455",
    host: str = "192.168.10.21",
    slot: int = 5800000,
    timing_ms: float | None = 8.5,
    tier_reached: int = 2,
    rule_evidence: str | None = None,
    confidence: float = 0.96,
    class_probability: float | None = 0.96,
    review_priority: float | None = None,
    conn_probs: dict[str, float] | None = None,
    image_probs: dict[str, float] | None = None,
) -> Verdict:
    wid = f"{host}|{slot}"
    vid = make_verdict_id(host, slot, PROV, sensor_id=sensor_id)
    probs = {"normal": 0.96, "scanning": 0.04}
    if conn_probs is None and not tier2_skipped:
        conn_probs = probs
    return Verdict(
        verdict_id=vid,
        severity_id={"normal": 1, "anomalous": 3, "malicious": 4}[verdict],
        sensor_id=sensor_id,
        capture_id=capture_id,
        window_id=wid,
        host=host,
        start_time=float(slot * 300),
        end_time=float((slot + 1) * 300),
        verdict=verdict,  # type: ignore[arg-type]
        reasons=[reason],  # type: ignore[list-item]
        family=family,
        tactic=tactic,
        confidence=confidence,
        class_probability=class_probability,
        review_priority=review_priority,
        rule_evidence=rule_evidence,
        score_origin=score_origin,  # type: ignore[arg-type]
        routing_reason=routing_reason,
        tier2_skipped=tier2_skipped,
        timing_ms=timing_ms,
        views=Views(conn=not tier2_skipped, strings=False, image=image_probs is not None),
        evidence=Evidence(
            class_probs=probs,
            per_view=PerViewScores(
                conn_probs=conn_probs,
                image_probs=image_probs,
                disagreement_traffic=0.0,
                disagreement_score=0.0,
            ),
            ood_knn_distance=0.05,
            ood_energy=-1.5,
            tier_reached=tier_reached,  # type: ignore[arg-type]
            rule_ids=["R001"] if reason == "tier0_rule" else [],
            n_events=20,
            n_events_scored=20,
            distinct_peers=3,
            summary=f"Host {host} verdict={verdict}.",
        ),
        provenance=PROV,
    )


# ---------------------------------------------------------------- 1. Confirm feedback mapping & dispositions


def test_ui_feedback_dispositions_binary_targets_and_confirmed_case_retrieval(tmp_path):
    """Finding 1 / Rec #2: UI confirm/correct/override persists exact dispositions & excludes unresolved/legacy."""
    fb_file = tmp_path / "feedback.jsonl"

    v_norm = _make_verdict(
        verdict="normal",
        reason="normal_above_theta",
        sensor_id="clinic-west",
        host="192.168.10.21",
        slot=5800000,
    )
    v_anom = _make_verdict(
        verdict="anomalous",
        reason="views_disagree",
        score_origin="abstention",
        routing_reason="tier2_abstention_views_disagree",
        class_probability=None,
        review_priority=0.82,
        confidence=0.82,
        sensor_id="clinic-west",
        host="192.168.10.42",
        slot=5800001,
    )
    v_mal = _make_verdict(
        verdict="malicious",
        reason="tier0_rule",
        family="scanning",
        tactic="TA0043 Reconnaissance",
        score_origin="tier0_rule",
        routing_reason="tier0_deterministic_rule",
        tier_reached=0,
        confidence=1.0,
        class_probability=None,
        rule_evidence="R001 (scanning; TA0043 Reconnaissance) — deterministic signature match",
        sensor_id="clinic-west",
        host="192.168.10.88",
        slot=5800002,
    )

    # Confirm on normal -> confirmed_benign (target = 0.0)
    fb_norm = submit_ui_feedback(
        v_norm, "confirm", out=fb_file, analyst="V1", reason_text="Routine workstation."
    )
    assert fb_norm.disposition == "confirmed_benign"
    assert fb_norm.corrected_label == "benign"
    assert fb_norm.original_verdict == "normal"
    assert fb_norm.score_origin == "tier2_neural"
    assert fb_norm.sensor_id == "clinic-west"
    assert fb_norm.capture_id == v_norm.capture_id
    assert _binary_target(fb_norm) == 0.0

    # Confirm on anomalous -> appropriate_referral_unresolved (target = None; excluded until resolved!)
    fb_anom = submit_ui_feedback(
        v_anom, "confirm", out=fb_file, analyst="V1", reason_text="Good referral; pending IR."
    )
    assert fb_anom.disposition == "appropriate_referral_unresolved"
    assert fb_anom.corrected_label is None
    assert fb_anom.original_verdict == "anomalous"
    assert fb_anom.score_origin == "abstention"
    assert _binary_target(fb_anom) is None

    # Confirm on malicious -> confirmed_malicious_family (resolves family, target = 1.0, retrieval-eligible!)
    fb_mal = submit_ui_feedback(
        v_mal, "confirm", out=fb_file, analyst="V1", reason_text="Verified Nmap scan."
    )
    assert fb_mal.disposition == "confirmed_malicious_family"
    assert fb_mal.corrected_label == "scanning"
    assert fb_mal.original_family == "scanning"
    assert fb_mal.corrected_tactic == "TA0043 Reconnaissance"
    assert _binary_target(fb_mal) == 1.0

    # Explicit corrections -> corrected_benign (0.0) and corrected_attack_family (1.0)
    fb_corr_ben = submit_ui_feedback(
        v_anom,
        "reject",
        out=fb_file,
        analyst="V2",
        corrected_label="benign",
        reason_text="Approved vendor scan.",
    )
    assert fb_corr_ben.disposition == "corrected_benign"
    assert fb_corr_ben.corrected_label == "benign"
    assert _binary_target(fb_corr_ben) == 0.0

    fb_corr_atk = submit_ui_feedback(
        v_anom,
        "relabel",
        out=fb_file,
        analyst="V2",
        corrected_label="backdoor",
        reason_text="Confirmed C2 implant.",
    )
    assert fb_corr_atk.disposition == "corrected_attack_family"
    assert fb_corr_atk.corrected_label == "backdoor"
    assert fb_corr_atk.corrected_tactic == "TA0011 Command and Control"
    assert _binary_target(fb_corr_atk) == 1.0

    # Legacy unlabeled confirm row (corrected_label="" and disposition="") stays visible in logs but excluded (None)
    legacy_raw = {
        "verdict_id": "99999999-9999-4999-8999-999999999999",
        "window_id": "192.168.10.50|5800003",
        "analyst_action": "confirm",
        "corrected_label": "",
        "disposition": "",
        "reason_text": "Legacy confirm before v1.4.2.",
        "analyst": "V0",
        "timestamp_utc": "2026-11-24T00:00:00+00:00",
    }
    with fb_file.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(legacy_raw) + "\n")

    loaded = load_feedback(fb_file)
    assert len(loaded) == 6
    legacy_rec = loaded[-1]
    assert legacy_rec.corrected_label is None and legacy_rec.disposition == ""
    assert _binary_target(legacy_rec) is None

    # Retrieval check (direct integration with EvidenceRetriever's confirmed-case filter):
    # confirmed malicious & corrected attack family are eligible; benign/unresolved/legacy are NOT!
    retrieved_labels = [_extract_confirmed_attack_label(r.model_dump()) for r in loaded]
    assert retrieved_labels == [None, None, "scanning", None, "backdoor", None]


# ---------------------------------------------------------------- 2. Feedback promotion gate insufficient_evidence


def test_feedback_promotion_gate_insufficient_evidence_and_exact_paired_bounds(tmp_path, cfg, monkeypatch):
    """Finding 2 / Rec #4: empty gate, 1-class feedback, and unmatched windows return insufficient_evidence."""
    tcfg = cfg.model_copy(update={"paths": cfg.paths.model_copy(update={"outputs": tmp_path})})
    rng = np.random.default_rng(7)
    x_2cls = np.vstack([rng.normal(2.0, 0.1, size=(6, 4)), rng.normal(-2.0, 0.1, size=(6, 4))])
    y_2cls = np.array([1.0] * 6 + [0.0] * 6)
    gate_clean = rng.normal(-2.0, 0.1, size=(200, 4))
    gate_base_zero = np.zeros(200, dtype=bool)

    fb_2cls = tmp_path / "fb_2cls.jsonl"
    recs_2cls = [
        FeedbackRecord(
            verdict_id=f"vid-2cls-{i:04d}",
            window_id=f"10.0.0.1|{100 + i}",
            analyst_action="relabel" if i < 6 else "reject",
            corrected_label="backdoor" if i < 6 else "benign",
            disposition="corrected_attack_family" if i < 6 else "corrected_benign",
            timestamp_utc="2026-11-25T00:00:00+00:00",
        )
        for i in range(12)
    ]
    fb_2cls.write_text("\n".join(r.model_dump_json() for r in recs_2cls) + "\n", encoding="utf-8")

    # (a) Empty benign gate -> insufficient_evidence
    monkeypatch.setattr(
        "trilens.pipeline.feedback._extract_frozen_feedback_embeddings",
        lambda *_a, **_kw: (x_2cls, y_2cls, "mock_z_fused", 12, 0, None, None),
    )
    rep_empty_gate = simulate_retrain(
        tcfg, feedback_path=fb_2cls, out_path=tmp_path / "r1.json", scorer=object()
    )
    assert rep_empty_gate.promotion_status == "insufficient_evidence"
    assert rep_empty_gate.shadow_promotion_allowed is False
    assert rep_empty_gate.benign_fpr_gate_passed is False
    assert rep_empty_gate.cv_passed is False
    assert rep_empty_gate.cv_reference_note == CV_REFERENCE_NOTE
    assert rep_empty_gate.release_checkpoints_mutated is False

    # (b) One-class matched feedback (6 positives, 0 matched negatives; even with 16 benign anchors!) -> insufficient_evidence
    x_1cls = np.vstack([rng.normal(2.0, 0.1, size=(6, 4)), rng.normal(-2.0, 0.1, size=(16, 4))])
    y_1cls = np.array([1.0] * 6 + [0.0] * 16)
    monkeypatch.setattr(
        "trilens.pipeline.feedback._extract_frozen_feedback_embeddings",
        lambda *_a, **_kw: (x_1cls, y_1cls, "mock_z_fused", 6, 16, gate_clean, gate_base_zero),
    )
    rep_1cls = simulate_retrain(tcfg, feedback_path=fb_2cls, out_path=tmp_path / "r2.json", scorer=object())
    assert rep_1cls.matched_feedback_classes == 1
    assert rep_1cls.promotion_status == "insufficient_evidence"
    assert rep_1cls.shadow_promotion_allowed is False
    assert rep_1cls.benign_fpr_gate_passed is False
    assert rep_1cls.cv_passed is False

    # (c) Unmatched external windows (matched_real == 0) -> insufficient_evidence
    monkeypatch.setattr(
        "trilens.pipeline.feedback._extract_frozen_feedback_embeddings",
        lambda *_a, **_kw: (
            np.zeros((0, 4), dtype=np.float64),
            np.zeros((0,), dtype=np.float64),
            "mock_z_fused",
            0,
            0,
            gate_clean,
            gate_base_zero,
        ),
    )
    rep_unmatched = simulate_retrain(
        tcfg, feedback_path=fb_2cls, out_path=tmp_path / "r3.json", scorer=object()
    )
    assert rep_unmatched.matched_real_windows == 0
    assert rep_unmatched.promotion_status == "insufficient_evidence"
    assert rep_unmatched.shadow_promotion_allowed is False
    assert rep_unmatched.benign_fpr_gate_passed is False
    assert rep_unmatched.cv_passed is False

    # (d) Complete valid case -> approved with exact paired action counts + one-sided 95% binomial upper bound
    monkeypatch.setattr(
        "trilens.pipeline.feedback._extract_frozen_feedback_embeddings",
        lambda *_a, **_kw: (x_2cls, y_2cls, "mock_z_fused", 12, 0, gate_clean, gate_base_zero),
    )
    rep_ok = simulate_retrain(tcfg, feedback_path=fb_2cls, out_path=tmp_path / "r4.json", scorer=object())
    assert rep_ok.promotion_status == "approved"
    assert rep_ok.shadow_promotion_allowed is True
    assert rep_ok.benign_fpr_gate_passed is True
    assert rep_ok.cv_passed is True
    assert rep_ok.n_benign_flipped_to_esc == 0
    assert rep_ok.n_esc_flipped_to_benign == 0
    expected_ub0 = 1.0 - (0.05 ** (1.0 / 200))
    assert rep_ok.one_sided_95_binomial_upper_bound == pytest.approx(round(expected_ub0, 4), abs=1e-4)
    assert _one_sided_binomial_upper_bound(3, 200, alpha=0.05) > 0.015


# ---------------------------------------------------------------- 3. Score origin truthfulness across all 4 regimes


def test_score_origin_tier1_fast_exit_json_and_ui_never_fake_neural_agreement(tmp_path, cfg):
    """Finding 9 / Rec #3 (Tier-1 fast exit): conn_probs=None, image_probs=None, tier2_skipped=True, honest UI."""

    class _FastExitScorer:
        def __init__(self):
            self.rules = load_rules()
            self.cache: dict[str, float] = {}

        def score_windows(
            self,
            ws,
            th,
            *,
            filtered_strings=None,
            benign_string_cache=None,
            use_text=True,
            per_window_timing=False,
        ):
            n = len(ws)
            k = len(classes(cfg))
            fused = np.zeros((n, k), dtype=np.float64)
            fused[:, 0] = 0.992
            fused[:, 1:] = 0.008 / (k - 1)
            return {
                "fused_probs": fused,
                "conn_probs": np.full((n, k), np.nan, dtype=np.float64),
                "image_probs": np.full((n, k), np.nan, dtype=np.float64),
                "string_scores": np.full(n, np.nan, dtype=np.float64),
                "rules": [[] for _ in range(n)],
                "verdict": np.array(["normal"] * n, dtype=object),
                "reason": np.array(["tier1_filtered"] * n, dtype=object),
                "family_idx": np.full(n, -1, dtype=np.int64),
                "ood_knn": np.zeros(n, dtype=np.float64),
                "ood_energy": np.zeros(n, dtype=np.float64),
                "tier_reached": np.ones(n, dtype=np.int64),
                "disagreement_traffic": np.zeros(n, dtype=np.float64),
                "disagreement_text": np.full(n, np.nan, dtype=np.float64),
                "disagreement_score": np.zeros(n, dtype=np.float64),
                "dissenting_view": np.full(n, None, dtype=object),
                "score_origin": np.array(["tier1_screen"] * n, dtype=object),
                "routing_reason": np.array(["tier1_routine_fast_exit"] * n, dtype=object),
                "tier2_skipped": np.ones(n, dtype=bool),
                "timing_ms": np.full(n, 0.35, dtype=np.float64),
            }

    d = tmp_path / "fast_exit"
    write_zeek(rows(4).with_columns(label=pl.lit(None, pl.Int8), family=pl.lit(None, pl.String)), d)
    th = Thresholds(
        temperature=1.0,
        theta=0.5,
        tau_m=0.8,
        tau_s=0.95,
        budget=0.02,
        string_extra_budget=0.005,
        validation={},
        provenance={},
    )
    v = assess(d, cfg, _FastExitScorer(), th, PROV)[0]  # type: ignore[arg-type]
    rt = Verdict.model_validate_json(v.model_dump_json())
    assert rt.score_origin == "tier1_screen"
    assert rt.routing_reason == "tier1_routine_fast_exit"
    assert rt.tier2_skipped is True
    assert rt.class_probability is None
    assert rt.views == Views(conn=False, strings=False, image=False)
    assert rt.evidence is not None
    assert rt.evidence.per_view.conn_probs is None
    assert rt.evidence.per_view.image_probs is None
    sig = format_decision_signal(rt)
    assert sig["kind"] == "tier1_screen"
    assert sig["score_origin"] == "tier1_screen"
    assert "Tier-1 screen" in sig["badge"] and "skipped" in sig["badge"].lower()
    assert "calibrated fused confidence" not in sig["badge"].lower()
    payload = build_detail_evidence_payload(rt)
    assert (
        payload["tier2_skipped"] is True and payload["conn_probs"] is None and payload["image_probs"] is None
    )


def test_score_origin_tier0_rule_json_and_ui(tmp_path, cfg):
    """Finding 9 / Rec #3 (Tier-0 deterministic rule): explicit tier0_rule origin in JSON & UI."""
    v_rule = _make_verdict(
        verdict="malicious",
        reason="tier0_rule",
        family="scanning",
        tactic="TA0043 Reconnaissance",
        score_origin="tier0_rule",
        routing_reason="tier0_deterministic_rule",
        tier_reached=0,
        confidence=1.0,
        class_probability=None,
        rule_evidence="R001 (scanning; TA0043 Reconnaissance) — deterministic signature match",
    )
    rt = Verdict.model_validate_json(v_rule.model_dump_json())
    assert rt.score_origin == "tier0_rule" and rt.tier2_skipped is False
    sig = format_decision_signal(rt)
    assert sig["kind"] == "rule_evidence" and sig["score_origin"] == "tier0_rule"
    assert "Tier-0 deterministic rule" in sig["badge"]


def test_score_origin_tier2_neural_json_and_ui():
    """Finding 9 / Rec #3 (Tier-2 calibrated neural): explicit tier2_neural origin in JSON & UI."""
    v_t2 = _make_verdict(
        verdict="normal",
        reason="normal_above_theta",
        score_origin="tier2_neural",
        routing_reason="tier2_full_neural",
        tier2_skipped=False,
        class_probability=0.985,
        confidence=0.985,
    )
    rt = Verdict.model_validate_json(v_t2.model_dump_json())
    assert rt.score_origin == "tier2_neural" and rt.tier2_skipped is False
    assert rt.evidence is not None and rt.evidence.per_view.conn_probs is not None
    sig = format_decision_signal(rt)
    assert sig["kind"] == "class_probability" and sig["score_origin"] == "tier2_neural"
    assert "Tier-2 calibrated neural" in sig["badge"]


def test_score_origin_abstention_json_and_ui():
    """Finding 9 / Rec #3 (Tier-2 abstention): explicit abstention origin in JSON & UI."""
    v_abs = _make_verdict(
        verdict="anomalous",
        reason="ood_knn",
        score_origin="abstention",
        routing_reason="tier2_abstention_ood_knn",
        tier2_skipped=False,
        class_probability=None,
        review_priority=0.89,
        confidence=0.89,
    )
    rt = Verdict.model_validate_json(v_abs.model_dump_json())
    assert rt.score_origin == "abstention" and rt.tier2_skipped is False
    sig = format_decision_signal(rt)
    assert sig["kind"] == "review_priority" and sig["score_origin"] == "abstention"
    assert "Tier-2 abstention urgency" in sig["badge"]

    v_ca = cannot_assess("malformed_input", "missing conn.log", PROV, sensor_id="clinic-west")
    rt_ca = Verdict.model_validate_json(v_ca.model_dump_json())
    assert rt_ca.score_origin == "cannot_assess" and rt_ca.sensor_id == "clinic-west"
    sig_ca = format_decision_signal(rt_ca)
    assert sig_ca["kind"] == "cannot_assess" and sig_ca["score_origin"] == "cannot_assess"


# ---------------------------------------------------------------- 4. Multi-sensor identity & repeat-import stability


def test_overlapping_sensors_distinct_cases_stable_repeat_ids_visuals_and_feedback(
    tmp_path, cfg, monkeypatch
):
    """Finding 3 / Rec #5: 2 sensors sharing 192.168.1.10 + slot -> 2 cases, stable repeat IDs, exact visuals & feedback."""

    class _SensorStubScorer:
        def __init__(self, _cfg):
            self.rules = load_rules()
            self.cache: dict[str, float] = {}
            self.k = len(classes(_cfg))

        def provenance(self, _):
            return PROV

        def conn_logits(self, ws):
            out = np.zeros((len(ws), self.k), dtype=np.float32)
            out[:, 0] = 0.2
            out[:, 1] = 0.2  # anomalous low_confidence unless rule hits
            return out

        def string_scores(self, per_window):
            return np.full(len(per_window), np.nan)

        def rule_hits(self, ws):
            return [
                [format_rule_hit(r) for r in match(self.rules, list(s or []), h)]
                for s, h in ws.meta.select("strings", "orig_h").iter_rows()
            ]

    th = Thresholds(
        temperature=1.0,
        theta=0.5,
        tau_m=0.8,
        tau_s=0.95,
        budget=0.02,
        string_extra_budget=0.005,
        validation={},
        provenance={},
    )
    monkeypatch.setattr("trilens.pipeline.demo.Scorer", _SensorStubScorer)
    monkeypatch.setattr("trilens.pipeline.demo.load_thresholds", lambda _: th)
    monkeypatch.setattr("trilens.pipeline.demo._try_load_retriever", lambda _: None)

    # Identical host 192.168.1.10 and identical 5-minute slot 5800000 across 2 distinct sensors!
    fleet1 = tmp_path / "import_one"
    s_a = fleet1 / "sensor_a"
    s_b = fleet1 / "sensor_b"
    write_zeek(
        rows(5, host="192.168.1.10", t0=1_740_000_010.0, resp_p=443).with_columns(
            label=pl.lit(None, pl.Int8), family=pl.lit(None, pl.String)
        ),
        s_a,
    )
    write_zeek(
        rows(
            25, host="192.168.1.10", t0=1_740_000_010.0, resp_p=80, http_user_agent="Hydra v9.1"
        ).with_columns(label=pl.lit(None, pl.Int8), family=pl.lit(None, pl.String)),
        s_b,
    )

    out1 = tmp_path / "out_run1"
    run_predict(fleet1, cfg, out_dir=out1)
    vs1 = [
        Verdict.model_validate_json(ln)
        for ln in (out1 / "verdicts.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert len(vs1) == 2
    by_s1 = {v.sensor_id: v for v in vs1}
    assert set(by_s1) == {"sensor_a", "sensor_b"}
    assert by_s1["sensor_a"].window_id == by_s1["sensor_b"].window_id == "192.168.1.10|5800000"
    assert by_s1["sensor_a"].verdict_id != by_s1["sensor_b"].verdict_id
    assert by_s1["sensor_a"].capture_id != by_s1["sensor_b"].capture_id
    assert str(tmp_path) not in by_s1["sensor_a"].sensor_id

    # Repeat import from a DIFFERENT absolute OS path -> IDENTICAL verdict_ids & capture_ids!
    fleet2 = tmp_path / "second_mount_location" / "nested_copy"
    shutil.copytree(fleet1, fleet2)
    out2 = tmp_path / "out_run2"
    run_predict(fleet2, cfg, out_dir=out2)
    vs2 = [
        Verdict.model_validate_json(ln)
        for ln in (out2 / "verdicts.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    by_s2 = {v.sensor_id: v for v in vs2}
    assert by_s2["sensor_a"].verdict_id == by_s1["sensor_a"].verdict_id
    assert by_s2["sensor_b"].verdict_id == by_s1["sensor_b"].verdict_id
    assert by_s2["sensor_a"].capture_id == by_s1["sensor_a"].capture_id
    assert by_s2["sensor_b"].capture_id == by_s1["sensor_b"].capture_id

    # Rollup keeps the two sensors as 2 distinct escalated episodes
    rollup = build_host_hour_rollup(vs1, window_seconds=300)
    assert len(rollup) == 2
    assert {r["sensor_id"] for r in rollup} == {"sensor_a", "sensor_b"}
    assert len({r["episode_id"] for r in rollup}) == 2

    # Exact distinct visual arrays per source path keyed by verdict_id
    sources = {by_s1["sensor_a"].verdict_id: s_a, by_s1["sensor_b"].verdict_id: s_b}
    vis_a = compute_window_visual_arrays(sources[by_s1["sensor_a"].verdict_id], "192.168.1.10|5800000")
    vis_b = compute_window_visual_arrays(sources[by_s1["sensor_b"].verdict_id], "192.168.1.10|5800000")
    assert vis_a is not None and vis_b is not None
    assert not np.allclose(vis_a[0], vis_b[0])

    # Independent feedback for sensor_a and sensor_b never collide in FeedbackReservoir
    fb_path = tmp_path / "multi_fb.jsonl"
    fb_a = submit_ui_feedback(
        by_s1["sensor_a"], "reject", out=fb_path, analyst="V1", corrected_label="benign"
    )
    fb_b = submit_ui_feedback(by_s1["sensor_b"], "confirm", out=fb_path, analyst="V1")
    res = FeedbackReservoir(capacity=400, seed=7)
    res.extend([fb_a, fb_b])
    assert len(res.items) == 2
    assert len(res.ledger_ids()) == 2
    assert {r.sensor_id for r in res.items} == {"sensor_a", "sensor_b"}


# ---------------------------------------------------------------- 5. True per-window timing p95 & monitor clarity


def test_true_per_window_timing_mixture_p95_not_repeated_mean(tmp_path, cfg):
    """Finding 10 / Rec #11: 90x1ms + 10x101ms mixture gives p95 >= 100 ms (NOT 11 ms repeated mean!)."""
    bl = SiteBaseline(
        site_source="timing_test",
        calibrated_utc="2026-11-25T00:00:00+00:00",
        n_windows=100,
        psi_bin_edges=[0.0, 0.25, 0.5, 0.75, 1.0],
        p_normal_hist=[0.02, 0.02, 0.02, 0.94],
        baseline_string_rate=0.0,
        baseline_ood_disagree_rate=0.0,
        baseline_cannot_assess_rate=0.0,
        baseline_latency_p95_ms=25.0,
    )
    mcfg = cfg.monitoring.model_copy(
        update={"rolling_window": 100, "latency_p95_warn_ms": 50.0, "latency_p95_crit_ms": 95.0}
    )
    mon = DriftMonitor(bl, mcfg)
    verdicts_100 = [
        _make_verdict(
            slot=5800000 + i,
            timing_ms=1.0 if i < 90 else 101.0,
            tier2_skipped=False,
        )
        for i in range(100)
    ]
    # Also mix in 20 Tier-1 skipped windows (0.2 ms) — MUST NOT dilute Tier-2 p95!
    skipped_20 = [
        _make_verdict(
            slot=5900000 + i,
            reason="tier1_filtered",
            score_origin="tier1_screen",
            routing_reason="tier1_routine_fast_exit",
            tier2_skipped=True,
            tier_reached=1,
            class_probability=None,
            timing_ms=0.2,
        )
        for i in range(20)
    ]
    for v in verdicts_100:
        mon.observe(v)
    for v in skipped_20:
        mon.observe(v)
    for idx in range(15):
        mon.observe_feedback("reject" if idx < 10 else "confirm")

    rep = mon.evaluate(emit_logs=False)
    sig_lat = next(s for s in rep.signals if s.signal == "tier2_latency_p95_ms")
    assert sig_lat.value >= 100.0, f"p95 collapsed toward mean 11ms: got {sig_lat.value}"
    assert sig_lat.level == "critical"
    assert sig_lat.denominator == 100
    assert rep.timing_scope == "tier2_evaluated_only"
    assert rep.tier2_latency_sample_count == 100
    assert rep.feedback_denominator == 15
    assert rep.feedback_observation_window_count == 120
    sig_fb = next(s for s in rep.signals if s.signal == "feedback_override_rate")
    assert sig_fb.denominator == 15 and sig_fb.observation_window_count == 120

    # Also check calibrate_site_from_verdicts reads true verdict.timing_ms & preserves tail p95 >= 100 ms
    bl_out = calibrate_site_from_verdicts([*verdicts_100, *skipped_20], tmp_path / "bl.json", "mix")
    assert bl_out.baseline_latency_p95_ms >= 100.0


# ---------------------------------------------------------------- 6. Runnable --policy conn_only & parity


def test_cli_policy_and_sensor_id_flags_and_no_text_requirement(tmp_path, monkeypatch):
    """Rec #9: CLI parses --policy conn_only & --sensor-id and skips text backbone check under conn_only."""
    from trilens import cli as cli_mod
    from trilens.pipeline import demo as demo_mod

    parser = build_parser()
    ns = parser.parse_args(
        [
            "predict",
            "samples/demo_synthetic/clinic_c2_beacon",
            "--policy",
            "conn_only",
            "--sensor-id",
            "clinic-east",
        ]
    )
    assert ns.policy == "conn_only" and ns.sensor_id == "clinic-east"

    seen: list[dict[str, object]] = []
    text_checks = {"count": 0}

    def _fake_predict(target, cfg, **kw):
        seen.append(kw)
        return SimpleNamespace(inputs=[])

    def _count_text_need(_cfg):
        text_checks["count"] += 1

    monkeypatch.setattr(cli_mod, "_need", lambda *a, **k: None)
    monkeypatch.setattr(cli_mod, "_need_text_backbone", _count_text_need)
    monkeypatch.setattr(demo_mod, "run_predict", _fake_predict)

    main(
        [
            "predict",
            str(tmp_path),
            "--out",
            str(tmp_path / "p_conn"),
            "--policy",
            "conn_only",
            "--sensor-id",
            "s1",
        ]
    )
    assert text_checks["count"] == 0
    assert seen[-1]["policy"] == "conn_only" and seen[-1]["sensor_id"] == "s1"


@needs_data
@needs_release
def test_conn_only_policy_routing_parity_with_fair_comparison(tmp_path, cfg):
    """Rec #9: --policy conn_only matches fair_comparison.py's 256-d Conn-only + kNN decisions 100%."""
    from trilens.evaluation.matched_budget import _decide_compat, _tune_on_val_for_cap
    from trilens.evaluation.scoring import score_window_set
    from trilens.models.ood import DeepKNN, l2_normalize
    from trilens.models.train import predict_conn

    th_full = load_thresholds(cfg.pipeline.thresholds_file)
    th_conn = load_conn_only_thresholds(cfg, base_th=th_full)
    sc_conn = Scorer(cfg, with_text=False)
    names = classes(cfg)

    tr = load_windows(cfg, ("train",), purpose="test_conn_only_parity")
    va = load_windows(cfg, ("val",), purpose="test_conn_only_parity")

    # Exact fair_comparison.py Conn-only + 256-d kNN reference path on val
    _, emb_tr = predict_conn(sc_conn.conn, tr, return_both=True)
    _, emb_va = predict_conn(sc_conn.conn, va, return_both=True)
    knn_ref = DeepKNN(k=int(cfg.ood.k), metric=cfg.ood.metric, space="fused").fit(
        l2_normalize(emb_tr[tr.y != UNKNOWN])
    )
    ood_va_ref = knn_ref.score(l2_normalize(emb_va))
    sb_va = score_window_set(sc_conn, va, th_full, cfg, use_text=False, short_circuit_tier1=False)
    sel_conn = _tune_on_val_for_cap(
        y_val=va.y,
        probs_val=sb_va.probs_conn,
        scenario=cfg.cost_scenarios.S1,
        cap=0.02,
        ood_val=ood_va_ref,
        rules_val=sb_va.rules,
        require_normal_argmax=bool(getattr(cfg.triage, "require_normal_argmax", True)),
        class_names=names,
    )

    # Select a fixed diverse case set (20 benign + 20 known attacks + 20 unknown injection windows = 60 cases)
    ben_idx = np.flatnonzero(va.y == 0)[:20]
    atk_idx = np.flatnonzero((va.y > 0) & (va.y != UNKNOWN))[:20]
    unk_idx = np.flatnonzero(va.y == UNKNOWN)[:20]
    sel_idx = np.concatenate([ben_idx, atk_idx, unk_idx]).astype(np.int64)
    sub_ws = WindowSet(
        meta=va.meta[sel_idx.tolist()],
        events=[va.events[int(i)] for i in sel_idx],
        context=va.context[sel_idx],
        y=va.y[sel_idx],
        rasters=va.rasters[sel_idx] if va.rasters is not None else None,
        series=va.series[sel_idx] if va.series is not None else None,
        periodicity_peak=va.periodicity_peak[sel_idx] if va.periodicity_peak is not None else None,
    )

    ref_v, ref_r, ref_f = _decide_compat(
        sb_va.probs_conn[sel_idx],
        np.full(len(sel_idx), np.nan, dtype=np.float64),
        [sb_va.rules[int(i)] for i in sel_idx],
        float(sel_conn["theta"]),
        float(sel_conn["tau_m"]),
        ood_distance=ood_va_ref[sel_idx],
        lambda_ood=float(sel_conn["lambda_ood"]),
        require_normal_argmax=bool(getattr(cfg.triage, "require_normal_argmax", True)),
        class_names=names,
    )
    got = sc_conn.score_windows(sub_ws, th_conn, policy="conn_only", per_window_timing=True)
    assert np.array_equal(got["verdict"], ref_v)
    assert np.array_equal(got["reason"], ref_r)
    assert np.array_equal(got["family_idx"], ref_f)
    assert got["image_probs"] is None
    assert all(rr in ("tier2_conn_only_policy", "tier0_deterministic_rule") for rr in got["routing_reason"])
    assert all(math.isfinite(float(t)) and float(t) >= 0.0 for t in got["timing_ms"])

    # Also verify end-to-end run_predict(..., policy="conn_only") on clinic_c2_beacon
    out_pred = tmp_path / "pred_conn_only"
    run_predict(
        Path("samples/demo_synthetic/clinic_c2_beacon"),
        cfg,
        out_dir=out_pred,
        policy="conn_only",
        sensor_id="clinic-conn",
    )
    man = json.loads((out_pred / "manifest.json").read_text(encoding="utf-8"))
    assert man["policy"] == "conn_only" and man["sensor_id"] == "clinic-conn"
    v_live = Verdict.model_validate_json((out_pred / "verdicts.jsonl").read_text(encoding="utf-8").strip())
    assert v_live.routing_reason == "tier2_conn_only_policy"
    assert v_live.views == Views(conn=True, strings=False, image=False)
    assert v_live.evidence is not None and v_live.evidence.per_view.image_probs is None


# ---------------------------------------------------------------- 7. End-to-end privacy trace (Rec #15)


def test_end_to_end_privacy_trace_zero_raw_ip_leaks(tmp_path, cfg, monkeypatch):
    """Rec #15: Fabricated private host traced across CLI JSONL, summary.json, feedback join, UI & logs -> 0 raw IP leaks."""

    class _PrivacyScorer:
        def __init__(self, _cfg):
            self.rules = load_rules()
            self.cache: dict[str, float] = {}
            self.k = len(classes(_cfg))

        def provenance(self, _):
            return PROV

        def conn_logits(self, ws):
            out = np.zeros((len(ws), self.k), dtype=np.float32)
            out[:, 0] = 0.2
            out[:, 1] = 0.2  # triggers abstention logging too!
            return out

        def string_scores(self, per_window):
            return np.full(len(per_window), np.nan)

        def rule_hits(self, ws):
            return [[] for _ in range(len(ws))]

    th = Thresholds(
        temperature=1.0,
        theta=0.5,
        tau_m=0.8,
        tau_s=0.95,
        budget=0.02,
        string_extra_budget=0.005,
        validation={},
        provenance={},
    )
    monkeypatch.setattr("trilens.pipeline.demo.Scorer", _PrivacyScorer)
    monkeypatch.setattr("trilens.pipeline.demo.load_thresholds", lambda _: th)
    monkeypatch.setattr("trilens.pipeline.demo._try_load_retriever", lambda _: None)

    canary_priv = "10.77.88.99"
    canary_pub = "198.51.144.77"
    canary_pub_cidr = "198.51.0.0/16"
    salt = "privacy-trace-test-salt"

    cap_dir = tmp_path / "clinic_sensor"
    # 2 local rows + 18 public rows -> triggers BOTH low-coverage /16 CIDR warning log AND abstention log!
    mixed = pl.concat(
        [
            rows(
                2,
                host=canary_priv,
                local_orig=True,
                http_uri=f"http://{canary_priv}/patient?ip={canary_priv}&peer={canary_pub}",
            ),
            rows(18, host=canary_pub, local_orig=False, t0=1_740_000_020.0),
        ]
    ).with_columns(label=pl.lit(None, pl.Int8), family=pl.lit(None, pl.String))
    write_zeek(mixed, cap_dir)

    # Baseline non-pseudonymized run strictly to obtain exact expected internal (sensor_id, verdict_id)
    out_raw = tmp_path / "out_raw"
    run_predict(cap_dir, cfg, out_dir=out_raw, sensor_id="clinic-east")
    v_raw = Verdict.model_validate_json((out_raw / "verdicts.jsonl").read_text(encoding="utf-8").strip())

    # Capture ALL loguru records during pseudonymized run
    captured_logs: list[str] = []
    sink_id = logger.add(lambda msg: captured_logs.append(str(msg)), level="DEBUG")
    try:
        out_priv = tmp_path / "out_priv"
        run_predict(
            cap_dir,
            cfg,
            out_dir=out_priv,
            sensor_id="clinic-east",
            pseudonymize_ips=True,
            pseudonym_salt=salt,
        )
    finally:
        logger.remove(sink_id)

    verdicts_txt = (out_priv / "verdicts.jsonl").read_text(encoding="utf-8")
    summary_txt = (out_priv / "summary.json").read_text(encoding="utf-8")
    manifest_txt = (out_priv / "manifest.json").read_text(encoding="utf-8")
    logs_txt = "\n".join(captured_logs)

    # 1 & 2. CLI verdicts.jsonl, summary.json, manifest.json, and stderr/loguru logs -> ZERO raw IP or /16 CIDR leaks!
    for surface_name, content in (
        ("verdicts.jsonl", verdicts_txt),
        ("summary.json", summary_txt),
        ("manifest.json", manifest_txt),
        ("stderr_logs", logs_txt),
    ):
        assert canary_priv not in content, f"Leaked private canary IP in {surface_name}: {content}"
        assert canary_pub not in content, f"Leaked public canary IP in {surface_name}: {content}"
        assert canary_pub_cidr not in content, f"Leaked observed /16 CIDR in {surface_name}: {content}"

    v_priv = Verdict.model_validate_json(verdicts_txt.strip())
    expected_pseudo = pseudonymize_host_ip(canary_priv, salt=salt)
    assert v_priv.host == expected_pseudo
    assert v_priv.sensor_id == "clinic-east"
    # Idempotency & dissent_note IP scrubbing check
    from trilens.pipeline.demo import pseudonymize_verdict

    assert pseudonymize_verdict(v_priv, salt=salt) == v_priv
    assert v_priv.evidence is not None
    v_with_ip_dissent = v_raw.model_copy(
        update={
            "evidence": v_raw.evidence.model_copy(
                update={"dissent_note": f"Host {canary_priv} contacted {canary_pub}."}
            )
        }
    )
    scrubbed_dissent = pseudonymize_verdict(v_with_ip_dissent, salt=salt).evidence
    assert scrubbed_dissent is not None and scrubbed_dissent.dissent_note is not None
    assert canary_priv not in scrubbed_dissent.dissent_note
    assert canary_pub not in scrubbed_dissent.dissent_note
    assert expected_pseudo in scrubbed_dissent.dissent_note
    # 3. Pseudonymized feedback STILL joins cleanly to exact internal (sensor_id, verdict_id) with 0 raw IP in JSONL!
    assert v_priv.verdict_id == v_raw.verdict_id
    fb_file = tmp_path / "priv_feedback.jsonl"
    fb = record_feedback(
        verdicts=out_priv / "verdicts.jsonl",
        out=fb_file,
        verdict_id=v_priv.verdict_id,
        action="confirm",
        analyst="V1",
        reason_text="Appropriate escalation confirmed.",
    )
    assert fb.verdict_id == v_raw.verdict_id and fb.sensor_id == "clinic-east"
    assert fb.disposition == "appropriate_referral_unresolved"
    fb_txt = fb_file.read_text(encoding="utf-8")
    assert canary_priv not in fb_txt and canary_pub not in fb_txt

    # 4. UI display surfaces (queue rows, host-hour rollup, detail drawer payload) -> ZERO raw IP leaks!
    ui_blob = json.dumps(
        {
            "queue": format_queue_rows([v_priv]),
            "rollup": build_host_hour_rollup([v_priv], window_seconds=300),
            "detail": build_detail_evidence_payload(v_priv),
        }
    )
    assert canary_priv not in ui_blob and canary_pub not in ui_blob
    assert expected_pseudo in ui_blob
