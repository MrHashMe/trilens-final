import numpy as np
import pytest

from trilens.monitoring.monitor import (
    DriftMonitor,
    DriftSimResult,
    calibrate_site_from_verdicts,
    compute_psi,
    load_baseline,
    run_drift_simulation,
)
from trilens.pipeline.verdict import (
    Evidence,
    PerViewScores,
    Provenance,
    Verdict,
    Views,
    cannot_assess,
)

PROV = Provenance(config_hash="abc", git_sha="def")


def _scored_verdict(
    wid: str,
    p_normal: float = 0.96,
    verdict: str = "normal",
    reason: str = "normal_above_theta",
    has_strings: bool = True,
) -> Verdict:
    p_att = round(1.0 - p_normal, 4)
    probs = {"normal": round(p_normal, 4), "scanning": p_att}
    return Verdict(
        verdict_id=f"vid-{wid}",
        severity_id=1 if verdict == "normal" else 3,
        window_id=wid,
        host="192.168.10.20",
        start_time=0.0,
        end_time=300.0,
        verdict=verdict,  # type: ignore[arg-type]
        reasons=[reason],  # type: ignore[list-item]
        confidence=p_normal if verdict == "normal" else 1.0 - p_normal,
        views=Views(conn=True, strings=has_strings, image=True),
        evidence=Evidence(
            class_probs=probs,
            per_view=PerViewScores(
                conn_probs=probs,
                disagreement_traffic=0.0,
                disagreement_score=0.0,
            ),
            ood_knn_distance=0.1,
            ood_energy=-2.5,
            tier_reached=2,
            n_events=25,
            n_events_scored=25,
            distinct_peers=4,
            summary="Test window summary.",
        ),
        provenance=PROV,
    )


def test_psi_zero_for_identical_and_high_for_shifted():
    edges = np.linspace(0.0, 1.0, 11)
    rng = np.random.default_rng(7)
    ref = rng.beta(18.0, 1.2, size=500)
    counts, _ = np.histogram(ref, bins=edges)
    exp_hist = np.clip(counts / counts.sum(), 1e-4, None)
    exp_hist /= exp_hist.sum()

    same = compute_psi(exp_hist, rng.beta(18.0, 1.2, size=200), edges)
    shifted = compute_psi(exp_hist, rng.beta(2.0, 8.0, size=200), edges)
    assert same < 0.08
    assert shifted > 0.50


def test_calibrate_site_and_six_signal_alerts(tmp_path, cfg):
    verdicts = [
        _scored_verdict(f"192.168.10.1|{i}", p_normal=0.95, has_strings=(i % 3 != 0)) for i in range(60)
    ]
    bl_path = tmp_path / "site_baseline.json"
    bl = calibrate_site_from_verdicts(verdicts, bl_path, "clinic_benign", latencies_ms=[250.0] * 60)
    reloaded = load_baseline(bl_path)
    assert reloaded == bl and bl.n_windows == 60
    assert bl.baseline_string_rate == pytest.approx(40 / 60, abs=1e-4)

    mon = DriftMonitor(bl, cfg.monitoring)
    for v in verdicts[:50]:
        mon.observe(v, latency_ms=280.0)
    for _ in range(20):
        mon.observe_feedback("confirm")
    ok_rep = mon.evaluate(emit_logs=False)
    assert ok_rep.overall_level == "ok" and ok_rep.alerts == []

    # Inject severe multi-signal degradation: low P(normal), OOD surge, string drop, malformed, overrides, high latency
    for i in range(50):
        if i < 5:
            mon.observe(cannot_assess("malformed_input", "truncated", PROV))
        else:
            mon.observe(
                _scored_verdict(
                    f"192.168.10.9|{i}",
                    p_normal=0.20,
                    verdict="anomalous",
                    reason="ood_knn",
                    has_strings=False,
                ),
                latency_ms=2400.0,
            )
    for _ in range(25):
        mon.observe_feedback("relabel")

    bad_rep = mon.evaluate(emit_logs=False)
    assert bad_rep.overall_level == "critical"
    triggered = {a.signal for a in bad_rep.alerts}
    assert triggered == {
        "confidence_psi",
        "ood_disagreement_rate",
        "view_availability_drop",
        "cannot_assess_rate",
        "feedback_override_rate",
        "tier2_latency_p95_ms",
    }
    assert all(a.runbook_action for a in bad_rep.alerts)


def test_three_regime_drift_simulation_meets_sla(tmp_path, cfg):
    # Redirect outputs to tmp_path so pytest never mutates committed outputs/test_access.jsonl
    test_cfg = cfg.model_copy(update={"paths": cfg.paths.model_copy(update={"outputs": tmp_path})})
    if (
        not (cfg.paths.processed / "windows.parquet").is_file()
        or not (cfg.paths.checkpoints / "release" / "manifest.json").is_file()
    ):
        pytest.skip("processed data or release checkpoints absent")
    res = run_drift_simulation(test_cfg, out_dir=tmp_path, seed=7)
    assert res.total_windows == 300
    assert len(res.regimes) == 3
    assert res.replay_source == "real_frozen_verdicts"
    assert res.baseline.n_windows >= 50
    # Regime 1 clean baseline: ZERO false warnings or critical alerts!
    assert res.false_alerts_regime1 == 0
    assert res.regimes[0].peak_level == "ok"
    assert res.regimes[0].first_alert_window is None
    assert res.timeline[99].overall_level == "ok"
    assert res.passed_sla is True
    assert res.max_shift_detection_latency is not None and res.max_shift_detection_latency <= 25
    assert (
        res.regimes[1].detection_latency_windows is not None
        and 2 <= res.regimes[1].detection_latency_windows <= 25
    )
    assert (
        res.regimes[2].detection_latency_windows is not None
        and 2 <= res.regimes[2].detection_latency_windows <= 25
    )
    assert "view_availability_drop" in res.regimes[1].triggered_signals
    assert "ood_disagreement_rate" in res.regimes[1].triggered_signals
    assert "cannot_assess_rate" in res.regimes[2].triggered_signals
    reloaded = DriftSimResult.model_validate_json(
        (tmp_path / "drift_simulation.json").read_text(encoding="utf-8")
    )
    assert reloaded.passed_sla is True and reloaded.false_alerts_regime1 == 0


def test_warmup_flag_when_below_20_windows(tmp_path, cfg):
    verdicts = [_scored_verdict(f"192.168.10.1|{i}", p_normal=0.95) for i in range(15)]
    bl = calibrate_site_from_verdicts(verdicts, tmp_path / "bl.json", "clinic")
    mon = DriftMonitor(bl, cfg.monitoring)
    for v in verdicts[:10]:
        mon.observe(v)
    rep = mon.evaluate(emit_logs=False)
    assert rep.warming_up is True
    assert rep.min_warmup_windows == 20
    assert rep.window_count == 10
    assert rep.alerts == []


def test_r3_m1_and_r4_m1_monitor_validation_and_malformed_calibration_refusal(tmp_path):
    """R3-M1 & R4-M1: refuse calibration on all-cannot_assess; reject invalid SiteBaseline/SignalStatus."""
    from pydantic import ValidationError

    from trilens.monitoring.monitor import SignalStatus, SiteBaseline

    bl_path = tmp_path / "site_baseline.json"
    with pytest.raises(ValueError, match="0 assessable windows"):
        calibrate_site_from_verdicts([cannot_assess("empty_input", "empty", PROV)], bl_path, "bad_site")
    assert not bl_path.exists()

    good_bl = {
        "site_source": "s",
        "calibrated_utc": "2026-11-23T00:00:00+00:00",
        "n_windows": 10,
        "psi_bin_edges": [0.0, 0.25, 0.5, 0.75, 1.0],
        "p_normal_hist": [0.1, 0.2, 0.3, 0.4],
        "baseline_string_rate": 0.5,
        "baseline_ood_disagree_rate": 0.01,
        "baseline_cannot_assess_rate": 0.0,
        "baseline_latency_p95_ms": 100.0,
    }
    SiteBaseline.model_validate(good_bl)
    for bad in (
        {**good_bl, "psi_bin_edges": [1.0, 0.0, 0.0, 0.0, 0.0]},
        {**good_bl, "p_normal_hist": [0.5, 0.5]},
        {**good_bl, "p_normal_hist": [-0.1, 0.3, 0.4, 0.4]},
    ):
        with pytest.raises(ValidationError):
            SiteBaseline.model_validate(bad)

    for bad_sig in (
        {
            "signal": "confidence_psi",
            "value": -1.0,
            "warning_threshold": 0.1,
            "critical_threshold": 0.25,
            "level": "ok",
            "runbook_action": "x",
        },
        {
            "signal": "confidence_psi",
            "value": 0.1,
            "warning_threshold": 0.5,
            "critical_threshold": 0.25,
            "level": "ok",
            "runbook_action": "x",
        },
    ):
        with pytest.raises(ValidationError):
            SignalStatus.model_validate(bad_sig)
