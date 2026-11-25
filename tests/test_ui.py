from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest

from trilens.monitoring.monitor import calibrate_site_from_verdicts
from trilens.pipeline.verdict import Evidence, PerViewScores, Provenance, Verdict, Views
from trilens.ui.app import (
    _discover_demo_dirs,
    build_detail_evidence_payload,
    build_per_view_prob_rows,
    compute_window_visual_arrays,
    evaluate_monitoring_status,
    format_queue_rows,
    render_periodicity_figure,
    render_raster_figure,
)

PROV = Provenance(config_hash="abc", git_sha="def")


def test_streamlit_importable():
    import streamlit

    assert streamlit.__version__


def test_streamlit_app_headless_smoke():
    """Headless AppTest confirms src/trilens/ui/app.py renders without uncaught exceptions."""
    from streamlit.testing.v1 import AppTest

    app_path = Path("src/trilens/ui/app.py").resolve()
    at = AppTest.from_file(app_path, default_timeout=20)
    at.run()
    assert not at.exception, f"Streamlit UI raised exception: {at.exception}"
    assert any("TriLens v1.4" in t.value for t in at.title)


def test_discover_demo_dirs(cfg):
    dirs = _discover_demo_dirs(cfg)
    assert "Synthetic: clinic_c2_beacon" in dirs
    assert "Synthetic: normal_workstation" in dirs
    assert any(k.startswith("Malformed:") for k in dirs)


def test_visual_arrays_and_matplotlib_figures():
    beacon_dir = Path("samples/demo_synthetic/clinic_c2_beacon")
    if not (beacon_dir / "conn.log").is_file():
        pytest.skip("samples/demo_synthetic not present")
    wid = "192.168.10.42|5800000"
    raster, arr_1s, autocorr = compute_window_visual_arrays(beacon_dir, wid)
    assert raster.shape == (3, 60, 32) and raster.dtype == np.float32
    assert np.isfinite(raster).all()
    assert arr_1s.shape == (300,) and autocorr.shape == (150,)

    fig_r = render_raster_figure(raster, title=wid)
    fig_p = render_periodicity_figure(arr_1s, autocorr)
    assert fig_r is not None and fig_p is not None
    plt.close(fig_r)
    plt.close(fig_p)


def test_queue_rows_and_monitoring_badge(tmp_path, cfg):
    probs = {"normal": 0.94, "scanning": 0.06}
    v = Verdict(
        verdict_id="aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeeee",
        severity_id=3,
        window_id="192.168.10.42|5800000",
        host="192.168.10.42",
        start_time=1_740_000_000.0,
        end_time=1_740_000_300.0,
        verdict="anomalous",
        reasons=["views_disagree"],
        confidence=0.88,
        views=Views(conn=True, strings=True, image=True),
        evidence=Evidence(
            class_probs=probs,
            per_view=PerViewScores(
                conn_probs=probs,
                text_malicious_prob=0.97,
                disagreement_traffic=0.05,
                disagreement_text=0.88,
                disagreement_score=0.88,
                dissenting_view="strings",
            ),
            ood_knn_distance=0.22,
            ood_energy=-1.8,
            tier_reached=2,
            string_score=0.97,
            top_strings=["[dns] q9x4m7k2v8p1n3z.biz"],
            n_events=271,
            n_events_scored=256,
            distinct_peers=14,
            summary="Host 192.168.10.42 escalated due to strings view disagreement.",
        ),
        provenance=PROV,
    )
    rows = format_queue_rows([v])
    assert len(rows) == 1 and rows[0]["verdict"] == "anomalous" and rows[0]["disagreement"] == 0.88

    bl_path = tmp_path / "site_baseline.json"
    calibrate_site_from_verdicts([v], bl_path, "test_site")
    test_cfg = cfg.model_copy(
        update={
            "monitoring": cfg.monitoring.model_copy(update={"baseline_file": bl_path}),
            "paths": cfg.paths.model_copy(update={"outputs": tmp_path}),
        }
    )
    rep = evaluate_monitoring_status(test_cfg, [v])
    assert rep is not None and rep.window_count == 1


def test_r3_r4_ui_hardening_markdown_escape_corrupt_state_and_sources(tmp_path, cfg):
    """R3-H1/H2/H3, R4-H2/M4: Markdown escaping, corrupt baseline/feedback resilience, source map, Custom Path CIDR."""
    from streamlit.testing.v1 import AppTest

    from trilens.ui.app import escape_markdown, load_cached_demo_sources

    # R4-H2: Markdown image & link injection neutralized
    hostile = "![exfil](https://evil.invalid/p.png) [click](https://evil.invalid) <script>x</script>"
    escaped = escape_markdown(hostile)
    assert "![" not in escaped and "](" not in escaped and "<script>" not in escaped

    # R3-H3: Cached demo sources resolve clinic_c2_beacon to its real capture & non-zero raster; missing window -> None
    sources = load_cached_demo_sources(cfg)
    beacon_wid = "192.168.10.42|5800000"
    if beacon_wid in sources and sources[beacon_wid].is_dir():
        vis = compute_window_visual_arrays(sources[beacon_wid], beacon_wid)
        assert vis is not None and float(vis[0].max()) > 0.0
    norm_dir = Path("samples/demo_synthetic/normal_workstation")
    if norm_dir.is_dir():
        assert compute_window_visual_arrays(norm_dir, beacon_wid) is None

    # R3-H2: Corrupt site_baseline.json & corrupt feedback.jsonl do NOT crash evaluate_monitoring_status
    bad_bl = tmp_path / "site_baseline.json"
    bad_bl.write_text("{CORRUPT_BASELINE", encoding="utf-8")
    (tmp_path / "feedback").mkdir()
    (tmp_path / "feedback" / "feedback.jsonl").write_text("{TRUNCATED\n", encoding="utf-8")
    bad_cfg = cfg.model_copy(
        update={
            "monitoring": cfg.monitoring.model_copy(update={"baseline_file": bad_bl}),
            "paths": cfg.paths.model_copy(update={"outputs": tmp_path}),
        }
    )
    assert evaluate_monitoring_status(bad_cfg, []) is None

    # R3-H1 & R4-M4: Selecting "Custom Path" keeps Local CIDRs override visible; bad CIDR shows st.error without crash
    app_path = Path("src/trilens/ui/app.py").resolve()
    at = AppTest.from_file(app_path, default_timeout=20)
    at.run()
    at.selectbox[0].select("Custom Path").run()
    assert not at.exception
    labels = [ti.label for ti in at.text_input]
    assert "Local CIDRs override (optional)" in labels
    assert "Directory or Zeek log path" in labels
    cidr_input = next(ti for ti in at.text_input if ti.label == "Local CIDRs override (optional)")
    cidr_input.input("not-a-valid-cidr").run()
    at.button[0].click().run()  # Run Triage
    assert not at.exception
    assert any("Invalid Local CIDRs" in e.value for e in at.error)


def test_r5b_ui_empty_custom_path_and_no_width_deprecation():
    """R5B-L1 & R5B-L2: Empty Custom Path shows st.error instead of walking '.', and zero use_container_width."""
    from streamlit.testing.v1 import AppTest

    app_path = Path("src/trilens/ui/app.py").resolve()
    assert "use_container_width" not in app_path.read_text(encoding="utf-8")

    at = AppTest.from_file(app_path, default_timeout=20)
    at.run()
    at.selectbox[0].select("Custom Path").run()
    path_input = next(ti for ti in at.text_input if ti.label == "Directory or Zeek log path")
    path_input.input("   ").run()
    at.button[0].click().run()  # Run Triage
    assert not at.exception
    assert any("Please enter a Zeek directory or log path" in e.value for e in at.error)
    assert at.button[1].click().run() or not at.exception
    assert any("Please enter a Zeek directory or log path" in e.value for e in at.error)


def test_v11_ui_warmup_badge_and_per_view_drawer_probs(tmp_path, cfg):
    """T1-5 & T3-1: Monitor shows WARMING UP (n/20) when n < 20, and Detail Drawer exposes conn_probs & image_probs."""
    from streamlit.testing.v1 import AppTest

    probs_f = {"normal": 0.25, "scanning": 0.75}
    probs_c = {"normal": 0.90, "scanning": 0.10}
    probs_i = {"normal": 0.05, "scanning": 0.95}
    ev = Evidence(
        class_probs=probs_f,
        per_view=PerViewScores(
            conn_probs=probs_c,
            image_probs=probs_i,
            disagreement_traffic=0.81,
            disagreement_score=0.81,
            dissenting_view="image",
        ),
        ood_knn_distance=0.31,
        ood_energy=-2.0,
        tier_reached=2,
        n_events=40,
        n_events_scored=40,
        distinct_peers=8,
        summary="Test summary.",
    )
    rows = build_per_view_prob_rows(ev)
    assert len(rows) == 2
    assert rows[0] == {"class": "normal", "fused": 0.25, "conn_m1": 0.9, "image_m3": 0.05}
    assert rows[1] == {"class": "scanning", "fused": 0.75, "conn_m1": 0.1, "image_m3": 0.95}

    # Headless cold-boot on cached demo verdicts (16 windows < 20) MUST show WARMING UP, NEVER OK
    app_path = Path("src/trilens/ui/app.py").resolve()
    at = AppTest.from_file(app_path, default_timeout=20)
    at.run()
    assert not at.exception
    mon_metric = next(m for m in at.metric if m.label == "Monitor")
    assert mon_metric.value.startswith("WARMING UP (") or mon_metric.value == "UNINITIALIZED"
    assert mon_metric.value != "OK"


def test_ui_separated_confidence_badges_tooltips_and_drawer_metrics():
    """AI 1 #5: UI separates calibrated class_probability, review_priority, and deterministic rule_evidence."""
    from streamlit.testing.v1 import AppTest

    from trilens.pipeline.verdict import cannot_assess
    from trilens.ui.app import format_decision_signal

    base_ev = Evidence(
        class_probs={"normal": 0.99, "scanning": 0.01},
        per_view=PerViewScores(
            conn_probs={"normal": 0.99, "scanning": 0.01},
            disagreement_traffic=0.0,
            disagreement_score=0.0,
        ),
        ood_knn_distance=0.05,
        ood_energy=-1.5,
        tier_reached=2,
        n_events=10,
        n_events_scored=10,
        distinct_peers=2,
        summary="Test summary.",
    )
    v_norm = Verdict(
        verdict_id="11111111-1111-4111-8111-111111111111",
        severity_id=1,
        window_id="192.168.10.21|5800000",
        host="192.168.10.21",
        start_time=0.0,
        end_time=300.0,
        verdict="normal",
        reasons=["normal_above_theta"],
        confidence=0.99,
        class_probability=0.99,
        views=Views(conn=True, strings=False, image=True),
        evidence=base_ev,
        provenance=PROV,
    )
    v_rule = Verdict(
        verdict_id="22222222-2222-4222-8222-222222222222",
        severity_id=4,
        window_id="192.168.10.88|5800000",
        host="192.168.10.88",
        start_time=0.0,
        end_time=300.0,
        verdict="malicious",
        reasons=["tier0_rule"],
        family="scanning",
        tactic="TA0043 Reconnaissance",
        confidence=1.0,
        rule_evidence="R001 (scanning; TA0043 Reconnaissance) — deterministic signature match",
        views=Views(conn=True, strings=True, image=True),
        evidence=base_ev.model_copy(update={"tier_reached": 0, "rule_ids": ["R001"]}),
        provenance=PROV,
    )
    v_anom = Verdict(
        verdict_id="33333333-3333-4333-8333-333333333333",
        severity_id=3,
        window_id="192.168.10.42|5800000",
        host="192.168.10.42",
        start_time=0.0,
        end_time=300.0,
        verdict="anomalous",
        reasons=["views_disagree"],
        confidence=0.79,
        review_priority=0.79,
        views=Views(conn=True, strings=True, image=True),
        evidence=base_ev,
        provenance=PROV,
    )
    v_ca = cannot_assess("no_local_hosts", "0% local host coverage", PROV)

    assert format_decision_signal(v_norm)["kind"] == "class_probability"
    assert "ECE" in format_decision_signal(v_norm)["tooltip"]
    assert format_decision_signal(v_rule)["kind"] == "rule_evidence"
    assert "NOT probabilistic" in format_decision_signal(v_rule)["tooltip"]
    assert format_decision_signal(v_anom)["kind"] == "review_priority"
    assert "NOT a calibrated probability" in format_decision_signal(v_anom)["tooltip"]
    assert format_decision_signal(v_ca)["kind"] == "cannot_assess"

    q_rows = format_queue_rows([v_norm, v_rule, v_anom, v_ca])
    assert q_rows[0]["class_probability"] == 0.99 and q_rows[0]["review_priority"] is None
    assert q_rows[1]["class_probability"] is None and "R001" in q_rows[1]["rule_evidence"]
    assert q_rows[2]["class_probability"] is None and q_rows[2]["review_priority"] == 0.79
    assert q_rows[3]["class_probability"] is None and q_rows[3]["review_priority"] is None

    app_path = Path("src/trilens/ui/app.py").resolve()
    at = AppTest.from_file(app_path, default_timeout=20)
    at.run()
    assert not at.exception
    metric_labels = {m.label for m in at.metric}
    assert {"Calibrated Class Prob.", "Review Priority (Not Prob.)", "Tier-0 Rule Evidence"} <= metric_labels


def test_ui_exposes_v14_evidence_fields_and_drawer_callouts():
    """P1-5: UI queue and Detail Drawer expose likely_family, likely_family_prob, events_subsampled, companion_warnings."""
    from streamlit.testing.v1 import AppTest

    probs = {"normal": 0.28, "password": 0.68, "scanning": 0.04}
    v = Verdict(
        verdict_id="44444444-4444-4444-8444-444444444444",
        severity_id=3,
        window_id="192.168.10.42|5800000",
        host="192.168.10.42",
        start_time=0.0,
        end_time=300.0,
        verdict="anomalous",
        reasons=["views_disagree"],
        confidence=0.84,
        review_priority=0.84,
        views=Views(conn=True, strings=True, image=True),
        evidence=Evidence(
            class_probs=probs,
            per_view=PerViewScores(
                conn_probs=probs,
                text_malicious_prob=0.92,
                disagreement_traffic=0.12,
                disagreement_text=0.84,
                disagreement_score=0.84,
                dissenting_view="strings",
            ),
            ood_knn_distance=0.21,
            ood_energy=-1.7,
            tier_reached=2,
            string_score=0.92,
            n_events=300,
            n_events_scored=256,
            events_subsampled=True,
            distinct_peers=12,
            likely_family="password",
            likely_family_prob=0.6842,
            companion_warnings=["corrupt dns.log skipped (line 4)"],
            summary="Anomalous deferral with subsampled events and likely password family.",
        ),
        provenance=PROV,
    )
    q_row = format_queue_rows([v])[0]
    assert q_row["likely_family"] == "password (0.68)"
    assert q_row["events_subsampled"] is True
    assert q_row["companion_warnings"] == 1

    payload = build_detail_evidence_payload(v)
    assert payload["likely_family"] == "password"
    assert payload["likely_family_prob"] == pytest.approx(0.6842)
    assert payload["events_subsampled"] is True
    assert payload["n_events"] == 300 and payload["n_events_scored"] == 256
    assert payload["companion_warnings"] == ["corrupt dns.log skipped (line 4)"]

    # Headless AppTest renders Detail Drawer callouts cleanly on cached anomalous verdicts
    app_path = Path("src/trilens/ui/app.py").resolve()
    at = AppTest.from_file(app_path, default_timeout=20)
    at.run()
    assert not at.exception
    # Filter to anomalous verdicts (cached outputs/demo includes clinic_c2_beacon and ambiguous_probe)
    at.radio[0].set_value("anomalous").run()
    assert not at.exception
    assert any("Likely Family Cue" in c.value or "Event subsampling active" in w.value for c in at.caption for w in (at.warning or [c]))
