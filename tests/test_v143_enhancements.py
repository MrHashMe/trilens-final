"""Tests for v1.4.3 enhancements: R5 degraded-input gate, known-failure samples, Probe X7, INT8 fastpath, and CLI."""

from __future__ import annotations

import json
import warnings

import polars as pl
import pytest
import torch
from conftest import needs_release

from trilens.cli import build_parser
from trilens.data.samples import KNOWN_FAILURE_SCENARIOS, _blank_row, _build_r5_corrupted_telemetry
from trilens.data.windows import CONTEXT, event_feature_names
from trilens.data.zeek import CANONICAL
from trilens.evaluation.probes import _conn_feature_groups
from trilens.models.conn import ConnTransformer
from trilens.models.fusion import DecoupledFusionModule
from trilens.pipeline.demo import _check_degraded_telemetry, assess
from trilens.pipeline.triage import Scorer, load_thresholds


def _make_df(rows: list[dict[str, object]]) -> pl.DataFrame:
    return pl.DataFrame(rows, schema=CANONICAL)


def test_r5_degraded_telemetry_gate_triggers_on_all_null_or_all_zero_oth():
    df_null, _ = _build_r5_corrupted_telemetry(1_740_000_000.0)
    msg_null = _check_degraded_telemetry(df_null)
    assert msg_null is not None and "all-null byte fields" in msg_null

    # All-zero bytes + duration + unset service + OTH state (>=10 rows) MUST also trigger
    rows_zero = [
        _blank_row(
            ts=1_740_000_000.0 + i * 5.0,
            orig_h="192.168.10.50",
            orig_p=40000 + i,
            resp_h="198.51.100.2",
            resp_p=443,
            proto="tcp",
            service=None,
            duration=0.0,
            orig_bytes=0,
            resp_bytes=0,
            conn_state="OTH",
            local_resp=False,
        )
        for i in range(12)
    ]
    msg_zero = _check_degraded_telemetry(_make_df(rows_zero))
    assert msg_zero is not None and "all-zero byte and duration fields" in msg_zero


def test_r5_degraded_telemetry_gate_does_not_reject_legitimate_scans_or_tiny_captures():
    # Legitimate S0 SYN port scan (15 rows, unset service, 0 bytes, conn_state="S0") MUST pass through
    s0_scan = [
        _blank_row(
            ts=1_740_000_000.0 + i * 2.0,
            orig_h="192.168.10.51",
            orig_p=41000 + i,
            resp_h="192.168.10.99",
            resp_p=20 + i,
            proto="tcp",
            service=None,
            duration=0.0,
            orig_bytes=0,
            resp_bytes=0,
            conn_state="S0",
            local_resp=True,
        )
        for i in range(15)
    ]
    assert _check_degraded_telemetry(_make_df(s0_scan)) is None

    # Tiny capture (< 10 rows) MUST NOT trigger degraded_input
    tiny_oth = [
        _blank_row(
            ts=1_740_000_000.0 + i * 2.0,
            orig_h="192.168.10.52",
            orig_p=42000 + i,
            resp_h="198.51.100.3",
            resp_p=443,
            proto="tcp",
            service=None,
            duration=None,
            orig_bytes=None,
            resp_bytes=None,
            conn_state="OTH",
            local_resp=False,
        )
        for i in range(5)
    ]
    assert _check_degraded_telemetry(_make_df(tiny_oth)) is None

    # Populated service or non-zero orig_bytes MUST NOT trigger
    with_bytes = [
        _blank_row(
            ts=1_740_000_000.0 + i * 2.0,
            orig_h="192.168.10.53",
            orig_p=43000 + i,
            resp_h="198.51.100.4",
            resp_p=443,
            proto="tcp",
            service=None,
            duration=0.1,
            orig_bytes=256,
            resp_bytes=0,
            conn_state="OTH",
            local_resp=False,
        )
        for i in range(12)
    ]
    assert _check_degraded_telemetry(_make_df(with_bytes)) is None


@needs_release
def test_committed_known_failure_samples_match_expected_live(cfg):
    """Committed samples/known_failures/ captures match expected.json against the frozen release model."""
    root = cfg.paths.samples / "known_failures"
    exp_path = root / "expected.json"
    if not exp_path.is_file():
        pytest.skip("samples/known_failures not present")
    expected = json.loads(exp_path.read_text(encoding="utf-8"))
    assert set(expected.keys()) == set(KNOWN_FAILURE_SCENARIOS)

    th = load_thresholds(cfg.pipeline.thresholds_file)
    scorer = Scorer(cfg)
    prov = scorer.provenance(cfg.pipeline.thresholds_file)

    for name in KNOWN_FAILURE_SCENARIOS:
        meta = expected[name]
        vs = assess(root / name, cfg, scorer, th, prov)
        assert len(vs) == 1
        v = vs[0]
        assert v.verdict == meta["expected_verdict"], f"{name}: got {v.verdict} != {meta['expected_verdict']}"
        if meta.get("expected_reason"):
            assert meta["expected_reason"] in v.reasons
        if meta.get("expect_dissent_note"):
            assert v.evidence is not None and v.evidence.dissent_note is not None
            assert "strings view" in v.evidence.dissent_note
        elif v.evidence is not None:
            assert v.evidence.dissent_note is None


def test_probe_x7_feature_groups_disjoint_and_exhaustive():
    """Probe X7 feature groups must partition ALL event features and ALL context features with zero overlap."""
    ev_names = event_feature_names()
    ctx_names = list(CONTEXT)
    groups = _conn_feature_groups()
    assert len(groups) == 7

    seen_ev: list[int] = []
    seen_ctx: list[int] = []
    for _gname, (kind, cols) in groups.items():
        assert kind in {"event", "context"}
        assert len(cols) > 0
        if kind == "event":
            seen_ev.extend(cols)
        else:
            seen_ctx.extend(cols)

    assert len(seen_ev) == len(set(seen_ev)) == len(ev_names), (
        "Event feature partition has overlap or missing columns"
    )
    assert sorted(seen_ev) == list(range(len(ev_names)))
    assert len(seen_ctx) == len(set(seen_ctx)) == len(ctx_names), (
        "Context feature partition has overlap or missing cols"
    )
    assert sorted(seen_ctx) == list(range(len(ctx_names)))


def test_dynamic_int8_quantization_works_with_mha_fastpath_disabled_and_restores_flag():
    """PyTorch 2.14 dynamic INT8 works on ConnTransformer & DecoupledFusion with mha fastpath disabled."""
    prev = torch.backends.mha.get_fastpath_enabled()
    prev_qengine = torch.backends.quantized.engine
    try:
        # macOS arm64 wheels ship only qnnpack but default the engine to "none" (NoQEngine).
        if prev_qengine == "none" and "qnnpack" in torch.backends.quantized.supported_engines:
            torch.backends.quantized.engine = "qnnpack"
        torch.backends.mha.set_fastpath_enabled(False)
        conn = ConnTransformer(
            16, 6, 6, d_model=32, n_layers=1, n_heads=4, ffn=64, dropout=0.0, max_events=8
        ).eval()
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=DeprecationWarning)
            warnings.filterwarnings("ignore", category=UserWarning, message=r".*quantize.*deprecated.*")
            q_conn = torch.ao.quantization.quantize_dynamic(conn, {torch.nn.Linear}, dtype=torch.qint8).eval()
        x = torch.randn(2, 6, 16)
        pad = torch.zeros(2, 6, dtype=torch.bool)
        ctx = torch.randn(2, 6)
        with torch.no_grad():
            out_c = q_conn(x, pad, ctx)
        assert out_c.shape == (2, 6) and torch.isfinite(out_c).all()

        fus = DecoupledFusionModule(32, 32, 32, d_model=32, n_layers=1, n_heads=4, ffn=64, n_classes=6).eval()
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=DeprecationWarning)
            warnings.filterwarnings("ignore", category=UserWarning, message=r".*quantize.*deprecated.*")
            q_fus = torch.ao.quantization.quantize_dynamic(fus, {torch.nn.Linear}, dtype=torch.qint8).eval()
        with torch.no_grad():
            out_f, emb_f = q_fus(
                torch.randn(2, 32), torch.randn(2, 32), torch.randn(2, 32), torch.ones(2, 3, dtype=torch.bool)
            )
        assert out_f.shape == (2, 6) and torch.isfinite(out_f).all() and torch.isfinite(emb_f).all()
    finally:
        torch.backends.mha.set_fastpath_enabled(prev)
        if prev_qengine in torch.backends.quantized.supported_engines:  # "none" cannot be set back
            torch.backends.quantized.engine = prev_qengine
    assert torch.backends.mha.get_fastpath_enabled() == prev


def test_cli_parses_train_ofat_multiseed_subcommand():
    parser = build_parser()
    args = parser.parse_args(["train-ofat-multiseed", "--seeds", "7,42,101", "--epochs", "5"])
    assert args.command == "train-ofat-multiseed"
    assert args.seeds == "7,42,101"
    assert args.epochs == 5


def test_r5_degraded_gate_handles_polars_null_dtype_literal_dashes_and_nans():
    """R5 sanity gate never crashes on pl.Null columns and catches literal '-' unset strings and NaN bytes."""
    df_null = pl.DataFrame(
        {
            "service": [None] * 12,
            "conn_state": [None] * 12,
            "orig_bytes": [None] * 12,
            "resp_bytes": [None] * 12,
            "duration": [None] * 12,
        }
    )
    assert df_null.schema["service"] == pl.Null
    msg_null = _check_degraded_telemetry(df_null)
    assert msg_null is not None and "all-null byte fields" in msg_null

    df_dash = pl.DataFrame(
        {
            "service": ["-"] * 12,
            "conn_state": ["(empty)"] * 12,
            "orig_bytes": [0] * 12,
            "resp_bytes": [0] * 12,
            "duration": [0.0] * 12,
        }
    )
    msg_dash = _check_degraded_telemetry(df_dash)
    assert msg_dash is not None and "all-zero byte and duration fields" in msg_dash

    df_nan = pl.DataFrame(
        {
            "service": pl.Series([None] * 12, dtype=pl.String),
            "conn_state": ["OTH"] * 12,
            "orig_bytes": [float("nan")] * 12,
            "resp_bytes": [float("nan")] * 12,
            "duration": [float("nan")] * 12,
        }
    )
    msg_nan = _check_degraded_telemetry(df_nan)
    assert msg_nan is not None and "all-null byte fields" in msg_nan


def test_run_ofat_multiseed_top4_rejects_empty_seeds(cfg):
    from trilens.models.train import run_ofat_multiseed_top4

    with pytest.raises(ValueError, match="at least one seed"):
        run_ofat_multiseed_top4(cfg, seeds=())
