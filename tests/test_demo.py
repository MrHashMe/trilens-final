"""Demo parity, abstention confidence, Tier-0 tactic preservation, and feedback simulation tests."""

import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from conftest import needs_data, needs_minilm, needs_release, rows

from trilens.data.dataset import classes, load_windows
from trilens.data.zeek import write_zeek
from trilens.pipeline.demo import DemoSummary, _confidence, assess, run_demo
from trilens.pipeline.feedback import record as record_feedback
from trilens.pipeline.feedback import simulate_retrain
from trilens.pipeline.rules import format_rule_hit, load_rules, match
from trilens.pipeline.triage import Scorer, Thresholds, load_thresholds, text_sha256
from trilens.pipeline.verdict import Provenance

PROV = Provenance(config_hash="abc", git_sha="def")


def test_confidence_never_emits_p_normal_on_anomalous():
    """Bug #5 fix: anomalous escalations emit escalation certainty, never P(normal)."""
    p_hi_normal = np.array([0.9941, 0.002, 0.001, 0.001, 0.001, 0.0009])
    assert _confidence(p_hi_normal, "normal", -1) == pytest.approx(0.9941)
    assert _confidence(p_hi_normal, "malicious", 1, reason="tier0_rule") == 1.0
    assert _confidence(
        p_hi_normal, "anomalous", -1, reason="views_disagree", disagreement_score=0.78
    ) == pytest.approx(0.78)
    assert _confidence(p_hi_normal, "anomalous", -1, reason="ood_knn", ood_norm=0.85) == pytest.approx(0.85)
    p_low = np.array([0.35, 0.40, 0.25, 0.0, 0.0, 0.0])
    assert _confidence(p_low, "anomalous", -1, reason="low_confidence") == pytest.approx(0.65)


def test_tier0_r002_and_r003_preserve_family_and_tactic(tmp_path, cfg):
    """Hydra (R002) -> password/TA0006 and sqlmap (R003) -> injection/TA0001 (never wiped to None)."""

    class _MinScorer:
        def __init__(self):
            self.rules = load_rules()
            self.cache: dict[str, float] = {}
            self.k = len(classes(cfg))

        def conn_logits(self, ws):
            z = np.zeros((len(ws), self.k), dtype=np.float32)
            z[:, 0] = 4.0
            return z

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
    for name, ua, uri, exp_rule, exp_fam, exp_tac in (
        ("hydra", "Hydra v9.1", "/login", "R002", "password", "TA0006 Credential Access"),
        ("sqlmap", "sqlmap/1.4.7#stable", "/items?id=1", "R003", "injection", "TA0001 Initial Access"),
        (
            "null_byte_uri",
            "Mozilla/5.0",
            "/download?f=../../etc/passwd\x00.png",
            "R004",
            "injection",
            "TA0001 Initial Access",
        ),
    ):
        d = tmp_path / name
        write_zeek(
            rows(3, http_user_agent=ua, http_uri=uri).with_columns(
                label=pl.lit(None, pl.Int8), family=pl.lit(None, pl.String)
            ),
            d,
        )
        out = assess(d, cfg, _MinScorer(), th, PROV)  # type: ignore[arg-type]
        assert len(out) == 1
        assert out[0].verdict == "malicious" and out[0].reasons == ["tier0_rule"]
        assert out[0].family == exp_fam and out[0].tactic == exp_tac
        assert out[0].evidence is not None and exp_rule in out[0].evidence.rule_ids
        assert all("\x00" not in ts for ts in out[0].evidence.top_strings)


def test_feedback_record_and_bounded_retrain_simulation(tmp_path, cfg):
    """Feedback recording + embedding-space dry-run verify <=10k ledger compliance without mutating checkpoints."""
    fb_path = tmp_path / "feedback.jsonl"
    fb = record_feedback(
        verdicts=None,
        out=fb_path,
        verdict_id="12345678-1234-4234-8234-1234567890ab",
        action="relabel",
        analyst="V1",
        corrected_label="backdoor",
        reason_text="Confirmed Friday 03:10 periodic TLS 1.3 beacon.",
        window_id="192.168.10.42|5800000",
    )
    assert fb.corrected_tactic == "TA0011 Command and Control"

    # Fast deterministic stub scorer exposing Stage-1/Stage-2 embedding APIs (runs with or without release ckpts)
    class _EmbScorer:
        def __init__(self, c):
            self.cfg = c
            self.image = object()
            self.text = None
            self.fusion = object()
            self.text_embed_dim = c.fusion.text_dim

        def conn_logits_and_embed(self, ws):
            n = len(ws)
            z = np.stack([np.pad(ws.context[i], (0, 250)) for i in range(n)], axis=0).astype(np.float32)
            return np.zeros((n, 6), dtype=np.float32), z

        def image_logits_and_embed(self, rasters, series):
            n = len(rasters)
            z = np.zeros((n, 256), dtype=np.float32)
            z[:, 0] = rasters[:, 0].mean(axis=(1, 2))
            return np.zeros((n, 6), dtype=np.float32), z

        def fusion_logits_and_embed(self, z_conn, z_text, z_img, present):
            zf = z_conn + 0.5 * z_img
            return np.zeros((len(z_conn), 6), dtype=np.float32), zf.astype(np.float32)

    if not (cfg.paths.processed / "windows.parquet").is_file():
        pytest.skip("processed validation windows absent")
    ledger_before = (
        (cfg.paths.outputs / "ledger.json").read_bytes()
        if (cfg.paths.outputs / "ledger.json").exists()
        else None
    )
    rep = simulate_retrain(
        cfg,
        feedback_path=fb_path,
        out_path=tmp_path / "retrain_sim.json",
        seed=7,
        scorer=_EmbScorer(cfg),
    )
    assert rep.ledger_compliant is True
    assert rep.release_checkpoints_mutated is False
    assert rep.reservoir_selected == 1 and rep.used_synthetic_demo_records is False
    assert rep.embedding_source == "frozen_trilens_z_fused" and rep.embedding_dim == 256
    assert rep.matched_real_windows == 1 and rep.anchor_benign_windows >= 1
    assert rep.simulated_head_loss_after < rep.simulated_head_loss_before
    assert rep.simulated_ledger_total <= cfg.ledger.cap
    if ledger_before is not None:
        assert (cfg.paths.outputs / "ledger.json").read_bytes() == ledger_before  # ledger.json never mutated


def test_demo_passes_benign_string_cache_to_score_windows(tmp_path, cfg):
    """T3-1: assess() wires site_baseline + train hard-neg benign_string_cache into scorer.score_windows."""
    from trilens.monitoring.monitor import SiteBaseline
    from trilens.utils.provenance import write_json

    bl_path = tmp_path / "site_baseline.json"
    bl = SiteBaseline(
        site_source="test_site",
        calibrated_utc="2026-11-23T00:00:00+00:00",
        n_windows=50,
        psi_bin_edges=[0.0, 0.25, 0.5, 0.75, 1.0],
        p_normal_hist=[0.01, 0.01, 0.01, 0.97],
        baseline_string_rate=0.5,
        baseline_ood_disagree_rate=0.01,
        baseline_cannot_assess_rate=0.0,
        baseline_latency_p95_ms=50.0,
        benign_strings=["[dns] ehr.clinic.local"],
    )
    write_json(bl_path, bl.model_dump())
    test_cfg = cfg.model_copy(
        update={"monitoring": cfg.monitoring.model_copy(update={"baseline_file": bl_path})}
    )

    seen_cache: dict[str, set[str] | None] = {}

    class _CacheCaptureScorer:
        def __init__(self):
            self.rules = load_rules()
            self.cache: dict[str, float] = {}

        def score_windows(self, ws, th, *, filtered_strings=None, benign_string_cache=None):
            seen_cache["val"] = benign_string_cache
            n = len(ws)
            probs = np.zeros((n, len(classes(test_cfg))), dtype=np.float64)
            probs[:, 0] = 0.99
            return {
                "fused_probs": probs,
                "conn_probs": probs,
                "image_probs": probs,
                "string_scores": np.full(n, 0.01, dtype=np.float64),
                "rules": [[] for _ in range(n)],
                "verdict": np.array(["normal"] * n, dtype=object),
                "reason": np.array(["tier1_filtered"] * n, dtype=object),
                "family_idx": np.full(n, -1, dtype=np.int64),
                "ood_knn": np.zeros(n, dtype=np.float64),
                "ood_energy": np.zeros(n, dtype=np.float64),
                "tier_reached": np.ones(n, dtype=np.int64),
                "disagreement_traffic": np.zeros(n, dtype=np.float64),
                "disagreement_text": np.zeros(n, dtype=np.float64),
                "disagreement_score": np.zeros(n, dtype=np.float64),
                "dissenting_view": np.array([None] * n, dtype=object),
            }

    d = tmp_path / "cap"
    write_zeek(
        rows(
            3,
            service="dns",
            proto="udp",
            resp_p=53,
            has_http=False,
            http_method=None,
            http_uri=None,
            http_user_agent=None,
            http_status_code=None,
            http_request_body_len=None,
            http_response_body_len=None,
            has_dns=True,
            dns_query="ehr.clinic.local",
            dns_qtype=1,
            dns_rcode=0,
            dns_AA=False,
            dns_RD=True,
            dns_RA=True,
            dns_rejected=False,
        ).with_columns(label=pl.lit(None, pl.Int8), family=pl.lit(None, pl.String)),
        d,
    )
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
    out = assess(d, test_cfg, _CacheCaptureScorer(), th, PROV)  # type: ignore[arg-type]
    assert len(out) == 1 and out[0].reasons == ["tier1_filtered"] and out[0].evidence.tier_reached == 1
    assert seen_cache["val"] is not None
    assert "[dns] ehr.clinic.local" in seen_cache["val"]
    assert "[ua] DAFUPnP" in seen_cache["val"]  # train label=0 hard neg included
    assert (
        "[dns] d0643xrzqosgu6.cloudfront.net" not in seen_cache["val"]
    )  # test split NEVER leaked into cache!


@needs_data
@needs_release
def test_demo_matches_evaluation_path(tmp_path, cfg):
    """Raw Zeek `assess()` matches released multimodal `score_window_set(..., short_circuit_tier1=True)`."""
    from trilens.data.samples import build_all
    from trilens.evaluation.scoring import score_window_set

    sets = [cfg.paths.samples / "zeek" / n for n in ("val_mix", "val_abstain")]
    if not all((p / "conn.log").exists() for p in sets):
        if not any(cfg.paths.raw_toniot.glob("Network_dataset_*.csv")):
            pytest.skip("raw TON_IoT CSVs absent; cannot generate validation Zeek parity fixtures")
        cfg_tmp = cfg.model_copy(update={"paths": cfg.paths.model_copy(update={"samples": tmp_path})})
        sets = build_all(cfg_tmp)

    th, scorer = load_thresholds(cfg.pipeline.thresholds_file), Scorer(cfg)
    va = load_windows(cfg, ("val",), purpose="test")
    sb = score_window_set(scorer, va, th, cfg, short_circuit_tier1=True)
    row = {w: i for i, w in enumerate(va.meta["window_id"].to_list())}
    checked = 0
    for path in sets:
        got = assess(path, cfg, scorer, th, scorer.provenance(None))
        truth = json.loads((path.parent / f"{path.name}.labels.json").read_text(encoding="utf-8"))
        assert sorted(v.window_id for v in got) == sorted(
            r["window_id"] for r in truth
        )  # every window, no extras
        for v in got:
            i = row[v.window_id]
            assert (v.verdict, v.reasons[0]) == (str(sb.verdict[i]), str(sb.reason[i])), v.window_id
            # Tolerance 5e-4 accounts for 6-decimal Zeek ts export, float32 tensor rebuild, and 4-decimal Verdict rounding.
            assert np.allclose(list(v.evidence.class_probs.values()), sb.probs_fused[i], atol=5e-4), (
                v.window_id
            )
            assert v.evidence.n_events_scored == len(va.events[i])
            checked += 1
    assert checked >= 15


def test_failure_past_parsing_is_structured_per_input(tmp_path, cfg, monkeypatch):
    class Broken:  # a scorer that fails on valid, windowed input
        def __init__(self, cfg):
            pass

        def provenance(self, _):
            return Provenance(config_hash="abc", git_sha="def")

        def conn_logits(self, ws):
            raise RuntimeError("scorer failed")

    th = Thresholds(
        temperature=1.0,
        theta=0.5,
        tau_m=0.9,
        tau_s=0.9,
        budget=0.02,
        string_extra_budget=0.01,
        validation={},
        provenance={},
    )
    monkeypatch.setattr("trilens.pipeline.demo.Scorer", Broken)
    monkeypatch.setattr("trilens.pipeline.demo.load_thresholds", lambda _: th)
    monkeypatch.setattr("trilens.pipeline.demo._try_load_retriever", lambda _: None)
    good = tmp_path / "zeek"
    write_zeek(rows(5).with_columns(label=pl.lit(None, pl.Int8), family=pl.lit(None, pl.String)), good)
    out = cfg.model_copy(update={"paths": cfg.paths.model_copy(update={"outputs": tmp_path / "out"})})
    s = run_demo(out, [good, Path("samples/malformed/empty_file")])
    got = [(w.verdict, w.reasons, w.detail) for i in s.inputs for w in i.windows]
    assert got[0] == ("cannot_assess", ["internal_error"], "RuntimeError: scorer failed")
    assert got[1][:2] == ("cannot_assess", ["empty_input"])  # the next input is still assessed
    DemoSummary.model_validate_json((tmp_path / "out" / "demo" / "summary.json").read_text(encoding="utf-8"))
    assert not any(
        b"\r" in p.read_bytes() for p in (tmp_path / "out" / "demo").iterdir()
    )  # LF on every platform


def test_verdict_provenance_hashes_a_crlf_thresholds_copy_as_committed(tmp_path, cfg):
    crlf = tmp_path / "thresholds.json"
    crlf.write_bytes(
        cfg.pipeline.thresholds_file.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
    )
    s = Scorer.__new__(Scorer)  # provenance needs no model
    s.cfg, s.conn_sha, s.text_sha = cfg, None, None
    s.tier1_sha, s.image_sha, s.fusion_sha = None, None, None
    assert s.provenance(crlf).thresholds_sha256 == text_sha256(cfg.pipeline.thresholds_file)


def test_thresholds_hash_ignores_checkout_line_endings(tmp_path):
    lf, crlf = tmp_path / "lf.json", tmp_path / "crlf.json"
    lf.write_bytes(b'{\n "theta": 0.5\n}\n')
    crlf.write_bytes(b'{\r\n "theta": 0.5\r\n}\r\n')
    assert text_sha256(lf) == text_sha256(crlf) == hashlib.sha256(lf.read_bytes()).hexdigest()


def test_committed_demo_provenance_names_the_committed_thresholds(cfg):
    want = hashlib.sha256(cfg.pipeline.thresholds_file.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    demo = cfg.paths.outputs / "demo"
    got = {
        json.loads(line)["provenance"]["thresholds_sha256"]
        for line in (demo / "verdicts.jsonl").read_text(encoding="utf-8").splitlines()
    }
    got.add(
        json.loads((demo / "summary.json").read_text(encoding="utf-8"))["provenance"]["thresholds_sha256"]
    )
    assert got == {want}


def test_cli_subcommands_parse_and_target_modules_resolve():
    """Every v1.4 CLI subcommand and flag parses cleanly and resolves its target callable."""
    import importlib

    from trilens.cli import COMMANDS, build_parser

    parser = build_parser()
    for argv in (
        ["fetch", "--continue-on-error"],
        ["prepare"],
        ["train-tier1", "--seed", "7"],
        ["train-ssl", "--seed", "7", "--kind", "conn"],
        ["train-scratch", "--seed", "19"],
        ["train-image", "--seed", "42"],
        ["train-finetune", "--seed", "7"],
        ["train-fusion", "--seed", "7"],
        ["train-multiseed"],
        ["train-ofat", "--seed", "7"],
        ["build-index"],
        ["thresholds"],
        ["params"],
        ["evaluate-core"],
        ["evaluate-core", "--repro-sealed"],
        ["evaluate-all"],
        ["evaluate-all", "--skip-figures"],
        ["evaluate-all", "--repro-sealed"],
        ["evaluate-all", "--full-rebuild"],
        ["evaluate-final"],
        ["matched-budget"],
        ["refit-ablations"],
        ["multiseed-eval"],
        ["forensic-audits"],
        ["fair-fusion"],
        ["lofo-gate", "--seed", "101"],
        ["compare"],
        ["ablations"],
        ["robustness"],
        ["monitor-sim"],
        ["probes"],
        ["efficiency"],
        ["failure-taxonomy"],
        ["render-figures"],
        ["predict", "samples/demo_synthetic/normal_workstation", "--local-nets", "192.168.10.0/24"],
        ["predict", "samples/demo_synthetic/normal_workstation", "--local-nets"],
        ["predict", "samples/demo_synthetic/normal_workstation", "--strict-exit", "--disable-text"],
        ["calibrate-site", "samples/demo_synthetic/normal_workstation"],
        ["calibrate-site", "samples/demo_synthetic/normal_workstation", "--local-nets"],
        ["demo-cli"],
        ["demo-cli", "--out", "logs/demo_cli"],
        ["demo-ui", "--port", "8501"],
        ["feedback-retrain", "--simulate"],
    ):
        ns = parser.parse_args(argv)
        assert ns.command in COMMANDS

    targets = [
        ("trilens.models.train", "train_tier1"),
        ("trilens.models.train", "train_ssl"),
        ("trilens.models.train", "train_conn"),
        ("trilens.models.train", "train_image"),
        ("trilens.models.train", "train_text"),
        ("trilens.models.train", "train_fusion"),
        ("trilens.models.train", "train_multiseed"),
        ("trilens.models.train", "run_ofat_sweeps"),
        ("trilens.models.train", "run_lofo_and_gate_g1"),
        ("trilens.evaluation.evaluate", "evaluate"),
        ("trilens.evaluation.evaluate", "evaluate_final"),
        ("trilens.evaluation.matched_budget", "run_matched_budget_and_cost_decomp"),
        ("trilens.evaluation.refit_ablations", "run_refit_modality_ablations"),
        ("trilens.evaluation.multiseed_eval", "run_multiseed_pipeline_and_h2"),
        ("trilens.evaluation.forensic_audits", "run_forensic_audits"),
        ("trilens.evaluation.fair_comparison", "run_fair_fusion_and_switch"),
        ("trilens.evaluation.compare", "run_compare"),
        ("trilens.evaluation.ablations", "run_ablations"),
        ("trilens.evaluation.robustness", "run_robustness"),
        ("trilens.evaluation.probes", "run_probes"),
        ("trilens.evaluation.efficiency", "run_efficiency"),
        ("trilens.evaluation.failure_analysis", "run_failure_taxonomy"),
        ("trilens.evaluation.figures", "render_all_figures"),
    ]
    for mod_name, fn_name in targets:
        mod = importlib.import_module(mod_name)
        assert callable(getattr(mod, fn_name)), f"{mod_name}.{fn_name}"


def test_separated_confidence_populated_across_all_verdict_types(tmp_path, cfg):
    """AI 1 #5: demo.assess populates class_probability, review_priority, and rule_evidence without blurring."""

    class _ModeScorer:
        def __init__(self, mode: str):
            self.mode = mode
            self.rules = load_rules()
            self.cache: dict[str, float] = {}
            self.k = len(classes(cfg))

        def conn_logits(self, ws):
            z = np.zeros((len(ws), self.k), dtype=np.float32)
            if self.mode == "normal":
                z[:, 0] = 4.0
            elif self.mode == "neural_malicious":
                z[:, 1] = 5.0
            elif self.mode == "anomalous":
                z[:, 0] = 0.2
                z[:, 1] = 0.2
            else:
                z[:, 0] = 4.0
            return z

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
    d_plain = tmp_path / "plain"
    write_zeek(rows(3).with_columns(label=pl.lit(None, pl.Int8), family=pl.lit(None, pl.String)), d_plain)

    v_norm = assess(d_plain, cfg, _ModeScorer("normal"), th, PROV)[0]  # type: ignore[arg-type]
    assert v_norm.verdict == "normal" and v_norm.class_probability == v_norm.confidence
    assert v_norm.review_priority is None and v_norm.rule_evidence is None

    v_mal = assess(d_plain, cfg, _ModeScorer("neural_malicious"), th, PROV)[0]  # type: ignore[arg-type]
    assert v_mal.verdict == "malicious" and v_mal.reasons == ["attack_above_tau_m"]
    assert v_mal.class_probability is not None and v_mal.class_probability == v_mal.confidence
    assert v_mal.review_priority is None and v_mal.rule_evidence is None

    v_anom = assess(d_plain, cfg, _ModeScorer("anomalous"), th, PROV)[0]  # type: ignore[arg-type]
    assert v_anom.verdict == "anomalous" and v_anom.class_probability is None
    assert v_anom.review_priority is not None and v_anom.review_priority == v_anom.confidence
    assert v_anom.rule_evidence is None

    d_rule = tmp_path / "rule_hit"
    write_zeek(
        rows(3, http_user_agent="Hydra v9.1").with_columns(
            label=pl.lit(None, pl.Int8), family=pl.lit(None, pl.String)
        ),
        d_rule,
    )
    v_rule = assess(d_rule, cfg, _ModeScorer("normal"), th, PROV)[0]  # type: ignore[arg-type]
    assert v_rule.verdict == "malicious" and v_rule.reasons == ["tier0_rule"] and v_rule.confidence == 1.0
    assert v_rule.class_probability is None and v_rule.review_priority is None
    assert v_rule.rule_evidence is not None and "R002" in v_rule.rule_evidence
    assert "deterministic signature match" in v_rule.rule_evidence


def test_local_host_coverage_guard_and_env_fallback(tmp_path, cfg, monkeypatch):
    """H11: 0% and low local_host_coverage emit explicit guidance; LOCAL_NETS env recovers public captures."""

    class _FastScorer:
        def __init__(self, _cfg):
            self.rules = load_rules()
            self.cache: dict[str, float] = {}
            self.k = len(classes(_cfg))

        def provenance(self, _):
            return PROV

        def conn_logits(self, ws):
            z = np.zeros((len(ws), self.k), dtype=np.float32)
            z[:, 0] = 4.0
            return z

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
    monkeypatch.setattr("trilens.pipeline.demo.Scorer", _FastScorer)
    monkeypatch.setattr("trilens.pipeline.demo.load_thresholds", lambda _: th)
    monkeypatch.setattr("trilens.pipeline.demo._try_load_retriever", lambda _: None)
    monkeypatch.delenv("LOCAL_NETS", raising=False)

    # 1. 0% coverage (UWF-style public campus subnet with local_orig=F) -> structured cannot_assess + guidance
    d_pub = tmp_path / "uwf_public"
    write_zeek(
        rows(5, host="143.88.5.12", local_orig=False, local_resp=False).with_columns(
            label=pl.lit(None, pl.Int8), family=pl.lit(None, pl.String)
        ),
        d_pub,
    )
    summ0 = run_demo(cfg, [d_pub], out_dir=tmp_path / "out_zero")
    assert summ0.inputs[0].local_host_coverage == 0.0
    assert summ0.inputs[0].local_net_warning is not None
    assert "0% local host coverage" in summ0.inputs[0].local_net_warning
    assert "--local-nets" in summ0.inputs[0].local_net_warning
    assert "LOCAL_NETS=" in summ0.inputs[0].local_net_warning
    w0 = summ0.inputs[0].windows[0]
    assert w0.verdict == "cannot_assess" and w0.reasons == ["no_local_hosts"]
    assert "0% local host coverage" in (w0.detail or "") and "143.88.0.0/16" in (w0.detail or "")

    # 2. Partial low coverage (2 local + 18 public = 10% < 25%) -> scored local window + low-coverage warning
    d_low = tmp_path / "low_cov"
    mixed = pl.concat(
        [
            rows(2, host="192.168.1.10", local_orig=True),
            rows(18, host="143.88.9.4", local_orig=False, t0=1_600_000_020.0),
        ]
    ).with_columns(label=pl.lit(None, pl.Int8), family=pl.lit(None, pl.String))
    write_zeek(mixed, d_low)
    summ_low = run_demo(cfg, [d_low], out_dir=tmp_path / "out_low")
    assert summ_low.inputs[0].local_host_coverage == pytest.approx(0.1)
    assert summ_low.inputs[0].local_net_warning is not None
    assert "Low local host coverage" in summ_low.inputs[0].local_net_warning

    # 3. LOCAL_NETS env var resolves the public capture with 100% coverage and zero warning
    monkeypatch.setenv("LOCAL_NETS", "143.88.0.0/16")
    summ_env = run_demo(cfg, [d_pub], out_dir=tmp_path / "out_env")
    assert summ_env.inputs[0].local_host_coverage == 1.0
    assert summ_env.inputs[0].local_net_warning is None
    assert summ_env.inputs[0].windows[0].verdict == "normal"


def test_three_level_colliding_sensor_basenames_disambiguated(tmp_path, cfg, monkeypatch):
    """P1-6: 3-level nested sensor basenames (region1/shared/node vs region2/shared/node) produce distinct verdict_ids."""
    from trilens.pipeline.demo import run_predict

    class _StubScorer:
        def __init__(self, _cfg):
            self.rules = load_rules()
            self.cache: dict[str, float] = {}

        def provenance(self, _):
            return PROV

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
    monkeypatch.setattr("trilens.pipeline.demo.Scorer", _StubScorer)
    monkeypatch.setattr("trilens.pipeline.demo.load_thresholds", lambda _: th)
    monkeypatch.setattr("trilens.pipeline.demo._try_load_retriever", lambda _: None)

    fleet = tmp_path / "fleet"
    for region in ("region1", "region2"):
        missing_conn = fleet / region / "shared" / "node"
        missing_conn.mkdir(parents=True)
        (missing_conn / "dns.log").write_text(
            "#fields\tts\tquery\n1740000000.0\texample.com\n", encoding="utf-8"
        )

        pub_node = fleet / region / "pub" / "leaf"
        write_zeek(
            rows(4, host="143.88.5.12", local_orig=False, local_resp=False).with_columns(
                label=pl.lit(None, pl.Int8), family=pl.lit(None, pl.String)
            ),
            pub_node,
        )

    out_dir = tmp_path / "pred_out"
    run_predict(fleet, cfg, out_dir=out_dir)
    recs = [
        json.loads(ln)
        for ln in (out_dir / "verdicts.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert len(recs) == 4
    verdict_ids = [r["verdict_id"] for r in recs]
    assert len(set(verdict_ids)) == 4, f"duplicate verdict_ids on colliding 3-level basenames: {recs}"
    details = [r["detail"] for r in recs]
    for expected in ("region1/shared/node", "region2/shared/node", "region1/pub/leaf", "region2/pub/leaf"):
        assert any(expected in d for d in details), f"missing {expected!r} in {details}"


def test_disable_text_diagnostic_toggle_in_assess_and_predict(tmp_path, cfg, monkeypatch):
    """P1-6 viva toggle: --disable-text passes use_text=False and clears text scores without touching default path."""
    from trilens.pipeline.demo import run_predict

    seen_use_text: list[bool] = []

    class _ToggleScorer:
        def __init__(self, _cfg=None):
            self.rules = load_rules()
            self.cache: dict[str, float] = {"[dns] evil.example": 0.96}

        def provenance(self, _):
            return PROV

        def score_windows(self, ws, th, *, filtered_strings=None, benign_string_cache=None, use_text=True):
            seen_use_text.append(bool(use_text))
            n = len(ws)
            probs = np.zeros((n, len(classes(cfg))), dtype=np.float64)
            probs[:, 0] = 0.99
            return {
                "fused_probs": probs,
                "conn_probs": probs,
                "image_probs": probs,
                "string_scores": np.full(n, 0.96 if use_text else np.nan, dtype=np.float64),
                "rules": [[] for _ in range(n)],
                "verdict": np.array(["anomalous" if use_text else "normal"] * n, dtype=object),
                "reason": np.array(
                    ["views_disagree" if use_text else "normal_above_theta"] * n, dtype=object
                ),
                "family_idx": np.full(n, -1, dtype=np.int64),
                "ood_knn": np.zeros(n, dtype=np.float64),
                "ood_energy": np.zeros(n, dtype=np.float64),
                "tier_reached": np.full(n, 2, dtype=np.int64),
                "disagreement_traffic": np.zeros(n, dtype=np.float64),
                "disagreement_text": np.full(n, 0.85 if use_text else np.nan, dtype=np.float64),
                "disagreement_score": np.full(n, 0.85 if use_text else 0.0, dtype=np.float64),
                "dissenting_view": np.array(["strings" if use_text else None] * n, dtype=object),
            }

    d = tmp_path / "dga_cap"
    write_zeek(
        rows(
            3,
            service="dns",
            proto="udp",
            resp_p=53,
            has_http=False,
            http_method=None,
            http_uri=None,
            http_user_agent=None,
            http_status_code=None,
            http_request_body_len=None,
            http_response_body_len=None,
            has_dns=True,
            dns_query="evil.example",
            dns_qtype=1,
            dns_rcode=0,
            dns_AA=False,
            dns_RD=True,
            dns_RA=True,
            dns_rejected=False,
        ).with_columns(label=pl.lit(None, pl.Int8), family=pl.lit(None, pl.String)),
        d,
    )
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
    stub = _ToggleScorer()
    v_full = assess(d, cfg, stub, th, PROV)[0]  # type: ignore[arg-type]
    v_notxt = assess(d, cfg, stub, th, PROV, disable_text=True)[0]  # type: ignore[arg-type]
    assert seen_use_text == [True, False]
    assert v_full.verdict == "anomalous" and v_full.views.strings is True
    assert v_full.evidence.string_score == pytest.approx(0.96)
    assert v_notxt.verdict == "normal" and v_notxt.views.strings is False
    assert v_notxt.evidence.string_score is None
    assert v_notxt.evidence.per_view.text_malicious_prob is None
    assert v_notxt.evidence.per_view.disagreement_text is None
    assert v_notxt.evidence.top_strings == []

    monkeypatch.setattr("trilens.pipeline.demo.Scorer", _ToggleScorer)
    monkeypatch.setattr("trilens.pipeline.demo.load_thresholds", lambda _: th)
    monkeypatch.setattr("trilens.pipeline.demo._try_load_retriever", lambda _: None)
    pred_out = tmp_path / "pred_notxt"
    run_predict(d, cfg, out_dir=pred_out, disable_text=True)
    man = json.loads((pred_out / "manifest.json").read_text(encoding="utf-8"))
    assert man["disable_text"] is True


def test_conftest_splits_minilm_from_modernbert():
    """P0-3: needs_release gates on HAS_RELEASE and HAS_MINILM (not ModernBERT comparator weights)."""
    import conftest

    assert hasattr(conftest, "HAS_MINILM")
    assert hasattr(conftest, "HAS_MODERNBERT")
    assert hasattr(conftest, "needs_minilm")
    assert hasattr(conftest, "needs_modernbert")
    assert conftest.HAS_BASE == conftest.HAS_MODERNBERT
    # needs_release skip condition must match not (HAS_RELEASE and HAS_MINILM)
    assert conftest.needs_release.args[0] == (not (conftest.HAS_RELEASE and conftest.HAS_MINILM))
    assert "all-MiniLM-L6-v2" in conftest.needs_release.kwargs["reason"]


@needs_minilm
def test_minilm_loads_offline_without_network(cfg, monkeypatch):
    """P0-3: production all-MiniLM-L6-v2 loads strictly offline even on install-runtime hosts without ModernBERT."""
    import socket

    def _refuse(*a, **k):
        raise AssertionError("network access attempted while loading all-MiniLM-L6-v2")

    monkeypatch.setattr(socket.socket, "connect", _refuse)
    monkeypatch.setattr(socket, "create_connection", _refuse)
    from trilens.models.text import load_base, load_tokenizer

    tok = load_tokenizer(cfg.text.model_dir)
    assert tok("[dns] clinic.local")["input_ids"]
    model = load_base(cfg.text.model_dir)
    assert model is not None
