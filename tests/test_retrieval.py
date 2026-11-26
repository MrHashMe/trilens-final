import json
from pathlib import Path

import numpy as np
import pytest

from trilens.pipeline.feedback import record as record_feedback
from trilens.retrieval.evidence import (
    BENCHMARK_25_WINDOWS,
    EvidenceRetriever,
    MiniLMEncoder,
    build_attack_index,
    evaluate_retrieval_benchmark,
    render_counterfactual_hint,
    render_summary,
)

HAS_MINILM = Path("models/all-minilm-l6-v2/model.safetensors").is_file()
HAS_TECHNIQUES = Path("data/reference/attack_v19_2_techniques.json").is_file()
HAS_INDEX = Path("checkpoints/release/attack_index.npz").is_file()

needs_minilm = pytest.mark.skipif(
    not HAS_MINILM, reason="all-MiniLM-L6-v2 weights absent (run `just install`)"
)


@needs_minilm
def test_minilm_offline_frozen_and_param_count(cfg):
    enc = MiniLMEncoder(cfg.retrieval.model_dir, max_length=cfg.retrieval.max_length)
    assert enc.parameter_count() == 22_713_216
    assert all(not p.requires_grad for p in enc.model.parameters())
    vecs = enc.encode(["port scanning reconnaissance", "TLS DGA command and control beacon"])
    assert vecs.shape == (2, 384) and vecs.dtype == np.float32
    norms = np.linalg.norm(vecs, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-4)


def test_attack_techniques_reference_file_valid(cfg):
    if not HAS_TECHNIQUES:
        pytest.skip("attack_v19_2_techniques.json not generated yet")
    doc = json.loads(cfg.retrieval.techniques_file.read_text(encoding="utf-8"))
    assert doc["attack_version"] == "19.2"
    assert doc["count"] >= 600
    ref_ids = {t["ref_id"] for t in doc["techniques"]}
    assert {"T1595", "T1110", "T1190", "T1498", "T1568.002", "T1071.001", "T1486"} <= ref_ids


@needs_minilm
def test_retrieval_hit_at_3_benchmark_and_confirmed_cases(tmp_path, cfg):
    idx_path = cfg.retrieval.index_file
    if not HAS_INDEX:
        idx_path = build_attack_index(
            cfg.retrieval.model_dir,
            cfg.retrieval.techniques_file,
            tmp_path / "attack_index.npz",
            max_length=cfg.retrieval.max_length,
        )
    ret = EvidenceRetriever(cfg.retrieval.model_dir, idx_path, max_length=cfg.retrieval.max_length)
    assert len(BENCHMARK_25_WINDOWS) == 25
    res = evaluate_retrieval_benchmark(ret, k=3)
    assert res["hit_at_k"] >= 0.85, (
        f"Hit@3 {res['hit_at_k']} < 0.85: {[d for d in res['details'] if not d['hit']]}"
    )

    # Verify confirmed analyst feedback cases are indexed and retrievable as source='confirmed_case'
    fb_file = tmp_path / "feedback.jsonl"
    record_feedback(
        verdicts=None,
        out=fb_file,
        verdict_id="11111111-2222-4333-8444-555555555555",
        action="confirm",
        analyst="V1",
        corrected_label="backdoor",
        reason_text="Clinic workstation Friday 03:10 periodic 90s TLS 1.3 SNI DGA beacon to q9x4m7k2.biz",
    )
    ret_with_fb = EvidenceRetriever(
        cfg.retrieval.model_dir, idx_path, feedback_file=fb_file, max_length=cfg.retrieval.max_length
    )
    hits = ret_with_fb.retrieve("Clinic workstation periodic 90s TLS 1.3 SNI DGA beacon", k=3)
    assert any(h.source == "confirmed_case" for h in hits)


def test_templated_summary_and_counterfactual_lengths():
    for verdict, reason, diss in (
        ("normal", "normal_above_theta", None),
        ("normal", "tier1_filtered", None),
        ("malicious", "tier0_rule", None),
        ("malicious", "attack_above_tau_m", None),
        ("anomalous", "views_disagree", "strings"),
        ("anomalous", "ood_knn", None),
        ("anomalous", "low_confidence", None),
    ):
        s = render_summary(
            host="192.168.10.42",
            verdict=verdict,
            reasons=[reason],
            family="scanning" if verdict == "malicious" else None,
            tactic="TA0043 Reconnaissance" if verdict == "malicious" else None,
            n_events=271,
            distinct_peers=14,
            p_normal=0.92 if verdict == "normal" else 0.12,
            ood_knn_distance=0.45,
            disagreement_score=0.72,
            dissenting_view=diss,
            string_score=0.98 if diss == "strings" else None,
            rule_ids=["R001"] if reason == "tier0_rule" else [],
            retrieved=[],
        )
        cf = render_counterfactual_hint(
            verdict=verdict,
            reasons=[reason],
            family="scanning" if verdict == "malicious" else None,
            p_normal=0.92 if verdict == "normal" else 0.12,
            theta=0.5,
            tau_m=0.8,
            ood_knn_distance=0.45,
            lambda_ood=0.35,
            disagreement_score=0.72,
            dissenting_view=diss,
            top_strings=["[dns] q9x4m7k2v8p1n3z.biz"],
            rule_ids=["R001"] if reason == "tier0_rule" else [],
        )
        assert 10 <= len(s) <= 400
        assert 10 <= len(cf) <= 300


def test_v11_counterfactual_hint_is_data_driven_not_hardcoded_periodic():
    """T3-1: views_disagree traffic counterfactual reflects actual periodicity/asymmetry/event count."""
    base = dict(
        verdict="anomalous",
        reasons=["views_disagree"],
        family=None,
        p_normal=0.90,
        theta=0.5,
        tau_m=0.8,
        ood_knn_distance=0.1,
        lambda_ood=0.35,
        disagreement_score=0.75,
        dissenting_view="image",
        top_strings=[],
        rule_ids=[],
    )
    h_per = render_counterfactual_hint(**base, periodicity_peak=0.72, byte_asymmetry=0.1, n_events=25)
    assert "periodic cadence" in h_per and "0.72" in h_per
    h_asym = render_counterfactual_hint(**base, periodicity_peak=0.05, byte_asymmetry=0.88, n_events=35)
    assert "byte asymmetry" in h_asym and "periodic/burst" not in h_asym
    h_burst = render_counterfactual_hint(**base, periodicity_peak=0.02, byte_asymmetry=0.05, n_events=250)
    assert "high-rate flow burst (250 events)" in h_burst and "periodic/burst" not in h_burst
    h_small = render_counterfactual_hint(**base, periodicity_peak=0.01, byte_asymmetry=0.02, n_events=18)
    assert "anomalous flow/raster structure (18 events)" in h_small and "periodic/burst" not in h_small


def test_r4_h1_attack_index_is_pickle_free(cfg):
    """R4-H1: checkpoints/release/attack_index.npz loads strictly with allow_pickle=False (zero object arrays)."""
    idx = cfg.retrieval.index_file
    if not idx.is_file():
        pytest.skip("attack_index.npz not built yet")
    with np.load(idx, allow_pickle=False) as data:
        assert "embeddings" in data.files and "ref_ids" in data.files
        for key in data.files:
            assert data[key].dtype != object, f"{key} must not use pickled object dtype"
