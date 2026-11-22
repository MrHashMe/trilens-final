"""Offline frozen-encoder evidence retrieval (all-MiniLM-L6-v2 over MITRE ATT&CK v19.2 and confirmed cases)."""

from trilens.retrieval.evidence import (
    BENCHMARK_25_WINDOWS,
    EvidenceRetriever,
    MiniLMEncoder,
    build_attack_index,
    evaluate_retrieval_benchmark,
    extract_attack_techniques,
    render_counterfactual_hint,
    render_summary,
)

__all__ = [
    "BENCHMARK_25_WINDOWS",
    "EvidenceRetriever",
    "MiniLMEncoder",
    "build_attack_index",
    "evaluate_retrieval_benchmark",
    "extract_attack_techniques",
    "render_counterfactual_hint",
    "render_summary",
]
