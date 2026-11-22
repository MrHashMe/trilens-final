"""Typed extension points for final-stage parts of the proposal (not implemented in the intermediate milestone).

Each stub fixes the interface the working pipeline will call, so the owner (role in brackets) can build against it.
Calling one raises NotImplementedError with the plan reference.
"""

import numpy as np
import polars as pl

from trilens.pipeline.verdict import Verdict
from trilens.utils.config import StrictModel


class EvidenceItem(StrictModel):
    """One retrieved explanation item (ATT&CK technique or similar past case)."""

    source: str
    ref: str
    text: str
    score: float


def tier1_gate(windows: pl.DataFrame) -> np.ndarray:
    """[B] Tier-1 MLP on cheap window aggregates: P(escalate to Tier 2) per window, target <= 50 ms per batch."""
    raise NotImplementedError("final stage: Tier-1 gate (models.stubs.Tier1MLP)")


def graph_view(events: pl.DataFrame) -> np.ndarray:
    """[B] Edge-GNN embedding per window from its host-peer graph (models.stubs.EdgeGNN)."""
    raise NotImplementedError("final stage: graph view")


def fuse(view_embeddings: np.ndarray, present: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """[B] Presence-masked fusion of conn/string/graph views -> (logits, embedding) (models.stubs.FusionHead)."""
    raise NotImplementedError("final stage: fusion head with per-view presence flags")


def knn_ood(embeddings: np.ndarray, reference: np.ndarray, k: int) -> np.ndarray:
    """[B] kNN distance to training embeddings as a second out-of-distribution score."""
    raise NotImplementedError("final stage: kNN OOD")


def retrieve_evidence(verdict: Verdict, k: int = 3) -> list[EvidenceItem]:
    """[C] ATT&CK technique and past-case retrieval for the analyst view (MiniLM embeddings, local index)."""
    raise NotImplementedError("final stage: evidence retrieval")


def drift_report(recent: pl.DataFrame, reference: pl.DataFrame) -> dict[str, float]:
    """[A] Feature and score drift between a recent batch and the training reference (monitoring)."""
    raise NotImplementedError("final stage: monitoring")
