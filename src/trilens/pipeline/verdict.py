"""Verdict contract: the JSON object TriLens emits per host-window (OCSF Detection Finding-inspired)."""

import uuid
from typing import Literal, Self

from pydantic import Field, field_validator, model_validator

from trilens.utils.config import StrictModel

SCHEMA_VERSION = "trilens.verdict/1.0"
VerdictLabel = Literal["normal", "malicious", "anomalous", "cannot_assess"]
Reason = Literal[
    "tier0_rule",
    "tier1_filtered",
    "normal_above_theta",
    "attack_above_tau_m",
    "low_confidence",
    "views_disagree",
    "ood_knn",
    "empty_input",
    "unsupported_format",
    "malformed_input",
    "too_large",
    "missing_conn_log",
    "no_valid_records",
    "no_local_hosts",
    "too_few_events",
]
ViewName = Literal["conn", "strings", "image"]
SEVERITY = {"normal": 1, "anomalous": 3, "malicious": 4, "cannot_assess": 0}  # OCSF severity_id


def _validate_prob_dict(v: dict[str, float], field_name: str) -> dict[str, float]:
    if not v or not all(0.0 <= p <= 1.0 for p in v.values()) or abs(sum(v.values()) - 1.0) > 0.01:
        raise ValueError(f"{field_name} must be probabilities in [0, 1] summing to 1 (+-0.01): {v}")
    return v


class Views(StrictModel):
    """Which modalities were active when scoring this window."""

    conn: bool
    strings: bool
    image: bool


class RetrievedEvidence(StrictModel):
    """One retrieved MITRE ATT&CK v19.2 technique or confirmed historical case."""

    source: Literal["attack_v19.2", "confirmed_case"]
    ref_id: str
    title: str
    tactic: str
    similarity: float = Field(ge=-1.0, le=1.0)
    snippet: str = Field(max_length=300)


class PerViewScores(StrictModel):
    """Pre-fusion calibrated scores per modality and split cross-view disagreement metrics."""

    conn_probs: dict[str, float]
    image_probs: dict[str, float] | None = None
    text_malicious_prob: float | None = Field(default=None, ge=0.0, le=1.0)
    disagreement_traffic: float = Field(ge=0.0, le=1.0)
    disagreement_text: float | None = Field(default=None, ge=0.0, le=1.0)
    disagreement_score: float = Field(ge=0.0, le=1.0)
    dissenting_view: ViewName | None = None

    @field_validator("conn_probs")
    @classmethod
    def _conn_distribution(cls, v: dict[str, float]) -> dict[str, float]:
        return _validate_prob_dict(v, "conn_probs")

    @field_validator("image_probs")
    @classmethod
    def _image_distribution(cls, v: dict[str, float] | None) -> dict[str, float] | None:
        return None if v is None else _validate_prob_dict(v, "image_probs")


class Evidence(StrictModel):
    """Structured evidence backing a scored verdict for the analyst."""

    class_probs: dict[str, float]
    per_view: PerViewScores
    ood_knn_distance: float = Field(ge=0.0)
    ood_energy: float
    tier_reached: Literal[0, 1, 2]
    string_score: float | None = Field(default=None, ge=0.0, le=1.0)
    top_strings: list[str] = Field(default_factory=list, max_length=16)
    rule_ids: list[str] = Field(default_factory=list)
    n_events: int = Field(ge=0)
    n_events_scored: int = Field(ge=0)
    distinct_peers: int = Field(ge=0)
    retrieved: list[RetrievedEvidence] = Field(default_factory=list, max_length=5)
    summary: str = Field(max_length=400)
    counterfactual_hint: str | None = Field(default=None, max_length=300)

    @field_validator("class_probs")
    @classmethod
    def _distribution(cls, v: dict[str, float]) -> dict[str, float]:
        return _validate_prob_dict(v, "class_probs")


class Provenance(StrictModel):
    """Exact model, threshold and code versions behind a verdict."""

    schema_version: str = SCHEMA_VERSION
    tier1_sha256: str | None = None
    conn_sha256: str | None = None
    image_sha256: str | None = None
    text_adapter_sha256: str | None = None
    fusion_sha256: str | None = None
    thresholds_sha256: str | None = None
    config_hash: str
    git_sha: str


class Verdict(StrictModel):
    """One verdict. ``cannot_assess`` verdicts carry a reason and detail but no evidence."""

    verdict_id: str
    class_uid: Literal[2004] = 2004  # OCSF Detection Finding
    severity_id: int = Field(ge=0, le=6)
    window_id: str | None = None
    host: str | None = None
    start_time: float | None = None
    end_time: float | None = None
    verdict: VerdictLabel
    reasons: list[Reason] = Field(min_length=1)
    family: str | None = None
    tactic: str | None = None
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    views: Views | None = None
    evidence: Evidence | None = None
    detail: str | None = Field(default=None, max_length=500)
    provenance: Provenance

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        abstain = self.verdict == "cannot_assess"
        if abstain != (self.evidence is None):
            raise ValueError("cannot_assess carries no evidence; every other verdict carries evidence")
        if abstain and not self.detail:
            raise ValueError("cannot_assess needs a detail")
        if self.start_time is not None and self.end_time is not None and self.end_time < self.start_time:
            raise ValueError(f"end_time {self.end_time} < start_time {self.start_time}")
        return self


def verdict_id(window_id: str | None, provenance: Provenance, detail: str | None = None) -> str:
    """Deterministic id: same window, models and thresholds give the same id."""
    key = f"{window_id}|{provenance.model_dump_json()}|{detail}"
    return str(uuid.uuid5(uuid.NAMESPACE_URL, key))


def cannot_assess(
    reason: Reason,
    detail: str,
    provenance: Provenance,
    window_id: str | None = None,
    host: str | None = None,
) -> Verdict:
    """Structured response for input TriLens cannot score (malformed, empty, unsupported, too large, too small)."""
    return Verdict(
        verdict_id=verdict_id(window_id, provenance, f"{reason}:{detail}"),
        severity_id=0,
        window_id=window_id,
        host=host,
        verdict="cannot_assess",
        reasons=[reason],
        detail=detail[:500],
        provenance=provenance,
    )
