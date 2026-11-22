"""Verdict contract: the JSON object TriLens emits per host-window (OCSF Detection Finding-inspired)."""

import uuid
from typing import Literal, Self

from pydantic import Field, field_validator, model_validator

from trilens.utils.config import StrictModel

SCHEMA_VERSION = "trilens.verdict/0.3"
VerdictLabel = Literal["normal", "malicious", "anomalous", "cannot_assess"]
Reason = Literal[
    "tier0_rule", "normal_above_theta", "attack_above_tau_m", "low_confidence", "views_disagree",
    "empty_input", "unsupported_format", "malformed_input", "too_large", "missing_conn_log", "no_valid_records",
    "no_local_hosts", "too_few_events",
]
SEVERITY = {"normal": 1, "anomalous": 3, "malicious": 4, "cannot_assess": 0}  # OCSF severity_id


class Views(StrictModel):
    """Which views were present for this window (graph and time-series views are final-stage)."""

    conn: bool
    strings: bool
    graph: bool = False
    timeseries: bool = False


class Evidence(StrictModel):
    """What the decision was based on, for the analyst."""

    class_probs: dict[str, float]
    string_score: float | None = Field(default=None, ge=0.0, le=1.0)
    top_strings: list[str] = Field(default_factory=list, max_length=16)
    rule_ids: list[str] = Field(default_factory=list)
    n_events: int = Field(ge=0)
    n_events_scored: int = Field(ge=0)
    distinct_peers: int = Field(ge=0)

    @field_validator("class_probs")
    @classmethod
    def _distribution(cls, v: dict[str, float]) -> dict[str, float]:
        if not all(0.0 <= p <= 1.0 for p in v.values()) or abs(sum(v.values()) - 1.0) > 0.01:
            raise ValueError(f"class_probs must be probabilities in [0, 1] summing to 1 (+-0.01): {v}")
        return v


class Provenance(StrictModel):
    """Exact model, threshold and code versions behind a verdict."""

    schema_version: str = SCHEMA_VERSION
    conn_checkpoint_sha256: str | None = None
    text_adapter_sha256: str | None = None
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


def cannot_assess(reason: Reason, detail: str, provenance: Provenance, window_id: str | None = None,
                  host: str | None = None) -> Verdict:
    """Structured response for input TriLens cannot score (malformed, empty, unsupported, too large, too small)."""
    return Verdict(verdict_id=verdict_id(window_id, provenance, f"{reason}:{detail}"), severity_id=0,
                   window_id=window_id, host=host, verdict="cannot_assess", reasons=[reason], detail=detail[:500],
                   provenance=provenance)
