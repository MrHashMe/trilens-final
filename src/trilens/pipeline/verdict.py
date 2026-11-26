"""Verdict contract: the JSON object TriLens emits per host-window (OCSF Detection Finding-inspired)."""

import re
import uuid
from typing import Literal, Self

from pydantic import Field, field_validator, model_validator

from trilens.utils.config import StrictModel

# ASCII C0/C1 control chars + Unicode Bidi override/isolate (CVE-2021-42574) & zero-width spoofing chars.
_FORBIDDEN_CTRL_BIDI_RE = re.compile(
    r"[\x00-\x1f\x7f-\x9f\u061c\u200b-\u200f\u202a-\u202e\u2066-\u2069\ufeff]"
)

SCHEMA_VERSION = "trilens.verdict/1.0"
VerdictLabel = Literal["normal", "malicious", "anomalous", "cannot_assess"]
ScoreOrigin = Literal["tier0_rule", "tier1_screen", "tier2_neural", "abstention", "cannot_assess"]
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
    "internal_error",
    "too_large",
    "missing_conn_log",
    "no_valid_records",
    "no_local_hosts",
    "too_few_events",
    "degraded_input",
]
ViewName = Literal["conn", "strings", "image"]
SEVERITY = {"normal": 1, "anomalous": 3, "malicious": 4, "cannot_assess": 0}  # OCSF severity_id
_CANNOT_ASSESS_REASONS = frozenset(
    {
        "empty_input",
        "unsupported_format",
        "malformed_input",
        "internal_error",
        "too_large",
        "missing_conn_log",
        "no_valid_records",
        "no_local_hosts",
        "too_few_events",
        "degraded_input",
    }
)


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

    conn_probs: dict[str, float] | None = None
    image_probs: dict[str, float] | None = None
    text_malicious_prob: float | None = Field(default=None, ge=0.0, le=1.0)
    disagreement_traffic: float = Field(ge=0.0, le=1.0)
    disagreement_text: float | None = Field(default=None, ge=0.0, le=1.0)
    disagreement_score: float = Field(ge=0.0, le=1.0)
    dissenting_view: ViewName | None = None

    @field_validator("conn_probs")
    @classmethod
    def _conn_distribution(cls, v: dict[str, float] | None) -> dict[str, float] | None:
        return None if v is None else _validate_prob_dict(v, "conn_probs")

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
    events_subsampled: bool = False
    distinct_peers: int = Field(ge=0)
    likely_family: str | None = None
    likely_family_prob: float | None = Field(default=None, ge=0.0, le=1.0)
    companion_warnings: list[str] = Field(default_factory=list, max_length=16)
    retrieved: list[RetrievedEvidence] = Field(default_factory=list, max_length=5)
    summary: str = Field(max_length=400)
    counterfactual_hint: str | None = Field(default=None, max_length=300)
    dissent_note: str | None = Field(default=None, max_length=300)

    @field_validator("class_probs")
    @classmethod
    def _distribution(cls, v: dict[str, float]) -> dict[str, float]:
        return _validate_prob_dict(v, "class_probs")

    @field_validator("top_strings")
    @classmethod
    def _top_strings_bounded(cls, v: list[str]) -> list[str]:
        if any(len(s) > 512 for s in v):
            raise ValueError("each entry in top_strings must be <= 512 characters")
        return v

    @model_validator(mode="after")
    def _counts_consistent(self) -> Self:
        if self.n_events_scored > self.n_events:
            raise ValueError(
                f"n_events_scored ({self.n_events_scored}) cannot exceed n_events ({self.n_events})"
            )
        return self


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
    sensor_id: str = Field(default="default", min_length=1, max_length=128)
    capture_id: str = ""
    window_id: str | None = None
    host: str | None = None
    start_time: float | None = None
    end_time: float | None = None
    verdict: VerdictLabel
    reasons: list[Reason] = Field(min_length=1)
    family: str | None = None
    tactic: str | None = None
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    class_probability: float | None = Field(default=None, ge=0.0, le=1.0)
    review_priority: float | None = Field(default=None, ge=0.0, le=1.0)
    rule_evidence: str | None = Field(default=None, max_length=256)
    score_origin: ScoreOrigin = "tier2_neural"
    routing_reason: str = ""
    tier2_skipped: bool = False
    timing_ms: float | None = Field(default=None, ge=0.0)
    views: Views | None = None
    evidence: Evidence | None = None
    detail: str | None = Field(default=None, max_length=500)
    provenance: Provenance

    @field_validator("sensor_id")
    @classmethod
    def _clean_sensor_id(cls, v: str) -> str:
        if _FORBIDDEN_CTRL_BIDI_RE.search(v):
            raise ValueError("sensor_id must not contain control or Unicode Bidi/zero-width characters")
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("sensor_id cannot be blank")
        return cleaned

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        abstain = self.verdict == "cannot_assess"
        if abstain != (self.evidence is None):
            raise ValueError("cannot_assess carries no evidence; every other verdict carries evidence")
        if abstain:
            if not self.detail:
                raise ValueError("cannot_assess needs a detail")
            if self.severity_id != 0:
                raise ValueError(f"cannot_assess must have severity_id=0, got {self.severity_id}")
            if (
                self.confidence is not None
                or self.class_probability is not None
                or self.review_priority is not None
                or self.rule_evidence is not None
                or self.family is not None
                or self.tactic is not None
                or self.views is not None
            ):
                raise ValueError(
                    "cannot_assess must not carry confidence, class_probability, review_priority, "
                    "rule_evidence, family, tactic, or views"
                )
            bad_r = [r for r in self.reasons if r not in _CANNOT_ASSESS_REASONS]
            if bad_r:
                raise ValueError(f"cannot_assess carries non-abstain reasons: {bad_r}")
        else:
            if self.severity_id != SEVERITY[self.verdict]:
                raise ValueError(
                    f"verdict={self.verdict!r} requires severity_id={SEVERITY[self.verdict]}, got {self.severity_id}"
                )
            bad_r = [r for r in self.reasons if r in _CANNOT_ASSESS_REASONS]
            if bad_r:
                raise ValueError(
                    f"scored verdict={self.verdict!r} cannot carry cannot_assess reasons: {bad_r}"
                )
            if self.verdict == "normal" and (self.family is not None or self.tactic is not None):
                raise ValueError("verdict='normal' must not carry attack family or tactic")
            if self.review_priority is not None and self.verdict != "anomalous":
                raise ValueError(
                    "review_priority is reserved for anomalous deferrals (not a calibrated probability)"
                )
            if self.rule_evidence is not None and "tier0_rule" not in self.reasons:
                raise ValueError("rule_evidence is reserved for deterministic tier0_rule verdicts")
            if self.class_probability is not None and (
                self.verdict == "anomalous" or "tier0_rule" in self.reasons
            ):
                raise ValueError(
                    "class_probability applies only to closed-world probabilistic verdicts "
                    "(normal or attack_above_tau_m)"
                )
        if self.start_time is not None and self.end_time is not None and self.end_time < self.start_time:
            raise ValueError(f"end_time {self.end_time} < start_time {self.start_time}")
        return self


def verdict_id(
    window_id: str | None,
    provenance: Provenance,
    detail: str | None = None,
    *,
    sensor_id: str = "default",
) -> str:
    """Deterministic id: same sensor, window, models and thresholds give the same id."""
    norm_sensor = (sensor_id or "default").strip() or "default"
    if norm_sensor == "default":
        key = f"{window_id}|{provenance.model_dump_json()}|{detail}"
    else:
        key = f"{norm_sensor}|{window_id}|{provenance.model_dump_json()}|{detail}"
    return str(uuid.uuid5(uuid.NAMESPACE_URL, key))


def make_verdict_id(
    host: str,
    slot: int | str,
    provenance: Provenance,
    *,
    sensor_id: str = "default",
    detail: str | None = None,
) -> str:
    """Deterministic host-slot verdict identifier incorporating logical ``sensor_id``."""
    return verdict_id(f"{host}|{slot}", provenance, detail=detail, sensor_id=sensor_id)


def cannot_assess(
    reason: Reason,
    detail: str,
    provenance: Provenance,
    window_id: str | None = None,
    host: str | None = None,
    *,
    sensor_id: str = "default",
    capture_id: str = "",
    timing_ms: float | None = None,
) -> Verdict:
    """Structured response for input TriLens cannot score (malformed, empty, unsupported, too large, too small)."""
    norm_sensor = "default" if sensor_id == "" else sensor_id
    return Verdict(
        verdict_id=verdict_id(window_id, provenance, f"{reason}:{detail}", sensor_id=norm_sensor),
        severity_id=0,
        sensor_id=norm_sensor,
        capture_id=capture_id,
        window_id=window_id,
        host=host,
        verdict="cannot_assess",
        reasons=[reason],
        score_origin="cannot_assess",
        routing_reason=f"cannot_assess_{reason}",
        tier2_skipped=True,
        timing_ms=timing_ms,
        detail=detail[:500],
        provenance=provenance,
    )
