"""Evaluation result contract: everything `just evaluate` writes to outputs/eval/metrics.json is validated here first."""

from typing import Literal, Self

from pydantic import Field, model_validator

from trilens.pipeline.triage import Thresholds
from trilens.utils.config import StrictModel

# Window-level metrics that are proportions (rates, F1, AUROC) and must lie in [0, 1].
PROPORTIONS = (
    "known_macro_f1",
    "unknown_to_normal_leakage",
    "benign_false_escalation",
    "heldout_service_false_escalation",
    "known_attack_missed",
    "unknown_named_as_known_family",
    "known_attack_named_correctly",
    "ood_auroc_heldout",
)


class Interval(StrictModel):
    """Point estimate with its cluster-bootstrap percentile interval."""

    value: float
    ci_low: float
    ci_high: float

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if self.ci_low > self.ci_high:
            raise ValueError(f"interval bounds reversed: {self.ci_low} > {self.ci_high}")
        return self

    def within(self, lo: float, hi: float) -> bool:
        """True when the estimate and both bounds lie in [lo, hi]."""
        return all(lo <= x <= hi for x in (self.value, self.ci_low, self.ci_high))


class SystemResult(StrictModel):
    """One system (model, baseline or control) scored on an evaluation split under its validation operating point."""

    system: str = Field(min_length=1)
    known_macro_f1: Interval
    unknown_to_normal_leakage: Interval
    benign_false_escalation: Interval
    heldout_service_false_escalation: Interval
    known_attack_missed: Interval
    unknown_named_as_known_family: Interval
    known_attack_named_correctly: Interval
    cost_per_1000: Interval
    cost_s1_per_1000: Interval | None = None
    cost_s0_per_1000: Interval | None = None
    escalations_per_1000: Interval
    ood_auroc_heldout: Interval | None = None
    verdicts: dict[Literal["normal", "malicious", "anomalous"], int]

    @model_validator(mode="after")
    def _ranges(self) -> Self:
        bad = [n for n in PROPORTIONS if (iv := getattr(self, n)) is not None and not iv.within(0.0, 1.0)]
        cost_ok = self.cost_per_1000.within(0.0, 200_000.0)
        if self.cost_s1_per_1000 is not None:
            cost_ok = cost_ok and self.cost_s1_per_1000.within(0.0, 200_000.0)
        if self.cost_s0_per_1000 is not None:
            cost_ok = cost_ok and self.cost_s0_per_1000.within(0.0, 200_000.0)
        if bad or not cost_ok or not self.escalations_per_1000.within(0.0, 1000.0):
            raise ValueError(f"{self.system}: metric outside its range: {bad or 'cost/escalations'}")
        if any(n < 0 for n in self.verdicts.values()):
            raise ValueError("negative verdict count")
        return self


class CalibrationResult(StrictModel):
    """ECE of one model on known-class windows (bins in calibration_bins_*.csv)."""

    ece_equal_width: float = Field(ge=0.0, le=1.0)
    ece_equal_mass: float = Field(ge=0.0, le=1.0)
    items: int = Field(gt=0)


class StringSystemResult(StrictModel):
    """Item-level quality of one string classifier on the value-disjoint string test split."""

    auroc: Interval
    f1_at_0_5: Interval
    precision_at_0_5: float = Field(ge=0.0, le=1.0)
    recall_at_0_5: float = Field(ge=0.0, le=1.0)
    accuracy_by_source: dict[str, float]


class StringsResult(StrictModel):
    """String-view comparison (LoRA model vs char n-gram LR vs length/entropy control)."""

    items: int = Field(gt=0)
    train_items: int = Field(gt=0)
    dga_test_families_heldout: bool
    systems: dict[str, StringSystemResult]


class Percentiles(StrictModel):
    """Latency distribution in milliseconds."""

    p50: float = Field(ge=0.0)
    p95: float = Field(ge=0.0)
    max: float = Field(ge=0.0)


class LatencyResult(StrictModel):
    """Per-window scoring latency on this machine (CPU)."""

    windows: int = Field(gt=0)
    conn_ms: Percentiles
    strings_ms: Percentiles
    window_total_ms: Percentiles
    threads: int = Field(gt=0)
    machine: str
    peak_rss_mb: float = Field(gt=0.0)
    note: str


class EvaluationResult(StrictModel):
    """Top-level contents of outputs/eval/metrics.json, including the provenance stamp."""

    git_sha: str
    config_hash: str
    seed: int
    python: str
    platform: str
    libs: dict[str, str]
    utc: str
    split: Literal["report_test", "sealed_test", "cic2017", "uwf_zeekdata24"]
    windows: int = Field(gt=0)
    thresholds: Thresholds
    systems: list[SystemResult] = Field(min_length=2)
    paired: dict[str, Interval]
    calibration: dict[str, CalibrationResult]
    calibration_per_model: dict[str, dict[str, object]] = Field(default_factory=dict)
    strings: StringsResult
    latency: LatencyResult
    seconds: float = Field(ge=0.0)
    cost_scenario_primary: str = "S1"
    frozen_reproduction: bool = False
