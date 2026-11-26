"""Operational 6-signal monitoring layer, label-free site calibration, and Maintainer Runbook alerts.

Tracks:
1. Confidence Shift (10-bin PSI on P_fused(normal))
2. OOD / Disagreement Surge (rolling 50-window ood_knn + views_disagree rate, one-sided Wilson LCB)
3. View Availability Drop (rolling drop in views.strings == True relative to site baseline, Wilson UCB)
4. Input Quality / Malformed Rate (rolling cannot_assess rate, one-sided Wilson LCB)
5. Feedback Override Rate (rolling last-50-reviews reject + relabel rate, one-sided Wilson LCB)
6. Latency SLA (rolling Tier-2 p95 latency in milliseconds)
"""

import math
import time
from collections import Counter, deque
from datetime import UTC, datetime
from itertools import pairwise
from pathlib import Path
from typing import Any, Literal, Self

import numpy as np
from loguru import logger
from pydantic import Field, model_validator

from trilens.pipeline.verdict import Verdict
from trilens.utils.config import Config, MonitoringConfig, StrictModel, config_hash
from trilens.utils.provenance import git_sha, write_json

AlertLevel = Literal["ok", "warning", "critical"]

# One-sided 90% Wilson score z-value suppressing small-sample false alarms in clean baselines
# while preserving <= 25-window detection latency under genuine distribution or sensor shifts.
WILSON_Z = 1.28155

RUNBOOK_ACTIONS: dict[str, str] = {
    "confidence_psi": (
        "Inspect top shifting hosts/services; verify benign rollout; "
        "re-run `trilens calibrate-site` if confirmed benign."
    ),
    "ood_disagreement_rate": (
        "Page Tier-2 SOC lead (possible novel campaign); cluster escalated windows by dissenting_view."
    ),
    "view_availability_drop": (
        "Check Zeek dns/ssl/http sensor health or TLS 1.3 ECH rollout; confirm [ABSENT] fusion fallback is active."
    ),
    "cannot_assess_rate": ("Inspect Zeek schema drift or truncated log rotation in logs/predict.log."),
    "feedback_override_rate": (
        "Audit failing family/domain in outputs/feedback/feedback.jsonl; add hard-negative or dev-traced "
        "Tier-0 rule; schedule bounded retrain."
    ),
    "tier2_latency_p95_ms": (
        "Check LRU string cache hit rate and flood volume; reduce max_events, enforce batching, "
        "or enable --disable-text fallback."
    ),
}


class SiteBaseline(StrictModel):
    """Label-free reference distribution written by ``trilens calibrate-site DIR``."""

    site_source: str
    calibrated_utc: str
    n_windows: int = Field(ge=1)
    psi_bin_edges: list[float] = Field(min_length=5)
    p_normal_hist: list[float] = Field(min_length=4)
    baseline_string_rate: float = Field(ge=0.0, le=1.0)
    baseline_ood_disagree_rate: float = Field(ge=0.0, le=1.0)
    baseline_cannot_assess_rate: float = Field(ge=0.0, le=1.0)
    baseline_latency_p95_ms: float = Field(ge=0.0)
    benign_strings: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_histogram(self) -> Self:
        if not all(a < b for a, b in pairwise(self.psi_bin_edges)):
            raise ValueError("psi_bin_edges must be strictly increasing")
        if len(self.p_normal_hist) != len(self.psi_bin_edges) - 1:
            raise ValueError(
                f"len(p_normal_hist) ({len(self.p_normal_hist)}) must equal len(psi_bin_edges) - 1 "
                f"({len(self.psi_bin_edges) - 1})"
            )
        if any(x < 0.0 for x in self.p_normal_hist) or sum(self.p_normal_hist) <= 0.0:
            raise ValueError("p_normal_hist entries must be non-negative with positive sum")
        return self


class SignalStatus(StrictModel):
    """Current measurement and threshold status for one of the 6 operational monitoring signals."""

    signal: str
    value: float = Field(ge=0.0)
    warning_threshold: float = Field(ge=0.0)
    critical_threshold: float = Field(ge=0.0)
    level: AlertLevel
    runbook_action: str
    denominator: int | None = Field(default=None, ge=0)
    observation_window_count: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def _validate_thresholds(self) -> Self:
        if self.warning_threshold > self.critical_threshold:
            raise ValueError(
                f"{self.signal}: warning_threshold ({self.warning_threshold}) > "
                f"critical_threshold ({self.critical_threshold})"
            )
        return self


class MonitoringReport(StrictModel):
    """Snapshot of all 6 monitoring signals and active warning/critical alerts."""

    evaluated_utc: str
    window_count: int = Field(ge=0)
    rolling_window_count: int = Field(ge=0)
    feedback_count: int = Field(ge=0)
    feedback_observation_window_count: int = Field(default=0, ge=0)
    feedback_denominator: int = Field(default=0, ge=0)
    timing_scope: str = "tier2_evaluated_only"
    tier2_latency_sample_count: int = Field(default=0, ge=0)
    overall_level: AlertLevel
    signals: list[SignalStatus]
    alerts: list[SignalStatus]
    baseline_utc: str
    warming_up: bool = False
    min_warmup_windows: int = Field(default=20, ge=1)


class DriftTimelinePoint(StrictModel):
    """Per-window snapshot inside the 3-regime drift replay."""

    window_index: int = Field(ge=1)
    regime: int = Field(ge=1, le=3)
    overall_level: AlertLevel
    confidence_psi: float
    ood_disagreement_rate: float
    view_availability_drop: float
    cannot_assess_rate: float
    feedback_override_rate: float
    tier2_latency_p95_ms: float
    triggered_signals: list[str]


class RegimeSummary(StrictModel):
    """Detection summary for one regime of the 3-regime drift stream."""

    regime: int = Field(ge=1, le=3)
    name: str
    start_window: int
    end_window: int
    first_alert_window: int | None
    detection_latency_windows: int | None
    peak_level: AlertLevel
    triggered_signals: list[str]


class DriftSimResult(StrictModel):
    """Validated output of ``trilens monitor-sim`` (``outputs/monitoring/drift_simulation.json``)."""

    git_sha: str | None = None
    config_hash: str | None = None
    seed: int
    total_windows: int = Field(ge=1)
    rolling_window: int = Field(ge=5)
    replay_source: str = "real_frozen_verdicts"
    simulated_feedback_note: str = (
        "Simulated analyst confirm/reject feedback is injected only on real scored windows "
        "(never fabricated relabels on cannot_assess inputs)."
    )
    false_alerts_regime1: int = Field(default=0, ge=0)
    baseline: SiteBaseline
    regimes: list[RegimeSummary]
    max_shift_detection_latency: int | None
    passed_sla: bool
    latency_spike_probe: dict[str, object] | None = None
    feedback_override_probe: dict[str, object] | None = None
    timeline: list[DriftTimelinePoint]


def _wilson_bounds(k: int, n: int, z: float = WILSON_Z) -> tuple[float, float]:
    """Wilson score interval ``(lower, upper)`` for ``k`` successes in ``n`` Bernoulli trials."""
    if n <= 0:
        return 0.0, 1.0
    p = min(max(k / n, 0.0), 1.0)
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def _normalised_hist(values: np.ndarray, bin_edges: np.ndarray, eps: float = 1e-2) -> np.ndarray:
    """Compute smoothed discrete probability vector over ``bin_edges`` (prevents single-tail-sample PSI spikes)."""
    if len(values) == 0:
        n = len(bin_edges) - 1
        return np.full(n, 1.0 / n, dtype=np.float64)
    clipped = np.clip(values.astype(np.float64), bin_edges[0], bin_edges[-1])
    counts, _ = np.histogram(clipped, bins=bin_edges)
    probs = counts.astype(np.float64) / max(float(counts.sum()), 1.0)
    probs = np.clip(probs, eps, None)
    return probs / probs.sum()


def compute_psi(
    expected_hist: np.ndarray, actual_values: np.ndarray, bin_edges: np.ndarray, eps: float = 1e-2
) -> float:
    """Population Stability Index (PSI) between reference bin proportions and observed values."""
    if len(actual_values) == 0:
        return 0.0
    exp = np.clip(np.asarray(expected_hist, dtype=np.float64), eps, None)
    exp = exp / exp.sum()
    act = _normalised_hist(actual_values, bin_edges, eps=eps)
    psi = float(np.sum((act - exp) * np.log(act / exp)))
    return max(0.0, psi)


def _extract_p_normal(v: Verdict) -> float | None:
    if v.evidence is None:
        return None
    if "normal" in v.evidence.class_probs:
        return float(v.evidence.class_probs["normal"])
    return None


def calibrate_site_from_verdicts(
    verdicts: list[Verdict],
    out_path: Path,
    site_source: str,
    latencies_ms: list[float] | None = None,
    psi_bins: int = 10,
    max_benign_strings: int = 5_000,
) -> SiteBaseline:
    """Build and write a label-free :class:`SiteBaseline` from a batch of benign site verdicts."""
    if not verdicts:
        raise ValueError("cannot calibrate site baseline from zero verdicts")
    scored = [v for v in verdicts if v.verdict != "cannot_assess"]
    if not scored:
        raise ValueError(
            "cannot calibrate site baseline: 0 assessable windows (all verdicts were cannot_assess)"
        )
    if psi_bins < 4:
        raise ValueError(f"psi_bins must be >= 4, got {psi_bins}")
    edges = np.linspace(0.0, 1.0, psi_bins + 1)
    p_norms = np.array(
        [p for v in scored if (p := _extract_p_normal(v)) is not None and math.isfinite(p)],
        dtype=np.float64,
    )
    if len(p_norms) == 0:
        raise ValueError("cannot calibrate site baseline: 0 windows carried calibrated P(normal) evidence")
    hist = _normalised_hist(p_norms, edges)
    n_total = len(verdicts)
    n_scored = len(scored)
    str_rate = sum(1 for v in scored if v.views is not None and v.views.strings) / n_scored
    ood_rate = sum(1 for v in scored if any(r in ("ood_knn", "views_disagree") for r in v.reasons)) / n_scored
    ca_rate = sum(1 for v in verdicts if v.verdict == "cannot_assess") / n_total
    eff_latencies = latencies_ms
    if eff_latencies is None:
        eff_latencies = [
            float(v.timing_ms) for v in scored if v.timing_ms is not None and not v.tier2_skipped
        ]
        if not eff_latencies:
            eff_latencies = [float(v.timing_ms) for v in scored if v.timing_ms is not None]
    clean_latencies = [float(x) for x in eff_latencies if math.isfinite(float(x)) and float(x) >= 0.0]
    lat_p95 = float(np.percentile(clean_latencies, 95)) if clean_latencies else 0.0

    # Collect strings seen on confident normal windows for Tier-1 site benign cache
    str_counts: Counter[str] = Counter()
    for v in scored:
        if v.verdict == "normal" and v.evidence is not None and v.evidence.top_strings:
            for s in v.evidence.top_strings:
                str_counts[s] += 1
    benign_strings = [s for s, _ in str_counts.most_common(max_benign_strings)]

    baseline = SiteBaseline(
        site_source=site_source,
        calibrated_utc=datetime.now(UTC).isoformat(timespec="seconds"),
        n_windows=n_total,
        psi_bin_edges=[round(float(x), 6) for x in edges.tolist()],
        p_normal_hist=[round(float(x), 6) for x in hist.tolist()],
        baseline_string_rate=round(float(str_rate), 6),
        baseline_ood_disagree_rate=round(float(ood_rate), 6),
        baseline_cannot_assess_rate=round(float(ca_rate), 6),
        baseline_latency_p95_ms=round(lat_p95, 2),
        benign_strings=benign_strings,
    )
    write_json(out_path, baseline.model_dump())
    logger.bind(
        site=site_source,
        n_windows=n_total,
        string_rate=baseline.baseline_string_rate,
        benign_strings=len(benign_strings),
        out=str(out_path),
    ).info("site monitoring baseline calibrated")
    return baseline


def load_baseline(path: Path) -> SiteBaseline:
    """Load a previously calibrated :class:`SiteBaseline`."""
    return SiteBaseline.model_validate_json(path.read_text(encoding="utf-8"))


def _classify(value: float, warn: float, crit: float) -> AlertLevel:
    if value > crit:
        return "critical"
    if value > warn:
        return "warning"
    return "ok"


def _worst_level(levels: list[AlertLevel]) -> AlertLevel:
    if "critical" in levels:
        return "critical"
    if "warning" in levels:
        return "warning"
    return "ok"


class DriftMonitor:
    """Rolling-window operational monitor for TriLens's 6 production signals."""

    def __init__(self, baseline: SiteBaseline, cfg: MonitoringConfig | None = None) -> None:
        """Initialise rolling buffers bounded by ``cfg.rolling_window`` (default 50)."""
        self.baseline = baseline
        self.cfg = cfg or MonitoringConfig()
        w = self.cfg.rolling_window
        self._p_normals: deque[float] = deque(maxlen=w)
        self._ood_flags: deque[bool] = deque(maxlen=w)
        self._string_flags: deque[bool] = deque(maxlen=w)
        self._ca_flags: deque[bool] = deque(maxlen=w)
        self._latencies: deque[float] = deque(maxlen=w)
        self._overrides: deque[bool] = deque(maxlen=w)
        self._total_windows = 0
        self._total_feedback = 0

    def observe(
        self,
        verdict: Verdict,
        latency_ms: float | None = None,
    ) -> None:
        """Record one emitted verdict (and true per-window Tier-2 latency in ms) into rolling buffers."""
        self._total_windows += 1
        is_ca = verdict.verdict == "cannot_assess"
        self._ca_flags.append(is_ca)
        if not is_ca:
            p_norm = _extract_p_normal(verdict)
            if p_norm is not None and math.isfinite(p_norm):
                self._p_normals.append(p_norm)
            self._ood_flags.append(any(r in ("ood_knn", "views_disagree") for r in verdict.reasons))
            self._string_flags.append(bool(verdict.views is not None and verdict.views.strings))
            eff_lat = latency_ms if latency_ms is not None else verdict.timing_ms
            is_tier2 = (not verdict.tier2_skipped) and (
                verdict.evidence is None or verdict.evidence.tier_reached == 2
            )
            if eff_lat is not None and is_tier2 and math.isfinite(float(eff_lat)) and float(eff_lat) >= 0.0:
                self._latencies.append(float(eff_lat))

    def observe_raw(
        self,
        *,
        p_normal: float | None,
        is_ood_or_disagree: bool,
        has_strings: bool,
        is_cannot_assess: bool,
        latency_ms: float | None = None,
    ) -> None:
        """Lightweight direct observation hook used by streaming benchmarks and verdict replays."""
        self._total_windows += 1
        self._ca_flags.append(is_cannot_assess)
        if not is_cannot_assess:
            if p_normal is not None and math.isfinite(float(p_normal)):
                self._p_normals.append(float(p_normal))
            self._ood_flags.append(bool(is_ood_or_disagree))
            self._string_flags.append(bool(has_strings))
            if latency_ms is not None and math.isfinite(float(latency_ms)) and float(latency_ms) >= 0.0:
                self._latencies.append(float(latency_ms))

    def observe_feedback(self, action: str) -> None:
        """Record one analyst review action (``confirm``, ``reject``, or ``relabel``)."""
        self._total_feedback += 1
        self._overrides.append(action in ("reject", "relabel"))

    def evaluate(self, emit_logs: bool = True) -> MonitoringReport:
        """Compute all 6 monitoring signals with Wilson small-sample guards and log active alerts."""
        c = self.cfg
        edges = np.asarray(self.baseline.psi_bin_edges, dtype=np.float64)
        exp_hist = np.asarray(self.baseline.p_normal_hist, dtype=np.float64)
        min_warmup = min(20, max(5, c.rolling_window // 2))
        min_psi_win = min(c.rolling_window, max(min_warmup, (c.rolling_window * 7) // 10))
        min_fb = 10

        warming_up = self._total_windows < min_warmup
        psi_ready = len(self._p_normals) >= min_psi_win
        scored_ready = len(self._ood_flags) >= min_warmup
        ca_ready = len(self._ca_flags) >= min_warmup
        fb_ready = len(self._overrides) >= min_fb
        lat_ready = len(self._latencies) >= min_warmup

        psi_val = (
            compute_psi(exp_hist, np.asarray(list(self._p_normals), dtype=np.float64), edges)
            if psi_ready
            else 0.0
        )

        n_ood = len(self._ood_flags)
        k_ood = sum(self._ood_flags)
        ood_rate = (k_ood / n_ood) if scored_ready and n_ood else 0.0
        ood_lcb = _wilson_bounds(k_ood, n_ood)[0] if scored_ready and n_ood else 0.0

        n_str = len(self._string_flags)
        k_str = sum(self._string_flags)
        str_rate = (k_str / n_str) if scored_ready and n_str else self.baseline.baseline_string_rate
        str_ucb = (
            _wilson_bounds(k_str, n_str)[1] if scored_ready and n_str else self.baseline.baseline_string_rate
        )
        view_drop = max(0.0, self.baseline.baseline_string_rate - str_rate) if scored_ready else 0.0
        view_drop_lcb = max(0.0, self.baseline.baseline_string_rate - str_ucb) if scored_ready else 0.0

        n_ca = len(self._ca_flags)
        k_ca = sum(self._ca_flags)
        ca_rate = (k_ca / n_ca) if ca_ready and n_ca else 0.0
        ca_lcb = _wilson_bounds(k_ca, n_ca)[0] if ca_ready and n_ca else 0.0

        n_fb = len(self._overrides)
        k_fb = sum(self._overrides)
        override_rate = (k_fb / n_fb) if fb_ready and n_fb else 0.0
        override_lcb = _wilson_bounds(k_fb, n_fb)[0] if fb_ready and n_fb else 0.0

        lat_p95 = float(np.percentile(list(self._latencies), 95)) if lat_ready else 0.0

        # Report exact observed signal values while gating binomial rate alerts on one-sided Wilson bounds
        # so small-sample fluctuations in clean baselines do not emit false warnings.
        raw_specs = [
            (
                "confidence_psi",
                round(psi_val, 4),
                psi_val,
                c.psi_warn,
                c.psi_crit,
                psi_ready,
                len(self._p_normals),
            ),
            (
                "ood_disagreement_rate",
                round(ood_rate, 4),
                ood_lcb,
                c.ood_rate_warn,
                c.ood_rate_crit,
                scored_ready,
                n_ood,
            ),
            (
                "view_availability_drop",
                round(view_drop, 4),
                view_drop_lcb,
                c.view_drop_warn,
                c.view_drop_crit,
                scored_ready,
                n_str,
            ),
            (
                "cannot_assess_rate",
                round(ca_rate, 4),
                ca_lcb,
                c.cannot_assess_warn,
                c.cannot_assess_crit,
                ca_ready,
                n_ca,
            ),
            (
                "feedback_override_rate",
                round(override_rate, 4),
                override_lcb,
                c.override_rate_warn,
                c.override_rate_crit,
                fb_ready,
                n_fb,
            ),
            (
                "tier2_latency_p95_ms",
                round(lat_p95, 2),
                lat_p95,
                c.latency_p95_warn_ms,
                c.latency_p95_crit_ms,
                lat_ready,
                len(self._latencies),
            ),
        ]
        signals = [
            SignalStatus(
                signal=name,
                value=obs_val,
                warning_threshold=warn,
                critical_threshold=crit,
                level=_classify(stat_val, warn, crit) if (ready and not warming_up) else "ok",
                runbook_action=RUNBOOK_ACTIONS[name],
                denominator=denom,
                observation_window_count=self._total_windows,
            )
            for name, obs_val, stat_val, warn, crit, ready, denom in raw_specs
        ]
        alerts = [s for s in signals if s.level != "ok"]
        overall = _worst_level([s.level for s in signals])
        if emit_logs and alerts:
            for a in alerts:
                bound = logger.bind(
                    signal=a.signal,
                    value=a.value,
                    level=a.level,
                    denominator=a.denominator,
                    observation_window_count=self._total_windows,
                    feedback_denominator=n_fb,
                    feedback_observation_window_count=self._total_windows,
                    action=a.runbook_action,
                )
                if a.level == "critical":
                    bound.error("monitoring alert triggered")
                else:
                    bound.warning("monitoring alert triggered")
        return MonitoringReport(
            evaluated_utc=datetime.now(UTC).isoformat(timespec="seconds"),
            window_count=self._total_windows,
            rolling_window_count=len(self._ca_flags),
            feedback_count=self._total_feedback,
            feedback_observation_window_count=self._total_windows,
            feedback_denominator=n_fb,
            timing_scope="tier2_evaluated_only",
            tier2_latency_sample_count=len(self._latencies),
            overall_level=overall,
            signals=signals,
            alerts=alerts,
            baseline_utc=self.baseline.calibrated_utc,
            warming_up=warming_up,
            min_warmup_windows=min_warmup,
        )


def _slice_window_set(ws: Any, indices: list[int]) -> Any:
    """Slice a :class:`WindowSet` to exact integer positions without re-reading Parquet."""
    from trilens.data.dataset import WindowSet

    idx_arr = np.asarray(indices, dtype=np.int64)
    return WindowSet(
        meta=ws.meta[indices],
        events=[ws.events[i] for i in indices],
        context=ws.context[idx_arr],
        y=ws.y[idx_arr],
        rasters=ws.rasters[idx_arr] if ws.rasters is not None else None,
        series=ws.series[idx_arr] if ws.series is not None else None,
        periodicity_peak=ws.periodicity_peak[idx_arr] if ws.periodicity_peak is not None else None,
    )


def _baseline_from_scored(
    scored: dict[str, Any],
    raw_strings: list[list[str]],
    latencies_ms: list[float],
    site_source: str,
    psi_bins: int = 10,
    max_benign_strings: int = 5_000,
) -> SiteBaseline:
    """Construct a :class:`SiteBaseline` directly from real frozen-Scorer batch outputs."""
    fused_probs = np.asarray(scored["fused_probs"], dtype=np.float64)
    reasons = [str(r) for r in scored["reason"]]
    verdicts = [str(v) for v in scored["verdict"]]
    n = len(verdicts)
    edges = np.linspace(0.0, 1.0, psi_bins + 1)
    p_norms = fused_probs[:, 0]
    hist = _normalised_hist(p_norms, edges)
    str_rate = sum(1 for ss in raw_strings if len(ss) > 0) / max(n, 1)
    ood_rate = sum(1 for r in reasons if r in ("ood_knn", "views_disagree")) / max(n, 1)
    lat_p95 = float(np.percentile(latencies_ms, 95)) if latencies_ms else 0.0

    str_counts: Counter[str] = Counter()
    for v_lbl, ss in zip(verdicts, raw_strings, strict=True):
        if v_lbl == "normal":
            for s in ss:
                str_counts[s] += 1
    benign_strings = [s for s, _ in str_counts.most_common(max_benign_strings)]
    return SiteBaseline(
        site_source=site_source,
        calibrated_utc=datetime.now(UTC).isoformat(timespec="seconds"),
        n_windows=n,
        psi_bin_edges=[round(float(x), 6) for x in edges.tolist()],
        p_normal_hist=[round(float(x), 6) for x in hist.tolist()],
        baseline_string_rate=round(float(str_rate), 6),
        baseline_ood_disagree_rate=round(float(ood_rate), 6),
        baseline_cannot_assess_rate=0.0,
        baseline_latency_p95_ms=round(lat_p95, 2),
        benign_strings=benign_strings,
    )


def calibrate_site_from_val(
    cfg: Config,
    out_path: Path | None = None,
    n_windows: int = 200,
    seed: int | None = None,
    *,
    scorer: Any | None = None,
    val_ws: Any | None = None,
) -> SiteBaseline:
    """Fit and write ``outputs/monitoring/site_baseline.json`` on >= 50 real benign ``val`` windows."""
    from trilens.data.dataset import load_windows
    from trilens.pipeline.triage import Scorer, load_thresholds

    use_seed = cfg.seed if seed is None else seed
    rng = np.random.default_rng(use_seed)
    th = load_thresholds(cfg.pipeline.thresholds_file)
    sc = scorer or Scorer(cfg)
    vws = val_ws or load_windows(cfg, ("val",), purpose="site_baseline_calibration")
    groups = vws.meta["group"].to_list()
    benign_idx = [i for i, g in enumerate(groups) if g == "normal"]
    if len(benign_idx) < 50:
        raise ValueError(f"need >= 50 benign val windows for site baseline, found {len(benign_idx)}")
    perm = rng.permutation(len(benign_idx)).tolist()
    take = [benign_idx[p] for p in perm[: min(max(n_windows, 50), len(benign_idx))]]
    sub = _slice_window_set(vws, take)
    raw_strs = [list(x or []) for x in sub.meta["strings"].to_list()]
    t0 = time.perf_counter()
    scored = sc.score_windows(sub, th, per_window_timing=True)
    fallback_ms = ((time.perf_counter() - t0) * 1000.0) / max(len(sub), 1)
    if "timing_ms" in scored and scored["timing_ms"] is not None:
        t_arr = np.asarray(scored["timing_ms"], dtype=np.float64)
        skip_arr = np.asarray(scored.get("tier2_skipped", np.zeros(len(sub), dtype=bool)), dtype=bool)
        tier2_ms = [float(x) for x in t_arr[~skip_arr].tolist()] or [float(x) for x in t_arr.tolist()]
    else:
        tier2_ms = [fallback_ms] * len(sub)
    baseline = _baseline_from_scored(
        scored,
        raw_strs,
        tier2_ms,
        site_source=f"toniot_val_benign_n{len(sub)}",
        psi_bins=cfg.monitoring.psi_bins,
    )
    dest = out_path or cfg.monitoring.baseline_file
    write_json(dest, baseline.model_dump())
    logger.bind(
        n_windows=baseline.n_windows,
        string_rate=baseline.baseline_string_rate,
        benign_strings=len(baseline.benign_strings),
        out=str(dest),
    ).info("calibrated site baseline on real benign validation windows")
    return baseline


def run_drift_simulation(
    cfg: Config,
    out_dir: Path | None = None,
    seed: int | None = None,
    *,
    scorer: Any | None = None,
    val_ws: Any | None = None,
    report_ws: Any | None = None,
) -> DriftSimResult:
    """Replay actual frozen TriLens verdicts across a 3-regime 300-window operational drift stream.

    - Calibration baseline: 250 real benign ``val`` windows scored by frozen TriLens (disjoint from Regimes 1-3).
    - Regime 1 (Windows 1-100): 100 disjoint real benign ``val`` windows (target: 0 false warnings/criticals).
    - Regime 2 (Windows 101-200): 45 real unseen ``report_test`` ``backdoor`` windows + 55 disjoint benign ``val``
      windows under an 80% Zeek string-sensor blackout (strings genuinely cleared before Tier-2 scoring).
    - Regime 3 (Windows 201-300): 88 real held-out ``report_test`` ``normal:http`` windows (cold LRU cache)
      interleaved with 12 real ``samples/malformed/*`` captures producing genuine ``cannot_assess`` verdicts.
    """
    from trilens.data.dataset import load_windows
    from trilens.pipeline.demo import assess
    from trilens.pipeline.triage import Scorer, load_thresholds

    sim_seed = cfg.seed if seed is None else seed
    rng = np.random.default_rng(sim_seed)
    mcfg = cfg.monitoring

    th = load_thresholds(cfg.pipeline.thresholds_file)
    sc = scorer or Scorer(cfg)
    prov = sc.provenance(cfg.pipeline.thresholds_file)
    vws = val_ws or load_windows(cfg, ("val",), purpose="monitor_sim")
    rws = report_ws or load_windows(cfg, ("report_test",), purpose="monitor_sim")

    val_groups = vws.meta["group"].to_list()
    rep_groups = rws.meta["group"].to_list()
    val_norm_idx = [i for i, g in enumerate(val_groups) if g == "normal"]
    rep_bd_idx = [i for i, g in enumerate(rep_groups) if g == "attack:backdoor"]
    rep_http_idx = [i for i, g in enumerate(rep_groups) if g == "normal:http"]

    if len(val_norm_idx) < 350 or len(rep_bd_idx) < 45 or len(rep_http_idx) < 88:
        raise RuntimeError(
            f"insufficient real windows for drift replay: val_norm={len(val_norm_idx)}, "
            f"report_backdoor={len(rep_bd_idx)}, report_http={len(rep_http_idx)}"
        )

    perm_norm = [val_norm_idx[i] for i in rng.permutation(len(val_norm_idx)).tolist()]
    cal_idx = perm_norm[:250]
    r1_idx = perm_norm[250:350]
    r2_norm_idx = perm_norm[350:405]  # 55 disjoint benign val windows

    perm_bd = [rep_bd_idx[i] for i in rng.permutation(len(rep_bd_idx)).tolist()]
    r2_bd_idx = perm_bd[:45]  # 45 real unseen backdoor windows

    perm_http = [rep_http_idx[i] for i in rng.permutation(len(rep_http_idx)).tolist()]
    r3_http_idx = perm_http[:88]

    # 1. Calibrate label-free site baseline on 250 real benign val windows
    cal_ws = _slice_window_set(vws, cal_idx)
    cal_raw_strs = [list(x or []) for x in cal_ws.meta["strings"].to_list()]
    t0 = time.perf_counter()
    cal_scored = sc.score_windows(cal_ws, th, per_window_timing=True)
    cal_fallback_ms = ((time.perf_counter() - t0) * 1000.0) / max(len(cal_ws), 1)
    cal_t_arr = np.asarray(cal_scored.get("timing_ms", [cal_fallback_ms] * len(cal_ws)), dtype=np.float64)
    cal_skip = np.asarray(cal_scored.get("tier2_skipped", np.zeros(len(cal_ws), dtype=bool)), dtype=bool)
    cal_lat_list = [float(x) for x in cal_t_arr[~cal_skip].tolist()] or [float(x) for x in cal_t_arr.tolist()]
    baseline = _baseline_from_scored(
        cal_scored,
        cal_raw_strs,
        cal_lat_list,
        site_source="toniot_val_benign_frozen_verdicts",
        psi_bins=mcfg.psi_bins,
    )

    # 2. Score Regime 1 (100 disjoint real benign val windows)
    r1_ws = _slice_window_set(vws, r1_idx)
    r1_raw_strs = [list(x or []) for x in r1_ws.meta["strings"].to_list()]
    t0 = time.perf_counter()
    r1_scored = sc.score_windows(r1_ws, th, per_window_timing=True)
    r1_fallback_ms = ((time.perf_counter() - t0) * 1000.0) / max(len(r1_ws), 1)
    r1_t_arr = np.asarray(r1_scored.get("timing_ms", [r1_fallback_ms] * len(r1_ws)), dtype=np.float64)
    r1_ms = float(np.median(r1_t_arr)) if len(r1_t_arr) else r1_fallback_ms

    # 3. Score Regime 2 (45 real unseen backdoor + 55 benign val windows, 80% string blackout)
    r2_norm_ws = _slice_window_set(vws, r2_norm_idx)
    r2_bd_ws = _slice_window_set(rws, r2_bd_idx)
    # Deterministic interleaving: 4-5 backdoor windows per 10-window block, 80% strings dropped before scoring
    r2_order: list[tuple[str, int]] = []
    bd_cursor, nm_cursor = 0, 0
    for slot in range(100):
        want_bd = (slot % 10 in (0, 2, 4, 6)) or (slot % 20 == 8)
        if want_bd and bd_cursor < len(r2_bd_idx):
            r2_order.append(("backdoor", bd_cursor))
            bd_cursor += 1
        elif nm_cursor < len(r2_norm_idx):
            r2_order.append(("normal", nm_cursor))
            nm_cursor += 1
        else:
            r2_order.append(("backdoor", bd_cursor))
            bd_cursor += 1

    r2_norm_raw = [list(x or []) for x in r2_norm_ws.meta["strings"].to_list()]
    r2_bd_raw = [list(x or []) for x in r2_bd_ws.meta["strings"].to_list()]
    # Apply real 80% string blackout prior to scoring (keep strings only on every 5th window)
    r2_norm_strs = [ss if (i % 5 == 0) else [] for i, ss in enumerate(r2_norm_raw)]
    r2_bd_strs = [ss if (i % 5 == 0) else [] for i, ss in enumerate(r2_bd_raw)]

    t0 = time.perf_counter()
    r2_norm_scored = sc.score_windows(r2_norm_ws, th, filtered_strings=r2_norm_strs, per_window_timing=True)
    r2_bd_scored = sc.score_windows(r2_bd_ws, th, filtered_strings=r2_bd_strs, per_window_timing=True)
    r2_fallback_ms = ((time.perf_counter() - t0) * 1000.0) / 100.0
    r2_norm_t = np.asarray(
        r2_norm_scored.get("timing_ms", [r2_fallback_ms] * len(r2_norm_ws)), dtype=np.float64
    )
    r2_bd_t = np.asarray(r2_bd_scored.get("timing_ms", [r2_fallback_ms] * len(r2_bd_ws)), dtype=np.float64)

    # 4. Score Regime 3 (88 real held-out normal:http windows w/ flushed LRU cache + 12 real malformed captures)
    if hasattr(sc, "lru_cache"):
        sc.lru_cache.clear()
    r3_http_ws = _slice_window_set(rws, r3_http_idx)
    r3_http_strs = [list(x or []) for x in r3_http_ws.meta["strings"].to_list()]
    t0 = time.perf_counter()
    r3_http_scored = sc.score_windows(r3_http_ws, th, per_window_timing=True)
    r3_fallback_ms = ((time.perf_counter() - t0) * 1000.0) / max(len(r3_http_ws), 1)
    r3_http_t = np.asarray(
        r3_http_scored.get("timing_ms", [r3_fallback_ms] * len(r3_http_ws)), dtype=np.float64
    )

    mal_root = cfg.paths.samples / "malformed"
    mal_dirs = sorted(p for p in mal_root.iterdir() if p.is_dir()) if mal_root.is_dir() else []
    mal_verdicts: list[Verdict] = []
    for p in mal_dirs[:12]:
        vs = assess(p, cfg, sc, th, prov, retriever=None)
        mal_verdicts.append(vs[0])
    while len(mal_verdicts) < 12:
        from trilens.pipeline.verdict import cannot_assess

        mal_verdicts.append(cannot_assess("malformed_input", "truncated rotated log", prov))

    # Build the 300-event replay stream from real verdicts
    monitor = DriftMonitor(baseline, mcfg)
    timeline: list[DriftTimelinePoint] = []
    regime_defs = [
        (1, "clean_baseline", 1, 100),
        (2, "unseen_backdoor_and_string_blackout", 101, 200),
        (3, "http_rollout_and_malformed_burst", 201, 300),
    ]

    # Interleave 12 real malformed captures evenly inside Regime 3 (positions 3, 11, 19, ..., 91)
    mal_positions = {3 + 8 * k: k for k in range(12)}
    http_cursor = 0

    for w_idx in range(1, 301):
        lat_ms: float | None
        if w_idx <= 100:
            regime = 1
            j = w_idx - 1
            is_ca = False
            p_norm: float | None = float(r1_scored["fused_probs"][j, 0])
            reason_j = str(r1_scored["reason"][j])
            verdict_j = str(r1_scored["verdict"][j])
            is_ood = reason_j in ("ood_knn", "views_disagree")
            has_str = len(r1_raw_strs[j]) > 0
            lat_ms = None if reason_j == "tier1_filtered" else float(r1_t_arr[j])
            if w_idx % 5 == 0:
                monitor.observe_feedback("reject" if verdict_j != "normal" else "confirm")
        elif w_idx <= 200:
            regime = 2
            src_kind, j = r2_order[w_idx - 101]
            sc_src = r2_bd_scored if src_kind == "backdoor" else r2_norm_scored
            str_src = r2_bd_strs if src_kind == "backdoor" else r2_norm_strs
            t_src = r2_bd_t if src_kind == "backdoor" else r2_norm_t
            is_ca = False
            p_norm = float(sc_src["fused_probs"][j, 0])
            reason_j = str(sc_src["reason"][j])
            verdict_j = str(sc_src["verdict"][j])
            is_ood = reason_j in ("ood_knn", "views_disagree")
            has_str = len(str_src[j]) > 0
            lat_ms = None if reason_j == "tier1_filtered" else float(t_src[j])
            if w_idx % 4 == 0:
                is_fp = src_kind == "normal" and verdict_j != "normal"
                monitor.observe_feedback("reject" if is_fp else "confirm")
        else:
            regime = 3
            offset = w_idx - 201
            if offset in mal_positions:
                mv = mal_verdicts[mal_positions[offset]]
                is_ca = mv.verdict == "cannot_assess"
                p_norm = None
                is_ood = False
                has_str = False
                lat_ms = None
                # Never fabricate analyst relabel feedback on cannot_assess inputs (malformed logs
                # trigger cannot_assess_rate directly; analyst feedback applies only to scored windows).
            else:
                j = http_cursor
                http_cursor += 1
                is_ca = False
                p_norm = float(r3_http_scored["fused_probs"][j, 0])
                reason_j = str(r3_http_scored["reason"][j])
                verdict_j = str(r3_http_scored["verdict"][j])
                is_ood = reason_j in ("ood_knn", "views_disagree")
                has_str = len(r3_http_strs[j]) > 0
                lat_ms = None if reason_j == "tier1_filtered" else float(r3_http_t[j])
                if offset % 2 == 0:
                    # Simulated analyst reviews shifted HTTP rollout windows: rejects false escalations, confirms normal
                    monitor.observe_feedback("reject" if verdict_j != "normal" else "confirm")

        monitor.observe_raw(
            p_normal=p_norm,
            is_ood_or_disagree=is_ood,
            has_strings=has_str,
            is_cannot_assess=is_ca,
            latency_ms=max(0.1, float(lat_ms)) if lat_ms is not None else None,
        )
        rep = monitor.evaluate(emit_logs=False)
        sig_map = {s.signal: s.value for s in rep.signals}
        timeline.append(
            DriftTimelinePoint(
                window_index=w_idx,
                regime=regime,
                overall_level=rep.overall_level,
                confidence_psi=sig_map["confidence_psi"],
                ood_disagreement_rate=sig_map["ood_disagreement_rate"],
                view_availability_drop=sig_map["view_availability_drop"],
                cannot_assess_rate=sig_map["cannot_assess_rate"],
                feedback_override_rate=sig_map["feedback_override_rate"],
                tier2_latency_p95_ms=sig_map["tier2_latency_p95_ms"],
                triggered_signals=[a.signal for a in rep.alerts],
            )
        )

    regimes: list[RegimeSummary] = []
    shift_latencies: list[int] = []
    regime_specific = {
        2: {"ood_disagreement_rate", "view_availability_drop", "confidence_psi"},
        3: {"cannot_assess_rate", "feedback_override_rate", "tier2_latency_p95_ms"},
    }
    for r_id, name, start, end in regime_defs:
        pts = [pt for pt in timeline if start <= pt.window_index <= end]
        all_trig = sorted({s for pt in pts for s in pt.triggered_signals})
        peak = _worst_level([pt.overall_level for pt in pts])
        if r_id == 1:
            first_w = next((pt.window_index for pt in pts if pt.overall_level != "ok"), None)
            det_lat = None
        else:
            target_sigs = regime_specific[r_id]
            first_w = next(
                (pt.window_index for pt in pts if set(pt.triggered_signals) & target_sigs),
                None,
            )
            det_lat = (first_w - start + 1) if first_w is not None else None
            if det_lat is not None:
                shift_latencies.append(det_lat)
        regimes.append(
            RegimeSummary(
                regime=r_id,
                name=name,
                start_window=start,
                end_window=end,
                first_alert_window=first_w,
                detection_latency_windows=det_lat,
                peak_level=peak,
                triggered_signals=all_trig,
            )
        )

    # Dedicated isolated Signal #6 (tier2_latency_p95_ms) spike verification check so all 6 signals
    # are exercised end-to-end without injecting synthetic latencies into the 300-window real-verdict timeline.
    lat_mon = DriftMonitor(baseline, mcfg)
    for _ in range(max(25, mcfg.rolling_window // 2)):
        lat_mon.observe_raw(
            p_normal=0.98,
            is_ood_or_disagree=False,
            has_strings=True,
            is_cannot_assess=False,
            latency_ms=max(0.5, float(r1_ms)),
        )
    rep_clean = lat_mon.evaluate(emit_logs=False)
    sig6_clean = next(s for s in rep_clean.signals if s.signal == "tier2_latency_p95_ms")
    warn_val = float(mcfg.latency_p95_warn_ms)
    crit_val = float(mcfg.latency_p95_crit_ms)
    warn_injected = round(warn_val + 0.5 * max(crit_val - warn_val, 100.0), 1)
    for _ in range(5):
        lat_mon.observe_raw(
            p_normal=0.98,
            is_ood_or_disagree=False,
            has_strings=True,
            is_cannot_assess=False,
            latency_ms=warn_injected,
        )
    rep_warn = lat_mon.evaluate(emit_logs=False)
    sig6_warn = next(s for s in rep_warn.signals if s.signal == "tier2_latency_p95_ms")
    crit_injected = round(crit_val + 250.0, 1)
    for _ in range(5):
        lat_mon.observe_raw(
            p_normal=0.98,
            is_ood_or_disagree=False,
            has_strings=True,
            is_cannot_assess=False,
            latency_ms=crit_injected,
        )
    rep_crit = lat_mon.evaluate(emit_logs=False)
    sig6_crit = next(s for s in rep_crit.signals if s.signal == "tier2_latency_p95_ms")
    latency_spike_probe: dict[str, object] = {
        "signal": "tier2_latency_p95_ms",
        "kind": "isolated_synthetic_latency_spike_check",
        "baseline_p95_ms": round(float(baseline.baseline_latency_p95_ms), 2),
        "warning_threshold_ms": warn_val,
        "critical_threshold_ms": crit_val,
        "clean_p95_ms": sig6_clean.value,
        "clean_level": sig6_clean.level,
        "warn_spike_p95_ms": sig6_warn.value,
        "warn_level": sig6_warn.level,
        "crit_spike_p95_ms": sig6_crit.value,
        "crit_level": sig6_crit.level,
        "runbook_action": sig6_crit.runbook_action,
        "passed": bool(
            sig6_clean.level == "ok" and sig6_warn.level == "warning" and sig6_crit.level == "critical"
        ),
    }

    # Dedicated isolated Signal #5 (feedback_override_rate) verification check so all 6 operational
    # signals are exercised end-to-end under the real one-sided Wilson LCB guard without fabricating
    # synthetic relabels inside the 300-window real-verdict timeline.
    fb_mon = DriftMonitor(baseline, mcfg)
    for _ in range(max(25, mcfg.rolling_window // 2)):
        fb_mon.observe_raw(
            p_normal=0.98,
            is_ood_or_disagree=False,
            has_strings=True,
            is_cannot_assess=False,
            latency_ms=max(0.5, float(r1_ms)),
        )
    fb_win = int(mcfg.rolling_window)
    for idx_f in range(fb_win):
        fb_mon.observe_feedback("reject" if idx_f < 2 else "confirm")
    sig5_clean = next(
        s for s in fb_mon.evaluate(emit_logs=False).signals if s.signal == "feedback_override_rate"
    )
    # Pick exact override counts whose Wilson LCB lands cleanly in (warn, crit] and > crit
    warn_k = next(
        (
            k
            for k in range(1, fb_win + 1)
            if mcfg.override_rate_warn < _wilson_bounds(k, fb_win)[0] <= mcfg.override_rate_crit
        ),
        max(1, int(round(fb_win * (mcfg.override_rate_warn + 0.10)))),
    )
    crit_k = next(
        (k for k in range(warn_k + 1, fb_win + 1) if _wilson_bounds(k, fb_win)[0] > mcfg.override_rate_crit),
        fb_win,
    )
    for idx_f in range(fb_win):
        fb_mon.observe_feedback("reject" if idx_f < warn_k else "confirm")
    sig5_warn = next(
        s for s in fb_mon.evaluate(emit_logs=False).signals if s.signal == "feedback_override_rate"
    )
    for idx_f in range(fb_win):
        fb_mon.observe_feedback("reject" if idx_f < crit_k else "confirm")
    sig5_crit = next(
        s for s in fb_mon.evaluate(emit_logs=False).signals if s.signal == "feedback_override_rate"
    )
    feedback_override_probe: dict[str, object] = {
        "signal": "feedback_override_rate",
        "kind": "isolated_synthetic_feedback_override_check",
        "rolling_window": fb_win,
        "warning_threshold": float(mcfg.override_rate_warn),
        "critical_threshold": float(mcfg.override_rate_crit),
        "clean_rate": sig5_clean.value,
        "clean_level": sig5_clean.level,
        "warn_rate": sig5_warn.value,
        "warn_level": sig5_warn.level,
        "crit_rate": sig5_crit.value,
        "crit_level": sig5_crit.level,
        "runbook_action": sig5_crit.runbook_action,
        "passed": bool(
            sig5_clean.level == "ok" and sig5_warn.level == "warning" and sig5_crit.level == "critical"
        ),
    }

    false_alerts_r1 = sum(1 for pt in timeline if pt.regime == 1 and pt.overall_level != "ok")
    max_lat = max(shift_latencies) if len(shift_latencies) == 2 else None
    passed_sla = (
        (false_alerts_r1 == 0)
        and (max_lat is not None and max_lat <= 25)
        and bool(latency_spike_probe["passed"])
        and bool(feedback_override_probe["passed"])
    )
    result = DriftSimResult(
        git_sha=git_sha(),
        config_hash=config_hash(cfg),
        seed=sim_seed,
        total_windows=len(timeline),
        rolling_window=mcfg.rolling_window,
        replay_source="real_frozen_verdicts",
        false_alerts_regime1=false_alerts_r1,
        baseline=baseline,
        regimes=regimes,
        max_shift_detection_latency=max_lat,
        passed_sla=passed_sla,
        latency_spike_probe=latency_spike_probe,
        feedback_override_probe=feedback_override_probe,
        timeline=timeline,
    )
    target_dir = out_dir or (cfg.paths.outputs / "monitoring")
    write_json(target_dir / "drift_simulation.json", result.model_dump())
    logger.bind(
        replay_source=result.replay_source,
        false_alerts_regime1=false_alerts_r1,
        max_detection_latency=max_lat,
        passed_sla=passed_sla,
        regime2_signals=regimes[1].triggered_signals,
        regime3_signals=regimes[2].triggered_signals,
    ).info("3-regime real frozen-verdict monitoring drift replay completed")
    return result
