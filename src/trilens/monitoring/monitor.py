"""Operational 6-signal monitoring layer, label-free site calibration, and Maintainer Runbook alerts.

Tracks:
1. Confidence Shift (10-bin PSI on P_fused(normal))
2. OOD / Disagreement Surge (rolling 50-window ood_knn + views_disagree rate)
3. View Availability Drop (rolling drop in views.strings == True relative to site baseline)
4. Input Quality / Malformed Rate (rolling cannot_assess rate)
5. Feedback Override Rate (rolling last-50-reviews reject + relabel rate)
6. Latency SLA (rolling Tier-2 p95 latency in milliseconds)
"""

from collections import deque
from datetime import UTC, datetime
from itertools import pairwise
from pathlib import Path
from typing import Literal, Self

import numpy as np
from loguru import logger
from pydantic import Field, model_validator

from trilens.pipeline.verdict import Verdict
from trilens.utils.config import Config, MonitoringConfig, StrictModel
from trilens.utils.provenance import write_json

AlertLevel = Literal["ok", "warning", "critical"]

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
    "cannot_assess_rate": (
        "Inspect Zeek schema drift or truncated log rotation in logs/predict.log."
    ),
    "feedback_override_rate": (
        "Audit failing family/domain in outputs/feedback/feedback.jsonl; add hard-negative or dev-traced "
        "Tier-0 rule; schedule bounded retrain."
    ),
    "tier2_latency_p95_ms": (
        "Check LRU string cache hit rate and flood volume; switch to compact MiniLM or INT8 text model."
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
    overall_level: AlertLevel
    signals: list[SignalStatus]
    alerts: list[SignalStatus]
    baseline_utc: str


class DriftTimelinePoint(StrictModel):
    """Per-window snapshot inside the 3-regime drift simulation."""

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

    seed: int
    total_windows: int = Field(ge=1)
    rolling_window: int = Field(ge=5)
    baseline: SiteBaseline
    regimes: list[RegimeSummary]
    max_shift_detection_latency: int | None
    passed_sla: bool
    timeline: list[DriftTimelinePoint]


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


def compute_psi(expected_hist: np.ndarray, actual_values: np.ndarray, bin_edges: np.ndarray, eps: float = 1e-2) -> float:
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
) -> SiteBaseline:
    """Build and write a label-free :class:`SiteBaseline` from a batch of benign site verdicts."""
    if not verdicts:
        raise ValueError("cannot calibrate site baseline from zero verdicts")
    scored = [v for v in verdicts if v.verdict != "cannot_assess"]
    if not scored:
        raise ValueError("cannot calibrate site baseline: 0 assessable windows (all verdicts were cannot_assess)")
    edges = np.linspace(0.0, 1.0, psi_bins + 1)
    p_norms = np.array([p for v in scored if (p := _extract_p_normal(v)) is not None], dtype=np.float64)
    if len(p_norms) == 0:
        raise ValueError("cannot calibrate site baseline: 0 windows carried calibrated P(normal) evidence")
    hist = _normalised_hist(p_norms, edges)
    n_total = len(verdicts)
    n_scored = len(scored)
    str_rate = sum(1 for v in scored if v.views is not None and v.views.strings) / n_scored
    ood_rate = sum(
        1 for v in scored if any(r in ("ood_knn", "views_disagree") for r in v.reasons)
    ) / n_scored
    ca_rate = sum(1 for v in verdicts if v.verdict == "cannot_assess") / n_total
    lat_p95 = float(np.percentile(latencies_ms, 95)) if latencies_ms else 0.0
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
    )
    write_json(out_path, baseline.model_dump())
    logger.bind(
        site=site_source,
        n_windows=n_total,
        string_rate=baseline.baseline_string_rate,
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
        """Record one emitted verdict (and optional Tier-2 latency in ms) into rolling buffers."""
        self._total_windows += 1
        is_ca = verdict.verdict == "cannot_assess"
        self._ca_flags.append(is_ca)
        if not is_ca:
            p_norm = _extract_p_normal(verdict)
            if p_norm is not None:
                self._p_normals.append(p_norm)
            self._ood_flags.append(any(r in ("ood_knn", "views_disagree") for r in verdict.reasons))
            self._string_flags.append(bool(verdict.views is not None and verdict.views.strings))
            if latency_ms is not None and (verdict.evidence is None or verdict.evidence.tier_reached == 2):
                self._latencies.append(float(latency_ms))

    def observe_raw(
        self,
        *,
        p_normal: float | None,
        is_ood_or_disagree: bool,
        has_strings: bool,
        is_cannot_assess: bool,
        latency_ms: float | None = None,
    ) -> None:
        """Lightweight direct observation hook used by streaming benchmarks and drift simulations."""
        self._total_windows += 1
        self._ca_flags.append(is_cannot_assess)
        if not is_cannot_assess:
            if p_normal is not None:
                self._p_normals.append(float(p_normal))
            self._ood_flags.append(bool(is_ood_or_disagree))
            self._string_flags.append(bool(has_strings))
            if latency_ms is not None:
                self._latencies.append(float(latency_ms))

    def observe_feedback(self, action: str) -> None:
        """Record one analyst review action (``confirm``, ``reject``, or ``relabel``)."""
        self._total_feedback += 1
        self._overrides.append(action in ("reject", "relabel"))

    def evaluate(self, emit_logs: bool = True) -> MonitoringReport:
        """Compute all 6 monitoring signals, classify ok/warning/critical, and log any active alerts."""
        c = self.cfg
        edges = np.asarray(self.baseline.psi_bin_edges, dtype=np.float64)
        exp_hist = np.asarray(self.baseline.p_normal_hist, dtype=np.float64)
        min_win = min(20, max(5, c.rolling_window // 2))
        min_fb = 10

        psi_ready = len(self._p_normals) >= min_win
        scored_ready = len(self._ood_flags) >= min_win
        ca_ready = len(self._ca_flags) >= min_win
        fb_ready = len(self._overrides) >= min_fb
        lat_ready = len(self._latencies) >= min_win

        psi_val = compute_psi(exp_hist, np.asarray(list(self._p_normals), dtype=np.float64), edges) if psi_ready else 0.0
        ood_rate = float(np.mean(self._ood_flags)) if scored_ready else 0.0
        str_rate = float(np.mean(self._string_flags)) if scored_ready else self.baseline.baseline_string_rate
        view_drop = max(0.0, self.baseline.baseline_string_rate - str_rate) if scored_ready else 0.0
        ca_rate = float(np.mean(self._ca_flags)) if ca_ready else 0.0
        override_rate = float(np.mean(self._overrides)) if fb_ready else 0.0
        lat_p95 = float(np.percentile(list(self._latencies), 95)) if lat_ready else 0.0

        raw_specs = [
            ("confidence_psi", round(psi_val, 4), c.psi_warn, c.psi_crit, psi_ready),
            ("ood_disagreement_rate", round(ood_rate, 4), c.ood_rate_warn, c.ood_rate_crit, scored_ready),
            ("view_availability_drop", round(view_drop, 4), c.view_drop_warn, c.view_drop_crit, scored_ready),
            ("cannot_assess_rate", round(ca_rate, 4), c.cannot_assess_warn, c.cannot_assess_crit, ca_ready),
            ("feedback_override_rate", round(override_rate, 4), c.override_rate_warn, c.override_rate_crit, fb_ready),
            ("tier2_latency_p95_ms", round(lat_p95, 2), c.latency_p95_warn_ms, c.latency_p95_crit_ms, lat_ready),
        ]
        signals = [
            SignalStatus(
                signal=name,
                value=val,
                warning_threshold=warn,
                critical_threshold=crit,
                level=_classify(val, warn, crit) if ready else "ok",
                runbook_action=RUNBOOK_ACTIONS[name],
            )
            for name, val, warn, crit, ready in raw_specs
        ]
        alerts = [s for s in signals if s.level != "ok"]
        overall = _worst_level([s.level for s in signals])
        if emit_logs and alerts:
            for a in alerts:
                bound = logger.bind(signal=a.signal, value=a.value, level=a.level, action=a.runbook_action)
                if a.level == "critical":
                    bound.error("monitoring alert triggered")
                else:
                    bound.warning("monitoring alert triggered")
        return MonitoringReport(
            evaluated_utc=datetime.now(UTC).isoformat(timespec="seconds"),
            window_count=self._total_windows,
            rolling_window_count=len(self._ca_flags),
            feedback_count=self._total_feedback,
            overall_level=overall,
            signals=signals,
            alerts=alerts,
            baseline_utc=self.baseline.calibrated_utc,
        )


def run_drift_simulation(cfg: Config, out_dir: Path | None = None, seed: int | None = None) -> DriftSimResult:
    """Demonstrate the 6-signal monitor on a deterministic 3-regime 300-window shift stream.

    - Regime 1 (Windows 1-100): Clean site baseline traffic (zero false critical alerts).
    - Regime 2 (Windows 101-200): Unseen ``backdoor`` campaign + 70% string sensor blackout.
    - Regime 3 (Windows 201-300): ``normal:http`` CDN rollout + malformed Zeek log rotation burst + overrides.
    """
    sim_seed = cfg.seed if seed is None else seed
    rng = np.random.default_rng(sim_seed)
    mcfg = cfg.monitoring
    edges = np.linspace(0.0, 1.0, mcfg.psi_bins + 1)

    # Calibrate reference baseline on 200 clean site warm-up windows
    ref_p = rng.beta(18.0, 1.2, size=200)
    ref_hist = _normalised_hist(ref_p, edges)
    baseline = SiteBaseline(
        site_source="simulated_clean_site_warmup",
        calibrated_utc=datetime.now(UTC).isoformat(timespec="seconds"),
        n_windows=200,
        psi_bin_edges=[round(float(x), 6) for x in edges.tolist()],
        p_normal_hist=[round(float(x), 6) for x in ref_hist.tolist()],
        baseline_string_rate=0.65,
        baseline_ood_disagree_rate=0.01,
        baseline_cannot_assess_rate=0.0,
        baseline_latency_p95_ms=420.0,
    )
    monitor = DriftMonitor(baseline, mcfg)
    timeline: list[DriftTimelinePoint] = []

    regime_defs = [
        (1, "clean_baseline", 1, 100),
        (2, "unseen_backdoor_and_string_blackout", 101, 200),
        (3, "cdn_rollout_and_malformed_burst", 201, 300),
    ]
    for w_idx in range(1, 301):
        if w_idx <= 100:
            regime = 1
            is_ca = False
            p_norm = float(rng.beta(18.0, 1.2))
            is_ood = bool(rng.random() < 0.01)
            has_str = bool(rng.random() < 0.65)
            lat_ms = float(rng.normal(320.0, 60.0))
            if w_idx % 5 == 0:
                monitor.observe_feedback("reject" if rng.random() < 0.04 else "confirm")
        elif w_idx <= 200:
            regime = 2
            is_ca = False
            is_backdoor = bool(rng.random() < 0.35)
            p_norm = float(rng.beta(2.2, 7.5)) if is_backdoor else float(rng.beta(16.0, 1.5))
            is_ood = is_backdoor or bool(rng.random() < 0.04)
            # 70% string sensor blackout: 0.65 * 0.30 = 0.195
            has_str = bool(rng.random() < 0.195)
            lat_ms = float(rng.normal(410.0, 90.0))
            if w_idx % 4 == 0:
                monitor.observe_feedback("confirm")
        else:
            regime = 3
            is_ca = bool(rng.random() < 0.14)
            p_norm = float(rng.beta(4.0, 3.0))  # shifted confidence under uncalibrated CDN rollout
            is_ood = bool(rng.random() < 0.10)
            has_str = bool(rng.random() < 0.72)
            lat_ms = float(rng.normal(1480.0, 320.0))  # cold cache misses push p95 above 1800ms
            if w_idx % 2 == 0:
                monitor.observe_feedback("relabel" if rng.random() < 0.28 else "confirm")

        monitor.observe_raw(
            p_normal=None if is_ca else p_norm,
            is_ood_or_disagree=is_ood,
            has_strings=has_str,
            is_cannot_assess=is_ca,
            latency_ms=max(20.0, lat_ms),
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
    # Expected shift-defining signals for Regime 2 vs Regime 3 (so Regime 3 latency reflects NEW Regime-3 alerts)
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

    max_lat = max(shift_latencies) if len(shift_latencies) == 2 else None
    passed_sla = max_lat is not None and max_lat <= 25
    result = DriftSimResult(
        seed=sim_seed,
        total_windows=len(timeline),
        rolling_window=mcfg.rolling_window,
        baseline=baseline,
        regimes=regimes,
        max_shift_detection_latency=max_lat,
        passed_sla=passed_sla,
        timeline=timeline,
    )
    target_dir = out_dir or (cfg.paths.outputs / "monitoring")
    write_json(target_dir / "drift_simulation.json", result.model_dump())
    logger.bind(
        max_detection_latency=max_lat,
        passed_sla=passed_sla,
        regime2_signals=regimes[1].triggered_signals,
        regime3_signals=regimes[2].triggered_signals,
    ).info("3-regime monitoring drift simulation completed")
    return result
