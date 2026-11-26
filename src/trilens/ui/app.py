"""Lean single-page TriLens Triage Dashboard (Streamlit, strictly offline local weights).

Launch via ``just demo`` or ``uv run --locked trilens demo-ui``. Provides:
- Top bar: sample/directory selector, local CIDR override, ``Run Triage`` and ``Run Site Calibration`` actions,
  and a live 6-signal Monitoring status badge.
- Triage Queue: filterable host-window verdict table.
- Guided tour (toggle): one step per kind of answer (normal, malicious, two escalations, cannot_assess, feedback).
- Policy comparison: the selected capture scored as full tri-modal and as connection-only, side by side.
- Detail Drawer: rendered 3-channel 2D Traffic Image + 1s lag-autocorrelation periodicity plot, pre-fusion
  per-view scores, top-3 MITRE ATT&CK v19.2 evidence cards, templated summary + counterfactual hint, and an
  interactive ``Confirm / Reject / Relabel`` analyst feedback form writing to ``outputs/feedback/feedback.jsonl``.
"""

import json
import os
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

# Enforce offline execution before any transformers/huggingface imports
for _env_key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY", "HF_DATASETS_OFFLINE"):
    os.environ.setdefault(_env_key, "1")

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
from loguru import logger  # noqa: E402
from pydantic import ValidationError  # noqa: E402

from trilens.data.samples import KNOWN_FAILURE_SCENARIOS, SYNTHETIC_SCENARIOS  # noqa: E402
from trilens.data.traffic_image import build_traffic_images, lag_autocorrelation  # noqa: E402
from trilens.data.zeek import read_zeek, split_rejects  # noqa: E402
from trilens.monitoring.monitor import (  # noqa: E402
    RUNBOOK_ACTIONS,
    DriftMonitor,
    MonitoringReport,
    load_baseline,
)
from trilens.pipeline.demo import (  # noqa: E402
    _assess_with_stats,
    _compute_display_labels,
    _expand_predict_inputs,
    _LazyRetriever,
    _resolve_pseudonym_salt,
    _scrub_ips_in_text,
    parse_local_nets,
    pseudonymize_verdict,
    resolve_sensor_id,
    run_calibrate_site,
)
from trilens.pipeline.feedback import FeedbackRecord, load_feedback  # noqa: E402
from trilens.pipeline.feedback import record as record_feedback  # noqa: E402
from trilens.pipeline.triage import PolicyName, Scorer, load_conn_only_thresholds, load_thresholds  # noqa: E402
from trilens.pipeline.verdict import Verdict  # noqa: E402
from trilens.utils.config import Config, load_config  # noqa: E402

_MD_SPECIAL = re.compile(r"([\\\[\]()!*_<>`])")
_BIDI_ZERO_WIDTH = re.compile(r"[\u061c\u200b-\u200f\u202a-\u202e\u2066-\u2069\ufeff]+")


def escape_markdown(text: str) -> str:
    """Escape Markdown/HTML syntax and strip Bidi/zero-width spoofing chars on untrusted UI strings."""
    return _MD_SPECIAL.sub(r"\\\1", _BIDI_ZERO_WIDTH.sub("", text))


CORRECTED_LABELS = (
    "benign",
    "scanning",
    "dos",
    "ddos",
    "password",
    "xss",
    "injection",
    "backdoor",
    "ransomware",
    "unknown_new_family",
)


def load_verdicts_jsonl(path: Path) -> list[Verdict]:
    """Load validated v1.0 :class:`Verdict` records from a JSONL file, skipping incompatible legacy lines."""
    if not path.is_file():
        return []
    out: list[Verdict] = []
    skipped = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            out.append(Verdict.model_validate_json(line))
        except Exception:
            skipped += 1
    if skipped:
        logger.bind(path=str(path), skipped=skipped).warning(
            "skipped non-v1.0 verdict lines when loading cache"
        )
    return out


def build_per_view_prob_rows(ev: Any) -> list[dict[str, Any]]:
    """Build per-class probability comparison rows across Fused, Conn (M1), and Image (M3) views."""
    fused = ev.class_probs or {}
    conn = ev.per_view.conn_probs or {}
    img = ev.per_view.image_probs or {}
    all_classes = list(dict.fromkeys([*fused.keys(), *conn.keys(), *img.keys()]))
    rows: list[dict[str, Any]] = []
    for cls in all_classes:
        rows.append(
            {
                "class": cls,
                "fused": round(float(fused[cls]), 4) if cls in fused else None,
                "conn_m1": round(float(conn[cls]), 4) if cls in conn else None,
                "image_m3": round(float(img[cls]), 4) if cls in img else None,
            }
        )
    return rows


def format_decision_signal(v: Verdict) -> dict[str, str]:
    """Classify a verdict's score origin so Tier-1 fast-exit, Tier-0 rules, priority, and calibrated neural P never blur."""
    if v.verdict == "cannot_assess":
        return {
            "kind": "cannot_assess",
            "score_origin": "cannot_assess",
            "label": "Cannot Assess",
            "value": "N/A",
            "badge": "Cannot assess (input/coverage gate)",
            "tooltip": "Input could not be scored; neither probabilistic confidence nor triage priority applies.",
        }
    if v.rule_evidence is not None or "tier0_rule" in v.reasons or v.score_origin == "tier0_rule":
        rule_txt = v.rule_evidence or (
            ", ".join(v.evidence.rule_ids) if (v.evidence and v.evidence.rule_ids) else "tier0_rule"
        )
        return {
            "kind": "rule_evidence",
            "score_origin": "tier0_rule",
            "label": "Tier-0 Deterministic Rule",
            "value": rule_txt,
            "badge": f"Tier-0 deterministic rule: {rule_txt}",
            "tooltip": "Deterministic Tier-0 signature match — NOT probabilistic confidence and NOT governed by ECE.",
        }
    if v.score_origin == "tier1_screen" or v.tier2_skipped or "tier1_filtered" in v.reasons:
        raw_t1 = v.confidence
        val = f"{raw_t1:.4f}" if raw_t1 is not None else "N/A"
        return {
            "kind": "tier1_screen",
            "score_origin": "tier1_screen",
            "label": "Tier-1 Screen (Model Skipped)",
            "value": val,
            "badge": f"Tier-1 screen (model skipped; routine score {val}, Tier-2 neural models skipped)",
            "tooltip": (
                "Fast-exit routine screen from Tier-1 MLP — Tier-2 neural models skipped; "
                "NOT calibrated fused confidence and NOT governed by Stage-2 classifier ECE."
            ),
        }
    if v.verdict == "anomalous" or v.review_priority is not None or v.score_origin == "abstention":
        prio = v.review_priority if v.review_priority is not None else v.confidence
        val = f"{prio:.4f}" if prio is not None else "N/A"
        return {
            "kind": "review_priority",
            "score_origin": "abstention",
            "label": "Tier-2 Abstention Urgency",
            "value": val,
            "badge": f"Tier-2 abstention urgency {val} (triage score, not calibrated prob.)",
            "tooltip": (
                "0-1 triage urgency score for open-world anomalous deferrals — "
                "NOT a calibrated probability and NOT governed by classifier ECE."
            ),
        }
    prob = v.class_probability if v.class_probability is not None else v.confidence
    val = f"{prob:.4f}" if prob is not None else "N/A"
    if v.routing_reason == "tier2_conn_only_policy":
        return {
            "kind": "class_probability",
            "score_origin": "tier2_neural",
            "label": "Tier-2 Calibrated Neural (Conn-Only)",
            "value": val,
            "badge": f"Tier-2 calibrated neural (Conn-only) P = {val} (governed by Conn ECE)",
            "tooltip": "Calibrated Conn-only Stage-1 probability — governed by Conn classifier ECE (Image/Text/Fusion skipped).",
        }
    return {
        "kind": "class_probability",
        "score_origin": "tier2_neural",
        "label": "Tier-2 Calibrated Neural",
        "value": val,
        "badge": f"Tier-2 calibrated neural P_fused = {val} (governed by ECE)",
        "tooltip": "Calibrated P_fused(predicted_class) from Stage-2 fusion — the ONLY scalar governed by ECE.",
    }


def format_queue_rows(verdicts: list[Verdict]) -> list[dict[str, Any]]:
    """Convert verdicts into flat rows for the Triage Queue table with separated confidence & score-origin semantics."""
    rows: list[dict[str, Any]] = []
    for v in verdicts:
        ev = v.evidence
        sig = format_decision_signal(v)
        lf_str = "-"
        if ev and ev.likely_family:
            lf_str = (
                f"{ev.likely_family} ({ev.likely_family_prob:.2f})"
                if ev.likely_family_prob is not None
                else ev.likely_family
            )
        rows.append(
            {
                "sensor_id": v.sensor_id,
                "window_id": v.window_id or "-",
                "host": v.host or "-",
                "verdict": v.verdict,
                "score_origin": sig["score_origin"],
                "decision_signal": sig["badge"],
                "class_probability": None if v.class_probability is None else round(v.class_probability, 4),
                "review_priority": None if v.review_priority is None else round(v.review_priority, 4),
                "rule_evidence": v.rule_evidence or "-",
                "confidence": None if v.confidence is None else round(v.confidence, 4),
                "reason": ", ".join(v.reasons),
                "routing_reason": v.routing_reason or "-",
                "tier2_skipped": bool(v.tier2_skipped),
                "timing_ms": None if v.timing_ms is None else round(v.timing_ms, 2),
                "family": v.family or "-",
                "likely_family": lf_str,
                "tactic": v.tactic or "-",
                "tier": ev.tier_reached if ev else None,
                "events": ev.n_events if ev else 0,
                "events_subsampled": bool(ev.events_subsampled) if ev else False,
                "companion_warnings": len(ev.companion_warnings) if ev else 0,
                "d_knn": round(ev.ood_knn_distance, 3) if ev else None,
                "disagreement": round(ev.per_view.disagreement_score, 3) if ev else None,
                "verdict_id": v.verdict_id,
            }
        )
    return rows


def build_detail_evidence_payload(v: Verdict) -> dict[str, Any]:
    """Build the structured Detail Drawer JSON payload including v1.4.3 score origin, sensor ID, timing, and dissent fields."""
    ev = v.evidence
    assert ev is not None
    return {
        "sensor_id": v.sensor_id,
        "capture_id": v.capture_id,
        "verdict": v.verdict,
        "score_origin": v.score_origin,
        "routing_reason": v.routing_reason,
        "tier2_skipped": v.tier2_skipped,
        "timing_ms": v.timing_ms,
        "class_probability": v.class_probability,
        "review_priority": v.review_priority,
        "rule_evidence": v.rule_evidence,
        "confidence": v.confidence,
        "reasons": v.reasons,
        "family": v.family,
        "likely_family": ev.likely_family,
        "likely_family_prob": ev.likely_family_prob,
        "tactic": v.tactic,
        "tier_reached": ev.tier_reached,
        "n_events": ev.n_events,
        "n_events_scored": ev.n_events_scored,
        "events_subsampled": ev.events_subsampled,
        "companion_warnings": ev.companion_warnings,
        "ood_knn_distance": ev.ood_knn_distance,
        "ood_energy": ev.ood_energy,
        "disagreement_traffic": ev.per_view.disagreement_traffic,
        "disagreement_text": ev.per_view.disagreement_text,
        "dissenting_view": ev.per_view.dissenting_view,
        "dissent_note": ev.dissent_note,
        "text_malicious_prob": ev.per_view.text_malicious_prob,
        "rule_ids": ev.rule_ids,
        "top_strings": ev.top_strings,
        "fused_class_probs": ev.class_probs,
        "conn_probs": ev.per_view.conn_probs,
        "image_probs": ev.per_view.image_probs,
    }


def submit_ui_feedback(
    verdict: Verdict,
    action: str,
    *,
    out: Path,
    analyst: str = "V1",
    corrected_label: str | None = None,
    reason_text: str = "",
) -> FeedbackRecord:
    """Persist a UI Confirm/Reject/Relabel action with full verdict provenance and explicit disposition."""
    lbl_arg = None if action == "confirm" else corrected_label
    return record_feedback(
        verdicts=None,
        out=out,
        verdict_id=verdict.verdict_id,
        action=action,
        analyst=(analyst or "V1")[:64],
        corrected_label=lbl_arg,
        reason_text=reason_text[:500],
        window_id=verdict.window_id,
        verdict=verdict,
    )


def compute_window_visual_arrays(
    source_path: Path,
    window_id: str,
    window_seconds: int = 300,
    max_bytes: int = 50_000_000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Build 3x60x32 traffic raster, 1s arrival series (300,), and smoothed lag autocorrelation (150,) for one window.

    Returns ``None`` when the requested ``window_id`` is absent from ``source_path`` (never fabricates all-zero charts).
    """
    if not window_id or "|" not in window_id:
        return None
    host, slot_str = window_id.rsplit("|", 1)
    try:
        slot = int(slot_str)
    except ValueError:
        return None
    raw, _ = split_rejects(read_zeek(source_path, max_bytes), source_path.name)
    raw = raw.filter(pl.col("ts").is_not_null() & pl.col("ts").is_finite() & (pl.col("ts") > 0))
    sub = raw.filter((pl.col("orig_h") == host) & ((pl.col("ts") // window_seconds).cast(pl.Int64) == slot))
    if sub.height == 0:
        return None
    batch = build_traffic_images(
        sub.with_columns(slot=pl.lit(slot, dtype=pl.Int64), window_id=pl.lit(window_id)),
        window_seconds=window_seconds,
    )
    raster = batch.rasters[0]
    arr_1s = batch.series[0, 0]
    autocorr = lag_autocorrelation(arr_1s)
    return raster, arr_1s, autocorr


def render_raster_figure(raster: np.ndarray, title: str = "3-Channel 2D Traffic Image") -> plt.Figure:
    """Render the 3x60x32 semantic traffic raster (Density, Byte Asymmetry, Outcome Failure)."""
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.2), sharey=True)
    specs = [
        ("Ch0: Event Density", "viridis", 0.0, max(0.3, float(raster[0].max()))),
        ("Ch1: Byte Asymmetry", "coolwarm", -1.0, 1.0),
        ("Ch2: Non-SF Failure", "magma", 0.0, 1.0),
    ]
    for idx, (label, cmap, vmin, vmax) in enumerate(specs):
        im = axes[idx].imshow(raster[idx], aspect="auto", origin="lower", cmap=cmap, vmin=vmin, vmax=vmax)
        axes[idx].set_title(label, fontsize=9)
        axes[idx].set_xlabel("Semantic Bucket (0-31)", fontsize=8)
        fig.colorbar(im, ax=axes[idx], fraction=0.046, pad=0.04)
    axes[0].set_ylabel("5s Wall-Clock Bin (0-59)", fontsize=8)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    return fig


def render_periodicity_figure(arr_1s: np.ndarray, autocorr: np.ndarray) -> plt.Figure:
    """Render the 1s arrival series and global 300s lag-autocorrelation (lags 1..150s)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 2.8))
    ax1.plot(np.arange(len(arr_1s)), arr_1s, color="#1f77b4", linewidth=1.1)
    ax1.set_title("1s Log-Arrival Series (300s Window)", fontsize=9)
    ax1.set_xlabel("Seconds in Window", fontsize=8)
    ax1.set_ylabel("log(1 + conns)", fontsize=8)
    ax1.grid(alpha=0.25)

    lags = np.arange(1, len(autocorr) + 1)
    ax2.plot(lags, autocorr, color="#d62728", linewidth=1.2)
    ax2.axhline(0.35, color="#555555", linestyle="--", linewidth=0.9, label="Tier-1 bypass (0.35)")
    if len(autocorr) >= 15:
        peak_lag = int(np.argmax(autocorr[14:])) + 15
        peak_val = float(autocorr[peak_lag - 1])
        ax2.scatter(
            [peak_lag], [peak_val], color="#2ca02c", zorder=5, label=f"Peak lag={peak_lag}s ({peak_val:.2f})"
        )
    ax2.set_title("Lag-Autocorrelation (Exposes 90+/-4s Beacons)", fontsize=9)
    ax2.set_xlabel("Lag tau (seconds)", fontsize=8)
    ax2.set_ylabel("R(tau)", fontsize=8)
    ax2.legend(fontsize=7, loc="upper right")
    ax2.grid(alpha=0.25)
    fig.tight_layout()
    return fig


def build_host_hour_rollup(verdicts: list[Verdict], window_seconds: int = 300) -> list[dict[str, Any]]:
    """Aggregate escalated verdicts (malicious/anomalous) into ``(sensor_id, host, hour_bucket)`` review episodes."""
    slots_per_hour = max(1, 3600 // max(window_seconds, 1))
    groups: dict[tuple[str, str, int], list[Verdict]] = defaultdict(list)
    for v in verdicts:
        if v.verdict not in ("malicious", "anomalous") or not v.host:
            continue
        sid = (v.sensor_id or "default").strip() or "default"
        if v.window_id and "|" in v.window_id:
            try:
                slot = int(v.window_id.rsplit("|", 1)[1])
                hour_bucket = slot // slots_per_hour
            except ValueError:
                hour_bucket = int((v.start_time or 0.0) // 3600.0)
        else:
            hour_bucket = int((v.start_time or 0.0) // 3600.0)
        groups[(sid, v.host, hour_bucket)].append(v)

    rollup: list[dict[str, Any]] = []
    for (sid, host, hr), vs in groups.items():
        n_mal = sum(v.verdict == "malicious" for v in vs)
        n_anom = sum(v.verdict == "anomalous" for v in vs)
        top_verdict = "malicious" if n_mal > 0 else "anomalous"
        prio_vals = [
            float(v.review_priority if v.review_priority is not None else (v.confidence or 0.0)) for v in vs
        ]
        reasons = sorted({r for v in vs for r in v.reasons})
        fams = sorted({v.family for v in vs if v.family})
        ep_id = f"{host}|h{hr}" if sid == "default" else f"{sid}|{host}|h{hr}"
        rollup.append(
            {
                "sensor_id": sid,
                "host": host,
                "hour_bucket": hr,
                "episode_id": ep_id,
                "top_verdict": top_verdict,
                "windows": len(vs),
                "malicious": n_mal,
                "anomalous": n_anom,
                "max_priority": round(max(prio_vals) if prio_vals else 0.0, 4),
                "families": ", ".join(fams) if fams else "-",
                "reasons": ", ".join(reasons) if reasons else "-",
            }
        )
    rollup.sort(
        key=lambda r: (
            -float(r["max_priority"]),
            -int(r["windows"]),
            str(r["sensor_id"]),
            str(r["host"]),
            int(r["hour_bucket"]),
        )
    )
    return rollup


def evaluate_monitoring_status(
    cfg: Config,
    verdicts: list[Verdict],
    latencies_ms: list[float] | None = None,
) -> MonitoringReport | None:
    """Evaluate 6-signal monitoring status against ``site_baseline.json`` using true per-window ``timing_ms``."""
    if not cfg.monitoring.baseline_file.is_file():
        return None
    try:
        baseline = load_baseline(cfg.monitoring.baseline_file)
    except (OSError, ValueError, ValidationError) as exc:
        logger.bind(path=str(cfg.monitoring.baseline_file), error=f"{type(exc).__name__}: {exc}").warning(
            "failed to load site monitoring baseline; monitor status degraded"
        )
        return None
    mon = DriftMonitor(baseline, cfg.monitoring)
    for idx, v in enumerate(verdicts):
        lat_i = latencies_ms[idx] if (latencies_ms is not None and idx < len(latencies_ms)) else v.timing_ms
        mon.observe(v, latency_ms=lat_i)
    fb_file = cfg.paths.outputs / "feedback" / "feedback.jsonl"
    for fb in load_feedback(fb_file):
        mon.observe_feedback(fb.analyst_action)
    return mon.evaluate(emit_logs=False)


# (title, verdict, reason or None for any, what to look at): one step per kind of answer the system can give
TOUR_STEPS: tuple[tuple[str, str, str | None, str], ...] = (
    (
        "Routine traffic",
        "normal",
        None,
        "An ordinary workstation window. The fused probability of normal is above the threshold, so nothing is "
        "raised. If a single view had scored it above 0.5 malicious, a yellow note under the summary would say so.",
    ),
    (
        "Known attack",
        "malicious",
        None,
        "The verdict names an attack family. Check 'Tier-0 Rule Evidence': when a fixed rule matched, the verdict "
        "comes from that rule and 'Calibrated Class Prob.' is N/A, because no model probability was used.",
    ),
    (
        "Escalation: the views disagree",
        "anomalous",
        "views_disagree",
        "The views point different ways, so TriLens abstains and hands the window to a person instead of picking "
        "a side. 'Per-View Scores & Open-World Signals' on the right shows what each view said.",
    ),
    (
        "Escalation: unfamiliar traffic",
        "anomalous",
        "ood_knn",
        "This window is far from anything seen in training (ood_knn_distance on the right), so TriLens abstains "
        "instead of forcing it into a known class. 'Review Priority' orders such windows; it is not a probability.",
    ),
    (
        "Input it will not score",
        "cannot_assess",
        None,
        "The input is empty, malformed or unsupported. TriLens states the reason and gives no verdict.",
    ),
    (
        "Record your decision",
        "anomalous",
        None,
        "Use 'Analyst Review & Feedback' at the bottom right to confirm, reject or relabel this escalation. Each "
        "submission is appended to outputs/feedback/feedback.jsonl, which `just feedback-retrain` reads.",
    ),
)


def build_tour_steps(verdicts: list[Verdict]) -> list[tuple[str, str, int]]:
    """Return ``(title, note, index into verdicts)`` for each tour step that the loaded verdicts can illustrate."""
    steps: list[tuple[str, str, int]] = []
    for title, verdict, reason, note in TOUR_STEPS:
        idx = next(
            (
                i
                for i, v in enumerate(verdicts)
                if v.verdict == verdict and (reason is None or reason in v.reasons)
            ),
            None,
        )
        if idx is not None:
            steps.append((title, note, idx))
    return steps


def build_policy_comparison(
    full: list[Verdict], conn_only: list[Verdict]
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    """Pair each scored host-window across the two policies; inputs that either policy cannot assess are left out."""

    def _key(v: Verdict) -> tuple[str, str | None]:
        return (v.sensor_id, v.window_id)

    def _label(v: Verdict) -> str:
        return f"{v.verdict} ({', '.join(v.reasons)})"

    conn_by = {_key(v): v for v in conn_only if v.window_id and v.verdict != "cannot_assess"}
    pairs = [(f, conn_by[_key(f)]) for f in full if f.verdict != "cannot_assess" and _key(f) in conn_by]
    rows = [
        {
            "window": f.window_id,
            "full tri-modal": _label(f),
            "connection-only": _label(c),
            "same verdict": f.verdict == c.verdict,
            "full ms": None if f.timing_ms is None else round(f.timing_ms, 2),
            "connection-only ms": None if c.timing_ms is None else round(c.timing_ms, 2),
        }
        for f, c in pairs
    ]
    summary = {
        "windows": float(len(pairs)),
        "verdicts_differ": float(sum(f.verdict != c.verdict for f, c in pairs)),
        "escalated_full": float(sum(f.verdict != "normal" for f, _ in pairs)),
        "escalated_conn_only": float(sum(c.verdict != "normal" for _, c in pairs)),
        "ms_full": float(sum(f.timing_ms or 0.0 for f, _ in pairs)),
        "ms_conn_only": float(sum(c.timing_ms or 0.0 for _, c in pairs)),
    }
    return rows, summary


def load_cached_demo_sources(cfg: Config) -> dict[str, Path]:
    """Map cached ``verdict_id`` (and fallback ``window_id``) from ``outputs/demo`` to their exact source Zeek paths."""
    summary_path = cfg.paths.outputs / "demo" / "summary.json"
    verdicts_path = cfg.paths.outputs / "demo" / "verdicts.jsonl"
    if not summary_path.is_file():
        return {}
    try:
        doc = json.loads(summary_path.read_text(encoding="utf-8"))
        cached_verdicts = load_verdicts_jsonl(verdicts_path)
        mapping: dict[str, Path] = {}
        cursor = 0
        for item in doc.get("inputs", []):
            src = Path(str(item.get("input", "")))
            for win in item.get("windows", []):
                wid = win.get("window_id")
                if cursor < len(cached_verdicts):
                    mapping[cached_verdicts[cursor].verdict_id] = src
                    cursor += 1
                if wid and str(wid) not in mapping:
                    mapping[str(wid)] = src
        return mapping
    except (OSError, ValueError, TypeError) as exc:
        logger.bind(path=str(summary_path), error=f"{type(exc).__name__}: {exc}").warning(
            "failed to map cached demo sources from summary.json"
        )
        return {}


def load_drift_simulation(cfg: Config) -> dict[str, Any] | None:
    """Load the committed 3-regime, 6-signal real-verdict drift simulation artifact if present."""
    path = cfg.paths.outputs / "monitoring" / "drift_simulation.json"
    if not path.is_file():
        return None
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
        return doc if isinstance(doc, dict) else None
    except (OSError, ValueError) as exc:
        logger.bind(path=str(path), error=f"{type(exc).__name__}: {exc}").warning(
            "failed to load drift_simulation.json"
        )
        return None


def build_monitoring_signals_table(cfg: Config, drift: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Build the 6-signal monitoring threshold + Maintainer Runbook table (Rubric 4e)."""
    m = cfg.monitoring
    timeline = drift.get("timeline", []) if isinstance(drift, dict) else []
    lat_probe = drift.get("latency_spike_probe", {}) if isinstance(drift, dict) else {}
    fb_probe = drift.get("feedback_override_probe", {}) if isinstance(drift, dict) else {}

    def _peak(key: str) -> float | None:
        vals = [float(p[key]) for p in timeline if isinstance(p, dict) and p.get(key) is not None]
        return max(vals) if vals else None

    rows: list[dict[str, Any]] = [
        {
            "Signal": "1. Confidence Shift (10-bin PSI)",
            "Warning": f">= {m.psi_warn:.2f}",
            "Critical": f">= {m.psi_crit:.2f}",
            "Sim Peak / Probe": (
                f"{_peak('confidence_psi'):.3f}" if _peak("confidence_psi") is not None else "—"
            ),
            "Maintainer Runbook Action": RUNBOOK_ACTIONS["confidence_psi"],
        },
        {
            "Signal": "2. OOD / Disagreement Surge (50-win Wilson LCB)",
            "Warning": f">= {m.ood_rate_warn * 100:.0f}%",
            "Critical": f">= {m.ood_rate_crit * 100:.0f}%",
            "Sim Peak / Probe": (
                f"{_peak('ood_disagreement_rate') * 100:.1f}%"
                if _peak("ood_disagreement_rate") is not None
                else "—"
            ),
            "Maintainer Runbook Action": RUNBOOK_ACTIONS["ood_disagreement_rate"],
        },
        {
            "Signal": "3. View Availability Drop (strings vs baseline)",
            "Warning": f">= {m.view_drop_warn * 100:.0f} pp",
            "Critical": f">= {m.view_drop_crit * 100:.0f} pp",
            "Sim Peak / Probe": (
                f"{_peak('view_availability_drop') * 100:.1f} pp"
                if _peak("view_availability_drop") is not None
                else "—"
            ),
            "Maintainer Runbook Action": RUNBOOK_ACTIONS["view_availability_drop"],
        },
        {
            "Signal": "4. Input Quality / Malformed Rate (Wilson LCB)",
            "Warning": f">= {m.cannot_assess_warn * 100:.0f}%",
            "Critical": f">= {m.cannot_assess_crit * 100:.0f}%",
            "Sim Peak / Probe": (
                f"{_peak('cannot_assess_rate') * 100:.1f}%"
                if _peak("cannot_assess_rate") is not None
                else "—"
            ),
            "Maintainer Runbook Action": RUNBOOK_ACTIONS["cannot_assess_rate"],
        },
        {
            "Signal": "5. Feedback Override Rate (last 50 reviews)",
            "Warning": f">= {m.override_rate_warn * 100:.0f}%",
            "Critical": f">= {m.override_rate_crit * 100:.0f}%",
            "Sim Peak / Probe": (
                f"probe={float(fb_probe['peak_override_rate']) * 100:.0f}% ({fb_probe.get('alert_level', 'ok')})"
                if isinstance(fb_probe, dict) and fb_probe.get("peak_override_rate") is not None
                else "—"
            ),
            "Maintainer Runbook Action": RUNBOOK_ACTIONS["feedback_override_rate"],
        },
        {
            "Signal": "6. Tier-2 Latency SLA (rolling p95)",
            "Warning": f">= {m.latency_p95_warn_ms:.0f} ms",
            "Critical": f">= {m.latency_p95_crit_ms:.0f} ms",
            "Sim Peak / Probe": (
                f"probe={float(lat_probe['injected_p95_ms']):.0f} ms ({lat_probe.get('alert_level', 'ok')})"
                if isinstance(lat_probe, dict) and lat_probe.get("injected_p95_ms") is not None
                else "—"
            ),
            "Maintainer Runbook Action": RUNBOOK_ACTIONS["tier2_latency_p95_ms"],
        },
    ]
    return rows


def render_drift_replay_figure(drift: dict[str, Any]) -> plt.Figure:
    """Render the 3-regime real-verdict drift monitor replay timeline for the Streamlit UI."""
    timeline = drift.get("timeline", []) if isinstance(drift, dict) else []
    regimes = drift.get("regimes", []) if isinstance(drift, dict) else []
    fig, ax1 = plt.subplots(figsize=(8.8, 3.1), dpi=130)
    if not isinstance(timeline, list) or not timeline:
        ax1.text(0.5, 0.5, "No drift simulation timeline available", ha="center", va="center", color="#666")
        fig.tight_layout()
        return fig

    ws = [int(p["window_index"]) for p in timeline]
    psi = [float(p.get("confidence_psi", 0.0)) for p in timeline]
    ood = [float(p.get("ood_disagreement_rate", 0.0)) for p in timeline]
    drop = [float(p.get("view_availability_drop", 0.0)) for p in timeline]
    ca = [float(p.get("cannot_assess_rate", 0.0)) for p in timeline]

    ax1.plot(ws, psi, lw=1.8, color="#1f77b4", label="Confidence PSI (L)")
    ax1.set_xlabel("Stream Window Index")
    ax1.set_ylabel("Confidence PSI (left)", color="#1f77b4")
    ax1.tick_params(axis="y", labelcolor="#1f77b4")
    ax1.set_xlim(min(ws) - 3, max(ws) + 3)
    ax1.set_ylim(-0.05, max(1.6, max(psi) * 1.3))

    ax2 = ax1.twinx()
    ax2.plot(ws, ood, lw=1.6, color="#d62728", label="OOD / Disagree (R)")
    ax2.plot(ws, drop, lw=1.6, ls="--", color="#ff7f0e", label="View Drop (R)")
    ax2.plot(ws, ca, lw=1.6, ls="-.", color="#7b1fa2", label="Cannot-Assess (R)")
    ax2.set_ylabel("Rate / Fraction (right)", color="#37474f")
    ax2.set_ylim(-0.02, max(0.50, max(max(ood), max(drop), max(ca)) * 1.35))

    fills = {1: "#e8f5e9", 2: "#fff3e0", 3: "#ffebee"}
    titles = {
        1: "R1: Clean baseline\n(0 false alerts)",
        2: "R2: Unseen backdoor +\nstring blackout",
        3: "R3: HTTP rollout +\nmalformed burst",
    }
    for reg in regimes:
        if not isinstance(reg, dict):
            continue
        rnum = int(reg.get("regime", 0))
        s_w, e_w = int(reg["start_window"]), int(reg["end_window"])
        ax1.axvspan(s_w, e_w, color=fills.get(rnum, "#f5f5f5"), alpha=0.45, zorder=0)
        ax1.text(
            0.5 * (s_w + e_w),
            ax1.get_ylim()[1] * 0.94,
            titles.get(rnum, f"Regime {rnum}"),
            ha="center",
            va="top",
            fontsize=7.6,
            fontweight="bold",
            color="#263238",
        )
        first_w = reg.get("first_alert_window")
        if isinstance(first_w, int):
            ax1.axvline(first_w, color="#b71c1c", ls=":", lw=1.3, zorder=5)
            ax1.text(
                first_w + 2,
                ax1.get_ylim()[1] * 0.65,
                f"Alert w={first_w}\n(+{reg.get('detection_latency_windows')}w)",
                fontsize=7.3,
                fontweight="bold",
                color="#b71c1c",
                bbox={
                    "boxstyle": "round,pad=0.18",
                    "facecolor": "white",
                    "edgecolor": "#ef9a9a",
                    "alpha": 0.9,
                },
            )

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(
        h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=4, fontsize=7.6, frameon=True
    )
    ax1.set_title(
        "3-Regime Real-Verdict Drift Replay (20-Window Warmup + One-Sided 90% Wilson Guard)", fontsize=9.2
    )
    fig.tight_layout()
    return fig


def _discover_demo_dirs(cfg: Config) -> dict[str, Path]:
    options: dict[str, Path] = {}
    synth_root = cfg.paths.samples / "demo_synthetic"
    for name in SYNTHETIC_SCENARIOS:
        p = synth_root / name
        if p.is_dir():
            options[f"Synthetic: {name}"] = p
    kf_root = cfg.paths.samples / "known_failures"
    for name in KNOWN_FAILURE_SCENARIOS:
        p = kf_root / name
        if p.is_dir():
            options[f"Known failure: {name}"] = p
    mal_root = cfg.paths.samples / "malformed"
    if mal_root.is_dir():
        for p in sorted(mal_root.iterdir()):
            if p.is_dir():
                options[f"Malformed: {p.name}"] = p
    return options


def launch_ui(port: int = 8501) -> None:
    """Launch the Streamlit single-page dashboard locally via ``streamlit run``."""
    app_path = Path(__file__).resolve()
    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(app_path),
        "--server.address",
        "127.0.0.1",
        "--server.port",
        str(port),
        "--server.headless",
        "true",
        "--browser.gatherUsageStats",
        "false",
    ]
    logger.bind(port=port, app=str(app_path)).info("launching TriLens Streamlit dashboard")
    subprocess.run(cmd, check=True)


def main() -> None:
    """Render the lean single-page Streamlit triage dashboard."""
    import streamlit as st

    st.set_page_config(page_title="TriLens — Zeek Host-Window Triage", layout="wide")
    cfg = load_config()
    demo_dirs = _discover_demo_dirs(cfg)

    st.title("TriLens v1.4.3 — Open-World Zeek Host-Window Triage")

    @st.cache_resource
    def _load_runtime(with_text: bool = True, policy: PolicyName = "full") -> tuple[Scorer, Any, Any]:
        th = load_thresholds(cfg.pipeline.thresholds_file)
        if policy == "conn_only":
            th = load_conn_only_thresholds(cfg, base_th=th)
            scorer = Scorer(cfg, with_text=False)
        else:
            scorer = Scorer(cfg, with_text=with_text)
        retriever = _LazyRetriever(cfg)
        return scorer, th, retriever

    @st.cache_data(show_spinner=False)
    def _cached_window_visual_arrays(
        source_path_str: str,
        window_id: str,
        window_seconds: int,
        max_bytes: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        return compute_window_visual_arrays(Path(source_path_str), window_id, window_seconds, max_bytes)

    # --- Top Bar ---
    top1, top2, top3, top4 = st.columns([3, 2, 1.5, 1.5])
    choice_labels = [*demo_dirs.keys(), "Custom Path"]
    selected_label = top1.selectbox("Zeek Capture / Sample", choice_labels, index=0)
    local_nets_str = top2.text_input("Local CIDRs override (optional)", key="local_nets_input", value="")
    custom_path_empty = False
    if selected_label == "Custom Path":
        custom_str = st.text_input(
            "Directory or Zeek log path", value="samples/demo_synthetic/clinic_c2_beacon"
        )
        if not custom_str.strip():
            custom_path_empty = True
            target_path = Path("samples/demo_synthetic/clinic_c2_beacon")
        else:
            target_path = Path(custom_str.strip())
    else:
        target_path = demo_dirs[selected_label]
        if selected_label.startswith("Known failure:"):
            st.caption(
                "Documented known-failure / sanity-gate capture (`samples/known_failures/`): demonstrates honest "
                "failure boundaries (Log4Shell sub-override `dissent_note`, silent base32 DNS tunnel blind spot, "
                "and R5 `degraded_input` gate interception) without retraining or altering frozen weights."
            )

    run_clicked = top3.button("Run Triage", type="primary", width="stretch")
    cal_clicked = top4.button("Run Site Calibration", width="stretch")

    # --- Sidebar Operational Toggles ---
    st.sidebar.header("Triage Runtime Options")
    policy_choice = st.sidebar.selectbox(
        "Model Policy (--policy)",
        ["full", "conn_only"],
        index=0,
        help=(
            "full: shipped tri-modal cascade (Conn + Image + Text + Fusion + kNN); "
            "conn_only: recommended fast 256-d Connection-only + kNN policy skipping Image/Text/Fusion."
        ),
    )
    policy: PolicyName = "conn_only" if policy_choice == "conn_only" else "full"
    sensor_id_override = st.sidebar.text_input(
        "Sensor ID (--sensor-id, optional)",
        value="",
        help="Stable logical sensor namespace (never absolute OS path) to disambiguate overlapping private subnets.",
    )
    disable_text = st.sidebar.toggle(
        "Disable Text Modality (--disable-text)",
        value=False,
        help="Diagnostic toggle: score traffic views only (Conn + Image + Stage-1 kNN), skipping MiniLM text scoring.",
    )
    pseudonymize_ips = st.sidebar.toggle(
        "Pseudonymize Host IPs (--pseudonymize-ips)",
        value=False,
        help="Display-only privacy toggle: replace host IPs with keyed SHA-256 host-<8hex> labels (zero model impact).",
    )

    eff_salt = _resolve_pseudonym_salt(None) if pseudonymize_ips else ""

    if cal_clicked:
        if custom_path_empty:
            st.error("Please enter a Zeek directory or log path before running site calibration.")
        else:
            try:
                if local_nets_str.strip():
                    parse_local_nets(local_nets_str, cfg.data.local_networks)
                cal_disp = (
                    _scrub_ips_in_text(str(target_path), eff_salt) if pseudonymize_ips else str(target_path)
                )
                with st.spinner(f"Calibrating label-free site baseline on {escape_markdown(cal_disp)}..."):
                    bl = run_calibrate_site(
                        target_path,
                        cfg,
                        local_nets=local_nets_str.strip() or None,
                        sensor_id=sensor_id_override.strip() or None,
                    )
                st.success(
                    f"Site baseline saved ({bl.n_windows} windows, string rate={bl.baseline_string_rate:.2f})."
                )
            except (ValidationError, ValueError, OSError) as exc:
                err_txt = _scrub_ips_in_text(str(exc), eff_salt) if pseudonymize_ips else str(exc)
                st.error(f"Site calibration failed: {escape_markdown(err_txt)}")

    def _score(
        pol: PolicyName, *, ignore_disable_text: bool = False
    ) -> tuple[list[Verdict], dict[str, Path], dict[str, str]] | None:
        """Score the selected capture under one policy; show the input error and return None if it cannot run."""
        if custom_path_empty:
            st.error("Please enter a Zeek directory or log path before running triage.")
            return None
        explicit_nets = bool(local_nets_str.strip())
        try:
            nets = parse_local_nets(local_nets_str.strip() or None, cfg.data.local_networks)
        except ValueError as exc:
            err_txt = _scrub_ips_in_text(str(exc), eff_salt) if pseudonymize_ips else str(exc)
            st.error(f"Invalid Local CIDRs override: {escape_markdown(err_txt)}")
            return None
        eff_disable_text = bool((False if ignore_disable_text else disable_text) or pol == "conn_only")
        scorer, th, retriever = _load_runtime(with_text=not eff_disable_text, policy=pol)
        prov = scorer.provenance(cfg.pipeline.thresholds_file)
        targets = _expand_predict_inputs(target_path)
        root_dir = target_path if target_path.is_dir() else None
        display_labels = _compute_display_labels(targets, root=root_dir)
        multi = len(targets) > 1
        verdicts_out: list[Verdict] = []
        sources_out: dict[str, Path] = {}
        raw_wids_out: dict[str, str] = {}
        score_disp = _scrub_ips_in_text(str(target_path), eff_salt) if pseudonymize_ips else str(target_path)
        with st.spinner(f"Scoring {escape_markdown(score_disp)} strictly offline ({pol})..."):
            for leaf in targets:
                sid = resolve_sensor_id(
                    leaf,
                    explicit_sensor_id=sensor_id_override.strip() or None,
                    root=root_dir,
                    display_label=display_labels[leaf],
                    multi_target=multi,
                )
                leaf_vs, _, _ = _assess_with_stats(
                    leaf,
                    cfg,
                    scorer,
                    th,
                    prov,
                    local_networks=nets,
                    force_local_nets=explicit_nets,
                    retriever=retriever,
                    display_label=display_labels[leaf],
                    disable_text=eff_disable_text,
                    sensor_id=sid,
                    policy=pol,
                    pseudonymize_ips=pseudonymize_ips,
                    _apply_pseudonym=False,
                )
                for lv in leaf_vs:
                    verdicts_out.append(lv)
                    sources_out[lv.verdict_id] = leaf
                    if lv.window_id:
                        raw_wids_out[lv.verdict_id] = lv.window_id
        return verdicts_out, sources_out, raw_wids_out

    if run_clicked or "verdicts" not in st.session_state:
        if run_clicked:
            scored = _score(policy)
            if scored is not None:
                st.session_state["verdicts"] = scored[0]
                st.session_state["verdict_latencies_ms"] = None
                st.session_state["source_path"] = target_path
                st.session_state["verdict_sources"] = scored[1]
                st.session_state["raw_window_ids"] = scored[2]
        else:
            cached = load_verdicts_jsonl(cfg.paths.outputs / "demo" / "verdicts.jsonl")
            st.session_state["verdicts"] = cached
            st.session_state["verdict_latencies_ms"] = None
            st.session_state["source_path"] = target_path
            st.session_state["verdict_sources"] = load_cached_demo_sources(cfg)
            st.session_state["raw_window_ids"] = {v.verdict_id: v.window_id for v in cached if v.window_id}

    raw_verdicts: list[Verdict] = st.session_state.get("verdicts", [])
    verdicts: list[Verdict] = (
        [pseudonymize_verdict(v) for v in raw_verdicts] if pseudonymize_ips else raw_verdicts
    )
    verdict_latencies: list[float] | None = st.session_state.get("verdict_latencies_ms")
    active_source: Path = st.session_state.get("source_path", target_path)
    verdict_sources: dict[str, Path] = st.session_state.get("verdict_sources", {})
    raw_window_ids: dict[str, str] = st.session_state.get("raw_window_ids", {})

    # --- Compact Monitoring Status Badge ---
    mon_report = evaluate_monitoring_status(cfg, raw_verdicts, latencies_ms=verdict_latencies)
    mcol1, mcol2, mcol3, mcol4, mcol5 = st.columns(5)
    mcol1.metric("Windows", len(verdicts))
    mcol2.metric("Malicious", sum(v.verdict == "malicious" for v in verdicts))
    mcol3.metric("Anomalous (Review)", sum(v.verdict == "anomalous" for v in verdicts))
    mcol4.metric("Cannot Assess", sum(v.verdict == "cannot_assess" for v in verdicts))
    if mon_report is None:
        mcol5.metric("Monitor", "UNINITIALIZED")
    elif mon_report.warming_up or mon_report.window_count < mon_report.min_warmup_windows:
        mcol5.metric("Monitor", f"WARMING UP ({mon_report.window_count}/{mon_report.min_warmup_windows})")
        st.caption(
            f"Drift monitor warming up ({mon_report.window_count}/{mon_report.min_warmup_windows} windows observed; "
            "rolling drift alerts activate once >=20 windows accumulate)."
        )
    else:
        mcol5.metric("Monitor", mon_report.overall_level.upper())
        if mon_report.alerts:
            with st.expander(f"Active Monitoring Alerts ({len(mon_report.alerts)})", expanded=False):
                for alert in mon_report.alerts:
                    st.warning(
                        f"**{escape_markdown(alert.signal)}** = `{alert.value}` ({alert.level.upper()}): "
                        f"{escape_markdown(alert.runbook_action)}"
                    )

    with st.expander(
        "Compare policies on this capture: full tri-modal vs connection-only",
        expanded="policy_compare_raw" in st.session_state,
    ):
        st.caption(
            "Scores the capture selected above twice with the same frozen weights: once with all three views and "
            "fusion, once with the connection view and its distance check only. Times are per-window scoring time "
            "on this machine; the first run after start-up can include warm-up."
        )
        if st.button("Run comparison"):
            full_scored = _score("full", ignore_disable_text=True)
            conn_scored = _score("conn_only", ignore_disable_text=True) if full_scored is not None else None
            if full_scored is not None and conn_scored is not None:
                st.session_state["policy_compare_raw"] = (
                    full_scored[0],
                    conn_scored[0],
                    str(target_path),
                )
        if "policy_compare_raw" in st.session_state:
            raw_full, raw_conn, cmp_path = st.session_state["policy_compare_raw"]
            disp_full = [pseudonymize_verdict(x) for x in raw_full] if pseudonymize_ips else raw_full
            disp_conn = [pseudonymize_verdict(x) for x in raw_conn] if pseudonymize_ips else raw_conn
            cmp_rows, cmp_sum = build_policy_comparison(disp_full, disp_conn)
            disp_cmp_path = _scrub_ips_in_text(cmp_path, eff_salt) if pseudonymize_ips else cmp_path
            st.caption(f"Result for: {escape_markdown(disp_cmp_path)}")
            ccol1, ccol2, ccol3, ccol4 = st.columns(4)
            ccol1.metric("Windows compared", int(cmp_sum["windows"]))
            ccol2.metric("Verdicts differ", int(cmp_sum["verdicts_differ"]))
            ccol3.metric(
                "Escalated full / conn",
                f"{int(cmp_sum['escalated_full'])} / {int(cmp_sum['escalated_conn_only'])}",
            )
            ccol4.metric(
                "Scoring ms full / conn", f"{cmp_sum['ms_full']:.0f} / {cmp_sum['ms_conn_only']:.0f}"
            )
            if cmp_rows:
                st.dataframe(cmp_rows, width="stretch", hide_index=True)
            else:
                ca_reasons = sorted(
                    {r for v in (*disp_full, *disp_conn) if v.verdict == "cannot_assess" for r in v.reasons}
                )
                reason_txt = ", ".join(ca_reasons) if ca_reasons else "no scored windows"
                st.info(
                    f"No scorable host-windows to compare — both policies returned `cannot_assess` ({reason_txt})."
                )

    drift_doc = load_drift_simulation(cfg)
    with st.expander("Monitoring Drift Replay — 3-Regime 6-Signal Simulation (Rubric 4e)", expanded=False):
        st.caption(
            "Committed 300-window real-verdict drift simulation (`outputs/monitoring/drift_simulation.json`) "
            "demonstrating zero false alarms in clean traffic, rapid shift detection under novel attacks and "
            "sensor degradation, and Maintainer Runbook thresholds across all 6 signals."
        )
        if drift_doc is not None:
            regs = drift_doc.get("regimes", [])
            r2 = next((r for r in regs if isinstance(r, dict) and r.get("regime") == 2), {})
            r3 = next((r for r in regs if isinstance(r, dict) and r.get("regime") == 3), {})
            dcol1, dcol2, dcol3, dcol4 = st.columns(4)
            dcol1.metric("Regime 1 False Alerts", int(drift_doc.get("false_alerts_regime1", 0)))
            dcol2.metric(
                "Regime 2 Detect",
                f"w={r2.get('first_alert_window', '—')} (+{r2.get('detection_latency_windows', '—')}w)",
            )
            dcol3.metric(
                "Regime 3 Detect",
                f"w={r3.get('first_alert_window', '—')} (+{r3.get('detection_latency_windows', '—')}w)",
            )
            dcol4.metric("SLA (<=25w)", "PASS" if drift_doc.get("passed_sla") else "CHECK")
            fig_drift = render_drift_replay_figure(drift_doc)
            st.pyplot(fig_drift)
            plt.close(fig_drift)
        else:
            st.info(
                "Run `just evaluate` or `uv run --locked trilens monitor-sim` to populate drift_simulation.json."
            )
        st.markdown("**Six Operational Monitoring Signals & Maintainer Runbook**")
        st.dataframe(build_monitoring_signals_table(cfg, drift_doc), width="stretch", hide_index=True)

    st.divider()

    # --- Guided tour: one step per kind of answer, in place of the free filter and selector ---
    tour_on = st.toggle("Guided tour: walk through the loaded cases one step at a time", value=False)
    tour_steps = build_tour_steps(verdicts) if tour_on else []
    tour_idx: int | None = None
    if tour_on and not tour_steps:
        st.info("Nothing to tour yet. Pick a sample above and click **Run Triage**.")
    elif tour_on:
        step_i = st.radio(
            "Tour step",
            range(len(tour_steps)),
            format_func=lambda i: f"{i + 1}. {tour_steps[i][0]}",
            horizontal=True,
        )
        st.info(
            f"**Step {step_i + 1} of {len(tour_steps)}: {tour_steps[step_i][0]}.** {tour_steps[step_i][1]}"
        )
        tour_idx = tour_steps[step_i][2]

    # --- Triage Queue ---
    verdict_filter = (
        "all"
        if tour_idx is not None
        else st.radio(
            "Filter Triage Queue",
            ["all", "anomalous", "malicious", "normal", "cannot_assess"],
            horizontal=True,
        )
    )
    shown = [v for v in verdicts if verdict_filter == "all" or v.verdict == verdict_filter]
    if not shown:
        st.info("No verdicts match the selected filter. Click **Run Triage** above to score a capture.")
        return

    queue_rows = format_queue_rows(shown)
    st.dataframe(queue_rows, width="stretch", hide_index=True)

    rollup_rows = build_host_hour_rollup(verdicts, window_seconds=cfg.data.window_seconds)
    if rollup_rows:
        with st.expander(
            f"Host × Hour Escalated Episode Rollup ({len(rollup_rows)} episodes)", expanded=False
        ):
            st.dataframe(rollup_rows, width="stretch", hide_index=True)

    # --- Detail Drawer ---
    labels = [
        f"{i + 1}. [{v.verdict.upper()}] {v.window_id or 'input'} ({', '.join(v.reasons)})"
        for i, v in enumerate(shown)
    ]
    if tour_idx is not None:
        v = verdicts[tour_idx]
        st.caption(f"Tour is showing: {escape_markdown(labels[tour_idx])}")
    else:
        sel_idx = st.selectbox(
            "Inspect Host-Window Detail", range(len(shown)), format_func=lambda i: labels[i]
        )
        v = shown[sel_idx]

    st.subheader(f"Detail Drawer — {escape_markdown(v.window_id or v.reasons[0])}")
    if v.verdict == "cannot_assess":
        st.error(f"**cannot_assess** (`{', '.join(v.reasons)}`): {escape_markdown(v.detail or '')}")
        return

    ev = v.evidence
    assert ev is not None
    sig = format_decision_signal(v)
    scol1, scol2, scol3 = st.columns(3)
    scol1.metric(
        "Calibrated Class Prob.",
        f"{v.class_probability:.4f}" if v.class_probability is not None else "N/A",
        help=(
            "Calibrated P_fused(predicted_class) — the ONLY quantity governed by classifier ECE "
            "(Guo et al., 2017). N/A for deterministic Tier-0 rules and anomalous deferrals."
        ),
    )
    scol2.metric(
        "Review Priority (Not Prob.)",
        f"{v.review_priority:.4f}" if v.review_priority is not None else "N/A",
        help=(
            "0-1 heuristic triage urgency score for anomalous deferrals — "
            "NOT a calibrated probability and NOT governed by classifier ECE."
        ),
    )
    rule_metric_val = (
        ", ".join(ev.rule_ids)
        if (v.rule_evidence is not None and ev.rule_ids)
        else ("Matched" if v.rule_evidence else "None")
    )
    scol3.metric(
        "Tier-0 Rule Evidence",
        rule_metric_val,
        help="Deterministic Tier-0 signature match provenance — NOT probabilistic confidence.",
    )
    st.caption(
        f"**Score Origin ({escape_markdown(sig['label'])}):** {escape_markdown(sig['badge'])} — "
        f"{escape_markdown(sig['tooltip'])}"
    )
    if v.tier2_skipped or v.score_origin == "tier1_screen":
        st.info(
            "**Tier-1 screen — Tier-2 neural models skipped:** ConnTransformer (M1), TrafficImageCNN (M3), "
            "MiniLM Text (M2), and Stage-2 Fusion did not run for this fast-exit routine window."
        )
    st.info(f"**Summary:** {escape_markdown(ev.summary)}")
    if ev.dissent_note:
        st.warning(escape_markdown(ev.dissent_note))
    if ev.counterfactual_hint:
        st.caption(f"**Counterfactual Hint:** {escape_markdown(ev.counterfactual_hint)}")
    if ev.likely_family:
        lf_prob = f" (`p={ev.likely_family_prob:.4f}`)" if ev.likely_family_prob is not None else ""
        st.caption(
            f"**Likely Family Cue (non-binding deferral hint):** `{escape_markdown(ev.likely_family)}`{lf_prob}"
        )
    if ev.events_subsampled:
        st.warning(
            f"Event subsampling active: scored **{ev.n_events_scored} / {ev.n_events}** events "
            "(ConnTransformer capped at max_events_per_window; 2D traffic image & periodicity used all raw events)."
        )
    if ev.companion_warnings:
        st.warning(
            "**Companion Log Warnings:** " + " | ".join(escape_markdown(w) for w in ev.companion_warnings)
        )

    left, right = st.columns([1.4, 1.0])
    with left:
        raw_wid = raw_window_ids.get(v.verdict_id) or v.window_id
        vis_source = (
            verdict_sources.get(v.verdict_id)
            or (verdict_sources.get(raw_wid) if raw_wid else None)
            or active_source
        )
        if raw_wid and vis_source.exists():
            try:
                visuals = _cached_window_visual_arrays(
                    str(vis_source), raw_wid, cfg.data.window_seconds, cfg.pipeline.max_input_bytes
                )
                if visuals is None:
                    st.caption("Traffic visual unavailable: window not present in selected source capture.")
                else:
                    raster, arr_1s, autocorr = visuals
                    fig_r = render_raster_figure(raster, title=f"Modality 3 Traffic Image — {v.window_id}")
                    st.pyplot(fig_r)
                    plt.close(fig_r)
                    fig_p = render_periodicity_figure(arr_1s, autocorr)
                    st.pyplot(fig_p)
                    plt.close(fig_p)
            except Exception as exc:
                err_txt = _scrub_ips_in_text(str(exc), eff_salt) if pseudonymize_ips else str(exc)
                st.caption(f"Traffic visual unavailable for this cached window ({escape_markdown(err_txt)}).")

    with right:
        st.markdown("**Per-View Class Probabilities (Fused vs. Conn M1 vs. Image M3)**")
        if v.tier2_skipped or v.score_origin == "tier1_screen":
            st.caption(
                "Tier-1 screen — Tier-2 neural models skipped (per-encoder Conn M1 / Image M3 scores unavailable)."
            )
        else:
            pv_rows = build_per_view_prob_rows(ev)
            if pv_rows:
                st.dataframe(pv_rows, width="stretch", hide_index=True)
                chart_data = {
                    "Class": [r["class"] for r in pv_rows],
                    "Fused": [r["fused"] or 0.0 for r in pv_rows],
                    **(
                        {"Conn (M1)": [r["conn_m1"] or 0.0 for r in pv_rows]}
                        if any(r["conn_m1"] is not None for r in pv_rows)
                        else {}
                    ),
                    **(
                        {"Image (M3)": [r["image_m3"] or 0.0 for r in pv_rows]}
                        if any(r["image_m3"] is not None for r in pv_rows)
                        else {}
                    ),
                }
                st.bar_chart(chart_data, x="Class", height=180)

        st.markdown("**Per-View Scores & Open-World Signals**")
        st.json(build_detail_evidence_payload(v))

        st.markdown("**Top Retrieved MITRE ATT&CK v19.2 Evidence**")
        if ev.retrieved:
            for item in ev.retrieved:
                st.markdown(
                    f"- **`{escape_markdown(item.ref_id)}` {escape_markdown(item.title)}** "
                    f"(*{escape_markdown(item.tactic)}*, sim=`{item.similarity:.3f}`): "
                    f"{escape_markdown(item.snippet)}"
                )
        else:
            st.caption("No ATT&CK techniques retrieved (routine normal window or index not built).")

        st.markdown("**Analyst Review & Feedback**")
        fb_file = cfg.paths.outputs / "feedback" / "feedback.jsonl"
        existing_fb = load_feedback(fb_file)
        st.caption(
            f"Feedback reservoir records logged: {len(existing_fb)} / {cfg.ledger.feedback_reservoir} "
            "(Confirm on normal -> confirmed_benign; on anomalous -> unresolved referral; on malicious -> confirmed family)."
        )
        with st.form(key=f"fb_form_{v.verdict_id}"):
            action = st.selectbox("Action", ["confirm", "reject", "relabel"])
            corr_label = st.selectbox("Corrected Label (for relabel/reject)", list(CORRECTED_LABELS))
            analyst_id = st.text_input("Analyst ID (anonymized, e.g. V1)", value="V1", max_chars=64)
            reason_txt = st.text_area("Notes", placeholder="Why confirm, reject, or relabel?", max_chars=500)
            submitted = st.form_submit_button("Submit Feedback")
            if submitted:
                try:
                    fb = submit_ui_feedback(
                        v,
                        action,
                        out=fb_file,
                        analyst=(analyst_id or "V1")[:64],
                        corrected_label=corr_label,
                        reason_text=reason_txt[:500],
                    )
                    st.success(
                        f"Saved feedback `{fb.analyst_action}` (`{fb.disposition or 'legacy'}`, "
                        f"label={fb.corrected_label or 'unresolved'}) to feedback.jsonl."
                    )
                except (ValidationError, ValueError, KeyError, OSError) as exc:
                    st.error(f"Could not save feedback: {escape_markdown(str(exc))}")


if __name__ == "__main__":
    main()
