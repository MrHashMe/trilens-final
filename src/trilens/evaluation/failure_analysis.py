"""Systematic failure taxonomy categorizing 100% of errors across splits (Spec §7.7).

Assigns every mis-triaged window (missed attack, benign false escalation, or wrong-family malicious alarm)
on ``val``, ``report_test``, and ``cic2017`` (plus ``sealed_test`` strictly when ``sealed_receipt.json``
verifies in ``frozen_reproduction`` mode) to exactly one mutually exclusive root-cause bucket, paired with
a concrete example window ID, root cause, and linked engineering action. Also performs a read-only audit
of ``excluded_ambiguous`` windows to quantify mixed-window ambiguity.
"""

import csv
from pathlib import Path

import numpy as np
import polars as pl
from loguru import logger

from trilens.data.dataset import UNKNOWN, WindowSet, load_windows, verify_sealed_receipt
from trilens.evaluation.evaluate import _load_cic_window_set
from trilens.evaluation.scoring import ScoredBatch, score_window_set
from trilens.pipeline.triage import Scorer, Thresholds, load_thresholds
from trilens.utils.config import Config
from trilens.utils.provenance import stamp, write_json

FAILURE_COLUMNS = [
    "split",
    "category",
    "count",
    "share_of_errors",
    "example_window_id",
    "root_cause",
    "linked_action",
]

CATEGORY_SPECS: dict[str, tuple[str, str]] = {
    "low_event_stealth": (
        "Sparse attack window (<= 5 events) lacks sufficient volumetric signal to cross escalation threshold.",
        "Branch B 1s periodicity bypass + Tier-1 stealth feature emphasis (Spec §3.2, §3.4).",
    ),
    "zero_string_attack": (
        "Attack window contains zero DNS/HTTP/TLS strings, leaving Modality 2 [ABSENT] and relying on Conn+Image.",
        "Structured modality dropout (m=[1,0,1]) + Dual-Mode kNN reference bank (Spec §3.3, §5.4).",
    ),
    "benign_cdn_service_shift": (
        "Benign window from held-out HTTP service, unseen pure-normal host, or CDN/telemetry hash strings triggers false alarm.",
        "Hard-negative CDN/telemetry training pool (300 items) + length-penalized beta*log(m) + LOFO cluster-bootstrap FPR cap.",
    ),
    "mixed_window_ambiguity": (
        "Host-window mixes benign and attack connections (0 < attack_fraction < 0.9), blurring single-label class boundaries.",
        "Documented in excluded_ambiguous audit; bounded hand-labelled refinement reservoir (<= 300 items) in future SOC loop.",
    ),
    "threshold_calibration_boundary": (
        "Calibrated probability or OOD distance falls within 0.15 of operating thresholds (theta, tau_m, lambda_ood).",
        "L2 Bias+Temperature prior-shift recovery (D-CAL-PRIOR) + S1 asymmetric cost threshold tuning.",
    ),
    "cross_network_shift": (
        "Zero-shot cross-network topology/NAT/service shift (e.g. CIC-IDS2017 single-NAT 172.16.0.1, zero companion strings).",
        "Site-local benign calibration (trilens calibrate-site) + directionality-preserving --local-nets (D-CIC-LOCAL).",
    ),
    "other_model_error": (
        "Residual non-boundary misclassification or malformed/sparse telemetry edge case.",
        "Track via monitoring drift detector + bounded analyst feedback reservoir (<= 400 items).",
    ),
}


def classify_error_bucket(
    *,
    split: str,
    y_true: int,
    verdict: str,
    family_pred: int,
    n_events: int,
    n_strings: int,
    dominant_service: str | None,
    attack_fraction: float | None,
    p_normal: float,
    max_atk_p: float,
    th: Thresholds,
) -> str | None:
    """Return the mutually exclusive failure category for one window, or ``None`` if triaged correctly."""
    is_missed_attack = (y_true != 0) and (verdict == "normal")
    is_benign_fp = (y_true == 0) and (verdict != "normal")
    is_wrong_family = (verdict == "malicious") and ((y_true == UNKNOWN) or (family_pred != y_true))
    if not (is_missed_attack or is_benign_fp or is_wrong_family):
        return None

    if split in ("cic2017", "uwf_zeekdata24"):
        return "cross_network_shift"

    if attack_fraction is not None and 0.0 < attack_fraction < 0.9:
        return "mixed_window_ambiguity"

    if is_benign_fp:
        if (dominant_service == "http") or (n_strings > 0):
            return "benign_cdn_service_shift"
        if abs(p_normal - th.theta) <= 0.15:
            return "threshold_calibration_boundary"
        return "benign_cdn_service_shift"

    # Attack errors (missed attack or wrong-family malicious)
    if is_missed_attack and n_events <= 5:
        return "low_event_stealth"
    if n_strings == 0 and (is_missed_attack or is_wrong_family):
        return "zero_string_attack"
    if abs(p_normal - th.theta) <= 0.15 or abs(max_atk_p - th.tau_m) <= 0.15:
        return "threshold_calibration_boundary"
    return "other_model_error"


def categorize_split_errors(
    split: str,
    ws: WindowSet,
    sb: ScoredBatch,
    th: Thresholds,
) -> tuple[list[dict[str, object]], dict[str, int]]:
    """Categorize 100% of errors on ``ws`` into mutually exclusive buckets."""
    wids = ws.meta["window_id"].to_list()
    n_events_col = ws.meta["n_events"].to_list() if "n_events" in ws.meta.columns else [len(e) for e in ws.events]
    n_strings_col = ws.meta["n_strings"].to_list() if "n_strings" in ws.meta.columns else [0] * len(ws)
    dom_svc_col = (
        ws.meta["dominant_service"].to_list()
        if "dominant_service" in ws.meta.columns
        else [None] * len(ws)
    )
    atk_frac_col = (
        ws.meta["attack_fraction"].to_list()
        if "attack_fraction" in ws.meta.columns
        else [None] * len(ws)
    )

    counts: dict[str, int] = dict.fromkeys(CATEGORY_SPECS, 0)
    examples: dict[str, str] = {}
    err_types = {"missed_attack": 0, "benign_false_escalation": 0, "wrong_family_malicious": 0}
    total_errors = 0

    for i in range(len(ws)):
        y_i = int(ws.y[i])
        v_i = str(sb.verdict[i])
        f_i = int(sb.family[i])
        p_norm = float(sb.probs_fused[i, 0])
        max_atk = float(sb.probs_fused[i, 1:].max()) if sb.probs_fused.shape[1] > 1 else 0.0

        bucket = classify_error_bucket(
            split=split,
            y_true=y_i,
            verdict=v_i,
            family_pred=f_i,
            n_events=int(n_events_col[i]),
            n_strings=int(n_strings_col[i]),
            dominant_service=dom_svc_col[i],
            attack_fraction=float(atk_frac_col[i]) if atk_frac_col[i] is not None else None,
            p_normal=p_norm,
            max_atk_p=max_atk,
            th=th,
        )
        if bucket is None:
            continue

        total_errors += 1
        if (y_i != 0) and (v_i == "normal"):
            err_types["missed_attack"] += 1
        elif (y_i == 0) and (v_i != "normal"):
            err_types["benign_false_escalation"] += 1
        else:
            err_types["wrong_family_malicious"] += 1

        counts[bucket] += 1
        if bucket not in examples:
            examples[bucket] = str(wids[i])

    rows: list[dict[str, object]] = []
    for cat, (root_cause, action) in CATEGORY_SPECS.items():
        cnt = counts[cat]
        if cnt == 0:
            continue
        rows.append(
            {
                "split": split,
                "category": cat,
                "count": cnt,
                "share_of_errors": round(cnt / max(total_errors, 1), 4),
                "example_window_id": examples[cat],
                "root_cause": root_cause,
                "linked_action": action,
            }
        )
    err_types["total_errors"] = total_errors
    err_types["total_windows"] = len(ws)
    return rows, err_types


def _audit_excluded_ambiguous(cfg: Config) -> dict[str, object]:
    """Read-only summary of excluded_ambiguous windows (never reads sealed_test)."""
    w_path = cfg.paths.processed / "windows.parquet"
    if not w_path.is_file():
        return {"count": 0}
    amb = pl.read_parquet(w_path).filter(pl.col("split") == "excluded_ambiguous")
    if amb.height == 0:
        return {"count": 0}
    fracs = amb["attack_fraction"].drop_nulls().to_numpy()
    fam_counts = {
        str(r["family"]): int(r["len"])
        for r in amb.group_by("family").len().sort("len", descending=True).iter_rows(named=True)
    }
    return {
        "count": amb.height,
        "attack_fraction_quantiles": {
            "p10": round(float(np.quantile(fracs, 0.10)), 4) if len(fracs) else 0.0,
            "p50": round(float(np.quantile(fracs, 0.50)), 4) if len(fracs) else 0.0,
            "p90": round(float(np.quantile(fracs, 0.90)), 4) if len(fracs) else 0.0,
        },
        "families": fam_counts,
    }


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FAILURE_COLUMNS, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def run_failure_taxonomy(
    cfg: Config,
    *,
    scorer: Scorer | None = None,
    th: Thresholds | None = None,
    va: WindowSet | None = None,
    te: WindowSet | None = None,
    cic_ws: WindowSet | None = None,
) -> dict[str, object]:
    """Build 100%-coverage failure taxonomy across dev/report/cross-network splits -> ``outputs/eval/failure_taxonomy.{csv,json}``."""
    scorer = scorer or Scorer(cfg)
    th = th or load_thresholds(cfg.pipeline.thresholds_file)
    va = va or load_windows(cfg, ("val",), purpose="failure-taxonomy-val")
    te = te or load_windows(cfg, ("report_test",), purpose="failure-taxonomy-report-test")

    splits_to_eval: list[tuple[str, WindowSet]] = [("val", va), ("report_test", te)]
    if cic_ws is not None:
        splits_to_eval.append(("cic2017", cic_ws))
    elif (cfg.paths.processed / "cic_windows.parquet").is_file():
        loaded_cic = _load_cic_window_set(cfg, floor_1s=False)
        if loaded_cic is not None:
            splits_to_eval.append(("cic2017", loaded_cic))

    # Include sealed_test ONLY when sealed_receipt.json already exists & matches (frozen_reproduction mode)
    receipt_p = cfg.paths.outputs / "eval" / "sealed_receipt.json"
    if receipt_p.is_file():
        try:
            ok, _ = verify_sealed_receipt(cfg)
            if ok:
                sealed = load_windows(cfg, ("sealed_test",), purpose="failure-taxonomy-sealed-repro", check_clean_tree=False)
                splits_to_eval.append(("sealed_test", sealed))
        except Exception as exc:
            logger.bind(error=str(exc)).warning("skipping sealed_test in failure_taxonomy")

    all_rows: list[dict[str, object]] = []
    split_summaries: dict[str, dict[str, int]] = {}
    for split_name, ws in splits_to_eval:
        sb = score_window_set(scorer, ws, th, cfg)
        rows_s, summary_s = categorize_split_errors(split_name, ws, sb, th)
        all_rows.extend(rows_s)
        split_summaries[split_name] = summary_s

    amb_audit = _audit_excluded_ambiguous(cfg)
    out_dir = cfg.paths.outputs / "eval"
    _write_csv(out_dir / "failure_taxonomy.csv", all_rows)
    payload = stamp(
        cfg,
        rows=all_rows,
        split_summaries=split_summaries,
        excluded_ambiguous_audit=amb_audit,
    )
    write_json(out_dir / "failure_taxonomy.json", payload)
    logger.bind(rows=len(all_rows), splits=list(split_summaries)).info("failure taxonomy complete")
    return payload
