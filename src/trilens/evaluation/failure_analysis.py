"""Systematic failure taxonomy categorizing 100% of errors across splits by REAL trigger (Spec §7.7, v1.1.0 T1-4).

Assigns every mis-triaged window (missed attack, benign false escalation, or wrong-family malicious alarm)
on ``val``, ``report_test``, and ``cic2017`` (plus ``sealed_test`` strictly when ``sealed_receipt.json``
verifies in ``frozen_reproduction`` mode) to exactly one mutually exclusive, trigger-accurate root-cause
bucket sorted descending by count, eliminating v1.0.0's benign-FP misdiagnosis fallback.
"""

import csv
from pathlib import Path

import numpy as np
import polars as pl
from loguru import logger

from trilens.data.dataset import UNKNOWN, ReceiptMismatchError, WindowSet, load_windows, verify_sealed_receipt
from trilens.evaluation.evaluate import _load_cic_window_set
from trilens.evaluation.scoring import ScoredBatch, score_window_set
from trilens.pipeline.triage import OFF, Scorer, Thresholds, load_thresholds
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
    "benign_traffic_disagreement": (
        "Benign window triggered views_disagree via traffic disagreement (D_traffic >= delta_traffic between Conn and Image).",
        "Calibrate Stage-1 views + tune delta_traffic on release-seed LOFO with host-disjoint benign hosts.",
    ),
    "heldout_http_shift": (
        "Benign window from held-out HTTP service (never seen in benign training) escalated under service distribution shift.",
        "Run site-local benign calibration (trilens calibrate-site) and domain allowlists on deployment HTTP servers.",
    ),
    "benign_text_fp": (
        "Benign window with non-empty strings escalated specifically by Modality-2 Text (D_text or tau_text_high).",
        "Expanded enterprise UPnP/DLNA/CDN/DNS hard-negative pool (550 train items) + MiniLM backbone + length penalty.",
    ),
    "ood_knn_fp": (
        "Benign window exceeded Stage-1 [z_conn || z_img] Deep kNN distance threshold (reason=ood_knn).",
        "Tune lambda_ood on release-seed LOFO with cluster-bootstrap benign FPR control + site-local kNN update.",
    ),
    "tier1_missed_attack": (
        "Attack window cleared as normal by Tier-1 Tier1MLP skip gate (reason=tier1_filtered).",
        "Conservative LOFO gamma_t1 + periodicity, uncached-string, and outbound-upload bypass guards.",
    ),
    "low_event_stealth": (
        "Sparse attack window (<= 5 events) lacked sufficient volumetric signal to cross escalation threshold.",
        "Branch B 1s periodicity bypass + wired bytes_s channel + Tier-1 stealth feature emphasis.",
    ),
    "zero_string_attack": (
        "Attack window contained zero DNS/HTTP/TLS strings, leaving Modality 2 [ABSENT] and relying on Conn+Image.",
        "Structured modality dropout (m=[1,0,1]) + Stage-1 [z_conn || z_img] kNN immune to string blackouts.",
    ),
    "mixed_window_ambiguity": (
        "Host-window mixed benign and attack connections (0 < attack_fraction < 0.9), blurring single-label boundaries.",
        "Documented in excluded_ambiguous audit; bounded analyst feedback reservoir (<= 400 items) in SOC loop.",
    ),
    "threshold_calibration_boundary": (
        "Calibrated probability fell within 0.15 of operating thresholds (theta or tau_m) without view disagreement.",
        "L2 Bias+Temperature prior-shift recovery (D-CAL-PRIOR) + release-seed S1 asymmetric cost tuning.",
    ),
    "cross_network_benign_fp": (
        "Zero-shot cross-network benign window (CIC-IDS2017 / UWF) escalated under enterprise topology/service shift.",
        "Site-local benign calibration (trilens calibrate-site) + enterprise traffic allowlist rules.",
    ),
    "cross_network_missed_attack": (
        "Zero-shot cross-network attack window (CIC-IDS2017 / UWF) missed with Modality 2 [ABSENT] under NAT/domain shift.",
        "Directionality-preserving --local-nets + Stage-1 kNN + wired bytes_s / upload-asymmetry features.",
    ),
    "cross_network_wrong_family": (
        "Zero-shot cross-network attack caught as malicious but mapped to wrong TON_IoT closed-set family.",
        "Require abstention to anomalous when unseen attack family confidence falls below tau_m or OOD fires.",
    ),
    "other_model_error": (
        "Residual non-boundary misclassification not attributable to view disagreement, HTTP shift, text, OOD, or sparse telemetry.",
        "Track via 6-signal production drift monitor + bounded analyst feedback reservoir (<= 400 items).",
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
    reason: str = "",
    d_traffic: float = 0.0,
    d_text: float = float("nan"),
    q_text: float = float("nan"),
    q_text_adj: float = float("nan"),
    q_traffic: float = 0.0,
) -> str | None:
    """Return the trigger-accurate mutually exclusive failure category for one window, or ``None`` if correct."""
    is_missed_attack = (y_true != 0) and (verdict == "normal")
    is_benign_fp = (y_true == 0) and (verdict != "normal")
    is_wrong_family = (verdict == "malicious") and ((y_true == UNKNOWN) or (family_pred != y_true))
    if not (is_missed_attack or is_benign_fp or is_wrong_family):
        return None

    # 1. Cross-network splits separated cleanly into benign FP vs missed attack vs wrong-family (T1-4)
    if split in ("cic2017", "uwf_zeekdata24"):
        if is_benign_fp:
            return "cross_network_benign_fp"
        if is_missed_attack:
            return "cross_network_missed_attack"
        return "cross_network_wrong_family"

    # 2. Benign FPs strictly classified by their ACTUAL escalation trigger (0 misdiagnosed buckets!)
    if is_benign_fp:
        if reason == "ood_knn":
            return "ood_knn_fp"
        tau_hi = float(getattr(th, "tau_text_high", OFF))
        tau_space = str(getattr(th, "tau_text_high_space", "raw"))
        q_hi_score = q_text if (tau_space == "raw" and np.isfinite(q_text)) else q_text_adj
        traffic_triggered = np.isfinite(d_traffic) and d_traffic >= float(th.delta_traffic)
        text_triggered = (
            n_strings > 0
            and (
                reason == "text_high_conf"
                or (np.isfinite(q_hi_score) and q_hi_score >= tau_hi)
                or (
                    np.isfinite(d_text)
                    and d_text >= float(th.delta_text)
                    and np.isfinite(q_text_adj)
                    and q_text_adj > q_traffic
                )
            )
        )
        if text_triggered and not traffic_triggered:
            return "benign_text_fp"
        if dominant_service == "http":
            return "heldout_http_shift"
        if reason == "views_disagree" or traffic_triggered:
            return "benign_traffic_disagreement"
        if abs(p_normal - th.theta) <= 0.15:
            return "threshold_calibration_boundary"
        return "other_model_error"

    # 3. Attack errors (missed attack or wrong-family malicious)
    if attack_fraction is not None and 0.0 < attack_fraction < 0.9:
        return "mixed_window_ambiguity"
    if is_missed_attack and reason == "tier1_filtered":
        return "tier1_missed_attack"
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
    """Categorize 100% of errors on ``ws`` into mutually exclusive buckets sorted descending by count."""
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
        r_i = str(sb.reason[i])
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
            reason=r_i,
            d_traffic=float(sb.d_traffic[i]),
            d_text=float(sb.d_text[i]),
            q_text=float(sb.q_text[i]),
            q_text_adj=float(sb.q_text_adj[i]),
            q_traffic=float(sb.q_traffic[i]),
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
    # Sort descending by count so the #1 error bucket is ALWAYS first
    rows.sort(key=lambda r: (-int(r["count"]), str(r["category"])))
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


def _load_committed_sealed_taxonomy(
    path: Path,
) -> tuple[list[dict[str, object]], dict[str, int] | None]:
    """Read committed ``sealed_test`` rows/summary from ``failure_taxonomy.json`` without touching raw data."""
    if not path.is_file():
        return [], None
    try:
        import json

        doc = json.loads(path.read_text(encoding="utf-8"))
        rows = [
            dict(r)
            for r in doc.get("rows", [])
            if isinstance(r, dict) and r.get("split") == "sealed_test"
        ]
        summary = (doc.get("split_summaries") or {}).get("sealed_test")
        if rows and isinstance(summary, dict):
            return rows, {str(k): int(v) for k, v in summary.items()}
    except Exception as exc:
        logger.bind(path=path.as_posix(), error=str(exc)).warning("could not reuse committed sealed_test taxonomy")
    return [], None


def run_failure_taxonomy(
    cfg: Config,
    *,
    scorer: Scorer | None = None,
    th: Thresholds | None = None,
    va: WindowSet | None = None,
    te: WindowSet | None = None,
    cic_ws: WindowSet | None = None,
    include_sealed: bool = False,
) -> dict[str, object]:
    """Build 100%-coverage failure taxonomy across dev/report/cross-network splits -> ``outputs/eval/failure_taxonomy.{csv,json}``.

    By default ``include_sealed=False`` so ordinary ``just evaluate`` / ``trilens failure-taxonomy`` NEVER reads
    ``sealed_test``; committed ``sealed_test`` rows from ``outputs/eval/failure_taxonomy.json`` are preserved
    verbatim and marked ``reused_committed_sealed``. Pass ``include_sealed=True`` only under explicit opt-in
    frozen reproduction (``just evaluate-repro-sealed``).
    """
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

    out_dir = cfg.paths.outputs / "eval"
    reused_sealed_rows: list[dict[str, object]] = []
    reused_sealed_summary: dict[str, int] | None = None
    sealed_status = "skipped"

    if include_sealed:
        receipt_p = out_dir / "sealed_receipt.json"
        if receipt_p.is_file():
            try:
                ok, _ = verify_sealed_receipt(cfg)
                if ok:
                    sealed = load_windows(
                        cfg, ("sealed_test",), purpose="failure-taxonomy-sealed-repro", check_clean_tree=False
                    )
                    splits_to_eval.append(("sealed_test", sealed))
                    sealed_status = "recomputed_sealed"
            except (ReceiptMismatchError, Exception) as exc:
                logger.bind(error=str(exc)).warning("skipping sealed_test in failure_taxonomy")
    else:
        reused_sealed_rows, reused_sealed_summary = _load_committed_sealed_taxonomy(
            out_dir / "failure_taxonomy.json"
        )
        if reused_sealed_rows and reused_sealed_summary is not None:
            sealed_status = "reused_committed_sealed"

    all_rows: list[dict[str, object]] = []
    split_summaries: dict[str, dict[str, int]] = {}
    for split_name, ws in splits_to_eval:
        sb = score_window_set(scorer, ws, th, cfg)
        rows_s, summary_s = categorize_split_errors(split_name, ws, sb, th)
        all_rows.extend(rows_s)
        split_summaries[split_name] = summary_s

    if reused_sealed_rows and reused_sealed_summary is not None:
        all_rows.extend(reused_sealed_rows)
        split_summaries["sealed_test"] = reused_sealed_summary

    amb_audit = _audit_excluded_ambiguous(cfg)
    _write_csv(out_dir / "failure_taxonomy.csv", all_rows)
    payload = stamp(
        cfg,
        rows=all_rows,
        split_summaries=split_summaries,
        sealed_status=sealed_status,
        sealed_test_touched=bool(sealed_status == "recomputed_sealed"),
        excluded_ambiguous_audit=amb_audit,
    )
    write_json(out_dir / "failure_taxonomy.json", payload)
    logger.bind(rows=len(all_rows), splits=list(split_summaries), sealed_status=sealed_status).info(
        "failure taxonomy complete"
    )
    return payload
