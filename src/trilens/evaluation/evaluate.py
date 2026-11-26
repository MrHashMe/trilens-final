"""`trilens evaluate`, `trilens evaluate-all` & `trilens evaluate-final`: core + cross-dataset evaluation.

Thresholds and calibrators come strictly from ``configs/thresholds.json`` (fitted on validation/LOFO only).
Before final freeze, ``sealed_test`` and ``UWF-ZeekData24`` are never read here (enforced by ``SealedSplitError``
and ``DirtyTreeError``). After an approved clean-tree unseal writes ``outputs/eval/sealed_receipt.json``,
plain ``just evaluate`` verifies the receipt hashes byte-for-byte and runs in ``frozen_reproduction`` mode,
logging grader reads to gitignored ``logs/repro_access.jsonl`` so committed ``outputs/test_access.jsonl`` stays
immutable (Spec §4.6).
"""

import inspect
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
from loguru import logger  # noqa: E402
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score  # noqa: E402

from trilens.data import cic, uwf, windows  # noqa: E402
from trilens.data.dataset import (  # noqa: E402
    UNKNOWN,
    ReceiptMismatchError,
    SealedSplitError,
    SealMode,
    WindowSet,
    classes,
    load_windows,
    require_sealed_access,
    verify_sealed_receipt,
    window_set,
    write_sealed_receipt,
)
from trilens.data.ledger import Ledger  # noqa: E402
from trilens.data.traffic_image import load_traffic_images  # noqa: E402
from trilens.data.zeek import split_rejects  # noqa: E402
from trilens.evaluation import baselines as bl  # noqa: E402
from trilens.evaluation.bootstrap import cluster_bootstrap, paired_difference  # noqa: E402
from trilens.evaluation.calibration import (  # noqa: E402
    CalibrationFit,
    ece_table,
    nll_score,
    recover_unshifted_logits,
    reliability_diagram,
    reliability_diagram_all_views,
    softmax,
)
from trilens.evaluation.costs import (  # noqa: E402
    naive_baseline_decisions,
    reoptimized_cost_sensitivity_rows,
    selective_risk_coverage_sweep,
    window_costs_v2,
)
from trilens.evaluation.metrics import ood_auroc_comparators, safe_ci_dict  # noqa: E402
from trilens.evaluation.results import EvaluationResult, Interval  # noqa: E402
from trilens.evaluation.scoring import score_window_set  # noqa: E402
from trilens.models.ood import energy_score  # noqa: E402
from trilens.pipeline.triage import (  # noqa: E402
    NO_FAMILY,
    OFF,
    Scorer,
    Thresholds,
    _largest_threshold,
    decide,
    load_thresholds,
    operating_point,
    prior_adjusted_logits,
)
from trilens.utils.config import Config  # noqa: E402
from trilens.utils.provenance import ReleaseManifest, stamp, write_json  # noqa: E402
from trilens.utils.resources import peak_rss_mb  # noqa: E402

# ---------------------------------------------------------------- metric functions over an index subset


def _macro_f1(y: np.ndarray, pred: np.ndarray, n_cls: int):  # noqa: ANN202
    def f(idx: np.ndarray) -> float:
        k = idx[y[idx] != UNKNOWN]
        return (
            float(f1_score(y[k], pred[k], average="macro", labels=list(range(n_cls)), zero_division=0))
            if len(k)
            else np.nan
        )

    return f


def _rate(mask: np.ndarray, hit: np.ndarray):  # noqa: ANN202
    def f(idx: np.ndarray) -> float:
        m = mask[idx]
        return float(hit[idx][m].mean()) if m.any() else np.nan

    return f


def _auroc(pos: np.ndarray, neg: np.ndarray, score: np.ndarray):  # noqa: ANN202
    def f(idx: np.ndarray) -> float:
        p, n = pos[idx], neg[idx]
        if not p.any() or not n.any():
            return np.nan
        sel = p | n
        return float(roc_auc_score(p[sel], score[idx][sel]))

    return f


def _cost(per: np.ndarray):  # noqa: ANN202
    def f(idx: np.ndarray) -> float:
        return float(per[idx].mean() * 1000.0)

    return f


def _host_hour_clusters(ws: WindowSet, cfg: Config) -> np.ndarray:
    hour = (ws.meta["slot"] * cfg.data.window_seconds // 3600).cast(pl.String)
    return (ws.meta["orig_h"] + "|" + hour).to_numpy()


def _text_max_length(cfg: Config) -> int:
    if cfg.text.production_backbone == "minilm":
        return int(cfg.text.max_length)
    return int(cfg.finetune.max_length)


# ---------------------------------------------------------------- systems & HGB helper


def _ci_or_none(
    fn,  # noqa: ANN001
    clusters: np.ndarray,
    n_resamples: int,
    seed: int,
    level: float,
) -> dict[str, float] | None:
    """Cluster-bootstrap interval dict, returning ``None`` (unavailable) when point estimate is non-finite."""
    p, lo, hi = cluster_bootstrap(fn, clusters, n_resamples, seed, level)
    return safe_ci_dict(p, lo, hi, digits=None, value_key="value")


def _system_metrics(
    cfg: Config,
    name: str,
    te: WindowSet,
    probs: np.ndarray,
    decision: tuple[np.ndarray, ...],
    ood_score: np.ndarray | None,
    clusters: np.ndarray,
    *,
    pred_override: np.ndarray | None = None,
) -> dict[str, object]:
    """All window-level metrics of one system with cluster-bootstrap 95% intervals (both S1 primary & S0 literal)."""
    ev = cfg.evaluation
    n_cls = probs.shape[1]
    y = te.y
    verdict, family = decision[0], decision[-1]
    group = (
        te.meta["group"].to_numpy() if "group" in te.meta.columns else np.full(len(y), "normal", dtype=object)
    )
    benign = y == 0
    unknown = y == UNKNOWN
    known_attack = y > 0
    heldout_service = group == f"normal:{cfg.data.heldout_service}"
    pred = pred_override if pred_override is not None else probs.argmax(1)
    escalated = verdict != "normal"
    in_dist = ~unknown

    def ci(fn) -> dict[str, float] | None:  # noqa: ANN001
        return _ci_or_none(fn, clusters, ev.bootstrap_resamples, cfg.seed, ev.ci_level)

    c_s1 = window_costs_v2(cfg.cost_scenarios.S1, y, verdict, family)
    c_s0 = window_costs_v2(cfg.cost_scenarios.S0, y, verdict, family)
    c_primary = (
        c_s1
        if cfg.cost_scenarios.primary == "S1"
        else window_costs_v2(cfg.cost_scenarios.get(), y, verdict, family)
    )

    out: dict[str, object] = {
        "system": name,
        "known_macro_f1": ci(_macro_f1(y, pred, n_cls)),
        "unknown_to_normal_leakage": ci(_rate(unknown, verdict == "normal")),
        "benign_false_escalation": ci(_rate(benign, escalated)),
        "heldout_service_false_escalation": ci(_rate(heldout_service, escalated)),
        "known_attack_missed": ci(_rate(known_attack, verdict == "normal")),
        "unknown_named_as_known_family": ci(_rate(unknown, verdict == "malicious")),
        "known_attack_named_correctly": ci(_rate(known_attack, family == y)),
        "cost_per_1000": ci(_cost(c_primary)),
        "cost_s1_per_1000": ci(_cost(c_s1)),
        "cost_s0_per_1000": ci(_cost(c_s0)),
        "escalations_per_1000": ci(lambda idx: float(escalated[idx].mean() * 1000.0)),
    }
    if ood_score is not None and unknown.any() and in_dist.any():
        ood_iv = ci(_auroc(unknown, in_dist, ood_score))
        if ood_iv is not None:
            out["ood_auroc_heldout"] = ood_iv
    out["verdicts"] = {v: int((verdict == v).sum()) for v in ("normal", "malicious", "anomalous")}
    return out


def _no_views(n: int) -> tuple[np.ndarray, list[list[str]]]:
    return np.full(n, np.nan), [[] for _ in range(n)]


def _open_world_with_thresholds(
    cfg: Config, p_va: np.ndarray, y_va: np.ndarray, p_te: np.ndarray
) -> tuple[tuple[np.ndarray, ...], float, float]:
    """Single-view system: its own ``(theta, tau_m)`` chosen on validation by the same procedure under S1."""
    s_va, r_va = _no_views(len(p_va))
    theta, tau_m, _ = operating_point(
        p_va,
        y_va,
        s_va,
        r_va,
        cfg.pipeline.benign_false_escalation_budget,
        0.0,
        cfg.evaluation,
        costs=cfg.cost_scenarios.get(),
    )
    dec_params = inspect.signature(decide).parameters
    op_params = inspect.signature(operating_point).parameters
    # Keep _open_world decision consistent with operating_point's benign budget calculation
    req_argmax = bool(cfg.triage.require_normal_argmax) if "require_normal_argmax" in op_params else False
    extra = {"require_normal_argmax": req_argmax} if "require_normal_argmax" in dec_params else {}
    return decide(p_te, *_no_views(len(p_te)), theta, tau_m, OFF, **extra), float(theta), float(tau_m)


def _open_world(cfg: Config, p_va: np.ndarray, y_va: np.ndarray, p_te: np.ndarray) -> tuple[np.ndarray, ...]:
    """Single-view system: its own (theta, tau_m) chosen on validation by the same code as TriLens under primary S1."""
    dec, _, _ = _open_world_with_thresholds(cfg, p_va, y_va, p_te)
    return dec


def _max_prob_rule(
    cfg: Config, p_va: np.ndarray, y_va: np.ndarray, p_te: np.ndarray
) -> tuple[np.ndarray, ...]:
    """The proposal's original baseline rule: argmax class, abstain (anomalous) when max probability < tau."""
    benign = y_va == 0
    base = benign & (p_va.argmax(1) != 0)
    allowed = int(np.floor(cfg.pipeline.benign_false_escalation_budget * benign.sum())) - int(base.sum())
    tau = _largest_threshold(p_va.max(1)[benign & ~base], allowed)
    top = p_te.argmax(1)
    verdict = np.where(top == 0, "normal", "malicious").astype(object)
    low = p_te.max(1) < tau
    verdict[low] = "anomalous"
    family = np.where(verdict == "malicious", top, NO_FAMILY)
    return verdict, family


def _fit_hgb_bundle(
    cfg: Config,
    tr: WindowSet,
    va: WindowSet,
    ledger: Ledger,
    n_cls: int,
) -> tuple[object, CalibrationFit, np.ndarray, np.ndarray]:
    """Fit ledger-verified HGB once on ``tr`` and calibrate on ``va`` with TriLens's exact cluster-CV calibrator."""
    x_tr = bl.window_aggregates(tr)
    x_va = bl.window_aggregates(va)
    tr_ids = tr.meta["window_id"].to_list()
    model = bl.fit_hgb(x_tr, tr.y, cfg.seed, ledger=ledger, ids=tr_ids)
    va_clusters = _host_hour_clusters(va, cfg)
    cal = bl.calibrate_hgb(
        model,
        x_va,
        va.y,
        tr.y,
        n_cls,
        clusters_va=va_clusters,
        l2_bias=cfg.calibration.l2_bias,
        cv_folds=cfg.calibration.cv_folds,
        ece_bins=cfg.calibration.ece_bins,
        max_ece_regression=cfg.calibration.max_ece_regression,
    )
    p_va_raw = bl.proba_full(model, x_va, n_cls)
    p_va_cal = bl.calibrated_hgb_proba(model, x_va, n_cls, cal)
    return model, cal, p_va_raw, p_va_cal


def _cross_dataset_hgb_baselines(
    cfg: Config,
    ws_target: WindowSet,
    hgb_model: object,
    hgb_cal: CalibrationFit,
    p_va_cal: np.ndarray,
    y_va: np.ndarray,
    n_cls: int,
    *,
    p_va_raw: np.ndarray | None = None,
) -> dict[str, dict[str, object]]:
    """Run Frozen Raw & Calibrated HGB (same-proc and max-prob) on a cross-dataset WindowSet (CIC / UWF)."""
    x_t = bl.window_aggregates(ws_target)
    p_t_cal = bl.calibrated_hgb_proba(hgb_model, x_t, n_cls, hgb_cal)  # type: ignore[arg-type]
    ben = ws_target.y == 0
    atk = ws_target.y != 0
    unk = ws_target.y == UNKNOWN

    def _summarize(p_eval: np.ndarray, dec: tuple[np.ndarray, ...]) -> dict[str, object]:
        v, f = dec[0], dec[-1]
        ood_msp = 1.0 - p_eval.max(1)
        q_atk = 1.0 - p_eval[:, 0]
        ood_comp = ood_auroc_comparators(ws_target.y, ood_msp, digits=4)
        return {
            "benign_false_escalation": round(float((v[ben] != "normal").mean()), 4) if ben.any() else None,
            "attack_detection_rate": round(float((v[atk] != "normal").mean()), 4) if atk.any() else None,
            "attack_to_normal_leakage": round(float((v[atk] == "normal").mean()), 4) if atk.any() else None,
            "unseen_to_normal_leakage": round(float((v[unk] == "normal").mean()), 4) if unk.any() else None,
            "attack_vs_benign_auroc": (
                round(float(roc_auc_score(atk, q_atk)), 4) if (atk.any() and ben.any()) else None
            ),
            "ood_auroc_attack_vs_benign": (
                round(float(roc_auc_score(atk, ood_msp)), 4) if (atk.any() and ben.any()) else None
            ),
            **ood_comp,
            "cost_s1_per_1000": round(
                float(window_costs_v2(cfg.cost_scenarios.S1, ws_target.y, v, f).mean() * 1000.0), 2
            ),
            "cost_s0_per_1000": round(
                float(window_costs_v2(cfg.cost_scenarios.S0, ws_target.y, v, f).mean() * 1000.0), 2
            ),
            "verdicts": {lbl: int((v == lbl).sum()) for lbl in ("normal", "malicious", "anomalous")},
        }

    out: dict[str, dict[str, object]] = {
        "calibrated_hgb_same_proc": _summarize(p_t_cal, _open_world(cfg, p_va_cal, y_va, p_t_cal)),
        "calibrated_hgb_max_prob": _summarize(p_t_cal, _max_prob_rule(cfg, p_va_cal, y_va, p_t_cal)),
    }
    if p_va_raw is not None:
        p_t_raw = bl.proba_full(hgb_model, x_t, n_cls)  # type: ignore[arg-type]
        out["raw_hgb_same_proc"] = _summarize(p_t_raw, _open_world(cfg, p_va_raw, y_va, p_t_raw))
        out["raw_hgb_max_prob"] = _summarize(p_t_raw, _max_prob_rule(cfg, p_va_raw, y_va, p_t_raw))
    return out


# ---------------------------------------------------------------- per-model calibration helper (T1-5)


def _eval_multiclass_calibration(
    logits: np.ndarray,
    probs_after: np.ndarray,
    y_known: np.ndarray,
    cal_dict: dict[str, object] | None,
    ece_bins: int,
) -> tuple[
    dict[str, object], dict[str, tuple[float, pl.DataFrame]], dict[str, tuple[pl.DataFrame, pl.DataFrame]]
]:
    """Separate Raw vs Analytical Prior-Only Recovery vs Prior+Bias/Temp test ECE (width & mass) and NLL."""
    p_raw = softmax(logits, 1.0)
    tau_la = float((cal_dict or {}).get("tau_la", 0.0))
    log_prior = (cal_dict or {}).get("log_prior")
    class_weights = (cal_dict or {}).get("class_weights")
    if (tau_la > 0.0 and log_prior is not None) or (tau_la == 0.0 and class_weights is not None):
        z_prior = recover_unshifted_logits(
            logits,
            log_prior=log_prior if tau_la > 0.0 else None,  # type: ignore[arg-type]
            tau_la=tau_la,
            class_weights=class_weights if tau_la == 0.0 else None,  # type: ignore[arg-type]
        )
    else:
        z_prior = np.asarray(logits, dtype=np.float64)
    p_prior = softmax(z_prior, 1.0)

    stages_summary: dict[str, object] = {"items": int(len(y_known))}
    plot_stages: dict[str, tuple[float, pl.DataFrame]] = {}
    csv_tables: dict[str, tuple[pl.DataFrame, pl.DataFrame]] = {}
    for key, label, probs in (
        ("raw", "Raw", p_raw),
        ("prior_only", "Prior-only", p_prior),
        ("after", "Prior+Bias/T", probs_after),
    ):
        conf = probs.max(1)
        corr = probs.argmax(1) == y_known
        ew, tw = ece_table(conf, corr, ece_bins, "width")
        em, tm = ece_table(conf, corr, ece_bins, "mass")
        stages_summary[key] = {
            "ece_equal_width": round(float(ew), 6),
            "ece_equal_mass": round(float(em), 6),
            "nll": round(float(nll_score(probs, y_known)), 6),
            "bin_counts_width": [int(c) for c in tw["count"].to_list()],
        }
        plot_stages[label] = (float(ew), tw)
        csv_tables[key] = (tw, tm)
    return stages_summary, plot_stages, csv_tables


def _eval_binary_text_calibration(
    raw_logits: np.ndarray,
    y_bin: np.ndarray,
    text_temperature: float,
    text_bias: float,
    ece_bins: int,
) -> tuple[
    dict[str, object], dict[str, tuple[float, pl.DataFrame]], dict[str, tuple[pl.DataFrame, pl.DataFrame]]
]:
    """Evaluate Raw vs Binary (T_text, b_text) test calibration on ``strings.parquet`` test split."""
    z = np.asarray(raw_logits, dtype=np.float64)
    y_arr = np.asarray(y_bin, dtype=np.float64)
    p_raw = 1.0 / (1.0 + np.exp(-np.clip(z, -40.0, 40.0)))
    p_after = 1.0 / (1.0 + np.exp(-np.clip(z / float(text_temperature) + float(text_bias), -40.0, 40.0)))

    stages_summary: dict[str, object] = {"items": int(len(y_arr))}
    plot_stages: dict[str, tuple[float, pl.DataFrame]] = {}
    csv_tables: dict[str, tuple[pl.DataFrame, pl.DataFrame]] = {}
    for key, label, probs in (("raw", "Raw", p_raw), ("after", "Prior+Bias/T", p_after)):
        conf = np.maximum(probs, 1.0 - probs)
        corr = (probs >= 0.5) == (y_arr >= 0.5)
        ew, tw = ece_table(conf, corr, ece_bins, "width")
        em, tm = ece_table(conf, corr, ece_bins, "mass")
        nll = float(
            -(
                y_arr * np.log(np.clip(probs, 1e-12, 1.0))
                + (1.0 - y_arr) * np.log(np.clip(1.0 - probs, 1e-12, 1.0))
            ).mean()
        )
        stages_summary[key] = {
            "ece_equal_width": round(float(ew), 6),
            "ece_equal_mass": round(float(em), 6),
            "nll": round(nll, 6),
            "bin_counts_width": [int(c) for c in tw["count"].to_list()],
        }
        plot_stages[label] = (float(ew), tw)
        csv_tables[key] = (tw, tm)
    return stages_summary, plot_stages, csv_tables


# ---------------------------------------------------------------- figures


def _released_epoch(cfg: Config, name: str, df: pl.DataFrame) -> float | None:
    """CSV epoch of the released checkpoint: its manifest name carries the step (text) or the epoch (conn)."""
    path = cfg.paths.checkpoints / "release" / "manifest.json"
    entry = (
        getattr(ReleaseManifest.model_validate_json(path.read_text(encoding="utf-8")), name, None)
        if path.exists()
        else None
    )
    if entry is None:
        return None
    col = "step" if "-step" in entry.selected_from else "epoch"
    m = re.search(rf"{col}(\d+)", entry.selected_from)
    hit = df.filter(pl.col(col) == int(m[1]))["epoch"] if (m and col in df.columns) else []
    return float(hit[0]) if len(hit) else None


def learning_curves(cfg: Config) -> None:
    """Train/validation curves from the per-epoch CSVs, release dashed (outputs/figures/learning_curves.png)."""
    candidates = ("conn", "image", "text", "fusion")
    runs = [(n, cfg.paths.outputs / "training" / f"{n}_epochs.csv") for n in candidates]
    runs = [(n, pl.read_csv(p)) for n, p in runs if p.exists()]
    if not runs:
        return
    fig, axes = plt.subplots(len(runs), 2, figsize=(8.2, 2.3 * len(runs)), squeeze=False)
    for i, (name, df) in enumerate(runs):
        rel = _released_epoch(cfg, name, df)
        ax = axes[i, 0]
        if "train_loss" in df.columns:
            ax.plot(df["epoch"], df["train_loss"], "o-", ms=3.5, lw=1.5, label="train loss")
        if "val_loss" in df.columns:
            ax.plot(df["epoch"], df["val_loss"], "s-", ms=3.5, lw=1.5, label="val loss")
        ax.set(xlabel="epoch", ylabel="loss", title=f"{name}: loss")
        ax.grid(alpha=0.25)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if rel is not None:
            ax.axvline(rel, color="0.35", ls="--", lw=1.2, label=f"released (ep {rel:g})")
        ax.legend(fontsize=8)
        ax = axes[i, 1]
        for m in [c for c in df.columns if c.startswith("val_") and c != "val_loss"]:
            ax.plot(df["epoch"], df[m], "o-", ms=3.5, lw=1.5, label=m)
        ax.set(xlabel="epoch", ylabel="metric", title=f"{name}: validation metrics", ylim=(0, 1.04))
        ax.grid(alpha=0.25)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if rel is not None:
            ax.axvline(rel, color="0.35", ls="--", lw=1.2)
        ax.legend(fontsize=7.5)
    fig.tight_layout()
    path = cfg.paths.outputs / "figures" / "learning_curves.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


# ---------------------------------------------------------------- cross-dataset zero-shot: CIC-IDS2017


def _load_cic_window_set(cfg: Config, *, floor_1s: bool = False) -> WindowSet | None:
    """Load CIC-IDS2017 windows (native us or 1s-floored for timestamp parity check); 0 ledger items."""
    proc = cfg.paths.processed
    names = classes(cfg)
    if not floor_1s and (proc / "cic_windows.parquet").is_file() and (proc / "cic_events.parquet").is_file():
        meta = pl.read_parquet(proc / "cic_windows.parquet").sort("window_id")
        ev = pl.read_parquet(proc / "cic_events.parquet").sort("window_id", "pos")
        rasters = series = peaks = None
        if (proc / "cic_traffic_images.npz").is_file():
            imgs = load_traffic_images(proc / "cic_traffic_images.npz", meta["window_id"].to_list())
            rasters, series, peaks = imgs.rasters, imgs.series, imgs.periodicity_peak
    else:
        try:
            files = cic.cic_files(cfg.paths.raw_cic2017)
        except FileNotFoundError:
            return None
        df, _ = cic.load_cic_zeek(files, local_nets=cfg.data.cic_local_networks, floor_1s=floor_1s)
        df = df.filter(pl.col("local_orig"))
        meta, ev, imgs = windows.build_windows_with_images(df, cfg.data)
        rasters, series, peaks = imgs.rasters, imgs.series, imgs.periodicity_peak

    clean_meta = meta.filter(pl.col("category").is_in(["normal", "attack"])).sort("window_id")
    if clean_meta.height == 0:
        return None
    wids = clean_meta["window_id"].to_list()
    clean_ev = ev.filter(pl.col("window_id").is_in(wids)).sort("window_id", "pos")
    if rasters is not None and len(wids) != meta.height:
        idx_map = {wid: i for i, wid in enumerate(meta["window_id"].to_list())}
        sel = np.array([idx_map[wid] for wid in wids], dtype=np.int64)
        rasters = np.ascontiguousarray(rasters[sel], dtype=np.float32)
        series = np.ascontiguousarray(series[sel], dtype=np.float32) if series is not None else None
        peaks = np.ascontiguousarray(peaks[sel], dtype=np.float32) if peaks is not None else None

    y = np.array(
        [
            0
            if cat == "normal"
            else (
                names.index(mapped) if (mapped := cic.CIC_TO_KNOWN_TONIOT.get(str(fam))) in names else UNKNOWN
            )
            for cat, fam in clean_meta.select("category", "family").iter_rows()
        ],
        dtype=np.int64,
    )
    return window_set(
        clean_meta,
        clean_ev,
        cfg.data.cic_local_networks,
        y,
        rasters=rasters,
        series=series,
        periodicity_peak=peaks,
    )


def evaluate_cic2017(
    cfg: Config,
    scorer: Scorer,
    th: Thresholds,
    *,
    ws_us: WindowSet | None = None,
    hgb_bundle: tuple[object, CalibrationFit, np.ndarray, np.ndarray] | None = None,
    y_va: np.ndarray | None = None,
) -> dict[str, object] | None:
    """Zero-shot cross-network evaluation on CIC-IDS2017 + Calibrated HGB baseline + 1s parity (0 ledger items)."""
    ws_us = ws_us if ws_us is not None else _load_cic_window_set(cfg, floor_1s=False)
    if ws_us is None:
        return None
    sb_us = score_window_set(scorer, ws_us, th, cfg)
    ben = ws_us.y == 0
    atk = ws_us.y != 0
    unk = ws_us.y == UNKNOWN
    ood_us = sb_us.ood_distance if scorer.knn is not None else sb_us.ood_energy

    per_fam: dict[str, dict[str, object]] = {}
    fams = ws_us.meta["family"].fill_null("normal").to_numpy()
    for fam in sorted(set(fams.tolist())):
        m = fams == fam
        per_fam[str(fam)] = {
            "windows": int(m.sum()),
            "escalated_rate": float((sb_us.verdict[m] != "normal").mean()),
            "normal": int((sb_us.verdict[m] == "normal").sum()),
            "malicious": int((sb_us.verdict[m] == "malicious").sum()),
            "anomalous": int((sb_us.verdict[m] == "anomalous").sum()),
        }

    # Raw & Calibrated HGB zero-shot baselines (T2-3 / H8 post-hoc diagnostic)
    baselines_cic: dict[str, dict[str, object]] = {}
    try:
        names = classes(cfg)
        if hgb_bundle is None or y_va is None:
            tr_w = load_windows(cfg, ("train",), purpose="cic-hgb-fit")
            va_w = load_windows(cfg, ("val",), purpose="cic-hgb-cal")
            led = Ledger(cfg.paths.outputs / "ledger.json", cfg.ledger)
            hgb_m, hgb_c, p_va_r, p_va_c = _fit_hgb_bundle(cfg, tr_w, va_w, led, len(names))
            yv = va_w.y
        else:
            hgb_m, hgb_c, p_va_r, p_va_c = hgb_bundle
            yv = y_va
        baselines_cic = _cross_dataset_hgb_baselines(
            cfg, ws_us, hgb_m, hgb_c, p_va_c, yv, len(names), p_va_raw=p_va_r
        )
    except Exception as exc:
        logger.bind(error=str(exc)).warning("CIC-IDS2017 HGB baselines skipped")

    # Record exact excluded mixed/ambiguous CIC-IDS2017 windows (H8 transparency)
    cic_excluded_mixed = 0
    cic_excluded_by_fam: dict[str, int] = {}
    cic_meta_path = cfg.paths.processed / "cic_windows.parquet"
    if cic_meta_path.is_file():
        cic_all = pl.read_parquet(cic_meta_path)
        cic_amb = cic_all.filter(~pl.col("category").is_in(["normal", "attack"]))
        cic_excluded_mixed = int(cic_amb.height)
        for r in cic_amb.group_by("family").len().sort("family").iter_rows(named=True):
            cic_excluded_by_fam[str(r["family"] or "unknown")] = int(r["len"])

    parity_res: dict[str, object] = {"tested": False}
    try:
        ws_1s = _load_cic_window_set(cfg, floor_1s=True)
        if ws_1s is not None and len(ws_1s) == len(ws_us):
            sb_1s = score_window_set(scorer, ws_1s, th, cfg)
            flip_rate = float((sb_us.verdict != sb_1s.verdict).mean())
            parity_res = {
                "tested": True,
                "windows": len(ws_us),
                "verdict_flip_rate": flip_rate,
                "attack_recall_us": float((sb_us.verdict[atk] != "normal").mean())
                if atk.any()
                else float("nan"),
                "attack_recall_1s": float((sb_1s.verdict[atk] != "normal").mean())
                if atk.any()
                else float("nan"),
                "benign_fpr_us": float((sb_us.verdict[ben] != "normal").mean())
                if ben.any()
                else float("nan"),
                "benign_fpr_1s": float((sb_1s.verdict[ben] != "normal").mean())
                if ben.any()
                else float("nan"),
            }
    except Exception as exc:
        parity_res = {"tested": False, "error": str(exc)}

    ood_comp_cic = ood_auroc_comparators(ws_us.y, ood_us, digits=6)
    out = stamp(
        cfg,
        tier="B_reused_dev",
        dataset="CIC-IDS2017 (Zenodo doi:10.5281/zenodo.21469685, zero-shot, 0 ledger items)",
        windows=len(ws_us),
        cic_excluded_mixed_windows=cic_excluded_mixed,
        cic_excluded_mixed_by_family=cic_excluded_by_fam,
        benign_windows=int(ben.sum()),
        attack_windows=int(atk.sum()),
        unseen_family_windows=int(unk.sum()),
        hosts=int(ws_us.meta["orig_h"].n_unique()),
        benign_false_escalation=float((sb_us.verdict[ben] != "normal").mean()) if ben.any() else None,
        attack_detection_rate=float((sb_us.verdict[atk] != "normal").mean()) if atk.any() else None,
        attack_to_normal_leakage=float((sb_us.verdict[atk] == "normal").mean()) if atk.any() else None,
        unseen_to_normal_leakage=float((sb_us.verdict[unk] == "normal").mean()) if unk.any() else None,
        attack_vs_benign_auroc=float(roc_auc_score(atk, 1.0 - sb_us.probs_fused[:, 0]))
        if (atk.any() and ben.any())
        else None,
        ood_auroc_attack_vs_benign=float(roc_auc_score(atk, ood_us)) if (atk.any() and ben.any()) else None,
        attack_vs_benign_n_pos=int(atk.sum()),
        attack_vs_benign_n_neg=int(ben.sum()),
        **ood_comp_cic,
        cost_s1_per_1000=float(
            window_costs_v2(cfg.cost_scenarios.S1, ws_us.y, sb_us.verdict, sb_us.family).mean() * 1000.0
        ),
        cost_s0_per_1000=float(
            window_costs_v2(cfg.cost_scenarios.S0, ws_us.y, sb_us.verdict, sb_us.family).mean() * 1000.0
        ),
        per_family=per_fam,
        baselines=baselines_cic,
        timestamp_1s_vs_us_parity=parity_res,
    )
    write_json(cfg.paths.outputs / "eval" / "cic2017_eval.json", out)
    logger.bind(
        windows=len(ws_us),
        attack_recall=round(float(out["attack_detection_rate"]), 4)
        if out["attack_detection_rate"] is not None
        else None,
        benign_fpr=round(float(out["benign_false_escalation"]), 4)
        if out["benign_false_escalation"] is not None
        else None,
    ).info("CIC-IDS2017 zero-shot evaluation written")
    return out


# ---------------------------------------------------------------- sealed_test + UWF-ZeekData24 single-process freeze


def _evaluate_sealed_bundle(
    cfg: Config,
    scorer: Scorer,
    th: Thresholds,
    *,
    tr: WindowSet,
    va: WindowSet,
    ledger: Ledger,
    mode: SealMode,
) -> tuple[dict[str, object], dict[str, object] | None]:
    """Evaluate ``sealed_test`` and ``UWF-ZeekData24`` in one process (1 read each)."""
    out_dir = cfg.paths.outputs / "eval"
    names = classes(cfg)
    te_s = load_windows(
        cfg, ("sealed_test",), purpose=f"sealed-final-evaluation ({mode})", check_clean_tree=False
    )
    clusters = _host_hour_clusters(te_s, cfg)

    sb = score_window_set(scorer, te_s, th, cfg)
    sb_full = score_window_set(scorer, te_s, th, cfg, short_circuit_tier1=False)
    ood = sb.ood_distance if scorer.knn is not None else sb.ood_energy
    systems = [
        _system_metrics(
            cfg,
            "TriLens (tri-modal + Tier 0/1)",
            te_s,
            sb.probs_fused,
            (sb.verdict, sb.family),
            ood,
            clusters,
        )
    ]

    hgb_m, hgb_cal, p_va_raw, p_va_cal = _fit_hgb_bundle(cfg, tr, va, ledger, len(names))
    x_te = bl.window_aggregates(te_s)
    p_te_raw = bl.proba_full(hgb_m, x_te, len(names))  # type: ignore[arg-type]
    p_te_cal = bl.calibrated_hgb_proba(hgb_m, x_te, len(names), hgb_cal)  # type: ignore[arg-type]

    systems.append(
        _system_metrics(
            cfg,
            "HGB on window aggregates (same procedure)",
            te_s,
            p_te_raw,
            _open_world(cfg, p_va_raw, va.y, p_te_raw),
            1.0 - p_te_raw.max(1),
            clusters,
        )
    )
    systems.append(
        _system_metrics(
            cfg,
            "HGB + max-probability threshold (proposal literal)",
            te_s,
            p_te_raw,
            _max_prob_rule(cfg, p_va_raw, va.y, p_te_raw),
            1.0 - p_te_raw.max(1),
            clusters,
        )
    )
    systems.append(
        _system_metrics(
            cfg,
            "Calibrated HGB (same procedure)",
            te_s,
            p_te_cal,
            _open_world(cfg, p_va_cal, va.y, p_te_cal),
            1.0 - p_te_cal.max(1),
            clusters,
        )
    )
    systems.append(
        _system_metrics(
            cfg,
            "Calibrated HGB + max-probability threshold",
            te_s,
            p_te_cal,
            _max_prob_rule(cfg, p_va_cal, va.y, p_te_cal),
            1.0 - p_te_cal.max(1),
            clusters,
        )
    )

    known = te_s.y != UNKNOWN
    cal_sealed_per_model: dict[str, dict[str, object]] = {}
    cals = getattr(th, "calibrators", None) or {}
    for view_key, lg_arr, pr_arr in (
        ("conn", sb_full.logits_conn, sb_full.probs_conn),
        ("image", sb_full.logits_img, sb_full.probs_img),
        ("fusion", sb_full.logits_fused, sb_full.probs_fused),
    ):
        if lg_arr is None or pr_arr is None:
            continue
        summ, _, _ = _eval_multiclass_calibration(
            lg_arr[known], pr_arr[known], te_s.y[known], cals.get(view_key), cfg.evaluation.ece_bins
        )
        cal_sealed_per_model[view_key] = summ

    e_w, _ = ece_table(
        sb_full.probs_fused[known].max(1),
        sb_full.probs_fused[known].argmax(1) == te_s.y[known],
        cfg.evaluation.ece_bins,
        "width",
    )
    e_m, _ = ece_table(
        sb_full.probs_fused[known].max(1),
        sb_full.probs_fused[known].argmax(1) == te_s.y[known],
        cfg.evaluation.ece_bins,
        "mass",
    )
    sealed_out = stamp(
        cfg,
        split="sealed_test",
        mode=mode,
        windows=len(te_s),
        systems=systems,
        calibration={
            "fused_after": {"ece_equal_width": e_w, "ece_equal_mass": e_m, "items": int(known.sum())}
        },
        calibration_per_model=cal_sealed_per_model,
    )
    write_json(out_dir / "sealed_metrics.json", sealed_out)

    # UWF-ZeekData24 (conn + image active, Text = [ABSENT])
    uwf_paths = sorted(cfg.paths.raw_uwf.glob("*.csv")) + sorted(cfg.paths.raw_uwf.glob("*.parquet"))
    uwf_out: dict[str, object] | None = None
    if uwf_paths:
        raw_uwf = uwf.scan_uwf(
            uwf_paths,
            cfg=cfg,
            purpose=f"uwf-final-evaluation ({mode})",
            check_clean_tree=False,
        ).collect(engine="streaming")
        df_u, rej_u = split_rejects(raw_uwf, "uwf_zeekdata24")
        u_meta, u_ev, u_imgs = windows.build_windows_with_images(df_u, cfg.data)
        u_clean = u_meta.filter(pl.col("category").is_in(["normal", "attack"])).sort("window_id")
        if u_clean.height > 0:
            u_wids = u_clean["window_id"].to_list()
            u_ev_c = u_ev.filter(pl.col("window_id").is_in(u_wids)).sort("window_id", "pos")
            idx_map = {wid: i for i, wid in enumerate(u_imgs.window_ids)}
            sel = np.array([idx_map[wid] for wid in u_wids], dtype=np.int64)
            u_y = np.where(u_clean["category"].to_numpy() == "normal", 0, UNKNOWN).astype(np.int64)
            ws_u = window_set(
                u_clean,
                u_ev_c,
                cfg.data.local_networks,
                u_y,
                rasters=np.ascontiguousarray(u_imgs.rasters[sel], dtype=np.float32),
                series=np.ascontiguousarray(u_imgs.series[sel], dtype=np.float32),
                periodicity_peak=np.ascontiguousarray(u_imgs.periodicity_peak[sel], dtype=np.float32),
            )
            sb_u = score_window_set(scorer, ws_u, th, cfg)
            ben_u = ws_u.y == 0
            atk_u = ws_u.y != 0
            ood_u = sb_u.ood_distance if scorer.knn is not None else sb_u.ood_energy
            tactics = u_clean["family"].fill_null("benign").to_numpy()
            per_tactic = {
                str(t): {
                    "windows": int((tactics == t).sum()),
                    "escalated_rate": float((sb_u.verdict[tactics == t] != "normal").mean()),
                    "normal": int((sb_u.verdict[tactics == t] == "normal").sum()),
                    "malicious": int((sb_u.verdict[tactics == t] == "malicious").sum()),
                    "anomalous": int((sb_u.verdict[tactics == t] == "anomalous").sum()),
                }
                for t in sorted(set(tactics.tolist()))
            }
            uwf_out = stamp(
                cfg,
                dataset="UWF-ZeekData24",
                mode=mode,
                files=len(uwf_paths),
                rows=df_u.height,
                rejects=rej_u,
                windows=len(ws_u),
                hosts=int(u_clean["orig_h"].n_unique()),
                benign_windows=int(ben_u.sum()),
                attack_windows=int(atk_u.sum()),
                benign_false_escalation=float((sb_u.verdict[ben_u] != "normal").mean())
                if ben_u.any()
                else 0.0,
                attack_detection_rate=float((sb_u.verdict[atk_u] != "normal").mean()) if atk_u.any() else 0.0,
                attack_to_normal_leakage=float((sb_u.verdict[atk_u] == "normal").mean())
                if atk_u.any()
                else 0.0,
                ood_auroc_attack_vs_benign=float(roc_auc_score(atk_u, ood_u))
                if (atk_u.any() and ben_u.any())
                else 0.0,
                cost_s1_per_1000=float(
                    window_costs_v2(cfg.cost_scenarios.S1, ws_u.y, sb_u.verdict, sb_u.family).mean() * 1000.0
                ),
                cost_s0_per_1000=float(
                    window_costs_v2(cfg.cost_scenarios.S0, ws_u.y, sb_u.verdict, sb_u.family).mean() * 1000.0
                ),
                per_tactic=per_tactic,
            )
            write_json(out_dir / "uwf_metrics.json", uwf_out)
    return sealed_out, uwf_out


UWF_POSTHOC_LOCAL_NETS: tuple[str, ...] = ("143.88.0.0/16", "172.28.0.0/16")


def evaluate_uwf_posthoc_localnets(
    cfg: Config,
    scorer: Scorer | None = None,
    th: Thresholds | None = None,
    *,
    hgb_bundle: tuple[object, CalibrationFit, np.ndarray, np.ndarray] | None = None,
    y_va: np.ndarray | None = None,
) -> dict[str, object] | None:
    """Post-hoc frozen-model deployment diagnostic on UWF-ZeekData24 with operator ``--local-nets`` + Calibrated HGB.

    Strictly requires a verified ``outputs/eval/sealed_receipt.json`` (``frozen_reproduction`` mode),
    never modifies any checkpoint, threshold, rule, or primary ``uwf_metrics.json``, and logs its read
    strictly to gitignored ``logs/repro_access.jsonl`` so ``outputs/test_access.jsonl`` stays immutable.
    """
    verified, receipt = verify_sealed_receipt(cfg)
    if not verified or receipt is None:
        raise SealedSplitError("post-hoc UWF diagnostic requires a verified sealed_receipt.json")
    uwf_paths = sorted(cfg.paths.raw_uwf.glob("*.csv")) + sorted(cfg.paths.raw_uwf.glob("*.parquet"))
    if not uwf_paths:
        return None
    scorer_obj = scorer or Scorer(cfg)
    th_obj = th or load_thresholds(cfg.pipeline.thresholds_file)
    raw_uwf = uwf.scan_uwf(
        uwf_paths,
        cfg=cfg,
        purpose="uwf-posthoc-local-nets-diagnostic (frozen_reproduction)",
        check_clean_tree=False,
    ).collect(engine="streaming")
    df_u, rej_u = split_rejects(raw_uwf, "uwf_zeekdata24_posthoc")
    df_post = df_u.with_columns(
        local_orig=pl.lit(None, dtype=pl.Boolean),
        local_resp=pl.lit(None, dtype=pl.Boolean),
    )
    local_nets = list(UWF_POSTHOC_LOCAL_NETS)
    post_data_cfg = cfg.data.model_copy(update={"local_networks": local_nets})
    u_meta, u_ev, u_imgs = windows.build_windows_with_images(df_post, post_data_cfg)
    u_clean = u_meta.filter(pl.col("category").is_in(["normal", "attack"])).sort("window_id")
    if u_clean.height == 0:
        return None
    u_wids = u_clean["window_id"].to_list()
    u_ev_c = u_ev.filter(pl.col("window_id").is_in(u_wids)).sort("window_id", "pos")
    idx_map = {wid: i for i, wid in enumerate(u_imgs.window_ids)}
    sel = np.array([idx_map[wid] for wid in u_wids], dtype=np.int64)
    u_y = np.where(u_clean["category"].to_numpy() == "normal", 0, UNKNOWN).astype(np.int64)
    ws_u = window_set(
        u_clean,
        u_ev_c,
        local_nets,
        u_y,
        rasters=np.ascontiguousarray(u_imgs.rasters[sel], dtype=np.float32),
        series=np.ascontiguousarray(u_imgs.series[sel], dtype=np.float32),
        periodicity_peak=np.ascontiguousarray(u_imgs.periodicity_peak[sel], dtype=np.float32),
    )
    sb_u = score_window_set(scorer_obj, ws_u, th_obj, cfg)
    ben_u = ws_u.y == 0
    atk_u = ws_u.y != 0
    ood_u = sb_u.ood_distance if scorer_obj.knn is not None else sb_u.ood_energy
    tactics = u_clean["family"].fill_null("benign").to_numpy()
    per_tactic = {
        str(t): {
            "windows": int((tactics == t).sum()),
            "escalated_rate": float((sb_u.verdict[tactics == t] != "normal").mean()),
            "normal": int((sb_u.verdict[tactics == t] == "normal").sum()),
            "malicious": int((sb_u.verdict[tactics == t] == "malicious").sum()),
            "anomalous": int((sb_u.verdict[tactics == t] == "anomalous").sum()),
        }
        for t in sorted(set(tactics.tolist()))
    }

    # Raw & Calibrated HGB cross-dataset baselines on UWF-ZeekData24 (T2-3 / H8 post-hoc diagnostic)
    baselines_uwf: dict[str, dict[str, object]] = {}
    try:
        names = classes(cfg)
        if hgb_bundle is None or y_va is None:
            tr_w = load_windows(cfg, ("train",), purpose="uwf-hgb-fit")
            va_w = load_windows(cfg, ("val",), purpose="uwf-hgb-cal")
            led = Ledger(cfg.paths.outputs / "ledger.json", cfg.ledger)
            hgb_m, hgb_c, p_va_r, p_va_c = _fit_hgb_bundle(cfg, tr_w, va_w, led, len(names))
            yv = va_w.y
        else:
            hgb_m, hgb_c, p_va_r, p_va_c = hgb_bundle
            yv = y_va
        baselines_uwf = _cross_dataset_hgb_baselines(
            cfg, ws_u, hgb_m, hgb_c, p_va_c, yv, len(names), p_va_raw=p_va_r
        )
    except Exception as exc:
        logger.bind(error=str(exc)).warning("UWF post-hoc HGB baselines skipped")

    attack_tactics = [t for t in per_tactic if t != "benign"]
    uwf_macro_tactic_recall = (
        float(np.mean([float(per_tactic[t]["escalated_rate"]) for t in attack_tactics]))
        if attack_tactics
        else 0.0
    )

    out = stamp(
        cfg,
        tier="B_reused_dev",
        dataset="UWF-ZeekData24",
        mode="frozen_reproduction",
        diagnostic_kind="posthoc_operator_local_nets",
        model_or_threshold_changed=False,
        sealed_receipt_git_sha=receipt.git_sha,
        local_networks_override=local_nets,
        files=len(uwf_paths),
        raw_unique_uids=int(df_u.height + sum(rej_u.values())),
        rows=df_u.height,
        rejects=rej_u,
        windows_total=u_meta.height,
        windows_ambiguous_excluded=int(u_meta.height - u_clean.height),
        windows=len(ws_u),
        hosts=int(u_clean["orig_h"].n_unique()),
        benign_windows=int(ben_u.sum()),
        attack_windows=int(atk_u.sum()),
        benign_false_escalation=float((sb_u.verdict[ben_u] != "normal").mean()) if ben_u.any() else 0.0,
        attack_detection_rate=float((sb_u.verdict[atk_u] != "normal").mean()) if atk_u.any() else 0.0,
        uwf_macro_5tactic_recall=round(uwf_macro_tactic_recall, 6),
        attack_to_normal_leakage=float((sb_u.verdict[atk_u] == "normal").mean()) if atk_u.any() else 0.0,
        ood_auroc_attack_vs_benign=float(roc_auc_score(atk_u, ood_u))
        if (atk_u.any() and ben_u.any())
        else 0.0,
        cost_s1_per_1000=float(
            window_costs_v2(cfg.cost_scenarios.S1, ws_u.y, sb_u.verdict, sb_u.family).mean() * 1000.0
        ),
        cost_s0_per_1000=float(
            window_costs_v2(cfg.cost_scenarios.S0, ws_u.y, sb_u.verdict, sb_u.family).mean() * 1000.0
        ),
        verdicts={
            "normal": int((sb_u.verdict == "normal").sum()),
            "malicious": int((sb_u.verdict == "malicious").sum()),
            "anomalous": int((sb_u.verdict == "anomalous").sum()),
        },
        per_tactic=per_tactic,
        baselines=baselines_uwf,
        note=(
            "Post-hoc deployment-parameter diagnostic using the exact frozen model and thresholds from "
            "sealed_receipt.json. Blind primary uwf_metrics.json trusted UWF's local_orig column, which on "
            "unseal was false on 95,849/95,871 campus 143.88.0.0/16 rows because the UWF Zeek sensor did not "
            "configure 143.88.0.0/16 in Site::local_nets. Note also UWF's Feb-Mar vs Oct-Nov capture-period "
            "confound (proposal:48) between benign and attack segments."
        ),
    )
    write_json(cfg.paths.outputs / "eval" / "uwf_posthoc_localnets.json", out)
    return out


def evaluate_final(cfg: Config) -> dict[str, object]:
    """One-time single-process frozen evaluation of ``sealed_test`` + ``UWF-ZeekData24`` on a clean git tree.

    Requires ``TRILENS_UNSEAL=final-test``, ``TRILENS_UNSEAL=v1.1-post-audit``, or
    ``TRILENS_UNSEAL=v1.2-final-polish`` and an empty ``git status --porcelain``. Appends literally
    1 read of ``sealed_test`` and 1 read of ``uwf_zeekdata24`` to ``outputs/test_access.jsonl`` (never
    mutating existing lines) and writes ``outputs/eval/sealed_receipt.json``.
    """
    mode = require_sealed_access(cfg, "sealed_test", check_clean_tree=True)
    scorer = Scorer(cfg)
    th = load_thresholds(cfg.pipeline.thresholds_file)
    ledger = Ledger(cfg.paths.outputs / "ledger.json", cfg.ledger)
    tr = load_windows(cfg, ("train",), purpose="final-baseline-fit")
    va = load_windows(cfg, ("val",), purpose="final-baseline-thresholds")
    sealed_out, uwf_out = _evaluate_sealed_bundle(cfg, scorer, th, tr=tr, va=va, ledger=ledger, mode=mode)
    if mode in ("final_unseal", "v1_1_post_audit_eval", "v1_2_post_audit_eval"):
        datasets = ["sealed_test"] + (["uwf_zeekdata24"] if uwf_out is not None else [])
        write_sealed_receipt(cfg, datasets=datasets)
    return {"mode": mode, "sealed_test": sealed_out, "uwf_zeekdata24": uwf_out}


# ---------------------------------------------------------------- main evaluate + cached evaluate_all


def evaluate(
    cfg: Config,
    *,
    scorer: Scorer | None = None,
    th: Thresholds | None = None,
    tr: WindowSet | None = None,
    va: WindowSet | None = None,
    te: WindowSet | None = None,
    cic_ws: WindowSet | None = None,
    ledger: Ledger | None = None,
    refresh_sealed: bool = False,
    render_figures: bool = True,
) -> EvaluationResult:
    """Run core evaluation on ``report_test`` + CIC-IDS2017 (reuses frozen sealed receipt unless ``refresh_sealed=True``)."""
    t0 = time.time()
    try:
        frozen_repro, _ = verify_sealed_receipt(cfg)
    except ReceiptMismatchError:
        frozen_repro = False
    ev, out = cfg.evaluation, cfg.paths.outputs / "eval"
    out.mkdir(parents=True, exist_ok=True)
    names = classes(cfg)
    n_cls = len(names)
    th_obj: Thresholds = th if th is not None else load_thresholds(cfg.pipeline.thresholds_file)
    scorer_obj = scorer if scorer is not None else Scorer(cfg)
    ledger_obj = ledger if ledger is not None else Ledger(cfg.paths.outputs / "ledger.json", cfg.ledger)

    tr_ws = tr if tr is not None else load_windows(cfg, ("train",), purpose="baseline-fit")
    va_ws = va if va is not None else load_windows(cfg, ("val",), purpose="baseline-thresholds")
    te_ws = te if te is not None else load_windows(cfg, ("report_test",), purpose="report_test evaluation")
    clusters = _host_hour_clusters(te_ws, cfg)

    # 1. TriLens (full tri-modal + real Tier-1 skip) + full-Tier2 unimodal calibration pass
    sb_te = score_window_set(scorer_obj, te_ws, th_obj, cfg, short_circuit_tier1=True)
    sb_te_full = (
        score_window_set(scorer_obj, te_ws, th_obj, cfg, short_circuit_tier1=False)
        if sb_te.tier2_evaluated_count < len(te_ws)
        else sb_te
    )
    sb_va_full = score_window_set(scorer_obj, va_ws, th_obj, cfg, short_circuit_tier1=False)
    ood_te = sb_te.ood_distance if scorer_obj.knn is not None else sb_te.ood_energy
    ood_va = sb_va_full.ood_distance if scorer_obj.knn is not None else sb_va_full.ood_energy

    systems = [
        _system_metrics(
            cfg,
            "TriLens (tri-modal + Tier 0/1)",
            te_ws,
            sb_te.probs_fused,
            (sb_te.verdict, sb_te.family),
            ood_te,
            clusters,
        )
    ]
    conn_cal = (getattr(th_obj, "calibrators", None) or {}).get("conn")
    conn_t = (
        float(conn_cal["temperature"])
        if isinstance(conn_cal, dict) and "temperature" in conn_cal
        else th_obj.temperature
    )
    systems.append(
        _system_metrics(
            cfg,
            "Conn Transformer only",
            te_ws,
            sb_te_full.probs_conn,
            _open_world(cfg, sb_va_full.probs_conn, va_ws.y, sb_te_full.probs_conn),
            energy_score(prior_adjusted_logits(sb_te_full.logits_conn, conn_cal), conn_t).astype(np.float64),
            clusters,
        )
    )

    # 2. Fair baselines (ALL ledger-checked!): raw HGB + Calibrated HGB (both same-proc & max-prob!)
    tr_ids = tr_ws.meta["window_id"].to_list()
    x_tr, x_va, x_te = (bl.window_aggregates(w) for w in (tr_ws, va_ws, te_ws))
    hgb_m, hgb_cal, p_va_raw, p_va_cal = _fit_hgb_bundle(cfg, tr_ws, va_ws, ledger_obj, n_cls)
    p_te_raw = bl.proba_full(hgb_m, x_te, n_cls)  # type: ignore[arg-type]
    p_te_cal = bl.calibrated_hgb_proba(hgb_m, x_te, n_cls, hgb_cal)  # type: ignore[arg-type]

    d_hgb, th_hgb_raw, tm_hgb_raw = _open_world_with_thresholds(cfg, p_va_raw, va_ws.y, p_te_raw)
    v_hgb, f_hgb = d_hgb[0], d_hgb[-1]
    d_chgb, th_chgb, tm_chgb = _open_world_with_thresholds(cfg, p_va_cal, va_ws.y, p_te_cal)
    v_chgb, f_chgb = d_chgb[0], d_chgb[-1]

    systems.append(
        _system_metrics(
            cfg,
            "HGB on window aggregates (same procedure)",
            te_ws,
            p_te_raw,
            d_hgb,
            1.0 - p_te_raw.max(1),
            clusters,
        )
    )
    systems.append(
        _system_metrics(
            cfg,
            "HGB + max-probability threshold (proposal literal)",
            te_ws,
            p_te_raw,
            _max_prob_rule(cfg, p_va_raw, va_ws.y, p_te_raw),
            1.0 - p_te_raw.max(1),
            clusters,
        )
    )
    systems.append(
        _system_metrics(
            cfg,
            "Calibrated HGB (same procedure)",
            te_ws,
            p_te_cal,
            d_chgb,
            1.0 - p_te_cal.max(1),
            clusters,
        )
    )
    systems.append(
        _system_metrics(
            cfg,
            "Calibrated HGB + max-probability threshold",
            te_ws,
            p_te_cal,
            _max_prob_rule(cfg, p_va_cal, va_ws.y, p_te_cal),
            1.0 - p_te_cal.max(1),
            clusters,
        )
    )

    p_all_norm = np.zeros((len(te_ws), n_cls), dtype=np.float64)
    p_all_norm[:, 0] = 1.0
    for naive_name, (v_n, f_n) in naive_baseline_decisions(sb_te.probs_fused).items():
        if naive_name.startswith("Always-Normal"):
            n_probs, n_pred = p_all_norm, np.zeros(len(te_ws), dtype=np.int64)
        elif naive_name.startswith("Always-Anomalous"):
            n_probs, n_pred = p_all_norm, np.full(len(te_ws), NO_FAMILY, dtype=np.int64)
        else:
            n_probs, n_pred = sb_te.probs_fused, None
        systems.append(
            _system_metrics(cfg, naive_name, te_ws, n_probs, (v_n, f_n), None, clusters, pred_override=n_pred)
        )

    log_n_va, log_n_te = va_ws.context[:, 0], te_ws.context[:, 0]
    t_count = bl.count_rule_threshold(log_n_va[va_ws.y == 0], cfg.pipeline.benign_false_escalation_budget)
    v_count = np.where(log_n_te >= t_count, "anomalous", "normal").astype(object)
    p_count = np.zeros((len(te_ws), n_cls))
    p_count[:, 0] = 1.0
    systems.append(
        _system_metrics(
            cfg,
            "Event-count rule (control)",
            te_ws,
            p_count,
            (v_count, np.full(len(te_ws), NO_FAMILY)),
            log_n_te,
            clusters,
        )
    )
    for label, feats in (
        ("Identifier-only HGB (control)", bl.identifier_features),
        ("View-presence-only HGB (control)", bl.presence_features),
    ):
        f_tr, f_va, f_te = (feats(w) for w in (tr_ws, va_ws, te_ws))
        hgb_c = bl.fit_hgb(f_tr, tr_ws.y, cfg.seed, ledger=ledger_obj, ids=tr_ids)
        p_c_te = bl.proba_full(hgb_c, f_te, n_cls)
        d_c = _open_world(cfg, bl.proba_full(hgb_c, f_va, n_cls), va_ws.y, p_c_te)
        systems.append(_system_metrics(cfg, label, te_ws, p_c_te, d_c, 1.0 - p_c_te.max(1), clusters))
    hgb_sh = bl.fit_hgb(x_tr, tr_ws.y, cfg.seed, shuffle=True, ledger=ledger_obj, ids=tr_ids)
    p_sh_te = bl.proba_full(hgb_sh, x_te, n_cls)
    d_sh = _open_world(cfg, bl.proba_full(hgb_sh, x_va, n_cls), va_ws.y, p_sh_te)
    systems.append(
        _system_metrics(
            cfg, "Shuffled-label HGB (control)", te_ws, p_sh_te, d_sh, 1.0 - p_sh_te.max(1), clusters
        )
    )

    # 3. Paired differences: TriLens vs Raw HGB AND TriLens vs Calibrated HGB (T1-2)
    pairs = {
        "known_macro_f1_trilens_minus_hgb": (
            _macro_f1(te_ws.y, sb_te.probs_fused.argmax(1), n_cls),
            _macro_f1(te_ws.y, p_te_raw.argmax(1), n_cls),
        ),
        "leakage_trilens_minus_hgb": (
            _rate(te_ws.y == UNKNOWN, sb_te.verdict == "normal"),
            _rate(te_ws.y == UNKNOWN, v_hgb == "normal"),
        ),
        "benign_escalation_trilens_minus_hgb": (
            _rate(te_ws.y == 0, sb_te.verdict != "normal"),
            _rate(te_ws.y == 0, v_hgb != "normal"),
        ),
        "cost_per_1000_trilens_minus_hgb": (
            _cost(window_costs_v2(cfg.cost_scenarios.S1, te_ws.y, sb_te.verdict, sb_te.family)),
            _cost(window_costs_v2(cfg.cost_scenarios.S1, te_ws.y, v_hgb, f_hgb)),
        ),
        "cost_s0_per_1000_trilens_minus_hgb": (
            _cost(window_costs_v2(cfg.cost_scenarios.S0, te_ws.y, sb_te.verdict, sb_te.family)),
            _cost(window_costs_v2(cfg.cost_scenarios.S0, te_ws.y, v_hgb, f_hgb)),
        ),
        "known_macro_f1_trilens_minus_cal_hgb": (
            _macro_f1(te_ws.y, sb_te.probs_fused.argmax(1), n_cls),
            _macro_f1(te_ws.y, p_te_cal.argmax(1), n_cls),
        ),
        "leakage_trilens_minus_cal_hgb": (
            _rate(te_ws.y == UNKNOWN, sb_te.verdict == "normal"),
            _rate(te_ws.y == UNKNOWN, v_chgb == "normal"),
        ),
        "benign_escalation_trilens_minus_cal_hgb": (
            _rate(te_ws.y == 0, sb_te.verdict != "normal"),
            _rate(te_ws.y == 0, v_chgb != "normal"),
        ),
        "cost_s1_trilens_minus_cal_hgb": (
            _cost(window_costs_v2(cfg.cost_scenarios.S1, te_ws.y, sb_te.verdict, sb_te.family)),
            _cost(window_costs_v2(cfg.cost_scenarios.S1, te_ws.y, v_chgb, f_chgb)),
        ),
    }
    paired = {
        k: dict(
            zip(
                ("value", "ci_low", "ci_high"),
                paired_difference(a, b, clusters, ev.bootstrap_resamples, cfg.seed, ev.ci_level),
                strict=True,
            )
        )
        for k, (a, b) in pairs.items()
    }

    # 4. TRUE Re-Optimized Cost Sensitivity across S0-S4 (T1-5) + Risk-Coverage
    sens_rows = reoptimized_cost_sensitivity_rows(
        cfg.cost_scenarios,
        "TriLens (tri-modal + Tier 0/1)",
        y_val=va_ws.y,
        probs_val=sb_va_full.probs_fused,
        q_text_val=sb_va_full.q_text,
        rules_val=sb_va_full.rules,
        ood_val=ood_va if scorer_obj.knn is not None else None,
        d_traffic_val=sb_va_full.d_traffic if sb_va_full.probs_img is not None else None,
        d_text_val=sb_va_full.d_text,
        q_text_adj_val=sb_va_full.q_text_adj,
        q_traffic_val=sb_va_full.q_traffic,
        tier1_filtered_val=sb_va_full.tier1_filtered,
        y_eval=te_ws.y,
        probs_eval=sb_te_full.probs_fused,
        q_text_eval=sb_te_full.q_text,
        rules_eval=sb_te_full.rules,
        ood_eval=(sb_te_full.ood_distance if scorer_obj.knn is not None else None),
        d_traffic_eval=sb_te_full.d_traffic if sb_te_full.probs_img is not None else None,
        d_text_eval=sb_te_full.d_text,
        q_text_adj_eval=sb_te_full.q_text_adj,
        q_traffic_eval=sb_te_full.q_traffic,
        tier1_filtered_eval=sb_te_full.tier1_filtered,
        base_theta=float(th_obj.theta),
        base_tau_m=float(th_obj.tau_m),
        base_lambda_ood=float(th_obj.lambda_ood),
        base_delta_traffic=float(th_obj.delta_traffic),
        base_delta_text=float(th_obj.delta_text),
        base_tau_text_high=float(getattr(th_obj, "tau_text_high", OFF)),
        tau_text_high_space=str(getattr(th_obj, "tau_text_high_space", cfg.triage.tau_text_high_space)),
        require_normal_argmax=bool(cfg.triage.require_normal_argmax),
        primary_verdict=sb_te.verdict,
        primary_family=sb_te.family,
        benign_budget=float(cfg.pipeline.benign_false_escalation_budget),
        class_names=names,
    )
    nv_va_s, nv_va_r = _no_views(len(va_ws))
    nv_te_s, nv_te_r = _no_views(len(te_ws))
    sens_rows += reoptimized_cost_sensitivity_rows(
        cfg.cost_scenarios,
        "Calibrated HGB (same procedure)",
        y_val=va_ws.y,
        probs_val=p_va_cal,
        q_text_val=nv_va_s,
        rules_val=nv_va_r,
        ood_val=None,
        d_traffic_val=None,
        d_text_val=None,
        q_text_adj_val=None,
        q_traffic_val=None,
        tier1_filtered_val=None,
        y_eval=te_ws.y,
        probs_eval=p_te_cal,
        q_text_eval=nv_te_s,
        rules_eval=nv_te_r,
        ood_eval=None,
        d_traffic_eval=None,
        d_text_eval=None,
        q_text_adj_eval=None,
        q_traffic_eval=None,
        tier1_filtered_eval=None,
        base_theta=th_chgb,
        base_tau_m=tm_chgb,
        base_lambda_ood=float("inf"),
        base_delta_traffic=OFF,
        base_delta_text=OFF,
        require_normal_argmax=bool(cfg.triage.require_normal_argmax),
        primary_verdict=v_chgb,
        primary_family=f_chgb,
        benign_budget=float(cfg.pipeline.benign_false_escalation_budget),
        class_names=names,
    )
    sens_rows += reoptimized_cost_sensitivity_rows(
        cfg.cost_scenarios,
        "HGB on window aggregates (same procedure)",
        y_val=va_ws.y,
        probs_val=p_va_raw,
        q_text_val=nv_va_s,
        rules_val=nv_va_r,
        ood_val=None,
        d_traffic_val=None,
        d_text_val=None,
        q_text_adj_val=None,
        q_traffic_val=None,
        tier1_filtered_val=None,
        y_eval=te_ws.y,
        probs_eval=p_te_raw,
        q_text_eval=nv_te_s,
        rules_eval=nv_te_r,
        ood_eval=None,
        d_traffic_eval=None,
        d_text_eval=None,
        q_text_adj_eval=None,
        q_traffic_eval=None,
        tier1_filtered_eval=None,
        base_theta=th_hgb_raw,
        base_tau_m=tm_hgb_raw,
        base_lambda_ood=float("inf"),
        base_delta_traffic=OFF,
        base_delta_text=OFF,
        require_normal_argmax=bool(cfg.triage.require_normal_argmax),
        primary_verdict=v_hgb,
        primary_family=f_hgb,
        benign_budget=float(cfg.pipeline.benign_false_escalation_budget),
        class_names=names,
    )
    pl.DataFrame(sens_rows).write_csv(out / "cost_sensitivity.csv")

    rc_tri = selective_risk_coverage_sweep(
        va_ws.y,
        sb_va_full.probs_fused,
        te_ws.y,
        sb_te_full.probs_fused,
        cfg.cost_scenarios,
        system="TriLens",
        ood_val=ood_va,
        ood_eval=(sb_te_full.ood_distance if scorer_obj.knn is not None else sb_te_full.ood_energy),
        tau_m=float(th_obj.tau_m),
        base_theta=float(th_obj.theta),
        base_lambda_ood=float(th_obj.lambda_ood),
        q_text_val=sb_va_full.q_text,
        q_text_eval=sb_te_full.q_text,
        rules_val=sb_va_full.rules,
        rules_eval=sb_te_full.rules,
        d_traffic_val=sb_va_full.d_traffic if sb_va_full.probs_img is not None else None,
        d_traffic_eval=sb_te_full.d_traffic if sb_te_full.probs_img is not None else None,
        delta_traffic=float(th_obj.delta_traffic),
        d_text_val=sb_va_full.d_text,
        d_text_eval=sb_te_full.d_text,
        delta_text=float(th_obj.delta_text),
        q_text_adj_val=sb_va_full.q_text_adj,
        q_text_adj_eval=sb_te_full.q_text_adj,
        q_traffic_val=sb_va_full.q_traffic,
        q_traffic_eval=sb_te_full.q_traffic,
        tau_text_high=float(getattr(th_obj, "tau_text_high", OFF)),
        tau_text_high_space=str(getattr(th_obj, "tau_text_high_space", cfg.triage.tau_text_high_space)),
        require_normal_argmax=bool(cfg.triage.require_normal_argmax),
        class_names=names,
    )
    rc_chgb = selective_risk_coverage_sweep(
        va_ws.y,
        p_va_cal,
        te_ws.y,
        p_te_cal,
        cfg.cost_scenarios,
        system="Calibrated HGB",
        tau_m=tm_chgb,
        base_theta=th_chgb,
        require_normal_argmax=bool(cfg.triage.require_normal_argmax),
        class_names=names,
    )
    rc_hgb = selective_risk_coverage_sweep(
        va_ws.y,
        p_va_raw,
        te_ws.y,
        p_te_raw,
        cfg.cost_scenarios,
        system="HGB (raw)",
        tau_m=tm_hgb_raw,
        base_theta=th_hgb_raw,
        require_normal_argmax=bool(cfg.triage.require_normal_argmax),
        class_names=names,
    )
    pl.concat([rc_tri, rc_chgb, rc_hgb]).write_csv(out / "risk_coverage.csv")

    # 5. Per-Model Calibration across ALL 4 Views (Conn, Image, Text, Fusion) separating Raw vs Prior-Only vs Bias+Temp (T1-5)
    known = te_ws.y != UNKNOWN
    cals = getattr(th_obj, "calibrators", None) or {}
    cal_per_model: dict[str, dict[str, object]] = {}
    all_view_panels: list[tuple[str, dict[str, tuple[float, pl.DataFrame]]]] = []
    all_bins_frames: list[pl.DataFrame] = []

    conn_tables_for_legacy: dict[str, pl.DataFrame] = {}
    for view_key, pretty_name, lg_arr, pr_arr in (
        ("conn", "Modality 1: ConnTransformer", sb_te_full.logits_conn, sb_te_full.probs_conn),
        ("image", "Modality 3: TrafficImageCNN", sb_te_full.logits_img, sb_te_full.probs_img),
        ("fusion", "Stage-2: DecoupledFusion", sb_te_full.logits_fused, sb_te_full.probs_fused),
    ):
        if lg_arr is None or pr_arr is None:
            continue
        summ, plot_st, csv_tbls = _eval_multiclass_calibration(
            lg_arr[known], pr_arr[known], te_ws.y[known], cals.get(view_key), ev.ece_bins
        )
        cal_per_model[view_key] = summ
        all_view_panels.append((f"{pretty_name} (n={int(known.sum())})", plot_st))
        for st_key, (tw, tm) in csv_tbls.items():
            all_bins_frames.append(
                tw.with_columns(
                    pl.lit(view_key).alias("view"),
                    pl.lit(st_key).alias("stage"),
                    pl.lit("width").alias("scheme"),
                )
            )
            all_bins_frames.append(
                tm.with_columns(
                    pl.lit(view_key).alias("view"),
                    pl.lit(st_key).alias("stage"),
                    pl.lit("mass").alias("scheme"),
                )
            )
        if view_key == "conn":
            conn_tables_for_legacy = {
                "Conn raw": csv_tbls["raw"][0],
                "Conn prior-only": csv_tbls["prior_only"][0],
                "Conn prior+Bias/T": csv_tbls["after"][0],
            }
        if view_key == "fusion":
            for fname, st_key, lbl in (
                ("calibration_bins_before.csv", "raw", "before calibration (raw)"),
                ("calibration_bins_prior_only.csv", "prior_only", "prior-only recovery"),
                ("calibration_bins_after.csv", "after", f"after calibration (T={th_obj.temperature:.3f})"),
            ):
                tw, tm = csv_tbls[st_key]
                tw.with_columns(pl.lit(lbl).alias("which"), pl.lit("width").alias("scheme")).vstack(
                    tm.with_columns(pl.lit(lbl).alias("which"), pl.lit("mass").alias("scheme"))
                ).write_csv(out / fname)

    # Strings eval + Modality 2 Text test calibration
    strings_eval, text_raw_logits, text_y = evaluate_strings(cfg, scorer_obj, ledger_obj, return_raw=True)
    if text_raw_logits is not None and text_y is not None and len(text_y) > 0:
        t_summ, t_plot, t_csv = _eval_binary_text_calibration(
            text_raw_logits, text_y, th_obj.text_temperature, th_obj.text_bias, ev.ece_bins
        )
        cal_per_model["text"] = t_summ
        # Insert Text between Image and Fusion so 2x2 grid reads [Conn, Image / Text, Fusion]
        insert_at = min(2, len(all_view_panels))
        all_view_panels.insert(insert_at, (f"Modality 2: Text (n={len(text_y)})", t_plot))
        for st_key, (tw, tm) in t_csv.items():
            all_bins_frames.append(
                tw.with_columns(
                    pl.lit("text").alias("view"),
                    pl.lit(st_key).alias("stage"),
                    pl.lit("width").alias("scheme"),
                )
            )
            all_bins_frames.append(
                tm.with_columns(
                    pl.lit("text").alias("view"),
                    pl.lit(st_key).alias("stage"),
                    pl.lit("mass").alias("scheme"),
                )
            )

    if all_bins_frames:
        pl.concat(all_bins_frames).write_csv(out / "calibration_bins_all_views.csv")

    # Backward-compatible top-level calibration dict (fusion raw / prior-only / after)
    f_cal = cal_per_model["fusion"]
    cal = {
        "before calibration (raw)": {
            "ece_equal_width": float(f_cal["raw"]["ece_equal_width"]),  # type: ignore[index]
            "ece_equal_mass": float(f_cal["raw"]["ece_equal_mass"]),  # type: ignore[index]
            "items": int(f_cal["items"]),  # type: ignore[arg-type]
        },
        "prior-only recovery (fusion)": {
            "ece_equal_width": float(f_cal["prior_only"]["ece_equal_width"]),  # type: ignore[index]
            "ece_equal_mass": float(f_cal["prior_only"]["ece_equal_mass"]),  # type: ignore[index]
            "items": int(f_cal["items"]),  # type: ignore[arg-type]
        },
        f"after calibration (T={th_obj.temperature:.3f})": {
            "ece_equal_width": float(f_cal["after"]["ece_equal_width"]),  # type: ignore[index]
            "ece_equal_mass": float(f_cal["after"]["ece_equal_mass"]),  # type: ignore[index]
            "items": int(f_cal["items"]),  # type: ignore[arg-type]
        },
    }

    # reliability_conn.png ACTUALLY plots ConnTransformer (fixes T1-5 misnamed-plot bug!)
    if render_figures:
        if conn_tables_for_legacy:
            reliability_diagram(
                conn_tables_for_legacy,
                cfg.paths.outputs / "figures" / "reliability_conn.png",
                f"ConnTransformer calibration, report_test known windows (n={int(known.sum())}, {ev.ece_bins} bins)",
            )
        # reliability_all_views.png plots ALL 4 models (Conn, Image, Text, Fusion)
        reliability_diagram_all_views(
            all_view_panels,
            cfg.paths.outputs / "figures" / "reliability_all_views.png",
            "TriLens v1.2.0 Calibration Across All 4 Views (Raw vs Analytical Prior vs Bias+Temp)",
        )

    # 6. Per-family breakdown & confusion matrix
    fam = te_ws.meta.select(pl.col("group"), pl.col("category")).with_columns(
        verdict=pl.Series(sb_te.verdict.astype(str)),
        reason=pl.Series(sb_te.reason.astype(str)),
        has_strings=pl.Series(~np.isnan(sb_te.q_text)),
    )
    per_family = (
        fam.group_by("group")
        .agg(
            windows=pl.len(),
            normal=(pl.col("verdict") == "normal").sum(),
            malicious=(pl.col("verdict") == "malicious").sum(),
            anomalous=(pl.col("verdict") == "anomalous").sum(),
            with_strings=pl.col("has_strings").sum(),
        )
        .sort("group")
    )
    per_family.write_csv(out / "per_family_trilens.csv")
    fam.group_by("group", "reason").len().sort("group", "reason").write_csv(out / "reasons_trilens.csv")
    conf_m = (
        pl.DataFrame({"true": te_ws.meta["group"], "pred": [names[i] for i in sb_te.probs_fused.argmax(1)]})
        .group_by("true", "pred")
        .len()
        .pivot(on="pred", index="true", values="len")
        .fill_null(0)
        .sort("true")
    )
    conf_cols = [
        "true",
        *[c for c in names if c in conf_m.columns],
        *sorted(set(conf_m.columns) - {"true", *names}),
    ]
    conf_m.select(conf_cols).write_csv(out / "confusion_conn_argmax.csv")

    hgb_bundle = (hgb_m, hgb_cal, p_va_raw, p_va_cal)
    evaluate_cic2017(cfg, scorer_obj, th_obj, ws_us=cic_ws, hgb_bundle=hgb_bundle, y_va=va_ws.y)
    if frozen_repro and refresh_sealed:
        _evaluate_sealed_bundle(
            cfg, scorer_obj, th_obj, tr=tr_ws, va=va_ws, ledger=ledger_obj, mode="frozen_reproduction"
        )
        evaluate_uwf_posthoc_localnets(cfg, scorer_obj, th_obj, hgb_bundle=hgb_bundle, y_va=va_ws.y)

    latency = measure_latency(cfg, scorer_obj, va_ws, th_obj)
    if render_figures:
        learning_curves(cfg)
    result = EvaluationResult.model_validate(
        stamp(
            cfg,
            split="report_test",
            windows=len(te_ws),
            thresholds=th_obj,
            systems=systems,
            paired=paired,
            calibration=cal,
            calibration_per_model=cal_per_model,
            strings=strings_eval,
            latency=latency,
            seconds=round(time.time() - t0, 1),
            cost_scenario_primary=cfg.cost_scenarios.primary,
            frozen_reproduction=frozen_repro,
        )
    )
    write_json(out / "metrics.json", result.model_dump(mode="json"))
    write_tables(cfg, result)
    log_headline(result)
    logger.bind(seconds=result.seconds, frozen_repro=frozen_repro).info("evaluation written")
    return result


def run_ambiguous_sensitivity(
    cfg: Config,
    *,
    scorer: Scorer | None = None,
    th: Thresholds | None = None,
    te: WindowSet | None = None,
) -> dict[str, object]:
    """Read-only D-LABEL sensitivity audit (30% vs 50% vs 70% attack-row thresholds) on the 75 ambiguous windows.

    Strictly read-only with ZERO fabricated human labels (``hand_labelled_windows=0``) and ZERO ``sealed_test``
    reads (I1 governance). Scores the 75 ``excluded_ambiguous`` windows with the frozen release model and
    quantifies exact ``report_test`` metric sensitivity across ``min_attack_fraction in {0.30, 0.50, 0.70}``.
    Writes ``outputs/eval/ambiguous_label_sensitivity.json``.
    """
    from trilens.evaluation.metrics import (
        benign_false_escalation,
        known_macro_f1,
        unknown_to_normal_leakage,
    )

    out_path = cfg.paths.outputs / "eval" / "ambiguous_label_sensitivity.json"
    w_path = cfg.paths.processed / "windows.parquet"
    if not w_path.is_file():
        payload = stamp(
            cfg,
            read_only_audit=True,
            hand_labelled_windows=0,
            sealed_test_touched=False,
            status="missing_windows_parquet",
        )
        write_json(out_path, payload)
        return payload

    scorer_obj = scorer or Scorer(cfg)
    th_obj = th or load_thresholds(cfg.pipeline.thresholds_file)
    te_ws = te or load_windows(cfg, ("report_test",), purpose="d-label-sensitivity-report-test")
    names = classes(cfg)
    n_cls = len(names)

    # Non-sealed split counts only (explicitly excludes sealed_test rows for I1 governance)
    non_sealed_meta = pl.read_parquet(w_path).filter(pl.col("split") != "sealed_test")
    amb_meta_only = non_sealed_meta.filter(pl.col("split") == "excluded_ambiguous")
    n_amb = amb_meta_only.height

    if n_amb > 0:
        amb_ws = load_windows(cfg, ("excluded_ambiguous",), purpose="d-label-ambiguous-sensitivity")
        sb_amb = score_window_set(scorer_obj, amb_ws, th_obj, cfg)
        amb_fracs = amb_ws.meta["attack_fraction"].fill_null(0.0).to_numpy().astype(np.float64)
        amb_fams = [str(f or "unknown") for f in amb_ws.meta["family"].to_list()]
        amb_y_if_atk = np.array(
            [names.index(f) if f in names else UNKNOWN for f in amb_fams],
            dtype=np.int64,
        )
    else:
        amb_ws = None
        sb_amb = None
        amb_fracs = np.zeros(0, dtype=np.float64)
        amb_fams = []
        amb_y_if_atk = np.zeros(0, dtype=np.int64)

    sb_te = score_window_set(scorer_obj, te_ws, th_obj, cfg)
    te_fracs = te_ws.meta["attack_fraction"].fill_null(0.0).to_numpy().astype(np.float64)
    te_is_atk = te_ws.y != 0

    def _eval_bundle(
        y_arr: np.ndarray,
        probs_arr: np.ndarray,
        v_arr: np.ndarray,
        f_arr: np.ndarray,
    ) -> dict[str, object]:
        return {
            "windows": int(len(y_arr)),
            "attack_windows": int((y_arr != 0).sum()),
            "unknown_windows": int((y_arr == UNKNOWN).sum()),
            "known_macro_f1": round(float(known_macro_f1(y_arr, probs_arr, n_cls)), 4),
            "unknown_to_normal_leakage": round(float(unknown_to_normal_leakage(y_arr, v_arr)), 4),
            "benign_false_escalation": round(float(benign_false_escalation(y_arr, v_arr)), 4),
            "cost_s1_per_1000": round(
                float(window_costs_v2(cfg.cost_scenarios.S1, y_arr, v_arr, f_arr).mean() * 1000.0), 2
            ),
        }

    base_50 = _eval_bundle(te_ws.y, sb_te.probs_fused, sb_te.verdict, sb_te.family)

    thresholds_report: dict[str, dict[str, object]] = {}
    for thresh in (0.30, 0.50, 0.70):
        t_key = f"{thresh:.2f}"
        amb_cross_mask = amb_fracs >= thresh
        n_amb_relabelled_atk = int(amb_cross_mask.sum())
        n_amb_remaining = int(n_amb - n_amb_relabelled_atk)

        # Non-sealed attack windows that drop into ambiguous if threshold rises above 0.50
        non_sealed_drop_50_to_t = non_sealed_meta.filter(
            (pl.col("category") == "attack") & (pl.col("attack_fraction") < thresh)
        )
        dropped_by_split = {
            str(r["split"]): int(r["len"])
            for r in non_sealed_drop_50_to_t.group_by("split").len().sort("split").iter_rows(named=True)
        }

        if thresh < 0.50 and sb_amb is not None and amb_cross_mask.any():
            idx_add = np.flatnonzero(amb_cross_mask)
            y_comb = np.concatenate([te_ws.y, amb_y_if_atk[idx_add]])
            p_comb = np.concatenate([sb_te.probs_fused, sb_amb.probs_fused[idx_add]], axis=0)
            v_comb = np.concatenate([sb_te.verdict, sb_amb.verdict[idx_add]])
            f_comb = np.concatenate([sb_te.family, sb_amb.family[idx_add]])
            ev_m = _eval_bundle(y_comb, p_comb, v_comb, f_comb)
            added_fams: dict[str, int] = {}
            for i in idx_add.tolist():
                added_fams[amb_fams[i]] = added_fams.get(amb_fams[i], 0) + 1
            amb_cross_escalated = float((sb_amb.verdict[idx_add] != "normal").mean())
        elif thresh > 0.50:
            keep = ~(te_is_atk & (te_fracs < thresh))
            ev_m = _eval_bundle(
                te_ws.y[keep],
                sb_te.probs_fused[keep],
                sb_te.verdict[keep],
                sb_te.family[keep],
            )
            added_fams = {}
            amb_cross_escalated = float("nan")
        else:
            ev_m = dict(base_50)
            added_fams = {}
            amb_cross_escalated = float("nan")

        te_dropped = int((te_is_atk & (te_fracs < thresh)).sum())
        thresholds_report[t_key] = {
            "min_attack_fraction": thresh,
            "is_adopted_d_label": abs(thresh - float(cfg.data.min_attack_fraction)) < 1e-9,
            "classified_attack": n_amb_relabelled_atk,
            "known_macro_f1": ev_m["known_macro_f1"],
            "escalated_rate": (round(amb_cross_escalated, 4) if np.isfinite(amb_cross_escalated) else None),
            "ambiguous_relabelled_attack": n_amb_relabelled_atk,
            "ambiguous_relabelled_by_family": dict(sorted(added_fams.items())),
            "ambiguous_relabelled_escalation_rate": (
                round(amb_cross_escalated, 4) if np.isfinite(amb_cross_escalated) else None
            ),
            "ambiguous_remaining": n_amb_remaining,
            "non_sealed_attack_moved_to_ambiguous": int(non_sealed_drop_50_to_t.height),
            "non_sealed_moved_by_split": dropped_by_split,
            "report_test_windows_dropped": te_dropped,
            "report_test_metrics": ev_m,
            "delta_vs_50pct": {
                "known_macro_f1": round(float(ev_m["known_macro_f1"]) - float(base_50["known_macro_f1"]), 4),
                "unknown_to_normal_leakage": round(
                    float(ev_m["unknown_to_normal_leakage"]) - float(base_50["unknown_to_normal_leakage"]), 4
                ),
                "benign_false_escalation": round(
                    float(ev_m["benign_false_escalation"]) - float(base_50["benign_false_escalation"]), 4
                ),
                "cost_s1_per_1000": round(
                    float(ev_m["cost_s1_per_1000"]) - float(base_50["cost_s1_per_1000"]), 2
                ),
            },
        }

    amb_verdicts: dict[str, int] = {}
    band_summary: dict[str, dict[str, object]] = {}
    per_family_amb: dict[str, dict[str, object]] = {}
    if sb_amb is not None and n_amb > 0:
        amb_verdicts = {v: int((sb_amb.verdict == v).sum()) for v in ("normal", "anomalous", "malicious")}
        for b_name, mask in (
            ("frac_0_to_30pct", amb_fracs < 0.30),
            ("frac_30_to_50pct", (amb_fracs >= 0.30) & (amb_fracs < 0.50)),
        ):
            idx_b = np.flatnonzero(mask)
            band_summary[b_name] = {
                "windows": int(len(idx_b)),
                "escalated_rate": round(float((sb_amb.verdict[idx_b] != "normal").mean()), 4)
                if len(idx_b)
                else 0.0,
                "verdicts": {
                    v: int((sb_amb.verdict[idx_b] == v).sum()) for v in ("normal", "anomalous", "malicious")
                },
            }
        fam_arr = np.array(amb_fams, dtype=object)
        for fam in sorted(set(amb_fams)):
            idx_f = np.flatnonzero(fam_arr == fam)
            per_family_amb[fam] = {
                "windows": int(len(idx_f)),
                "attack_fraction_median": round(float(np.median(amb_fracs[idx_f])), 4),
                "attack_fraction_max": round(float(np.max(amb_fracs[idx_f])), 4),
                "escalated_rate": round(float((sb_amb.verdict[idx_f] != "normal").mean()), 4),
            }

    payload = stamp(
        cfg,
        decision_id="D-LABEL",
        adopted_min_attack_fraction=float(cfg.data.min_attack_fraction),
        read_only_audit=True,
        hand_labelled_windows=0,
        zero_fabricated_labels=True,
        sealed_test_touched=False,
        ambiguous_windows_total=n_amb,
        excluded_ambiguous_count=n_amb,
        excluded_ambiguous_attack_fraction_quantiles={
            "min": round(float(np.min(amb_fracs)), 4) if len(amb_fracs) else 0.0,
            "p25": round(float(np.quantile(amb_fracs, 0.25)), 4) if len(amb_fracs) else 0.0,
            "p50": round(float(np.quantile(amb_fracs, 0.50)), 4) if len(amb_fracs) else 0.0,
            "p75": round(float(np.quantile(amb_fracs, 0.75)), 4) if len(amb_fracs) else 0.0,
            "max": round(float(np.max(amb_fracs)), 4) if len(amb_fracs) else 0.0,
        },
        excluded_ambiguous_verdicts=amb_verdicts,
        excluded_ambiguous_escalation_rate=(
            round(float((sb_amb.verdict != "normal").mean()), 4) if sb_amb is not None and n_amb > 0 else 0.0
        ),
        excluded_ambiguous_by_band=band_summary,
        excluded_ambiguous_by_family=per_family_amb,
        thresholds=thresholds_report,
    )
    write_json(out_path, payload)
    logger.bind(ambiguous_windows=n_amb, path=out_path.as_posix()).info(
        "D-LABEL ambiguous sensitivity audit written"
    )
    return payload


def _write_build_manifest(
    cfg: Config,
    *,
    repro_sealed: bool,
    full_rebuild: bool,
    step_statuses: dict[str, str],
) -> dict[str, object]:
    """Write ``outputs/eval/build_manifest.json`` linking every headline artifact to its producer, split, and SHA-256."""
    import hashlib

    out_eval = cfg.paths.outputs / "eval"
    figs_dir = cfg.paths.outputs / "figures"
    specs: list[tuple[str, Path, str, str, bool]] = [
        ("metrics.json", out_eval / "metrics.json", "trilens evaluate-core", "report_test (n=2895)", False),
        (
            "risk_coverage.csv",
            out_eval / "risk_coverage.csv",
            "trilens evaluate-core",
            "val + report_test",
            False,
        ),
        (
            "cost_sensitivity.csv",
            out_eval / "cost_sensitivity.csv",
            "trilens evaluate-core",
            "val + report_test (S0-S4)",
            False,
        ),
        (
            "cic2017_eval.json",
            out_eval / "cic2017_eval.json",
            "trilens evaluate-core",
            "CIC-IDS2017 (zero-shot)",
            False,
        ),
        (
            "ambiguous_label_sensitivity.json",
            out_eval / "ambiguous_label_sensitivity.json",
            "trilens evaluate-all",
            "non-sealed + report_test (D-LABEL)",
            False,
        ),
        (
            "matched_workload.json",
            out_eval / "matched_workload.json",
            "trilens matched-budget",
            "val + report_test",
            False,
        ),
        (
            "matched_workload.csv",
            out_eval / "matched_workload.csv",
            "trilens matched-budget",
            "val + report_test",
            False,
        ),
        (
            "cost_decomposition.json",
            out_eval / "cost_decomposition.json",
            "trilens matched-budget",
            "report_test (S0/S1/S2)",
            False,
        ),
        (
            "forensic_audits.json",
            out_eval / "forensic_audits.json",
            "trilens forensic-audits",
            "val + report_test + cic2017",
            False,
        ),
        (
            "text_audit.json",
            out_eval / "text_audit.json",
            "trilens forensic-audits",
            "train + val + report_test + strings",
            False,
        ),
        (
            "clinic_prevalence_sensitivity.csv",
            out_eval / "clinic_prevalence_sensitivity.csv",
            "trilens forensic-audits",
            "report_test rates (prevalence sensitivity)",
            False,
        ),
        (
            "near_duplicate_audit.json",
            out_eval / "near_duplicate_audit.json",
            "trilens forensic-audits",
            "6 non-sealed splits + LOFO + host-disjoint",
            False,
        ),
        (
            "workbook_experiments.json",
            out_eval / "workbook_experiments.json",
            "trilens evaluate-all / forensic-audits",
            "train + val + report_test + cic2017 + strings (Exp #3/#8/#9/#12)",
            False,
        ),
        (
            "fair_fusion_and_switch.json",
            out_eval / "fair_fusion_and_switch.json",
            "trilens fair-fusion",
            "train + val + report_test + A11",
            False,
        ),
        (
            "fair_fusion_and_switch.csv",
            out_eval / "fair_fusion_and_switch.csv",
            "trilens fair-fusion",
            "train + val + report_test + A11",
            False,
        ),
        (
            "refit_modality_ablations.json",
            out_eval / "refit_modality_ablations.json",
            "trilens refit-ablations",
            "val + report_test (5 seeds)",
            False,
        ),
        (
            "refit_modality_ablations.csv",
            out_eval / "refit_modality_ablations.csv",
            "trilens refit-ablations",
            "val + report_test (5 seeds)",
            False,
        ),
        (
            "multiseed_pipeline.json",
            out_eval / "multiseed_pipeline.json",
            "trilens multiseed-eval",
            "val + report_test (5 seeds)",
            False,
        ),
        (
            "multiseed_pipeline.csv",
            out_eval / "multiseed_pipeline.csv",
            "trilens multiseed-eval",
            "val + report_test (5 seeds)",
            False,
        ),
        (
            "host_disjoint_folds.json",
            out_eval / "host_disjoint_folds.json",
            "trilens evaluate-all --full-rebuild",
            "train+val 3-fold host-disjoint",
            False,
        ),
        (
            "lofo_gate_g1.json",
            out_eval / "lofo_gate_g1.json",
            "trilens lofo-gate --seed 101",
            "train + val (5-fold LOFO)",
            False,
        ),
        (
            "v1_1_cic2017_eval.json",
            out_eval / "v1_1_cic2017_eval.json",
            "git archive 8057b3a (historical v1.1 CIC baseline)",
            "CIC-IDS2017 (historical v1.1)",
            False,
        ),
        (
            "ablations.csv",
            out_eval / "ablations.csv",
            "trilens ablations",
            "report_test + A11 beacons",
            False,
        ),
        ("robustness.csv", out_eval / "robustness.csv", "trilens robustness", "report_test (R1-R6)", False),
        (
            "probes.json",
            out_eval / "probes.json",
            "trilens probes",
            "val + synthetic (X1-X6 + X7 conn attribution)",
            False,
        ),
        (
            "conn_feature_probe.json",
            out_eval / "conn_feature_probe.json",
            "trilens probes",
            "val (X7 ConnTransformer feature-group attribution)",
            False,
        ),
        (
            "efficiency.json",
            out_eval / "efficiency.json",
            "trilens efficiency",
            "report_test + streaming",
            False,
        ),
        (
            "efficiency.csv",
            out_eval / "efficiency.csv",
            "trilens efficiency",
            "report_test + streaming",
            False,
        ),
        (
            "failure_taxonomy.csv",
            out_eval / "failure_taxonomy.csv",
            "trilens failure-taxonomy",
            "val + report_test + cic2017 (+ reused committed sealed)",
            repro_sealed,
        ),
        (
            "retrieval_eval.json",
            out_eval / "retrieval_eval.json",
            "trilens build-index / evaluate_retrieval_25",
            "25-window ATT&CK v19.2 benchmark",
            False,
        ),
        (
            "drift_simulation.json",
            cfg.paths.outputs / "monitoring" / "drift_simulation.json",
            "trilens monitor-sim",
            "3-regime real frozen-verdict replay",
            False,
        ),
        (
            "retrain_simulation.json",
            cfg.paths.outputs / "feedback" / "retrain_simulation.json",
            "trilens feedback-retrain --simulate",
            "val feedback reservoir dry-run",
            False,
        ),
        (
            "comparison_summary.json",
            out_eval / "comparison_summary.json",
            "trilens compare",
            "report_test",
            False,
        ),
        (
            "generalization_gap.csv",
            out_eval / "generalization_gap.csv",
            "trilens compare",
            "LOFO + H2 + report_test + CIC + sealed + UWF",
            False,
        ),
        (
            "sealed_metrics.json",
            out_eval / "sealed_metrics.json",
            "trilens evaluate-all --repro-sealed (just evaluate-repro-sealed, frozen receipt)",
            "sealed_test (n=3604, frozen)",
            repro_sealed,
        ),
        (
            "uwf_posthoc_localnets.json",
            out_eval / "uwf_posthoc_localnets.json",
            "trilens evaluate-all --repro-sealed (just evaluate-repro-sealed, frozen receipt)",
            "UWF-ZeekData24 (frozen)",
            repro_sealed,
        ),
        (
            "parameter_table.csv",
            cfg.paths.outputs / "params" / "parameter_table.csv",
            "trilens params",
            "instantiated parameter budget",
            False,
        ),
        (
            "parameter_check.json",
            cfg.paths.outputs / "params" / "parameter_check.json",
            "trilens params",
            "instantiated parameter budget",
            False,
        ),
        (
            "fig1_architecture.png",
            figs_dir / "fig1_architecture.png",
            "trilens render-figures",
            "report figure 1",
            False,
        ),
        (
            "fig2_matched_fpr.png",
            figs_dir / "fig2_matched_fpr.png",
            "trilens render-figures",
            "report figure 2",
            False,
        ),
        (
            "fig3_refit_ablations.png",
            figs_dir / "fig3_refit_ablations.png",
            "trilens render-figures",
            "report figure 3",
            False,
        ),
        (
            "fig4_reliability_cost_decomp.png",
            figs_dir / "fig4_reliability_cost_decomp.png",
            "trilens render-figures",
            "report figure 4",
            False,
        ),
        (
            "fig5_robustness_monitoring.png",
            figs_dir / "fig5_robustness_monitoring.png",
            "trilens render-figures",
            "report figure 5",
            False,
        ),
    ]
    artifacts: list[dict[str, object]] = []
    for name, path, producer, split, touched_sealed in specs:
        exists = path.is_file()
        sha = hashlib.sha256(path.read_bytes()).hexdigest() if exists else None
        artifacts.append(
            {
                "artifact": name,
                "path": path.as_posix(),
                "producer": producer,
                "split": split,
                "exists": exists,
                "sha256": sha,
                "sealed_touched_in_this_run": touched_sealed,
            }
        )
    manifest = stamp(
        cfg,
        repro_sealed=repro_sealed,
        full_rebuild=full_rebuild,
        sealed_touched_in_this_run=repro_sealed,
        step_statuses=step_statuses,
        artifacts=artifacts,
    )
    write_json(out_eval / "build_manifest.json", manifest)
    return manifest


def _run_efficiency_subprocess(cfg: Config) -> dict[str, object]:
    """Run ``python -m trilens.cli efficiency`` in an isolated child process so OS peak RSS stays clean.

    Running ``run_efficiency`` in-process inside ``evaluate_all()`` inherits the multi-GB OS peak
    working set of earlier full-evaluation stages (core + forensic audits + workbook experiments).
    Spawning a clean child process guarantees ``outputs/eval/efficiency.json`` reports true
    standalone streaming memory (working set & OS peak RSS).
    """
    cand_root = cfg.paths.outputs.resolve().parent
    repo_root = cand_root if (cand_root / "configs" / "default.toml").is_file() else Path.cwd()
    cmd = [sys.executable, "-m", "trilens.cli", "efficiency"]
    env = os.environ.copy()
    src_dir = (repo_root / "src").resolve()
    if src_dir.is_dir():
        prev_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{src_dir}{os.pathsep}{prev_pp}" if prev_pp else str(src_dir)
    logger.bind(cmd=cmd, cwd=repo_root.as_posix()).info(
        "running efficiency benchmark in isolated subprocess for clean standalone RSS"
    )
    subprocess.run(cmd, cwd=repo_root, env=env, check=True)
    eff_path = cfg.paths.outputs / "eval" / "efficiency.json"
    return json.loads(eff_path.read_text(encoding="utf-8"))


def check_non_sealed_prerequisites(cfg: Config) -> None:
    """Fail cleanly with an explicit prerequisite list if any required non-sealed dev artifact is missing.

    Strictly checks ONLY development / non-sealed files (NEVER touches ``sealed_test``, ``uwf_zeekdata24``,
    or ``outputs/test_access.jsonl``) so ``evaluate_all(cfg, repro_sealed=False)`` never silently skips
    critical inputs on a partial checkout.
    """
    required: list[tuple[str, Path, str]] = [
        ("processed windows parquet", cfg.paths.processed / "windows.parquet", "just prepare"),
        ("processed events parquet", cfg.paths.processed / "events.parquet", "just prepare"),
        ("processed strings parquet", cfg.paths.processed / "strings.parquet", "just prepare"),
        ("frozen operating thresholds", cfg.pipeline.thresholds_file, "just thresholds"),
        ("training supervision ledger", cfg.paths.outputs / "ledger.json", "just train"),
        ("release checkpoint manifest", cfg.paths.checkpoints / "release" / "manifest.json", "just train"),
    ]
    missing = [(label, path, hint) for label, path, hint in required if not path.is_file()]
    if missing:
        lines = [f"  - {label}: {path.as_posix()} (build via `{hint}`)" for label, path, hint in missing]
        raise FileNotFoundError(
            "Non-sealed evaluation rebuild is missing required development prerequisite(s):\n"
            + "\n".join(lines)
        )


def evaluate_all(
    cfg: Config,
    *,
    skip_figures: bool = False,
    render_figures: bool = True,
    retrain_host_disjoint: bool = False,
    repro_sealed: bool = False,
    full_rebuild: bool = False,
) -> dict[str, object]:
    """Single-process cached runner executing the entire evaluation suite (zero sealed reads by default).

    Loads ``Scorer``, ``Thresholds``, ``Ledger``, and processed data splits ONCE, then runs:
    ``sync_lofo -> evaluate -> ambiguous_sensitivity -> matched_budget -> forensic_audits ->
    workbook_experiments -> efficiency -> fair_fusion -> (host_disjoint, refit_ablations, multiseed_eval) ->
    ablations -> robustness -> probes -> failure_taxonomy -> compare -> drift_simulation -> render_figures ->
    build_manifest``.

    Sealed-split replay is opt-in (``repro_sealed=True`` via ``just evaluate-repro-sealed``) so
    ordinary ``just evaluate`` never touches ``sealed_test`` or ``UWF-ZeekData24``. Pass
    ``full_rebuild=True`` (``just evaluate-full``) to recompute the multi-seed refit ablations,
    5-seed pipeline evaluation, and 3-fold host-disjoint neural folds from scratch (requires
    per-seed checkpoints from ``just train-multiseed``).
    """
    check_non_sealed_prerequisites(cfg)

    from trilens.evaluation.ablations import run_ablations
    from trilens.evaluation.compare import run_compare
    from trilens.evaluation.failure_analysis import run_failure_taxonomy
    from trilens.evaluation.fair_comparison import run_fair_fusion_and_switch
    from trilens.evaluation.figures import render_all_figures
    from trilens.evaluation.forensic_audits import run_forensic_audits
    from trilens.evaluation.host_disjoint import run_host_disjoint_folds
    from trilens.evaluation.lofo import sync_lofo_gate_thresholds
    from trilens.evaluation.matched_budget import run_matched_budget_and_cost_decomp
    from trilens.evaluation.multiseed_eval import run_multiseed_pipeline_and_h2
    from trilens.evaluation.probes import run_probes
    from trilens.evaluation.refit_ablations import resolve_seed_checkpoints, run_refit_modality_ablations
    from trilens.evaluation.robustness import _load_split_events, run_robustness
    from trilens.evaluation.workbook_experiments import run_workbook_experiments

    do_figures = bool(render_figures and not skip_figures)
    t0 = time.time()
    scorer = Scorer(cfg)
    th = load_thresholds(cfg.pipeline.thresholds_file)
    ledger = Ledger(cfg.paths.outputs / "ledger.json", cfg.ledger)
    tr = load_windows(cfg, ("train",), purpose="evaluate-all-train")
    va = load_windows(cfg, ("val",), purpose="evaluate-all-val")
    te = load_windows(cfg, ("report_test",), purpose="evaluate-all-report-test")
    cic_ws = _load_cic_window_set(cfg, floor_1s=False)
    base_ev_te = _load_split_events(cfg, te.meta["window_id"].to_list())
    base_ev_va = _load_split_events(cfg, va.meta["window_id"].to_list()[:200])
    step_statuses: dict[str, str] = {}

    sync_lofo_gate_thresholds(cfg, th)
    core = evaluate(
        cfg,
        scorer=scorer,
        th=th,
        tr=tr,
        va=va,
        te=te,
        cic_ws=cic_ws,
        ledger=ledger,
        refresh_sealed=repro_sealed,
        render_figures=do_figures,
    )
    step_statuses["core"] = "rebuilt_with_sealed_replay" if repro_sealed else "rebuilt_non_sealed"

    amb = run_ambiguous_sensitivity(cfg, scorer=scorer, th=th, te=te)
    step_statuses["ambiguous_sensitivity"] = "rebuilt"

    run_matched_budget_and_cost_decomp(cfg, scorer=scorer, th=th, tr=tr, va=va, te=te, ledger=ledger)
    step_statuses["matched_budget"] = "rebuilt"

    run_forensic_audits(
        cfg, scorer=scorer, th=th, tr=tr, va=va, te=te, cic_ws=cic_ws, ledger=ledger, run_workbook=False
    )
    step_statuses["forensic_audits"] = "rebuilt"

    run_workbook_experiments(cfg, scorer=scorer, th=th, tr=tr, va=va, te=te, cic_ws=cic_ws, ledger=ledger)
    step_statuses["workbook_experiments"] = "rebuilt"

    eff = _run_efficiency_subprocess(cfg)
    step_statuses["efficiency"] = "rebuilt"

    run_fair_fusion_and_switch(cfg, scorer=scorer, th=th, tr=tr, va=va, te=te)
    step_statuses["fair_fusion"] = "rebuilt"

    hd_path = cfg.paths.outputs / "eval" / "host_disjoint_folds.json"
    if not (retrain_host_disjoint or full_rebuild) and hd_path.is_file():
        hd = json.loads(hd_path.read_text(encoding="utf-8"))
        step_statuses["host_disjoint"] = "reused_committed"
        logger.bind(path=hd_path.as_posix()).info(
            "reusing existing host_disjoint_folds.json (pass --full-rebuild to retrain 3 neural folds)"
        )
    else:
        hd = run_host_disjoint_folds(cfg, tr=tr, va=va, ledger=ledger)
        step_statuses["host_disjoint"] = "rebuilt"

    # Per-seed producers (require optional gitignored per-seed checkpoints from `just train-multiseed`)
    seed_ckpts = resolve_seed_checkpoints(cfg)
    has_all_seed_ckpts = bool(
        len(seed_ckpts["conn"]) >= len(cfg.scratch_seeds)
        and len(seed_ckpts["image"]) >= len(cfg.scratch_seeds)
        and len(seed_ckpts["text"]) >= 1
    )
    refit_path = cfg.paths.outputs / "eval" / "refit_modality_ablations.json"
    ms_path = cfg.paths.outputs / "eval" / "multiseed_pipeline.json"
    if full_rebuild:
        if not has_all_seed_ckpts:
            raise RuntimeError(
                "full_rebuild requires per-seed checkpoints from `just train-multiseed` "
                f"(found conn={len(seed_ckpts['conn'])}, image={len(seed_ckpts['image'])}, "
                f"text={len(seed_ckpts['text'])})"
            )
        run_refit_modality_ablations(cfg, tr=tr, va=va, te=te)
        step_statuses["refit_ablations"] = "rebuilt"
        run_multiseed_pipeline_and_h2(cfg, tr=tr, va=va, te=te, ledger=ledger)
        step_statuses["multiseed_eval"] = "rebuilt"
    else:
        if not refit_path.is_file() and has_all_seed_ckpts:
            run_refit_modality_ablations(cfg, tr=tr, va=va, te=te)
            step_statuses["refit_ablations"] = "rebuilt"
        else:
            step_statuses["refit_ablations"] = (
                "reused_committed" if refit_path.is_file() else "missing_seed_checkpoints"
            )
        if not ms_path.is_file() and has_all_seed_ckpts:
            run_multiseed_pipeline_and_h2(cfg, tr=tr, va=va, te=te, ledger=ledger)
            step_statuses["multiseed_eval"] = "rebuilt"
        else:
            step_statuses["multiseed_eval"] = (
                "reused_committed" if ms_path.is_file() else "missing_seed_checkpoints"
            )

    abl = run_ablations(cfg, scorer=scorer, th=th, tr=tr, va=va, te=te)
    step_statuses["ablations"] = "rebuilt"
    rob = run_robustness(cfg, scorer=scorer, th=th, va=va, te=te, base_ev=base_ev_te)
    step_statuses["robustness"] = "rebuilt"
    prb = run_probes(cfg, scorer=scorer, th=th, va=va, base_ev=base_ev_va)
    step_statuses["probes"] = "rebuilt"
    fail = run_failure_taxonomy(
        cfg, scorer=scorer, th=th, va=va, te=te, cic_ws=cic_ws, include_sealed=repro_sealed
    )
    step_statuses["failure_taxonomy"] = (
        "rebuilt_with_sealed_replay" if repro_sealed else str(fail.get("sealed_status", "rebuilt_non_sealed"))
    )
    comp = run_compare(cfg)
    step_statuses["compare"] = "rebuilt"
    try:
        from trilens.monitoring.monitor import run_drift_simulation

        drift_params = inspect.signature(run_drift_simulation).parameters
        if "scorer" in drift_params:
            run_drift_simulation(cfg, scorer=scorer, val_ws=va, report_ws=te)
        else:
            run_drift_simulation(cfg)
        step_statuses["drift_simulation"] = "rebuilt"
    except Exception as exc:
        step_statuses["drift_simulation"] = f"skipped: {exc}"
        logger.bind(error=str(exc)).warning("drift simulation inside evaluate_all skipped")
    ret_eval_path = cfg.paths.outputs / "eval" / "retrieval_eval.json"
    if (cfg.retrieval.model_dir / "model.safetensors").is_file() and cfg.retrieval.index_file.is_file():
        try:
            from trilens.retrieval.evidence import EvidenceRetriever, evaluate_retrieval_benchmark

            ret_obj = EvidenceRetriever(
                cfg.retrieval.model_dir, cfg.retrieval.index_file, max_length=cfg.retrieval.max_length
            )
            bench = evaluate_retrieval_benchmark(ret_obj, k=cfg.retrieval.top_k)
            write_json(
                ret_eval_path,
                stamp(cfg, **{k: v for k, v in bench.items() if k != "details"}, details=bench["details"]),
            )
            step_statuses["retrieval_eval"] = "rebuilt"
        except Exception as exc:
            step_statuses["retrieval_eval"] = (
                f"reused_on_error: {exc}" if ret_eval_path.is_file() else f"error: {exc}"
            )
            logger.bind(error=str(exc)).warning("retrieval_eval refresh inside evaluate_all skipped")
    else:
        step_statuses["retrieval_eval"] = "reused_committed" if ret_eval_path.is_file() else "missing"

    fb_sim_path = cfg.paths.outputs / "feedback" / "retrain_simulation.json"
    try:
        from trilens.pipeline.feedback import simulate_retrain

        simulate_retrain(cfg)
        step_statuses["retrain_simulation"] = "rebuilt"
    except Exception as exc:
        step_statuses["retrain_simulation"] = (
            f"reused_on_error: {exc}" if fb_sim_path.is_file() else f"error: {exc}"
        )
        logger.bind(error=str(exc)).warning("retrain_simulation refresh inside evaluate_all skipped")

    try:
        from trilens.models.params import check_limits, parameter_table

        ptbl = parameter_table(cfg)
        p_out = cfg.paths.outputs / "params"
        p_out.mkdir(parents=True, exist_ok=True)
        ptbl.write_csv(p_out / "parameter_table.csv")
        p_probs = check_limits(ptbl)
        write_json(p_out / "parameter_check.json", stamp(cfg, violations=p_probs, rows=ptbl.to_dicts()))
        step_statuses["params"] = "rebuilt" if not p_probs else f"violations: {p_probs}"
    except Exception as exc:
        step_statuses["params"] = f"error: {exc}"
        logger.bind(error=str(exc)).warning("params refresh inside evaluate_all skipped")

    figs = render_all_figures(cfg) if do_figures else {}
    step_statuses["figures"] = "rebuilt" if do_figures else "skipped"
    _write_build_manifest(
        cfg, repro_sealed=repro_sealed, full_rebuild=full_rebuild, step_statuses=step_statuses
    )

    elapsed = round(time.time() - t0, 1)
    logger.bind(seconds=elapsed, peak_rss_mb=round(peak_rss_mb(), 1)).info("evaluate_all complete")
    return {
        "seconds": elapsed,
        "core_windows": core.windows,
        "ambiguous_windows": amb.get("excluded_ambiguous_count"),
        "host_disjoint_hgb_f1": hd["host_disjoint_oof"]["calibrated_hgb"]["multi_host_macro_f1"],  # type: ignore[index]
        "ablation_rows": len(abl["rows"]),  # type: ignore[arg-type]
        "robustness_rows": len(rob["rows"]),  # type: ignore[arg-type]
        "probes_passed": prb.get("passed_count"),
        "best_throughput_conn_s": eff.get("best_throughput_conn_s"),
        "failure_splits": list(fail.get("split_summaries", {})),  # type: ignore[arg-type]
        "targets_met": sum(1 for t in comp["targets"] if t["status"] == "met"),  # type: ignore[index]
        "step_statuses": step_statuses,
        "figures": figs,
    }


def compare(cfg: Config) -> dict[str, object]:
    """Run TriLens vs baselines side-by-side comparison and write ``outputs/eval/comparison_summary.json``."""
    from trilens.evaluation.compare import run_compare

    return run_compare(cfg)


def evaluate_strings(
    cfg: Config,
    scorer: Scorer,
    ledger: Ledger | None = None,
    *,
    return_raw: bool = False,
) -> dict[str, object] | tuple[dict[str, object], np.ndarray | None, np.ndarray | None]:
    """String model vs char n-gram LR vs length/entropy control on the value-disjoint string test split."""
    from trilens.data.strings import shape_features
    from trilens.models.text import score_and_embed_strings

    sset = pl.read_parquet(cfg.paths.processed / "strings.parquet")
    tr, te = sset.filter(pl.col("split") == "train"), sset.filter(pl.col("split") == "test").sort("id")
    y = te["label"].to_numpy()
    clusters = np.where(te["source"] == "umudga", te["group"], te["id"]).astype(str)
    max_len = _text_max_length(cfg)
    raw_logits: np.ndarray | None = None
    if scorer.text is not None and scorer.tok is not None:
        raw_logits, _ = score_and_embed_strings(scorer.text, scorer.tok, te["text"].to_list(), max_len)
        p_model = 1.0 / (1.0 + np.exp(-np.clip(raw_logits.astype(np.float64), -40.0, 40.0)))
    else:
        p_model = np.full(te.height, 0.5, dtype=np.float64)

    tr_ids = tr["id"].to_list()
    ngram = bl.char_ngram_lr(
        tr["text"].to_list(), tr["label"].to_numpy(), cfg.seed, ledger=ledger, ids=tr_ids
    )
    shape = bl.shape_lr(tr["text"].to_list(), tr["label"].to_numpy(), cfg.seed, ledger=ledger, ids=tr_ids)

    model_label = (
        "all-MiniLM-L6-v2 (fine-tuned, 22.7M)"
        if cfg.text.production_backbone == "minilm"
        else "ModernBERT-base + LoRA"
    )
    systems = {
        model_label: p_model,
        "char 2-5-gram LR": ngram.predict_proba(te["text"].to_list())[:, 1],
        "length/entropy LR (control)": shape.predict_proba(shape_features(te["text"].to_list()))[:, 1],
    }
    ev = cfg.evaluation
    res = {}
    for name, p in systems.items():

        def auroc(idx: np.ndarray, p: np.ndarray = p) -> float:
            return float(roc_auc_score(y[idx], p[idx])) if len(set(y[idx])) == 2 else np.nan

        def f1(idx: np.ndarray, p: np.ndarray = p) -> float:
            return float(f1_score(y[idx], p[idx] >= 0.5, zero_division=0))

        a = cluster_bootstrap(auroc, clusters, ev.bootstrap_resamples, cfg.seed, ev.ci_level)
        f = cluster_bootstrap(f1, clusters, ev.bootstrap_resamples, cfg.seed, ev.ci_level)
        per_source = {
            src: float(((p >= 0.5) == (y == 1))[(te["source"] == src).to_numpy()].mean())
            for src in sorted(te["source"].unique().to_list())
        }
        res[name] = {
            "auroc": dict(zip(("value", "ci_low", "ci_high"), a, strict=True)),
            "f1_at_0_5": dict(zip(("value", "ci_low", "ci_high"), f, strict=True)),
            "precision_at_0_5": float(precision_score(y, p >= 0.5, zero_division=0)),
            "recall_at_0_5": float(recall_score(y, p >= 0.5, zero_division=0)),
            "accuracy_by_source": per_source,
        }
    out = {"items": te.height, "train_items": tr.height, "dga_test_families_heldout": True, "systems": res}
    if return_raw:
        return out, raw_logits, y
    return out


def measure_latency(cfg: Config, scorer: Scorer, va: WindowSet, th: Thresholds) -> dict[str, object]:
    """Per-window scoring latency (batch of one, warm, CPU) on validation windows: conn, strings, decision."""
    import platform

    import torch

    from trilens.data.dataset import collate

    n = min(cfg.evaluation.latency_windows, len(va))
    idx = np.random.default_rng(cfg.seed).choice(len(va), n, replace=False)
    strings = [list(x or []) for x in va.meta["strings"].to_list()]
    scorer.cache.clear()
    scorer.lru_cache.clear()
    conn_ms, str_ms, total_ms = [], [], []
    for i in idx:
        t0 = time.perf_counter()
        x, pad, ctx = collate([va.events[i]], va.context[i : i + 1], cfg.data.max_events)
        with torch.inference_mode():
            logits = scorer.conn(x, pad, ctx).numpy()
        t1 = time.perf_counter()
        s = scorer.string_scores([strings[i]])
        t2 = time.perf_counter()
        decide(softmax(logits, th.temperature), s, [[]], th.theta, th.tau_m, th.tau_s)
        t3 = time.perf_counter()
        conn_ms.append((t1 - t0) * 1e3)
        str_ms.append((t2 - t1) * 1e3)
        total_ms.append((t3 - t0) * 1e3)

    def q(v: list[float]) -> dict[str, float]:
        return {
            "p50": float(np.percentile(v, 50)),
            "p95": float(np.percentile(v, 95)),
            "max": float(np.max(v)),
        }

    return {
        "windows": n,
        "conn_ms": q(conn_ms),
        "strings_ms": q(str_ms),
        "window_total_ms": q(total_ms),
        "threads": torch.get_num_threads(),
        "machine": platform.processor() or platform.machine(),
        "peak_rss_mb": peak_rss_mb(),
        "note": "string cache cleared first; repeated strings hit the LRU cache",
    }


def _fmt(m: Interval, pct: bool = False) -> str:
    k, d = (100, 1) if pct else (1, 3)
    return f"{m.value * k:.{d}f} [{m.ci_low * k:.{d}f}, {m.ci_high * k:.{d}f}]"


def write_tables(cfg: Config, r: EvaluationResult) -> None:
    """Markdown/CSV result tables for the report (outputs/eval/results_table.md, strings_table.md)."""
    out = cfg.paths.outputs / "eval"
    lines = [
        "| System | Known macro-F1 | Unknown->normal leakage % (primary) | Benign false-escalation % | "
        "Held-out http benign % | OOD AUROC | Cost S1 / 1k (primary) | Cost S0 / 1k (literal) | Escalations / 1k |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    rows = []
    for s in r.systems:
        ood = _fmt(s.ood_auroc_heldout) if s.ood_auroc_heldout is not None else "n/a"
        c1 = s.cost_s1_per_1000 or s.cost_per_1000
        c0 = s.cost_s0_per_1000 or s.cost_per_1000
        lines.append(
            f"| {s.system} | {_fmt(s.known_macro_f1)} | {_fmt(s.unknown_to_normal_leakage, True)} | "
            f"{_fmt(s.benign_false_escalation, True)} | {_fmt(s.heldout_service_false_escalation, True)} | "
            f"{ood} | {c1.value:.1f} [{c1.ci_low:.1f}, {c1.ci_high:.1f}] | "
            f"{c0.value:.1f} [{c0.ci_low:.1f}, {c0.ci_high:.1f}] | {s.escalations_per_1000.value:.0f} |"
        )
        rows.append({"system": s.system, **{k: v.value for k, v in s if isinstance(v, Interval)}})
    lines.append("")
    lines.append(
        f"report_test windows: {r.windows}; 95% cluster-bootstrap intervals (host x hour, "
        f"{cfg.evaluation.bootstrap_resamples} resamples); thresholds chosen on validation/LOFO under S1. "
        "OOD AUROC compares held-out unseen attacks against all known windows (benign + known attacks); "
        "Known macro-F1 averages over all 6 known classes (benign + 5 known attack families)."
    )
    (out / "results_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    pl.DataFrame(rows).write_csv(out / "results_table.csv")

    sl = ["| String model | AUROC | F1 at 0.5 | Precision | Recall |", "|---|---|---|---|---|"]
    for name, m in r.strings.systems.items():
        sl.append(
            f"| {name} | {_fmt(m.auroc)} | {_fmt(m.f1_at_0_5)} | {m.precision_at_0_5:.3f} | {m.recall_at_0_5:.3f} |"
        )
    sl.append("")
    sl.append(
        f"String test items: {r.strings.items} (DGA test families never seen in training; hard negatives included)."
    )
    (out / "strings_table.md").write_text("\n".join(sl) + "\n", encoding="utf-8", newline="\n")


def log_headline(r: EvaluationResult) -> None:
    """Log the headline metrics as bound fields: one record per system, one per calibration (ECE) entry."""
    for s in r.systems:
        logger.bind(
            system=s.system,
            known_macro_f1=s.known_macro_f1.value,
            leakage=s.unknown_to_normal_leakage.value,
            cost_per_1000=s.cost_per_1000.value,
        ).info("system metrics")
    for label, c in r.calibration.items():
        logger.bind(
            calibration=label,
            ece_equal_width=c.ece_equal_width,
            ece_equal_mass=c.ece_equal_mass,
        ).info("calibration")
