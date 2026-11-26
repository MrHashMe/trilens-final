"""Fair same-budget model comparison and selective multimodal switch study (Rank 4, zero sealed reads).

Resolves the +2,153-label validation-fitting confound in exploratory late-fusion stacking by comparing
every model under ONE identical training-label budget (``9,050`` items, ``0`` validation labels for
weight fitting) and ONE validation benign-FPR cap (1.5% and 2.0%), with host-clustered paired
bootstrap 95% confidence intervals (``bootstrap_resamples=2000``) on ``report_test`` and A11
controlled beacon recall across all comparators.

Fixes v1.4 P0/P1 audit findings:
1. Empirical per-window latencies from ``efficiency.json`` (matched ``n=200`` full & genuine 256-d
   Conn-only arrays) and TRUE bimodal empirical mixture quantiles (zero marginal quantile addition,
   zero linear median interpolation).
2. Both 2-way ``{Full, Conn}`` Oracle S1 (apples-to-apples for the 2-way switch) AND 3-way
   ``{Full, Conn, Fixed Logit Avg}`` Oracle S1.
3. Explicitly separates 0-val-param raw Fixed Logit Average vs 1-param temp-scaled Fixed Logit
   Average, audits in-sample Stage-1 logit overfitting in train-only LogisticRegression stacking,
   and distinguishes weight labels (0) from calibration parameters fitted on ``val``.
4. Adds a **joint val-cap-tuned Selective Switch** that jointly selects ``(Full, Conn)`` operating
   thresholds strictly on ``val`` so the switched ensemble respects ``val benign FPR <= cap``.
"""

from __future__ import annotations

import csv
import json

import numpy as np
from loguru import logger
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, log_loss
from sklearn.model_selection import GroupKFold

from trilens.data.dataset import UNKNOWN, WindowSet, classes, load_windows
from trilens.evaluation.ablations import build_a11_beacon_benchmark
from trilens.evaluation.bootstrap import cluster_bootstrap, paired_difference
from trilens.evaluation.calibration import (
    apply_calibration,
    fit_temperature,
    fit_validated_calibrator,
    softmax,
)
from trilens.evaluation.costs import cost_per_1000, window_costs_v2
from trilens.evaluation.evaluate import _open_world
from trilens.evaluation.matched_budget import _decide_compat, _host_clusters, _tune_on_val_for_cap
from trilens.evaluation.metrics import (
    macro_f1_breakdown,
    ood_auroc_comparators,
    paired_known_attack_attribution,
    safe_ci_dict,
)
from trilens.evaluation.scoring import score_window_set
from trilens.models.ood import DeepKNN, l2_normalize
from trilens.models.train import predict_conn, predict_image
from trilens.pipeline.triage import OFF, Scorer, Thresholds, load_thresholds
from trilens.utils.config import Config
from trilens.utils.provenance import stamp, write_json

FAIR_CSV_COLUMNS: list[str] = [
    "tier",
    "model",
    "val_fpr_cap",
    "extra_val_labels_for_weights",
    "val_calibration_params",
    "achieved_val_fpr",
    "achieved_test_fpr",
    "test_fpr_ci_low",
    "test_fpr_ci_high",
    "unknown_to_normal_leakage",
    "leakage_ci_low",
    "leakage_ci_high",
    "unknown_named_as_known",
    "known_macro_f1",
    "f1_ci_low",
    "f1_ci_high",
    "a11_beacon_recall",
    "cost_s1_per_1000",
    "cost_s1_ci_low",
    "cost_s1_ci_high",
    "escalations_per_1000",
    "routed_to_full_frac",
    "modeled_p50_ms",
    "modeled_p95_ms",
    "ood_auroc_vs_all_known",
    "ood_auroc_vs_benign",
]


def _weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    """Exact empirical quantile of a discrete weighted distribution (no linear median mixing)."""
    v = np.asarray(values, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    if v.size == 0:
        return 0.0
    order = np.argsort(v, kind="mergesort")
    vs = v[order]
    ws = w[order]
    tot = float(ws.sum())
    if tot <= 0.0:
        return float(np.percentile(vs, q * 100.0))
    ws = ws / tot
    cdf = np.cumsum(ws)
    cdf_mid = cdf - 0.5 * ws
    return float(np.interp(float(np.clip(q, 0.0, 1.0)), cdf_mid, vs))


def empirical_mixture_quantiles(
    full_ms: np.ndarray,
    conn_ms: np.ndarray,
    routed_full_frac: float,
    *,
    matched_route_mask: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute TRUE empirical bimodal mixture p50/p95 latencies from per-window arrays.

    Never adds marginal stage quantiles and never linearly interpolates medians. Computes BOTH:
    - ``weighted_mixture_p50_ms`` / ``p95_ms``: exact CDF inversion of
      ``q * F_full(x) + (1 - q) * F_conn(x)`` at ``q = routed_full_frac``.
    - ``matched_window_p50_ms`` / ``p95_ms`` (when ``matched_route_mask`` is supplied): exact
      empirical quantiles of ``np.where(matched_route_mask, full_ms, conn_ms)`` on the matched
      ``n=200`` windows, capturing correlation between routing predicate (e.g., text presence)
      and per-window latency.
    """
    f_arr = np.asarray(full_ms, dtype=np.float64)
    c_arr = np.asarray(conn_ms, dtype=np.float64)
    q = float(np.clip(routed_full_frac, 0.0, 1.0))

    if q <= 0.0:
        wm_p50 = float(np.percentile(c_arr, 50)) if c_arr.size else 0.0
        wm_p95 = float(np.percentile(c_arr, 95)) if c_arr.size else 0.0
    elif q >= 1.0:
        wm_p50 = float(np.percentile(f_arr, 50)) if f_arr.size else 0.0
        wm_p95 = float(np.percentile(f_arr, 95)) if f_arr.size else 0.0
    else:
        vals = np.concatenate([f_arr, c_arr])
        wts = np.concatenate(
            [
                np.full(f_arr.size, q / max(f_arr.size, 1), dtype=np.float64),
                np.full(c_arr.size, (1.0 - q) / max(c_arr.size, 1), dtype=np.float64),
            ]
        )
        wm_p50 = _weighted_quantile(vals, wts, 0.50)
        wm_p95 = _weighted_quantile(vals, wts, 0.95)

    out: dict[str, float] = {
        "weighted_mixture_p50_ms": round(wm_p50, 2),
        "weighted_mixture_p95_ms": round(wm_p95, 2),
    }
    if (
        matched_route_mask is not None
        and len(matched_route_mask) == len(f_arr) == len(c_arr)
        and len(f_arr) > 0
    ):
        routed = np.where(np.asarray(matched_route_mask, dtype=bool), f_arr, c_arr)
        mp50 = float(np.percentile(routed, 50))
        mp95 = float(np.percentile(routed, 95))
        out["matched_window_p50_ms"] = round(mp50, 2)
        out["matched_window_p95_ms"] = round(mp95, 2)
        out["p50_ms"] = round(mp50, 2)
        out["p95_ms"] = round(mp95, 2)
    else:
        out["p50_ms"] = round(wm_p50, 2)
        out["p95_ms"] = round(wm_p95, 2)
    return out


def _rate_fn(mask: np.ndarray, hit: np.ndarray):  # noqa: ANN202
    def _f(idx: np.ndarray) -> float:
        m = mask[idx]
        return float(hit[idx][m].mean()) if m.any() else float("nan")

    return _f


def _macro_f1_fn(y: np.ndarray, pred: np.ndarray, n_cls: int):  # noqa: ANN202
    labels = list(range(n_cls))

    def _f(idx: np.ndarray) -> float:
        k = idx[y[idx] != UNKNOWN]
        if len(k) == 0:
            return float("nan")
        return float(f1_score(y[k], pred[k], average="macro", labels=labels, zero_division=0))

    return _f


def _cost_fn(per_win: np.ndarray):  # noqa: ANN202
    def _f(idx: np.ndarray) -> float:
        return float(per_win[idx].mean() * 1000.0)

    return _f


def _ci_dict(fn, clusters: np.ndarray, n_resamples: int, seed: int, level: float) -> dict[str, float] | None:  # noqa: ANN001
    p, lo, hi = cluster_bootstrap(fn, clusters, n_resamples, seed, level)
    return safe_ci_dict(p, lo, hi, digits=4, value_key="value")


def _paired_ci(
    fn_a,  # noqa: ANN001
    fn_b,  # noqa: ANN001
    clusters: np.ndarray,
    n_resamples: int,
    seed: int,
    level: float,
    *,
    digits: int = 4,
) -> dict[str, float] | None:
    d, lo, hi = paired_difference(fn_a, fn_b, clusters, n_resamples, seed, level)
    return safe_ci_dict(d, lo, hi, digits=digits, value_key="diff")


def _fit_train_only_oof_stacker(
    z_conn_tr: np.ndarray,
    z_img_tr: np.ndarray,
    q_txt_tr: np.ndarray,
    y_tr: np.ndarray,
    hosts_tr: np.ndarray,
    seed: int,
) -> tuple[LogisticRegression, float, int, dict[str, object]]:
    """Fit L2-regularized multinomial logistic stacking strictly on ``train`` via host-grouped CV.

    Uses ZERO validation labels for meta-model weight fitting. Explicitly audits in-sample Stage-1
    logit accuracy and regularization grid saturation so any in-sample overfitting is transparent.
    """
    known = y_tr != UNKNOWN
    has_txt_tr = (~np.isnan(q_txt_tr)).astype(np.float64)[:, None]
    q_fill_tr = np.where(np.isnan(q_txt_tr), 0.0, q_txt_tr).astype(np.float64)[:, None]
    x_tr = np.concatenate([z_conn_tr[known], z_img_tr[known], q_fill_tr[known], has_txt_tr[known]], axis=1)
    yk = y_tr[known]
    hk = hosts_tr[known]
    n_hosts = int(len(set(hk.tolist())))
    n_splits = min(5, max(2, n_hosts))
    best_c = 0.25
    best_loss = float("inf")
    n_cls = int(z_conn_tr.shape[1])
    c_grid = (0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0)

    if n_hosts >= 2:
        gkf = GroupKFold(n_splits=n_splits)
        splits = list(gkf.split(x_tr, yk, groups=hk))
        for c_val in c_grid:
            oof = np.zeros((len(yk), n_cls), dtype=np.float64)
            valid = True
            for tr_i, va_i in splits:
                if len(set(yk[tr_i].tolist())) < 2:
                    valid = False
                    break
                clf = LogisticRegression(C=c_val, max_iter=500, random_state=seed)
                clf.fit(x_tr[tr_i], yk[tr_i])
                p = np.full((len(va_i), n_cls), 1e-6, dtype=np.float64)
                p[:, clf.classes_] = clf.predict_proba(x_tr[va_i])
                p /= p.sum(axis=1, keepdims=True)
                oof[va_i] = p
            if valid:
                oof_clip = np.clip(oof, 1e-6, 1.0)
                oof_clip = oof_clip / oof_clip.sum(axis=1, keepdims=True)
                loss = float(log_loss(yk, oof_clip, labels=list(range(n_cls))))
                if loss < best_loss:
                    best_loss = loss
                    best_c = c_val

    final_clf = LogisticRegression(C=best_c, max_iter=500, random_state=seed)
    final_clf.fit(x_tr, yk)

    conn_tr_acc = float(accuracy_score(yk, z_conn_tr[known].argmax(axis=1))) if len(yk) else 0.0
    img_tr_acc = float(accuracy_score(yk, z_img_tr[known].argmax(axis=1))) if len(yk) else 0.0
    stk_tr_acc = float(accuracy_score(yk, final_clf.predict(x_tr))) if len(yk) else 0.0
    audit: dict[str, object] = {
        "train_conn_in_sample_acc": round(conn_tr_acc, 6),
        "train_img_in_sample_acc": round(img_tr_acc, 6),
        "train_stacker_in_sample_acc": round(stk_tr_acc, 6),
        "cv_oof_log_loss_on_insample_logits": round(best_loss, 6) if np.isfinite(best_loss) else None,
        "c_grid": list(c_grid),
        "selected_C": float(best_c),
        "c_hit_grid_max": bool(abs(best_c - max(c_grid)) < 1e-12),
        "overfitting_diagnosis": (
            f"Frozen Stage-1 encoders achieve {conn_tr_acc * 100:.2f}% (Conn) and {img_tr_acc * 100:.2f}% (Image) "
            f"in-sample accuracy on train, so train-only LogisticRegression sees near-separable in-sample logits "
            f"(stacker train acc {stk_tr_acc * 100:.2f}%, C={best_c}{', hitting grid max' if abs(best_c - max(c_grid)) < 1e-12 else ''}) "
            "and overfits relative to 0-param Fixed Logit Average. Cross-fitted out-of-fold Stage-1 base encoders "
            "are required to avoid in-sample logit overfit without spending validation labels."
        ),
    }
    return final_clf, float(best_c), int(n_splits), audit


def _stacker_logits(
    clf: LogisticRegression,
    z_conn: np.ndarray,
    z_img: np.ndarray,
    q_txt: np.ndarray,
    n_cls: int,
) -> np.ndarray:
    has_txt = (~np.isnan(q_txt)).astype(np.float64)[:, None]
    q_fill = np.where(np.isnan(q_txt), 0.0, q_txt).astype(np.float64)[:, None]
    x = np.concatenate([z_conn, z_img, q_fill, has_txt], axis=1)
    p = np.full((len(x), n_cls), 1e-6, dtype=np.float64)
    p[:, clf.classes_] = clf.predict_proba(x)
    p = np.clip(p, 1e-7, 1.0)
    p /= p.sum(axis=1, keepdims=True)
    return np.log(p)


def _eval_decisions(
    *,
    model_name: str,
    cap: float,
    extra_val_labels: int,
    val_calibration_params: int,
    achieved_val_fpr: float,
    y_te: np.ndarray,
    probs_te: np.ndarray,
    v_te: np.ndarray,
    f_te: np.ndarray,
    clusters: np.ndarray,
    cfg: Config,
    n_cls: int,
    routed_full_frac: float,
    modeled_p50_ms: float,
    modeled_p95_ms: float,
    a11_beacon_recall: float | None = None,
    ood_scores_te: np.ndarray | None = None,
    extra_latency: dict[str, float] | None = None,
    class_names: list[str] | tuple[str, ...] | None = None,
) -> dict[str, object]:
    ev = cfg.evaluation
    n_res = max(int(ev.bootstrap_resamples), 2000)
    ben = y_te == 0
    unk = y_te == UNKNOWN
    known_atk = (y_te > 0) & (y_te != UNKNOWN)
    esc = v_te != "normal"
    per_s1 = window_costs_v2(cfg.cost_scenarios.S1, y_te, v_te, f_te)
    # Consistent with evaluate.py & matched_budget.py: pure classifier argmax for known_macro_f1
    pred_cls = probs_te.argmax(1).astype(np.int64)
    fpr_ci = _ci_dict(_rate_fn(ben, esc), clusters, n_res, cfg.seed, ev.ci_level)
    leak_ci = _ci_dict(_rate_fn(unk, v_te == "normal"), clusters, n_res, cfg.seed, ev.ci_level)
    f1_ci = _ci_dict(_macro_f1_fn(y_te, pred_cls, n_cls), clusters, n_res, cfg.seed, ev.ci_level)
    s1_ci = _ci_dict(_cost_fn(per_s1), clusters, n_res, cfg.seed, ev.ci_level)
    f1_bd = macro_f1_breakdown(y_te, pred_cls, n_cls, class_names=class_names, digits=4)
    unk_named = round(float((v_te[unk] == "malicious").mean()), 4) if unk.any() else None
    kn_missed = round(float((v_te[known_atk] == "normal").mean()), 4) if known_atk.any() else None
    kn_named = (
        round(float(((v_te[known_atk] == "malicious") & (f_te[known_atk] == y_te[known_atk])).mean()), 4)
        if known_atk.any()
        else None
    )
    if ood_scores_te is not None:
        ood_comp = ood_auroc_comparators(y_te, ood_scores_te, digits=4)
    else:
        ood_comp = {
            "ood_auroc_vs_all_known": None,
            "ood_auroc_vs_all_known_n_pos": int(unk.sum()),
            "ood_auroc_vs_all_known_n_neg": int((y_te >= 0).sum()),
            "ood_auroc_vs_benign": None,
            "ood_auroc_vs_benign_n_pos": int(unk.sum()),
            "ood_auroc_vs_benign_n_neg": int(ben.sum()),
        }
    rec: dict[str, object] = {
        "tier": "Tier B (reused dev report_test)",
        "model": model_name,
        "val_fpr_cap": round(float(cap), 4),
        "extra_val_labels_for_weights": int(extra_val_labels),
        "val_calibration_params": int(val_calibration_params),
        "achieved_val_fpr": round(float(achieved_val_fpr), 4),
        "achieved_test_fpr": fpr_ci["value"] if fpr_ci is not None else None,
        "test_fpr_ci_low": fpr_ci["ci_low"] if fpr_ci is not None else None,
        "test_fpr_ci_high": fpr_ci["ci_high"] if fpr_ci is not None else None,
        "unknown_to_normal_leakage": leak_ci["value"] if leak_ci is not None else None,
        "leakage_ci_low": leak_ci["ci_low"] if leak_ci is not None else None,
        "leakage_ci_high": leak_ci["ci_high"] if leak_ci is not None else None,
        "unknown_named_as_known": unk_named,
        "known_attack_missed": kn_missed,
        "known_attack_named_correctly": kn_named,
        "known_macro_f1": f1_ci["value"] if f1_ci is not None else None,
        "macro_f1_all_6_classes": f1_bd.get("macro_f1_all_6_classes", f1_bd["macro_f1_all_classes"]),
        "macro_f1_present_classes": f1_bd["macro_f1_present_classes"],
        "known_class_support": f1_bd["class_support"],
        "f1_ci_low": f1_ci["ci_low"] if f1_ci is not None else None,
        "f1_ci_high": f1_ci["ci_high"] if f1_ci is not None else None,
        "a11_beacon_recall": round(float(a11_beacon_recall), 4)
        if (a11_beacon_recall is not None and np.isfinite(a11_beacon_recall))
        else None,
        "ood_auroc_heldout": ood_comp["ood_auroc_vs_all_known"],
        **ood_comp,
        "cost_s1_per_1000": round(float(s1_ci["value"]), 2) if s1_ci is not None else None,
        "cost_s1_ci_low": round(float(s1_ci["ci_low"]), 2) if s1_ci is not None else None,
        "cost_s1_ci_high": round(float(s1_ci["ci_high"]), 2) if s1_ci is not None else None,
        "escalations_per_1000": round(float(esc.mean() * 1000.0), 1),
        "routed_to_full_frac": round(float(routed_full_frac), 4),
        "modeled_p50_ms": round(float(modeled_p50_ms), 2),
        "modeled_p95_ms": round(float(modeled_p95_ms), 2),
        "_verdict": v_te,
        "_family": f_te,
        "_per_s1": per_s1,
    }
    if extra_latency:
        rec["latency_detail"] = extra_latency
    return rec


def _load_empirical_latencies(eff_path) -> dict[str, object]:  # noqa: ANN001
    """Load matched per-window Full & Conn-only batch-1 latency arrays from ``efficiency.json``."""
    out: dict[str, object] = {
        "source": "fallback_defaults",
        "full_ms": None,
        "conn_ms": None,
        "has_scorable_text": None,
        "n_events": None,
        "p50_full_ms": 12.1,
        "p95_full_ms": 22.5,
        "p50_conn_ms": 3.5,
        "p95_conn_ms": 7.5,
    }
    if not eff_path.is_file():
        return out
    eff_data = json.loads(eff_path.read_text(encoding="utf-8"))
    pw = eff_data.get("per_window_latency_ms")
    if isinstance(pw, dict) and pw.get("full_neural_ms") and pw.get("conn_only_ms"):
        f_arr = np.asarray(pw["full_neural_ms"], dtype=np.float64)
        c_arr = np.asarray(pw["conn_only_ms"], dtype=np.float64)
        out["source"] = f"efficiency.json::per_window_latency_ms (matched n={len(f_arr)})"
        out["full_ms"] = f_arr
        out["conn_ms"] = c_arr
        out["has_scorable_text"] = np.asarray(pw.get("has_scorable_text", []), dtype=bool)
        out["n_events"] = np.asarray(pw.get("n_events", []), dtype=np.int64)
        out["p50_full_ms"] = round(float(np.percentile(f_arr, 50)), 2)
        out["p95_full_ms"] = round(float(np.percentile(f_arr, 95)), 2)
        out["p50_conn_ms"] = round(float(np.percentile(c_arr, 50)), 2)
        out["p95_conn_ms"] = round(float(np.percentile(c_arr, 95)), 2)
        return out
    # Fallback to summary blocks if efficiency.json lacks per-window arrays
    b1_full = eff_data.get("warm_batch1_full_path") or {}
    b1_conn = eff_data.get("warm_batch1_conn_only_path") or {}
    if isinstance(b1_full, dict) and "full_neural_p50_ms" in b1_full:
        out["p50_full_ms"] = float(b1_full["full_neural_p50_ms"])
        out["p95_full_ms"] = float(b1_full["full_neural_p95_ms"])
        out["source"] = "efficiency.json::warm_batch1_summary"
    if isinstance(b1_conn, dict) and "p50_ms" in b1_conn:
        out["p50_conn_ms"] = float(b1_conn["p50_ms"])
        out["p95_conn_ms"] = float(b1_conn["p95_ms"])
    return out


def run_fair_fusion_and_switch(
    cfg: Config,
    *,
    scorer: Scorer | None = None,
    th: Thresholds | None = None,
    tr: WindowSet | None = None,
    va: WindowSet | None = None,
    te: WindowSet | None = None,
    a11_ws: WindowSet | None = None,
    caps: tuple[float, ...] = (0.015, 0.020),
) -> dict[str, object]:
    """Run same-budget model comparison and FrugalML-style selective multimodal switch study (zero sealed reads)."""
    out_dir = cfg.paths.outputs / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    scorer_obj = scorer or Scorer(cfg)
    th_obj = th or load_thresholds(cfg.pipeline.thresholds_file)
    tr_ws = tr or load_windows(cfg, ("train",), purpose="fair-comparison-train")
    va_ws = va or load_windows(cfg, ("val",), purpose="fair-comparison-val")
    te_ws = te or load_windows(cfg, ("report_test",), purpose="fair-comparison-report-test")
    names = classes(cfg)
    n_cls = len(names)
    clusters_te = _host_clusters(te_ws)
    req_argmax = bool(getattr(cfg.triage, "require_normal_argmax", True))
    ev = cfg.evaluation
    n_res = max(int(ev.bootstrap_resamples), 2000)

    # Load matched empirical batch-1 per-window latencies (zero quantile addition / zero median interpolation!)
    lat_info = _load_empirical_latencies(out_dir / "efficiency.json")
    full_lat_arr: np.ndarray | None = lat_info["full_ms"]  # type: ignore[assignment]
    conn_lat_arr: np.ndarray | None = lat_info["conn_ms"]  # type: ignore[assignment]
    lat_has_txt: np.ndarray | None = lat_info["has_scorable_text"]  # type: ignore[assignment]
    lat_nev: np.ndarray | None = lat_info["n_events"]  # type: ignore[assignment]
    p50_full_ms = float(lat_info["p50_full_ms"])  # type: ignore[arg-type]
    p95_full_ms = float(lat_info["p95_full_ms"])  # type: ignore[arg-type]
    p50_conn_ms = float(lat_info["p50_conn_ms"])  # type: ignore[arg-type]
    p95_conn_ms = float(lat_info["p95_conn_ms"])  # type: ignore[arg-type]

    # Build A11 controlled C2/DGA beacon benchmark once for apples-to-apples beacon recall across ALL models
    if a11_ws is None:
        try:
            a11_obj: WindowSet | None = build_a11_beacon_benchmark(cfg, va_ws, seed=cfg.seed)
        except Exception as exc:
            logger.bind(error=str(exc)).warning("A11 beacon benchmark unavailable in fair_comparison")
            a11_obj = None
    else:
        a11_obj = a11_ws

    # 1. Score val, report_test, and A11 using frozen release encoders (identical rules & no Tier-1 asymmetry)
    sb_va = score_window_set(scorer_obj, va_ws, th_obj, cfg, short_circuit_tier1=False)
    sb_te = score_window_set(scorer_obj, te_ws, th_obj, cfg, short_circuit_tier1=False)
    sb_a11 = (
        score_window_set(scorer_obj, a11_obj, th_obj, cfg, short_circuit_tier1=False)
        if a11_obj is not None and len(a11_obj) > 0
        else None
    )

    # Extract raw Conn & Image logits and embeddings on train/val/report_test (+ A11)
    z_conn_tr, emb_conn_tr = predict_conn(scorer_obj.conn, tr_ws, return_both=True)
    z_conn_va, emb_conn_va = predict_conn(scorer_obj.conn, va_ws, return_both=True)
    z_conn_te, emb_conn_te = predict_conn(scorer_obj.conn, te_ws, return_both=True)
    assert scorer_obj.image is not None and tr_ws.rasters is not None and tr_ws.series is not None
    assert va_ws.rasters is not None and va_ws.series is not None
    assert te_ws.rasters is not None and te_ws.series is not None
    z_img_tr, _ = predict_image(scorer_obj.image, tr_ws.rasters, tr_ws.series, return_both=True)
    z_img_va, _ = predict_image(scorer_obj.image, va_ws.rasters, va_ws.series, return_both=True)
    z_img_te, _ = predict_image(scorer_obj.image, te_ws.rasters, te_ws.series, return_both=True)

    # Conn-only Deep kNN OOD bank fit strictly on train known embeddings (exact same k & metric, genuine 256-d)
    known_tr = tr_ws.y != UNKNOWN
    known_va = va_ws.y != UNKNOWN
    knn_conn = DeepKNN(k=int(cfg.ood.k), metric=cfg.ood.metric, space="fused")
    knn_conn.fit(l2_normalize(emb_conn_tr[known_tr]))
    ood_conn_va = knn_conn.score(l2_normalize(emb_conn_va))
    ood_conn_te = knn_conn.score(l2_normalize(emb_conn_te))

    z_conn_a11 = emb_conn_a11 = z_img_a11 = ood_conn_a11 = None
    if (
        a11_obj is not None
        and sb_a11 is not None
        and a11_obj.rasters is not None
        and a11_obj.series is not None
    ):
        z_conn_a11, emb_conn_a11 = predict_conn(scorer_obj.conn, a11_obj, return_both=True)
        z_img_a11, _ = predict_image(scorer_obj.image, a11_obj.rasters, a11_obj.series, return_both=True)
        ood_conn_a11 = knn_conn.score(l2_normalize(emb_conn_a11))

    # Calibrated Conn & Image probabilities directly from shipped scorer (fit on val known windows)
    p_conn_va = sb_va.probs_conn
    p_conn_te = sb_te.probs_conn
    assert sb_va.probs_img is not None and sb_te.probs_img is not None
    p_img_va = sb_va.probs_img
    p_img_te = sb_te.probs_img

    # C1. Fixed 0-param Logit Average (raw equal blend of calibrated Conn + Image log-probs, 0 extra val params!)
    z_avg_va = 0.5 * (np.log(np.clip(p_conn_va, 1e-7, 1.0)) + np.log(np.clip(p_img_va, 1e-7, 1.0)))
    z_avg_te = 0.5 * (np.log(np.clip(p_conn_te, 1e-7, 1.0)) + np.log(np.clip(p_img_te, 1e-7, 1.0)))
    p_avg_va = softmax(z_avg_va, 1.0)
    p_avg_te = softmax(z_avg_te, 1.0)

    # C2. Fixed Logit Average (1-param scalar temperature recalibrated on val known windows, 0 weight params!)
    t_avg = float(fit_temperature(z_avg_va[known_va], va_ws.y[known_va])) if known_va.any() else 1.0
    p_avg_t_va = softmax(z_avg_va, t_avg)
    p_avg_t_te = softmax(z_avg_te, t_avg)

    # D. Train-only Host-Grouped OOF Logistic Stacking (0 val labels for weights; explicitly audits in-sample overfit + val cal params!)
    sb_tr_q = scorer_obj.string_scores([list(x or []) for x in tr_ws.meta["strings"].to_list()])
    stack_clf, best_c, n_folds_used, stacker_audit = _fit_train_only_oof_stacker(
        z_conn_tr, z_img_tr, sb_tr_q, tr_ws.y, tr_ws.meta["orig_h"].to_numpy().astype(str), cfg.seed
    )
    z_stk_va = _stacker_logits(stack_clf, z_conn_va, z_img_va, sb_va.q_text, n_cls)
    z_stk_te = _stacker_logits(stack_clf, z_conn_te, z_img_te, sb_te.q_text, n_cls)
    cal_stk = fit_validated_calibrator(
        z_stk_va[known_va],
        va_ws.y[known_va],
        clusters=_host_clusters(va_ws)[known_va],
        l2_bias=cfg.calibration.l2_bias,
        cv_folds=cfg.calibration.cv_folds,
        ece_bins=cfg.calibration.ece_bins,
        max_ece_regression=cfg.calibration.max_ece_regression,
    )
    stk_cal_params = (
        (1 + n_cls)
        if cal_stk.method == "bias_temperature"
        else (1 if cal_stk.method == "temperature_only" else 0)
    )
    stacker_audit["val_calibrator_params_fitted"] = int(stk_cal_params)
    stacker_audit["val_calibrator_temperature"] = round(float(cal_stk.temperature), 4)
    stacker_audit["val_calibrator_bias_enabled"] = bool(cal_stk.method == "bias_temperature")
    stacker_audit["val_calibrator_method"] = str(cal_stk.method)
    p_stk_va = apply_calibration(z_stk_va, cal_stk)
    p_stk_te = apply_calibration(z_stk_te, cal_stk)

    # Precompute A11 probabilities for every comparator
    p_conn_a11 = sb_a11.probs_conn if sb_a11 is not None else None
    p_avg_a11 = p_avg_t_a11 = p_stk_a11 = None
    if (
        sb_a11 is not None
        and sb_a11.probs_img is not None
        and z_conn_a11 is not None
        and z_img_a11 is not None
    ):
        z_avg_a11 = 0.5 * (
            np.log(np.clip(sb_a11.probs_conn, 1e-7, 1.0)) + np.log(np.clip(sb_a11.probs_img, 1e-7, 1.0))
        )
        p_avg_a11 = softmax(z_avg_a11, 1.0)
        p_avg_t_a11 = softmax(z_avg_a11, t_avg)
        z_stk_a11 = _stacker_logits(stack_clf, z_conn_a11, z_img_a11, sb_a11.q_text, n_cls)
        p_stk_a11 = apply_calibration(z_stk_a11, cal_stk)

    nv_va_q = np.full(len(va_ws), np.nan, dtype=np.float64)
    nv_te_q = np.full(len(te_ws), np.nan, dtype=np.float64)
    nv_a11_q = (
        np.full(len(a11_obj), np.nan, dtype=np.float64)
        if a11_obj is not None
        else np.zeros(0, dtype=np.float64)
    )

    # Supervision ledger from outputs/ledger.json
    ledger_path = cfg.paths.outputs / "ledger.json"
    neural_items = 9050
    if ledger_path.is_file():
        ldg = json.loads(ledger_path.read_text(encoding="utf-8"))
        neural_items = int(ldg.get("total", ldg.get("used", neural_items)))
    n_val_known = int((va_ws.y != UNKNOWN).sum())

    tau_tx_hi = float(getattr(th_obj, "tau_text_high", OFF))
    tau_tx_sp = str(getattr(th_obj, "tau_text_high_space", cfg.triage.tau_text_high_space))

    def _apply_full_decision(
        probs: np.ndarray,
        sb_ref,  # noqa: ANN001
        sel: dict[str, object],
        nv_q: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        use_d = bool(sel["used_disagreement"])
        lam = float(sel["lambda_ood"])
        return _decide_compat(
            probs,
            sb_ref.q_text if use_d else nv_q,
            sb_ref.rules,
            float(sel["theta"]),
            float(sel["tau_m"]),
            ood_distance=sb_ref.ood_distance if np.isfinite(lam) else None,
            lambda_ood=lam,
            d_traffic=sb_ref.d_traffic if use_d else None,
            delta_traffic=float(th_obj.delta_traffic) if use_d else OFF,
            d_text=sb_ref.d_text if use_d else None,
            delta_text=float(th_obj.delta_text) if use_d else OFF,
            q_text_adj=sb_ref.q_text_adj if use_d else None,
            q_traffic=sb_ref.q_traffic if use_d else None,
            tau_text_high=tau_tx_hi if use_d else OFF,
            tau_text_high_space=tau_tx_sp,
            require_normal_argmax=req_argmax,
            class_names=names,
        )

    def _apply_conn_decision(
        probs: np.ndarray,
        ood_arr: np.ndarray,
        rules_arr: list[list[str]],
        sel: dict[str, object],
        nv_q: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        lam = float(sel["lambda_ood"])
        return _decide_compat(
            probs,
            nv_q,
            rules_arr,
            float(sel["theta"]),
            float(sel["tau_m"]),
            ood_distance=ood_arr if np.isfinite(lam) else None,
            lambda_ood=lam,
            require_normal_argmax=req_argmax,
            class_names=names,
        )

    def _a11_rec(v_arr: np.ndarray | None) -> float | None:
        if v_arr is None or len(v_arr) == 0:
            return None
        return float((v_arr != "normal").mean())

    # Precompute sub-cap candidate pools for joint val-cap-tuned Selective Switch.
    # Constrain the Full branch pool strictly to `used_disagreement == True` (`allow_disagreement_fallback=False`)
    # so routed text-bearing windows preserve text-beacon recall instead of collapsing to subcap=0.004 with
    # disagreement disabled.
    sub_caps = sorted({0.004, 0.006, 0.008, 0.010, 0.012, 0.015, 0.018, 0.020, *(float(c) for c in caps)})
    full_pool: dict[float, dict[str, object]] = {}
    conn_pool: dict[float, dict[str, object]] = {}
    for sc in sub_caps:
        sf = _tune_on_val_for_cap(
            y_val=va_ws.y,
            probs_val=sb_va.probs_fused,
            scenario=cfg.cost_scenarios.S1,
            cap=sc,
            ood_val=sb_va.ood_distance,
            q_text_val=sb_va.q_text,
            rules_val=sb_va.rules,
            d_traffic_val=sb_va.d_traffic,
            delta_traffic=float(th_obj.delta_traffic),
            d_text_val=sb_va.d_text,
            delta_text=float(th_obj.delta_text),
            q_text_adj_val=sb_va.q_text_adj,
            q_traffic_val=sb_va.q_traffic,
            tau_text_high=tau_tx_hi,
            tau_text_high_space=tau_tx_sp,
            require_normal_argmax=req_argmax,
            allow_disagreement_fallback=False,
            class_names=names,
        )
        v_fv, _, f_fv = _apply_full_decision(sb_va.probs_fused, sb_va, sf, nv_va_q)
        full_pool[sc] = {"sel": sf, "v_va": v_fv, "f_va": f_fv}

        sconn = _tune_on_val_for_cap(
            y_val=va_ws.y,
            probs_val=p_conn_va,
            scenario=cfg.cost_scenarios.S1,
            cap=sc,
            ood_val=ood_conn_va,
            rules_val=sb_va.rules,
            require_normal_argmax=req_argmax,
            class_names=names,
        )
        v_cv, _, f_cv = _apply_conn_decision(p_conn_va, ood_conn_va, sb_va.rules, sconn, nv_va_q)
        conn_pool[sc] = {"sel": sconn, "v_va": v_cv, "f_va": f_cv}

    # Pre-specified routing masks on val, report_test, A11, and matched n=200 efficiency windows
    va_has_txt = ~np.isnan(sb_va.q_text)
    te_has_txt = ~np.isnan(sb_te.q_text)
    a11_has_txt = (~np.isnan(sb_a11.q_text)) if sb_a11 is not None else np.zeros(0, dtype=bool)
    va_nev = va_ws.meta["n_events"].to_numpy()
    te_nev = te_ws.meta["n_events"].to_numpy()
    a11_nev = a11_obj.meta["n_events"].to_numpy() if a11_obj is not None else np.zeros(0, dtype=np.int64)

    def _rule_mask_on_lat(rname: str) -> np.ndarray | None:
        if (
            full_lat_arr is None
            or lat_has_txt is None
            or lat_nev is None
            or len(lat_has_txt) != len(full_lat_arr)
        ):
            return None
        if rname == "scorable_text_only":
            return lat_has_txt
        if rname == "scorable_text_or_n_events_gt_64":
            return lat_has_txt | (lat_nev > 64)
        if rname == "scorable_text_or_n_events_gt_256":
            return lat_has_txt | (lat_nev > 256)
        return None

    rule_candidates = {
        "scorable_text_only": (va_has_txt, te_has_txt, a11_has_txt),
        "scorable_text_or_n_events_gt_64": (
            va_has_txt | (va_nev > 64),
            te_has_txt | (te_nev > 64),
            a11_has_txt | (a11_nev > 64),
        ),
        "scorable_text_or_n_events_gt_256": (
            va_has_txt | (va_nev > 256),
            te_has_txt | (te_nev > 256),
            a11_has_txt | (a11_nev > 256),
        ),
    }

    all_rows: list[dict[str, object]] = []
    by_cap_detail: dict[str, dict[str, object]] = {}
    conn_policy_by_cap: dict[str, dict[str, object]] = {}
    ben_va = va_ws.y == 0
    ben_te = te_ws.y == 0
    unk_te = te_ws.y == UNKNOWN

    for cap in caps:
        cap_key = f"{cap * 100:.1f}%"

        # A. Full TriLens (matched val cap, shipped encoders + Stage-1 kNN + disagreement)
        sel_full = full_pool[float(cap)]["sel"]  # type: ignore[assignment]
        v_full_va: np.ndarray = full_pool[float(cap)]["v_va"]  # type: ignore[assignment]
        f_full_va: np.ndarray = full_pool[float(cap)]["f_va"]  # type: ignore[assignment]
        v_full_te, _, f_full_te = _apply_full_decision(sb_te.probs_fused, sb_te, sel_full, nv_te_q)
        v_full_a11 = (
            _apply_full_decision(sb_a11.probs_fused, sb_a11, sel_full, nv_a11_q)[0]
            if sb_a11 is not None
            else None
        )
        m_full = _eval_decisions(
            model_name="Full TriLens (shipped fusion + kNN + disagree)",
            cap=cap,
            extra_val_labels=0,
            val_calibration_params=1 + n_cls,
            achieved_val_fpr=float(sel_full["achieved_val_fpr"]),
            y_te=te_ws.y,
            probs_te=sb_te.probs_fused,
            v_te=v_full_te,
            f_te=f_full_te,
            clusters=clusters_te,
            cfg=cfg,
            n_cls=n_cls,
            routed_full_frac=1.0,
            modeled_p50_ms=p50_full_ms,
            modeled_p95_ms=p95_full_ms,
            a11_beacon_recall=_a11_rec(v_full_a11),
            ood_scores_te=sb_te.ood_distance,
            class_names=names,
        )

        # B. Connection-only + genuine 256-d kNN (1 view, identical Tier-0 rules, 0 extra labels)
        sel_conn = conn_pool[float(cap)]["sel"]  # type: ignore[assignment]
        conn_lam = float(sel_conn["lambda_ood"])
        conn_policy_by_cap[cap_key] = {
            "theta": round(float(sel_conn["theta"]), 6),
            "tau_m": round(float(sel_conn["tau_m"]), 6),
            "lambda_ood": round(conn_lam, 6) if np.isfinite(conn_lam) else None,
            "require_normal_argmax": bool(req_argmax),
            "val_fpr_cap": round(float(cap), 4),
            "achieved_val_fpr": round(float(sel_conn["achieved_val_fpr"]), 6),
            "knn_k": int(cfg.ood.k),
            "knn_metric": str(cfg.ood.metric),
            "ood_space": "conn_256d",
        }
        v_conn_va: np.ndarray = conn_pool[float(cap)]["v_va"]  # type: ignore[assignment]
        f_conn_va: np.ndarray = conn_pool[float(cap)]["f_va"]  # type: ignore[assignment]
        v_conn_te, _, f_conn_te = _apply_conn_decision(p_conn_te, ood_conn_te, sb_te.rules, sel_conn, nv_te_q)
        v_conn_a11 = (
            _apply_conn_decision(p_conn_a11, ood_conn_a11, sb_a11.rules, sel_conn, nv_a11_q)[0]
            if (sb_a11 is not None and p_conn_a11 is not None and ood_conn_a11 is not None)
            else None
        )
        m_conn = _eval_decisions(
            model_name="Connection-only + kNN (1 view)",
            cap=cap,
            extra_val_labels=0,
            val_calibration_params=1 + n_cls,
            achieved_val_fpr=float(sel_conn["achieved_val_fpr"]),
            y_te=te_ws.y,
            probs_te=p_conn_te,
            v_te=v_conn_te,
            f_te=f_conn_te,
            clusters=clusters_te,
            cfg=cfg,
            n_cls=n_cls,
            routed_full_frac=0.0,
            modeled_p50_ms=p50_conn_ms,
            modeled_p95_ms=p95_conn_ms,
            a11_beacon_recall=_a11_rec(v_conn_a11),
            ood_scores_te=ood_conn_te,
            class_names=names,
        )

        # C1. Fixed Logit Average (raw, 0 extra val params!)
        sel_avg = _tune_on_val_for_cap(
            y_val=va_ws.y,
            probs_val=p_avg_va,
            scenario=cfg.cost_scenarios.S1,
            cap=cap,
            ood_val=sb_va.ood_distance,
            q_text_val=sb_va.q_text,
            rules_val=sb_va.rules,
            d_traffic_val=sb_va.d_traffic,
            delta_traffic=float(th_obj.delta_traffic),
            d_text_val=sb_va.d_text,
            delta_text=float(th_obj.delta_text),
            q_text_adj_val=sb_va.q_text_adj,
            q_traffic_val=sb_va.q_traffic,
            tau_text_high=tau_tx_hi,
            tau_text_high_space=tau_tx_sp,
            require_normal_argmax=req_argmax,
            class_names=names,
        )
        v_avg_va, _, f_avg_va = _apply_full_decision(p_avg_va, sb_va, sel_avg, nv_va_q)
        v_avg_te, _, f_avg_te = _apply_full_decision(p_avg_te, sb_te, sel_avg, nv_te_q)
        v_avg_a11 = (
            _apply_full_decision(p_avg_a11, sb_a11, sel_avg, nv_a11_q)[0]
            if (sb_a11 is not None and p_avg_a11 is not None)
            else None
        )
        m_avg = _eval_decisions(
            model_name="Fixed Logit Average (0-param, Conn+Img + text disagree)",
            cap=cap,
            extra_val_labels=0,
            val_calibration_params=0,
            achieved_val_fpr=float(sel_avg["achieved_val_fpr"]),
            y_te=te_ws.y,
            probs_te=p_avg_te,
            v_te=v_avg_te,
            f_te=f_avg_te,
            clusters=clusters_te,
            cfg=cfg,
            n_cls=n_cls,
            routed_full_frac=1.0,
            modeled_p50_ms=p50_full_ms,
            modeled_p95_ms=p95_full_ms,
            a11_beacon_recall=_a11_rec(v_avg_a11),
            ood_scores_te=sb_te.ood_distance,
            class_names=names,
        )

        # C2. Fixed Logit Average (1-param temp-scaled on val)
        sel_avgt = _tune_on_val_for_cap(
            y_val=va_ws.y,
            probs_val=p_avg_t_va,
            scenario=cfg.cost_scenarios.S1,
            cap=cap,
            ood_val=sb_va.ood_distance,
            q_text_val=sb_va.q_text,
            rules_val=sb_va.rules,
            d_traffic_val=sb_va.d_traffic,
            delta_traffic=float(th_obj.delta_traffic),
            d_text_val=sb_va.d_text,
            delta_text=float(th_obj.delta_text),
            q_text_adj_val=sb_va.q_text_adj,
            q_traffic_val=sb_va.q_traffic,
            tau_text_high=tau_tx_hi,
            tau_text_high_space=tau_tx_sp,
            require_normal_argmax=req_argmax,
            class_names=names,
        )
        v_avgt_te, _, f_avgt_te = _apply_full_decision(p_avg_t_te, sb_te, sel_avgt, nv_te_q)
        v_avgt_a11 = (
            _apply_full_decision(p_avg_t_a11, sb_a11, sel_avgt, nv_a11_q)[0]
            if (sb_a11 is not None and p_avg_t_a11 is not None)
            else None
        )
        m_avgt = _eval_decisions(
            model_name=f"Fixed Logit Average (1-param temp-scaled, T={t_avg:.2f})",
            cap=cap,
            extra_val_labels=0,
            val_calibration_params=1,
            achieved_val_fpr=float(sel_avgt["achieved_val_fpr"]),
            y_te=te_ws.y,
            probs_te=p_avg_t_te,
            v_te=v_avgt_te,
            f_te=f_avgt_te,
            clusters=clusters_te,
            cfg=cfg,
            n_cls=n_cls,
            routed_full_frac=1.0,
            modeled_p50_ms=p50_full_ms,
            modeled_p95_ms=p95_full_ms,
            a11_beacon_recall=_a11_rec(v_avgt_a11),
            ood_scores_te=sb_te.ood_distance,
            class_names=names,
        )

        # D. Train-only Host-Grouped OOF Logistic Stacking (0 val labels for weights; 7 cal params on val)
        sel_stk = _tune_on_val_for_cap(
            y_val=va_ws.y,
            probs_val=p_stk_va,
            scenario=cfg.cost_scenarios.S1,
            cap=cap,
            ood_val=sb_va.ood_distance,
            q_text_val=sb_va.q_text,
            rules_val=sb_va.rules,
            d_traffic_val=sb_va.d_traffic,
            delta_traffic=float(th_obj.delta_traffic),
            d_text_val=sb_va.d_text,
            delta_text=float(th_obj.delta_text),
            q_text_adj_val=sb_va.q_text_adj,
            q_traffic_val=sb_va.q_traffic,
            tau_text_high=tau_tx_hi,
            tau_text_high_space=tau_tx_sp,
            require_normal_argmax=req_argmax,
            class_names=names,
        )
        v_stk_te, _, f_stk_te = _apply_full_decision(p_stk_te, sb_te, sel_stk, nv_te_q)
        v_stk_a11 = (
            _apply_full_decision(p_stk_a11, sb_a11, sel_stk, nv_a11_q)[0]
            if (sb_a11 is not None and p_stk_a11 is not None)
            else None
        )
        m_stk = _eval_decisions(
            model_name="Train-only Logistic Stacking (in-sample base logits, 0 val weight labels)",
            cap=cap,
            extra_val_labels=0,
            val_calibration_params=stk_cal_params,
            achieved_val_fpr=float(sel_stk["achieved_val_fpr"]),
            y_te=te_ws.y,
            probs_te=p_stk_te,
            v_te=v_stk_te,
            f_te=f_stk_te,
            clusters=clusters_te,
            cfg=cfg,
            n_cls=n_cls,
            routed_full_frac=1.0,
            modeled_p50_ms=p50_full_ms,
            modeled_p95_ms=p95_full_ms,
            a11_beacon_recall=_a11_rec(v_stk_a11),
            ood_scores_te=sb_te.ood_distance,
            class_names=names,
        )

        # E. Per-Window Oracle Upper Bounds: BOTH 2-way {Full, Conn} (apples-to-apples) AND 3-way {Full, Conn, Avg}
        c_full_va = window_costs_v2(cfg.cost_scenarios.S1, va_ws.y, v_full_va, f_full_va)
        c_conn_va = window_costs_v2(cfg.cost_scenarios.S1, va_ws.y, v_conn_va, f_conn_va)
        c_avg_va = window_costs_v2(cfg.cost_scenarios.S1, va_ws.y, v_avg_va, f_avg_va)
        oracle_2way_va_s1 = float(np.minimum(c_full_va, c_conn_va).mean() * 1000.0)
        oracle_3way_va_s1 = float(np.minimum(np.minimum(c_full_va, c_conn_va), c_avg_va).mean() * 1000.0)

        c_full_te = window_costs_v2(cfg.cost_scenarios.S1, te_ws.y, v_full_te, f_full_te)
        c_conn_te = window_costs_v2(cfg.cost_scenarios.S1, te_ws.y, v_conn_te, f_conn_te)
        c_avg_te = window_costs_v2(cfg.cost_scenarios.S1, te_ws.y, v_avg_te, f_avg_te)
        oracle_2way_te_s1 = float(np.minimum(c_full_te, c_conn_te).mean() * 1000.0)
        oracle_3way_te_s1 = float(np.minimum(np.minimum(c_full_te, c_conn_te), c_avg_te).mean() * 1000.0)
        best_fixed_2way_te = min(float(c_full_te.mean() * 1000.0), float(c_conn_te.mean() * 1000.0))
        best_fixed_3way_te = min(best_fixed_2way_te, float(c_avg_te.mean() * 1000.0))
        n_full_beats_conn = int((c_full_te < c_conn_te).sum())
        n_conn_beats_full = int((c_conn_te < c_full_te).sum())

        # F. Joint Val-Cap-Tuned Selective Switch (optimizes (full_subcap, conn_subcap, rule) strictly on val <= cap!)
        best_joint: tuple[float, float, str, float, float, float] | None = None
        joint_audit: dict[str, dict[str, object]] = {}
        indep_audit: dict[str, dict[str, float]] = {}

        for rname, (m_va_r, _, _) in rule_candidates.items():
            # Independent-threshold baseline (for transparent audit comparison)
            v_ind_va = np.where(m_va_r, v_full_va, v_conn_va)
            f_ind_va = np.where(m_va_r, f_full_va, f_conn_va)
            indep_audit[rname] = {
                "val_s1_per_1000": round(
                    float(cost_per_1000(cfg.cost_scenarios.S1, va_ws.y, v_ind_va, f_ind_va)), 2
                ),
                "val_fpr": round(float((v_ind_va[ben_va] != "normal").mean()) if ben_va.any() else 0.0, 4),
                "val_routed_full_frac": round(float(m_va_r.mean()), 4),
            }

            # Joint val-cap tuning across sub-cap pairs strictly on val (Full branch constrained to used_disagreement=True)
            best_r_feas: tuple[float, float, float, float] | None = None
            best_r_fb: tuple[float, float, float, float] | None = None
            full_disagree_caps = [
                sc
                for sc in sub_caps
                if bool(full_pool[sc]["sel"].get("used_disagreement", False))  # type: ignore[union-attr]
            ] or sub_caps
            for sc_f in full_disagree_caps:
                vf_c = full_pool[sc_f]["v_va"]
                ff_c = full_pool[sc_f]["f_va"]
                for sc_c in sub_caps:
                    vc_c = conn_pool[sc_c]["v_va"]
                    fc_c = conn_pool[sc_c]["f_va"]
                    vr = np.where(m_va_r, vf_c, vc_c)
                    fr = np.where(m_va_r, ff_c, fc_c)
                    fpr_r = float((vr[ben_va] != "normal").mean()) if ben_va.any() else 0.0
                    s1_r = float(cost_per_1000(cfg.cost_scenarios.S1, va_ws.y, vr, fr))
                    cand_fb = (fpr_r, s1_r, sc_f, sc_c)
                    if best_r_fb is None or cand_fb[:2] < best_r_fb[:2]:
                        best_r_fb = cand_fb
                    if fpr_r <= float(cap) + 1e-12:
                        cand_ok = (s1_r, fpr_r, sc_f, sc_c)
                        if best_r_feas is None or cand_ok[:2] < best_r_feas[:2]:
                            best_r_feas = cand_ok
            chosen_r = best_r_feas if best_r_feas is not None else best_r_fb
            assert chosen_r is not None
            if best_r_feas is not None:
                s1_best_r, fpr_best_r, scf_r, scc_r = chosen_r
                feas_r = True
            else:
                fpr_best_r, s1_best_r, scf_r, scc_r = chosen_r
                feas_r = False
            frac_r = float(m_va_r.mean())
            joint_audit[rname] = {
                "feasible_on_val": feas_r,
                "val_s1_per_1000": round(s1_best_r, 2),
                "val_fpr": round(fpr_best_r, 4),
                "val_routed_full_frac": round(frac_r, 4),
                "selected_full_subcap": scf_r,
                "selected_conn_subcap": scc_r,
            }
            if feas_r:
                cand_j = (s1_best_r, frac_r, rname, fpr_best_r, scf_r, scc_r)
                if best_joint is None or cand_j[:2] < best_joint[:2]:
                    best_joint = cand_j

        if best_joint is None:
            r_fb = min(
                joint_audit,
                key=lambda k: (float(joint_audit[k]["val_fpr"]), float(joint_audit[k]["val_s1_per_1000"])),
            )
            ja = joint_audit[r_fb]
            best_joint = (
                float(ja["val_s1_per_1000"]),
                float(ja["val_routed_full_frac"]),
                r_fb,
                float(ja["val_fpr"]),
                float(ja["selected_full_subcap"]),
                float(ja["selected_conn_subcap"]),
            )

        _, _, best_rule_name, best_rule_va_fpr, best_scf, best_scc = best_joint
        sel_full_sw = full_pool[best_scf]["sel"]  # type: ignore[assignment]
        sel_conn_sw = conn_pool[best_scc]["sel"]  # type: ignore[assignment]
        _, mask_te_sw, mask_a11_sw = rule_candidates[best_rule_name]

        v_fsw_te, _, f_fsw_te = _apply_full_decision(sb_te.probs_fused, sb_te, sel_full_sw, nv_te_q)
        v_csw_te, _, f_csw_te = _apply_conn_decision(
            p_conn_te, ood_conn_te, sb_te.rules, sel_conn_sw, nv_te_q
        )
        v_sw_te = np.where(mask_te_sw, v_fsw_te, v_csw_te)
        f_sw_te = np.where(mask_te_sw, f_fsw_te, f_csw_te)
        p_sw_te = np.where(mask_te_sw[:, None], sb_te.probs_fused, p_conn_te)
        sw_frac = float(mask_te_sw.mean())

        v_sw_a11 = None
        if sb_a11 is not None and p_conn_a11 is not None and ood_conn_a11 is not None:
            v_fsw_a11 = _apply_full_decision(sb_a11.probs_fused, sb_a11, sel_full_sw, nv_a11_q)[0]
            v_csw_a11 = _apply_conn_decision(p_conn_a11, ood_conn_a11, sb_a11.rules, sel_conn_sw, nv_a11_q)[0]
            v_sw_a11 = np.where(mask_a11_sw, v_fsw_a11, v_csw_a11)

        # TRUE empirical mixture / matched-window p50 & p95 latency (ZERO quantile addition / ZERO linear median interpolation!)
        if full_lat_arr is not None and conn_lat_arr is not None:
            sw_lat_stats = empirical_mixture_quantiles(
                full_lat_arr,
                conn_lat_arr,
                sw_frac,
                matched_route_mask=_rule_mask_on_lat(best_rule_name),
            )
            sw_p50_ms = sw_lat_stats["p50_ms"]
            sw_p95_ms = sw_lat_stats["p95_ms"]
        else:
            sw_lat_stats = {
                "p50_ms": round(p50_conn_ms if sw_frac < 0.5 else p50_full_ms, 2),
                "p95_ms": round(p95_full_ms if sw_frac >= 0.05 else p95_conn_ms, 2),
            }
            sw_p50_ms = sw_lat_stats["p50_ms"]
            sw_p95_ms = sw_lat_stats["p95_ms"]

        m_sw = _eval_decisions(
            model_name=f"Selective Switch ({best_rule_name}, joint cap-tuned)",
            cap=cap,
            extra_val_labels=0,
            val_calibration_params=1 + n_cls,
            achieved_val_fpr=best_rule_va_fpr,
            y_te=te_ws.y,
            probs_te=p_sw_te,
            v_te=v_sw_te,
            f_te=f_sw_te,
            clusters=clusters_te,
            cfg=cfg,
            n_cls=n_cls,
            routed_full_frac=sw_frac,
            modeled_p50_ms=sw_p50_ms,
            modeled_p95_ms=sw_p95_ms,
            a11_beacon_recall=_a11_rec(v_sw_a11),
            extra_latency=sw_lat_stats,
            class_names=names,
        )

        # Also record independent-threshold switch on report_test for transparent before/after comparison
        v_ind_te = np.where(mask_te_sw, v_full_te, v_conn_te)
        f_ind_te = np.where(mask_te_sw, f_full_te, f_conn_te)
        indep_te_summary = {
            "rule": best_rule_name,
            "val_fpr": indep_audit[best_rule_name]["val_fpr"],
            "test_fpr": round(float((v_ind_te[ben_te] != "normal").mean()) if ben_te.any() else 0.0, 4),
            "unknown_to_normal_leakage": round(
                float((v_ind_te[unk_te] == "normal").mean()) if unk_te.any() else 0.0, 4
            ),
            "cost_s1_per_1000": round(
                float(cost_per_1000(cfg.cost_scenarios.S1, te_ws.y, v_ind_te, f_ind_te)), 2
            ),
        }

        # Matched-frequency random switch control (200 seeds at exact routing probability sw_frac)
        rng = np.random.default_rng(cfg.seed + int(round(cap * 10000)))
        rand_s1, rand_leak, rand_fpr = [], [], []
        for _ in range(200):
            rmask = rng.random(len(te_ws)) < sw_frac
            vr_t = np.where(rmask, v_fsw_te, v_csw_te)
            fr_t = np.where(rmask, f_fsw_te, f_csw_te)
            rand_s1.append(cost_per_1000(cfg.cost_scenarios.S1, te_ws.y, vr_t, fr_t))
            rand_leak.append(float((vr_t[unk_te] == "normal").mean()) if unk_te.any() else 0.0)
            rand_fpr.append(float((vr_t[ben_te] != "normal").mean()) if ben_te.any() else 0.0)

        # Complete paired host-clustered 95% CIs (2000 resamples) for S1, leakage, benign FPR, and unknown-named!
        def _pair_bundle(
            ma: dict[str, object],
            mb: dict[str, object],
            va_arr: np.ndarray,
            vb_arr: np.ndarray,
        ) -> dict[str, dict[str, float] | None]:
            return {
                "s1": _paired_ci(
                    _cost_fn(ma["_per_s1"]),
                    _cost_fn(mb["_per_s1"]),
                    clusters_te,
                    n_res,
                    cfg.seed,
                    ev.ci_level,
                    digits=2,
                ),  # type: ignore[arg-type]
                "leakage": _paired_ci(
                    _rate_fn(unk_te, va_arr == "normal"),
                    _rate_fn(unk_te, vb_arr == "normal"),
                    clusters_te,
                    n_res,
                    cfg.seed,
                    ev.ci_level,
                ),
                "fpr": _paired_ci(
                    _rate_fn(ben_te, va_arr != "normal"),
                    _rate_fn(ben_te, vb_arr != "normal"),
                    clusters_te,
                    n_res,
                    cfg.seed,
                    ev.ci_level,
                ),
                "unknown_named": _paired_ci(
                    _rate_fn(unk_te, va_arr == "malicious"),
                    _rate_fn(unk_te, vb_arr == "malicious"),
                    clusters_te,
                    n_res,
                    cfg.seed,
                    ev.ci_level,
                ),
            }

        paired_bundles = {
            "full_minus_conn": _pair_bundle(m_full, m_conn, v_full_te, v_conn_te),
            "avg_minus_conn": _pair_bundle(m_avg, m_conn, v_avg_te, v_conn_te),
            "avg_temp_minus_conn": _pair_bundle(m_avgt, m_conn, v_avgt_te, v_conn_te),
            "stack_minus_conn": _pair_bundle(m_stk, m_conn, v_stk_te, v_conn_te),
            "switch_minus_conn": _pair_bundle(m_sw, m_conn, v_sw_te, v_conn_te),
            "switch_minus_full": _pair_bundle(m_sw, m_full, v_sw_te, v_full_te),
        }
        # Flatten into backward-compatible keys while keeping every metric present
        paired: dict[str, dict[str, float] | None] = {}
        for pkey, bdict in paired_bundles.items():
            for mkey, val in bdict.items():
                paired[f"{pkey}_{mkey}"] = val

        paired_ka_cap = paired_known_attack_attribution(
            te_ws.y,
            v_full_te,
            f_full_te,
            v_conn_te,
            f_conn_te,
            names,
            label_a=f"Full TriLens (val-cap {cap_key})",
            label_b=f"Connection-only + kNN (val-cap {cap_key})",
        )

        models_clean = [
            {k: v for k, v in m.items() if not k.startswith("_")}
            for m in (m_full, m_conn, m_avg, m_avgt, m_stk, m_sw)
        ]
        all_rows.extend(models_clean)
        by_cap_detail[cap_key] = {
            "models": models_clean,
            "paired_known_attack_attribution": paired_ka_cap,
            "oracle_upper_bound": {
                # Primary apples-to-apples 2-way {Full, Conn} oracle for the 2-way Selective Switch
                "oracle_set": "2-way {Full TriLens, Conn-only + kNN}",
                "val_oracle_s1_per_1000": round(oracle_2way_va_s1, 2),
                "report_test_oracle_s1_per_1000": round(oracle_2way_te_s1, 2),
                "best_fixed_report_test_s1_per_1000": round(best_fixed_2way_te, 2),
                "oracle_headroom_s1_per_1000": round(best_fixed_2way_te - oracle_2way_te_s1, 2),
                # Explicit 3-way {Full, Conn, Fixed Logit Avg} oracle reported side-by-side
                "oracle_3way_full_conn_avg": {
                    "val_oracle_s1_per_1000": round(oracle_3way_va_s1, 2),
                    "report_test_oracle_s1_per_1000": round(oracle_3way_te_s1, 2),
                    "best_fixed_report_test_s1_per_1000": round(best_fixed_3way_te, 2),
                    "oracle_headroom_s1_per_1000": round(best_fixed_3way_te - oracle_3way_te_s1, 2),
                },
                "windows_full_beats_conn": n_full_beats_conn,
                "windows_conn_beats_full": n_conn_beats_full,
                "report_test_windows": int(len(te_ws)),
            },
            "selective_switch_selection": {
                "tuning_method": "joint_val_cap_tuned_disagreement_preserved",
                "chosen_rule_on_val": best_rule_name,
                "selected_full_subcap": best_scf,
                "selected_conn_subcap": best_scc,
                "selected_full_used_disagreement": bool(sel_full_sw.get("used_disagreement", False)),
                "val_candidates_joint": joint_audit,
                "val_candidates_independent": indep_audit,
                "independent_switch_report_test_comparison": indep_te_summary,
                "latency_empirical_mixture": sw_lat_stats,
                "matched_freq_random_control": {
                    "routing_freq": round(sw_frac, 4),
                    "n_seeds": 200,
                    "cost_s1_per_1000_mean": round(float(np.mean(rand_s1)), 2),
                    "cost_s1_per_1000_std": round(float(np.std(rand_s1)), 2),
                    "unknown_leakage_mean": round(float(np.mean(rand_leak)), 4),
                    "benign_fpr_mean": round(float(np.mean(rand_fpr)), 4),
                },
            },
            "paired_differences_host_bootstrap": paired,
        }

    # Write CSV with strict LF line endings
    csv_path = out_dir / "fair_fusion_and_switch.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FAIR_CSV_COLUMNS, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        for r in all_rows:
            w.writerow(r)

    # Determine honest defense recommendation from 2.0% cap results (checking BOTH test-FPR feasibility AND paired CI!)
    c20 = by_cap_detail.get("2.0%", next(iter(by_cap_detail.values())))
    models_20 = {str(m["model"]): m for m in c20["models"]}  # type: ignore[index]
    conn_row = models_20["Connection-only + kNN (1 view)"]
    full_row = models_20["Full TriLens (shipped fusion + kNN + disagree)"]
    sw_row = next(m for m in c20["models"] if str(m["model"]).startswith("Selective Switch"))  # type: ignore[index]
    conn_s1 = float(conn_row["cost_s1_per_1000"])
    full_s1 = float(full_row["cost_s1_per_1000"])
    sw_s1 = float(sw_row["cost_s1_per_1000"])
    sw_test_fpr = float(sw_row["achieved_test_fpr"])
    sw_diff_ci = c20["paired_differences_host_bootstrap"]["switch_minus_conn_s1"]  # type: ignore[index]
    sw_stat_sig_and_feasible = bool(sw_test_fpr <= 0.02 + 1e-12 and float(sw_diff_ci["ci_high"]) < 0.0)
    simpler_wins = bool(conn_s1 <= full_s1 and not sw_stat_sig_and_feasible)
    conn_a11 = conn_row.get("a11_beacon_recall")
    full_a11 = full_row.get("a11_beacon_recall")
    sw_a11 = sw_row.get("a11_beacon_recall")
    sw_preserves_beacons = bool(
        sw_a11 is not None
        and full_a11 is not None
        and float(full_a11) > 0.0
        and float(sw_a11) >= 0.5 * float(full_a11)
    )
    a11_note = (
        f" (A11 beacon recall: Full {float(full_a11) * 100:.0f}%, Switch {float(sw_a11) * 100:.0f}% vs Conn-only {float(conn_a11) * 100:.0f}%)"
        if (conn_a11 is not None and full_a11 is not None and sw_a11 is not None)
        else ""
    )
    if simpler_wins:
        beacon_clause = (
            "while Selective Switch preserves text-beacon recall at Conn-only median latency."
            if sw_preserves_beacons
            else "and Selective Switch fails to preserve >=50% of Full text-beacon recall at this cap."
        )
        conclusion_tail = (
            "Because Full TriLens does not beat Connection-only on TON_IoT S1 and the Selective Switch "
            "does not significantly improve S1 within the 2.0% test FPR cap, Connection-only + kNN "
            f"is the simpler winning default on TON_IoT traffic, {beacon_clause}"
        )
    else:
        conclusion_tail = (
            "Selective multimodal routing significantly reduces S1 cost within the 2.0% test FPR cap"
            + (
                " while preserving text-beacon recall."
                if sw_preserves_beacons
                else " (note: text-beacon recall fell below 50% of Full TriLens)."
            )
        )

    # Shipped TriLens vs evaluate.py Connection-only paired known-attack attribution on report_test (230 windows)
    sb_te_shipped = score_window_set(scorer_obj, te_ws, th_obj, cfg, short_circuit_tier1=True)
    dec_conn_eval = _open_world(cfg, p_conn_va, va_ws.y, p_conn_te)
    shipped_ka_attribution = paired_known_attack_attribution(
        te_ws.y,
        sb_te_shipped.verdict,
        sb_te_shipped.family,
        dec_conn_eval[0],
        dec_conn_eval[-1],
        names,
        label_a="TriLens (shipped)",
        label_b="Conn Transformer only",
    )

    conn_policy_20 = conn_policy_by_cap.get("2.0%", next(iter(conn_policy_by_cap.values())))

    payload = stamp(
        cfg,
        experiment="Rank 4 — Same-Budget Fair Fusion & Selective Multimodal Switch",
        tier="Tier B (reused dev report_test; zero sealed_test reads)",
        sealed_test_touched=False,
        bootstrap_resamples=n_res,
        conn_only_policy_thresholds=conn_policy_20,
        metric_population_notes={
            "ood_auroc_vs_all_known": (
                f"Held-out unseen attacks (n_pos={int(unk_te.sum())}) vs ALL known windows "
                f"(n_neg={int((te_ws.y >= 0).sum())}, incl. {int(((te_ws.y > 0) & (te_ws.y != UNKNOWN)).sum())} known attacks)."
            ),
            "ood_auroc_vs_benign": (
                f"Held-out unseen attacks (n_pos={int(unk_te.sum())}) vs benign windows only "
                f"(n_neg={int(ben_te.sum())})."
            ),
            "macro_f1": (
                "macro_f1_all_6_classes averages over all 6 known classes (benign + 5 known attack families); "
                "macro_f1_present_classes averages strictly over classes with support > 0 in the slice."
            ),
        },
        shipped_known_attack_family_attribution=shipped_ka_attribution,
        latency_measurement={
            "source": lat_info["source"],
            "full_neural_p50_ms": p50_full_ms,
            "full_neural_p95_ms": p95_full_ms,
            "conn_only_256d_p50_ms": p50_conn_ms,
            "conn_only_256d_p95_ms": p95_conn_ms,
            "method": "Empirical matched per-window batch-1 latency arrays (zero marginal quantile addition, zero linear median interpolation)",
        },
        supervision_ledger={
            "released_neural_train_items": neural_items,
            "exploratory_val_stacker_extra_val_labels": n_val_known,
            "fair_comparison_extra_val_labels": 0,
            "fixed_logit_avg_temp_scaled_T": round(t_avg, 4),
            "train_only_stacker_cv_folds": n_folds_used,
            "train_only_stacker_selected_C": best_c,
            "train_only_stacker_overfit_audit": stacker_audit,
            "note": (
                "All comparators share identical Tier-0 rules, identical validation-cap threshold tuning on val, "
                "and ZERO validation labels for model weights. Calibration parameter counts fitted on val are "
                "tracked explicitly per row (0 for raw Fixed Logit Avg, 1 for temp-scaled Fixed Logit Avg, "
                f"{stk_cal_params} for Bias+Temp calibrated stacker, {1 + n_cls} for shipped Stage-1/Fusion calibrators)."
            ),
        },
        by_val_fpr_cap=by_cap_detail,
        rows=all_rows,
        defense_conclusion={
            "simpler_conn_only_recommended_default": simpler_wins,
            "selective_switch_feasible_and_significant": sw_stat_sig_and_feasible,
            "selective_switch_preserves_beacons": sw_preserves_beacons,
            "summary": (
                "Under identical training-label budgets, identical Tier-0 rules, and matched 2.0% validation FPR caps, "
                f"Connection-only + kNN achieves S1={conn_s1:.1f}/1k (FPR {float(conn_row['achieved_test_fpr']) * 100:.2f}%, "
                f"p50/p95 {float(conn_row['modeled_p50_ms']):.1f}/{float(conn_row['modeled_p95_ms']):.1f} ms) vs Full TriLens "
                f"{full_s1:.1f}/1k (FPR {float(full_row['achieved_test_fpr']) * 100:.2f}%, "
                f"p50/p95 {float(full_row['modeled_p50_ms']):.1f}/{float(full_row['modeled_p95_ms']):.1f} ms) "
                f"and Joint Cap-Tuned Selective Switch {sw_s1:.1f}/1k (FPR {sw_test_fpr * 100:.2f}%, "
                f"p50/p95 {float(sw_row['modeled_p50_ms']):.1f}/{float(sw_row['modeled_p95_ms']):.1f} ms, "
                f"paired S1 diff vs Conn-only {float(sw_diff_ci['diff']):+.1f} [{float(sw_diff_ci['ci_low']):+.1f}, "
                f"{float(sw_diff_ci['ci_high']):+.1f}]){a11_note}. {conclusion_tail}"
            ),
        },
    )
    json_path = out_dir / "fair_fusion_and_switch.json"
    write_json(json_path, payload)
    logger.bind(path=json_path.as_posix(), simpler_wins=simpler_wins).info(
        "fair fusion & selective switch written"
    )
    return payload
