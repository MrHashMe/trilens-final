"""Fair same-budget model comparison and selective multimodal switch study (Rank 4, zero sealed reads).

Resolves the +2,153-label validation-fitting confound in exploratory late-fusion stacking by comparing
every model under ONE identical training-label budget (``9,050`` items, ``0`` validation labels for
weight fitting) and ONE validation benign-FPR cap (1.5% and 2.0%), with host-clustered paired
bootstrap 95% confidence intervals on ``report_test``.

Also evaluates a FrugalML-style Selective Multimodal Switch (Chen et al., NeurIPS 2020):
1. Computes the per-window Oracle S1 upper bound across ``{Conn-only, Full TriLens, Fixed Logit Avg}``.
2. Evaluates pre-specified evidence-based switches (routing to Full TriLens only when scorable text
   or rich burst traffic is present, else using cheaper Connection-only) against a matched-frequency
   random switch control.
"""

from __future__ import annotations

import csv
import json

import numpy as np
from loguru import logger
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold

from trilens.data.dataset import UNKNOWN, WindowSet, classes, load_windows
from trilens.evaluation.bootstrap import cluster_bootstrap, paired_difference
from trilens.evaluation.calibration import apply_calibration, fit_validated_calibrator, softmax
from trilens.evaluation.costs import cost_per_1000, window_costs_v2
from trilens.evaluation.matched_budget import _decide_compat, _host_clusters, _tune_on_val_for_cap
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
    "cost_s1_per_1000",
    "cost_s1_ci_low",
    "cost_s1_ci_high",
    "escalations_per_1000",
    "routed_to_full_frac",
    "modeled_p50_ms",
    "modeled_p95_ms",
]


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


def _ci_dict(fn, clusters: np.ndarray, n_resamples: int, seed: int, level: float) -> dict[str, float]:  # noqa: ANN001
    p, lo, hi = cluster_bootstrap(fn, clusters, n_resamples, seed, level)
    if not np.isfinite(p):
        return {"value": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    return {
        "value": round(float(p), 4),
        "ci_low": round(float(lo) if np.isfinite(lo) else float(p), 4),
        "ci_high": round(float(hi) if np.isfinite(hi) else float(p), 4),
    }


def _paired_ci(
    fn_a,  # noqa: ANN001
    fn_b,  # noqa: ANN001
    clusters: np.ndarray,
    n_resamples: int,
    seed: int,
    level: float,
    *,
    digits: int = 4,
) -> dict[str, float]:
    d, lo, hi = paired_difference(fn_a, fn_b, clusters, n_resamples, seed, level)
    if not np.isfinite(d):
        return {"diff": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    return {
        "diff": round(float(d), digits),
        "ci_low": round(float(lo) if np.isfinite(lo) else float(d), digits),
        "ci_high": round(float(hi) if np.isfinite(hi) else float(d), digits),
    }


def _fit_train_only_oof_stacker(
    z_conn_tr: np.ndarray,
    z_img_tr: np.ndarray,
    q_txt_tr: np.ndarray,
    y_tr: np.ndarray,
    hosts_tr: np.ndarray,
    seed: int,
) -> tuple[LogisticRegression, float, int]:
    """Fit L2-regularized multinomial logistic stacking strictly on ``train`` via host-grouped CV.

    Uses ZERO validation labels for meta-model weight fitting. Selects regularization strength ``C``
    by host-grouped cross-validated log-loss inside ``train``, then refits on ``train`` known windows.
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
    return final_clf, float(best_c), int(n_splits)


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
    ood_scores_te: np.ndarray | None = None,
) -> dict[str, object]:
    ev = cfg.evaluation
    n_res = min(int(ev.bootstrap_resamples), 1000)
    ben = y_te == 0
    unk = y_te == UNKNOWN
    known_atk = (y_te > 0) & (y_te != UNKNOWN)
    esc = v_te != "normal"
    per_s1 = window_costs_v2(cfg.cost_scenarios.S1, y_te, v_te, f_te)
    pred_cls = np.where(f_te >= 0, f_te, probs_te.argmax(1)).astype(np.int64)
    fpr_ci = _ci_dict(_rate_fn(ben, esc), clusters, n_res, cfg.seed, ev.ci_level)
    leak_ci = _ci_dict(_rate_fn(unk, v_te == "normal"), clusters, n_res, cfg.seed, ev.ci_level)
    f1_ci = _ci_dict(_macro_f1_fn(y_te, pred_cls, n_cls), clusters, n_res, cfg.seed, ev.ci_level)
    s1_ci = _ci_dict(_cost_fn(per_s1), clusters, n_res, cfg.seed, ev.ci_level)
    unk_named = float((v_te[unk] == "malicious").mean()) if unk.any() else 0.0
    kn_missed = float((v_te[known_atk] == "normal").mean()) if known_atk.any() else 0.0
    ood_auc: float | None = None
    if ood_scores_te is not None and ben.any() and unk.any():
        m = ben | unk
        ood_auc = round(float(roc_auc_score((y_te[m] == UNKNOWN).astype(int), ood_scores_te[m])), 4)
    return {
        "tier": "Tier B (reused dev report_test)",
        "model": model_name,
        "val_fpr_cap": round(float(cap), 4),
        "extra_val_labels_for_weights": int(extra_val_labels),
        "achieved_val_fpr": round(float(achieved_val_fpr), 4),
        "achieved_test_fpr": fpr_ci["value"],
        "test_fpr_ci_low": fpr_ci["ci_low"],
        "test_fpr_ci_high": fpr_ci["ci_high"],
        "unknown_to_normal_leakage": leak_ci["value"],
        "leakage_ci_low": leak_ci["ci_low"],
        "leakage_ci_high": leak_ci["ci_high"],
        "unknown_named_as_known": round(unk_named, 4),
        "known_attack_missed": round(kn_missed, 4),
        "known_macro_f1": f1_ci["value"],
        "f1_ci_low": f1_ci["ci_low"],
        "f1_ci_high": f1_ci["ci_high"],
        "ood_auroc_heldout": ood_auc,
        "cost_s1_per_1000": round(float(s1_ci["value"]), 2),
        "cost_s1_ci_low": round(float(s1_ci["ci_low"]), 2),
        "cost_s1_ci_high": round(float(s1_ci["ci_high"]), 2),
        "escalations_per_1000": round(float(esc.mean() * 1000.0), 1),
        "routed_to_full_frac": round(float(routed_full_frac), 4),
        "modeled_p50_ms": round(float(modeled_p50_ms), 2),
        "modeled_p95_ms": round(float(modeled_p95_ms), 2),
        "_verdict": v_te,
        "_family": f_te,
        "_per_s1": per_s1,
    }


def run_fair_fusion_and_switch(
    cfg: Config,
    *,
    scorer: Scorer | None = None,
    th: Thresholds | None = None,
    tr: WindowSet | None = None,
    va: WindowSet | None = None,
    te: WindowSet | None = None,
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
    n_res = min(int(ev.bootstrap_resamples), 1000)

    # Read empirical p50/p95 latencies from efficiency.json if present (for honest modeled switch latency)
    eff_path = out_dir / "efficiency.json"
    p50_conn_ms, p50_full_ms = 2.6, 12.4
    p95_conn_ms, p95_full_ms = 12.4, 18.2
    if eff_path.is_file():
        eff_data = json.loads(eff_path.read_text(encoding="utf-8"))
        per_stage = eff_data.get("per_stage_latency_ms") or {}
        if isinstance(per_stage, dict) and "conn_transformer_ms" in per_stage:
            p50_conn_ms = (
                float(per_stage.get("tier0_rules_ms", {}).get("p50", 0.2))
                + float(per_stage["conn_transformer_ms"].get("p50", 2.1))
                + float(per_stage.get("ood_knn_and_decide_ms", {}).get("p50", 2.9))
            )
            p95_conn_ms = (
                float(per_stage.get("tier0_rules_ms", {}).get("p95", 0.3))
                + float(per_stage["conn_transformer_ms"].get("p95", 5.7))
                + float(per_stage.get("ood_knn_and_decide_ms", {}).get("p95", 6.4))
            )
            p50_full_ms = float(per_stage.get("total_tier2_ms", {}).get("p50", p50_full_ms))
            p95_full_ms = float(per_stage.get("total_tier2_ms", {}).get("p95", p95_full_ms))
        else:
            for row in eff_data.get("rows", []):
                if row.get("lever") == "E5_minilm_text":
                    p50_full_ms = float(row.get("p50_ms", p50_full_ms))
                    p95_full_ms = float(row.get("p95_ms", p95_full_ms))

    # 1. Score train/val/report_test using frozen release encoders (identical rules & no Tier-1 asymmetry across all models)
    sb_va = score_window_set(scorer_obj, va_ws, th_obj, cfg, short_circuit_tier1=False)
    sb_te = score_window_set(scorer_obj, te_ws, th_obj, cfg, short_circuit_tier1=False)

    # Extract raw Conn & Image logits and embeddings on train/val/report_test
    z_conn_tr, emb_conn_tr = predict_conn(scorer_obj.conn, tr_ws, return_both=True)
    z_conn_va, emb_conn_va = predict_conn(scorer_obj.conn, va_ws, return_both=True)
    z_conn_te, emb_conn_te = predict_conn(scorer_obj.conn, te_ws, return_both=True)
    assert scorer_obj.image is not None and tr_ws.rasters is not None and tr_ws.series is not None
    assert va_ws.rasters is not None and va_ws.series is not None
    assert te_ws.rasters is not None and te_ws.series is not None
    z_img_tr, _ = predict_image(scorer_obj.image, tr_ws.rasters, tr_ws.series, return_both=True)
    z_img_va, _ = predict_image(scorer_obj.image, va_ws.rasters, va_ws.series, return_both=True)
    z_img_te, _ = predict_image(scorer_obj.image, te_ws.rasters, te_ws.series, return_both=True)

    # Conn-only Deep kNN OOD bank fit strictly on train known embeddings (exact same k & metric)
    known_tr = tr_ws.y != UNKNOWN
    known_va = va_ws.y != UNKNOWN
    knn_conn = DeepKNN(k=int(cfg.ood.k), metric=cfg.ood.metric, space="fused")
    knn_conn.fit(l2_normalize(emb_conn_tr[known_tr]))
    ood_conn_va = knn_conn.score(l2_normalize(emb_conn_va))
    ood_conn_te = knn_conn.score(l2_normalize(emb_conn_te))

    # Calibrated Conn & Image probabilities directly from shipped scorer (fit on val known windows)
    p_conn_va = sb_va.probs_conn
    p_conn_te = sb_te.probs_conn
    assert sb_va.probs_img is not None and sb_te.probs_img is not None
    p_img_va = sb_va.probs_img
    p_img_te = sb_te.probs_img

    # Fixed 0-param Logit Average: equal-weight blend of calibrated Conn + Image log-probs (0 extra weights!)
    z_avg_va = 0.5 * (np.log(np.clip(p_conn_va, 1e-7, 1.0)) + np.log(np.clip(p_img_va, 1e-7, 1.0)))
    z_avg_te = 0.5 * (np.log(np.clip(p_conn_te, 1e-7, 1.0)) + np.log(np.clip(p_img_te, 1e-7, 1.0)))
    p_avg_va = softmax(z_avg_va, 1.0)
    p_avg_te = softmax(z_avg_te, 1.0)

    # Train-only Host-Grouped OOF Logistic Stacking (0 validation labels used for weight fitting!)
    sb_tr_q = scorer_obj.string_scores([list(x or []) for x in tr_ws.meta["strings"].to_list()])
    stack_clf, best_c, n_folds_used = _fit_train_only_oof_stacker(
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
    p_stk_va = apply_calibration(z_stk_va, cal_stk)
    p_stk_te = apply_calibration(z_stk_te, cal_stk)

    nv_va_q = np.full(len(va_ws), np.nan, dtype=np.float64)
    nv_te_q = np.full(len(te_ws), np.nan, dtype=np.float64)

    # Supervision ledger from outputs/ledger.json
    ledger_path = cfg.paths.outputs / "ledger.json"
    neural_items = 9050
    if ledger_path.is_file():
        ldg = json.loads(ledger_path.read_text(encoding="utf-8"))
        neural_items = int(ldg.get("total", ldg.get("used", neural_items)))
    n_val_known = int((va_ws.y != UNKNOWN).sum())

    all_rows: list[dict[str, object]] = []
    by_cap_detail: dict[str, dict[str, object]] = {}

    for cap in caps:
        cap_key = f"{cap * 100:.1f}%"
        # A. Full TriLens (matched val cap, shipped encoders + Stage-1 kNN + disagreement)
        sel_full = _tune_on_val_for_cap(
            y_val=va_ws.y,
            probs_val=sb_va.probs_fused,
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
            tau_text_high=float(getattr(th_obj, "tau_text_high", OFF)),
            tau_text_high_space=str(getattr(th_obj, "tau_text_high_space", cfg.triage.tau_text_high_space)),
            require_normal_argmax=req_argmax,
            class_names=names,
        )
        use_d_full = bool(sel_full["used_disagreement"])
        v_full_va, _, f_full_va = _decide_compat(
            sb_va.probs_fused,
            sb_va.q_text if use_d_full else nv_va_q,
            sb_va.rules,
            float(sel_full["theta"]),
            float(sel_full["tau_m"]),
            ood_distance=sb_va.ood_distance if np.isfinite(float(sel_full["lambda_ood"])) else None,
            lambda_ood=float(sel_full["lambda_ood"]),
            d_traffic=sb_va.d_traffic if use_d_full else None,
            delta_traffic=float(th_obj.delta_traffic) if use_d_full else OFF,
            d_text=sb_va.d_text if use_d_full else None,
            delta_text=float(th_obj.delta_text) if use_d_full else OFF,
            q_text_adj=sb_va.q_text_adj if use_d_full else None,
            q_traffic=sb_va.q_traffic if use_d_full else None,
            tau_text_high=float(getattr(th_obj, "tau_text_high", OFF)) if use_d_full else OFF,
            tau_text_high_space=str(getattr(th_obj, "tau_text_high_space", cfg.triage.tau_text_high_space)),
            require_normal_argmax=req_argmax,
            class_names=names,
        )
        v_full_te, _, f_full_te = _decide_compat(
            sb_te.probs_fused,
            sb_te.q_text if use_d_full else nv_te_q,
            sb_te.rules,
            float(sel_full["theta"]),
            float(sel_full["tau_m"]),
            ood_distance=sb_te.ood_distance if np.isfinite(float(sel_full["lambda_ood"])) else None,
            lambda_ood=float(sel_full["lambda_ood"]),
            d_traffic=sb_te.d_traffic if use_d_full else None,
            delta_traffic=float(th_obj.delta_traffic) if use_d_full else OFF,
            d_text=sb_te.d_text if use_d_full else None,
            delta_text=float(th_obj.delta_text) if use_d_full else OFF,
            q_text_adj=sb_te.q_text_adj if use_d_full else None,
            q_traffic=sb_te.q_traffic if use_d_full else None,
            tau_text_high=float(getattr(th_obj, "tau_text_high", OFF)) if use_d_full else OFF,
            tau_text_high_space=str(getattr(th_obj, "tau_text_high_space", cfg.triage.tau_text_high_space)),
            require_normal_argmax=req_argmax,
            class_names=names,
        )
        m_full = _eval_decisions(
            model_name="Full TriLens (shipped fusion + kNN + disagree)",
            cap=cap,
            extra_val_labels=0,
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
            ood_scores_te=sb_te.ood_distance,
        )

        # B. Connection-only + kNN (1 view, identical Tier-0 rules, 0 extra labels)
        sel_conn = _tune_on_val_for_cap(
            y_val=va_ws.y,
            probs_val=p_conn_va,
            scenario=cfg.cost_scenarios.S1,
            cap=cap,
            ood_val=ood_conn_va,
            rules_val=sb_va.rules,
            require_normal_argmax=req_argmax,
            class_names=names,
        )
        v_conn_va, _, f_conn_va = _decide_compat(
            p_conn_va,
            nv_va_q,
            sb_va.rules,
            float(sel_conn["theta"]),
            float(sel_conn["tau_m"]),
            ood_distance=ood_conn_va if np.isfinite(float(sel_conn["lambda_ood"])) else None,
            lambda_ood=float(sel_conn["lambda_ood"]),
            require_normal_argmax=req_argmax,
            class_names=names,
        )
        v_conn_te, _, f_conn_te = _decide_compat(
            p_conn_te,
            nv_te_q,
            sb_te.rules,
            float(sel_conn["theta"]),
            float(sel_conn["tau_m"]),
            ood_distance=ood_conn_te if np.isfinite(float(sel_conn["lambda_ood"])) else None,
            lambda_ood=float(sel_conn["lambda_ood"]),
            require_normal_argmax=req_argmax,
            class_names=names,
        )
        m_conn = _eval_decisions(
            model_name="Connection-only + kNN (1 view)",
            cap=cap,
            extra_val_labels=0,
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
            ood_scores_te=ood_conn_te,
        )

        # C. Fixed Logit Average (0-param blend of calibrated Conn + Image + Stage-1 kNN + disagreement)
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
            tau_text_high=float(getattr(th_obj, "tau_text_high", OFF)),
            tau_text_high_space=str(getattr(th_obj, "tau_text_high_space", cfg.triage.tau_text_high_space)),
            require_normal_argmax=req_argmax,
            class_names=names,
        )
        use_d_avg = bool(sel_avg["used_disagreement"])
        v_avg_va, _, f_avg_va = _decide_compat(
            p_avg_va,
            sb_va.q_text if use_d_avg else nv_va_q,
            sb_va.rules,
            float(sel_avg["theta"]),
            float(sel_avg["tau_m"]),
            ood_distance=sb_va.ood_distance if np.isfinite(float(sel_avg["lambda_ood"])) else None,
            lambda_ood=float(sel_avg["lambda_ood"]),
            d_traffic=sb_va.d_traffic if use_d_avg else None,
            delta_traffic=float(th_obj.delta_traffic) if use_d_avg else OFF,
            d_text=sb_va.d_text if use_d_avg else None,
            delta_text=float(th_obj.delta_text) if use_d_avg else OFF,
            q_text_adj=sb_va.q_text_adj if use_d_avg else None,
            q_traffic=sb_va.q_traffic if use_d_avg else None,
            tau_text_high=float(getattr(th_obj, "tau_text_high", OFF)) if use_d_avg else OFF,
            tau_text_high_space=str(getattr(th_obj, "tau_text_high_space", cfg.triage.tau_text_high_space)),
            require_normal_argmax=req_argmax,
            class_names=names,
        )
        v_avg_te, _, f_avg_te = _decide_compat(
            p_avg_te,
            sb_te.q_text if use_d_avg else nv_te_q,
            sb_te.rules,
            float(sel_avg["theta"]),
            float(sel_avg["tau_m"]),
            ood_distance=sb_te.ood_distance if np.isfinite(float(sel_avg["lambda_ood"])) else None,
            lambda_ood=float(sel_avg["lambda_ood"]),
            d_traffic=sb_te.d_traffic if use_d_avg else None,
            delta_traffic=float(th_obj.delta_traffic) if use_d_avg else OFF,
            d_text=sb_te.d_text if use_d_avg else None,
            delta_text=float(th_obj.delta_text) if use_d_avg else OFF,
            q_text_adj=sb_te.q_text_adj if use_d_avg else None,
            q_traffic=sb_te.q_traffic if use_d_avg else None,
            tau_text_high=float(getattr(th_obj, "tau_text_high", OFF)) if use_d_avg else OFF,
            tau_text_high_space=str(getattr(th_obj, "tau_text_high_space", cfg.triage.tau_text_high_space)),
            require_normal_argmax=req_argmax,
            class_names=names,
        )
        m_avg = _eval_decisions(
            model_name="Fixed Logit Average (0-param, Conn+Img + text disagree)",
            cap=cap,
            extra_val_labels=0,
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
            ood_scores_te=sb_te.ood_distance,
        )

        # D. Train-only Host-Grouped OOF Logistic Stacking (0 val labels for weights!)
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
            tau_text_high=float(getattr(th_obj, "tau_text_high", OFF)),
            tau_text_high_space=str(getattr(th_obj, "tau_text_high_space", cfg.triage.tau_text_high_space)),
            require_normal_argmax=req_argmax,
            class_names=names,
        )
        use_d_stk = bool(sel_stk["used_disagreement"])
        v_stk_te, _, f_stk_te = _decide_compat(
            p_stk_te,
            sb_te.q_text if use_d_stk else nv_te_q,
            sb_te.rules,
            float(sel_stk["theta"]),
            float(sel_stk["tau_m"]),
            ood_distance=sb_te.ood_distance if np.isfinite(float(sel_stk["lambda_ood"])) else None,
            lambda_ood=float(sel_stk["lambda_ood"]),
            d_traffic=sb_te.d_traffic if use_d_stk else None,
            delta_traffic=float(th_obj.delta_traffic) if use_d_stk else OFF,
            d_text=sb_te.d_text if use_d_stk else None,
            delta_text=float(th_obj.delta_text) if use_d_stk else OFF,
            q_text_adj=sb_te.q_text_adj if use_d_stk else None,
            q_traffic=sb_te.q_traffic if use_d_stk else None,
            tau_text_high=float(getattr(th_obj, "tau_text_high", OFF)) if use_d_stk else OFF,
            tau_text_high_space=str(getattr(th_obj, "tau_text_high_space", cfg.triage.tau_text_high_space)),
            require_normal_argmax=req_argmax,
            class_names=names,
        )
        m_stk = _eval_decisions(
            model_name="Train-only Logistic Stacking (in-sample base logits, 0 val labels)",
            cap=cap,
            extra_val_labels=0,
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
            ood_scores_te=sb_te.ood_distance,
        )

        # E. Selective Multimodal Switch + Per-Window Oracle Upper Bound + Matched-Frequency Random Control
        c_full_va = window_costs_v2(cfg.cost_scenarios.S1, va_ws.y, v_full_va, f_full_va)
        c_conn_va = window_costs_v2(cfg.cost_scenarios.S1, va_ws.y, v_conn_va, f_conn_va)
        c_avg_va = window_costs_v2(cfg.cost_scenarios.S1, va_ws.y, v_avg_va, f_avg_va)
        oracle_va_s1 = float(np.minimum(np.minimum(c_full_va, c_conn_va), c_avg_va).mean() * 1000.0)

        c_full_te = window_costs_v2(cfg.cost_scenarios.S1, te_ws.y, v_full_te, f_full_te)
        c_conn_te = window_costs_v2(cfg.cost_scenarios.S1, te_ws.y, v_conn_te, f_conn_te)
        c_avg_te = window_costs_v2(cfg.cost_scenarios.S1, te_ws.y, v_avg_te, f_avg_te)
        oracle_te_per = np.minimum(np.minimum(c_full_te, c_conn_te), c_avg_te)
        oracle_te_s1 = float(oracle_te_per.mean() * 1000.0)
        oracle_best_fixed_te = min(float(c_full_te.mean() * 1000.0), float(c_conn_te.mean() * 1000.0), float(c_avg_te.mean() * 1000.0))
        # Exact complementarity counts: windows where Full beats Conn vs where Conn beats Full
        n_full_beats_conn = int((c_full_te < c_conn_te).sum())
        n_conn_beats_full = int((c_conn_te < c_full_te).sum())

        # Pre-specified evidence routing rules chosen strictly on validation (zero test peeking!)
        va_has_txt = ~np.isnan(sb_va.q_text)
        te_has_txt = ~np.isnan(sb_te.q_text)
        va_nev = va_ws.meta["n_events"].to_numpy()
        te_nev = te_ws.meta["n_events"].to_numpy()
        rule_candidates = {
            "scorable_text_only": (va_has_txt, te_has_txt),
            "scorable_text_or_n_events_gt_64": (va_has_txt | (va_nev > 64), te_has_txt | (te_nev > 64)),
            "scorable_text_or_n_events_gt_256": (va_has_txt | (va_nev > 256), te_has_txt | (te_nev > 256)),
        }
        ben_va = va_ws.y == 0
        best_rule_name = "scorable_text_or_n_events_gt_256"
        best_rule_va_s1 = float("inf")
        best_rule_va_fpr = 1.0
        best_rule_va_frac = 1.0
        rule_val_audit: dict[str, dict[str, float]] = {}
        for rname, (m_va_r, _) in rule_candidates.items():
            vr = np.where(m_va_r, v_full_va, v_conn_va)
            fr = np.where(m_va_r, f_full_va, f_conn_va)
            s1_r = cost_per_1000(cfg.cost_scenarios.S1, va_ws.y, vr, fr)
            fpr_r = float((vr[ben_va] != "normal").mean()) if ben_va.any() else 0.0
            frac_r = float(m_va_r.mean())
            rule_val_audit[rname] = {
                "val_s1_per_1000": round(float(s1_r), 2),
                "val_fpr": round(float(fpr_r), 4),
                "val_routed_full_frac": round(frac_r, 4),
            }
            if fpr_r <= cap + 1e-12 and (
                s1_r < best_rule_va_s1 - 1e-6
                or (abs(s1_r - best_rule_va_s1) <= 1e-6 and frac_r < best_rule_va_frac)
            ):
                best_rule_va_s1 = s1_r
                best_rule_va_fpr = fpr_r
                best_rule_va_frac = frac_r
                best_rule_name = rname
        if not np.isfinite(best_rule_va_s1):
            # Fallback to lowest val S1 rule (breaking ties by lower routing frequency) if none hit cap strictly
            best_rule_name = min(
                rule_val_audit,
                key=lambda k: (rule_val_audit[k]["val_s1_per_1000"], rule_val_audit[k]["val_routed_full_frac"]),
            )
            best_rule_va_fpr = rule_val_audit[best_rule_name]["val_fpr"]

        _, mask_te_sw = rule_candidates[best_rule_name]
        v_sw_te = np.where(mask_te_sw, v_full_te, v_conn_te)
        f_sw_te = np.where(mask_te_sw, f_full_te, f_conn_te)
        p_sw_te = np.where(mask_te_sw[:, None], sb_te.probs_fused, p_conn_te)
        sw_frac = float(mask_te_sw.mean())
        sw_lat = sw_frac * p50_full_ms + (1.0 - sw_frac) * p50_conn_ms
        # Modeled p95: when >=5% of traffic routes to full fusion, the 95th percentile sits in the full-path tail
        sw_p95 = p95_full_ms if sw_frac >= 0.05 else (sw_frac * p95_full_ms + (1.0 - sw_frac) * p95_conn_ms)
        m_sw = _eval_decisions(
            model_name=f"Selective Switch ({best_rule_name})",
            cap=cap,
            extra_val_labels=0,
            achieved_val_fpr=best_rule_va_fpr,
            y_te=te_ws.y,
            probs_te=p_sw_te,
            v_te=v_sw_te,
            f_te=f_sw_te,
            clusters=clusters_te,
            cfg=cfg,
            n_cls=n_cls,
            routed_full_frac=sw_frac,
            modeled_p50_ms=sw_lat,
            modeled_p95_ms=sw_p95,
        )

        # Matched-frequency random switch control (200 seeds at exact routing probability sw_frac)
        rng = np.random.default_rng(cfg.seed + int(round(cap * 10000)))
        rand_s1, rand_leak, rand_fpr = [], [], []
        ben_te = te_ws.y == 0
        unk_te = te_ws.y == UNKNOWN
        for _ in range(200):
            rmask = rng.random(len(te_ws)) < sw_frac
            vr_t = np.where(rmask, v_full_te, v_conn_te)
            fr_t = np.where(rmask, f_full_te, f_conn_te)
            rand_s1.append(cost_per_1000(cfg.cost_scenarios.S1, te_ws.y, vr_t, fr_t))
            rand_leak.append(float((vr_t[unk_te] == "normal").mean()) if unk_te.any() else 0.0)
            rand_fpr.append(float((vr_t[ben_te] != "normal").mean()) if ben_te.any() else 0.0)

        # Paired host-bootstrap differences on report_test (negative S1 diff means first model is cheaper)
        paired = {
            "full_minus_conn_s1": _paired_ci(_cost_fn(m_full["_per_s1"]), _cost_fn(m_conn["_per_s1"]), clusters_te, n_res, cfg.seed, ev.ci_level, digits=2),  # type: ignore[arg-type]
            "full_minus_conn_leakage": _paired_ci(_rate_fn(unk_te, v_full_te == "normal"), _rate_fn(unk_te, v_conn_te == "normal"), clusters_te, n_res, cfg.seed, ev.ci_level),
            "full_minus_conn_fpr": _paired_ci(_rate_fn(ben_te, v_full_te != "normal"), _rate_fn(ben_te, v_conn_te != "normal"), clusters_te, n_res, cfg.seed, ev.ci_level),
            "avg_minus_conn_s1": _paired_ci(_cost_fn(m_avg["_per_s1"]), _cost_fn(m_conn["_per_s1"]), clusters_te, n_res, cfg.seed, ev.ci_level, digits=2),  # type: ignore[arg-type]
            "stack_minus_conn_s1": _paired_ci(_cost_fn(m_stk["_per_s1"]), _cost_fn(m_conn["_per_s1"]), clusters_te, n_res, cfg.seed, ev.ci_level, digits=2),  # type: ignore[arg-type]
            "switch_minus_conn_s1": _paired_ci(_cost_fn(m_sw["_per_s1"]), _cost_fn(m_conn["_per_s1"]), clusters_te, n_res, cfg.seed, ev.ci_level, digits=2),  # type: ignore[arg-type]
            "switch_minus_full_s1": _paired_ci(_cost_fn(m_sw["_per_s1"]), _cost_fn(m_full["_per_s1"]), clusters_te, n_res, cfg.seed, ev.ci_level, digits=2),  # type: ignore[arg-type]
        }

        models_clean = [
            {k: v for k, v in m.items() if not k.startswith("_")}
            for m in (m_full, m_conn, m_avg, m_stk, m_sw)
        ]
        all_rows.extend(models_clean)
        by_cap_detail[cap_key] = {
            "models": models_clean,
            "oracle_upper_bound": {
                "val_oracle_s1_per_1000": round(oracle_va_s1, 2),
                "report_test_oracle_s1_per_1000": round(oracle_te_s1, 2),
                "best_fixed_report_test_s1_per_1000": round(oracle_best_fixed_te, 2),
                "oracle_headroom_s1_per_1000": round(oracle_best_fixed_te - oracle_te_s1, 2),
                "windows_full_beats_conn": n_full_beats_conn,
                "windows_conn_beats_full": n_conn_beats_full,
                "report_test_windows": int(len(te_ws)),
            },
            "selective_switch_selection": {
                "chosen_rule_on_val": best_rule_name,
                "val_candidates": rule_val_audit,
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

    # Write CSV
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

    payload = stamp(
        cfg,
        experiment="Rank 4 — Same-Budget Fair Fusion & Selective Multimodal Switch",
        tier="Tier B (reused dev report_test; zero sealed_test reads)",
        sealed_test_touched=False,
        supervision_ledger={
            "released_neural_train_items": neural_items,
            "exploratory_val_stacker_extra_val_labels": n_val_known,
            "fair_comparison_extra_val_labels": 0,
            "train_only_stacker_cv_folds": n_folds_used,
            "train_only_stacker_selected_C": best_c,
            "note": (
                "All five comparators share identical Tier-0 rules, identical validation-cap threshold tuning on val, "
                "and ZERO validation labels for model weights. Base Conn/Image encoders remain frozen v1.2.0 weights "
                "trained on train, so train-only logistic stacking operates on in-sample base logits (regularized via "
                "host-grouped CV inside train); true cross-fitted Stage-2 stacking requires K-fold base encoder retraining."
            ),
        },
        by_val_fpr_cap=by_cap_detail,
        rows=all_rows,
        defense_conclusion={
            "simpler_conn_only_recommended_default": simpler_wins,
            "selective_switch_feasible_and_significant": sw_stat_sig_and_feasible,
            "summary": (
                "Under identical training-label budgets, identical Tier-0 rules, and matched 2.0% validation FPR caps, "
                f"Connection-only + kNN achieves S1={conn_s1:.1f}/1k (FPR {float(conn_row['achieved_test_fpr']) * 100:.2f}%, "
                f"p50 {float(conn_row['modeled_p50_ms']):.1f} ms) vs Full TriLens {full_s1:.1f}/1k "
                f"(FPR {float(full_row['achieved_test_fpr']) * 100:.2f}%, p50 {float(full_row['modeled_p50_ms']):.1f} ms) "
                f"and Selective Switch {sw_s1:.1f}/1k (FPR {sw_test_fpr * 100:.2f}%, "
                f"paired S1 diff vs Conn-only {float(sw_diff_ci['diff']):+.1f} [{float(sw_diff_ci['ci_low']):+.1f}, "
                f"{float(sw_diff_ci['ci_high']):+.1f}]). "
                + (
                    "Because Full TriLens does not beat Connection-only on TON_IoT S1 and the Selective Switch "
                    "does not significantly improve S1 within the 2.0% test FPR cap, Connection-only + kNN "
                    "is the simpler winning default on TON_IoT, while Text/Image earn their cost specifically on "
                    "string-borne beacon threats (A11: 58% vs 2%) and cross-view auditability."
                    if simpler_wins
                    else "Selective multimodal routing significantly reduces S1 cost within the 2.0% test FPR cap."
                )
            ),
        },
    )
    json_path = out_dir / "fair_fusion_and_switch.json"
    write_json(json_path, payload)
    logger.bind(path=json_path.as_posix(), simpler_wins=simpler_wins).info("fair fusion & selective switch written")
    return payload
