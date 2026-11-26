"""Matched-FPR operating curves and exact S1 asymmetric cost decomposition (C2, Tier B reused dev).

Compares TriLens (full), Conn-only, Raw HGB (same-proc), Calibrated HGB (same-proc), and all five A6 OOD
detectors (Stage-1 kNN, Dual-Mode Fused kNN, MSP, Energy, Mahalanobis) at matched validation benign-FPR caps
(0.5%, 1.0%, 1.5%, 2.0%, plus adjacent attainable operating points when a cap is unattainable), with
host-clustered 95% bootstrap confidence intervals and paired differences on ``report_test``.

Also computes the exact additive S1 cost decomposition verifying the share of expected cost driven by
missed attacks, missed unknown attacks, and sparse 1-2 event unknown windows, without reading ``sealed_test``.
"""

from __future__ import annotations

import csv
import inspect
import json

import numpy as np
from loguru import logger
from sklearn.metrics import f1_score, roc_auc_score

from trilens.data.dataset import UNKNOWN, WindowSet, classes, load_windows
from trilens.data.ledger import Ledger
from trilens.evaluation import baselines as bl
from trilens.evaluation.bootstrap import cluster_bootstrap, paired_difference
from trilens.evaluation.costs import NO_FAMILY, cost_per_1000, window_costs_v2
from trilens.evaluation.evaluate import _fit_hgb_bundle, _open_world_with_thresholds
from trilens.evaluation.scoring import ScoredBatch, score_window_set
from trilens.models.ood import DeepKNN, MahalanobisOOD, energy_score, msp_score, stage1_concat_embeddings
from trilens.pipeline.triage import (
    OFF,
    Scorer,
    Thresholds,
    _largest_threshold,
    decide,
    load_thresholds,
    prior_adjusted_logits,
)
from trilens.utils.config import Config, CostScenario
from trilens.utils.provenance import stamp, write_json

DEFAULT_MATCHED_CAPS: tuple[float, ...] = (0.005, 0.010, 0.015, 0.020)

MATCHED_CSV_COLUMNS: list[str] = [
    "tier",
    "system",
    "system_group",
    "target_val_fpr_cap",
    "operating_point_kind",
    "attainable_on_val",
    "min_attainable_val_fpr",
    "achieved_val_fpr",
    "achieved_test_fpr",
    "test_fpr_ci_low",
    "test_fpr_ci_high",
    "unknown_to_normal_leakage",
    "leakage_ci_low",
    "leakage_ci_high",
    "known_macro_f1",
    "f1_ci_low",
    "f1_ci_high",
    "unknown_named_as_known_family",
    "known_attack_missed",
    "ood_auroc_heldout",
    "cost_s1_per_1000",
    "cost_s1_ci_low",
    "cost_s1_ci_high",
    "cost_s0_per_1000",
    "escalations_per_1000",
    "selected_theta",
    "selected_tau_m",
    "selected_lambda_ood",
    "used_disagreement",
    "require_normal_argmax",
]


def _host_clusters(ws: WindowSet) -> np.ndarray:
    """Host-level cluster identifiers (``orig_h``) for conservative host-clustered bootstrap CIs."""
    return ws.meta["orig_h"].to_numpy().astype(str)


def _metric_ci(
    fn,  # noqa: ANN001
    clusters: np.ndarray,
    n_resamples: int,
    seed: int,
    level: float,
) -> dict[str, float]:
    p, lo, hi = cluster_bootstrap(fn, clusters, n_resamples, seed, level)
    if not np.isfinite(p):
        return {"value": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    return {
        "value": float(p),
        "ci_low": float(lo) if np.isfinite(lo) else float(p),
        "ci_high": float(hi) if np.isfinite(hi) else float(p),
    }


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


def _decide_compat(
    probs: np.ndarray,
    q_text: np.ndarray,
    rules: list[list[str]],
    theta: float,
    tau_m: float,
    *,
    ood_distance: np.ndarray | None = None,
    lambda_ood: float = float("inf"),
    d_traffic: np.ndarray | None = None,
    delta_traffic: float = OFF,
    d_text: np.ndarray | None = None,
    delta_text: float = OFF,
    q_text_adj: np.ndarray | None = None,
    q_traffic: np.ndarray | None = None,
    tau_text_high: float = OFF,
    tau_text_high_space: str = "raw",
    require_normal_argmax: bool = True,
    tier1_filtered: np.ndarray | None = None,
    class_names: list[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    params = inspect.signature(decide).parameters
    extra: dict[str, object] = {}
    if "tau_text_high" in params:
        extra["tau_text_high"] = float(tau_text_high)
    if "tau_text_high_space" in params:
        extra["tau_text_high_space"] = str(tau_text_high_space)
    if "require_normal_argmax" in params:
        extra["require_normal_argmax"] = bool(require_normal_argmax)
    return decide(
        probs,
        q_text,
        rules,
        float(theta),
        float(tau_m),
        OFF,
        ood_distance=ood_distance,
        lambda_ood=float(lambda_ood),
        d_traffic=d_traffic,
        delta_traffic=float(delta_traffic),
        d_text=d_text,
        delta_text=float(delta_text),
        q_text_adj=q_text_adj,
        q_traffic=q_traffic,
        tier1_filtered=tier1_filtered,
        class_names=class_names,
        **extra,
    )


def _tune_on_val_for_cap(
    *,
    y_val: np.ndarray,
    probs_val: np.ndarray,
    scenario: CostScenario,
    cap: float,
    ood_val: np.ndarray | None = None,
    q_text_val: np.ndarray | None = None,
    rules_val: list[list[str]] | None = None,
    d_traffic_val: np.ndarray | None = None,
    delta_traffic: float = OFF,
    d_text_val: np.ndarray | None = None,
    delta_text: float = OFF,
    q_text_adj_val: np.ndarray | None = None,
    q_traffic_val: np.ndarray | None = None,
    tau_text_high: float = OFF,
    tau_text_high_space: str = "raw",
    tier1_filtered_val: np.ndarray | None = None,
    require_normal_argmax: bool = True,
    allow_disagreement_fallback: bool = True,
    class_names: list[str] | None = None,
) -> dict[str, object]:
    """Select S1-optimal ``(theta, lambda_ood, tau_m)`` on ``val`` subject to ``val benign FPR <= cap``.

    When ``cap`` is unattainable under the active disagreement flags or ``require_normal_argmax=True``,
    records ``attainable_on_val`` and ``min_attainable_val_fpr`` honestly and returns the closest feasible
    operating point (preferring lower FPR first, then lower S1 cost).
    """
    n_va = len(y_val)
    ben = y_val == 0
    nv_q = np.full(n_va, np.nan, dtype=np.float64)
    nv_r: list[list[str]] = [[] for _ in range(n_va)]
    q_tx = q_text_val if q_text_val is not None else nv_q
    rl = rules_val if rules_val is not None else nv_r

    has_disagree = bool(
        (d_traffic_val is not None and delta_traffic < OFF)
        or (d_text_val is not None and delta_text < OFF)
        or (q_text_val is not None and tau_text_high < OFF)
    )

    p_ben = probs_val[ben, 0] if ben.any() else probs_val[:, 0]
    q_grid = (
        0.0005,
        0.001,
        0.002,
        0.003,
        0.004,
        0.005,
        0.007,
        0.009,
        0.010,
        0.012,
        0.014,
        0.015,
        0.017,
        0.019,
        0.020,
        0.025,
        0.030,
        0.040,
        0.050,
    )
    th_set = {0.0, 0.05, 0.15, 0.30, 0.50, 0.70, 0.85, 0.95}
    if len(p_ben) > 0:
        th_set.update(float(np.clip(np.quantile(p_ben, q), 0.0, 1.0)) for q in q_grid)
        # Include exact order statistics around the cap + exact operating_point allowance threshold
        s_pb = np.sort(p_ben)
        for k_idx in sorted({0, 1, 2, 3, 5, 8, 10, 15, 19, 20, 25, 29, 30, 35, 38, 39, 40}):
            if k_idx < len(s_pb):
                th_set.add(float(s_pb[k_idx]))
        rule_mal = np.array([bool(h) and h[0].split(":")[1] == "malicious" for h in rl], dtype=bool)
        non_norm_arg = probs_val.argmax(1) != 0 if require_normal_argmax else np.zeros(n_va, dtype=bool)
        already_esc = rule_mal | non_norm_arg
        allowed_op = int(np.floor(float(cap) * int(ben.sum()))) - int((ben & already_esc).sum())
        ok_scores = probs_val[ben & ~already_esc, 0]
        if len(ok_scores) > 0:
            th_set.add(float(_largest_threshold(ok_scores, allowed_op)))
    theta_grid = sorted(th_set)

    if ood_val is not None and np.isfinite(ood_val).any():
        o_ben = ood_val[ben] if ben.any() else ood_val
        o_ben = o_ben[np.isfinite(o_ben)]
        lam_set = {float("inf")}
        if len(o_ben) > 0:
            for q in (
                0.0005,
                0.001,
                0.002,
                0.003,
                0.004,
                0.005,
                0.007,
                0.009,
                0.010,
                0.012,
                0.015,
                0.018,
                0.020,
                0.025,
                0.030,
            ):
                lam_set.add(float(np.quantile(o_ben, 1.0 - q)))
            lam_set.add(float(np.nextafter(float(o_ben.max()), float("inf"))))
        lam_grid = sorted(lam_set)
    else:
        lam_grid = [float("inf")]

    # Minimum attainable val FPR (at theta=0.0, lambda=inf, without extra disagreement)
    v_floor, _, _ = _decide_compat(
        probs_val,
        nv_q,
        rl,
        0.0,
        OFF,
        ood_distance=None,
        lambda_ood=float("inf"),
        require_normal_argmax=require_normal_argmax,
        tier1_filtered=tier1_filtered_val,
        class_names=class_names,
    )
    min_fpr = float((v_floor[ben] != "normal").mean()) if ben.any() else 0.0

    def _run_val(theta: float, lam: float, tau_m: float, use_dis: bool) -> tuple[np.ndarray, np.ndarray]:
        v, _, f = _decide_compat(
            probs_val,
            q_tx if use_dis else nv_q,
            rl,
            theta,
            tau_m,
            ood_distance=ood_val if np.isfinite(lam) else None,
            lambda_ood=lam,
            d_traffic=d_traffic_val if use_dis else None,
            delta_traffic=delta_traffic if use_dis else OFF,
            d_text=d_text_val if use_dis else None,
            delta_text=delta_text if use_dis else OFF,
            q_text_adj=q_text_adj_val if use_dis else None,
            q_traffic=q_traffic_val if use_dis else None,
            tau_text_high=tau_text_high if use_dis else OFF,
            tau_text_high_space=tau_text_high_space,
            require_normal_argmax=require_normal_argmax,
            tier1_filtered=tier1_filtered_val,
            class_names=class_names,
        )
        return v, f

    dis_modes = (
        [True, False]
        if (has_disagree and allow_disagreement_fallback)
        else ([True] if has_disagree else [False])
    )

    best_feas: tuple[float, float, float, float, bool] | None = None
    best_fallback: tuple[float, float, float, float, bool] | None = None

    for use_dis in dis_modes:
        for lam in lam_grid:
            for th_v in theta_grid:
                v_pre, f_pre = _run_val(th_v, lam, 0.95, use_dis)
                fpr_va = float((v_pre[ben] != "normal").mean()) if ben.any() else 0.0
                c_pre = cost_per_1000(scenario, y_val, v_pre, f_pre)
                cand_fb = (fpr_va, c_pre, th_v, lam, use_dis)
                if best_fallback is None or cand_fb[:2] < best_fallback[:2]:
                    best_fallback = cand_fb
                if fpr_va <= cap + 1e-12:
                    cand = (c_pre, fpr_va, th_v, lam, use_dis)
                    if best_feas is None or cand[:2] < best_feas[:2]:
                        best_feas = cand
        if best_feas is not None:
            break

    attainable = best_feas is not None
    chosen = best_feas if best_feas is not None else best_fallback
    assert chosen is not None
    if attainable:
        _, fpr_sel, ch_theta, ch_lam, ch_dis = chosen
    else:
        fpr_sel, _, ch_theta, ch_lam, ch_dis = chosen

    # Optimize tau_m strictly on val at exact order-statistic thresholds (matches triage.py::operating_point!)
    v_off, r_off, f_off = _decide_compat(
        probs_val,
        q_tx if ch_dis else nv_q,
        rl,
        ch_theta,
        OFF,
        ood_distance=ood_val if np.isfinite(ch_lam) else None,
        lambda_ood=ch_lam,
        d_traffic=d_traffic_val if ch_dis else None,
        delta_traffic=delta_traffic if ch_dis else OFF,
        d_text=d_text_val if ch_dis else None,
        delta_text=delta_text if ch_dis else OFF,
        q_text_adj=q_text_adj_val if ch_dis else None,
        q_traffic=q_traffic_val if ch_dis else None,
        tau_text_high=tau_text_high if ch_dis else OFF,
        tau_text_high_space=tau_text_high_space,
        require_normal_argmax=require_normal_argmax,
        tier1_filtered=tier1_filtered_val,
        class_names=class_names,
    )
    lc_mask = r_off == "low_confidence"
    p_atk_all = probs_val[:, 1:].max(axis=1) if probs_val.shape[1] > 1 else np.zeros(n_va, dtype=np.float64)
    fam_atk_all = (
        (1 + probs_val[:, 1:].argmax(axis=1)).astype(np.int64)
        if probs_val.shape[1] > 1
        else np.full(n_va, NO_FAMILY, dtype=np.int64)
    )
    cand_p = np.unique(p_atk_all[lc_mask]) if lc_mask.any() else np.array([], dtype=np.float64)
    tau_grid = sorted({0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.95, 0.98, OFF, *(float(x) for x in cand_p)})
    best_tau = OFF
    best_c = float("inf")
    v_work = v_off.copy()
    f_work = f_off.copy()
    lc_idx = np.flatnonzero(lc_mask)
    for tm in tau_grid:
        if len(lc_idx) > 0:
            is_mal = p_atk_all[lc_idx] >= tm
            v_work[lc_idx] = np.where(is_mal, "malicious", "anomalous")
            f_work[lc_idx] = np.where(is_mal, fam_atk_all[lc_idx], NO_FAMILY)
        c_t = cost_per_1000(scenario, y_val, v_work, f_work)
        if c_t <= best_c + 1e-9:  # ties favor higher tau_m (fewer wrong-family names)
            best_c = c_t
            best_tau = float(tm)

    return {
        "attainable_on_val": bool(attainable),
        "min_attainable_val_fpr": float(min_fpr),
        "achieved_val_fpr": float(fpr_sel),
        "val_cost_s1_per_1000": float(best_c),
        "theta": float(ch_theta),
        "tau_m": float(best_tau),
        "lambda_ood": float(ch_lam),
        "used_disagreement": bool(ch_dis),
        "require_normal_argmax": bool(require_normal_argmax),
    }


def _evaluate_operating_point(
    *,
    system: str,
    system_group: str,
    cap: float,
    op_kind: str,
    tuned: dict[str, object],
    te: WindowSet,
    probs_te: np.ndarray,
    verdict_te: np.ndarray,
    family_te: np.ndarray,
    ood_te: np.ndarray | None,
    host_clusters: np.ndarray,
    cfg: Config,
    n_cls: int,
) -> dict[str, object]:
    y = te.y
    ben = y == 0
    unk = y == UNKNOWN
    known_atk = y > 0
    in_dist = ~unk
    pred = probs_te.argmax(axis=1)
    esc = verdict_te != "normal"
    c_s1 = window_costs_v2(cfg.cost_scenarios.S1, y, verdict_te, family_te)
    c_s0 = window_costs_v2(cfg.cost_scenarios.S0, y, verdict_te, family_te)
    n_boot = int(cfg.evaluation.bootstrap_resamples)
    ci_lvl = float(cfg.evaluation.ci_level)

    fpr_ci = _metric_ci(_rate_fn(ben, esc), host_clusters, n_boot, cfg.seed, ci_lvl)
    leak_ci = _metric_ci(_rate_fn(unk, verdict_te == "normal"), host_clusters, n_boot, cfg.seed, ci_lvl)
    f1_ci = _metric_ci(_macro_f1_fn(y, pred, n_cls), host_clusters, n_boot, cfg.seed, ci_lvl)
    s1_ci = _metric_ci(_cost_fn(c_s1), host_clusters, n_boot, cfg.seed, ci_lvl)
    s0_val = float(c_s0.mean() * 1000.0) if len(c_s0) else 0.0
    esc_1k_ci = _metric_ci(
        lambda idx: float(esc[idx].mean() * 1000.0), host_clusters, n_boot, cfg.seed, ci_lvl
    )
    unk_mal = float((verdict_te[unk] == "malicious").mean()) if unk.any() else 0.0
    known_miss = float((verdict_te[known_atk] == "normal").mean()) if known_atk.any() else 0.0
    ood_auc = (
        float(roc_auc_score(unk[unk | in_dist], ood_te[unk | in_dist]))
        if (ood_te is not None and unk.any() and in_dist.any() and np.isfinite(ood_te).all())
        else float("nan")
    )
    lam_val = float(tuned["lambda_ood"])
    return {
        "tier": "B_reused_dev",
        "system": system,
        "system_group": system_group,
        "target_val_fpr_cap": float(cap),
        "operating_point_kind": op_kind,
        "attainable_on_val": bool(tuned["attainable_on_val"]),
        "min_attainable_val_fpr": round(float(tuned["min_attainable_val_fpr"]), 6),
        "achieved_val_fpr": round(float(tuned["achieved_val_fpr"]), 6),
        "achieved_test_fpr": round(fpr_ci["value"], 6),
        "test_fpr_ci_low": round(fpr_ci["ci_low"], 6),
        "test_fpr_ci_high": round(fpr_ci["ci_high"], 6),
        "unknown_to_normal_leakage": round(leak_ci["value"], 6),
        "leakage_ci_low": round(leak_ci["ci_low"], 6),
        "leakage_ci_high": round(leak_ci["ci_high"], 6),
        "known_macro_f1": round(f1_ci["value"], 6),
        "f1_ci_low": round(f1_ci["ci_low"], 6),
        "f1_ci_high": round(f1_ci["ci_high"], 6),
        "unknown_named_as_known_family": round(unk_mal, 6),
        "known_attack_missed": round(known_miss, 6),
        "ood_auroc_heldout": round(ood_auc, 6) if np.isfinite(ood_auc) else None,
        "cost_s1_per_1000": round(s1_ci["value"], 2),
        "cost_s1_ci_low": round(s1_ci["ci_low"], 2),
        "cost_s1_ci_high": round(s1_ci["ci_high"], 2),
        "cost_s0_per_1000": round(s0_val, 2),
        "escalations_per_1000": round(esc_1k_ci["value"], 1),
        "escalations_ci_low": round(esc_1k_ci["ci_low"], 1),
        "escalations_ci_high": round(esc_1k_ci["ci_high"], 1),
        "selected_theta": round(float(tuned["theta"]), 6),
        "selected_tau_m": round(float(tuned["tau_m"]), 6),
        "selected_lambda_ood": round(lam_val, 6) if np.isfinite(lam_val) else None,
        "used_disagreement": bool(tuned["used_disagreement"]),
        "require_normal_argmax": bool(tuned["require_normal_argmax"]),
        "verdicts": {lbl: int((verdict_te == lbl).sum()) for lbl in ("normal", "malicious", "anomalous")},
    }


def compute_cost_decomposition(
    cfg: Config,
    ws: WindowSet,
    verdict: np.ndarray,
    family: np.ndarray,
    *,
    scenario_name: str = "S1",
    reason: np.ndarray | None = None,
    system_name: str = "TriLens (shipped)",
) -> dict[str, object]:
    """Exact additive decomposition of expected cost per 1,000 windows for any scenario (``S0``/``S1``/``S2``/etc.)."""
    sc = cfg.cost_scenarios.get(scenario_name)
    sc_low = scenario_name.lower()
    y = ws.y
    n = len(y)
    n_ev = np.array([len(e) for e in ws.events], dtype=np.int64)
    groups = (
        ws.meta["group"].to_numpy().astype(str) if "group" in ws.meta.columns else np.full(n, "", dtype=str)
    )

    per_win = window_costs_v2(sc, y, verdict, family)
    total_cost = float(per_win.sum())
    cost_1k = float(total_cost / max(n, 1) * 1000.0)

    attack = y != 0
    benign = y == 0
    unknown = y == UNKNOWN
    known_atk = y > 0

    m_missed_all = attack & (verdict == "normal")
    m_missed_unk = unknown & (verdict == "normal")
    m_missed_unk_sparse = m_missed_unk & (n_ev <= 2)
    m_missed_unk_ge3 = m_missed_unk & (n_ev >= 3)
    m_missed_known = known_atk & (verdict == "normal")
    m_atk_anom = attack & (verdict == "anomalous")
    m_ben_anom = benign & (verdict == "anomalous")
    m_ben_mal = benign & (verdict == "malicious")
    m_wrong_fam = attack & (verdict == "malicious") & (family != NO_FAMILY) & (family != y)

    def _entry(mask: np.ndarray, weight: float) -> dict[str, object]:
        cnt = int(mask.sum())
        tot = float(cnt * weight)
        share = round(tot / max(total_cost, 1e-12), 6)
        d: dict[str, object] = {
            "count": cnt,
            "cost_each": float(weight),
            "total_cost": round(tot, 4),
            "cost_per_1000": round(tot / max(n, 1) * 1000.0, 4),
            "share_of_total": share,
            f"share_of_total_{sc_low}": share,
        }
        return d

    components = {
        "missed_attacks_total": _entry(m_missed_all, float(sc.missed_attack)),
        "unknown_missed": _entry(m_missed_unk, float(sc.missed_attack)),
        "sparse_1_2_event_unknown_missed": _entry(m_missed_unk_sparse, float(sc.missed_attack)),
        "non_sparse_ge3_event_unknown_missed": _entry(m_missed_unk_ge3, float(sc.missed_attack)),
        "known_attack_missed": _entry(m_missed_known, float(sc.missed_attack)),
        "attack_to_anomalous": _entry(m_atk_anom, float(sc.attack_to_anomalous)),
        "benign_to_anomalous": _entry(m_ben_anom, float(sc.benign_to_anomalous)),
        "benign_to_malicious": _entry(m_ben_mal, float(sc.benign_to_malicious)),
        "wrong_family_attack": _entry(m_wrong_fam, float(sc.wrong_family_attack)),
    }

    # Exact identity check across the 5 mutually exhaustive cost buckets
    bucket_sum = (
        float(components["missed_attacks_total"]["total_cost"])
        + float(components["attack_to_anomalous"]["total_cost"])
        + float(components["benign_to_anomalous"]["total_cost"])
        + float(components["benign_to_malicious"]["total_cost"])
        + float(components["wrong_family_attack"]["total_cost"])
    )
    if abs(bucket_sum - total_cost) > 1e-6:
        raise RuntimeError(
            f"{scenario_name} decomposition mismatch: buckets={bucket_sum} vs total={total_cost}"
        )

    # Per-family unknown sparse breakdown
    unk_families: dict[str, dict[str, int]] = {}
    for fam in sorted({str(g) for g in groups[unknown]}):
        fm = unknown & (groups == fam)
        unk_families[fam] = {
            "total_windows": int(fm.sum()),
            "sparse_1_2_event_windows": int((fm & (n_ev <= 2)).sum()),
            "missed_total": int((fm & (verdict == "normal")).sum()),
            "missed_sparse_1_2_event": int((fm & (verdict == "normal") & (n_ev <= 2)).sum()),
            "missed_ge3_event": int((fm & (verdict == "normal") & (n_ev >= 3)).sum()),
            "escalated_anomalous": int((fm & (verdict == "anomalous")).sum()),
            "escalated_malicious": int((fm & (verdict == "malicious")).sum()),
        }

    # Mechanistic abstention breakdown on held-out unknown windows (Page-1 Discovery!)
    unk_mech: dict[str, object] = {}
    if reason is not None and unknown.any():
        u_res = reason[unknown].astype(str)
        u_ver = verdict[unknown].astype(str)
        n_unk_anom = int((u_ver == "anomalous").sum())
        reason_counts = {str(r): int((u_res == r).sum()) for r in sorted(set(u_res.tolist()))}
        anom_reason_counts = {
            str(r): int(((u_ver == "anomalous") & (u_res == r)).sum())
            for r in sorted(set(u_res[u_ver == "anomalous"].tolist()))
        }
        unk_mech = {
            "n_unknown_windows": int(unknown.sum()),
            "n_abstained_anomalous": n_unk_anom,
            "n_named_malicious": int((u_ver == "malicious").sum()),
            "n_missed_normal": int((u_ver == "normal").sum()),
            "all_reason_counts": reason_counts,
            "abstention_reason_counts": anom_reason_counts,
            "ood_knn_share_of_abstentions": round(
                float(anom_reason_counts.get("ood_knn", 0)) / max(n_unk_anom, 1), 6
            ),
            "low_confidence_share_of_abstentions": round(
                float(anom_reason_counts.get("low_confidence", 0)) / max(n_unk_anom, 1), 6
            ),
            "views_disagree_share_of_abstentions": round(
                float(anom_reason_counts.get("views_disagree", 0)) / max(n_unk_anom, 1), 6
            ),
        }

    return {
        "system": system_name,
        "scenario": scenario_name,
        "windows": int(n),
        "total_cost": round(total_cost, 4),
        "cost_per_1000": round(cost_1k, 4),
        f"total_{sc_low}_cost": round(total_cost, 4),
        f"cost_{sc_low}_per_1000": round(cost_1k, 4),
        "exact_additive_check_diff": round(abs(bucket_sum - total_cost), 9),
        "components": components,
        "unknown_family_sparsity_breakdown": unk_families,
        "unknown_abstention_mechanism": unk_mech,
    }


def compute_s1_cost_decomposition(
    cfg: Config,
    ws: WindowSet,
    verdict: np.ndarray,
    family: np.ndarray,
    *,
    reason: np.ndarray | None = None,
    system_name: str = "TriLens (shipped)",
) -> dict[str, object]:
    """Exact additive decomposition of S1 expected cost per 1,000 windows (backward-compat wrapper)."""
    return compute_cost_decomposition(
        cfg, ws, verdict, family, scenario_name="S1", reason=reason, system_name=system_name
    )


def _load_lofo_val_pool(
    cfg: Config,
    va: WindowSet,
    sb_va_full: ScoredBatch,
    th: Thresholds,
) -> dict[str, object] | None:
    """Load the released seed's LOFO OOF validation pool anchored on ``va`` (0 test reads)."""
    oof_path = cfg.paths.outputs / "eval" / "lofo_oof_seed101.npz"
    if not oof_path.is_file():
        return None
    n_va = len(va)
    with np.load(oof_path, allow_pickle=False) as z:
        probs = z["probs_fused"].astype(np.float64).copy()
        y = z["y"].astype(np.int64).copy()
        ood = z["ood_distance"].astype(np.float64).copy()
        dtr = z["d_traffic"].astype(np.float64).copy()
        qtr = z["q_traffic"].astype(np.float64).copy()
        rules = (
            [list(json.loads(str(s))) for s in z["rules_json"].tolist()]
            if "rules_json" in z.files
            else [[] for _ in range(len(y))]
        )
        beta_grid = list(cfg.pipeline.text_length_beta_grid)
        b_idx = next((i for i, b in enumerate(beta_grid) if abs(float(b) - float(th.beta_text)) < 1e-6), 0)
        q_key = f"q_text_b{b_idx}" if f"q_text_b{b_idx}" in z.files else "q_text_b0"
        q_tx = z[q_key].astype(np.float64).copy() if q_key in z.files else np.full(len(y), np.nan)

    if len(y) >= n_va and np.array_equal(y[:n_va], va.y):
        probs[:n_va] = sb_va_full.probs_fused
        ood[:n_va] = sb_va_full.ood_distance
        dtr[:n_va] = sb_va_full.d_traffic
        qtr[:n_va] = sb_va_full.q_traffic
        q_tx[:n_va] = sb_va_full.q_text
        rules[:n_va] = sb_va_full.rules

    from trilens.pipeline.triage import text_disagreement

    d_tx, q_tx_adj = text_disagreement(q_tx, qtr, pi_str=th.pi_str, pi_win=th.pi_win)
    return {
        "y": y,
        "probs": probs,
        "ood": ood,
        "d_traffic": dtr,
        "d_text": d_tx,
        "q_text": q_tx,
        "q_text_adj": q_tx_adj,
        "q_traffic": qtr,
        "rules": rules,
    }


def run_matched_budget_and_cost_decomp(
    cfg: Config,
    *,
    scorer: Scorer | None = None,
    th: Thresholds | None = None,
    tr: WindowSet | None = None,
    va: WindowSet | None = None,
    te: WindowSet | None = None,
    ledger: Ledger | None = None,
    caps: tuple[float, ...] = DEFAULT_MATCHED_CAPS,
) -> tuple[dict[str, object], dict[str, object]]:
    """Run C2 matched-FPR operating curves & exact S1 cost decomposition on ``val`` -> ``report_test``."""
    scorer_obj = scorer or Scorer(cfg)
    th_obj = th or load_thresholds(cfg.pipeline.thresholds_file)
    ledger_obj = ledger or Ledger(cfg.paths.outputs / "ledger.json", cfg.ledger)
    tr_ws = tr or load_windows(cfg, ("train",), purpose="c2-matched-budget-train")
    va_ws = va or load_windows(cfg, ("val",), purpose="c2-matched-budget-val")
    te_ws = te or load_windows(cfg, ("report_test",), purpose="c2-matched-budget-report-test")
    names = classes(cfg)
    n_cls = len(names)
    host_cl = _host_clusters(te_ws)

    # 1. Score TriLens across train (for A6 OOD banks), val, and report_test
    sb_tr = score_window_set(scorer_obj, tr_ws, th_obj, cfg, use_tier1=False, short_circuit_tier1=False)
    sb_tr_notxt = score_window_set(
        scorer_obj, tr_ws, th_obj, cfg, use_text=False, use_tier1=False, short_circuit_tier1=False
    )
    sb_va = score_window_set(scorer_obj, va_ws, th_obj, cfg, short_circuit_tier1=False)
    sb_te_shipped = score_window_set(scorer_obj, te_ws, th_obj, cfg, short_circuit_tier1=True)
    sb_te = score_window_set(scorer_obj, te_ws, th_obj, cfg, short_circuit_tier1=False)

    # 2. Fit ledger-verified Raw & Calibrated HGB once
    hgb_m, hgb_cal, p_va_raw, p_va_cal = _fit_hgb_bundle(cfg, tr_ws, va_ws, ledger_obj, n_cls)
    x_te = bl.window_aggregates(te_ws)
    p_te_raw = bl.proba_full(hgb_m, x_te, n_cls)  # type: ignore[arg-type]
    p_te_cal = bl.calibrated_hgb_proba(hgb_m, x_te, n_cls, hgb_cal)  # type: ignore[arg-type]

    # 3. Compute all 5 A6 OOD score vectors on val and report_test (zero test peeking!)
    n_ev_va = np.array([len(e) for e in va_ws.events], dtype=np.int64)
    n_ev_te = np.array([len(e) for e in te_ws.events], dtype=np.int64)

    # A6b: Stage-1 kNN (shipped)
    if (
        scorer_obj.knn is not None
        and scorer_obj.knn.space == "stage1_concat"
        and sb_va.z_img is not None
        and sb_te.z_img is not None
    ):
        ood_s1_va = scorer_obj.knn.score(
            stage1_concat_embeddings(sb_va.z_conn, sb_va.z_img), n_events=n_ev_va
        ).astype(np.float64)
        ood_s1_te = scorer_obj.knn.score(
            stage1_concat_embeddings(sb_te.z_conn, sb_te.z_img), n_events=n_ev_te
        ).astype(np.float64)
    else:
        ood_s1_va = sb_va.ood_distance.astype(np.float64)
        ood_s1_te = sb_te.ood_distance.astype(np.float64)

    # A6a: Dual-Mode Fused kNN
    knn_fused = DeepKNN(k=cfg.ood.k, metric=cfg.ood.metric, space="fused").fit(
        np.concatenate([sb_tr.z_fused, sb_tr_notxt.z_fused], axis=0)
    )
    ood_zf_va = knn_fused.score(sb_va.z_fused).astype(np.float64)
    ood_zf_te = knn_fused.score(sb_te.z_fused).astype(np.float64)

    # A6c: Energy (on prior-adjusted logits!)
    fus_cal = (getattr(th_obj, "calibrators", None) or {}).get("fusion")
    fus_t = (
        float(fus_cal["temperature"])
        if isinstance(fus_cal, dict) and "temperature" in fus_cal
        else th_obj.temperature
    )
    ood_en_va = energy_score(prior_adjusted_logits(sb_va.logits_fused, fus_cal), fus_t).astype(np.float64)
    ood_en_te = energy_score(prior_adjusted_logits(sb_te.logits_fused, fus_cal), fus_t).astype(np.float64)

    # A6d: Maximum Softmax Probability (MSP) OOD score
    ood_msp_va = msp_score(sb_va.probs_fused).astype(np.float64)
    ood_msp_te = msp_score(sb_te.probs_fused).astype(np.float64)

    # A6e: Tied-Covariance Mahalanobis on z_fused
    maha = MahalanobisOOD(reg=1e-3).fit(sb_tr.z_fused, tr_ws.y)
    ood_mh_va = maha.score(sb_va.z_fused).astype(np.float64)
    ood_mh_te = maha.score(sb_te.z_fused).astype(np.float64)

    # LOFO pool for TriLens (full) if available, else val
    lofo_pool = _load_lofo_val_pool(cfg, va_ws, sb_va, th_obj)
    conn_cal = (getattr(th_obj, "calibrators", None) or {}).get("conn")
    conn_t = (
        float(conn_cal["temperature"])
        if isinstance(conn_cal, dict) and "temperature" in conn_cal
        else th_obj.temperature
    )
    conn_ood_te = energy_score(prior_adjusted_logits(sb_te.logits_conn, conn_cal), conn_t).astype(np.float64)

    # Build system specifications
    nv_va_q = np.full(len(va_ws), np.nan, dtype=np.float64)
    nv_te_q = np.full(len(te_ws), np.nan, dtype=np.float64)
    nv_va_r: list[list[str]] = [[] for _ in range(len(va_ws))]
    nv_te_r: list[list[str]] = [[] for _ in range(len(te_ws))]
    tau_tx_hi = float(getattr(th_obj, "tau_text_high", OFF))
    tau_tx_sp = str(getattr(th_obj, "tau_text_high_space", cfg.triage.tau_text_high_space))

    specs: list[dict[str, object]] = [
        {
            "key": "trilens_full",
            "label": "TriLens (full, LOFO-tuned)",
            "group": "core_system",
            "y_val": lofo_pool["y"] if lofo_pool is not None else va_ws.y,
            "p_val": lofo_pool["probs"] if lofo_pool is not None else sb_va.probs_fused,
            "ood_val": lofo_pool["ood"] if lofo_pool is not None else ood_s1_va,
            "q_text_val": lofo_pool["q_text"] if lofo_pool is not None else sb_va.q_text,
            "rules_val": lofo_pool["rules"] if lofo_pool is not None else sb_va.rules,
            "d_traffic_val": lofo_pool["d_traffic"] if lofo_pool is not None else sb_va.d_traffic,
            "d_text_val": lofo_pool["d_text"] if lofo_pool is not None else sb_va.d_text,
            "q_text_adj_val": lofo_pool["q_text_adj"] if lofo_pool is not None else sb_va.q_text_adj,
            "q_traffic_val": lofo_pool["q_traffic"] if lofo_pool is not None else sb_va.q_traffic,
            "delta_traffic": float(th_obj.delta_traffic),
            "delta_text": float(th_obj.delta_text),
            "tau_text_high": tau_tx_hi,
            "p_te": sb_te.probs_fused,
            "ood_te": ood_s1_te,
            "q_text_te": sb_te.q_text,
            "rules_te": sb_te.rules,
            "d_traffic_te": sb_te.d_traffic,
            "d_text_te": sb_te.d_text,
            "q_text_adj_te": sb_te.q_text_adj,
            "q_traffic_te": sb_te.q_traffic,
            "t1_te": sb_te_shipped.tier1_filtered,
        },
        {
            "key": "conn_only",
            "label": "Conn-only (Stage-1 Transformer)",
            "group": "core_system",
            "y_val": va_ws.y,
            "p_val": sb_va.probs_conn,
            "ood_val": None,
            "q_text_val": nv_va_q,
            "rules_val": nv_va_r,
            "d_traffic_val": None,
            "d_text_val": None,
            "q_text_adj_val": None,
            "q_traffic_val": None,
            "delta_traffic": OFF,
            "delta_text": OFF,
            "tau_text_high": OFF,
            "p_te": sb_te.probs_conn,
            "ood_te": conn_ood_te,
            "q_text_te": nv_te_q,
            "rules_te": nv_te_r,
            "d_traffic_te": None,
            "d_text_te": None,
            "q_text_adj_te": None,
            "q_traffic_te": None,
            "t1_te": None,
        },
        {
            "key": "raw_hgb_same_proc",
            "label": "Raw HGB (same-proc)",
            "group": "core_system",
            "y_val": va_ws.y,
            "p_val": p_va_raw,
            "ood_val": None,
            "q_text_val": nv_va_q,
            "rules_val": nv_va_r,
            "d_traffic_val": None,
            "d_text_val": None,
            "q_text_adj_val": None,
            "q_traffic_val": None,
            "delta_traffic": OFF,
            "delta_text": OFF,
            "tau_text_high": OFF,
            "p_te": p_te_raw,
            "ood_te": 1.0 - p_te_raw.max(axis=1),
            "q_text_te": nv_te_q,
            "rules_te": nv_te_r,
            "d_traffic_te": None,
            "d_text_te": None,
            "q_text_adj_te": None,
            "q_traffic_te": None,
            "t1_te": None,
        },
        {
            "key": "calibrated_hgb_same_proc",
            "label": "Calibrated HGB (same-proc)",
            "group": "core_system",
            "y_val": va_ws.y,
            "p_val": p_va_cal,
            "ood_val": None,
            "q_text_val": nv_va_q,
            "rules_val": nv_va_r,
            "d_traffic_val": None,
            "d_text_val": None,
            "q_text_adj_val": None,
            "q_traffic_val": None,
            "delta_traffic": OFF,
            "delta_text": OFF,
            "tau_text_high": OFF,
            "p_te": p_te_cal,
            "ood_te": 1.0 - p_te_cal.max(axis=1),
            "q_text_te": nv_te_q,
            "rules_te": nv_te_r,
            "d_traffic_te": None,
            "d_text_te": None,
            "q_text_adj_te": None,
            "q_traffic_te": None,
            "t1_te": None,
        },
    ]

    # All 5 A6 OOD detectors evaluated identically on val -> report_test
    for a6_key, a6_label, o_va, o_te in (
        ("a6_stage1_knn", "A6b: Stage-1 kNN (shipped)", ood_s1_va, ood_s1_te),
        ("a6_fused_knn", "A6a: Dual-Mode Fused kNN", ood_zf_va, ood_zf_te),
        ("a6_msp", "A6d: MSP (1 - max p)", ood_msp_va, ood_msp_te),
        ("a6_energy", "A6c: Energy (-T logsumexp)", ood_en_va, ood_en_te),
        ("a6_mahalanobis", "A6e: Mahalanobis (z_fused)", ood_mh_va, ood_mh_te),
    ):
        specs.append(
            {
                "key": a6_key,
                "label": a6_label,
                "group": "a6_ood_detector",
                "y_val": va_ws.y,
                "p_val": sb_va.probs_fused,
                "ood_val": o_va,
                "q_text_val": sb_va.q_text,
                "rules_val": sb_va.rules,
                "d_traffic_val": sb_va.d_traffic,
                "d_text_val": sb_va.d_text,
                "q_text_adj_val": sb_va.q_text_adj,
                "q_traffic_val": sb_va.q_traffic,
                "delta_traffic": float(th_obj.delta_traffic),
                "delta_text": float(th_obj.delta_text),
                "tau_text_high": tau_tx_hi,
                "p_te": sb_te.probs_fused,
                "ood_te": o_te,
                "q_text_te": sb_te.q_text,
                "rules_te": sb_te.rules,
                "d_traffic_te": sb_te.d_traffic,
                "d_text_te": sb_te.d_text,
                "q_text_adj_te": sb_te.q_text_adj,
                "q_traffic_te": sb_te.q_traffic,
                "t1_te": sb_te_shipped.tier1_filtered,
            }
        )

    rows: list[dict[str, object]] = []
    # Store verdicts & families keyed by (system_key, cap) for paired differences
    decisions_by_key_cap: dict[tuple[str, float], tuple[np.ndarray, np.ndarray]] = {}
    req_argmax_cfg = bool(cfg.triage.require_normal_argmax)

    for sp in specs:
        sys_key = str(sp["key"])
        sys_lbl = str(sp["label"])
        sys_grp = str(sp["group"])
        for cap in caps:
            tuned = _tune_on_val_for_cap(
                y_val=sp["y_val"],  # type: ignore[arg-type]
                probs_val=sp["p_val"],  # type: ignore[arg-type]
                scenario=cfg.cost_scenarios.S1,
                cap=float(cap),
                ood_val=sp["ood_val"],  # type: ignore[arg-type]
                q_text_val=sp["q_text_val"],  # type: ignore[arg-type]
                rules_val=sp["rules_val"],  # type: ignore[arg-type]
                d_traffic_val=sp["d_traffic_val"],  # type: ignore[arg-type]
                delta_traffic=float(sp["delta_traffic"]),  # type: ignore[arg-type]
                d_text_val=sp["d_text_val"],  # type: ignore[arg-type]
                delta_text=float(sp["delta_text"]),  # type: ignore[arg-type]
                q_text_adj_val=sp["q_text_adj_val"],  # type: ignore[arg-type]
                q_traffic_val=sp["q_traffic_val"],  # type: ignore[arg-type]
                tau_text_high=float(sp["tau_text_high"]),  # type: ignore[arg-type]
                tau_text_high_space=tau_tx_sp,
                require_normal_argmax=req_argmax_cfg,
                class_names=names,
            )
            use_dis = bool(tuned["used_disagreement"])
            lam_use = float(tuned["lambda_ood"])
            v_te, _, f_te = _decide_compat(
                sp["p_te"],  # type: ignore[arg-type]
                sp["q_text_te"] if use_dis else nv_te_q,  # type: ignore[arg-type]
                sp["rules_te"],  # type: ignore[arg-type]
                float(tuned["theta"]),
                float(tuned["tau_m"]),
                ood_distance=sp["ood_te"] if (sp["ood_val"] is not None and np.isfinite(lam_use)) else None,  # type: ignore[arg-type]
                lambda_ood=lam_use if sp["ood_val"] is not None else float("inf"),
                d_traffic=sp["d_traffic_te"] if use_dis else None,  # type: ignore[arg-type]
                delta_traffic=float(sp["delta_traffic"]) if use_dis else OFF,  # type: ignore[arg-type]
                d_text=sp["d_text_te"] if use_dis else None,  # type: ignore[arg-type]
                delta_text=float(sp["delta_text"]) if use_dis else OFF,  # type: ignore[arg-type]
                q_text_adj=sp["q_text_adj_te"] if use_dis else None,  # type: ignore[arg-type]
                q_traffic=sp["q_traffic_te"] if use_dis else None,  # type: ignore[arg-type]
                tau_text_high=float(sp["tau_text_high"]) if use_dis else OFF,  # type: ignore[arg-type]
                tau_text_high_space=tau_tx_sp,
                require_normal_argmax=req_argmax_cfg,
                tier1_filtered=sp["t1_te"],  # type: ignore[arg-type]
                class_names=names,
            )
            decisions_by_key_cap[(sys_key, float(cap))] = (v_te, f_te)
            row = _evaluate_operating_point(
                system=sys_lbl,
                system_group=sys_grp,
                cap=float(cap),
                op_kind="matched_cap" if tuned["attainable_on_val"] else "closest_attainable_argmax_floor",
                tuned=tuned,
                te=te_ws,
                probs_te=sp["p_te"],  # type: ignore[arg-type]
                verdict_te=v_te,
                family_te=f_te,
                ood_te=sp["ood_te"],  # type: ignore[arg-type]
                host_clusters=host_cl,
                cfg=cfg,
                n_cls=n_cls,
            )
            row["system_key"] = sys_key
            rows.append(row)

            # If a cap was unattainable solely due to require_normal_argmax=True, also record the
            # adjacent attainable point with require_normal_argmax=False (pure P(normal) >= theta threshold).
            if not bool(tuned["attainable_on_val"]) and req_argmax_cfg:
                tuned_adj = _tune_on_val_for_cap(
                    y_val=sp["y_val"],  # type: ignore[arg-type]
                    probs_val=sp["p_val"],  # type: ignore[arg-type]
                    scenario=cfg.cost_scenarios.S1,
                    cap=float(cap),
                    ood_val=sp["ood_val"],  # type: ignore[arg-type]
                    q_text_val=sp["q_text_val"],  # type: ignore[arg-type]
                    rules_val=sp["rules_val"],  # type: ignore[arg-type]
                    d_traffic_val=sp["d_traffic_val"],  # type: ignore[arg-type]
                    delta_traffic=float(sp["delta_traffic"]),  # type: ignore[arg-type]
                    d_text_val=sp["d_text_val"],  # type: ignore[arg-type]
                    delta_text=float(sp["delta_text"]),  # type: ignore[arg-type]
                    q_text_adj_val=sp["q_text_adj_val"],  # type: ignore[arg-type]
                    q_traffic_val=sp["q_traffic_val"],  # type: ignore[arg-type]
                    tau_text_high=float(sp["tau_text_high"]),  # type: ignore[arg-type]
                    tau_text_high_space=tau_tx_sp,
                    require_normal_argmax=False,
                    class_names=names,
                )
                use_dis_a = bool(tuned_adj["used_disagreement"])
                lam_a = float(tuned_adj["lambda_ood"])
                v_a, _, f_a = _decide_compat(
                    sp["p_te"],  # type: ignore[arg-type]
                    sp["q_text_te"] if use_dis_a else nv_te_q,  # type: ignore[arg-type]
                    sp["rules_te"],  # type: ignore[arg-type]
                    float(tuned_adj["theta"]),
                    float(tuned_adj["tau_m"]),
                    ood_distance=sp["ood_te"] if (sp["ood_val"] is not None and np.isfinite(lam_a)) else None,  # type: ignore[arg-type]
                    lambda_ood=lam_a if sp["ood_val"] is not None else float("inf"),
                    d_traffic=sp["d_traffic_te"] if use_dis_a else None,  # type: ignore[arg-type]
                    delta_traffic=float(sp["delta_traffic"]) if use_dis_a else OFF,  # type: ignore[arg-type]
                    d_text=sp["d_text_te"] if use_dis_a else None,  # type: ignore[arg-type]
                    delta_text=float(sp["delta_text"]) if use_dis_a else OFF,  # type: ignore[arg-type]
                    q_text_adj=sp["q_text_adj_te"] if use_dis_a else None,  # type: ignore[arg-type]
                    q_traffic=sp["q_traffic_te"] if use_dis_a else None,  # type: ignore[arg-type]
                    tau_text_high=float(sp["tau_text_high"]) if use_dis_a else OFF,  # type: ignore[arg-type]
                    tau_text_high_space=tau_tx_sp,
                    require_normal_argmax=False,
                    tier1_filtered=sp["t1_te"],  # type: ignore[arg-type]
                    class_names=names,
                )
                row_adj = _evaluate_operating_point(
                    system=sys_lbl,
                    system_group=sys_grp,
                    cap=float(cap),
                    op_kind="adjacent_attainable_relaxed_argmax",
                    tuned=tuned_adj,
                    te=te_ws,
                    probs_te=sp["p_te"],  # type: ignore[arg-type]
                    verdict_te=v_a,
                    family_te=f_a,
                    ood_te=sp["ood_te"],  # type: ignore[arg-type]
                    host_clusters=host_cl,
                    cfg=cfg,
                    n_cls=n_cls,
                )
                row_adj["system_key"] = sys_key
                decisions_by_key_cap[(f"{sys_key}_relaxed", float(cap))] = (v_a, f_a)
                rows.append(row_adj)

    # 3b. Literal Proposal Baseline: Raw HGB + max-probability threshold — unified EXACTLY with evaluate.py::_max_prob_rule!
    ben_va = va_ws.y == 0
    max_p_va = p_va_raw.max(axis=1)
    arg_va = p_va_raw.argmax(axis=1)
    max_p_te = p_te_raw.max(axis=1)
    arg_te = p_te_raw.argmax(axis=1)
    base_mp_va = ben_va & (arg_va != 0)
    floor_va = float((arg_va[ben_va] != 0).mean()) if ben_va.any() else 0.0
    for cap in caps:
        attainable_mp = floor_va <= float(cap) + 1e-12
        allowed_mp = int(np.floor(float(cap) * int(ben_va.sum()))) - int(base_mp_va.sum())
        tau_lit = float(_largest_threshold(max_p_va[ben_va & ~base_mp_va], allowed_mp))
        v_mp_va = np.where(
            max_p_va < tau_lit, "anomalous", np.where(arg_va == 0, "normal", "malicious")
        ).astype(object)
        f_mp_va = np.where(v_mp_va == "malicious", arg_va, NO_FAMILY).astype(np.int64)
        fpr_mp_va = float((v_mp_va[ben_va] != "normal").mean()) if ben_va.any() else 0.0
        cost_mp_va = cost_per_1000(cfg.cost_scenarios.S1, va_ws.y, v_mp_va, f_mp_va)

        v_mp_te = np.where(
            max_p_te < tau_lit, "anomalous", np.where(arg_te == 0, "normal", "malicious")
        ).astype(object)
        f_mp_te = np.where(v_mp_te == "malicious", arg_te, NO_FAMILY).astype(np.int64)
        decisions_by_key_cap[("raw_hgb_max_prob_literal", float(cap))] = (v_mp_te, f_mp_te)
        tuned_mp = {
            "attainable_on_val": attainable_mp,
            "min_attainable_val_fpr": floor_va,
            "achieved_val_fpr": fpr_mp_va,
            "val_cost_s1_per_1000": cost_mp_va,
            "theta": tau_lit,
            "tau_m": tau_lit,
            "lambda_ood": float("inf"),
            "used_disagreement": False,
            "require_normal_argmax": True,
        }
        row_mp = _evaluate_operating_point(
            system="Raw HGB + max-probability (proposal literal)",
            system_group="core_system",
            cap=float(cap),
            op_kind="matched_cap" if attainable_mp else "closest_attainable_argmax_floor",
            tuned=tuned_mp,
            te=te_ws,
            probs_te=p_te_raw,
            verdict_te=v_mp_te,
            family_te=f_mp_te,
            ood_te=1.0 - max_p_te,
            host_clusters=host_cl,
            cfg=cfg,
            n_cls=n_cls,
        )
        row_mp["system_key"] = "raw_hgb_max_prob_literal"
        rows.append(row_mp)

        # Distinct explicit label for the t=0 argmax-floor-only variant (never conflated with _max_prob_rule!)
        if not attainable_mp:
            v_t0_va = np.where(arg_va == 0, "normal", "malicious").astype(object)
            f_t0_va = np.where(v_t0_va == "malicious", arg_va, NO_FAMILY).astype(np.int64)
            v_t0_te = np.where(arg_te == 0, "normal", "malicious").astype(object)
            f_t0_te = np.where(v_t0_te == "malicious", arg_te, NO_FAMILY).astype(np.int64)
            tuned_t0 = {
                "attainable_on_val": False,
                "min_attainable_val_fpr": floor_va,
                "achieved_val_fpr": floor_va,
                "val_cost_s1_per_1000": cost_per_1000(cfg.cost_scenarios.S1, va_ws.y, v_t0_va, f_t0_va),
                "theta": 0.0,
                "tau_m": 0.0,
                "lambda_ood": float("inf"),
                "used_disagreement": False,
                "require_normal_argmax": True,
            }
            row_t0 = _evaluate_operating_point(
                system="Raw HGB + max-probability (t=0 argmax floor)",
                system_group="auxiliary_floor",
                cap=float(cap),
                op_kind="closest_attainable_argmax_floor",
                tuned=tuned_t0,
                te=te_ws,
                probs_te=p_te_raw,
                verdict_te=v_t0_te,
                family_te=f_t0_te,
                ood_te=1.0 - max_p_te,
                host_clusters=host_cl,
                cfg=cfg,
                n_cls=n_cls,
            )
            row_t0["system_key"] = "raw_hgb_max_prob_t0_floor"
            rows.append(row_t0)

    # 4. Paired differences (host-clustered 95% CIs) at each target cap
    y_te = te_ws.y
    ben_te = y_te == 0
    unk_te = y_te == UNKNOWN
    n_boot = int(cfg.evaluation.bootstrap_resamples)
    ci_lvl = float(cfg.evaluation.ci_level)

    paired_comparisons: list[dict[str, object]] = []
    pair_specs = [
        ("trilens_full", "conn_only"),
        ("trilens_full", "raw_hgb_same_proc"),
        ("trilens_full", "raw_hgb_same_proc_relaxed"),
        ("trilens_full", "raw_hgb_max_prob_literal"),
        ("trilens_full", "calibrated_hgb_same_proc"),
        ("a6_stage1_knn", "a6_fused_knn"),
        ("a6_stage1_knn", "a6_msp"),
        ("a6_stage1_knn", "a6_energy"),
        ("a6_stage1_knn", "a6_mahalanobis"),
    ]
    for cap in caps:
        for key_a, key_b in pair_specs:
            if (key_a, float(cap)) not in decisions_by_key_cap or (
                key_b,
                float(cap),
            ) not in decisions_by_key_cap:
                continue
            va_dec = decisions_by_key_cap[(key_a, float(cap))]
            vb_dec = decisions_by_key_cap[(key_b, float(cap))]
            v_a, f_a = va_dec
            v_b, f_b = vb_dec
            ca = window_costs_v2(cfg.cost_scenarios.S1, y_te, v_a, f_a)
            cb = window_costs_v2(cfg.cost_scenarios.S1, y_te, v_b, f_b)
            d_leak = paired_difference(
                _rate_fn(unk_te, v_a == "normal"),
                _rate_fn(unk_te, v_b == "normal"),
                host_cl,
                n_boot,
                cfg.seed,
                ci_lvl,
            )
            d_fpr = paired_difference(
                _rate_fn(ben_te, v_a != "normal"),
                _rate_fn(ben_te, v_b != "normal"),
                host_cl,
                n_boot,
                cfg.seed,
                ci_lvl,
            )
            d_s1 = paired_difference(_cost_fn(ca), _cost_fn(cb), host_cl, n_boot, cfg.seed, ci_lvl)
            paired_comparisons.append(
                {
                    "target_val_fpr_cap": float(cap),
                    "pair": f"{key_a}_minus_{key_b}",
                    "system_a": key_a,
                    "system_b": key_b,
                    "leakage_diff": {
                        "value": round(float(d_leak[0]), 6),
                        "ci_low": round(float(d_leak[1]), 6),
                        "ci_high": round(float(d_leak[2]), 6),
                    },
                    "benign_fpr_diff": {
                        "value": round(float(d_fpr[0]), 6),
                        "ci_low": round(float(d_fpr[1]), 6),
                        "ci_high": round(float(d_fpr[2]), 6),
                    },
                    "cost_s1_diff": {
                        "value": round(float(d_s1[0]), 2),
                        "ci_low": round(float(d_s1[1]), 2),
                        "ci_high": round(float(d_s1[2]), 2),
                    },
                }
            )

    # 5. Shipped feasibility summary (budget <= 2.0% benign FPR) & exact S1 Cost Decomposition
    d_conn_ship, _, _ = _open_world_with_thresholds(cfg, sb_va.probs_conn, va_ws.y, sb_te.probs_conn)
    d_hgb_ship, _, _ = _open_world_with_thresholds(cfg, p_va_raw, va_ws.y, p_te_raw)
    d_chgb_ship, _, _ = _open_world_with_thresholds(cfg, p_va_cal, va_ws.y, p_te_cal)
    always_anom = (
        np.full(len(te_ws), "anomalous", dtype=object),
        np.full(len(te_ws), NO_FAMILY, dtype=np.int64),
    )

    shipped_feas: list[dict[str, object]] = []
    for lbl, v_s, f_s in (
        ("TriLens (shipped)", sb_te_shipped.verdict, sb_te_shipped.family),
        ("Conn-only (shipped same-proc)", d_conn_ship[0], d_conn_ship[-1]),
        ("Raw HGB (same-proc)", d_hgb_ship[0], d_hgb_ship[-1]),
        ("Calibrated HGB (same-proc)", d_chgb_ship[0], d_chgb_ship[-1]),
        ("Always-Anomalous (naive)", always_anom[0], always_anom[1]),
    ):
        fpr_v = float((v_s[ben_te] != "normal").mean())
        leak_v = float((v_s[unk_te] == "normal").mean())
        s1_v = float(window_costs_v2(cfg.cost_scenarios.S1, y_te, v_s, f_s).mean() * 1000.0)
        shipped_feas.append(
            {
                "system": lbl,
                "benign_false_escalation": round(fpr_v, 6),
                "feasible_at_2pct_budget": bool(
                    fpr_v <= float(cfg.pipeline.benign_false_escalation_budget) + 1e-12
                ),
                "unknown_to_normal_leakage": round(leak_v, 6),
                "cost_s1_per_1000": round(s1_v, 2),
                "escalations_per_1000": round(float((v_s != "normal").mean() * 1000.0), 1),
            }
        )

    def _scenario_block(sc_name: str) -> dict[str, object]:
        sc_obj = cfg.cost_scenarios.get(sc_name)
        return {
            "cost_scenario": sc_name,
            "scenario_weights": {
                "missed_attack": float(sc_obj.missed_attack),
                "attack_to_anomalous": float(sc_obj.attack_to_anomalous),
                "benign_to_anomalous": float(sc_obj.benign_to_anomalous),
                "benign_to_malicious": float(sc_obj.benign_to_malicious),
                "wrong_family_attack": float(sc_obj.wrong_family_attack),
            },
            "trilens_shipped": compute_cost_decomposition(
                cfg,
                te_ws,
                sb_te_shipped.verdict,
                sb_te_shipped.family,
                scenario_name=sc_name,
                reason=sb_te_shipped.reason,
                system_name="TriLens (shipped)",
            ),
            "comparators": {
                "conn_only": compute_cost_decomposition(
                    cfg,
                    te_ws,
                    d_conn_ship[0],
                    d_conn_ship[-1],
                    scenario_name=sc_name,
                    system_name="Conn-only (shipped same-proc)",
                ),
                "raw_hgb_same_proc": compute_cost_decomposition(
                    cfg,
                    te_ws,
                    d_hgb_ship[0],
                    d_hgb_ship[-1],
                    scenario_name=sc_name,
                    system_name="Raw HGB (same-proc)",
                ),
                "calibrated_hgb_same_proc": compute_cost_decomposition(
                    cfg,
                    te_ws,
                    d_chgb_ship[0],
                    d_chgb_ship[-1],
                    scenario_name=sc_name,
                    system_name="Calibrated HGB (same-proc)",
                ),
            },
        }

    by_scenario = {sc_n: _scenario_block(sc_n) for sc_n in ("S0", "S1", "S2")}
    s1_blk = by_scenario["S1"]
    cost_decomp_payload = stamp(
        cfg,
        tier="B_reused_dev",
        split="report_test",
        cost_scenario="S1",
        scenario_weights=s1_blk["scenario_weights"],
        trilens_shipped=s1_blk["trilens_shipped"],
        comparators=s1_blk["comparators"],
        by_scenario=by_scenario,
        note=(
            "Exact additive decomposition of S0, S1 (primary), and S2 expected cost on report_test (Tier B reused dev). "
            "Verifies the share of expected cost driven by missed attacks, missed unknown families, and sparse 1-2 event "
            "unknown windows across all three scenarios (exact_additive_check_diff == 0.0)."
        ),
    )

    matched_payload = stamp(
        cfg,
        tier="B_reused_dev",
        split="report_test",
        tuning_pool="lofo_val_pool_seed101_for_trilens_and_val_for_comparators",
        operating_point_reconciliation={
            "matched_workload_trilens_2pct": "LOFO validation pool (332 unknowns across 6 families, Stage-1 kNN + Tier-1 on test)",
            "fair_fusion_trilens_2pct": "Strict val-only tuning (113 injection unknowns, Stage-1 kNN, identical Tier-0 rules, no Tier-1 asymmetry)",
            "risk_coverage_trilens_2pct": "Strict val-only sweep holding tau_m=0.95 fixed from configs/thresholds.json",
            "conn_only_ood_note": "Conn-only here uses ood_val=None (matching shipped metrics.json); see fair_fusion_and_switch.json for Conn-only + 256-d Deep kNN under identical val tuning.",
        },
        ci_clustering="host (orig_h)",
        n_test_hosts=int(len(np.unique(host_cl))),
        target_val_fpr_caps=[float(c) for c in caps],
        shipped_feasibility_summary=shipped_feas,
        rows=rows,
        paired_differences_host_clustered=paired_comparisons,
    )

    out_dir = cfg.paths.outputs / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "matched_workload.json", matched_payload)
    write_json(out_dir / "cost_decomposition.json", cost_decomp_payload)

    csv_path = out_dir / "matched_workload.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=MATCHED_CSV_COLUMNS, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow(r)

    tri_decomp = cost_decomp_payload["trilens_shipped"]
    logger.bind(
        rows=len(rows),
        s1_cost=tri_decomp["cost_s1_per_1000"],  # type: ignore[index]
        sparse_unk_share=tri_decomp["components"]["sparse_1_2_event_unknown_missed"]["share_of_total_s1"],  # type: ignore[index]
    ).info("C2 matched-FPR workload and S1 cost decomposition written")
    return matched_payload, cost_decomp_payload
