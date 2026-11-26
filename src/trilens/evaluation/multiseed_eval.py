"""Multi-seed full-pipeline evaluation (C4), full-system 0%-host-overlap CV (H2), and 0-retrain 5-seed ensemble (M5).

Runs ALL 5 existing trained seeds (7, 19, 42, 73, 101) through the entire TriLens pipeline (with per-seed
calibration and thresholds re-tuned strictly on ``val``/LOFO, NEVER on ``sealed_test``):
1. ``val`` (Tier C validation) and ``report_test`` (Tier B reused dev): mean +/- SD and min-max alongside
   released seed 101.
2. 5-fold LOFO across both saved full-LOFO seeds ``[7, 101]`` (replacing single-seed ``std=0``) and 5-seed
   Stage-2/kNN LOFO + 5-seed HGB LOFO reference.
3. ``M5`` 0-retrain 5-seed ensemble (averaged calibrated logits + averaged val-benign z-scored Stage-1 kNN
   distances across all 5 seeds) on ``val``, LOFO, and ``report_test`` (NO sealed read!).
4. ``H2`` 3-fold strictly 0%-host-overlap CV inside ``train + val`` running the FULL TriLens pipeline
   (fold ConnTransformer + fold TrafficImageCNN + external frozen MiniLM + fold DecoupledFusionModule +
   fold Stage-1 Deep kNN + fold calibration + fold thresholds re-chosen inside each fold) across seeds,
   alongside Conn-only, Calibrated HGB, and Raw HGB.
"""

from __future__ import annotations

import concurrent.futures
import csv
import json
import math
from pathlib import Path

import numpy as np
import torch
from loguru import logger
from sklearn.metrics import f1_score, roc_auc_score

from trilens.data.dataset import UNKNOWN, WindowSet, classes, load_windows
from trilens.data.ledger import Ledger
from trilens.evaluation import baselines as bl
from trilens.evaluation.calibration import (
    CalibrationFit,
    apply_calibration,
    ece_table,
    fit_validated_calibrator,
    nll_score,
    recover_unshifted_logits,
    softmax,
)
from trilens.evaluation.costs import NO_FAMILY, cost_per_1000
from trilens.evaluation.host_disjoint import (
    MULTI_HOST_FAMILIES,
    _assign_host_folds,
    _concat_ws,
    _slice_ws,
    _train_fold_conn,
)
from trilens.evaluation.lofo import host_hour_clusters, lofo_fold_views, run_hgb_lofo_benchmark
from trilens.evaluation.matched_budget import _decide_compat, _tune_on_val_for_cap
from trilens.evaluation.metrics import (
    benign_false_escalation,
    known_macro_f1,
    ood_auroc,
    unknown_to_normal_leakage,
)
from trilens.evaluation.refit_ablations import (
    _extract_text_bundle,
    _infer_subset_fusion,
    _rule_hits_for_ws,
    _train_subset_fusion_head,
    resolve_seed_checkpoints,
)
from trilens.models.conn import ConnTransformer
from trilens.models.fusion import DecoupledFusionModule
from trilens.models.image import TrafficImageCNN
from trilens.models.ood import DeepKNN, stage1_concat_embeddings
from trilens.models.tier1 import (
    Tier1MLP,
    detect_outbound_upload_nodns,
    extract_tier1_features,
    tier1_should_escalate,
)
from trilens.models.train import logit_adjusted_ce, predict_conn, predict_image
from trilens.pipeline.rules import load_rules
from trilens.pipeline.triage import (
    OFF,
    load_thresholds,
    optimize_thresholds_lofo,
    text_disagreement,
    traffic_disagreement,
)
from trilens.utils.config import Config, load_config
from trilens.utils.provenance import stamp, write_json
from trilens.utils.seed import make_repeatable

MULTISEED_CSV_COLUMNS: list[str] = [
    "tier",
    "regime",
    "system",
    "seed_label",
    "known_macro_f1",
    "unknown_to_normal_leakage",
    "benign_false_escalation",
    "heldout_service_false_escalation",
    "unknown_named_as_known_family",
    "known_attack_missed",
    "ood_auroc_heldout",
    "attack_vs_benign_auroc",
    "ood_knn_auroc",
    "cost_s1_per_1000",
    "cost_s0_per_1000",
    "escalations_per_1000",
    "ece_equal_width",
    "nll",
    "brier_score",
]


def multiclass_brier_score(probs: np.ndarray, y: np.ndarray) -> float:
    """Multiclass Brier score ``mean_i sum_k (p_{ik} - 1[y_i == k])^2`` over integer labels ``y``."""
    y_arr = np.asarray(y, dtype=np.int64)
    if y_arr.size == 0:
        return float("nan")
    p = np.asarray(probs, dtype=np.float64)
    one_hot = np.zeros_like(p)
    one_hot[np.arange(len(y_arr)), y_arr] = 1.0
    return float(np.mean(np.sum((p - one_hot) ** 2, axis=1)))


def _calibrated_logits(logits: np.ndarray, fit: CalibrationFit) -> np.ndarray:
    """Compute prior-recovered and Bias+Temperature scaled logits ``z_adj / T + b``."""
    z_adj = recover_unshifted_logits(
        logits,
        log_prior=fit.log_prior,
        tau_la=fit.tau_la,
        class_weights=fit.class_weights,
    )
    return z_adj / float(fit.temperature) + np.asarray(fit.bias, dtype=np.float64)[None, :]


def _summarize_spread(
    records: list[dict[str, object]], metric_keys: tuple[str, ...]
) -> dict[str, dict[str, float | None]]:
    out: dict[str, dict[str, float | None]] = {}
    for k in metric_keys:
        vals = [
            float(r[k]) for r in records if isinstance(r.get(k), (int, float)) and np.isfinite(float(r[k]))
        ]
        if not vals:
            out[k] = {"mean": None, "std": None, "min": None, "max": None}
            continue
        dec = 2 if "cost" in k or "escalations" in k else 6
        out[k] = {
            "mean": round(float(np.mean(vals)), dec),
            "std": round(float(np.std(vals, ddof=0)), dec),
            "min": round(float(np.min(vals)), dec),
            "max": round(float(np.max(vals)), dec),
        }
    return out


def _eval_split_metrics(
    cfg: Config,
    ws: WindowSet,
    probs: np.ndarray,
    verdict: np.ndarray,
    family: np.ndarray,
    ood_score: np.ndarray,
    n_cls: int,
) -> dict[str, float | None]:
    y = ws.y
    ben = y == 0
    unk = y == UNKNOWN
    known = y != UNKNOWN
    known_atk = y > 0
    groups = (
        ws.meta["group"].to_numpy().astype(str)
        if "group" in ws.meta.columns
        else np.full(len(y), "", dtype=str)
    )
    http_m = groups == f"normal:{cfg.data.heldout_service}"

    ece_w = float("nan")
    nll_v = float("nan")
    brier_v = float("nan")
    if known.any():
        pk, yk = probs[known], y[known]
        ece_w, _ = ece_table(pk.max(1), pk.argmax(1) == yk, cfg.evaluation.ece_bins, "width")
        nll_v = nll_score(pk, yk)
        brier_v = multiclass_brier_score(pk, yk)

    ood_v = (
        float(ood_auroc(y, ood_score))
        if (unk.any() and known.any() and np.isfinite(ood_score).all())
        else float("nan")
    )
    atk_any = y != 0
    atk_vs_ben_v = (
        float(roc_auc_score(atk_any.astype(int), 1.0 - probs[:, 0]))
        if (atk_any.any() and ben.any())
        else float("nan")
    )
    return {
        "known_macro_f1": round(float(known_macro_f1(y, probs, n_cls)), 6),
        "unknown_to_normal_leakage": round(float(unknown_to_normal_leakage(y, verdict)), 6)
        if unk.any()
        else None,
        "benign_false_escalation": round(float(benign_false_escalation(y, verdict)), 6)
        if ben.any()
        else None,
        "heldout_service_false_escalation": round(float((verdict[http_m] != "normal").mean()), 6)
        if http_m.any()
        else None,
        "unknown_named_as_known_family": round(float((verdict[unk] == "malicious").mean()), 6)
        if unk.any()
        else None,
        "known_attack_missed": round(float((verdict[known_atk] == "normal").mean()), 6)
        if known_atk.any()
        else None,
        "ood_auroc_heldout": round(ood_v, 6) if np.isfinite(ood_v) else None,
        "attack_vs_benign_auroc": round(atk_vs_ben_v, 6) if np.isfinite(atk_vs_ben_v) else None,
        "ood_knn_auroc": round(ood_v, 6) if np.isfinite(ood_v) else None,
        "cost_s1_per_1000": round(float(cost_per_1000(cfg.cost_scenarios.S1, y, verdict, family)), 2),
        "cost_s0_per_1000": round(float(cost_per_1000(cfg.cost_scenarios.S0, y, verdict, family)), 2),
        "escalations_per_1000": round(float((verdict != "normal").mean() * 1000.0), 1),
        "ece_equal_width": round(float(ece_w), 6) if np.isfinite(ece_w) else None,
        "nll": round(float(nll_v), 6) if np.isfinite(nll_v) else None,
        "brier_score": round(float(brier_v), 6) if np.isfinite(brier_v) else None,
    }


def _train_fold_image(
    cfg: Config,
    tr_fold: WindowSet,
    n_classes: int,
    *,
    epochs: int = 8,
    seed: int = 7,
) -> tuple[TrafficImageCNN, np.ndarray]:
    """Train a clean fold TrafficImageCNN on strictly ledger-registered host-disjoint training windows."""
    ic = cfg.traffic_image
    make_repeatable(seed, cfg.threads)
    assert tr_fold.rasters is not None and tr_fold.series is not None
    model = TrafficImageCNN(n_classes=n_classes, d_model=ic.d_embed, dropout=ic.dropout)
    counts = np.bincount(tr_fold.y, minlength=n_classes).astype(np.float64)
    priors = np.maximum(counts, 1.0) / max(float(counts.sum()), 1.0)
    log_prior_np = np.log(priors)
    log_prior_t = torch.tensor(log_prior_np, dtype=torch.float32)

    opt = torch.optim.AdamW(model.parameters(), lr=ic.lr, weight_decay=ic.weight_decay)
    bs = int(ic.batch_size)
    steps_per_ep = max(1, math.ceil(len(tr_fold) / bs))
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=ic.lr, total_steps=max(epochs * steps_per_ep, 1), pct_start=0.15, anneal_strategy="cos"
    )
    rng = np.random.default_rng(seed + 17)
    r_tr, s_tr = tr_fold.rasters, tr_fold.series
    for _ in range(epochs):
        model.train()
        perm = rng.permutation(len(tr_fold))
        for i in range(0, len(perm), bs):
            idx = perm[i : i + bs]
            lg = model(torch.from_numpy(r_tr[idx]), torch.from_numpy(s_tr[idx]))
            loss = logit_adjusted_ce(lg, torch.from_numpy(tr_fold.y[idx]), log_prior_t, ic.tau_la, None)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), ic.grad_clip)
            opt.step()
            sched.step()
    model.eval()
    return model, log_prior_np


def _summarize_hd_full(
    cfg: Config,
    y_true: np.ndarray,
    probs: np.ndarray,
    verdict: np.ndarray,
    family: np.ndarray,
    ood_score: np.ndarray | None,
    groups: np.ndarray,
    names: list[str],
    families: tuple[str, ...] = MULTI_HOST_FAMILIES,
) -> dict[str, object]:
    """Summarize full-pipeline host-disjoint performance over multi-host families + normal."""
    target_groups = {"normal", *(f"attack:{f}" for f in families)}
    sel = np.array([str(g) in target_groups for g in groups], dtype=bool)
    y_s, p_s, v_s, f_s, g_s = y_true[sel], probs[sel], verdict[sel], family[sel], groups[sel]
    pred_s = p_s.argmax(axis=1)
    ben, atk = (y_s == 0), (y_s > 0)
    q_atk = 1.0 - p_s[:, 0]
    target_labels = [0, *[names.index(f) for f in families if f in names]]
    macro_f1 = (
        float(f1_score(y_s, pred_s, average="macro", labels=target_labels, zero_division=0))
        if len(y_s)
        else 0.0
    )
    esc = v_s != "normal"
    ben_fpr = float(esc[ben].mean()) if ben.any() else 0.0
    atk_rec = float(esc[atk].mean()) if atk.any() else 0.0
    auroc = float(roc_auc_score(atk.astype(int), q_atk)) if (atk.any() and ben.any()) else float("nan")
    ood_auc = (
        float(roc_auc_score(atk.astype(int), ood_score[sel]))
        if (ood_score is not None and atk.any() and ben.any() and np.isfinite(ood_score[sel]).all())
        else float("nan")
    )
    c_s1 = float(cost_per_1000(cfg.cost_scenarios.S1, y_s, v_s, f_s))

    per_fam: dict[str, dict[str, object]] = {}
    for fam in families:
        if fam not in names:
            continue
        cls_id = names.index(fam)
        m = g_s == f"attack:{fam}"
        if not m.any():
            continue
        per_fam[fam] = {
            "windows": int(m.sum()),
            "pipeline_detection_recall": round(float(esc[m].mean()), 4),
            "argmax_attack_recall": round(float((pred_s[m] != 0).mean()), 4),
            "exact_family_recall": round(float((pred_s[m] == cls_id).mean()), 4),
        }

    return {
        "windows_evaluated": int(sel.sum()),
        "benign_windows": int(ben.sum()),
        "attack_windows": int(atk.sum()),
        "multi_host_macro_f1": round(macro_f1, 6),
        "pipeline_attack_recall": round(atk_rec, 6),
        "pipeline_attack_leakage": round(1.0 - atk_rec, 6),
        "pipeline_benign_fpr": round(ben_fpr, 6),
        "argmax_benign_fpr": round(float((pred_s[ben] != 0).mean()), 6) if ben.any() else 0.0,
        "attack_vs_benign_auroc": round(auroc, 6) if np.isfinite(auroc) else None,
        "ood_auroc_attack_vs_benign": round(ood_auc, 6) if np.isfinite(ood_auc) else None,
        "cost_s1_per_1000": round(c_s1, 2),
        "per_family": per_fam,
    }


def _run_h2_single_seed_worker(args: tuple[int, int, int, int, int, int, int]) -> dict[str, object]:
    """Worker running 3-fold strictly 0%-host-overlap FULL TriLens CV for one seed (multiprocess-safe)."""
    seed, text_seed, n_folds, conn_ep, img_ep, fus_ep, worker_threads = args
    cfg = load_config()
    cfg = cfg.model_copy(update={"threads": worker_threads})
    make_repeatable(seed, worker_threads)

    tr_ws = load_windows(cfg, ("train",), purpose=f"h2-hd-train-s{seed}")
    va_ws = load_windows(cfg, ("val",), purpose=f"h2-hd-val-s{seed}")
    led = Ledger(cfg.paths.outputs / "ledger.json", cfg.ledger)
    names = classes(cfg)
    n_cls = len(names)
    rules_cfg = load_rules()

    pool = _concat_ws(tr_ws, va_ws)
    is_train_pool = np.concatenate(
        [np.ones(len(tr_ws), dtype=bool), np.zeros(len(va_ws), dtype=bool)], axis=0
    )
    pool_hosts = pool.meta["orig_h"].to_numpy()
    pool_groups = pool.meta["group"].to_numpy()
    pool_x = bl.window_aggregates(pool)
    pool_clusters = host_hour_clusters(pool.meta, cfg.data.window_seconds)
    pool_rules = _rule_hits_for_ws(rules_cfg, pool)
    pool_nev = np.array([len(e) for e in pool.events], dtype=np.int64)

    # External frozen MiniLM text embeddings (trained strictly on strings.parquet -> 0 TON_IoT host overlap!)
    ckpts = resolve_seed_checkpoints(cfg)
    tb = _extract_text_bundle(cfg, ckpts["text"][text_seed], rules_cfg, {"pool": pool})
    zt_pool = tb["splits"]["pool"]["z"]  # type: ignore[index]
    ht_pool = tb["splits"]["pool"]["has"]  # type: ignore[index]
    qt_pool = tb["splits"]["pool"]["q"]  # type: ignore[index]
    pi_str = float(tb["pi_str"])

    host_to_fold = _assign_host_folds(pool.meta, MULTI_HOST_FAMILIES, n_folds=n_folds)
    host_fold_arr = np.array([host_to_fold[str(h)] for h in pool_hosts], dtype=np.int64)

    n_p = len(pool)
    oof_tri_p = np.zeros((n_p, n_cls), dtype=np.float64)
    oof_tri_v = np.full(n_p, "normal", dtype=object)
    oof_tri_f = np.full(n_p, NO_FAMILY, dtype=np.int64)
    oof_tri_ood = np.zeros(n_p, dtype=np.float64)

    oof_conn_p = np.zeros((n_p, n_cls), dtype=np.float64)
    oof_conn_v = np.full(n_p, "normal", dtype=object)
    oof_conn_f = np.full(n_p, NO_FAMILY, dtype=np.int64)

    oof_chgb_p = np.zeros((n_p, n_cls), dtype=np.float64)
    oof_chgb_v = np.full(n_p, "normal", dtype=object)
    oof_chgb_f = np.full(n_p, NO_FAMILY, dtype=np.int64)

    oof_rhgb_p = np.zeros((n_p, n_cls), dtype=np.float64)
    oof_rhgb_v = np.full(n_p, "normal", dtype=object)
    oof_rhgb_f = np.full(n_p, NO_FAMILY, dtype=np.int64)

    budget = float(cfg.pipeline.benign_false_escalation_budget)
    req_argmax = bool(cfg.triage.require_normal_argmax)

    for f_idx in range(n_folds):
        eval_mask = host_fold_arr == f_idx
        train_mask = is_train_pool & (~eval_mask) & (pool.y != UNKNOWN)
        cal_mask = (~is_train_pool) & (~eval_mask) & (pool.y != UNKNOWN)
        if int(cal_mask.sum()) < 50:
            cal_mask = train_mask
        cal_all_mask = (~is_train_pool) & (~eval_mask)  # includes val(injection) from non-held-out hosts!
        if int((cal_all_mask & (pool.y == 0)).sum()) < 50:
            cal_all_mask = cal_mask

        tr_hosts = set(pool_hosts[train_mask].tolist())
        ev_hosts = set(pool_hosts[eval_mask].tolist())
        cal_hosts = set(pool_hosts[cal_all_mask].tolist())
        if (tr_hosts & ev_hosts) or (cal_hosts & ev_hosts):
            raise RuntimeError(f"H2 host-disjoint fold {f_idx} violated zero-overlap invariant")

        tr_idx = np.flatnonzero(train_mask)
        cal_idx = np.flatnonzero(cal_all_mask)
        ev_idx = np.flatnonzero(eval_mask)
        tr_ids = [pool.meta["window_id"][int(i)] for i in tr_idx]
        led.require("windows", tr_ids)

        tr_ws_f = _slice_ws(pool, tr_idx)
        cal_ws_f = _slice_ws(pool, cal_idx)
        ev_ws_f = _slice_ws(pool, ev_idx)
        cal_known = cal_ws_f.y != UNKNOWN

        # 1. Raw & Calibrated HGB (thresholds strictly from cal_ws_f!)
        hgb_f = bl.fit_hgb(pool_x[tr_idx], pool.y[tr_idx], seed + f_idx, ledger=led, ids=tr_ids)
        cal_hgb_f = bl.calibrate_hgb(
            hgb_f,
            pool_x[cal_idx],
            pool.y[cal_idx],
            pool.y[tr_idx],
            n_cls,
            clusters_va=pool_clusters[cal_idx],
            l2_bias=cfg.calibration.l2_bias,
            cv_folds=cfg.calibration.cv_folds,
            ece_bins=cfg.calibration.ece_bins,
            max_ece_regression=cfg.calibration.max_ece_regression,
        )
        p_rhgb_cal = bl.proba_full(hgb_f, pool_x[cal_idx], n_cls)
        p_rhgb_ev = bl.proba_full(hgb_f, pool_x[ev_idx], n_cls)
        p_chgb_cal = bl.calibrated_hgb_proba(hgb_f, pool_x[cal_idx], n_cls, cal_hgb_f)
        p_chgb_ev = bl.calibrated_hgb_proba(hgb_f, pool_x[ev_idx], n_cls, cal_hgb_f)

        t_rhgb = _tune_on_val_for_cap(
            y_val=cal_ws_f.y,
            probs_val=p_rhgb_cal,
            scenario=cfg.cost_scenarios.S1,
            cap=budget,
            require_normal_argmax=req_argmax,
            class_names=names,
        )
        v_rh, _, f_rh = _decide_compat(
            p_rhgb_ev,
            np.full(len(ev_idx), np.nan),
            [[] for _ in range(len(ev_idx))],
            float(t_rhgb["theta"]),
            float(t_rhgb["tau_m"]),
            require_normal_argmax=req_argmax,
            class_names=names,
        )
        oof_rhgb_p[ev_idx], oof_rhgb_v[ev_idx], oof_rhgb_f[ev_idx] = p_rhgb_ev, v_rh, f_rh

        t_chgb = _tune_on_val_for_cap(
            y_val=cal_ws_f.y,
            probs_val=p_chgb_cal,
            scenario=cfg.cost_scenarios.S1,
            cap=budget,
            require_normal_argmax=req_argmax,
            class_names=names,
        )
        v_ch, _, f_ch = _decide_compat(
            p_chgb_ev,
            np.full(len(ev_idx), np.nan),
            [[] for _ in range(len(ev_idx))],
            float(t_chgb["theta"]),
            float(t_chgb["tau_m"]),
            require_normal_argmax=req_argmax,
            class_names=names,
        )
        oof_chgb_p[ev_idx], oof_chgb_v[ev_idx], oof_chgb_f[ev_idx] = p_chgb_ev, v_ch, f_ch

        # 2. Fold ConnTransformer + Fold TrafficImageCNN + Fold DecoupledFusion + Fold Stage-1 kNN
        conn_f, lp_c = _train_fold_conn(cfg, tr_ws_f, n_cls, epochs=conn_ep, seed=seed + 10 * f_idx)
        img_f, lp_i = _train_fold_image(cfg, tr_ws_f, n_cls, epochs=img_ep, seed=seed + 10 * f_idx)

        _, zc_tr = predict_conn(conn_f, tr_ws_f, return_both=True)
        lc_cal, zc_cal = predict_conn(conn_f, cal_ws_f, return_both=True)
        lc_ev, zc_ev = predict_conn(conn_f, ev_ws_f, return_both=True)

        assert tr_ws_f.rasters is not None and tr_ws_f.series is not None
        assert cal_ws_f.rasters is not None and cal_ws_f.series is not None
        assert ev_ws_f.rasters is not None and ev_ws_f.series is not None
        _, zi_tr = predict_image(img_f, tr_ws_f.rasters, tr_ws_f.series, return_both=True)
        li_cal, zi_cal = predict_image(img_f, cal_ws_f.rasters, cal_ws_f.series, return_both=True)
        li_ev, zi_ev = predict_image(img_f, ev_ws_f.rasters, ev_ws_f.series, return_both=True)

        cal_c = fit_validated_calibrator(
            lc_cal[cal_known],
            cal_ws_f.y[cal_known],
            clusters=pool_clusters[cal_idx][cal_known],
            log_prior=lp_c,
            tau_la=float(cfg.scratch.tau_la),
            l2_bias=cfg.calibration.l2_bias,
            cv_folds=cfg.calibration.cv_folds,
            ece_bins=cfg.calibration.ece_bins,
            max_ece_regression=cfg.calibration.max_ece_regression,
        )
        cal_i = fit_validated_calibrator(
            li_cal[cal_known],
            cal_ws_f.y[cal_known],
            clusters=pool_clusters[cal_idx][cal_known],
            log_prior=lp_i,
            tau_la=float(cfg.traffic_image.tau_la),
            l2_bias=cfg.calibration.l2_bias,
            cv_folds=cfg.calibration.cv_folds,
            ece_bins=cfg.calibration.ece_bins,
            max_ece_regression=cfg.calibration.max_ece_regression,
        )
        pc_cal, pc_ev = apply_calibration(lc_cal, cal_c), apply_calibration(lc_ev, cal_c)
        pi_cal, pi_ev = apply_calibration(li_cal, cal_i), apply_calibration(li_ev, cal_i)

        # Conn-only fold evaluation (thresholds tuned strictly on cal_ws_f)
        t_conn = _tune_on_val_for_cap(
            y_val=cal_ws_f.y,
            probs_val=pc_cal,
            scenario=cfg.cost_scenarios.S1,
            cap=budget,
            require_normal_argmax=req_argmax,
            class_names=names,
        )
        v_co, _, f_co = _decide_compat(
            pc_ev,
            np.full(len(ev_idx), np.nan),
            [[] for _ in range(len(ev_idx))],
            float(t_conn["theta"]),
            float(t_conn["tau_m"]),
            require_normal_argmax=req_argmax,
            class_names=names,
        )
        oof_conn_p[ev_idx], oof_conn_v[ev_idx], oof_conn_f[ev_idx] = pc_ev, v_co, f_co

        # Fold DecoupledFusionModule (Conn + External MiniLM + Image)
        fus_f, _, lp_f = _train_subset_fusion_head(
            cfg,
            subset="C+T+I",
            seed=seed + 10 * f_idx,
            n_cls=n_cls,
            zc_tr=zc_tr,
            zt_tr=zt_pool[tr_idx],
            zi_tr=zi_tr,
            ht_tr=ht_pool[tr_idx],
            y_tr=tr_ws_f.y,
            zc_va=zc_cal,
            zt_va=zt_pool[cal_idx],
            zi_va=zi_cal,
            ht_va=ht_pool[cal_idx],
            y_va=cal_ws_f.y,
            epochs=fus_ep,
        )
        lf_cal, _ = _infer_subset_fusion(fus_f, "C+T+I", zc_cal, zt_pool[cal_idx], zi_cal, ht_pool[cal_idx])
        lf_ev, _ = _infer_subset_fusion(fus_f, "C+T+I", zc_ev, zt_pool[ev_idx], zi_ev, ht_pool[ev_idx])
        cal_f = fit_validated_calibrator(
            lf_cal[cal_known],
            cal_ws_f.y[cal_known],
            clusters=pool_clusters[cal_idx][cal_known],
            log_prior=lp_f,
            tau_la=float(cfg.fusion.tau_la),
            l2_bias=cfg.calibration.l2_bias,
            cv_folds=cfg.calibration.cv_folds,
            ece_bins=cfg.calibration.ece_bins,
            max_ece_regression=cfg.calibration.max_ece_regression,
        )
        pf_cal, pf_ev = apply_calibration(lf_cal, cal_f), apply_calibration(lf_ev, cal_f)

        # Fold Stage-1 Deep kNN bank strictly on tr_ws_f
        knn_f = DeepKNN(k=int(cfg.ood.k), metric=cfg.ood.metric, space="stage1_concat").fit(
            stage1_concat_embeddings(zc_tr, zi_tr)
        )
        ood_cal = knn_f.score(stage1_concat_embeddings(zc_cal, zi_cal), n_events=pool_nev[cal_idx]).astype(
            np.float64
        )
        ood_ev = knn_f.score(stage1_concat_embeddings(zc_ev, zi_ev), n_events=pool_nev[ev_idx]).astype(
            np.float64
        )

        # Fold pre-fusion disagreement & full-pipeline thresholds strictly on cal_ws_f
        dtr_cal = traffic_disagreement(pc_cal, pi_cal)
        dtr_ev = traffic_disagreement(pc_ev, pi_ev)
        qtr_cal = 0.5 * ((1.0 - pc_cal[:, 0]) + (1.0 - pi_cal[:, 0]))
        qtr_ev = 0.5 * ((1.0 - pc_ev[:, 0]) + (1.0 - pi_ev[:, 0]))
        pi_win_f = float(np.clip((cal_ws_f.y != 0).mean(), 0.02, 0.95))
        dtx_cal, qtx_adj_cal = text_disagreement(qt_pool[cal_idx], qtr_cal, pi_str=pi_str, pi_win=pi_win_f)
        dtx_ev, qtx_adj_ev = text_disagreement(qt_pool[ev_idx], qtr_ev, pi_str=pi_str, pi_win=pi_win_f)

        ben_cal = cal_ws_f.y == 0
        delta_tr_f = max(0.35, float(np.quantile(dtr_cal[ben_cal], 0.995))) if ben_cal.any() else OFF
        act_b = ben_cal & (~np.isnan(dtx_cal)) & (qtx_adj_cal > qtr_cal)
        delta_tx_f = max(0.40, float(np.quantile(dtx_cal[act_b], 0.995))) if act_b.any() else OFF
        tau_hi_f = OFF
        qt_cal_s = qt_pool[cal_idx]
        for t_cand in (0.88, 0.90, 0.91, 0.92, 0.94, 0.95, 0.97, 0.98):
            fl = (~np.isnan(qt_cal_s)) & (np.nan_to_num(qt_cal_s, nan=-1.0) >= t_cand)
            if float(fl[ben_cal].mean()) <= float(cfg.triage.tau_text_high_max_benign_fpr):
                tau_hi_f = float(t_cand)
                break

        rules_cal = [pool_rules[int(i)] for i in cal_idx]
        rules_ev = [pool_rules[int(i)] for i in ev_idx]
        t_tri = _tune_on_val_for_cap(
            y_val=cal_ws_f.y,
            probs_val=pf_cal,
            scenario=cfg.cost_scenarios.S1,
            cap=budget,
            ood_val=ood_cal,
            q_text_val=qt_cal_s,
            rules_val=rules_cal,
            d_traffic_val=dtr_cal,
            delta_traffic=delta_tr_f,
            d_text_val=dtx_cal,
            delta_text=delta_tx_f,
            q_text_adj_val=qtx_adj_cal,
            q_traffic_val=qtr_cal,
            tau_text_high=tau_hi_f,
            tau_text_high_space="raw",
            require_normal_argmax=req_argmax,
            class_names=names,
        )
        use_dis = bool(t_tri["used_disagreement"])
        lam_u = float(t_tri["lambda_ood"])
        v_tr, _, f_tr = _decide_compat(
            pf_ev,
            qt_pool[ev_idx] if use_dis else np.full(len(ev_idx), np.nan),
            rules_ev,
            float(t_tri["theta"]),
            float(t_tri["tau_m"]),
            ood_distance=ood_ev if np.isfinite(lam_u) else None,
            lambda_ood=lam_u,
            d_traffic=dtr_ev if use_dis else None,
            delta_traffic=delta_tr_f if use_dis else OFF,
            d_text=dtx_ev if use_dis else None,
            delta_text=delta_tx_f if use_dis else OFF,
            q_text_adj=qtx_adj_ev if use_dis else None,
            q_traffic=qtr_ev if use_dis else None,
            tau_text_high=tau_hi_f if use_dis else OFF,
            tau_text_high_space="raw",
            require_normal_argmax=req_argmax,
            class_names=names,
        )
        oof_tri_p[ev_idx], oof_tri_v[ev_idx], oof_tri_f[ev_idx], oof_tri_ood[ev_idx] = (
            pf_ev,
            v_tr,
            f_tr,
            ood_ev,
        )

    return {
        "seed": seed,
        "text_seed": text_seed,
        "trilens_full": _summarize_hd_full(
            cfg, pool.y, oof_tri_p, oof_tri_v, oof_tri_f, oof_tri_ood, pool_groups, names
        ),
        "conn_only": _summarize_hd_full(
            cfg, pool.y, oof_conn_p, oof_conn_v, oof_conn_f, None, pool_groups, names
        ),
        "calibrated_hgb": _summarize_hd_full(
            cfg, pool.y, oof_chgb_p, oof_chgb_v, oof_chgb_f, None, pool_groups, names
        ),
        "raw_hgb": _summarize_hd_full(
            cfg, pool.y, oof_rhgb_p, oof_rhgb_v, oof_rhgb_f, None, pool_groups, names
        ),
    }


def _eval_saved_full_lofo_seeds(cfg: Config, va: WindowSet, n_cls: int) -> dict[str, object]:
    """Evaluate BOTH saved full-trained LOFO OOF pools (seeds 7 and 101) + their 2-seed ensemble."""
    names = classes(cfg)
    va_groups = va.meta["group"].to_numpy().astype(str)
    n_va = len(va)
    per_seed: list[dict[str, object]] = []
    loaded: dict[int, dict[str, np.ndarray]] = {}

    for s in (7, 101):
        p = cfg.paths.outputs / "eval" / f"lofo_oof_seed{s}.npz"
        if not p.is_file():
            continue
        with np.load(p, allow_pickle=False) as z:
            d = {k: z[k] for k in z.files}
        loaded[s] = d
        probs = d["probs_fused"].astype(np.float64)
        y = d["y"].astype(np.int64)
        cl = d["clusters"].astype(str)
        ood = d["ood_distance"].astype(np.float64)
        dtr = d["d_traffic"].astype(np.float64)
        qtr = d["q_traffic"].astype(np.float64)
        t1 = d["tier1_probs"].astype(np.float32) if "tier1_probs" in d else None
        peaks = d["periodicity_peak"].astype(np.float32) if "periodicity_peak" in d else None
        outb = d["outbound_upload_nodns"].astype(bool) if "outbound_upload_nodns" in d else None
        q_by_b = {
            float(b): d[f"q_text_b{i}"].astype(np.float64)
            for i, b in enumerate(cfg.pipeline.text_length_beta_grid)
            if f"q_text_b{i}" in d
        }
        rules = [[] for _ in range(len(y))]
        params, _ = optimize_thresholds_lofo(
            probs,
            y,
            cl,
            ood,
            dtr,
            q_by_b,
            qtr,
            rules,
            tier1_probs=t1,
            periodicity_peak=peaks,
            outbound_upload_nodns=outb,
            budget=float(cfg.pipeline.benign_false_escalation_budget),
            max_point_fpr=min(float(cfg.pipeline.benign_false_escalation_budget), 0.015),
            fpr_quantile=float(cfg.pipeline.benign_fpr_bootstrap_quantile),
            costs=cfg.cost_scenarios.S1,
            class_names=names,
            seed=s,
        )
        beta_sel = float(params["beta_text"])
        q_sel = q_by_b.get(beta_sel, next(iter(q_by_b.values())))
        d_tx, q_adj = text_disagreement(q_sel, qtr, pi_str=0.40, pi_win=0.15)
        v, _, f = _decide_compat(
            probs,
            q_sel,
            rules,
            float(params["theta"]),
            float(params["tau_m"]),
            ood_distance=ood,
            lambda_ood=float(params["lambda_ood"]),
            d_traffic=dtr,
            delta_traffic=float(params["delta_traffic"]),
            d_text=d_tx if float(params["delta_text"]) < OFF else None,
            delta_text=float(params["delta_text"]),
            q_text_adj=q_adj,
            q_traffic=qtr,
            tau_text_high=float(params["tau_text_high"]),
            tau_text_high_space="raw",
            require_normal_argmax=bool(cfg.triage.require_normal_argmax),
            class_names=names,
        )
        # Macro across the 6 unseen families: injection in [:n_va] + 5 LOFO slices in [n_va:]
        unk_all = y == UNKNOWN
        ben_all = y == 0
        kn_va = y[:n_va] != UNKNOWN
        f1_kn = float(known_macro_f1(y[:n_va], probs[:n_va], n_cls))
        pooled_leak = float((v[unk_all] == "normal").mean()) if unk_all.any() else float("nan")
        pooled_ood = (
            float(roc_auc_score(unk_all.astype(int), ood))
            if (unk_all.any() and (~unk_all).any())
            else float("nan")
        )
        ben_fpr = float((v[ben_all] != "normal").mean()) if ben_all.any() else float("nan")
        c_s1 = float(cost_per_1000(cfg.cost_scenarios.S1, y, v, f))
        # Per-family macro (injection + 5 known families appended in order)
        fam_leaks: dict[str, float] = {}
        fam_aurocs: dict[str, float] = {}
        inj_m = np.zeros(len(y), dtype=bool)
        inj_m[:n_va] = va_groups == f"attack:{cfg.data.validation_family}"
        id_m = np.zeros(len(y), dtype=bool)
        id_m[:n_va] = kn_va
        if inj_m.any():
            fam_leaks[cfg.data.validation_family] = round(float((v[inj_m] == "normal").mean()), 4)
            sel_i = inj_m | id_m
            fam_aurocs[cfg.data.validation_family] = round(float(roc_auc_score(inj_m[sel_i], ood[sel_i])), 4)
        offset = n_va
        for fam in cfg.data.known_families:
            cnt = int((va_groups == f"attack:{fam}").sum())
            if offset + cnt <= len(y) and cnt > 0:
                fm = np.zeros(len(y), dtype=bool)
                fm[offset : offset + cnt] = True
                fam_leaks[fam] = round(float((v[fm] == "normal").mean()), 4)
                sel_f = fm | id_m
                fam_aurocs[fam] = round(float(roc_auc_score(fm[sel_f], ood[sel_f])), 4)
                offset += cnt
        per_seed.append(
            {
                "seed": s,
                "known_macro_f1": round(f1_kn, 6),
                "macro_lofo_leakage": round(float(np.mean(list(fam_leaks.values()))), 6),
                "pooled_lofo_leakage": round(pooled_leak, 6),
                "macro_lofo_ood_auroc": round(float(np.mean(list(fam_aurocs.values()))), 6),
                "pooled_lofo_ood_auroc": round(pooled_ood, 6),
                "benign_false_escalation": round(ben_fpr, 6),
                "cost_s1_per_1000": round(c_s1, 2),
                "per_family_leakage": fam_leaks,
                "per_family_ood_auroc": fam_aurocs,
            }
        )

    # 2-seed full-LOFO ensemble (averaged log-probs + z-scored OOD across seeds 7 & 101)
    ens_2seed: dict[str, object] | None = None
    if 7 in loaded and 101 in loaded and len(loaded[7]["y"]) == len(loaded[101]["y"]):
        d7, d101 = loaded[7], loaded[101]
        y = d101["y"].astype(np.int64)
        ben_m = y == 0
        unk_m = y == UNKNOWN
        log_p = 0.5 * (
            np.log(np.clip(d7["probs_fused"].astype(np.float64), 1e-9, 1.0))
            + np.log(np.clip(d101["probs_fused"].astype(np.float64), 1e-9, 1.0))
        )
        p_ens = softmax(log_p, 1.0)
        z_ood7 = (d7["ood_distance"].astype(np.float64) - float(d7["ood_distance"][ben_m].mean())) / max(
            float(d7["ood_distance"][ben_m].std()), 1e-6
        )
        z_ood101 = (
            d101["ood_distance"].astype(np.float64) - float(d101["ood_distance"][ben_m].mean())
        ) / max(float(d101["ood_distance"][ben_m].std()), 1e-6)
        ood_ens = 0.5 * (z_ood7 + z_ood101)
        dtr_ens = 0.5 * (d7["d_traffic"].astype(np.float64) + d101["d_traffic"].astype(np.float64))
        t_ens = _tune_on_val_for_cap(
            y_val=y,
            probs_val=p_ens,
            scenario=cfg.cost_scenarios.S1,
            cap=min(float(cfg.pipeline.benign_false_escalation_budget), 0.015),
            ood_val=ood_ens,
            d_traffic_val=dtr_ens,
            delta_traffic=0.73,
            require_normal_argmax=bool(cfg.triage.require_normal_argmax),
            class_names=names,
        )
        v_e, _, f_e = _decide_compat(
            p_ens,
            np.full(len(y), np.nan),
            [[] for _ in range(len(y))],
            float(t_ens["theta"]),
            float(t_ens["tau_m"]),
            ood_distance=ood_ens,
            lambda_ood=float(t_ens["lambda_ood"]),
            d_traffic=dtr_ens if t_ens["used_disagreement"] else None,
            delta_traffic=0.73 if t_ens["used_disagreement"] else OFF,
            require_normal_argmax=bool(cfg.triage.require_normal_argmax),
            class_names=names,
        )
        ens_2seed = {
            "seeds": [7, 101],
            "known_macro_f1": round(float(known_macro_f1(y[:n_va], p_ens[:n_va], n_cls)), 6),
            "pooled_lofo_leakage": round(float((v_e[unk_m] == "normal").mean()), 6),
            "pooled_lofo_ood_auroc": round(float(roc_auc_score(unk_m.astype(int), ood_ens)), 6),
            "benign_false_escalation": round(float((v_e[ben_m] != "normal").mean()), 6),
            "cost_s1_per_1000": round(float(cost_per_1000(cfg.cost_scenarios.S1, y, v_e, f_e)), 2),
        }

    keys = (
        "known_macro_f1",
        "macro_lofo_leakage",
        "pooled_lofo_leakage",
        "macro_lofo_ood_auroc",
        "benign_false_escalation",
        "cost_s1_per_1000",
    )
    return {
        "note": "Exact saved 5-fold Stage-1+Stage-2 LOFO checkpoints (seeds 7 and 101; replaces single-seed std=0).",
        "seeds": [int(r["seed"]) for r in per_seed],
        "summary": _summarize_spread(per_seed, keys),
        "per_seed": per_seed,
        "ensemble_2seed": ens_2seed,
    }


def fix_multiseed_summary_csv(cfg: Config) -> Path:
    """Fix ``experiments/multiseed_summary.csv`` so text/tier1 rows clearly label ``val_auroc`` instead of ``val_macro_f1``."""
    ms_path = cfg.paths.experiments / "multiseed_summary.csv"
    if not ms_path.is_file():
        return ms_path
    with ms_path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    fixed_rows: list[dict[str, object]] = []
    for r in rows:
        m = str(r["model"]).strip()
        is_auroc = m in ("text", "tier1")
        raw_val = r.get("val_auroc") if is_auroc and r.get("val_auroc") else r.get("val_macro_f1", "")
        if not is_auroc:
            raw_val = r.get("val_macro_f1", "")
        fixed_rows.append(
            {
                "model": m,
                "seed": int(r["seed"]),
                "val_metric_name": "val_auroc" if is_auroc else "val_macro_f1",
                "val_macro_f1": "" if is_auroc else raw_val,
                "val_auroc": raw_val if is_auroc else "",
                "val_selection_score": r.get("val_selection_score", ""),
                "checkpoint": r.get("checkpoint", ""),
            }
        )
    cols = [
        "model",
        "seed",
        "val_metric_name",
        "val_macro_f1",
        "val_auroc",
        "val_selection_score",
        "checkpoint",
    ]
    with ms_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        for fr in fixed_rows:
            w.writerow(fr)
    logger.bind(path=ms_path.as_posix(), rows=len(fixed_rows)).info(
        "experiments/multiseed_summary.csv metric labels fixed"
    )
    return ms_path


def run_multiseed_pipeline_and_h2(
    cfg: Config,
    *,
    tr: WindowSet | None = None,
    va: WindowSet | None = None,
    te: WindowSet | None = None,
    ledger: Ledger | None = None,
    seeds: tuple[int, ...] | None = None,
    run_h2_cv: bool = True,
    h2_seeds: tuple[int, ...] | None = None,
    h2_conn_epochs: int = 6,
    h2_image_epochs: int = 8,
    h2_fusion_epochs: int = 8,
    h2_workers: int = 3,
    reuse_existing_h2: bool = False,
    run_stage2_lofo_5seed: bool = True,
    lofo_fusion_epochs: int = 8,
) -> dict[str, object]:
    """Execute C4 (5-seed full pipeline), M5 (0-retrain 5-seed ensemble), and H2 (full-system host-disjoint CV)."""
    tr_ws = tr or load_windows(cfg, ("train",), purpose="c4-multiseed-train")
    va_ws = va or load_windows(cfg, ("val",), purpose="c4-multiseed-val")
    te_ws = te or load_windows(cfg, ("report_test",), purpose="c4-multiseed-report-test")
    led = ledger or Ledger(cfg.paths.outputs / "ledger.json", cfg.ledger)
    names = classes(cfg)
    n_cls = len(names)
    rules_cfg = load_rules()
    rules_va = _rule_hits_for_ws(rules_cfg, va_ws)
    rules_te = _rule_hits_for_ws(rules_cfg, te_ws)
    va_clusters = host_hour_clusters(va_ws.meta, cfg.data.window_seconds)
    pi_win = float(np.clip((va_ws.y != 0).mean(), 0.02, 0.95))
    n_ev_va = np.array([len(e) for e in va_ws.events], dtype=np.int64)
    n_ev_te = np.array([len(e) for e in te_ws.events], dtype=np.int64)
    peaks_va = (
        va_ws.periodicity_peak
        if va_ws.periodicity_peak is not None
        else np.zeros(len(va_ws), dtype=np.float32)
    )
    peaks_te = (
        te_ws.periodicity_peak
        if te_ws.periodicity_peak is not None
        else np.zeros(len(te_ws), dtype=np.float32)
    )
    t1_feats_va = extract_tier1_features(va_ws.events, va_ws.context, peaks_va)
    t1_feats_te = extract_tier1_features(te_ws.events, te_ws.context, peaks_te)
    outb_va = detect_outbound_upload_nodns(va_ws.events)
    outb_te = detect_outbound_upload_nodns(te_ws.events)
    raw_va_s = [list(x or []) for x in va_ws.meta["strings"].to_list()]
    raw_te_s = [list(x or []) for x in te_ws.meta["strings"].to_list()]
    from trilens.pipeline.triage import _filter_strings_for_text

    fstrs_va = [_filter_strings_for_text(rules_cfg, ss) for ss in raw_va_s]
    fstrs_te = [_filter_strings_for_text(rules_cfg, ss) for ss in raw_te_s]

    ckpts = resolve_seed_checkpoints(cfg)
    run_seeds = tuple(seeds) if seeds is not None else tuple(cfg.scratch_seeds)
    text_pool = sorted(ckpts["text"].keys()) or list(cfg.finetune_seeds)

    # Extract frozen MiniLM text outputs once per text seed
    text_bundles: dict[int, dict[str, object]] = {}
    for ts in text_pool:
        if ts in ckpts["text"]:
            text_bundles[ts] = _extract_text_bundle(
                cfg, ckpts["text"][ts], rules_cfg, {"tr": tr_ws, "va": va_ws, "te": te_ws}
            )

    # 1. Run ALL 5 existing seeds through the full TriLens pipeline on val & report_test
    val_records: list[dict[str, object]] = []
    test_records: list[dict[str, object]] = []
    csv_rows: list[dict[str, object]] = []

    # Accumulators for M5 0-retrain 5-seed ensemble
    cal_logits_va_list: list[np.ndarray] = []
    cal_logits_te_list: list[np.ndarray] = []
    pc_va_list: list[np.ndarray] = []
    pc_te_list: list[np.ndarray] = []
    pi_va_list: list[np.ndarray] = []
    pi_te_list: list[np.ndarray] = []
    z_ood_va_list: list[np.ndarray] = []
    z_ood_te_list: list[np.ndarray] = []
    t1_va_list: list[np.ndarray] = []
    t1_te_list: list[np.ndarray] = []

    # Also cache Stage-1 embeddings for zero-Stage-1-retrain 5-seed LOFO
    seed_stage1_cache: dict[int, dict[str, np.ndarray]] = {}
    known_va = va_ws.y != UNKNOWN
    ben_va = va_ws.y == 0
    budget = float(cfg.pipeline.benign_false_escalation_budget)
    req_argmax = bool(cfg.triage.require_normal_argmax)

    for s_idx, seed in enumerate(run_seeds):
        ts = text_pool[s_idx % len(text_pool)]
        tb = text_bundles[ts]
        tb_sp = tb["splits"]  # type: ignore[index]
        zt_tr, ht_tr = tb_sp["tr"]["z"], tb_sp["tr"]["has"]  # type: ignore[index]
        zt_va, ht_va, qt_va = tb_sp["va"]["z"], tb_sp["va"]["has"], tb_sp["va"]["q"]  # type: ignore[index]
        zt_te, ht_te, qt_te = tb_sp["te"]["z"], tb_sp["te"]["has"], tb_sp["te"]["q"]  # type: ignore[index]
        pi_str = float(tb["pi_str"])

        conn_m, conn_meta = ConnTransformer.load(ckpts["conn"][seed])
        img_m, img_meta = TrafficImageCNN.load(ckpts["image"][seed])
        fus_m, fus_meta = DecoupledFusionModule.load(ckpts["fusion"][seed])
        t1_m, _ = Tier1MLP.load(ckpts["tier1"][seed])

        knn_path = ckpts["fusion"][seed].parent / "ood_knn_bank.npz"
        _, zc_tr = predict_conn(conn_m, tr_ws, return_both=True)
        lc_va, zc_va = predict_conn(conn_m, va_ws, return_both=True)
        lc_te, zc_te = predict_conn(conn_m, te_ws, return_both=True)

        assert tr_ws.rasters is not None and tr_ws.series is not None
        assert va_ws.rasters is not None and va_ws.series is not None
        assert te_ws.rasters is not None and te_ws.series is not None
        _, zi_tr = predict_image(img_m, tr_ws.rasters, tr_ws.series, return_both=True)
        li_va, zi_va = predict_image(img_m, va_ws.rasters, va_ws.series, return_both=True)
        li_te, zi_te = predict_image(img_m, te_ws.rasters, te_ws.series, return_both=True)

        if knn_path.is_file():
            knn_m = DeepKNN.load(knn_path)
        else:
            knn_m = DeepKNN(k=int(cfg.ood.k), metric=cfg.ood.metric, space="stage1_concat").fit(
                stage1_concat_embeddings(zc_tr, zi_tr)
            )

        seed_stage1_cache[seed] = {
            "zc_tr": zc_tr,
            "zi_tr": zi_tr,
            "zt_tr": zt_tr,
            "ht_tr": ht_tr,
            "zc_va": zc_va,
            "zi_va": zi_va,
            "zt_va": zt_va,
            "ht_va": ht_va,
            "qt_va": qt_va,
        }

        with torch.inference_mode():
            t1_va = torch.sigmoid(t1_m(torch.from_numpy(t1_feats_va))).cpu().numpy().astype(np.float32)
            t1_te = torch.sigmoid(t1_m(torch.from_numpy(t1_feats_te))).cpu().numpy().astype(np.float32)

        lf_va, _ = _infer_subset_fusion(fus_m, "C+T+I", zc_va, zt_va, zi_va, ht_va)
        lf_te, _ = _infer_subset_fusion(fus_m, "C+T+I", zc_te, zt_te, zi_te, ht_te)

        # Per-seed calibration strictly on val known classes
        cal_c = fit_validated_calibrator(
            lc_va[known_va],
            va_ws.y[known_va],
            clusters=va_clusters[known_va],
            log_prior=conn_meta.log_prior,
            tau_la=float(conn_meta.tau_la),
            l2_bias=cfg.calibration.l2_bias,
            cv_folds=cfg.calibration.cv_folds,
            ece_bins=cfg.calibration.ece_bins,
            max_ece_regression=cfg.calibration.max_ece_regression,
        )
        cal_i = fit_validated_calibrator(
            li_va[known_va],
            va_ws.y[known_va],
            clusters=va_clusters[known_va],
            log_prior=img_meta.log_prior,
            tau_la=float(img_meta.tau_la),
            l2_bias=cfg.calibration.l2_bias,
            cv_folds=cfg.calibration.cv_folds,
            ece_bins=cfg.calibration.ece_bins,
            max_ece_regression=cfg.calibration.max_ece_regression,
        )
        cal_f = fit_validated_calibrator(
            lf_va[known_va],
            va_ws.y[known_va],
            clusters=va_clusters[known_va],
            log_prior=fus_meta.log_prior,
            tau_la=float(fus_meta.tau_la),
            l2_bias=cfg.calibration.l2_bias,
            cv_folds=cfg.calibration.cv_folds,
            ece_bins=cfg.calibration.ece_bins,
            max_ece_regression=cfg.calibration.max_ece_regression,
        )
        pc_va, pc_te = apply_calibration(lc_va, cal_c), apply_calibration(lc_te, cal_c)
        pi_va, pi_te = apply_calibration(li_va, cal_i), apply_calibration(li_te, cal_i)
        pf_va, pf_te = apply_calibration(lf_va, cal_f), apply_calibration(lf_te, cal_f)

        ood_va = knn_m.score(stage1_concat_embeddings(zc_va, zi_va), n_events=n_ev_va).astype(np.float64)
        ood_te = knn_m.score(stage1_concat_embeddings(zc_te, zi_te), n_events=n_ev_te).astype(np.float64)

        # Save for M5 ensemble (calibrated logits + val-benign z-scored Stage-1 kNN!)
        cal_logits_va_list.append(_calibrated_logits(lf_va, cal_f))
        cal_logits_te_list.append(_calibrated_logits(lf_te, cal_f))
        pc_va_list.append(pc_va)
        pc_te_list.append(pc_te)
        pi_va_list.append(pi_va)
        pi_te_list.append(pi_te)
        mu_b = float(ood_va[ben_va].mean())
        sd_b = max(float(ood_va[ben_va].std()), 1e-6)
        z_ood_va_list.append((ood_va - mu_b) / sd_b)
        z_ood_te_list.append((ood_te - mu_b) / sd_b)
        t1_va_list.append(t1_va)
        t1_te_list.append(t1_te)

        # Pre-fusion disagreement & per-seed threshold tuning strictly on val
        dtr_va, dtr_te = traffic_disagreement(pc_va, pi_va), traffic_disagreement(pc_te, pi_te)
        qtr_va = 0.5 * ((1.0 - pc_va[:, 0]) + (1.0 - pi_va[:, 0]))
        qtr_te = 0.5 * ((1.0 - pc_te[:, 0]) + (1.0 - pi_te[:, 0]))
        q_by_b_va = {0.5: qt_va}

        opt_params, _ = optimize_thresholds_lofo(
            pf_va,
            va_ws.y,
            va_clusters,
            ood_va,
            dtr_va,
            q_by_b_va,
            qtr_va,
            rules_va,
            tier1_probs=t1_va,
            periodicity_peak=peaks_va,
            window_strings=fstrs_va,
            outbound_upload_nodns=outb_va,
            budget=budget,
            max_point_fpr=min(budget, 0.015),
            fpr_quantile=float(cfg.pipeline.benign_fpr_bootstrap_quantile),
            pi_str=pi_str,
            pi_win=pi_win,
            tau_text_high_max_benign_fpr=float(cfg.triage.tau_text_high_max_benign_fpr),
            tau_text_high_space="raw",
            tau_text_high_floor=float(cfg.triage.tau_text_high),
            require_normal_argmax=req_argmax,
            costs=cfg.cost_scenarios.S1,
            class_names=names,
            min_known_recall_t1=float(cfg.tier1.min_known_recall),
            min_lofo_recall_t1=float(cfg.tier1.min_lofo_recall),
            seed=seed,
        )

        # Score val & report_test with this seed's val-tuned thresholds
        dtx_va, qtx_adj_va = text_disagreement(qt_va, qtr_va, pi_str=pi_str, pi_win=pi_win)
        dtx_te, qtx_adj_te = text_disagreement(qt_te, qtr_te, pi_str=pi_str, pi_win=pi_win)
        esc_t1_va, _ = tier1_should_escalate(
            t1_va,
            float(opt_params["gamma_t1"]),
            peaks_va,
            fstrs_va,
            periodicity_threshold=float(cfg.tier1.periodicity_bypass_threshold),
            outbound_upload_nodns=outb_va,
        )
        esc_t1_te, _ = tier1_should_escalate(
            t1_te,
            float(opt_params["gamma_t1"]),
            peaks_te,
            fstrs_te,
            periodicity_threshold=float(cfg.tier1.periodicity_bypass_threshold),
            outbound_upload_nodns=outb_te,
        )
        t1_filt_va = ~esc_t1_va
        t1_filt_te = ~esc_t1_te
        for i_r, rh in enumerate(rules_va):
            if rh:
                t1_filt_va[i_r] = False
        for i_r, rh in enumerate(rules_te):
            if rh:
                t1_filt_te[i_r] = False

        v_va, _, f_va = _decide_compat(
            pf_va,
            qt_va,
            rules_va,
            float(opt_params["theta"]),
            float(opt_params["tau_m"]),
            ood_distance=ood_va,
            lambda_ood=float(opt_params["lambda_ood"]),
            d_traffic=dtr_va,
            delta_traffic=float(opt_params["delta_traffic"]),
            d_text=dtx_va if float(opt_params["delta_text"]) < OFF else None,
            delta_text=float(opt_params["delta_text"]),
            q_text_adj=qtx_adj_va,
            q_traffic=qtr_va,
            tau_text_high=float(opt_params["tau_text_high"]),
            tau_text_high_space="raw",
            require_normal_argmax=req_argmax,
            tier1_filtered=t1_filt_va,
            class_names=names,
        )
        v_te, _, f_te = _decide_compat(
            pf_te,
            qt_te,
            rules_te,
            float(opt_params["theta"]),
            float(opt_params["tau_m"]),
            ood_distance=ood_te,
            lambda_ood=float(opt_params["lambda_ood"]),
            d_traffic=dtr_te,
            delta_traffic=float(opt_params["delta_traffic"]),
            d_text=dtx_te if float(opt_params["delta_text"]) < OFF else None,
            delta_text=float(opt_params["delta_text"]),
            q_text_adj=qtx_adj_te,
            q_traffic=qtr_te,
            tau_text_high=float(opt_params["tau_text_high"]),
            tau_text_high_space="raw",
            require_normal_argmax=req_argmax,
            tier1_filtered=t1_filt_te,
            class_names=names,
        )
        m_va = _eval_split_metrics(cfg, va_ws, pf_va, v_va, f_va, ood_va, n_cls)
        m_te = _eval_split_metrics(cfg, te_ws, pf_te, v_te, f_te, ood_te, n_cls)

        val_records.append({"seed": seed, "text_seed": ts, "thresholds": opt_params, **m_va})
        test_records.append({"seed": seed, "text_seed": ts, "thresholds": opt_params, **m_te})
        csv_rows.append(
            {
                "tier": "C_validation",
                "regime": "val",
                "system": "TriLens (single seed)",
                "seed_label": str(seed),
                **m_va,
            }
        )
        csv_rows.append(
            {
                "tier": "B_reused_dev",
                "regime": "report_test",
                "system": "TriLens (single seed)",
                "seed_label": str(seed),
                **m_te,
            }
        )

        logger.bind(
            seed=seed,
            test_f1=m_te["known_macro_f1"],
            test_leak=m_te["unknown_to_normal_leakage"],
            test_s1=m_te["cost_s1_per_1000"],
        ).info("C4 single-seed full-pipeline complete")

    # Exact shipped seed-101 reference (using frozen configs/thresholds.json)
    from trilens.evaluation.scoring import score_window_set
    from trilens.pipeline.triage import Scorer

    shipped_scorer = Scorer(cfg)
    shipped_th = load_thresholds(cfg.pipeline.thresholds_file)
    sb_ship_va = score_window_set(shipped_scorer, va_ws, shipped_th, cfg)
    sb_ship_te = score_window_set(shipped_scorer, te_ws, shipped_th, cfg)
    released_ref_val = _eval_split_metrics(
        cfg,
        va_ws,
        sb_ship_va.probs_fused,
        sb_ship_va.verdict,
        sb_ship_va.family,
        sb_ship_va.ood_distance,
        n_cls,
    )
    released_ref_test = _eval_split_metrics(
        cfg,
        te_ws,
        sb_ship_te.probs_fused,
        sb_ship_te.verdict,
        sb_ship_te.family,
        sb_ship_te.ood_distance,
        n_cls,
    )
    csv_rows.append(
        {
            "tier": "B_reused_dev",
            "regime": "report_test",
            "system": "TriLens (released seed 101, LOFO thresholds)",
            "seed_label": "101_released",
            **released_ref_test,
        }
    )

    # 2. M5 0-Retrain 5-Seed Ensemble (averaged calibrated logits + averaged z-scored Stage-1 kNN)
    ens_lg_va = np.mean(np.stack(cal_logits_va_list, axis=0), axis=0)
    ens_lg_te = np.mean(np.stack(cal_logits_te_list, axis=0), axis=0)
    p_ens_va = softmax(ens_lg_va, 1.0)
    p_ens_te = softmax(ens_lg_te, 1.0)
    ood_ens_va = np.mean(np.stack(z_ood_va_list, axis=0), axis=0)
    ood_ens_te = np.mean(np.stack(z_ood_te_list, axis=0), axis=0)
    pc_ens_va = np.mean(np.stack(pc_va_list, axis=0), axis=0)
    pc_ens_te = np.mean(np.stack(pc_te_list, axis=0), axis=0)
    pi_ens_va = np.mean(np.stack(pi_va_list, axis=0), axis=0)
    pi_ens_te = np.mean(np.stack(pi_te_list, axis=0), axis=0)
    dtr_ens_va = traffic_disagreement(pc_ens_va, pi_ens_va)
    dtr_ens_te = traffic_disagreement(pc_ens_te, pi_ens_te)
    qtr_ens_va = 0.5 * ((1.0 - pc_ens_va[:, 0]) + (1.0 - pi_ens_va[:, 0]))
    qtr_ens_te = 0.5 * ((1.0 - pc_ens_te[:, 0]) + (1.0 - pi_ens_te[:, 0]))
    t1_ens_va = np.mean(np.stack(t1_va_list, axis=0), axis=0).astype(np.float32)
    t1_ens_te = np.mean(np.stack(t1_te_list, axis=0), axis=0).astype(np.float32)

    qt_ens_va_arr = np.stack([text_bundles[ts]["splits"]["va"]["q"] for ts in text_pool], axis=0)  # type: ignore[index]
    qt_ens_te_arr = np.stack([text_bundles[ts]["splits"]["te"]["q"] for ts in text_pool], axis=0)  # type: ignore[index]
    qt_ens_va = np.where(np.all(np.isnan(qt_ens_va_arr), axis=0), np.nan, np.nanmean(qt_ens_va_arr, axis=0))
    qt_ens_te = np.where(np.all(np.isnan(qt_ens_te_arr), axis=0), np.nan, np.nanmean(qt_ens_te_arr, axis=0))
    pi_str_ens = float(np.mean([float(text_bundles[ts]["pi_str"]) for ts in text_pool]))

    ens_params, _ = optimize_thresholds_lofo(
        p_ens_va,
        va_ws.y,
        va_clusters,
        ood_ens_va,
        dtr_ens_va,
        {0.5: qt_ens_va},
        qtr_ens_va,
        rules_va,
        tier1_probs=t1_ens_va,
        periodicity_peak=peaks_va,
        window_strings=fstrs_va,
        outbound_upload_nodns=outb_va,
        budget=budget,
        max_point_fpr=min(budget, 0.015),
        fpr_quantile=float(cfg.pipeline.benign_fpr_bootstrap_quantile),
        pi_str=pi_str_ens,
        pi_win=pi_win,
        tau_text_high_max_benign_fpr=float(cfg.triage.tau_text_high_max_benign_fpr),
        tau_text_high_space="raw",
        tau_text_high_floor=float(cfg.triage.tau_text_high),
        require_normal_argmax=req_argmax,
        costs=cfg.cost_scenarios.S1,
        class_names=names,
        min_known_recall_t1=float(cfg.tier1.min_known_recall),
        min_lofo_recall_t1=float(cfg.tier1.min_lofo_recall),
        seed=cfg.seed,
    )
    dtx_e_va, qadj_e_va = text_disagreement(qt_ens_va, qtr_ens_va, pi_str=pi_str_ens, pi_win=pi_win)
    dtx_e_te, qadj_e_te = text_disagreement(qt_ens_te, qtr_ens_te, pi_str=pi_str_ens, pi_win=pi_win)
    esc_e_va, _ = tier1_should_escalate(
        t1_ens_va,
        float(ens_params["gamma_t1"]),
        peaks_va,
        fstrs_va,
        periodicity_threshold=float(cfg.tier1.periodicity_bypass_threshold),
        outbound_upload_nodns=outb_va,
    )
    esc_e_te, _ = tier1_should_escalate(
        t1_ens_te,
        float(ens_params["gamma_t1"]),
        peaks_te,
        fstrs_te,
        periodicity_threshold=float(cfg.tier1.periodicity_bypass_threshold),
        outbound_upload_nodns=outb_te,
    )
    t1f_e_va, t1f_e_te = ~esc_e_va, ~esc_e_te
    for i_r, rh in enumerate(rules_va):
        if rh:
            t1f_e_va[i_r] = False
    for i_r, rh in enumerate(rules_te):
        if rh:
            t1f_e_te[i_r] = False

    v_e_va, _, f_e_va = _decide_compat(
        p_ens_va,
        qt_ens_va,
        rules_va,
        float(ens_params["theta"]),
        float(ens_params["tau_m"]),
        ood_distance=ood_ens_va,
        lambda_ood=float(ens_params["lambda_ood"]),
        d_traffic=dtr_ens_va,
        delta_traffic=float(ens_params["delta_traffic"]),
        d_text=dtx_e_va if float(ens_params["delta_text"]) < OFF else None,
        delta_text=float(ens_params["delta_text"]),
        q_text_adj=qadj_e_va,
        q_traffic=qtr_ens_va,
        tau_text_high=float(ens_params["tau_text_high"]),
        tau_text_high_space="raw",
        require_normal_argmax=req_argmax,
        tier1_filtered=t1f_e_va,
        class_names=names,
    )
    v_e_te, _, f_e_te = _decide_compat(
        p_ens_te,
        qt_ens_te,
        rules_te,
        float(ens_params["theta"]),
        float(ens_params["tau_m"]),
        ood_distance=ood_ens_te,
        lambda_ood=float(ens_params["lambda_ood"]),
        d_traffic=dtr_ens_te,
        delta_traffic=float(ens_params["delta_traffic"]),
        d_text=dtx_e_te if float(ens_params["delta_text"]) < OFF else None,
        delta_text=float(ens_params["delta_text"]),
        q_text_adj=qadj_e_te,
        q_traffic=qtr_ens_te,
        tau_text_high=float(ens_params["tau_text_high"]),
        tau_text_high_space="raw",
        require_normal_argmax=req_argmax,
        tier1_filtered=t1f_e_te,
        class_names=names,
    )
    m5_val = _eval_split_metrics(cfg, va_ws, p_ens_va, v_e_va, f_e_va, ood_ens_va, n_cls)
    m5_test = _eval_split_metrics(cfg, te_ws, p_ens_te, v_e_te, f_e_te, ood_ens_te, n_cls)
    csv_rows.append(
        {
            "tier": "C_validation",
            "regime": "val",
            "system": "M5 5-Seed Ensemble (0-retrain)",
            "seed_label": "ensemble_5",
            **m5_val,
        }
    )
    csv_rows.append(
        {
            "tier": "B_reused_dev",
            "regime": "report_test",
            "system": "M5 5-Seed Ensemble (0-retrain)",
            "seed_label": "ensemble_5",
            **m5_test,
        }
    )

    # 3. LOFO Multi-Seed (Saved 2-seed full LOFO + 5-seed Stage-2/kNN LOFO + 5-seed HGB LOFO)
    full_lofo_2seed = _eval_saved_full_lofo_seeds(cfg, va_ws, n_cls)
    hgb_lofo_5seed = run_hgb_lofo_benchmark(cfg, tr_ws, va_ws, led, seeds=list(run_seeds)).model_dump()

    stage2_lofo_block: dict[str, object] | None = None
    if run_stage2_lofo_5seed:
        va_groups = va_ws.meta["group"].to_numpy().astype(str)
        lofo_s2_records: list[dict[str, object]] = []
        # Store per-seed pooled probabilities & z-scored OOD for M5 5-seed LOFO ensemble
        lofo_ens_lg: list[np.ndarray] = []
        lofo_ens_zood: list[np.ndarray] = []
        lofo_pool_y_ref: np.ndarray | None = None
        for seed in run_seeds:
            sc = seed_stage1_cache[seed]
            pool_lg: list[np.ndarray] = []
            pool_y: list[np.ndarray] = []
            pool_ood: list[np.ndarray] = []
            # Base full-val fold (for injection + benign + known)
            f_full, _, lp_full = _train_subset_fusion_head(
                cfg,
                subset="C+T+I",
                seed=seed,
                n_cls=n_cls,
                zc_tr=sc["zc_tr"],
                zt_tr=sc["zt_tr"],
                zi_tr=sc["zi_tr"],
                ht_tr=sc["ht_tr"],
                y_tr=tr_ws.y,
                zc_va=sc["zc_va"],
                zt_va=sc["zt_va"],
                zi_va=sc["zi_va"],
                ht_va=sc["ht_va"],
                y_va=va_ws.y,
                epochs=lofo_fusion_epochs,
            )
            lf_full, _ = _infer_subset_fusion(
                f_full, "C+T+I", sc["zc_va"], sc["zt_va"], sc["zi_va"], sc["ht_va"]
            )
            cal_full = fit_validated_calibrator(
                lf_full[known_va],
                va_ws.y[known_va],
                clusters=va_clusters[known_va],
                log_prior=lp_full,
                tau_la=float(cfg.fusion.tau_la),
                l2_bias=cfg.calibration.l2_bias,
                cv_folds=cfg.calibration.cv_folds,
                ece_bins=cfg.calibration.ece_bins,
                max_ece_regression=cfg.calibration.max_ece_regression,
            )
            knn_full = DeepKNN(k=int(cfg.ood.k), metric=cfg.ood.metric, space="stage1_concat").fit(
                stage1_concat_embeddings(sc["zc_tr"], sc["zi_tr"])
            )
            ood_full = knn_full.score(
                stage1_concat_embeddings(sc["zc_va"], sc["zi_va"]), n_events=n_ev_va
            ).astype(np.float64)
            pool_lg.append(_calibrated_logits(lf_full, cal_full))
            pool_y.append(va_ws.y)
            pool_ood.append(ood_full)

            # 5 held-out known family folds (Stage-2 fusion + Stage-1 kNN bank strictly exclude held-out family!)
            for fam in cfg.data.known_families:
                _, va_f, fam_idx = lofo_fold_views(tr_ws, va_ws, fam, cfg)
                keep_tr = tr_ws.y != fam_idx
                fam_va_m = va_groups == f"attack:{fam}"
                f_fold, _, lp_fold = _train_subset_fusion_head(
                    cfg,
                    subset="C+T+I",
                    seed=seed + fam_idx * 31,
                    n_cls=n_cls,
                    zc_tr=sc["zc_tr"][keep_tr],
                    zt_tr=sc["zt_tr"][keep_tr],
                    zi_tr=sc["zi_tr"][keep_tr],
                    ht_tr=sc["ht_tr"][keep_tr],
                    y_tr=tr_ws.y[keep_tr],
                    zc_va=sc["zc_va"],
                    zt_va=sc["zt_va"],
                    zi_va=sc["zi_va"],
                    ht_va=sc["ht_va"],
                    y_va=va_f.y,
                    epochs=lofo_fusion_epochs,
                )
                lf_f, _ = _infer_subset_fusion(
                    f_fold, "C+T+I", sc["zc_va"], sc["zt_va"], sc["zi_va"], sc["ht_va"]
                )
                kn_f = va_f.y != UNKNOWN
                cal_fo = fit_validated_calibrator(
                    lf_f[kn_f],
                    va_f.y[kn_f],
                    clusters=va_clusters[kn_f],
                    log_prior=lp_fold,
                    tau_la=float(cfg.fusion.tau_la),
                    l2_bias=cfg.calibration.l2_bias,
                    cv_folds=cfg.calibration.cv_folds,
                    ece_bins=cfg.calibration.ece_bins,
                    max_ece_regression=cfg.calibration.max_ece_regression,
                )
                cal_lg_f = _calibrated_logits(lf_f, cal_fo)
                cal_lg_f[:, fam_idx] = -1e4  # mask absent family
                knn_f = DeepKNN(k=int(cfg.ood.k), metric=cfg.ood.metric, space="stage1_concat").fit(
                    stage1_concat_embeddings(sc["zc_tr"][keep_tr], sc["zi_tr"][keep_tr])
                )
                ood_f = knn_f.score(
                    stage1_concat_embeddings(sc["zc_va"][fam_va_m], sc["zi_va"][fam_va_m]),
                    n_events=n_ev_va[fam_va_m],
                ).astype(np.float64)
                pool_lg.append(cal_lg_f[fam_va_m])
                pool_y.append(np.full(int(fam_va_m.sum()), UNKNOWN, dtype=np.int64))
                pool_ood.append(ood_f)

            y_pl = np.concatenate(pool_y, axis=0)
            lg_pl = np.concatenate(pool_lg, axis=0)
            p_pl = softmax(lg_pl, 1.0)
            ood_pl = np.concatenate(pool_ood, axis=0)
            ben_pl = y_pl == 0
            unk_pl = y_pl == UNKNOWN
            lofo_pool_y_ref = y_pl
            lofo_ens_lg.append(lg_pl)
            mu_p = float(ood_pl[ben_pl].mean())
            sd_p = max(float(ood_pl[ben_pl].std()), 1e-6)
            lofo_ens_zood.append((ood_pl - mu_p) / sd_p)

            t_pl = _tune_on_val_for_cap(
                y_val=y_pl,
                probs_val=p_pl,
                scenario=cfg.cost_scenarios.S1,
                cap=min(budget, 0.015),
                ood_val=ood_pl,
                require_normal_argmax=req_argmax,
                class_names=names,
            )
            v_pl, _, f_pl = _decide_compat(
                p_pl,
                np.full(len(y_pl), np.nan),
                [[] for _ in range(len(y_pl))],
                float(t_pl["theta"]),
                float(t_pl["tau_m"]),
                ood_distance=ood_pl,
                lambda_ood=float(t_pl["lambda_ood"]),
                require_normal_argmax=req_argmax,
                class_names=names,
            )
            lofo_s2_records.append(
                {
                    "seed": seed,
                    "known_macro_f1": round(
                        float(known_macro_f1(y_pl[: len(va_ws)], p_pl[: len(va_ws)], n_cls)), 6
                    ),
                    "pooled_lofo_leakage": round(float((v_pl[unk_pl] == "normal").mean()), 6),
                    "pooled_lofo_ood_auroc": round(float(roc_auc_score(unk_pl.astype(int), ood_pl)), 6),
                    "benign_false_escalation": round(float((v_pl[ben_pl] != "normal").mean()), 6),
                    "cost_s1_per_1000": round(
                        float(cost_per_1000(cfg.cost_scenarios.S1, y_pl, v_pl, f_pl)), 2
                    ),
                }
            )

        # M5 5-seed LOFO ensemble
        assert lofo_pool_y_ref is not None
        p_le = softmax(np.mean(np.stack(lofo_ens_lg, axis=0), axis=0), 1.0)
        ood_le = np.mean(np.stack(lofo_ens_zood, axis=0), axis=0)
        ben_le, unk_le = (lofo_pool_y_ref == 0), (lofo_pool_y_ref == UNKNOWN)
        t_le = _tune_on_val_for_cap(
            y_val=lofo_pool_y_ref,
            probs_val=p_le,
            scenario=cfg.cost_scenarios.S1,
            cap=min(budget, 0.015),
            ood_val=ood_le,
            require_normal_argmax=req_argmax,
            class_names=names,
        )
        v_le, _, f_le = _decide_compat(
            p_le,
            np.full(len(lofo_pool_y_ref), np.nan),
            [[] for _ in range(len(lofo_pool_y_ref))],
            float(t_le["theta"]),
            float(t_le["tau_m"]),
            ood_distance=ood_le,
            lambda_ood=float(t_le["lambda_ood"]),
            require_normal_argmax=req_argmax,
            class_names=names,
        )
        lofo_ens_5 = {
            "seeds": list(run_seeds),
            "known_macro_f1": round(
                float(known_macro_f1(lofo_pool_y_ref[: len(va_ws)], p_le[: len(va_ws)], n_cls)), 6
            ),
            "pooled_lofo_leakage": round(float((v_le[unk_le] == "normal").mean()), 6),
            "pooled_lofo_ood_auroc": round(float(roc_auc_score(unk_le.astype(int), ood_le)), 6),
            "benign_false_escalation": round(float((v_le[ben_le] != "normal").mean()), 6),
            "cost_s1_per_1000": round(
                float(cost_per_1000(cfg.cost_scenarios.S1, lofo_pool_y_ref, v_le, f_le)), 2
            ),
        }
        s2_keys = (
            "known_macro_f1",
            "pooled_lofo_leakage",
            "pooled_lofo_ood_auroc",
            "benign_false_escalation",
            "cost_s1_per_1000",
        )
        stage2_lofo_block = {
            "note": (
                "Zero-Stage-1-retrain 5-seed LOFO: Stage-2 fusion, Stage-1 kNN bank, calibration, and thresholds "
                "strictly exclude each held-out family; Stage-1 encoders stay frozen (compare with full_lofo_2seed "
                "where Stage-1 also excluded each held-out family)."
            ),
            "seeds": list(run_seeds),
            "n_unseen_pooled": int(unk_le.sum()),
            "summary": _summarize_spread(lofo_s2_records, s2_keys),
            "per_seed": lofo_s2_records,
            "m5_ensemble_5seed": lofo_ens_5,
        }

    # 4. H2: Full-System 3-Fold 0%-Host-Overlap CV across seeds (parallelized cleanly across CPU workers)
    h2_block: dict[str, object] | None = None
    if run_h2_cv:
        eff_h2_seeds = tuple(h2_seeds) if h2_seeds is not None else run_seeds
        h2_per_seed: list[dict[str, object]] = []
        existing_ms_path = cfg.paths.outputs / "eval" / "multiseed_pipeline.json"
        if reuse_existing_h2 and existing_ms_path.is_file():
            existing_ms = json.loads(existing_ms_path.read_text(encoding="utf-8"))
            existing_h2 = existing_ms.get("host_disjoint_full_system_h2") or {}
            if isinstance(existing_h2, dict) and existing_h2.get("per_seed"):
                h2_per_seed = list(existing_h2["per_seed"])
                eff_h2_seeds = tuple(int(r["seed"]) for r in h2_per_seed)
                logger.bind(seeds=len(h2_per_seed)).info(
                    "reusing existing H2 per_seed results while re-emitting split AUROC CSV columns & task-definition note"
                )
        if not h2_per_seed:
            worker_thr = max(2, min(8, (cfg.threads * 2) // max(min(h2_workers, len(eff_h2_seeds)), 1)))
            tasks = [
                (
                    int(s),
                    int(text_pool[i % len(text_pool)]),
                    3,
                    int(h2_conn_epochs),
                    int(h2_image_epochs),
                    int(h2_fusion_epochs),
                    int(worker_thr),
                )
                for i, s in enumerate(eff_h2_seeds)
            ]
            if h2_workers > 1 and len(tasks) > 1:
                with concurrent.futures.ProcessPoolExecutor(
                    max_workers=min(h2_workers, len(tasks))
                ) as pool_ex:
                    h2_per_seed = list(pool_ex.map(_run_h2_single_seed_worker, tasks))
            else:
                h2_per_seed = [_run_h2_single_seed_worker(t) for t in tasks]

        hd_metric_keys = (
            "multi_host_macro_f1",
            "pipeline_attack_recall",
            "pipeline_attack_leakage",
            "pipeline_benign_fpr",
            "attack_vs_benign_auroc",
            "ood_auroc_attack_vs_benign",
            "cost_s1_per_1000",
        )
        h2_summary: dict[str, object] = {}
        for sys_k in ("trilens_full", "conn_only", "calibrated_hgb", "raw_hgb"):
            recs = [r[sys_k] for r in h2_per_seed]  # type: ignore[misc]
            h2_summary[sys_k] = _summarize_spread(recs, hd_metric_keys)  # type: ignore[arg-type]
            for r_s in h2_per_seed:
                sr = r_s[sys_k]  # type: ignore[index]
                csv_rows.append(
                    {
                        "tier": "C_validation",
                        "regime": "host_disjoint_3fold_0pct_overlap",
                        "system": f"H2 {sys_k}",
                        "seed_label": str(r_s["seed"]),
                        "known_macro_f1": sr["multi_host_macro_f1"],  # type: ignore[index]
                        "unknown_to_normal_leakage": sr["pipeline_attack_leakage"],  # type: ignore[index]
                        "benign_false_escalation": sr["pipeline_benign_fpr"],  # type: ignore[index]
                        "ood_auroc_heldout": None,
                        "attack_vs_benign_auroc": sr["attack_vs_benign_auroc"],  # type: ignore[index]
                        "ood_knn_auroc": sr["ood_auroc_attack_vs_benign"],  # type: ignore[index]
                        "cost_s1_per_1000": sr["cost_s1_per_1000"],  # type: ignore[index]
                    }
                )
        tri_h2 = h2_summary.get("trilens_full") or {}
        conn_h2 = h2_summary.get("conn_only") or {}
        cal_h2 = h2_summary.get("calibrated_hgb") or {}
        knn_auc_val = float(
            ((tri_h2.get("ood_auroc_attack_vs_benign") or {}) if isinstance(tri_h2, dict) else {}).get("mean")
            or 0.0
        )
        tri_atk_auc = float(
            ((tri_h2.get("attack_vs_benign_auroc") or {}) if isinstance(tri_h2, dict) else {}).get("mean")
            or 0.0
        )
        conn_atk_auc = float(
            ((conn_h2.get("attack_vs_benign_auroc") or {}) if isinstance(conn_h2, dict) else {}).get("mean")
            or 0.0
        )
        cal_atk_auc = float(
            ((cal_h2.get("attack_vs_benign_auroc") or {}) if isinstance(cal_h2, dict) else {}).get("mean")
            or 0.0
        )
        h2_block = {
            "tier": "C_validation",
            "scope": "train+val strictly (0 report_test reads, 0 sealed_test reads, 0 UWF reads)",
            "train_eval_host_overlap": 0,
            "n_folds": 3,
            "families": list(MULTI_HOST_FAMILIES),
            "seeds": list(eff_h2_seeds),
            "fold_training_epochs": {
                "conn": h2_conn_epochs,
                "image": h2_image_epochs,
                "fusion": h2_fusion_epochs,
            },
            "ood_knn_task_definition_note": (
                "H2 evaluates held-out hosts of KNOWN attack families (scanning/ddos/password) while fitting Deep kNN "
                "on ALL known training classes (benign + known attacks). Well-generalizing known attacks sit close to "
                f"known-attack clusters in the kNN bank, so kNN distance AUROC ({knn_auc_val:.3f}) reflects task-definition "
                f"mismatch rather than OOD failure. Use attack_vs_benign_auroc (1 - P(normal): {tri_atk_auc:.3f} for TriLens, "
                f"{conn_atk_auc:.3f} for Conn-only, {cal_atk_auc:.3f} for Calibrated HGB) for known-family attack-vs-benign "
                "separation; both columns are split cleanly in multiseed_pipeline.csv."
            ),
            "summary": h2_summary,
            "per_seed": h2_per_seed,
        }

    # Summarize 5-seed spread on val and report_test
    metric_keys_all = (
        "known_macro_f1",
        "unknown_to_normal_leakage",
        "benign_false_escalation",
        "heldout_service_false_escalation",
        "unknown_named_as_known_family",
        "known_attack_missed",
        "ood_auroc_heldout",
        "attack_vs_benign_auroc",
        "ood_knn_auroc",
        "cost_s1_per_1000",
        "cost_s0_per_1000",
        "escalations_per_1000",
        "ece_equal_width",
        "nll",
        "brier_score",
    )
    payload = stamp(
        cfg,
        seeds=list(run_seeds),
        text_seeds_cycled=list(text_pool),
        val_5seed={
            "tier": "C_validation",
            "summary": _summarize_spread(val_records, metric_keys_all),
            "released_seed101_lofo_thresholds": released_ref_val,
            "m5_ensemble_5seed": m5_val,
            "per_seed": val_records,
        },
        report_test_5seed={
            "tier": "B_reused_dev",
            "summary": _summarize_spread(test_records, metric_keys_all),
            "released_seed101_lofo_thresholds": released_ref_test,
            "m5_ensemble_5seed": m5_test,
            "m5_ensemble_thresholds": ens_params,
            "per_seed": test_records,
        },
        lofo_multiseed={
            "tier": "C_validation",
            "full_lofo_2seed": full_lofo_2seed,
            "stage2_knn_lofo_5seed": stage2_lofo_block,
            "hgb_lofo_5seed": hgb_lofo_5seed,
        },
        host_disjoint_full_system_h2=h2_block,
    )

    out_dir = cfg.paths.outputs / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "multiseed_pipeline.json", payload)
    csv_path = out_dir / "multiseed_pipeline.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=MULTISEED_CSV_COLUMNS, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        for r in csv_rows:
            w.writerow(r)

    logger.bind(
        seeds=len(run_seeds),
        test_f1_mean=payload["report_test_5seed"]["summary"]["known_macro_f1"]["mean"],  # type: ignore[index]
        m5_test_s1=m5_test["cost_s1_per_1000"],
    ).info("C4 multiseed + M5 ensemble + H2 host-disjoint full-system CV written")
    return payload
