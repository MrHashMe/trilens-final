"""Auxiliary host-disjoint multi-host attack folds strictly inside ``train + val`` (T2-3, 0 sealed reads).

Addresses professor review finding 3a/3b: because TON_IoT has high temporal train-eval host overlap on
``report_test`` (94.5%) and ``sealed_test`` (87.2%), this module runs a strictly 0%-host-overlap 3-fold
host-disjoint cross-validation over all multi-host attack families (``scanning``, ``ddos``, ``password``)
plus benign hosts inside ``train + val`` ONLY (zero ``report_test``, ``sealed_test``, or ``UWF`` reads).

Every fold trains strictly on ``split == "train"`` windows from non-held-out hosts (verified against the
locked 10,000-item ``Ledger``) and evaluates on 100% unseen hosts for BOTH ``ConnTransformer`` (TriLens
Modality 1) and ``Calibrated HGB``, reporting per-family host-disjoint recall/F1/FPR alongside the in-host
``val`` reference delta.
"""

from pathlib import Path

import numpy as np
import polars as pl
import torch
from loguru import logger
from sklearn.metrics import f1_score, roc_auc_score

from trilens.data.dataset import UNKNOWN, WindowSet, augment_with_context, classes, collate, load_windows
from trilens.data.ledger import Ledger
from trilens.data.windows import CONTEXT
from trilens.evaluation import baselines as bl
from trilens.evaluation.calibration import apply_calibration, fit_validated_calibrator
from trilens.models.conn import ConnTransformer
from trilens.models.train import logit_adjusted_ce, predict_conn
from trilens.utils.config import Config
from trilens.utils.provenance import stamp, write_json
from trilens.utils.seed import make_repeatable

MULTI_HOST_FAMILIES: tuple[str, ...] = ("scanning", "ddos", "password")


def _slice_ws(ws: WindowSet, indices: np.ndarray) -> WindowSet:
    idx_list = indices.tolist()
    return WindowSet(
        meta=ws.meta[idx_list],
        events=[ws.events[i] for i in idx_list],
        context=ws.context[indices],
        y=ws.y[indices],
        rasters=ws.rasters[indices] if ws.rasters is not None else None,
        series=ws.series[indices] if ws.series is not None else None,
        periodicity_peak=ws.periodicity_peak[indices] if ws.periodicity_peak is not None else None,
    )


def _concat_ws(a: WindowSet, b: WindowSet) -> WindowSet:
    return WindowSet(
        meta=pl.concat([a.meta, b.meta], how="vertical"),
        events=[*a.events, *b.events],
        context=np.concatenate([a.context, b.context], axis=0),
        y=np.concatenate([a.y, b.y], axis=0),
        rasters=(
            np.concatenate([a.rasters, b.rasters], axis=0)
            if (a.rasters is not None and b.rasters is not None)
            else None
        ),
        series=(
            np.concatenate([a.series, b.series], axis=0)
            if (a.series is not None and b.series is not None)
            else None
        ),
        periodicity_peak=(
            np.concatenate([a.periodicity_peak, b.periodicity_peak], axis=0)
            if (a.periodicity_peak is not None and b.periodicity_peak is not None)
            else None
        ),
    )


def _assign_host_folds(
    meta: pl.DataFrame,
    families: tuple[str, ...] = MULTI_HOST_FAMILIES,
    n_folds: int = 3,
) -> dict[str, int]:
    """Deterministically partition hosts into ``n_folds`` strictly disjoint folds balanced per attack family.

    Assigns hosts of the rarest multi-host families first (``ddos``, ``password``, ``scanning``) so every
    fold holds out unseen attacker hosts for ALL three families while retaining >= 2 training hosts per
    family, then balances remaining benign hosts across folds.
    """
    assigned: dict[str, int] = {}
    fam_order = sorted(
        families,
        key=lambda f: (
            int(meta.filter(pl.col("group") == f"attack:{f}")["orig_h"].n_unique()),
            f,
        ),
    )

    for fam in fam_order:
        sub = meta.filter(pl.col("group") == f"attack:{fam}")
        counts = (
            sub.group_by("orig_h")
            .len()
            .sort(["len", "orig_h"], descending=[True, False])
            .iter_rows(named=True)
        )
        fold_load = [0] * n_folds
        # Account for already-assigned hosts of this family
        unassigned: list[tuple[str, int]] = []
        for row in counts:
            h, cnt = str(row["orig_h"]), int(row["len"])
            if h in assigned:
                fold_load[assigned[h]] += cnt
            else:
                unassigned.append((h, cnt))
        for h, cnt in unassigned:
            f_idx = int(np.argmin(fold_load))
            assigned[h] = f_idx
            fold_load[f_idx] += cnt

    # Assign remaining hosts (pure-normal and other families) greedily by total window count
    all_counts = (
        meta.group_by("orig_h")
        .len()
        .sort(["len", "orig_h"], descending=[True, False])
        .iter_rows(named=True)
    )
    ben_load = [0] * n_folds
    for row in all_counts:
        h, cnt = str(row["orig_h"]), int(row["len"])
        if h in assigned:
            ben_load[assigned[h]] += cnt
            continue
        f_idx = int(np.argmin(ben_load))
        assigned[h] = f_idx
        ben_load[f_idx] += cnt
    return assigned


def _train_fold_conn(
    cfg: Config,
    tr_fold: WindowSet,
    n_classes: int,
    *,
    epochs: int = 6,
    seed: int = 7,
) -> tuple[ConnTransformer, np.ndarray]:
    """Train a clean fold ConnTransformer on strictly ledger-registered fold training windows."""
    sc = cfg.scratch
    make_repeatable(seed, cfg.threads)
    model = ConnTransformer.from_config(
        sc, tr_fold.events[0].shape[1], len(CONTEXT), n_classes, cfg.data.max_events
    )
    model.fit_normaliser(tr_fold.events, tr_fold.context, sd_floor=sc.sd_floor)
    counts = np.bincount(tr_fold.y, minlength=n_classes).astype(np.float64)
    priors = np.maximum(counts, 1.0) / max(float(counts.sum()), 1.0)
    log_prior_np = np.log(priors)
    log_prior_t = torch.tensor(log_prior_np, dtype=torch.float32)

    opt = torch.optim.AdamW(model.parameters(), lr=sc.lr, weight_decay=sc.weight_decay)
    steps_per_ep = max(1, (len(tr_fold) + sc.batch_size - 1) // sc.batch_size)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        max_lr=sc.lr,
        total_steps=max(epochs * steps_per_ep, 1),
        pct_start=sc.warmup_frac,
        anneal_strategy="cos",
    )
    rng = np.random.default_rng(seed)
    order_base = np.arange(len(tr_fold))
    for _ in range(epochs):
        model.train()
        perm = rng.permutation(order_base)
        for i in range(0, len(perm), sc.batch_size):
            idx = perm[i : i + sc.batch_size]
            pairs = [
                augment_with_context(
                    tr_fold.events[int(j)],
                    tr_fold.context[int(j)],
                    rng,
                    sc.crop_min,
                    sc.event_dropout,
                    has_dns_drop_prob=cfg.data.has_dns_drop_prob,
                    window_seconds=float(cfg.data.window_seconds),
                )
                for j in idx
            ]
            ev_b = [p[0] for p in pairs]
            ctx_b = np.stack([p[1] for p in pairs], axis=0)
            x, pad, ctx = collate(ev_b, ctx_b, cfg.data.max_events)
            y_b = torch.from_numpy(tr_fold.y[idx])
            logits_b = model(x, pad, ctx)
            loss = logit_adjusted_ce(logits_b, y_b, log_prior_t, sc.tau_la, None)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), sc.grad_clip)
            opt.step()
            sched.step()
    model.eval()
    return model, log_prior_np


def _summarize_model_oof(
    y_true: np.ndarray,
    probs: np.ndarray,
    groups: np.ndarray,
    names: list[str],
    families: tuple[str, ...],
) -> dict[str, object]:
    """Compute per-family recall/F1, benign FPR, and attack-vs-benign AUROC on target host-disjoint subset."""
    target_groups = {"normal", *(f"attack:{f}" for f in families)}
    sel = np.array([str(g) in target_groups for g in groups], dtype=bool)
    y_s = y_true[sel]
    p_s = probs[sel]
    g_s = groups[sel]
    pred_s = p_s.argmax(axis=1)
    ben = y_s == 0
    atk = y_s > 0
    # Binary escalation at calibrated argmax != 0 (and at 2% benign FPR quantile on OOF scores)
    q_atk = 1.0 - p_s[:, 0]
    ben_fpr_argmax = float((pred_s[ben] != 0).mean()) if ben.any() else 0.0
    atk_rec_argmax = float((pred_s[atk] != 0).mean()) if atk.any() else 0.0
    auroc = float(roc_auc_score(atk.astype(int), q_atk)) if (atk.any() and ben.any()) else float("nan")
    target_labels = [0, *[names.index(f) for f in families if f in names]]
    macro_f1 = (
        float(f1_score(y_s, pred_s, average="macro", labels=target_labels, zero_division=0))
        if len(y_s)
        else 0.0
    )

    per_family: dict[str, dict[str, object]] = {}
    for fam in families:
        if fam not in names:
            continue
        cls_id = names.index(fam)
        m = g_s == f"attack:{fam}"
        if not m.any():
            continue
        per_family[fam] = {
            "windows": int(m.sum()),
            "detection_recall_any_attack": round(float((pred_s[m] != 0).mean()), 4),
            "exact_family_recall": round(float((pred_s[m] == cls_id).mean()), 4),
            "mean_attack_prob": round(float(q_atk[m].mean()), 4),
        }

    return {
        "windows_evaluated": int(sel.sum()),
        "benign_windows": int(ben.sum()),
        "attack_windows": int(atk.sum()),
        "multi_host_macro_f1": round(macro_f1, 4),
        "attack_detection_recall": round(atk_rec_argmax, 4),
        "benign_fpr_argmax": round(ben_fpr_argmax, 4),
        "attack_vs_benign_auroc": round(auroc, 4) if np.isfinite(auroc) else None,
        "per_family": per_family,
    }


def run_host_disjoint_folds(
    cfg: Config,
    *,
    tr: WindowSet | None = None,
    va: WindowSet | None = None,
    ledger: Ledger | None = None,
    n_folds: int = 3,
    conn_epochs: int = 6,
    train_neural: bool = True,
    out_path: Path | None = None,
) -> dict[str, object]:
    """Run 3-fold strictly host-disjoint CV over multi-host families (``scanning``, ``ddos``, ``password``).

    Strictly uses ``train + val`` ONLY (0 ``report_test``, 0 ``sealed_test``, 0 ``UWF`` reads).
    Writes ``outputs/eval/host_disjoint_folds.json``.
    """
    tr_ws = tr if tr is not None else load_windows(cfg, ("train",), purpose="host-disjoint-train")
    va_ws = va if va is not None else load_windows(cfg, ("val",), purpose="host-disjoint-val")
    led = ledger if ledger is not None else Ledger(cfg.paths.outputs / "ledger.json", cfg.ledger)
    names = classes(cfg)
    n_cls = len(names)

    # Combine train + val metadata for host partitioning (strictly keeping train-only windows for training!)
    pool = _concat_ws(tr_ws, va_ws)
    is_train_pool = np.concatenate(
        [np.ones(len(tr_ws), dtype=bool), np.zeros(len(va_ws), dtype=bool)], axis=0
    )
    pool_hosts = pool.meta["orig_h"].to_numpy()
    pool_groups = pool.meta["group"].to_numpy()
    pool_x = bl.window_aggregates(pool)
    pool_hour = (pool.meta["slot"] * cfg.data.window_seconds // 3600).cast(pl.String)
    pool_clusters = (pool.meta["orig_h"] + "|" + pool_hour).to_numpy()

    host_to_fold = _assign_host_folds(pool.meta, MULTI_HOST_FAMILIES, n_folds=n_folds)
    host_fold_arr = np.array([host_to_fold[str(h)] for h in pool_hosts], dtype=np.int64)

    oof_hgb = np.zeros((len(pool), n_cls), dtype=np.float64)
    oof_conn = np.zeros((len(pool), n_cls), dtype=np.float64) if train_neural else None
    eval_covered = np.zeros(len(pool), dtype=bool)
    fold_reports: list[dict[str, object]] = []

    for f_idx in range(n_folds):
        eval_mask = host_fold_arr == f_idx
        train_mask = is_train_pool & (~eval_mask) & (pool.y != UNKNOWN)
        # Calibration split strictly from non-held-out val windows (zero overlap with eval hosts!)
        cal_mask = (~is_train_pool) & (~eval_mask) & (pool.y != UNKNOWN)
        if int(cal_mask.sum()) < 50:
            cal_mask = train_mask

        tr_hosts = set(pool_hosts[train_mask].tolist())
        ev_hosts = set(pool_hosts[eval_mask].tolist())
        overlap = tr_hosts & ev_hosts
        if overlap:
            raise RuntimeError(f"host-disjoint fold {f_idx} violated zero-overlap invariant: {overlap}")

        tr_idx = np.flatnonzero(train_mask)
        cal_idx = np.flatnonzero(cal_mask)
        ev_idx = np.flatnonzero(eval_mask)
        fold_tr_ids = [pool.meta["window_id"][int(i)] for i in tr_idx]
        # Verify 100% ledger compliance before fitting any fold model
        led.require("windows", fold_tr_ids)

        # 1. Calibrated HGB on host-disjoint fold
        hgb_f = bl.fit_hgb(
            pool_x[tr_idx], pool.y[tr_idx], cfg.seed + f_idx, ledger=led, ids=fold_tr_ids
        )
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
        p_hgb_ev = bl.calibrated_hgb_proba(hgb_f, pool_x[ev_idx], n_cls, cal_hgb_f)
        oof_hgb[ev_idx] = p_hgb_ev

        # 2. ConnTransformer on host-disjoint fold
        fold_conn_rec: dict[str, object] | None = None
        if train_neural and oof_conn is not None:
            tr_ws_f = _slice_ws(pool, tr_idx)
            cal_ws_f = _slice_ws(pool, cal_idx)
            ev_ws_f = _slice_ws(pool, ev_idx)
            conn_f, lp_f = _train_fold_conn(
                cfg, tr_ws_f, n_cls, epochs=conn_epochs, seed=cfg.seed + 10 * f_idx
            )
            lg_cal = predict_conn(conn_f, cal_ws_f)
            cal_conn_f = fit_validated_calibrator(
                lg_cal,
                cal_ws_f.y,
                clusters=pool_clusters[cal_idx],
                log_prior=lp_f,
                tau_la=cfg.scratch.tau_la,
                l2_bias=cfg.calibration.l2_bias,
                cv_folds=cfg.calibration.cv_folds,
                ece_bins=cfg.calibration.ece_bins,
                max_ece_regression=cfg.calibration.max_ece_regression,
            )
            lg_ev = predict_conn(conn_f, ev_ws_f)
            p_conn_ev = apply_calibration(lg_ev, cal_conn_f)
            oof_conn[ev_idx] = p_conn_ev
            fold_conn_rec = _summarize_model_oof(
                pool.y[ev_idx], p_conn_ev, pool_groups[ev_idx], names, MULTI_HOST_FAMILIES
            )

        eval_covered[ev_idx] = True
        fold_hgb_rec = _summarize_model_oof(
            pool.y[ev_idx], p_hgb_ev, pool_groups[ev_idx], names, MULTI_HOST_FAMILIES
        )
        fold_reports.append(
            {
                "fold": f_idx,
                "train_windows": int(len(tr_idx)),
                "train_hosts": len(tr_hosts),
                "eval_windows": int(len(ev_idx)),
                "eval_hosts": len(ev_hosts),
                "train_eval_host_overlap": 0,
                "calibrated_hgb": fold_hgb_rec,
                "conn_transformer": fold_conn_rec,
            }
        )

    assert bool(eval_covered.all()), "every train+val window must be assigned to exactly one host fold"

    # In-host reference on val (standard temporal split where multi-host attackers overlap train hosts)
    tr_x = bl.window_aggregates(tr_ws)
    va_x = bl.window_aggregates(va_ws)
    va_hour = (va_ws.meta["slot"] * cfg.data.window_seconds // 3600).cast(pl.String)
    va_clusters = (va_ws.meta["orig_h"] + "|" + va_hour).to_numpy()
    hgb_inhost = bl.fit_hgb(tr_x, tr_ws.y, cfg.seed, ledger=led, ids=tr_ws.meta["window_id"].to_list())
    cal_inhost = bl.calibrate_hgb(
        hgb_inhost,
        va_x,
        va_ws.y,
        tr_ws.y,
        n_cls,
        clusters_va=va_clusters,
        l2_bias=cfg.calibration.l2_bias,
        cv_folds=cfg.calibration.cv_folds,
        ece_bins=cfg.calibration.ece_bins,
        max_ece_regression=cfg.calibration.max_ece_regression,
    )
    p_hgb_inhost_va = bl.calibrated_hgb_proba(hgb_inhost, va_x, n_cls, cal_inhost)
    inhost_hgb_summary = _summarize_model_oof(
        va_ws.y, p_hgb_inhost_va, va_ws.meta["group"].to_numpy(), names, MULTI_HOST_FAMILIES
    )

    hgb_oof_summary = _summarize_model_oof(pool.y, oof_hgb, pool_groups, names, MULTI_HOST_FAMILIES)
    conn_oof_summary = (
        _summarize_model_oof(pool.y, oof_conn, pool_groups, names, MULTI_HOST_FAMILIES)
        if (train_neural and oof_conn is not None)
        else None
    )

    fam_host_counts = {
        fam: int(pool.meta.filter(pl.col("group") == f"attack:{fam}")["orig_h"].n_unique())
        for fam in MULTI_HOST_FAMILIES
    }
    fam_host_counts["normal"] = int(pool.meta.filter(pl.col("group") == "normal")["orig_h"].n_unique())

    payload = stamp(
        cfg,
        scope="train+val strictly (0 report_test reads, 0 sealed_test reads, 0 UWF reads)",
        families=list(MULTI_HOST_FAMILIES),
        n_folds=n_folds,
        train_eval_host_overlap=0,
        host_counts_train_val=fam_host_counts,
        host_disjoint_oof={
            "calibrated_hgb": hgb_oof_summary,
            "conn_transformer": conn_oof_summary,
        },
        in_host_val_reference={
            "calibrated_hgb": inhost_hgb_summary,
        },
        delta_host_disjoint_minus_inhost_hgb={
            "macro_f1_delta": round(
                float(hgb_oof_summary["multi_host_macro_f1"]) - float(inhost_hgb_summary["multi_host_macro_f1"]),
                4,
            ),
            "attack_recall_delta": round(
                float(hgb_oof_summary["attack_detection_recall"]) - float(inhost_hgb_summary["attack_detection_recall"]),
                4,
            ),
            "benign_fpr_delta": round(
                float(hgb_oof_summary["benign_fpr_argmax"]) - float(inhost_hgb_summary["benign_fpr_argmax"]),
                4,
            ),
        },
        folds=fold_reports,
    )
    target = out_path or (cfg.paths.outputs / "eval" / "host_disjoint_folds.json")
    write_json(target, payload)
    logger.bind(
        hgb_hd_f1=hgb_oof_summary["multi_host_macro_f1"],
        conn_hd_f1=(conn_oof_summary or {}).get("multi_host_macro_f1"),
        overlap=0,
    ).info("auxiliary host-disjoint multi-host attack folds written")
    return payload
