"""Ablation suite A0-A11 and Controlled C2/DGA Beacon Injection Benchmark (Spec §7.1).

Evaluates every architectural component offline against ``report_test`` and the controlled ``A11``
beacon injection benchmark:
- A0: Full TriLens (Conn + Image + Text + Decoupled Fusion + Dual-Mode kNN + Split Disagreement + Rules + Tier-1)
- A1: Drop View 3 (TrafficImageCNN)
- A2: Drop View 2 (ModernBERT+LoRA Text)
- A3: Drop View 1 (ConnTransformer)
- A4: Joint co-adapted fusion (post-fusion per-view heads) vs Decoupled Fusion (unseen disagreement AUROC)
- A5: Disable pre-fusion split disagreement (D_traffic / D_text)
- A6: OOD scoring (Dual-Mode kNN z_fused vs Stage-1 [z_conn||z_img] kNN vs Energy vs MSP vs Mahalanobis)
      on BOTH standard ``report_test`` and ``R2`` 100% string blackout
- A7: No SSL pretraining (conn_nossl / image_nossl)
- A8: Text adaptation (LoRA r=16 vs LoRA r=4 vs Frozen ModernBERT + Linear Head)
- A9: Tier-0 Rules Off
- A10: Tier-1 Gate Off (verifying 0.0 recall drop on A11 C2 beacons)
- A11: Controlled C2/DGA Beacon Injection Benchmark (50 benign val windows + held-out test DGA/SQLi + 3x 90+-4s TLS 1.3)
"""

import copy
import csv
import inspect
import json
from pathlib import Path

import numpy as np
import polars as pl
import torch
from loguru import logger
from safetensors.torch import load_file
from sklearn.metrics import f1_score, roc_auc_score

from trilens.data.dataset import UNKNOWN, WindowSet, classes, load_windows, window_set
from trilens.data.schema import CANONICAL
from trilens.data.windows import build_windows_with_images
from trilens.evaluation.calibration import apply_calibration, fit_validated_calibrator
from trilens.evaluation.costs import window_costs_v2
from trilens.evaluation.metrics import (
    benign_false_escalation,
    known_macro_f1,
    ood_auroc,
    unknown_to_normal_leakage,
)
from trilens.evaluation.scoring import ScoredBatch, score_window_set
from trilens.models.conn import ConnTransformer
from trilens.models.fusion import JointFusionAblation
from trilens.models.image import TrafficImageCNN
from trilens.models.ood import DeepKNN, MahalanobisOOD, energy_score, msp_score, stage1_concat_embeddings
from trilens.models.text import (
    TEXT_EMBED_DIM,
    StringLRUCache,
    load_base,
    load_lora,
    load_tokenizer,
    score_and_embed_strings,
)
from trilens.pipeline.triage import (
    Scorer,
    Thresholds,
    apply_calibrated_logits,
    load_thresholds,
    prior_adjusted_logits,
    traffic_disagreement,
)
from trilens.utils.config import Config
from trilens.utils.provenance import stamp, write_json

ABLATION_COLUMNS = [
    "ablation_id",
    "variant",
    "known_macro_f1",
    "unknown_to_normal_leakage",
    "benign_false_escalation",
    "ood_auroc_heldout",
    "cost_s1_per_1000",
    "cost_s0_per_1000",
    "a11_beacon_recall",
    "disagreement_unseen_auroc",
    "r2_blackout_ood_auroc",
    "string_test_auroc",
    "status",
]


def _safe_auroc(y_true: np.ndarray, scores: np.ndarray) -> float:
    mask = np.isfinite(scores)
    y_m = y_true[mask]
    s_m = scores[mask]
    if len(y_m) == 0 or len(np.unique(y_m)) < 2:
        return float("nan")
    return float(roc_auc_score(y_m, s_m))


def _row_metrics(
    ablation_id: str,
    variant: str,
    ws: WindowSet,
    scored: ScoredBatch,
    cfg: Config,
    n_classes: int,
    *,
    ood_scores: np.ndarray | None = None,
    a11_recall: float = float("nan"),
    disagreement_auroc: float | None = None,
    r2_ood_auroc: float = float("nan"),
    string_test_auroc: float = float("nan"),
    status: str = "ok",
) -> dict[str, object]:
    y = ws.y
    is_unseen = (y == UNKNOWN).astype(np.int64)
    ood_vec = scored.ood_distance if ood_scores is None else ood_scores
    s1 = float(window_costs_v2(cfg.cost_scenarios.S1, y, scored.verdict, scored.family).mean() * 1000.0)
    s0 = float(window_costs_v2(cfg.cost_scenarios.S0, y, scored.verdict, scored.family).mean() * 1000.0)
    dis_auc = (
        float(disagreement_auroc)
        if disagreement_auroc is not None
        else _safe_auroc(is_unseen, scored.d_traffic)
    )
    return {
        "ablation_id": ablation_id,
        "variant": variant,
        "known_macro_f1": round(float(known_macro_f1(y, scored.probs_fused, n_classes)), 4),
        "unknown_to_normal_leakage": round(float(unknown_to_normal_leakage(y, scored.verdict)), 4),
        "benign_false_escalation": round(float(benign_false_escalation(y, scored.verdict)), 4),
        "ood_auroc_heldout": round(float(ood_auroc(y, ood_vec)), 4),
        "cost_s1_per_1000": round(s1, 2),
        "cost_s0_per_1000": round(s0, 2),
        "a11_beacon_recall": round(float(a11_recall), 4) if np.isfinite(a11_recall) else float("nan"),
        "disagreement_unseen_auroc": round(dis_auc, 4) if np.isfinite(dis_auc) else float("nan"),
        "r2_blackout_ood_auroc": round(float(r2_ood_auroc), 4) if np.isfinite(r2_ood_auroc) else float("nan"),
        "string_test_auroc": round(float(string_test_auroc), 4)
        if np.isfinite(string_test_auroc)
        else float("nan"),
        "status": status,
    }


def _missing_row(ablation_id: str, variant: str, reason: str) -> dict[str, object]:
    return {
        "ablation_id": ablation_id,
        "variant": variant,
        "known_macro_f1": float("nan"),
        "unknown_to_normal_leakage": float("nan"),
        "benign_false_escalation": float("nan"),
        "ood_auroc_heldout": float("nan"),
        "cost_s1_per_1000": float("nan"),
        "cost_s0_per_1000": float("nan"),
        "a11_beacon_recall": float("nan"),
        "disagreement_unseen_auroc": float("nan"),
        "r2_blackout_ood_auroc": float("nan"),
        "string_test_auroc": float("nan"),
        "status": reason,
    }


def _canonical_beacon_row(
    orig_h: str,
    ts: float,
    uid: str,
    *,
    dns_query: str | None = None,
    http_uri: str | None = None,
    user_agent: str | None = None,
    sni: str | None = None,
) -> dict[str, object]:
    """Create one short TLS 1.3 / C2 beacon canonical Zeek row."""
    row: dict[str, object] = dict.fromkeys(CANONICAL, None)
    row.update(
        {
            "ts": float(ts),
            "uid": uid,
            "orig_h": orig_h,
            "orig_p": 51000,
            "resp_h": "198.51.100.77",
            "resp_p": 443,
            "proto": "tcp",
            "service": "ssl",
            "duration": 0.12,
            "orig_bytes": 220,
            "resp_bytes": 180,
            "conn_state": "SF",
            "missed_bytes": 0,
            "orig_pkts": 4,
            "orig_ip_bytes": 428,
            "resp_pkts": 4,
            "resp_ip_bytes": 388,
            "local_orig": True,
            "local_resp": False,
            "has_dns": dns_query is not None,
            "dns_query": dns_query,
            "has_http": http_uri is not None or user_agent is not None,
            "http_uri": http_uri,
            "http_user_agent": user_agent,
            "has_ssl": True,
            "ssl_version": "TLSv13",
            "ssl_resumed": False,
            "ssl_established": True,
            "ssl_server_name": sni or dns_query,
            "has_weird": False,
            "label": 1,
            "family": "c2_beacon",
        }
    )
    return row


def build_a11_beacon_benchmark(
    cfg: Config,
    va: WindowSet,
    *,
    n_windows: int = 50,
    jitter_s: float = 4.0,
    seed: int = 7,
) -> WindowSet:
    """Construct the A11 Controlled C2/DGA Beacon Injection Benchmark (Spec §7.1).

    Takes ``n_windows`` benign validation windows, loads their canonical rows from ``events.parquet``,
    injects 3 short TLS 1.3 sessions spaced at ``90 +/- jitter_s`` seconds carrying a held-out ``test``-split
    UMUDGA DGA or SQLi string (NEVER train/val strings), and rebuilds both Conn sequences and View 3 images
    through ``build_windows_with_images``.
    """
    rng = np.random.default_rng(seed)
    benign_meta = va.meta.filter(pl.col("category") == "normal").sort("window_id")
    if benign_meta.height == 0:
        raise RuntimeError("no benign validation windows available for A11 benchmark")
    k = min(n_windows, benign_meta.height)
    pick_idx = rng.choice(benign_meta.height, size=k, replace=False)
    pick_idx.sort()
    chosen_meta = benign_meta[pick_idx.tolist()]
    chosen_wids = chosen_meta["window_id"].to_list()

    # Load held-out TEST malicious strings (strictly outside train/val)
    s_path = cfg.paths.processed / "strings.parquet"
    if s_path.is_file():
        ss = pl.read_parquet(s_path).filter((pl.col("split") == "test") & (pl.col("label") == 1))
        dga_or_uri = ss.filter(
            pl.col("text").str.starts_with("[dns] ") | pl.col("text").str.starts_with("[uri] ")
        )["text"].to_list()
        if not dga_or_uri:
            dga_or_uri = ss["text"].to_list()
    else:
        dga_or_uri = [f"[dns] c2-beacon-{i:03d}.qxjzvkwm.xyz" for i in range(k)]

    ev_path = cfg.paths.processed / "events.parquet"
    base_ev = (
        pl.scan_parquet(ev_path)
        .filter(pl.col("window_id").is_in(chosen_wids))
        .select([c for c in CANONICAL])
        .collect()
    )

    injected_rows: list[dict[str, object]] = []
    w_sec = cfg.data.window_seconds
    for i, row in enumerate(chosen_meta.iter_rows(named=True)):
        orig_h = str(row["orig_h"])
        slot = int(row["slot"])
        t0 = float(slot * w_sec) + float(rng.uniform(12.0, 28.0))
        j1 = float(rng.uniform(-jitter_s, jitter_s))
        j2 = float(rng.uniform(-jitter_s, jitter_s))
        times = [t0, t0 + 90.0 + j1, t0 + 180.0 + j2]

        raw_str = str(dga_or_uri[i % len(dga_or_uri)])
        dns_q: str | None = None
        http_u: str | None = None
        ua_s: str | None = None
        if raw_str.startswith("[dns] "):
            dns_q = raw_str[6:].strip()
        elif raw_str.startswith("[uri] "):
            http_u = raw_str[6:].strip()
        elif raw_str.startswith("[ua] "):
            ua_s = raw_str[5:].strip()
        else:
            dns_q = raw_str.strip()

        for b_idx, ts_val in enumerate(times):
            ts_clamped = min(float((slot + 1) * w_sec) - 0.5, max(float(slot * w_sec) + 0.5, ts_val))
            injected_rows.append(
                _canonical_beacon_row(
                    orig_h=orig_h,
                    ts=ts_clamped,
                    uid=f"a11_{i}_{b_idx}",
                    dns_query=dns_q if b_idx == 0 else None,
                    http_uri=http_u if b_idx == 0 else None,
                    user_agent=ua_s if b_idx == 0 else None,
                    sni=dns_q,
                )
            )

    inj_df = pl.DataFrame(injected_rows, schema=CANONICAL)
    merged = pl.concat([base_ev, inj_df], how="vertical")
    w_inj, ev_inj, imgs_inj = build_windows_with_images(merged, cfg.data)
    y_inj = np.full(w_inj.height, UNKNOWN, dtype=np.int64)
    return window_set(
        w_inj,
        ev_inj,
        cfg.data.local_networks,
        y_inj,
        rasters=imgs_inj.rasters,
        series=imgs_inj.series,
        periodicity_peak=imgs_inj.periodicity_peak,
    )


def _a11_recall(scorer: Scorer, a11_ws: WindowSet, th: Thresholds, cfg: Config, **kwargs: object) -> float:
    sb = score_window_set(scorer, a11_ws, th, cfg, **kwargs)  # type: ignore[arg-type]
    return float((sb.verdict != "normal").mean()) if len(a11_ws) else float("nan")


def _clone_scorer(
    scorer: Scorer,
    *,
    conn: ConnTransformer | None = None,
    image: TrafficImageCNN | None = None,
    text: torch.nn.Module | None = None,
) -> Scorer:
    """Shallow-copy a Scorer swapping one or more Stage-1 models with a fresh LRU cache."""
    cloned = copy.copy(scorer)
    if conn is not None:
        cloned.conn = conn
    if image is not None:
        cloned.image = image
    if text is not None:
        cloned.text = text
    cloned.lru_cache = StringLRUCache(maxsize=scorer.lru_cache.maxsize)
    return cloned


def _eval_string_model_auroc(
    model: torch.nn.Module,
    tok: object,
    ss_test: pl.DataFrame,
    max_length: int,
    *,
    frozen_head: torch.nn.Linear | None = None,
) -> tuple[float, float]:
    texts = ss_test["text"].to_list()
    y = ss_test["label"].to_numpy()
    raw_logits, cls_emb = score_and_embed_strings(model, tok, texts, max_length)  # type: ignore[arg-type]
    if frozen_head is not None:
        with torch.inference_mode():
            lg = frozen_head(torch.from_numpy(cls_emb)).numpy()
        scores = 1.0 / (1.0 + np.exp(-np.clip(lg[:, 1] - lg[:, 0], -40.0, 40.0)))
    else:
        scores = 1.0 / (1.0 + np.exp(-np.clip(raw_logits, -40.0, 40.0)))
    auroc = float(roc_auc_score(y, scores)) if len(np.unique(y)) == 2 else float("nan")
    f1 = float(f1_score(y, (scores >= 0.5).astype(int), zero_division=0))
    return auroc, f1


def _run_a4_joint_fusion(
    cfg: Config,
    scorer: Scorer,
    th: Thresholds,
    va: WindowSet,
    base_va: ScoredBatch,
    te: WindowSet,
    base_te: ScoredBatch,
    n_classes: int,
) -> dict[str, object]:
    ckpt = cfg.paths.checkpoints / "ablations" / "joint_fusion.safetensors"
    if not ckpt.is_file() or not ckpt.with_suffix(".json").is_file():
        return _missing_row("A4", "Joint Fusion (post-fusion per-view heads)", "checkpoint_missing")

    meta = json.loads(ckpt.with_suffix(".json").read_text(encoding="utf-8"))
    arch = meta["arch"]
    jmod = JointFusionAblation(
        d_conn=int(arch["d_conn"]),
        d_text_raw=int(arch["d_text_raw"]),
        d_img=int(arch["d_img"]),
        d_model=int(arch["d_model"]),
        n_classes=int(arch["n_classes"]),
    )
    jmod.load_state_dict(load_file(str(ckpt)), strict=True)
    jmod.eval()

    cal_base = {
        "tau_la": meta.get("tau_la", 0.0),
        "log_prior": meta.get("log_prior"),
        "temperature": th.temperature,
    }

    def _raw_logits(ws_sub: WindowSet, sb_sub: ScoredBatch) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        n = len(ws_sub)
        z_img = (
            sb_sub.z_img if sb_sub.z_img is not None else np.zeros((n, int(arch["d_img"])), dtype=np.float32)
        )
        d_txt = int(arch["d_text_raw"])
        z_txt = sb_sub.z_text_raw
        if z_txt.shape[1] != d_txt:
            z_txt = np.zeros((n, d_txt), dtype=np.float32)
            has_text = np.zeros(n, dtype=bool)
        else:
            has_text = ~np.isnan(sb_sub.q_text)
        present = np.stack(
            [np.ones(n, dtype=bool), has_text, np.full(n, sb_sub.z_img is not None, dtype=bool)],
            axis=1,
        )
        with torch.inference_mode():
            f_lg, pv_lg = jmod(
                torch.from_numpy(sb_sub.z_conn),
                torch.from_numpy(z_txt),
                torch.from_numpy(z_img),
                torch.from_numpy(present),
            )
        return f_lg.numpy(), pv_lg[:, 0].numpy(), pv_lg[:, 2].numpy()

    fused_va, v0_va, v2_va = _raw_logits(va, base_va)
    fused_np, v0_te, v2_te = _raw_logits(te, base_te)

    # Unconfounded A4 calibration (T2-6): fit L2 Bias+Temp on A4's own validation logits (identical to A0!)
    va_known = va.y != UNKNOWN
    va_hour = (va.meta["slot"] * cfg.data.window_seconds // 3600).cast(pl.String)
    va_clusters = (va.meta["orig_h"] + "|" + va_hour).to_numpy()
    tau_a4 = float(meta.get("tau_la", 0.0))
    lp_a4 = meta.get("log_prior")
    if va_known.any():
        cal_f = fit_validated_calibrator(
            fused_va[va_known],
            va.y[va_known],
            clusters=va_clusters[va_known],
            log_prior=lp_a4,
            tau_la=tau_a4,
            l2_bias=cfg.calibration.l2_bias,
            cv_folds=cfg.calibration.cv_folds,
            ece_bins=cfg.calibration.ece_bins,
            max_ece_regression=cfg.calibration.max_ece_regression,
        )
        cal_v0 = fit_validated_calibrator(
            v0_va[va_known],
            va.y[va_known],
            clusters=va_clusters[va_known],
            log_prior=lp_a4,
            tau_la=tau_a4,
            l2_bias=cfg.calibration.l2_bias,
            cv_folds=cfg.calibration.cv_folds,
            ece_bins=cfg.calibration.ece_bins,
            max_ece_regression=cfg.calibration.max_ece_regression,
        )
        cal_v2 = fit_validated_calibrator(
            v2_va[va_known],
            va.y[va_known],
            clusters=va_clusters[va_known],
            log_prior=lp_a4,
            tau_la=tau_a4,
            l2_bias=cfg.calibration.l2_bias,
            cv_folds=cfg.calibration.cv_folds,
            ece_bins=cfg.calibration.ece_bins,
            max_ece_regression=cfg.calibration.max_ece_regression,
        )
        probs_va = apply_calibration(fused_va, cal_f)
        probs_joint = apply_calibration(fused_np, cal_f)
        d_tr_va = traffic_disagreement(apply_calibration(v0_va, cal_v0), apply_calibration(v2_va, cal_v2))
        d_traffic_joint = traffic_disagreement(
            apply_calibration(v0_te, cal_v0), apply_calibration(v2_te, cal_v2)
        )
    else:
        probs_va = apply_calibrated_logits(fused_va, cal_base, th.temperature)
        probs_joint = apply_calibrated_logits(fused_np, cal_base, th.temperature)
        d_tr_va = traffic_disagreement(
            apply_calibrated_logits(v0_va, cal_base, th.temperature),
            apply_calibrated_logits(v2_va, cal_base, th.temperature),
        )
        d_traffic_joint = traffic_disagreement(
            apply_calibrated_logits(v0_te, cal_base, th.temperature),
            apply_calibrated_logits(v2_te, cal_base, th.temperature),
        )

    # Fair apples-to-apples operating point for A4: own calibrated delta_traffic + own OOD + val-matched theta!
    ood_va_joint = energy_score(fused_va, th.temperature).astype(np.float64)
    ood_te_joint = energy_score(fused_np, th.temperature).astype(np.float64)
    budget = float(cfg.pipeline.benign_false_escalation_budget)
    ben_va = va.y == 0
    lam_joint = _calibrate_ood_lambda(ood_va_joint, va.y, target_fpr=min(0.008, budget * 0.4))
    delta_tr_joint = (
        float(np.quantile(d_tr_va[ben_va], 1.0 - min(0.008, budget * 0.4)))
        if ben_va.any()
        else float(th.delta_traffic)
    )
    if ben_va.any():
        base_esc_va = (ood_va_joint > lam_joint) | (d_tr_va >= delta_tr_joint)
        rem_budget = max(0.002, budget - float(base_esc_va[ben_va].mean()))
        theta_joint = float(np.quantile(probs_va[ben_va, 0], min(rem_budget, 0.5)))
    else:
        theta_joint = float(th.theta)

    from trilens.pipeline.triage import decide

    dec_params = inspect.signature(decide).parameters
    dec_extra: dict[str, object] = {}
    if "require_normal_argmax" in dec_params:
        dec_extra["require_normal_argmax"] = bool(cfg.triage.require_normal_argmax)
    if "tau_text_high" in dec_params:
        dec_extra["tau_text_high"] = float(getattr(th, "tau_text_high", 1.01))
    if "tau_text_high_space" in dec_params:
        dec_extra["tau_text_high_space"] = str(
            getattr(th, "tau_text_high_space", getattr(cfg.triage, "tau_text_high_space", "raw"))
        )

    verdict, reason, family = decide(
        probs_joint,
        base_te.q_text,
        base_te.rules,
        theta_joint,
        th.tau_m,
        th.tau_s,
        ood_distance=ood_te_joint,
        lambda_ood=lam_joint,
        d_traffic=d_traffic_joint,
        delta_traffic=delta_tr_joint,
        d_text=base_te.d_text,
        delta_text=float(th.delta_text),
        q_text_adj=base_te.q_text_adj,
        q_traffic=base_te.q_traffic,
        tier1_filtered=base_te.tier1_filtered,
        class_names=classes(cfg),
        **dec_extra,
    )
    sb_joint = ScoredBatch(
        logits_conn=base_te.logits_conn,
        probs_conn=base_te.probs_conn,
        z_conn=base_te.z_conn,
        logits_img=base_te.logits_img,
        probs_img=base_te.probs_img,
        z_img=base_te.z_img,
        q_text=base_te.q_text,
        l_text=base_te.l_text,
        z_text_raw=base_te.z_text_raw,
        logits_fused=fused_np,
        probs_fused=probs_joint,
        z_fused=base_te.z_fused,
        ood_distance=ood_te_joint,
        ood_energy=ood_te_joint,
        d_traffic=d_traffic_joint,
        d_text=base_te.d_text,
        q_text_adj=base_te.q_text_adj,
        q_traffic=base_te.q_traffic,
        tier1_probs=base_te.tier1_probs,
        tier1_filtered=base_te.tier1_filtered,
        rules=base_te.rules,
        verdict=verdict,
        reason=reason,
        family=family,
    )
    return _row_metrics(
        "A4",
        "Joint Fusion (co-adapted post-fusion heads, val-matched FPR & own OOD)",
        te,
        sb_joint,
        cfg,
        n_classes,
        ood_scores=ood_te_joint,
        disagreement_auroc=_safe_auroc((te.y == UNKNOWN).astype(np.int64), d_traffic_joint),
    )


def _calibrate_ood_lambda(val_scores: np.ndarray, val_y: np.ndarray, target_fpr: float) -> float:
    """Match a comparator OOD scorer's threshold to the validation benign tail quantile."""
    ben = val_scores[val_y == 0]
    if len(ben) == 0:
        return float("inf")
    q = float(np.clip(1.0 - max(target_fpr, 0.005), 0.5, 0.999))
    return float(np.quantile(ben, q))


def _write_csv(path: Path, rows: list[dict[str, object]], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def run_ablations(
    cfg: Config,
    *,
    scorer: Scorer | None = None,
    th: Thresholds | None = None,
    tr: WindowSet | None = None,
    va: WindowSet | None = None,
    te: WindowSet | None = None,
    a11_ws: WindowSet | None = None,
) -> dict[str, object]:
    """Run the complete A0-A11 ablation suite and write ``outputs/eval/ablations.{csv,json}``."""
    scorer = scorer or Scorer(cfg)
    th = th or load_thresholds(cfg.pipeline.thresholds_file)
    tr = tr or load_windows(cfg, ("train",), purpose="ablations-train-ref")
    va = va or load_windows(cfg, ("val",), purpose="ablations-val")
    te = te or load_windows(cfg, ("report_test",), purpose="ablations-report-test")
    names = classes(cfg)
    n_cls = len(names)

    try:
        a11 = a11_ws if a11_ws is not None else build_a11_beacon_benchmark(cfg, va, seed=cfg.seed)
    except Exception as exc:
        logger.bind(error=str(exc)).warning("A11 beacon benchmark build fell back to empty")
        a11 = None

    rows: list[dict[str, object]] = []

    # A0: Full TriLens (use full Tier-2 scores on va/tr for clean OOD/A4 alignment, shipped path on te)
    sb_a0 = score_window_set(scorer, te, th, cfg)
    sb_a0_full = score_window_set(scorer, te, th, cfg, short_circuit_tier1=False)
    sb_a0_va = score_window_set(scorer, va, th, cfg, short_circuit_tier1=False)
    sb_a0_r2 = score_window_set(scorer, te, th, cfg, use_text=False)
    a11_a0 = _a11_recall(scorer, a11, th, cfg) if a11 is not None else float("nan")

    # String test AUROC for production text backbone (MiniLM 22.7M in v1.2.0, or ModernBERT+LoRA)
    prod_max_len = int(
        cfg.text.max_length if cfg.text.production_backbone == "minilm" else cfg.finetune.max_length
    )
    s_path = cfg.paths.processed / "strings.parquet"
    ss_test = pl.read_parquet(s_path).filter(pl.col("split") == "test") if s_path.is_file() else None
    str_auroc_prod = float("nan")
    if ss_test is not None and ss_test.height > 0 and scorer.text is not None and scorer.tok is not None:
        str_auroc_prod, _ = _eval_string_model_auroc(scorer.text, scorer.tok, ss_test, prod_max_len)

    a0_desc = (
        "Full TriLens v1.2 (MiniLM 22.7M + Stage-1 kNN + split disagreement + rules + Tier-1)"
        if cfg.text.production_backbone == "minilm"
        else "Full TriLens (ModernBERT+LoRA + kNN + split disagreement + rules + Tier-1)"
    )
    rows.append(
        _row_metrics(
            "A0",
            a0_desc,
            te,
            sb_a0,
            cfg,
            n_cls,
            a11_recall=a11_a0,
            r2_ood_auroc=float(ood_auroc(te.y, sb_a0_r2.ood_distance)),
            string_test_auroc=str_auroc_prod,
        )
    )

    # A1: Drop Image
    sb_a1 = score_window_set(scorer, te, th, cfg, use_image=False)
    a11_a1 = _a11_recall(scorer, a11, th, cfg, use_image=False) if a11 is not None else float("nan")
    rows.append(_row_metrics("A1", "Drop View 3 (TrafficImageCNN)", te, sb_a1, cfg, n_cls, a11_recall=a11_a1))

    # A2: Drop Text
    a11_a2 = _a11_recall(scorer, a11, th, cfg, use_text=False) if a11 is not None else float("nan")
    rows.append(_row_metrics("A2", "Drop View 2 (Text Encoder)", te, sb_a0_r2, cfg, n_cls, a11_recall=a11_a2))

    # A3: Drop Conn
    sb_a3 = score_window_set(scorer, te, th, cfg, use_conn=False)
    a11_a3 = _a11_recall(scorer, a11, th, cfg, use_conn=False) if a11 is not None else float("nan")
    rows.append(_row_metrics("A3", "Drop View 1 (ConnTransformer)", te, sb_a3, cfg, n_cls, a11_recall=a11_a3))

    # A4: Joint Fusion vs Decoupled Fusion (unconfounded: own Bias+Temp cal, own delta_traffic, own OOD!)
    rows.append(_run_a4_joint_fusion(cfg, scorer, th, va, sb_a0_va, te, sb_a0_full, n_cls))

    # A5: Disable Pre-fusion Disagreement
    sb_a5 = score_window_set(scorer, te, th, cfg, use_disagreement=False)
    a11_a5 = _a11_recall(scorer, a11, th, cfg, use_disagreement=False) if a11 is not None else float("nan")
    rows.append(
        _row_metrics(
            "A5",
            "No Pre-Fusion Disagreement (D_traffic/D_text off)",
            te,
            sb_a5,
            cfg,
            n_cls,
            a11_recall=a11_a5,
        )
    )

    # A6: OOD Scorers on BOTH standard report_test and R2 100% string blackout
    sb_tr = score_window_set(scorer, tr, th, cfg, use_tier1=False, short_circuit_tier1=False)
    val_ood_fpr = float(
        ((sb_a0_va.ood_distance > th.lambda_ood) & (va.y == 0)).sum() / max((va.y == 0).sum(), 1)
    )
    target_fpr = max(val_ood_fpr, 0.01)

    # A6a: Dual-Mode kNN on z_fused (fit on native + text-dropped z_fused as v1.0.0 comparator)
    sb_tr_notxt = score_window_set(
        scorer, tr, th, cfg, use_text=False, use_tier1=False, short_circuit_tier1=False
    )
    knn_fused = DeepKNN(k=cfg.ood.k, metric=cfg.ood.metric).fit(
        np.concatenate([sb_tr.z_fused, sb_tr_notxt.z_fused], axis=0)
    )
    zf_va = knn_fused.score(sb_a0_va.z_fused)
    zf_te = knn_fused.score(sb_a0_full.z_fused)
    zf_r2 = knn_fused.score(sb_a0_r2.z_fused)
    lam_zf = _calibrate_ood_lambda(zf_va, va.y, target_fpr)
    sb_a6a = score_window_set(scorer, te, th, cfg, ood_override=zf_te, lambda_override=lam_zf)
    a6_summary: list[dict[str, object]] = [
        {
            "scorer": "Dual-Mode kNN (z_fused)",
            "standard_ood_auroc": round(float(ood_auroc(te.y, zf_te)), 4),
            "r2_blackout_ood_auroc": round(float(ood_auroc(te.y, zf_r2)), 4),
        }
    ]
    rows.append(
        _row_metrics(
            "A6a",
            "OOD: Dual-Mode kNN (z_fused)",
            te,
            sb_a6a,
            cfg,
            n_cls,
            ood_scores=zf_te,
            r2_ood_auroc=float(ood_auroc(te.y, zf_r2)),
        )
    )

    # A6b: Stage-1 [z_conn || z_img] kNN (shipped in v1.2.0 — natively immune to string blackouts!)
    if sb_tr.z_img is not None and sb_a0_full.z_img is not None and sb_a0_va.z_img is not None:
        cat_tr = stage1_concat_embeddings(sb_tr.z_conn, sb_tr.z_img)
        cat_va = stage1_concat_embeddings(sb_a0_va.z_conn, sb_a0_va.z_img)
        cat_te = stage1_concat_embeddings(sb_a0_full.z_conn, sb_a0_full.z_img)
        n_ev_va = np.array([len(e) for e in va.events], dtype=np.int64)
        n_ev_te = np.array([len(e) for e in te.events], dtype=np.int64)
        if scorer.knn is not None and scorer.knn.space == "stage1_concat":
            s1_va = scorer.knn.score(cat_va, n_events=n_ev_va)
            s1_te = scorer.knn.score(cat_te, n_events=n_ev_te)
            lam_s1 = float(th.lambda_ood)
            sb_a6b = score_window_set(scorer, te, th, cfg, ood_override=s1_te, lambda_override=lam_s1)
            a6b_ood_scores = sb_a0.ood_distance
            a6b_r2_ood = float(ood_auroc(te.y, sb_a0_r2.ood_distance))
        else:
            knn_s1 = DeepKNN(k=cfg.ood.k, metric=cfg.ood.metric, space="stage1_concat").fit(cat_tr)
            s1_va = knn_s1.score(cat_va, n_events=n_ev_va)
            s1_te = knn_s1.score(cat_te, n_events=n_ev_te)
            lam_s1 = _calibrate_ood_lambda(s1_va, va.y, target_fpr)
            sb_a6b = score_window_set(scorer, te, th, cfg, ood_override=s1_te, lambda_override=lam_s1)
            a6b_ood_scores = s1_te
            a6b_r2_ood = float(ood_auroc(te.y, s1_te))
        rows.append(
            _row_metrics(
                "A6b",
                "OOD: Stage-1 [z_conn || z_img] kNN (shipped v1.2)",
                te,
                sb_a6b,
                cfg,
                n_cls,
                ood_scores=a6b_ood_scores,
                r2_ood_auroc=a6b_r2_ood,
            )
        )
        a6_summary.append(
            {
                "scorer": "Stage-1 [z_conn || z_img] kNN",
                "standard_ood_auroc": round(float(ood_auroc(te.y, a6b_ood_scores)), 4),
                "r2_blackout_ood_auroc": round(a6b_r2_ood, 4),
            }
        )

    # A6c: Energy score (on prior-adjusted logits so LA-CE class-prior shift does not invert OOD ordering!)
    fus_cal = (getattr(th, "calibrators", None) or {}).get("fusion")
    fus_t = (
        float(fus_cal["temperature"])
        if isinstance(fus_cal, dict) and "temperature" in fus_cal
        else th.temperature
    )
    en_va = energy_score(prior_adjusted_logits(sb_a0_va.logits_fused, fus_cal), fus_t)
    en_te = energy_score(prior_adjusted_logits(sb_a0_full.logits_fused, fus_cal), fus_t)
    en_r2 = energy_score(prior_adjusted_logits(sb_a0_r2.logits_fused, fus_cal), fus_t)
    lam_en = _calibrate_ood_lambda(en_va, va.y, target_fpr)
    sb_a6c = score_window_set(scorer, te, th, cfg, ood_override=en_te, lambda_override=lam_en)
    rows.append(
        _row_metrics(
            "A6c",
            "OOD: Energy (-T logsumexp)",
            te,
            sb_a6c,
            cfg,
            n_cls,
            ood_scores=en_te,
            r2_ood_auroc=float(ood_auroc(te.y, en_r2)),
        )
    )
    a6_summary.append(
        {
            "scorer": "Energy (-T logsumexp)",
            "standard_ood_auroc": round(float(ood_auroc(te.y, en_te)), 4),
            "r2_blackout_ood_auroc": round(float(ood_auroc(te.y, en_r2)), 4),
        }
    )

    # A6d: MSP (1 - max p)
    msp_va = msp_score(sb_a0_va.probs_fused)
    msp_te = msp_score(sb_a0_full.probs_fused)
    msp_r2 = msp_score(sb_a0_r2.probs_fused)
    lam_msp = _calibrate_ood_lambda(msp_va, va.y, target_fpr)
    sb_a6d = score_window_set(scorer, te, th, cfg, ood_override=msp_te, lambda_override=lam_msp)
    rows.append(
        _row_metrics(
            "A6d",
            "OOD: MSP (1 - max p)",
            te,
            sb_a6d,
            cfg,
            n_cls,
            ood_scores=msp_te,
            r2_ood_auroc=float(ood_auroc(te.y, msp_r2)),
        )
    )
    a6_summary.append(
        {
            "scorer": "MSP (1 - max p)",
            "standard_ood_auroc": round(float(ood_auroc(te.y, msp_te)), 4),
            "r2_blackout_ood_auroc": round(float(ood_auroc(te.y, msp_r2)), 4),
        }
    )

    # A6e: Tied-Covariance Mahalanobis
    maha = MahalanobisOOD(reg=1e-3).fit(sb_tr.z_fused, tr.y)
    mh_va = maha.score(sb_a0_va.z_fused)
    mh_te = maha.score(sb_a0_full.z_fused)
    mh_r2 = maha.score(sb_a0_r2.z_fused)
    lam_mh = _calibrate_ood_lambda(mh_va, va.y, target_fpr)
    sb_a6e = score_window_set(scorer, te, th, cfg, ood_override=mh_te, lambda_override=lam_mh)
    rows.append(
        _row_metrics(
            "A6e",
            "OOD: Tied-Covariance Mahalanobis",
            te,
            sb_a6e,
            cfg,
            n_cls,
            ood_scores=mh_te,
            r2_ood_auroc=float(ood_auroc(te.y, mh_r2)),
        )
    )
    a6_summary.append(
        {
            "scorer": "Mahalanobis",
            "standard_ood_auroc": round(float(ood_auroc(te.y, mh_te)), 4),
            "r2_blackout_ood_auroc": round(float(ood_auroc(te.y, mh_r2)), 4),
        }
    )

    # A7: No SSL Pretraining (fairly evaluated in its own embedding/probability space — NEVER fed into SSL-trained fusion!)
    ab_dir = cfg.paths.checkpoints / "ablations"
    conn_nossl_p = ab_dir / "conn_nossl.safetensors"
    img_nossl_p = ab_dir / "image_nossl.safetensors"
    if conn_nossl_p.is_file() or img_nossl_p.is_file():
        c_alt, c_meta = ConnTransformer.load(conn_nossl_p) if conn_nossl_p.is_file() else (scorer.conn, None)
        i_alt, i_meta = TrafficImageCNN.load(img_nossl_p) if img_nossl_p.is_file() else (scorer.image, None)
        sc_a7 = _clone_scorer(scorer, conn=c_alt, image=i_alt)
        sc_a7.fusion = None  # avoid cross-basis mismatch against SSL-trained release DecoupledFusionModule

        # Extract Stage-1 logits/embeddings from no-SSL models on train, val, and report_test
        _, zc_tr = sc_a7.conn_logits_and_embed(tr)
        _, zc_va = sc_a7.conn_logits_and_embed(va)
        lc_te, zc_te = sc_a7.conn_logits_and_embed(te)
        c_cal = (
            {"tau_la": c_meta.tau_la, "log_prior": c_meta.log_prior, "temperature": th.temperature}
            if c_meta is not None
            else (th.calibrators or {}).get("conn")
        )
        pc_te = apply_calibrated_logits(lc_te, c_cal, th.temperature)

        if i_alt is not None and te.rasters is not None and te.series is not None:
            _, zi_tr = sc_a7.image_logits_and_embed(tr.rasters, tr.series)  # type: ignore[arg-type]
            _, zi_va = sc_a7.image_logits_and_embed(va.rasters, va.series)  # type: ignore[arg-type]
            li_te, zi_te = sc_a7.image_logits_and_embed(te.rasters, te.series)  # type: ignore[arg-type]
            i_cal = (
                {"tau_la": i_meta.tau_la, "log_prior": i_meta.log_prior, "temperature": th.temperature}
                if i_meta is not None
                else (th.calibrators or {}).get("image")
            )
            pi_te = apply_calibrated_logits(li_te, i_cal, th.temperature)  # type: ignore[arg-type]
            probs_a7_te = 0.5 * (pc_te + pi_te)
            d_tr_a7 = traffic_disagreement(pc_te, pi_te)
            knn_a7 = DeepKNN(k=cfg.ood.k, metric=cfg.ood.metric, space="stage1_concat").fit(
                stage1_concat_embeddings(zc_tr, zi_tr)  # type: ignore[arg-type]
            )
            knn_sig = inspect.signature(knn_a7.score).parameters
            va_kw = (
                {"n_events": np.array([len(e) for e in va.events], dtype=np.int64)}
                if "n_events" in knn_sig
                else {}
            )
            te_kw = (
                {"n_events": np.array([len(e) for e in te.events], dtype=np.int64)}
                if "n_events" in knn_sig
                else {}
            )
            ood_va_a7 = knn_a7.score(stage1_concat_embeddings(zc_va, zi_va), **va_kw)  # type: ignore[arg-type]
            ood_te_a7 = knn_a7.score(stage1_concat_embeddings(zc_te, zi_te), **te_kw)  # type: ignore[arg-type]
        else:
            li_te, pi_te, zi_te = None, None, None
            probs_a7_te = pc_te
            d_tr_a7 = np.zeros(len(te), dtype=np.float64)
            knn_a7 = DeepKNN(k=cfg.fusion.knn_k, metric=cfg.fusion.knn_metric).fit(zc_tr)
            ood_va_a7 = knn_a7.score(zc_va)
            ood_te_a7 = knn_a7.score(zc_te)

        lam_a7 = _calibrate_ood_lambda(ood_va_a7, va.y, target_fpr)
        from trilens.pipeline.triage import decide, text_disagreement

        q_tr_a7 = 1.0 - probs_a7_te[:, 0]
        d_tx_a7, q_tx_adj_a7 = text_disagreement(sb_a0.q_text, q_tr_a7, pi_str=th.pi_str, pi_win=th.pi_win)
        dec_p_a7 = inspect.signature(decide).parameters
        dec_ex_a7: dict[str, object] = {}
        if "require_normal_argmax" in dec_p_a7:
            dec_ex_a7["require_normal_argmax"] = bool(cfg.triage.require_normal_argmax)
        if "tau_text_high" in dec_p_a7:
            dec_ex_a7["tau_text_high"] = float(getattr(th, "tau_text_high", 1.01))
        if "tau_text_high_space" in dec_p_a7:
            dec_ex_a7["tau_text_high_space"] = str(
                getattr(th, "tau_text_high_space", getattr(cfg.triage, "tau_text_high_space", "raw"))
            )
        v_a7, r_a7, f_a7 = decide(
            probs_a7_te,
            sb_a0.q_text,
            sb_a0.rules,
            th.theta,
            th.tau_m,
            th.tau_s,
            ood_distance=ood_te_a7,
            lambda_ood=lam_a7,
            d_traffic=d_tr_a7,
            delta_traffic=float(th.delta_traffic),
            d_text=d_tx_a7,
            delta_text=float(th.delta_text),
            q_text_adj=q_tx_adj_a7,
            q_traffic=q_tr_a7,
            tier1_filtered=sb_a0.tier1_filtered,
            class_names=names,
            **dec_ex_a7,
        )
        sb_a7 = ScoredBatch(
            logits_conn=lc_te,
            probs_conn=pc_te,
            z_conn=zc_te,
            logits_img=li_te,
            probs_img=pi_te,
            z_img=zi_te,
            q_text=sb_a0.q_text,
            l_text=sb_a0.l_text,
            z_text_raw=sb_a0.z_text_raw,
            logits_fused=lc_te,
            probs_fused=probs_a7_te,
            z_fused=zc_te,
            ood_distance=ood_te_a7.astype(np.float64),
            ood_energy=energy_score(prior_adjusted_logits(lc_te, c_cal), th.temperature),
            d_traffic=d_tr_a7,
            d_text=d_tx_a7,
            q_text_adj=q_tx_adj_a7,
            q_traffic=q_tr_a7,
            tier1_probs=sb_a0.tier1_probs,
            tier1_filtered=sb_a0.tier1_filtered,
            rules=sb_a0.rules,
            verdict=v_a7,
            reason=r_a7,
            family=f_a7,
        )
        # Standalone Conn SSL vs Conn No-SSL check recorded alongside A7
        conn_nossl_f1 = round(float(known_macro_f1(te.y, pc_te, n_cls)), 4)
        conn_ssl_f1 = round(float(known_macro_f1(te.y, sb_a0.probs_conn, n_cls)), 4)
        rows.append(
            _row_metrics(
                "A7",
                f"No SSL Pretraining (Stage-1 aligned; conn_nossl F1={conn_nossl_f1:.3f} vs ssl={conn_ssl_f1:.3f})",
                te,
                sb_a7,
                cfg,
                n_cls,
                ood_scores=ood_te_a7,
            )
        )
    else:
        rows.append(_missing_row("A7", "No SSL Pretraining (random init Stage 1)", "checkpoint_missing"))

    # A8: Text Backbones & Adaptation (Heavy ModernBERT+LoRA r=16 comparator, LoRA r=4, Frozen Head)
    mb_tok = load_tokenizer(cfg.finetune.base_dir) if cfg.finetune.base_dir.is_dir() else None
    r16_dir = ab_dir / "modernbert_lora_r16"
    if (
        (r16_dir / "adapter_model.safetensors").is_file()
        and mb_tok is not None
        and ss_test is not None
        and ss_test.height > 0
    ):
        m_r16 = load_lora(cfg.finetune, r16_dir)
        auroc_r16, _ = _eval_string_model_auroc(m_r16, mb_tok, ss_test, cfg.finetune.max_length)
        rows.append(
            {
                **_missing_row("A8a", "Text Heavy Comparator: ModernBERT-base + LoRA r=16 (151.3M)", "ok"),
                "string_test_auroc": round(auroc_r16, 4) if np.isfinite(auroc_r16) else float("nan"),
            }
        )
    r4_dir = ab_dir / "text_lora_r4"
    if (
        (r4_dir / "adapter_model.safetensors").is_file()
        and mb_tok is not None
        and ss_test is not None
        and ss_test.height > 0
    ):
        m_r4 = load_lora(cfg.finetune, r4_dir, lora_r=4)
        auroc_r4, _ = _eval_string_model_auroc(m_r4, mb_tok, ss_test, cfg.finetune.max_length)
        rows.append(
            {
                **_missing_row("A8b", "Text Adaptation: ModernBERT + LoRA (r=4)", "ok"),
                "string_test_auroc": round(auroc_r4, 4) if np.isfinite(auroc_r4) else float("nan"),
            }
        )
    else:
        rows.append(_missing_row("A8b", "Text Adaptation: ModernBERT + LoRA (r=4)", "checkpoint_missing"))

    minilm_frz_p = ab_dir / "minilm_frozen_head.safetensors"
    frz_p = ab_dir / "text_frozen_head.safetensors"
    if (
        minilm_frz_p.is_file()
        and scorer.tok is not None
        and cfg.text.model_dir.is_dir()
        and ss_test is not None
        and ss_test.height > 0
    ):
        from transformers import AutoModel

        head_m = torch.nn.Linear(cfg.text.embed_dim, 2)
        head_m.load_state_dict(load_file(str(minilm_frz_p)), strict=True)
        head_m.eval()
        enc_m = AutoModel.from_pretrained(cfg.text.model_dir.as_posix(), local_files_only=True).eval()
        texts_t = ss_test["text"].to_list()
        y_t = ss_test["label"].to_numpy()
        scores_l: list[np.ndarray] = []
        with torch.inference_mode():
            for i in range(0, len(texts_t), 64):
                tok_b = scorer.tok(
                    texts_t[i : i + 64],
                    truncation=True,
                    max_length=prod_max_len,
                    padding=True,
                    return_tensors="pt",
                )
                h = enc_m(**tok_b).last_hidden_state
                mask = tok_b["attention_mask"].unsqueeze(-1).float()
                pooled = (h * mask).sum(1) / mask.sum(1).clamp(min=1e-6)
                lg = head_m(pooled).numpy()
                scores_l.append(1.0 / (1.0 + np.exp(-np.clip(lg[:, 1] - lg[:, 0], -40.0, 40.0))))
        sc_arr = np.concatenate(scores_l, axis=0)
        auroc_frz = float(roc_auc_score(y_t, sc_arr)) if len(np.unique(y_t)) == 2 else float("nan")
        rows.append(
            {
                **_missing_row("A8c", "Text Adaptation: Frozen MiniLM + Linear Head", "ok"),
                "string_test_auroc": round(auroc_frz, 4) if np.isfinite(auroc_frz) else float("nan"),
            }
        )
    elif (
        frz_p.is_file()
        and mb_tok is not None
        and cfg.finetune.base_dir.is_dir()
        and ss_test is not None
        and ss_test.height > 0
    ):
        head = torch.nn.Linear(TEXT_EMBED_DIM, 2)
        head.load_state_dict(load_file(str(frz_p)), strict=True)
        head.eval()
        base_txt = load_base(cfg.finetune.base_dir).eval()
        auroc_frz, _ = _eval_string_model_auroc(
            base_txt, mb_tok, ss_test, cfg.finetune.max_length, frozen_head=head
        )
        rows.append(
            {
                **_missing_row("A8c", "Text Adaptation: Frozen ModernBERT + Linear Head", "ok"),
                "string_test_auroc": round(auroc_frz, 4) if np.isfinite(auroc_frz) else float("nan"),
            }
        )
    else:
        rows.append(
            _missing_row("A8c", "Text Adaptation: Frozen Backbone + Linear Head", "checkpoint_missing")
        )

    # A9: Tier-0 Rules Off
    sb_a9 = score_window_set(scorer, te, th, cfg, use_rules=False)
    a11_a9 = _a11_recall(scorer, a11, th, cfg, use_rules=False) if a11 is not None else float("nan")
    rows.append(_row_metrics("A9", "Tier-0 Rules Off", te, sb_a9, cfg, n_cls, a11_recall=a11_a9))

    # A10: Tier-1 Gate Off (explicitly verify 0.0 recall drop on A11 beacons)
    sb_a10 = score_window_set(scorer, te, th, cfg, use_tier1=False)
    a11_a10 = _a11_recall(scorer, a11, th, cfg, use_tier1=False) if a11 is not None else float("nan")
    rows.append(
        _row_metrics(
            "A10", "Tier-1 Gate Off (verify 0 recall drop on A11)", te, sb_a10, cfg, n_cls, a11_recall=a11_a10
        )
    )

    # A11 summary block
    a11_summary: dict[str, object] = {}
    if a11 is not None:
        sb_a11_full = score_window_set(scorer, a11, th, cfg)
        sb_a11_notxt = score_window_set(scorer, a11, th, cfg, use_text=False)
        sb_a11_noimg = score_window_set(scorer, a11, th, cfg, use_image=False)
        sb_a11_not1 = score_window_set(scorer, a11, th, cfg, use_tier1=False)
        a11_summary = {
            "n_windows": len(a11),
            "full_recall": round(float((sb_a11_full.verdict != "normal").mean()), 4),
            "no_text_recall": round(float((sb_a11_notxt.verdict != "normal").mean()), 4),
            "no_image_recall": round(float((sb_a11_noimg.verdict != "normal").mean()), 4),
            "no_tier1_recall": round(float((sb_a11_not1.verdict != "normal").mean()), 4),
            "tier1_recall_drop": round(
                float((sb_a11_not1.verdict != "normal").mean() - (sb_a11_full.verdict != "normal").mean()), 4
            ),
            "mean_periodicity_peak": round(
                float(np.mean(a11.periodicity_peak)) if a11.periodicity_peak is not None else 0.0, 4
            ),
            "tier1_bypassed_fraction": round(float((~sb_a11_full.tier1_filtered).mean()), 4),
            "full_reason_counts": {
                str(r): int((sb_a11_full.reason == r).sum()) for r in sorted(set(sb_a11_full.reason.tolist()))
            },
        }

    out_dir = cfg.paths.outputs / "eval"
    _write_csv(out_dir / "ablations.csv", rows, ABLATION_COLUMNS)
    payload = stamp(cfg, rows=rows, a6_ood_comparison=a6_summary, a11_beacon_benchmark=a11_summary)
    write_json(out_dir / "ablations.json", payload)
    logger.bind(rows=len(rows), a11_full=a11_summary.get("full_recall")).info("ablations complete")
    return payload
