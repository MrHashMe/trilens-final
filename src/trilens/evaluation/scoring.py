"""Shared tri-modal inference helper for evaluation, ablations, robustness, probes, efficiency, and failures.

Provides ONE deterministic code path through Tier-0 rules, Tier-1 MLP + hard beacon/string bypass guard,
Stage-1 unimodal encoders (ConnTransformer, TrafficImageCNN, ModernBERT+LoRA), Stage-2 DecoupledFusionModule,
Dual-Mode Deep kNN OOD, pre-fusion split disagreement, and Hard Abstention Override.
"""

from dataclasses import dataclass

import numpy as np

from trilens.data.dataset import WindowSet, classes
from trilens.models.ood import energy_score, msp_score
from trilens.models.text import TEXT_EMBED_DIM
from trilens.models.tier1 import tier1_should_escalate
from trilens.pipeline.triage import (
    OFF,
    Scorer,
    Thresholds,
    _filter_strings_for_text,
    apply_calibrated_logits,
    decide,
    text_disagreement,
    traffic_disagreement,
)
from trilens.utils.config import Config


@dataclass(frozen=True)
class ScoredBatch:
    """Complete per-window inference outputs from all pipeline stages."""

    logits_conn: np.ndarray
    probs_conn: np.ndarray
    z_conn: np.ndarray
    logits_img: np.ndarray | None
    probs_img: np.ndarray | None
    z_img: np.ndarray | None
    q_text: np.ndarray
    l_text: np.ndarray
    z_text_raw: np.ndarray
    logits_fused: np.ndarray
    probs_fused: np.ndarray
    z_fused: np.ndarray
    ood_distance: np.ndarray
    ood_energy: np.ndarray
    d_traffic: np.ndarray
    d_text: np.ndarray
    q_text_adj: np.ndarray
    q_traffic: np.ndarray
    tier1_probs: np.ndarray
    tier1_filtered: np.ndarray
    rules: list[list[str]]
    verdict: np.ndarray
    reason: np.ndarray
    family: np.ndarray


def _cal_dict(th: Thresholds, key: str) -> dict[str, object] | None:
    cals = getattr(th, "calibrators", None) or {}
    val = cals.get(key)
    return val if isinstance(val, dict) else None


def score_window_set(
    scorer: Scorer,
    ws: WindowSet,
    th: Thresholds,
    cfg: Config,
    *,
    use_conn: bool = True,
    use_image: bool = True,
    use_text: bool = True,
    use_rules: bool = True,
    use_tier1: bool = True,
    use_disagreement: bool = True,
    use_knn: bool = True,
    ood_override: np.ndarray | None = None,
    lambda_override: float | None = None,
    hgb_probs: np.ndarray | None = None,
    hybrid_alpha: float = 0.5,
) -> ScoredBatch:
    """Run tri-modal scoring with optional ablation/control masks and return every intermediate signal.

    Supports full v1.0.0 tri-modal checkpoints (`tier1`, `conn`, `image`, `text`, `fusion`, `knn`) AND
    gracefully falls back to `conn + text` when optional release entries are absent.
    """
    n = len(ws)
    names = classes(cfg)
    n_cls = len(names)
    raw_strings = [list(x or []) for x in ws.meta["strings"].to_list()] if "strings" in ws.meta.columns else [[] for _ in range(n)]
    filtered_strings = [_filter_strings_for_text(scorer.rules, ss) for ss in raw_strings]

    # 1. Stage-1 Modality 1: ConnTransformer
    logits_conn, z_conn = scorer.conn_logits_and_embed(ws)
    probs_conn = apply_calibrated_logits(logits_conn, _cal_dict(th, "conn"), th.temperature)

    # 2. Stage-1 Modality 3: Dual-Branch TrafficImageCNN
    has_img_inputs = ws.rasters is not None and ws.series is not None
    if use_image and scorer.image is not None and has_img_inputs:
        logits_img, z_img = scorer.image_logits_and_embed(ws.rasters, ws.series)  # type: ignore[arg-type]
        probs_img = apply_calibrated_logits(logits_img, _cal_dict(th, "image"), th.temperature) if logits_img is not None else None
    else:
        logits_img, z_img, probs_img = None, None, None

    # 3. Stage-1 Modality 2: ModernBERT+LoRA (strictly non-allowlisted strings via LRU cache)
    if use_text and scorer.text is not None:
        q_text, l_text, z_text_raw = scorer.string_scores_and_embed(
            raw_strings,
            temperature=th.text_temperature,
            bias=th.text_bias,
            beta=th.beta_text,
        )
    else:
        q_text = np.full(n, np.nan, dtype=np.float64)
        l_text = np.full(n, np.nan, dtype=np.float64)
        z_text_raw = np.zeros((n, TEXT_EMBED_DIM), dtype=np.float32)

    # 4. Stage-2 DecoupledFusionModule (with presence mask respecting active views & absent modalities)
    has_text = ~np.isnan(q_text)
    has_img = np.full(n, z_img is not None, dtype=bool)
    has_conn = np.full(n, use_conn, dtype=bool)

    if scorer.fusion is not None:
        d_emb = z_conn.shape[1]
        zc_in = z_conn if use_conn else np.zeros((n, d_emb), dtype=np.float32)
        zi_in = z_img if z_img is not None else np.zeros((n, d_emb), dtype=np.float32)
        zt_in = z_text_raw if use_text else np.zeros((n, TEXT_EMBED_DIM), dtype=np.float32)
        present = np.stack([has_conn, has_text, has_img], axis=1)
        logits_fused, z_fused = scorer.fusion_logits_and_embed(zc_in, zt_in, zi_in, present)
        probs_fused = apply_calibrated_logits(logits_fused, _cal_dict(th, "fusion"), th.temperature)
    else:
        if use_conn or probs_img is None:
            logits_fused = logits_conn
            probs_fused = probs_conn
            z_fused = z_conn
        else:
            logits_fused = logits_img  # type: ignore[assignment]
            probs_fused = probs_img
            z_fused = z_img  # type: ignore[assignment]

    # Optional D-HYBRID probability fusion (when Gate G1 activates hybrid_fallback)
    if hgb_probs is not None:
        probs_fused = np.clip((1.0 - hybrid_alpha) * probs_fused + hybrid_alpha * hgb_probs, 1e-12, 1.0)
        probs_fused /= probs_fused.sum(axis=1, keepdims=True)

    # 5. Dual-Mode Deep kNN OOD + Energy comparator
    ood_energy = energy_score(logits_fused, th.temperature)
    if ood_override is not None:
        ood_distance = np.asarray(ood_override, dtype=np.float64)
    elif use_knn and scorer.knn is not None:
        ood_distance = scorer.ood_distances(z_fused).astype(np.float64)
    else:
        ood_distance = np.zeros(n, dtype=np.float64)

    # 6. Pre-Fusion Split Disagreement (strictly from Stage-1 calibrated probabilities!)
    if use_disagreement and use_conn and probs_img is not None:
        d_traffic = traffic_disagreement(probs_conn, probs_img)
    else:
        d_traffic = np.zeros(n, dtype=np.float64)

    q_conn = 1.0 - probs_conn[:, 0]
    if use_conn and probs_img is not None:
        q_traffic = 0.5 * (q_conn + (1.0 - probs_img[:, 0]))
    elif probs_img is not None and not use_conn:
        q_traffic = 1.0 - probs_img[:, 0]
    else:
        q_traffic = q_conn

    if use_disagreement and use_text:
        d_text, q_text_adj = text_disagreement(q_text, q_traffic, pi_str=th.pi_str, pi_win=th.pi_win)
    else:
        d_text = np.full(n, np.nan, dtype=np.float64)
        q_text_adj = np.full(n, np.nan, dtype=np.float64)

    # 7. Tier-0 rules & Tier-1 fast recall screener with hard beacon/uncached-string bypass guard
    rules = scorer.rule_hits(ws) if use_rules else [[] for _ in range(n)]
    peaks = (
        ws.periodicity_peak
        if ws.periodicity_peak is not None
        else (
            ws.meta["periodicity_peak"].fill_null(0.0).to_numpy().astype(np.float32)
            if "periodicity_peak" in ws.meta.columns
            else np.zeros(n, dtype=np.float32)
        )
    )
    if use_tier1 and scorer.tier1 is not None and th.gamma_t1 > 0.0:
        tier1_probs = scorer.tier1_scores(ws, periodicity_peak=peaks)
        benign_string_cache = (
            {
                s
                for s in set().union(*filtered_strings)
                if (s in scorer.lru_cache) and (scorer.lru_cache.score_prob(s, default=1.0) < 0.5)
            }
            if filtered_strings
            else set()
        )
        esc_t1, _ = tier1_should_escalate(
            tier1_probs,
            th.gamma_t1,
            peaks,
            filtered_strings if cfg.tier1.bypass_uncached_strings else [[] for _ in filtered_strings],
            benign_string_cache=benign_string_cache,
            periodicity_threshold=cfg.tier1.periodicity_bypass_threshold,
        )
        tier1_filtered = ~esc_t1
    else:
        tier1_probs = np.ones(n, dtype=np.float32)
        tier1_filtered = np.zeros(n, dtype=bool)

    # 8. Open-World Decision Cascade (Hard Abstention Override)
    lam_use = (
        float(lambda_override)
        if lambda_override is not None
        else (float(th.lambda_ood) if (use_knn and scorer.knn is not None) else float("inf"))
    )
    dtr_use = float(th.delta_traffic) if (use_disagreement and use_conn and probs_img is not None) else OFF
    dtx_use = float(th.delta_text) if (use_disagreement and use_text) else OFF
    # Support legacy thresholds.json where delta_text is OFF and tau_s < OFF
    use_split_text = (th.delta_text < OFF) or (scorer.fusion is not None)
    verdict, reason, family = decide(
        probs_fused,
        q_text,
        rules,
        th.theta,
        th.tau_m,
        th.tau_s if (use_text and use_disagreement and not use_split_text) else OFF,
        ood_distance=ood_distance if (use_knn or ood_override is not None) else None,
        lambda_ood=lam_use,
        d_traffic=d_traffic if (use_disagreement and use_conn and probs_img is not None) else None,
        delta_traffic=dtr_use,
        d_text=d_text if use_split_text else None,
        delta_text=dtx_use,
        q_text_adj=q_text_adj if use_split_text else None,
        q_traffic=q_traffic if use_split_text else None,
        tier1_filtered=tier1_filtered if use_tier1 else None,
        class_names=names,
    )
    _ = (n_cls, msp_score)
    return ScoredBatch(
        logits_conn=logits_conn,
        probs_conn=probs_conn,
        z_conn=z_conn,
        logits_img=logits_img,
        probs_img=probs_img,
        z_img=z_img,
        q_text=q_text,
        l_text=l_text,
        z_text_raw=z_text_raw,
        logits_fused=logits_fused,
        probs_fused=probs_fused,
        z_fused=z_fused,
        ood_distance=ood_distance,
        ood_energy=ood_energy,
        d_traffic=d_traffic,
        d_text=d_text,
        q_text_adj=q_text_adj,
        q_traffic=q_traffic,
        tier1_probs=tier1_probs,
        tier1_filtered=tier1_filtered,
        rules=rules,
        verdict=verdict,
        reason=reason,
        family=family,
    )
