"""Shared tri-modal inference helper for evaluation, ablations, robustness, probes, efficiency, and failures.

Provides ONE deterministic code path through Tier-0 rules, Tier-1 MLP + hard beacon/string/upload bypass guard
(with TRUE Tier-2 compute short-circuiting on ``tier1_filtered`` indices), Stage-1 unimodal encoders
(ConnTransformer, TrafficImageCNN, MiniLM / ModernBERT), Stage-2 DecoupledFusionModule, Stage-1 / Dual-Mode
Deep kNN OOD, pre-fusion split disagreement, and Hard Abstention Override.
"""

import inspect
from dataclasses import dataclass

import numpy as np

from trilens.data.dataset import WindowSet, classes
from trilens.models.ood import energy_score, msp_score
from trilens.models.tier1 import detect_outbound_upload_nodns, tier1_should_escalate
from trilens.pipeline.triage import (
    OFF,
    Scorer,
    Thresholds,
    _filter_strings_for_text,
    apply_calibrated_logits,
    decide,
    prior_adjusted_logits,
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
    tier2_evaluated_count: int = 0


def _cal_dict(th: Thresholds, key: str) -> dict[str, object] | None:
    cals = getattr(th, "calibrators", None) or {}
    val = cals.get(key)
    return val if isinstance(val, dict) else None


def _slice_window_set(ws: WindowSet, indices: np.ndarray) -> WindowSet:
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


def _tier1_normal_probs_and_logits(tier1_probs: np.ndarray, n_cls: int) -> tuple[np.ndarray, np.ndarray]:
    """Convert Tier-1 attack probabilities for filtered benign windows into well-conditioned normal probs/logits."""
    n_skip = len(tier1_probs)
    p_atk = np.clip(tier1_probs.astype(np.float64), 1e-6, 0.5 - 1e-6)
    probs = np.zeros((n_skip, n_cls), dtype=np.float64)
    probs[:, 0] = 1.0 - p_atk
    if n_cls > 1:
        probs[:, 1:] = (p_atk / float(n_cls - 1))[:, None]
    logits = np.log(np.clip(probs, 1e-12, 1.0)).astype(np.float64)
    return probs, logits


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
    short_circuit_tier1: bool = True,
    ood_override: np.ndarray | None = None,
    lambda_override: float | None = None,
    hgb_probs: np.ndarray | None = None,
    hybrid_alpha: float = 0.5,
) -> ScoredBatch:
    """Run tri-modal scoring with TRUE Tier-1 compute short-circuiting and optional ablation masks.

    Executes Tier-0 rules and Tier-1 ``Tier1MLP`` + bypass guards FIRST; when ``short_circuit_tier1=True``
    (default), Tier-2 encoders (``ConnTransformer``, ``TrafficImageCNN``, ``Text``, ``DecoupledFusionModule``,
    and ``DeepKNN``) execute strictly on ``~tier1_filtered`` windows (T1-5).
    """
    n = len(ws)
    names = classes(cfg)
    n_cls = len(names)
    d_emb = int(getattr(cfg.scratch, "d_model", 256))
    text_dim = int(getattr(scorer, "text_embed_dim", cfg.fusion.text_dim))
    raw_strings = (
        [list(x or []) for x in ws.meta["strings"].to_list()]
        if "strings" in ws.meta.columns
        else [[] for _ in range(n)]
    )
    filtered_strings = [_filter_strings_for_text(scorer.rules, ss) for ss in raw_strings]

    # 1. Tier-0 rules & Tier-1 fast recall screener FIRST (true compute short-circuiting!)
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
    if use_tier1 and scorer.tier1 is not None and th.gamma_t1 > 0.0 and n > 0:
        tier1_probs = scorer.tier1_scores(ws, periodicity_peak=peaks)
        benign_string_cache = (
            {
                s
                for ss in filtered_strings
                for s in ss
                if (s in scorer.lru_cache) and (scorer.lru_cache.score_prob(s, default=1.0) < 0.5)
            }
            if filtered_strings
            else set()
        )
        t1_sig = inspect.signature(tier1_should_escalate).parameters
        t1_extra: dict[str, object] = {}
        if "outbound_upload_nodns" in t1_sig:
            t1_extra["outbound_upload_nodns"] = detect_outbound_upload_nodns(ws.events)
        esc_t1, _ = tier1_should_escalate(
            tier1_probs,
            th.gamma_t1,
            peaks,
            filtered_strings if cfg.tier1.bypass_uncached_strings else [[] for _ in filtered_strings],
            benign_string_cache=benign_string_cache,
            periodicity_threshold=cfg.tier1.periodicity_bypass_threshold,
            **t1_extra,
        )
        tier1_filtered = ~esc_t1
        # Never short-circuit away a Tier-0 rule hit
        for i, rh in enumerate(rules):
            if rh:
                tier1_filtered[i] = False
    else:
        tier1_probs = np.ones(n, dtype=np.float32)
        tier1_filtered = np.zeros(n, dtype=bool)

    # Active indices needing Tier-2 neural compute
    do_skip = bool(short_circuit_tier1 and use_tier1 and tier1_filtered.any())
    active_idx = np.flatnonzero(~tier1_filtered) if do_skip else np.arange(n, dtype=np.int64)
    n_act = int(len(active_idx))

    has_img_inputs = bool(
        use_image and scorer.image is not None and ws.rasters is not None and ws.series is not None
    )

    # Pre-allocate full-batch outputs
    logits_conn = np.zeros((n, n_cls), dtype=np.float64)
    probs_conn = np.zeros((n, n_cls), dtype=np.float64)
    z_conn = np.zeros((n, d_emb), dtype=np.float32)
    logits_img: np.ndarray | None = np.zeros((n, n_cls), dtype=np.float64) if has_img_inputs else None
    probs_img: np.ndarray | None = np.zeros((n, n_cls), dtype=np.float64) if has_img_inputs else None
    z_img: np.ndarray | None = np.zeros((n, d_emb), dtype=np.float32) if has_img_inputs else None
    q_text = np.full(n, np.nan, dtype=np.float64)
    l_text = np.full(n, np.nan, dtype=np.float64)
    z_text_raw = np.zeros((n, text_dim), dtype=np.float32)
    logits_fused = np.zeros((n, n_cls), dtype=np.float64)
    probs_fused = np.zeros((n, n_cls), dtype=np.float64)
    z_fused = np.zeros((n, d_emb), dtype=np.float32)
    ood_distance = np.zeros(n, dtype=np.float64)
    ood_energy = np.zeros(n, dtype=np.float64)
    d_traffic = np.zeros(n, dtype=np.float64)
    d_text = np.full(n, np.nan, dtype=np.float64)
    q_text_adj = np.full(n, np.nan, dtype=np.float64)
    q_traffic = np.zeros(n, dtype=np.float64)

    # Fill skipped windows cleanly from Tier-1 normal scores (zero Tier-2 forward passes!)
    if do_skip:
        skip_idx = np.flatnonzero(tier1_filtered)
        p_skip, lg_skip = _tier1_normal_probs_and_logits(tier1_probs[skip_idx], n_cls)
        probs_conn[skip_idx] = p_skip
        logits_conn[skip_idx] = lg_skip
        probs_fused[skip_idx] = p_skip
        logits_fused[skip_idx] = lg_skip
        ood_energy[skip_idx] = energy_score(lg_skip, th.temperature)
        q_traffic[skip_idx] = 1.0 - p_skip[:, 0]
        if probs_img is not None and logits_img is not None:
            probs_img[skip_idx] = p_skip
            logits_img[skip_idx] = lg_skip

    # 2. Tier-2 Stage-1 & Stage-2 neural compute strictly on active_idx
    if n_act > 0:
        ws_act = _slice_window_set(ws, active_idx) if n_act < n else ws
        raw_str_act = [raw_strings[int(i)] for i in active_idx] if n_act < n else raw_strings

        # Stage-1 Modality 1: ConnTransformer
        lc_a, zc_a = scorer.conn_logits_and_embed(ws_act)
        pc_a = apply_calibrated_logits(lc_a, _cal_dict(th, "conn"), th.temperature)
        d_emb_actual = int(zc_a.shape[1])
        if d_emb_actual != d_emb:
            z_conn = np.zeros((n, d_emb_actual), dtype=np.float32)
            z_fused = np.zeros((n, d_emb_actual), dtype=np.float32)
            if z_img is not None:
                z_img = np.zeros((n, d_emb_actual), dtype=np.float32)
            d_emb = d_emb_actual
        logits_conn[active_idx] = lc_a
        probs_conn[active_idx] = pc_a
        z_conn[active_idx] = zc_a

        # Stage-1 Modality 3: Dual-Branch TrafficImageCNN
        li_a: np.ndarray | None = None
        pi_a: np.ndarray | None = None
        zi_a: np.ndarray | None = None
        if has_img_inputs and ws_act.rasters is not None and ws_act.series is not None:
            li_a, zi_a = scorer.image_logits_and_embed(ws_act.rasters, ws_act.series)
            if li_a is not None and zi_a is not None:
                pi_a = apply_calibrated_logits(li_a, _cal_dict(th, "image"), th.temperature)
                if logits_img is not None and probs_img is not None and z_img is not None:
                    logits_img[active_idx] = li_a
                    probs_img[active_idx] = pi_a
                    z_img[active_idx] = zi_a

        # Stage-1 Modality 2: Production Text Encoder (MiniLM / ModernBERT via LRU cache)
        if use_text and scorer.text is not None:
            qt_a, lt_a, zt_a = scorer.string_scores_and_embed(
                raw_str_act,
                temperature=th.text_temperature,
                bias=th.text_bias,
                beta=th.beta_text,
            )
            if zt_a.shape[1] != z_text_raw.shape[1]:
                z_text_raw = np.zeros((n, int(zt_a.shape[1])), dtype=np.float32)
            q_text[active_idx] = qt_a
            l_text[active_idx] = lt_a
            z_text_raw[active_idx] = zt_a
        else:
            qt_a = np.full(n_act, np.nan, dtype=np.float64)
            zt_a = np.zeros((n_act, z_text_raw.shape[1]), dtype=np.float32)

        # Stage-2 DecoupledFusionModule
        has_text_a = ~np.isnan(qt_a)
        has_img_a = np.full(n_act, zi_a is not None, dtype=bool)
        has_conn_a = np.full(n_act, use_conn, dtype=bool)

        if scorer.fusion is not None:
            zc_in = zc_a if use_conn else np.zeros((n_act, d_emb), dtype=np.float32)
            zi_in = zi_a if zi_a is not None else np.zeros((n_act, d_emb), dtype=np.float32)
            zt_in = zt_a if use_text else np.zeros((n_act, z_text_raw.shape[1]), dtype=np.float32)
            present_a = np.stack([has_conn_a, has_text_a, has_img_a], axis=1)
            lf_a, zf_a = scorer.fusion_logits_and_embed(zc_in, zt_in, zi_in, present_a)
            cal_f = _cal_dict(th, "fusion")
            pf_a = apply_calibrated_logits(lf_a, cal_f, th.temperature)
        else:
            if use_conn or pi_a is None or li_a is None or zi_a is None:
                lf_a, pf_a, zf_a = lc_a, pc_a, zc_a
                cal_f = _cal_dict(th, "conn")
            else:
                lf_a, pf_a, zf_a = li_a, pi_a, zi_a
                cal_f = _cal_dict(th, "image")

        if hgb_probs is not None:
            pf_a = np.clip((1.0 - hybrid_alpha) * pf_a + hybrid_alpha * hgb_probs[active_idx], 1e-12, 1.0)
            pf_a /= pf_a.sum(axis=1, keepdims=True)

        logits_fused[active_idx] = lf_a
        probs_fused[active_idx] = pf_a
        z_fused[active_idx] = zf_a
        t_en = float(cal_f["temperature"]) if (cal_f and "temperature" in cal_f) else th.temperature
        ood_energy[active_idx] = energy_score(prior_adjusted_logits(lf_a, cal_f), t_en)

        # Deep kNN OOD (Stage-1 [z_conn || z_img] in v1.1/v1.2, or z_fused for legacy v1.0.0 banks)
        if ood_override is None and use_knn and scorer.knn is not None:
            ood_sig = inspect.signature(scorer.ood_distances).parameters
            ood_kw: dict[str, object] = {}
            if "n_events" in ood_sig:
                ood_kw["n_events"] = np.array([len(e) for e in ws_act.events], dtype=np.int64)
            if "z_conn" in ood_sig:
                ood_a = scorer.ood_distances(zf_a, z_conn=zc_a, z_img=zi_a, **ood_kw).astype(np.float64)
            else:
                ood_a = scorer.ood_distances(zf_a).astype(np.float64)
            ood_distance[active_idx] = ood_a

        # Pre-fusion split disagreement strictly from Stage-1 calibrated probabilities
        if use_disagreement and use_conn and pi_a is not None:
            d_traffic[active_idx] = traffic_disagreement(pc_a, pi_a)

        qc_a = 1.0 - pc_a[:, 0]
        if use_conn and pi_a is not None:
            qtr_a = 0.5 * (qc_a + (1.0 - pi_a[:, 0]))
        elif pi_a is not None and not use_conn:
            qtr_a = 1.0 - pi_a[:, 0]
        else:
            qtr_a = qc_a
        q_traffic[active_idx] = qtr_a

        if use_disagreement and use_text:
            dtx_a, qt_adj_a = text_disagreement(qt_a, qtr_a, pi_str=th.pi_str, pi_win=th.pi_win)
            d_text[active_idx] = dtx_a
            q_text_adj[active_idx] = qt_adj_a

    if ood_override is not None:
        ood_distance = np.asarray(ood_override, dtype=np.float64)

    # 3. Open-World Decision Cascade (Hard Abstention Override)
    lam_use = (
        float(lambda_override)
        if lambda_override is not None
        else (float(th.lambda_ood) if (use_knn and scorer.knn is not None) else float("inf"))
    )
    dtr_use = float(th.delta_traffic) if (use_disagreement and use_conn and probs_img is not None) else OFF
    dtx_use = float(th.delta_text) if (use_disagreement and use_text) else OFF
    use_split_text = (th.delta_text < OFF) or (scorer.fusion is not None)

    decide_params = inspect.signature(decide).parameters
    decide_extra: dict[str, object] = {}
    if "tau_text_high" in decide_params:
        th_tau_hi = float(getattr(th, "tau_text_high", OFF))
        decide_extra["tau_text_high"] = th_tau_hi if (use_text and use_disagreement) else OFF
    if "tau_text_high_space" in decide_params:
        decide_extra["tau_text_high_space"] = str(
            getattr(th, "tau_text_high_space", getattr(cfg.triage, "tau_text_high_space", "raw"))
        )
    if "require_normal_argmax" in decide_params:
        decide_extra["require_normal_argmax"] = bool(
            getattr(th, "require_normal_argmax", cfg.triage.require_normal_argmax)
        )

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
        **decide_extra,
    )
    _ = msp_score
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
        tier2_evaluated_count=n_act,
    )
