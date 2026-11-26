"""Four fast, high-ROI non-sealed Workbook Experiments for TriLens v1.4.

Executes strictly on frozen release checkpoints and non-sealed splits (``train``, ``val``, ``report_test``,
``CIC-IDS2017``, and ``strings.parquet`` — ZERO reads of ``sealed_test`` or ``UWF-ZeekData24``, ZERO mutation
of ``outputs/test_access.jsonl``, ``configs/thresholds.json``, or ``checkpoints/release/*``):

- **Exp #9 (`exp9_natural_text_counterfactuals_and_hard_neg`)**:
  Prefix-stratified (``[dns]``, ``[tls]``, ``[ua]/[uri]``) natural text counterfactuals holding traffic + rules
  + Tier-1 fixed (``text_on`` vs ``text_off`` vs 10-seed length-matched within-prefix shuffled text on ``val``
  and ``report_test``), plus ``strings.parquet`` ``hard_neg``-only AUROC vs ``shape_lr`` / ``char_ngram_lr``
  / length / entropy baselines.
- **Exp #3 (`exp3_analyst_queue_simulation`)**:
  Fixed-capacity analyst shift queue simulation (``K=30`` reviews/shift = 60 min @ 2 min/review, plus ``K=15,60``)
  comparing chronological FIFO, ``review_priority``-ranked window queue, and host-hour grouped episode queues
  (FIFO & priority-ranked) on ``report_test`` and ``CIC-IDS2017``.
- **Exp #8 (`exp8_causal_same_host_sparse_history`)**:
  Strictly causal (``prior_slot < cur_slot``) same-host prior lookback coverage (``30m``, ``2h``, ``24h``,
  ``any_prior``) on sparse ``n_events <= 2`` windows (specifically the 51 sparse ``backdoor`` windows in
  ``report_test``), plus val-cap-tuned causal history-escalation rule vs 50-seed shuffled-host-history control.
- **Exp #12 (`exp12_explanation_faithfulness_and_cost_frontier`)**:
  Single-mechanism counterfactual faithfulness matrix over emitted ``reason`` codes (and ``views_disagree``
  dissenting views), plus a 42-cell ``(C_miss, C_wrong_fam)`` cost-ratio sensitivity frontier comparing
  TriLens vs Connection-only + kNN vs Calibrated HGB vs Raw HGB.
"""

from __future__ import annotations

import inspect
import math
import re
from collections import defaultdict

import numpy as np
import polars as pl
from loguru import logger
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from trilens.data.dataset import UNKNOWN, WindowSet, classes, load_windows
from trilens.data.ledger import Ledger
from trilens.data.strings import shape_features
from trilens.evaluation import baselines as bl
from trilens.evaluation.costs import cost_per_1000
from trilens.evaluation.evaluate import _fit_hgb_bundle, _load_cic_window_set, _open_world_with_thresholds
from trilens.evaluation.lofo import host_hour_clusters
from trilens.evaluation.matched_budget import _decide_compat, _tune_on_val_for_cap
from trilens.evaluation.metrics import (
    benign_false_escalation,
    known_macro_f1,
    safe_ci_dict,
    unknown_to_normal_leakage,
)
from trilens.evaluation.scoring import ScoredBatch, _cal_dict, _slice_window_set, score_window_set
from trilens.models.ood import DeepKNN, l2_normalize
from trilens.models.text import aggregate_window_text, score_and_embed_strings
from trilens.models.train import predict_conn
from trilens.monitoring.monitor import DriftMonitor, _baseline_from_scored
from trilens.pipeline.triage import (
    OFF,
    Scorer,
    Thresholds,
    _filter_strings_for_text,
    apply_calibrated_logits,
    decide,
    dissenting_view_for_window,
    load_thresholds,
    text_disagreement,
)
from trilens.utils.config import Config, CostScenario
from trilens.utils.provenance import stamp, write_json

_TAG_RE = re.compile(r"^\[([a-zA-Z0-9_]+)\]\s*")


def _prefix_bucket(text: str) -> str:
    """Map prefixed IOC string to ``dns``, ``tls``, ``ua_uri``, or ``other``."""
    m = _TAG_RE.match(str(text).strip())
    tag = m.group(1).lower() if m else "other"
    if tag == "dns":
        return "dns"
    if tag == "tls":
        return "tls"
    if tag in ("ua", "uri"):
        return "ua_uri"
    return "other"


def _raw_prefix_tag(text: str) -> str:
    m = _TAG_RE.match(str(text).strip())
    return m.group(1).lower() if m else "other"


def _body_text(text: str) -> str:
    return _TAG_RE.sub("", str(text).strip())


def _shannon_entropy(s: str) -> float:
    if not s:
        return 0.0
    n = float(len(s))
    counts: dict[str, int] = {}
    for ch in s:
        counts[ch] = counts.get(ch, 0) + 1
    return float(-sum((c / n) * math.log2(c / n) for c in counts.values()))


# ---------------------------------------------------------------- Exp #9: Natural Text Counterfactuals & hard_neg


def shuffle_strings_within_prefix_length_matched(
    per_window_strings: list[list[str]],
    *,
    seed: int,
    n_length_bins: int = 4,
) -> list[list[str]]:
    """Permute string occurrences strictly within ``(prefix_bucket, length_quartile_bin)`` across windows.

    Preserves the exact window string count ``m``, exact prefix multiset of every window, exact global
    string multiset, and matched string length distribution while breaking semantic association between
    strings and windows.
    """
    rng = np.random.default_rng(seed)
    by_prefix: dict[str, list[tuple[int, int, str, int]]] = defaultdict(list)
    for wi, ss in enumerate(per_window_strings):
        for pi, s in enumerate(ss):
            pb = _prefix_bucket(s)
            by_prefix[pb].append((wi, pi, s, len(_body_text(s))))

    out = [list(ss) for ss in per_window_strings]
    for _pb, items in by_prefix.items():
        if len(items) < 2:
            continue
        lens = np.array([it[3] for it in items], dtype=np.float64)
        # Quartile edges within this prefix bucket
        qs = np.linspace(0.0, 1.0, n_length_bins + 1)[1:-1]
        edges = (
            np.unique(np.quantile(lens, qs))
            if len(items) >= n_length_bins * 2
            else np.array([], dtype=np.float64)
        )
        bins: dict[int, list[tuple[int, int, str]]] = defaultdict(list)
        for wi, pi, s, blen in items:
            b_idx = int(np.searchsorted(edges, blen, side="right")) if len(edges) > 0 else 0
            bins[b_idx].append((wi, pi, s))

        # Merge any tiny singleton/single-unique bin into a fallback prefix-wide pool so shuffling actually moves items
        fallback: list[tuple[int, int, str]] = []
        active_bins: list[list[tuple[int, int, str]]] = []
        for b_items in bins.values():
            if len({it[2] for it in b_items}) < 2:
                fallback.extend(b_items)
            else:
                active_bins.append(b_items)
        if len(fallback) >= 2 and len({it[2] for it in fallback}) >= 2:
            active_bins.append(fallback)
        elif fallback and active_bins:
            # Attach tiny fallback to the nearest bin
            active_bins[0].extend(fallback)

        for grp in active_bins:
            texts = [it[2] for it in grp]
            perm = rng.permutation(len(texts))
            for dst_idx, src_idx in enumerate(perm.tolist()):
                wi, pi, _ = grp[dst_idx]
                out[wi][pi] = texts[src_idx]
    return out


def _replay_text_counterfactual(
    scorer: Scorer,
    th: Thresholds,
    cfg: Config,
    ws: WindowSet,
    sb_base: ScoredBatch,
    per_window_strings: list[list[str]],
    *,
    use_text: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Replay Stage-2 fusion, text disagreement, and ``decide()`` holding Conn+Image+Rules+Tier-1+kNN fixed."""
    n = len(ws)
    names = classes(cfg)
    dim = int(getattr(scorer, "text_embed_dim", cfg.fusion.text_dim))
    active_idx = np.flatnonzero(~sb_base.tier1_filtered)

    probs_fused = sb_base.probs_fused.copy()
    q_text = np.full(n, np.nan, dtype=np.float64)
    d_text = np.full(n, np.nan, dtype=np.float64)
    q_text_adj = np.full(n, np.nan, dtype=np.float64)

    if len(active_idx) > 0:
        n_act = len(active_idx)
        qt_a = np.full(n_act, np.nan, dtype=np.float64)
        zt_a = np.zeros((n_act, dim), dtype=np.float32)

        if use_text and scorer.text is not None:
            for k_idx, wi in enumerate(active_idx.tolist()):
                ss = per_window_strings[wi]
                if not ss:
                    continue
                lgs: list[float] = []
                embs_i: list[np.ndarray] = []
                for s in ss:
                    entry = scorer.lru_cache.get(s)
                    if entry is not None:
                        lgs.append(entry[0])
                        embs_i.append(entry[1])
                if lgs:
                    q_i, _, z_i = aggregate_window_text(
                        np.array(lgs, dtype=np.float32),
                        np.stack(embs_i, axis=0),
                        temperature=float(th.text_temperature),
                        bias=float(th.text_bias),
                        beta=float(th.beta_text),
                        embed_dim=dim,
                    )
                    qt_a[k_idx] = q_i
                    zt_a[k_idx] = z_i

        has_text_a = ~np.isnan(qt_a)
        has_img_a = np.full(n_act, sb_base.z_img is not None, dtype=bool)
        has_conn_a = np.ones(n_act, dtype=bool)

        if scorer.fusion is not None:
            zc_a = sb_base.z_conn[active_idx]
            zi_a = (
                sb_base.z_img[active_idx]
                if sb_base.z_img is not None
                else np.zeros((n_act, zc_a.shape[1]), dtype=np.float32)
            )
            zt_in = zt_a if use_text else np.zeros((n_act, dim), dtype=np.float32)
            present_a = np.stack([has_conn_a, has_text_a, has_img_a], axis=1)
            lf_a, _ = scorer.fusion_logits_and_embed(zc_a, zt_in, zi_a, present_a)
            pf_a = apply_calibrated_logits(lf_a, _cal_dict(th, "fusion"), th.temperature)
            probs_fused[active_idx] = pf_a

        q_text[active_idx] = qt_a
        if use_text:
            dtx_a, qta_a = text_disagreement(
                qt_a, sb_base.q_traffic[active_idx], pi_str=float(th.pi_str), pi_win=float(th.pi_win)
            )
            d_text[active_idx] = dtx_a
            q_text_adj[active_idx] = qta_a

    use_split_text = (float(th.delta_text) < OFF) or (scorer.fusion is not None)
    decide_params = inspect.signature(decide).parameters
    extra: dict[str, object] = {}
    if "tau_text_high" in decide_params:
        extra["tau_text_high"] = float(getattr(th, "tau_text_high", OFF)) if use_text else OFF
    if "tau_text_high_space" in decide_params:
        extra["tau_text_high_space"] = str(
            getattr(th, "tau_text_high_space", getattr(cfg.triage, "tau_text_high_space", "raw"))
        )
    if "require_normal_argmax" in decide_params:
        extra["require_normal_argmax"] = bool(
            getattr(th, "require_normal_argmax", cfg.triage.require_normal_argmax)
        )

    verdict, reason, family = decide(
        probs_fused,
        q_text,
        sb_base.rules,
        float(th.theta),
        float(th.tau_m),
        float(th.tau_s) if (use_text and not use_split_text) else OFF,
        ood_distance=sb_base.ood_distance if scorer.knn is not None else None,
        lambda_ood=float(th.lambda_ood) if scorer.knn is not None else float("inf"),
        d_traffic=sb_base.d_traffic if sb_base.probs_img is not None else None,
        delta_traffic=float(th.delta_traffic) if sb_base.probs_img is not None else OFF,
        d_text=d_text if use_split_text else None,
        delta_text=float(th.delta_text) if use_text else OFF,
        q_text_adj=q_text_adj if use_split_text else None,
        q_traffic=sb_base.q_traffic if use_split_text else None,
        tier1_filtered=sb_base.tier1_filtered,
        class_names=names,
        **extra,
    )
    return probs_fused, verdict, reason, family, q_text


def _stratified_bootstrap_metric_ci(
    y_bin: np.ndarray,
    scores: np.ndarray,
    metric_fn,  # noqa: ANN001
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Stratified bootstrap 95% CI on a binary ranking metric (preserves exact pos/neg counts)."""
    y_arr = np.asarray(y_bin, dtype=np.int64)
    s_arr = np.asarray(scores, dtype=np.float64)
    pos = np.flatnonzero(y_arr == 1)
    neg = np.flatnonzero(y_arr == 0)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan"), float("nan"), float("nan")
    pt = float(metric_fn(y_arr, s_arr))
    rng = np.random.default_rng(seed)
    vals = np.empty(n_boot, dtype=np.float64)
    y_boot = np.concatenate([np.ones(len(pos), dtype=np.int64), np.zeros(len(neg), dtype=np.int64)])
    for b in range(n_boot):
        p_idx = pos[rng.integers(0, len(pos), size=len(pos))]
        n_idx = neg[rng.integers(0, len(neg), size=len(neg))]
        vals[b] = float(metric_fn(y_boot, np.concatenate([s_arr[p_idx], s_arr[n_idx]])))
    lo, hi = np.quantile(vals, [0.025, 0.975])
    return pt, float(lo), float(hi)


def _stratified_bootstrap_auroc_ci(
    y_bin: np.ndarray,
    scores: np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Stratified bootstrap 95% CI on binary AUROC (preserves exact pos/neg counts per resample)."""
    return _stratified_bootstrap_metric_ci(y_bin, scores, roc_auc_score, n_boot=n_boot, seed=seed)


def _paired_stratified_bootstrap_diff_ci(
    y_bin: np.ndarray,
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    metric_fn,  # noqa: ANN001
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, float] | None:
    """Paired stratified bootstrap 95% CI for ``metric(a) - metric(b)``; returns ``None`` if undefined."""
    y_arr = np.asarray(y_bin, dtype=np.int64)
    sa = np.asarray(scores_a, dtype=np.float64)
    sb = np.asarray(scores_b, dtype=np.float64)
    pos = np.flatnonzero(y_arr == 1)
    neg = np.flatnonzero(y_arr == 0)
    if len(pos) == 0 or len(neg) == 0:
        return None
    diff_pt = float(metric_fn(y_arr, sa)) - float(metric_fn(y_arr, sb))
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot, dtype=np.float64)
    y_boot = np.concatenate([np.ones(len(pos), dtype=np.int64), np.zeros(len(neg), dtype=np.int64)])
    for b in range(n_boot):
        p_idx = pos[rng.integers(0, len(pos), size=len(pos))]
        n_idx = neg[rng.integers(0, len(neg), size=len(neg))]
        sel = np.concatenate([p_idx, n_idx])
        diffs[b] = float(metric_fn(y_boot, sa[sel])) - float(metric_fn(y_boot, sb[sel]))
    lo, hi = np.quantile(diffs, [0.025, 0.975])
    return safe_ci_dict(diff_pt, float(lo), float(hi), digits=6, value_key="diff")


def build_protocol_split_hard_neg_table(
    te_y: np.ndarray,
    te_pfx: np.ndarray,
    hneg_mask: np.ndarray,
    p_minilm: np.ndarray | None,
    p_ngram: np.ndarray,
    p_shape: np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, object]:
    """Build the complete pooled + per-prefix hard-negative table with paired bootstrap CIs (PDF Finding 4)."""
    specs = (
        ("All prefixes pooled", "all", hneg_mask),
        ("DNS", "dns", hneg_mask & (te_pfx == "dns")),
        ("URI", "uri", hneg_mask & (te_pfx == "uri")),
        ("TLS", "tls", hneg_mask & (te_pfx == "tls")),
        ("User-Agent", "ua", hneg_mask & (te_pfx == "ua")),
    )
    rows: list[dict[str, object]] = []
    for p_label, p_key, m in specs:
        ys = te_y[m]
        n_s = int(m.sum())
        n_pos = int((ys == 1).sum())
        n_neg = int((ys == 0).sum())
        neg_m = ys == 0
        row: dict[str, object] = {
            "prefix_label": p_label,
            "prefix_key": p_key,
            "n_strings": n_s,
            "n_pos": n_pos,
            "n_neg": n_neg,
            "minilm_ap": None,
            "char_ngram_ap": None,
            "shape_ap": None,
            "minilm_auroc": None,
            "char_ngram_auroc": None,
            "shape_auroc": None,
            "minilm_ap_95ci": None,
            "char_ngram_ap_95ci": None,
            "minilm_minus_char_ngram_ap_95ci": None,
            "minilm_auroc_95ci": None,
            "char_ngram_auroc_95ci": None,
            "minilm_minus_char_ngram_auroc_95ci": None,
            "minilm_neg_score_mean": round(float(p_minilm[m][neg_m].mean()), 6)
            if (p_minilm is not None and neg_m.any())
            else None,
            "minilm_neg_score_p90": round(float(np.quantile(p_minilm[m][neg_m], 0.90)), 6)
            if (p_minilm is not None and neg_m.any())
            else None,
            "minilm_fpr_at_0_5": round(float((p_minilm[m][neg_m] >= 0.5).mean()), 6)
            if (p_minilm is not None and neg_m.any())
            else None,
            "char_ngram_neg_score_mean": round(float(p_ngram[m][neg_m].mean()), 6) if neg_m.any() else None,
            "char_ngram_neg_score_p90": round(float(np.quantile(p_ngram[m][neg_m], 0.90)), 6)
            if neg_m.any()
            else None,
            "char_ngram_fpr_at_0_5": round(float((p_ngram[m][neg_m] >= 0.5).mean()), 6)
            if neg_m.any()
            else None,
        }
        if n_pos > 0 and n_neg > 0:
            ng_s = p_ngram[m]
            sh_s = p_shape[m]
            ap_ng, ap_ng_lo, ap_ng_hi = _stratified_bootstrap_metric_ci(
                ys, ng_s, average_precision_score, n_boot=n_boot, seed=seed
            )
            auc_ng, auc_ng_lo, auc_ng_hi = _stratified_bootstrap_metric_ci(
                ys, ng_s, roc_auc_score, n_boot=n_boot, seed=seed
            )
            row["char_ngram_ap"] = round(ap_ng, 6)
            row["char_ngram_ap_95ci"] = [round(ap_ng_lo, 6), round(ap_ng_hi, 6)]
            row["char_ngram_auroc"] = round(auc_ng, 6)
            row["char_ngram_auroc_95ci"] = [round(auc_ng_lo, 6), round(auc_ng_hi, 6)]
            row["shape_ap"] = round(float(average_precision_score(ys, sh_s)), 6)
            row["shape_auroc"] = round(float(roc_auc_score(ys, sh_s)), 6)
            if p_minilm is not None:
                ml_s = p_minilm[m]
                ap_ml, ap_ml_lo, ap_ml_hi = _stratified_bootstrap_metric_ci(
                    ys, ml_s, average_precision_score, n_boot=n_boot, seed=seed
                )
                auc_ml, auc_ml_lo, auc_ml_hi = _stratified_bootstrap_metric_ci(
                    ys, ml_s, roc_auc_score, n_boot=n_boot, seed=seed
                )
                row["minilm_ap"] = round(ap_ml, 6)
                row["minilm_ap_95ci"] = [round(ap_ml_lo, 6), round(ap_ml_hi, 6)]
                row["minilm_auroc"] = round(auc_ml, 6)
                row["minilm_auroc_95ci"] = [round(auc_ml_lo, 6), round(auc_ml_hi, 6)]
                row["minilm_minus_char_ngram_ap_95ci"] = _paired_stratified_bootstrap_diff_ci(
                    ys, ml_s, ng_s, average_precision_score, n_boot=n_boot, seed=seed
                )
                row["minilm_minus_char_ngram_auroc_95ci"] = _paired_stratified_bootstrap_diff_ci(
                    ys, ml_s, ng_s, roc_auc_score, n_boot=n_boot, seed=seed
                )
        rows.append(row)

    return {
        "rows": rows,
        "by_prefix": {str(r["prefix_key"]): r for r in rows},
        "cross_prefix_calibration_note": (
            "Character n-gram LR wins AP within BOTH positive-bearing prefixes individually (DNS and URI), "
            "whereas MiniLM wins pooled AP across all 230 hard_neg strings because char n-gram assigns "
            "higher uncalibrated scores to benign URI/TLS/UA hard negatives relative to DNS positives, "
            "inverting the pooled ranking across protocol prefixes."
        ),
    }


def _run_exp9_text_counterfactuals_and_hard_neg(
    cfg: Config,
    scorer: Scorer,
    th: Thresholds,
    va: WindowSet,
    te: WindowSet,
    sb_va: ScoredBatch,
    sb_te: ScoredBatch,
    ledger: Ledger,
    *,
    n_shuffle_seeds: int = 10,
) -> dict[str, object]:
    """Exp #9: Prefix-stratified natural text counterfactuals + strings.parquet hard_neg-only audit."""
    n_cls = len(classes(cfg))

    def _subset_metrics(
        y: np.ndarray,
        probs: np.ndarray,
        verdict: np.ndarray,
        family: np.ndarray,
        q_text: np.ndarray,
        v_off: np.ndarray,
        mask: np.ndarray,
    ) -> dict[str, object]:
        cnt = int(mask.sum())
        if cnt == 0:
            return {"windows": 0}
        ys, ps, vs, fs, qs, vo = y[mask], probs[mask], verdict[mask], family[mask], q_text[mask], v_off[mask]
        ben, kn, unk = (ys == 0), (ys > 0), (ys == UNKNOWN)
        flips = vs != vo
        return {
            "windows": cnt,
            "benign_windows": int(ben.sum()),
            "known_attack_windows": int(kn.sum()),
            "unknown_attack_windows": int(unk.sum()),
            "known_macro_f1": round(float(known_macro_f1(ys, ps, n_cls)), 6)
            if (ys != UNKNOWN).any()
            else None,
            "unknown_to_normal_leakage": round(float(unknown_to_normal_leakage(ys, vs)), 6)
            if unk.any()
            else None,
            "benign_false_escalation": round(float(benign_false_escalation(ys, vs)), 6)
            if ben.any()
            else None,
            "cost_s1_per_1000": round(float(cost_per_1000(cfg.cost_scenarios.S1, ys, vs, fs)), 2),
            "verdict_flips_vs_text_off": int(flips.sum()),
            "benign_flips_vs_text_off": int((flips & ben).sum()),
            "known_attack_flips_vs_text_off": int((flips & kn).sum()),
            "unknown_attack_flips_vs_text_off": int((flips & unk).sum()),
            "q_text_mean_benign": round(float(np.nanmean(qs[ben])), 6)
            if (ben & ~np.isnan(qs)).any()
            else None,
            "q_text_mean_attack": round(float(np.nanmean(qs[ys != 0])), 6)
            if ((ys != 0) & ~np.isnan(qs)).any()
            else None,
        }

    # Ensure every scorable string across val & report_test is cached once in scorer.lru_cache
    for ws_sp in (va, te):
        raw_ss = [list(x or []) for x in ws_sp.meta["strings"].to_list()]
        scorer.string_scores_and_embed(
            raw_ss,
            temperature=float(th.text_temperature),
            bias=float(th.text_bias),
            beta=float(th.beta_text),
        )

    split_counterfactuals: dict[str, object] = {}
    for sp_name, ws_sp, sb_sp in (("val", va, sb_va), ("report_test", te, sb_te)):
        raw_ss = [list(x or []) for x in ws_sp.meta["strings"].to_list()]
        flt_ss = [_filter_strings_for_text(scorer.rules, ss) for ss in raw_ss]
        y = ws_sp.y

        # Prefix-stratified window masks
        prefix_sets = [{_prefix_bucket(s) for s in ss} for ss in flt_ss]
        strata = {
            "all_split": np.ones(len(ws_sp), dtype=bool),
            "all_string_bearing": np.array([len(ss) > 0 for ss in flt_ss], dtype=bool),
            "prefix_dns": np.array(["dns" in ps for ps in prefix_sets], dtype=bool),
            "prefix_dns_only": np.array([ps == {"dns"} for ps in prefix_sets], dtype=bool),
            "prefix_tls": np.array(["tls" in ps for ps in prefix_sets], dtype=bool),
            "prefix_ua_uri": np.array(["ua_uri" in ps for ps in prefix_sets], dtype=bool),
        }

        p_on, v_on, _, f_on, q_on = _replay_text_counterfactual(
            scorer, th, cfg, ws_sp, sb_sp, flt_ss, use_text=True
        )
        p_off, v_off, _, f_off, q_off = _replay_text_counterfactual(
            scorer, th, cfg, ws_sp, sb_sp, flt_ss, use_text=False
        )
        replay_match = float((v_on == sb_sp.verdict).mean())

        # 10-seed length-matched within-prefix shuffled text counterfactuals
        shuf_runs: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        for s_i in range(n_shuffle_seeds):
            shuf_ss = shuffle_strings_within_prefix_length_matched(flt_ss, seed=cfg.seed + 1000 + s_i)
            ps_i, vs_i, _, fs_i, qs_i = _replay_text_counterfactual(
                scorer, th, cfg, ws_sp, sb_sp, shuf_ss, use_text=True
            )
            shuf_runs.append((ps_i, vs_i, fs_i, qs_i))

        strata_out: dict[str, object] = {}
        for st_name, st_mask in strata.items():
            m_on = _subset_metrics(y, p_on, v_on, f_on, q_on, v_off, st_mask)
            m_off = _subset_metrics(y, p_off, v_off, f_off, q_off, v_off, st_mask)
            per_seed_shuf = [
                _subset_metrics(y, pr, vr, fr, qr, v_off, st_mask) for pr, vr, fr, qr in shuf_runs
            ]

            # Aggregate mean +- SD across shuffle seeds for numeric keys
            agg_shuf: dict[str, object] = {"seeds": n_shuffle_seeds}
            for k_num in (
                "known_macro_f1",
                "unknown_to_normal_leakage",
                "benign_false_escalation",
                "cost_s1_per_1000",
                "verdict_flips_vs_text_off",
                "benign_flips_vs_text_off",
                "unknown_attack_flips_vs_text_off",
                "q_text_mean_benign",
                "q_text_mean_attack",
            ):
                vals = [float(r[k_num]) for r in per_seed_shuf if r.get(k_num) is not None]  # type: ignore[arg-type]
                if vals:
                    agg_shuf[k_num] = {
                        "mean": round(float(np.mean(vals)), 6),
                        "sd": round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 6),
                        "min": round(float(np.min(vals)), 6),
                        "max": round(float(np.max(vals)), 6),
                    }
                else:
                    agg_shuf[k_num] = None

            strata_out[st_name] = {
                "counts": {
                    "windows": int(st_mask.sum()),
                    "benign": int((st_mask & (y == 0)).sum()),
                    "known_attack": int((st_mask & (y > 0)).sum()),
                    "unknown_attack": int((st_mask & (y == UNKNOWN)).sum()),
                    "has_both_benign_and_attack": bool(
                        (st_mask & (y == 0)).any() and (st_mask & (y != 0)).any()
                    ),
                },
                "text_on": m_on,
                "text_off": m_off,
                "text_shuffled_within_prefix_length_matched": agg_shuf,
            }

        split_counterfactuals[sp_name] = {
            "n_windows": len(ws_sp),
            "replay_exact_match_rate_vs_shipped": round(replay_match, 6),
            "n_shuffle_seeds": n_shuffle_seeds,
            "strata": strata_out,
        }

    # Part B: strings.parquet source-label purity & hard_neg-only AUROC vs simple baselines
    s_path = cfg.paths.processed / "strings.parquet"
    hard_neg_audit: dict[str, object] = {"available": False}
    if s_path.is_file():
        sdf = pl.read_parquet(s_path).with_columns(
            prefix=pl.col("text").str.extract(r"^\[([a-zA-Z0-9_]+)\]", 1).fill_null("other")
        )
        # 1. Source x label purity across entire strings.parquet
        purity_rows: list[dict[str, object]] = []
        for src_name in sorted(sdf["source"].unique().to_list()):
            sub = sdf.filter(pl.col("source") == src_name)
            n0 = int((sub["label"] == 0).sum())
            n1 = int((sub["label"] == 1).sum())
            sub_te = sub.filter(pl.col("split") == "test")
            purity_rows.append(
                {
                    "source": str(src_name),
                    "total_rows": int(sub.height),
                    "label_0_benign": n0,
                    "label_1_malicious": n1,
                    "is_single_label": bool(n0 == 0 or n1 == 0),
                    "test_label_0": int((sub_te["label"] == 0).sum()),
                    "test_label_1": int((sub_te["label"] == 1).sum()),
                }
            )
        tr_df = sdf.filter(pl.col("split") == "train")
        te_df = sdf.filter(pl.col("split") == "test")
        tr_texts = tr_df["text"].to_list()
        tr_y = tr_df["label"].to_numpy().astype(np.int64)
        tr_ids = tr_df["id"].to_list() if "id" in tr_df.columns else None
        te_texts = te_df["text"].to_list()
        te_y = te_df["label"].to_numpy().astype(np.int64)
        te_src = te_df["source"].to_numpy().astype(str)
        te_pfx = te_df["prefix"].to_numpy().astype(str)

        # Fit baselines on strings train (ledger-checked when IDs exist)
        try:
            m_shape = bl.shape_lr(tr_texts, tr_y, cfg.seed, ledger=ledger, ids=tr_ids)
            m_ngram = bl.char_ngram_lr(tr_texts, tr_y, cfg.seed, ledger=ledger, ids=tr_ids)
        except Exception:
            m_shape = bl.shape_lr(tr_texts, tr_y, cfg.seed)
            m_ngram = bl.char_ngram_lr(tr_texts, tr_y, cfg.seed)

        p_shape = m_shape.predict_proba(shape_features(te_texts))[:, 1]  # type: ignore[attr-defined]
        p_ngram = m_ngram.predict_proba(te_texts)[:, 1]  # type: ignore[attr-defined]
        te_lens = np.array([float(len(_body_text(t))) for t in te_texts], dtype=np.float64)
        te_ents = np.array([_shannon_entropy(_body_text(t)) for t in te_texts], dtype=np.float64)

        p_minilm_raw: np.ndarray | None = None
        p_minilm_cal: np.ndarray | None = None
        if scorer.text is not None and scorer.tok is not None:
            lg_te, _ = score_and_embed_strings(
                scorer.text, scorer.tok, te_texts, scorer._active_text_max_length()
            )
            p_minilm_raw = 1.0 / (1.0 + np.exp(-np.clip(lg_te.astype(np.float64), -40.0, 40.0)))
            p_minilm_cal = 1.0 / (
                1.0
                + np.exp(
                    -np.clip(
                        lg_te.astype(np.float64) / float(th.text_temperature) + float(th.text_bias),
                        -40.0,
                        40.0,
                    )
                )
            )

        def _eval_string_slice(mask: np.ndarray, *, with_ci: bool = False) -> dict[str, object]:
            ys = te_y[mask]
            n_pos = int((ys == 1).sum())
            n_neg = int((ys == 0).sum())
            out_s: dict[str, object] = {"n": int(mask.sum()), "n_pos": n_pos, "n_neg": n_neg}
            if n_pos == 0 or n_neg == 0:
                return out_s

            models_map: dict[str, tuple[np.ndarray, bool]] = {
                "shape_lr_char_len_entropy": (p_shape[mask], True),
                "char_ngram_lr": (p_ngram[mask], True),
                "body_length_only": (te_lens[mask], False),
                "body_entropy_only": (te_ents[mask], False),
            }
            if p_minilm_raw is not None and p_minilm_cal is not None:
                models_map["minilm_raw"] = (p_minilm_raw[mask], True)
                models_map["minilm_calibrated"] = (p_minilm_cal[mask], True)

            res_m: dict[str, object] = {}
            for m_name, (sc, is_prob) in models_map.items():
                auroc = float(roc_auc_score(ys, sc))
                ap = float(average_precision_score(ys, sc))
                entry: dict[str, object] = {
                    "auroc": round(auroc, 6),
                    "average_precision": round(ap, 6),
                }
                if with_ci:
                    _, lo, hi = _stratified_bootstrap_auroc_ci(ys, sc, n_boot=2000, seed=cfg.seed)
                    entry["auroc_95ci"] = [round(lo, 6), round(hi, 6)]
                if is_prob:
                    pred05 = (sc >= 0.5).astype(np.int64)
                    entry["f1_at_0_5"] = round(float(f1_score(ys, pred05, zero_division=0)), 6)
                    entry["tpr_at_0_5"] = round(float((pred05[ys == 1] == 1).mean()), 6)
                    entry["fpr_at_0_5"] = round(float((pred05[ys == 0] == 1).mean()), 6)
                res_m[m_name] = entry
            out_s["models"] = res_m
            return out_s

        hneg_mask = te_src == "hard_neg"
        hneg_by_pfx: dict[str, object] = {}
        for pfx in sorted(set(te_pfx[hneg_mask].tolist())):
            hneg_by_pfx[pfx] = _eval_string_slice(hneg_mask & (te_pfx == pfx), with_ci=False)

        protocol_split_tbl = build_protocol_split_hard_neg_table(
            te_y, te_pfx, hneg_mask, p_minilm_raw, p_ngram, p_shape, n_boot=2000, seed=cfg.seed
        )

        # Frozen-model source/group-stratified & temporal/block stability check (0 retraining, 0 sealed reads!)
        source_prefix_breakdown: list[dict[str, object]] = []
        for src_v in sorted(set(te_src.tolist())):
            for pfx_v in sorted(set(te_pfx[te_src == src_v].tolist())):
                sm = (te_src == src_v) & (te_pfx == pfx_v)
                ys_m = te_y[sm]
                n_m = int(sm.sum())
                entry_sp: dict[str, object] = {
                    "source": src_v,
                    "prefix": pfx_v,
                    "n": n_m,
                    "n_pos": int((ys_m == 1).sum()),
                    "n_neg": int((ys_m == 0).sum()),
                    "char_ngram_acc_at_0_5": round(
                        float(((p_ngram[sm] >= 0.5).astype(np.int64) == ys_m).mean()), 6
                    ),
                    "shape_acc_at_0_5": round(
                        float(((p_shape[sm] >= 0.5).astype(np.int64) == ys_m).mean()), 6
                    ),
                }
                if p_minilm_raw is not None:
                    entry_sp["minilm_raw_acc_at_0_5"] = round(
                        float(((p_minilm_raw[sm] >= 0.5).astype(np.int64) == ys_m).mean()), 6
                    )
                    entry_sp["minilm_raw_score_mean"] = round(float(p_minilm_raw[sm].mean()), 6)
                source_prefix_breakdown.append(entry_sp)

        umudga_group_stability: dict[str, object] = {"available": False}
        if "group" in te_df.columns:
            te_grp = te_df["group"].fill_null("none").to_numpy().astype(str)
            umu_m = te_src == "umudga"
            if umu_m.any():
                grp_rows: list[dict[str, object]] = []
                for g_v in sorted(set(te_grp[umu_m].tolist())):
                    gm = umu_m & (te_grp == g_v)
                    row_g: dict[str, object] = {
                        "dga_family_group": g_v,
                        "n": int(gm.sum()),
                        "char_ngram_recall_at_0_5": round(float((p_ngram[gm] >= 0.5).mean()), 6),
                        "shape_recall_at_0_5": round(float((p_shape[gm] >= 0.5).mean()), 6),
                    }
                    if p_minilm_raw is not None:
                        row_g["minilm_raw_recall_at_0_5"] = round(float((p_minilm_raw[gm] >= 0.5).mean()), 6)
                        row_g["minilm_raw_score_mean"] = round(float(p_minilm_raw[gm].mean()), 6)
                    grp_rows.append(row_g)
                ml_recs = [
                    float(r["minilm_raw_recall_at_0_5"]) for r in grp_rows if "minilm_raw_recall_at_0_5" in r
                ]  # type: ignore[arg-type]
                ng_recs = [float(r["char_ngram_recall_at_0_5"]) for r in grp_rows]  # type: ignore[arg-type]
                umudga_group_stability = {
                    "available": True,
                    "n_heldout_dga_groups": len(grp_rows),
                    "minilm_group_recall_min_median_max": (
                        [round(min(ml_recs), 4), round(float(np.median(ml_recs)), 4), round(max(ml_recs), 4)]
                        if ml_recs
                        else None
                    ),
                    "char_ngram_group_recall_min_median_max": (
                        [round(min(ng_recs), 4), round(float(np.median(ng_recs)), 4), round(max(ng_recs), 4)]
                        if ng_recs
                        else None
                    ),
                    "groups": grp_rows,
                }

        # Chronological temporal-block stability on report_test natural windows (early half vs late half)
        te_raw_ss = [list(x or []) for x in te.meta["strings"].to_list()]
        te_flt_ss = [_filter_strings_for_text(scorer.rules, ss) for ss in te_raw_ss]
        _, v_te_on, _, _, _ = _replay_text_counterfactual(
            scorer, th, cfg, te, sb_te, te_flt_ss, use_text=True
        )
        _, v_te_off, _, _, _ = _replay_text_counterfactual(
            scorer, th, cfg, te, sb_te, te_flt_ss, use_text=False
        )
        te_slots = te.meta["slot"].to_numpy().astype(np.int64)
        te_grps_w = te.meta["group"].to_numpy().astype(str)
        order_t = np.argsort(te_slots, kind="mergesort")
        half_n = len(order_t) // 2
        early_idx = order_t[:half_n]
        late_idx = order_t[half_n:]
        has_sc_arr = np.array([len(ss) > 0 for ss in te_flt_ss], dtype=bool)
        flips_arr = v_te_on != v_te_off

        def _tblock(idxs: np.ndarray) -> dict[str, object]:
            by_g: dict[str, int] = {}
            for gi in idxs[flips_arr[idxs]].tolist():
                gk = str(te_grps_w[gi])
                by_g[gk] = by_g.get(gk, 0) + 1
            return {
                "n_windows": int(len(idxs)),
                "slot_range": [int(te_slots[idxs].min()), int(te_slots[idxs].max())] if len(idxs) else None,
                "n_scorable_string_windows": int(has_sc_arr[idxs].sum()),
                "natural_verdict_changes_text_on_vs_off": int(flips_arr[idxs].sum()),
                "benign_verdict_changes": int((flips_arr[idxs] & (te.y[idxs] == 0)).sum()),
                "attack_verdict_changes": int((flips_arr[idxs] & (te.y[idxs] != 0)).sum()),
                "changes_by_group": dict(sorted(by_g.items())),
            }

        # Controlled A11 beacon recall side-by-side (zero sealed reads)
        controlled_beacon_check: dict[str, object] = {"available": False}
        try:
            from trilens.evaluation.ablations import build_a11_beacon_benchmark

            a11_ws = build_a11_beacon_benchmark(cfg, va, seed=cfg.seed)
            if a11_ws is not None and len(a11_ws) > 0:
                sb_a11_on = score_window_set(
                    scorer, a11_ws, th, cfg, use_text=True, short_circuit_tier1=False
                )
                sb_a11_off = score_window_set(
                    scorer, a11_ws, th, cfg, use_text=False, short_circuit_tier1=False
                )
                controlled_beacon_check = {
                    "available": True,
                    "n_beacons": len(a11_ws),
                    "recall_text_on": round(float((sb_a11_on.verdict != "normal").mean()), 4),
                    "recall_text_off": round(float((sb_a11_off.verdict != "normal").mean()), 4),
                    "caught_text_on": int((sb_a11_on.verdict != "normal").sum()),
                    "caught_text_off": int((sb_a11_off.verdict != "normal").sum()),
                }
        except Exception as exc:
            controlled_beacon_check = {"available": False, "error": str(exc)}

        hard_neg_audit = {
            "available": True,
            "source_label_purity": purity_rows,
            "non_hard_neg_all_single_label": all(
                bool(r["is_single_label"]) for r in purity_rows if r["source"] != "hard_neg"
            ),
            "all_strings_test": _eval_string_slice(np.ones(len(te_y), dtype=bool), with_ci=False),
            "hard_neg_only_test": _eval_string_slice(hneg_mask, with_ci=True),
            "hard_neg_by_prefix": hneg_by_pfx,
            "protocol_split_hard_neg_table": protocol_split_tbl,
            "source_group_and_temporal_stability_check": {
                "zero_retraining": True,
                "sealed_test_touched": False,
                "strings_test_by_source_and_prefix": source_prefix_breakdown,
                "umudga_heldout_dga_family_group_stability": umudga_group_stability,
                "report_test_temporal_blocks": {
                    "total_natural_verdict_changes": int(flips_arr.sum()),
                    "early_half": _tblock(early_idx),
                    "late_half": _tblock(late_idx),
                },
                "controlled_a11_beacon_recall": controlled_beacon_check,
            },
        }

    return {
        "experiment": "Exp #9: Source-Matched Natural Text Counterfactuals & strings.parquet hard_neg Audit",
        "natural_text_counterfactuals": split_counterfactuals,
        "strings_parquet_hard_neg_audit": hard_neg_audit,
    }


# ---------------------------------------------------------------- Exp #3: Realistic Analyst Queue Simulation


def compute_review_priority(sb: ScoredBatch, th: Thresholds) -> np.ndarray:
    """Compute exact per-window triage priority matching ``demo.py::_separated_confidence`` & ``ood_norm``."""
    n = len(sb.verdict)
    prio = np.zeros(n, dtype=np.float64)
    lam = max(float(th.lambda_ood), 1e-6)
    d_score = np.maximum(
        np.clip(sb.d_traffic.astype(np.float64), 0.0, 1.0),
        np.clip(np.nan_to_num(sb.d_text.astype(np.float64), nan=0.0), 0.0, 1.0),
    )
    for i in range(n):
        v = str(sb.verdict[i])
        r = str(sb.reason[i])
        p_row = sb.probs_fused[i]
        p_norm = float(np.clip(p_row[0], 0.0, 1.0))
        if v == "normal":
            prio[i] = 0.0
        elif v == "malicious":
            if r == "tier0_rule":
                prio[i] = 1.0
            else:
                fam = int(sb.family[i])
                prio[i] = (
                    float(np.clip(p_row[fam], 0.0, 1.0))
                    if fam >= 0
                    else float(np.clip(1.0 - p_norm, 0.0, 1.0))
                )
        else:
            ood_d = max(0.0, float(sb.ood_distance[i]))
            if r == "ood_knn":
                raw_urg = (
                    0.5 + 0.5 * (1.0 - float(np.exp(-max(ood_d - lam, 0.0) / lam)))
                    if ood_d >= lam
                    else 0.5 * (ood_d / lam)
                )
                ood_norm = float(np.clip(raw_urg, 0.0, 0.9999))
            else:
                ood_norm = 0.0
            prio[i] = float(np.clip(max(1.0 - p_norm, float(d_score[i]), ood_norm), 0.0, 1.0))
    return prio


def simulate_analyst_queue(
    ws: WindowSet,
    verdict: np.ndarray,
    priority: np.ndarray,
    *,
    window_seconds: int = 300,
    capacities: tuple[int, ...] = (15, 30, 60),
    minutes_per_review: float = 2.0,
    queue_scope: str = "all_escalated",
) -> dict[str, object]:
    """Simulate fixed-capacity analyst queues comparing FIFO, priority, and host-hour episode grouping."""
    v_arr = np.asarray(verdict)
    p_arr = np.asarray(priority, dtype=np.float64)
    y = ws.y
    esc_mask = (v_arr == "anomalous") if queue_scope == "anomalous_only" else (v_arr != "normal")
    esc_idx = np.flatnonzero(esc_mask)

    hosts = ws.meta["orig_h"].to_numpy().astype(str)
    wids = (
        ws.meta["window_id"].to_numpy().astype(str)
        if "window_id" in ws.meta.columns
        else np.array([f"w{i}" for i in range(len(ws))], dtype=str)
    )
    slots = (
        ws.meta["slot"].to_numpy().astype(np.int64)
        if "slot" in ws.meta.columns
        else np.arange(len(ws), dtype=np.int64)
    )
    hh = host_hour_clusters(ws.meta, window_seconds)

    # Ground-truth episodes among ALL escalated windows in this scope (and across entire split)
    all_atk_eps = set(hh[y != 0].tolist())
    all_unk_eps = set(hh[y == UNKNOWN].tolist())
    esc_atk_eps = set(hh[esc_mask & (y != 0)].tolist())
    esc_unk_eps = set(hh[esc_mask & (y == UNKNOWN)].tolist())
    esc_unk_hosts = set(hosts[esc_mask & (y == UNKNOWN)].tolist())

    # Build window-level items
    win_items = [
        {
            "item_id": str(wids[i]),
            "slot": int(slots[i]),
            "priority": float(p_arr[i]),
            "episode": str(hh[i]),
            "host": str(hosts[i]),
            "verdict": str(v_arr[i]),
            "is_anomalous": bool(v_arr[i] == "anomalous"),
            "has_attack": bool(y[i] != 0),
            "has_unknown": bool(y[i] == UNKNOWN),
            "is_benign_only": bool(y[i] == 0),
            "n_windows": 1,
        }
        for i in esc_idx.tolist()
    ]

    # Build host-hour episode-level items (1 analyst review covers the entire host-hour episode)
    ep_groups: dict[str, list[int]] = defaultdict(list)
    for i in esc_idx.tolist():
        ep_groups[str(hh[i])].append(i)
    ep_items = []
    for ep_id, idxs in ep_groups.items():
        idxs_arr = np.asarray(idxs, dtype=np.int64)
        ep_items.append(
            {
                "item_id": ep_id,
                "slot": int(slots[idxs_arr].min()),
                "priority": float(p_arr[idxs_arr].max()),
                "episode": ep_id,
                "host": str(hosts[idxs_arr[0]]),
                "is_anomalous": bool((v_arr[idxs_arr] == "anomalous").any()),
                "has_attack": bool((y[idxs_arr] != 0).any()),
                "has_unknown": bool((y[idxs_arr] == UNKNOWN).any()),
                "is_benign_only": bool((y[idxs_arr] == 0).all()),
                "n_windows": int(len(idxs_arr)),
            }
        )

    def _reserved_unknown_lane_order(items_in: list[dict[str, object]]) -> list[dict[str, object]]:
        """Interleave anomalous deferrals and malicious alerts 1:1 (50% reserved unknown lane, backfill if depleted)."""
        anom_lane = sorted(
            (d for d in items_in if bool(d["is_anomalous"])),
            key=lambda d: (-float(d["priority"]), int(d["slot"]), str(d["item_id"])),
        )
        mal_lane = sorted(
            (d for d in items_in if not bool(d["is_anomalous"])),
            key=lambda d: (-float(d["priority"]), int(d["slot"]), str(d["item_id"])),
        )
        merged: list[dict[str, object]] = []
        ia, im = 0, 0
        while ia < len(anom_lane) or im < len(mal_lane):
            if ia < len(anom_lane):
                merged.append(anom_lane[ia])
                ia += 1
            if im < len(mal_lane):
                merged.append(mal_lane[im])
                im += 1
        return merged

    ordered_policies: dict[str, list[dict[str, object]]] = {
        "fifo_chronological": sorted(win_items, key=lambda d: (int(d["slot"]), str(d["item_id"]))),
        "review_priority_ranked": sorted(
            win_items, key=lambda d: (-float(d["priority"]), int(d["slot"]), str(d["item_id"]))
        ),
        "reserved_unknown_lane_window_priority": _reserved_unknown_lane_order(win_items),
        "host_hour_episode_fifo": sorted(ep_items, key=lambda d: (int(d["slot"]), str(d["item_id"]))),
        "host_hour_episode_priority": sorted(
            ep_items, key=lambda d: (-float(d["priority"]), int(d["slot"]), str(d["item_id"]))
        ),
        "reserved_unknown_lane_episode_priority": _reserved_unknown_lane_order(ep_items),
    }

    by_capacity: dict[str, dict[str, object]] = {}
    for cap_k in capacities:
        pol_res: dict[str, object] = {}
        for pol_name, items in ordered_policies.items():
            n_items = len(items)
            reviewed = items[:cap_k]
            n_rev = len(reviewed)
            overflow = max(0, n_items - cap_k)

            caught_atk_eps: set[str] = set()
            caught_unk_eps: set[str] = set()
            caught_unk_hosts: set[str] = set()
            first_atk_rank: int | None = None
            first_unk_rank: int | None = None
            unk_ep_first_rank: dict[str, int] = {}
            ben_fp_reviews = 0
            atk_reviews = 0

            for r_idx, it in enumerate(reviewed):
                if bool(it["is_benign_only"]):
                    ben_fp_reviews += 1
                if bool(it["has_attack"]):
                    atk_reviews += 1
                    caught_atk_eps.add(str(it["episode"]))
                    if first_atk_rank is None:
                        first_atk_rank = r_idx
                if bool(it["has_unknown"]):
                    ep_k = str(it["episode"])
                    caught_unk_eps.add(ep_k)
                    caught_unk_hosts.add(str(it["host"]))
                    if first_unk_rank is None:
                        first_unk_rank = r_idx
                    if ep_k not in unk_ep_first_rank:
                        unk_ep_first_rank[ep_k] = r_idx

            med_unk_min = (
                round(float(np.median([(r + 1) * minutes_per_review for r in unk_ep_first_rank.values()])), 2)
                if unk_ep_first_rank
                else None
            )
            pol_res[pol_name] = {
                "total_queue_items": n_items,
                "reviewed_items": n_rev,
                "overflow_items": overflow,
                "unique_attack_episodes_caught": len(caught_atk_eps),
                "unique_attack_episode_recall_of_escalated": round(
                    len(caught_atk_eps) / max(len(esc_atk_eps), 1), 6
                )
                if esc_atk_eps
                else None,
                "unique_unknown_episodes_caught": len(caught_unk_eps),
                "unique_unknown_episode_recall_of_escalated": round(
                    len(caught_unk_eps) / max(len(esc_unk_eps), 1), 6
                )
                if esc_unk_eps
                else None,
                "unique_unknown_episode_recall_of_all_split": round(
                    len(caught_unk_eps) / max(len(all_unk_eps), 1), 6
                )
                if all_unk_eps
                else None,
                "distinct_unknown_hosts_caught": len(caught_unk_hosts),
                "benign_fp_reviews_in_K": ben_fp_reviews,
                "benign_minutes_spent_in_K": round(ben_fp_reviews * minutes_per_review, 2),
                "attack_precision_at_K": round(atk_reviews / max(n_rev, 1), 6) if n_rev > 0 else None,
                "time_to_first_attack_review_min": round((first_atk_rank + 1) * minutes_per_review, 2)
                if first_atk_rank is not None
                else None,
                "time_to_first_unknown_review_min": round((first_unk_rank + 1) * minutes_per_review, 2)
                if first_unk_rank is not None
                else None,
                "median_time_to_unknown_episode_review_min": med_unk_min,
            }
        by_capacity[f"K_{cap_k}"] = pol_res

    return {
        "queue_scope": queue_scope,
        "minutes_per_review": minutes_per_review,
        "total_windows_in_split": len(ws),
        "total_escalated_windows": int(len(esc_idx)),
        "total_escalated_host_hour_episodes": len(ep_items),
        "split_unique_attack_episodes_total": len(all_atk_eps),
        "split_unique_unknown_episodes_total": len(all_unk_eps),
        "escalated_unique_attack_episodes": len(esc_atk_eps),
        "escalated_unique_unknown_episodes": len(esc_unk_eps),
        "escalated_distinct_unknown_hosts": len(esc_unk_hosts),
        "by_capacity": by_capacity,
    }


def simulate_chronological_shift_queue(
    ws: WindowSet,
    verdict: np.ndarray,
    priority: np.ndarray,
    *,
    window_seconds: int = 300,
    capacities: tuple[int, ...] = (15, 30),
    minutes_per_review: float = 2.0,
    shift_start_times: list[float] | None = None,
) -> dict[str, object]:
    """TRUE chronological arrival-stream & multi-shift clinic queue replay (strictly causal).

    Simulates ONE single timestamp-ordered arrival stream across daily clinic triage shifts (or explicit
    ``shift_start_times``), comparing:
    - ``fifo``: ungrouped window-level chronological FIFO
    - ``host_hour_episode_fifo``: host-hour episode chronological FIFO
    - ``host_hour_episode_priority``: host-hour episode priority-ranked (causal priority as of ``review_clock``)
    - ``reserved_unknown_lane_episode``: host-hour episode with 50% reserved unfamiliar-case (``anomalous``) lane

    Strict causality invariant: at every review slot ``review_clock``, the reviewer sees ONLY windows/episodes
    whose arrival timestamp satisfies ``arrival_ts <= review_clock``. Priority and ``anomalous`` lane membership
    of an episode are evaluated strictly from its arrived windows (``window_arrival_ts <= review_clock``).
    Unfinished items carry over into subsequent shifts. Arrival-to-review delay is measured strictly from
    actual timestamps (``(review_ts - arrival_ts) / 60.0``), NEVER ``rank * minutes_per_review``.
    """
    v_arr = np.asarray(verdict, dtype=object)
    p_arr = np.asarray(priority, dtype=np.float64)
    y = ws.y
    esc_mask = v_arr != "normal"
    esc_idx = np.flatnonzero(esc_mask)

    hosts = ws.meta["orig_h"].to_numpy().astype(str)
    wids = (
        ws.meta["window_id"].to_numpy().astype(str)
        if "window_id" in ws.meta.columns
        else np.array([f"w{i}" for i in range(len(ws))], dtype=str)
    )
    slots = (
        ws.meta["slot"].to_numpy().astype(np.int64)
        if "slot" in ws.meta.columns
        else np.arange(len(ws), dtype=np.int64)
    )
    # Each 5-minute window closes and arrives at the analyst queue at (slot + 1) * window_seconds
    win_arr_ts = (slots + 1) * int(window_seconds)
    hh = host_hour_clusters(ws.meta, window_seconds)

    all_atk_eps = set(hh[y != 0].tolist())
    all_unk_eps = set(hh[y == UNKNOWN].tolist())
    esc_atk_eps = set(hh[esc_mask & (y != 0)].tolist())
    esc_unk_eps = set(hh[esc_mask & (y == UNKNOWN)].tolist())

    # Determine shift start clocks (one shift per active calendar day with escalated arrivals by default)
    if shift_start_times is not None:
        shift_specs: list[tuple[int, float]] = [
            (idx, float(t)) for idx, t in enumerate(sorted(shift_start_times))
        ]
    elif len(esc_idx) > 0:
        esc_days = (slots[esc_idx] * int(window_seconds)) // 86400
        shift_specs = []
        for day_val in sorted(set(esc_days.tolist())):
            day_mask = esc_days == day_val
            # Daily clinic triage shift runs at the end of active day `day_val` (causally after all day `day_val` arrivals,
            # strictly before any day `day_val + 1` arrivals)
            day_end_ts = float(win_arr_ts[esc_idx[day_mask]].max())
            shift_specs.append((int(day_val), day_end_ts))
    else:
        shift_specs = []

    review_sec = float(minutes_per_review) * 60.0

    # Pre-build window items (for ungrouped FIFO) and episode items (for grouped policies)
    win_records: list[dict[str, object]] = []
    for i in esc_idx.tolist():
        win_records.append(
            {
                "item_id": str(wids[i]),
                "arrival_ts": float(win_arr_ts[i]),
                "episode": str(hh[i]),
                "host": str(hosts[i]),
                "has_attack": bool(y[i] != 0),
                "has_unknown": bool(y[i] == UNKNOWN),
                "is_benign_only": bool(y[i] == 0),
                "windows": [(float(win_arr_ts[i]), float(p_arr[i]), bool(v_arr[i] == "anomalous"))],
            }
        )
    win_records.sort(key=lambda d: (float(d["arrival_ts"]), str(d["item_id"])))

    ep_to_idxs: dict[str, list[int]] = defaultdict(list)
    for i in esc_idx.tolist():
        ep_to_idxs[str(hh[i])].append(i)
    ep_records: list[dict[str, object]] = []
    for ep_id, idxs in ep_to_idxs.items():
        ia = np.asarray(idxs, dtype=np.int64)
        w_tuples = sorted(
            [(float(win_arr_ts[j]), float(p_arr[j]), bool(v_arr[j] == "anomalous")) for j in ia.tolist()],
            key=lambda t: t[0],
        )
        ep_records.append(
            {
                "item_id": ep_id,
                "arrival_ts": float(w_tuples[0][0]),
                "episode": ep_id,
                "host": str(hosts[ia[0]]),
                "has_attack": bool((y[ia] != 0).any()),
                "has_unknown": bool((y[ia] == UNKNOWN).any()),
                "is_benign_only": bool((y[ia] == 0).all()),
                "windows": w_tuples,
            }
        )
    ep_records.sort(key=lambda d: (float(d["arrival_ts"]), str(d["item_id"])))

    def _causal_state(item: dict[str, object], clock: float) -> tuple[float, bool]:
        """Priority and anomalous-lane status computed STRICTLY from windows arrived by ``clock``."""
        w_list: list[tuple[float, float, bool]] = item["windows"]  # type: ignore[assignment]
        max_p = -1.0
        any_anom = False
        for w_ts, w_p, w_anom in w_list:
            if w_ts <= clock:
                if w_p > max_p:
                    max_p = w_p
                if w_anom:
                    any_anom = True
            else:
                break
        return max(max_p, 0.0), any_anom

    def _delay_stats(delays: list[float]) -> dict[str, float | None]:
        if not delays:
            return {"count": 0, "median": None, "p90": None, "p95": None, "max": None}
        arr = np.asarray(delays, dtype=np.float64)
        return {
            "count": int(len(arr)),
            "median": round(float(np.quantile(arr, 0.50)), 2),
            "p90": round(float(np.quantile(arr, 0.90)), 2),
            "p95": round(float(np.quantile(arr, 0.95)), 2),
            "max": round(float(np.max(arr)), 2),
        }

    def _run_policy(pol_name: str, cap_k: int) -> dict[str, object]:
        items = win_records if pol_name == "fifo" else ep_records
        unreviewed_ids: set[str] = {str(it["item_id"]) for it in items}
        by_id = {str(it["item_id"]): it for it in items}

        caught_atk_eps: set[str] = set()
        caught_unk_eps: set[str] = set()
        caught_unk_hosts: set[str] = set()
        unk_ep_first_delay: dict[str, float] = {}
        all_delays: list[float] = []
        benign_reviews = 0
        attack_reviews = 0
        total_reviewed = 0
        max_closing_backlog = 0
        per_shift_rows: list[dict[str, object]] = []
        prev_shift_end = -float("inf")
        causality_violations = 0

        for s_idx, (day_id, shift_start) in enumerate(shift_specs):
            shift_end_cutoff = shift_start + max(cap_k - 1, 0) * review_sec
            # Opening backlog = unreviewed items arrived at or before previous shift's cutoff
            opening_backlog = sum(
                1 for iid in unreviewed_ids if float(by_id[iid]["arrival_ts"]) <= prev_shift_end
            )
            # New arrivals between prev_shift_end and this shift's start
            new_arrivals = sum(1 for it in items if prev_shift_end < float(it["arrival_ts"]) <= shift_start)
            demand = opening_backlog + new_arrivals
            regime = "bursty" if demand > cap_k else "quiet"

            shift_reviewed = 0
            shift_ben_fp = 0
            shift_unk_new: set[str] = set()
            shift_delays: list[float] = []

            for slot_k in range(cap_k):
                review_clock = shift_start + slot_k * review_sec
                avail = [
                    by_id[iid] for iid in unreviewed_ids if float(by_id[iid]["arrival_ts"]) <= review_clock
                ]
                if not avail:
                    break

                if pol_name in ("fifo", "host_hour_episode_fifo"):
                    chosen = min(avail, key=lambda d: (float(d["arrival_ts"]), str(d["item_id"])))
                elif pol_name == "host_hour_episode_priority":
                    chosen = min(
                        avail,
                        key=lambda d: (
                            -_causal_state(d, review_clock)[0],
                            float(d["arrival_ts"]),
                            str(d["item_id"]),
                        ),
                    )
                elif pol_name == "reserved_unknown_lane_episode":
                    prefer_anom = (slot_k % 2) == 0
                    anom_pool = [d for d in avail if _causal_state(d, review_clock)[1]]
                    mal_pool = [d for d in avail if not _causal_state(d, review_clock)[1]]
                    if prefer_anom and anom_pool:
                        pool = anom_pool
                    elif (not prefer_anom) and mal_pool:
                        pool = mal_pool
                    else:
                        pool = anom_pool if anom_pool else mal_pool
                    chosen = min(
                        pool,
                        key=lambda d: (
                            -_causal_state(d, review_clock)[0],
                            float(d["arrival_ts"]),
                            str(d["item_id"]),
                        ),
                    )
                else:
                    raise ValueError(f"unknown chronological queue policy: {pol_name}")

                arr_t = float(chosen["arrival_ts"])
                if arr_t > review_clock + 1e-9:
                    causality_violations += 1
                delay_min = max(0.0, (review_clock - arr_t) / 60.0)
                unreviewed_ids.remove(str(chosen["item_id"]))
                total_reviewed += 1
                shift_reviewed += 1
                all_delays.append(delay_min)
                shift_delays.append(delay_min)

                if bool(chosen["is_benign_only"]):
                    benign_reviews += 1
                    shift_ben_fp += 1
                if bool(chosen["has_attack"]):
                    attack_reviews += 1
                    caught_atk_eps.add(str(chosen["episode"]))
                if bool(chosen["has_unknown"]):
                    ep_k = str(chosen["episode"])
                    if ep_k not in caught_unk_eps:
                        shift_unk_new.add(ep_k)
                    caught_unk_eps.add(ep_k)
                    caught_unk_hosts.add(str(chosen["host"]))
                    if ep_k not in unk_ep_first_delay:
                        unk_ep_first_delay[ep_k] = delay_min

            closing_backlog = sum(
                1 for iid in unreviewed_ids if float(by_id[iid]["arrival_ts"]) <= shift_end_cutoff
            )
            max_closing_backlog = max(max_closing_backlog, closing_backlog)
            per_shift_rows.append(
                {
                    "shift_index": s_idx,
                    "day_id": day_id,
                    "shift_start_ts": shift_start,
                    "regime": regime,
                    "opening_backlog": opening_backlog,
                    "new_arrivals": new_arrivals,
                    "shift_demand": demand,
                    "reviewed": shift_reviewed,
                    "closing_backlog": closing_backlog,
                    "benign_fp_reviews": shift_ben_fp,
                    "benign_review_minutes": round(shift_ben_fp * minutes_per_review, 2),
                    "new_unknown_episodes_caught": len(shift_unk_new),
                    "median_delay_min": round(float(np.median(shift_delays)), 2) if shift_delays else None,
                    "p90_delay_min": round(float(np.quantile(shift_delays, 0.90)), 2)
                    if shift_delays
                    else None,
                }
            )
            prev_shift_end = shift_end_cutoff

        # Final closing backlog = all arrived items (by end of last shift) still unreviewed + any post-last-shift items
        final_backlog = len(unreviewed_ids)
        qb_summary: dict[str, dict[str, object]] = {}
        for r_lbl in ("quiet", "bursty"):
            sub_r = [r for r in per_shift_rows if r["regime"] == r_lbl]
            med_ds = [float(r["median_delay_min"]) for r in sub_r if r["median_delay_min"] is not None]  # type: ignore[arg-type]
            qb_summary[r_lbl] = {
                "n_shifts": len(sub_r),
                "total_new_arrivals": sum(int(r["new_arrivals"]) for r in sub_r),  # type: ignore[arg-type]
                "total_reviewed": sum(int(r["reviewed"]) for r in sub_r),  # type: ignore[arg-type]
                "total_benign_review_minutes": round(
                    sum(float(r["benign_review_minutes"]) for r in sub_r),
                    2,  # type: ignore[arg-type]
                ),
                "total_unknown_episodes_caught": sum(int(r["new_unknown_episodes_caught"]) for r in sub_r),  # type: ignore[arg-type]
                "mean_closing_backlog": round(
                    float(np.mean([int(r["closing_backlog"]) for r in sub_r])),
                    2,  # type: ignore[arg-type]
                )
                if sub_r
                else None,
                "max_closing_backlog": max((int(r["closing_backlog"]) for r in sub_r), default=0),  # type: ignore[arg-type]
                "median_of_shift_median_delay_min": round(float(np.median(med_ds)), 2) if med_ds else None,
            }

        return {
            "policy": pol_name,
            "strictly_causal": causality_violations == 0,
            "causality_violations": causality_violations,
            "total_items_arrived": len(items),
            "total_items_reviewed": total_reviewed,
            "closing_carried_backlog": final_backlog,
            "max_shift_closing_backlog": max_closing_backlog,
            "all_unknown_episodes_in_split": len(all_unk_eps),
            "eligible_unknown_episodes_escalated": len(esc_unk_eps),
            "unknown_episodes_caught": len(caught_unk_eps),
            "all_episode_unknown_recall": round(len(caught_unk_eps) / len(all_unk_eps), 6)
            if all_unk_eps
            else None,
            "eligible_episode_unknown_recall": round(len(caught_unk_eps) / len(esc_unk_eps), 6)
            if esc_unk_eps
            else None,
            "distinct_unknown_hosts_caught": len(caught_unk_hosts),
            "all_attack_episodes_in_split": len(all_atk_eps),
            "eligible_attack_episodes_escalated": len(esc_atk_eps),
            "attack_episodes_caught": len(caught_atk_eps),
            "all_episode_attack_recall": round(len(caught_atk_eps) / len(all_atk_eps), 6)
            if all_atk_eps
            else None,
            "eligible_episode_attack_recall": round(len(caught_atk_eps) / len(esc_atk_eps), 6)
            if esc_atk_eps
            else None,
            "benign_fp_reviews": benign_reviews,
            "benign_review_minutes": round(benign_reviews * minutes_per_review, 2),
            "attack_precision_of_reviewed": round(attack_reviews / total_reviewed, 6)
            if total_reviewed > 0
            else None,
            "arrival_to_review_delay_min_all_reviewed": _delay_stats(all_delays),
            "arrival_to_review_delay_min_unknown_episodes": _delay_stats(list(unk_ep_first_delay.values())),
            "quiet_vs_bursty_summary": qb_summary,
            "per_shift": per_shift_rows,
        }

    policies = (
        "fifo",
        "host_hour_episode_fifo",
        "host_hour_episode_priority",
        "reserved_unknown_lane_episode",
    )
    by_capacity: dict[str, dict[str, object]] = {}
    for cap_k in capacities:
        by_capacity[f"K_{cap_k}"] = {pol: _run_policy(pol, int(cap_k)) for pol in policies}

    return {
        "strictly_causal": True,
        "arrival_stream_definition": (
            "Single timestamp-ordered arrival stream where each 5-min window closes at (slot + 1) * window_seconds; "
            "each host-hour episode arrives at its earliest escalated window close; daily clinic triage shifts "
            "review up to K slots (2 min/review) strictly over arrived items (arrival_ts <= review_clock) and carry "
            "unfinished backlog into subsequent shifts."
        ),
        "n_active_shifts": len(shift_specs),
        "minutes_per_review": minutes_per_review,
        "total_windows_in_split": len(ws),
        "total_escalated_windows": int(len(esc_idx)),
        "total_escalated_host_hour_episodes": len(ep_records),
        "all_attack_episodes_in_split": len(all_atk_eps),
        "eligible_attack_episodes_escalated": len(esc_atk_eps),
        "all_unknown_episodes_in_split": len(all_unk_eps),
        "eligible_unknown_episodes_escalated": len(esc_unk_eps),
        "by_capacity": by_capacity,
    }


def _run_exp3_analyst_queue(
    cfg: Config,
    scorer: Scorer,
    th: Thresholds,
    te: WindowSet,
    sb_te: ScoredBatch,
    cic_ws: WindowSet | None,
) -> dict[str, object]:
    """Exp #3: Analyst shift queue simulation + TRUE chronological multi-shift replay (K=15, K=30)."""
    prio_te = compute_review_priority(sb_te, th)
    chrono_replay: dict[str, object] = {
        "report_test": simulate_chronological_shift_queue(
            te, sb_te.verdict, prio_te, window_seconds=cfg.data.window_seconds, capacities=(15, 30)
        )
    }
    out: dict[str, object] = {
        "experiment": "Exp #3: Realistic Analyst Queue Simulation & Chronological Multi-Shift Clinic Replay",
        "primary_capacity_K": 30,
        "minutes_per_review": 2.0,
        "report_test": {
            "all_escalated": simulate_analyst_queue(
                te,
                sb_te.verdict,
                prio_te,
                window_seconds=cfg.data.window_seconds,
                queue_scope="all_escalated",
            ),
            "anomalous_only": simulate_analyst_queue(
                te,
                sb_te.verdict,
                prio_te,
                window_seconds=cfg.data.window_seconds,
                queue_scope="anomalous_only",
            ),
        },
        "chronological_shift_replay": chrono_replay,
    }
    if cic_ws is not None and len(cic_ws) > 0:
        sb_cic = score_window_set(scorer, cic_ws, th, cfg, short_circuit_tier1=True)
        prio_cic = compute_review_priority(sb_cic, th)
        out["cic2017"] = {
            "all_escalated": simulate_analyst_queue(
                cic_ws,
                sb_cic.verdict,
                prio_cic,
                window_seconds=cfg.data.window_seconds,
                queue_scope="all_escalated",
            ),
            "anomalous_only": simulate_analyst_queue(
                cic_ws,
                sb_cic.verdict,
                prio_cic,
                window_seconds=cfg.data.window_seconds,
                queue_scope="anomalous_only",
            ),
        }
        chrono_replay["cic2017"] = simulate_chronological_shift_queue(
            cic_ws, sb_cic.verdict, prio_cic, window_seconds=cfg.data.window_seconds, capacities=(15, 30)
        )
    return out


# ---------------------------------------------------------------- Exp #8: Causal Same-Host Sparse History


def causal_same_host_history_features(
    target_hosts: np.ndarray,
    target_slots: np.ndarray,
    hist_hosts: np.ndarray,
    hist_slots: np.ndarray,
    hist_n_events: np.ndarray,
    hist_escalated: np.ndarray,
    hist_ood: np.ndarray,
    *,
    lookback_slots: int | None,
    host_remap: dict[str, str] | None = None,
) -> dict[str, np.ndarray]:
    """Compute strictly causal (``prior_slot < cur_slot``) same-host prior features for every target window.

    When ``host_remap`` is provided (shuffled-host control), target host ``h`` looks up the causal timeline
    of ``host_remap[h]`` at ``prior_slot < cur_slot``, breaking true same-host causality while preserving
    temporal slot alignment and marginal host-history distributions.
    """
    # Index history strictly sorted by slot per host
    by_host: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    tmp: dict[str, list[int]] = defaultdict(list)
    for idx, h in enumerate(hist_hosts.tolist()):
        tmp[str(h)].append(idx)
    for h, idxs in tmp.items():
        ia = np.asarray(idxs, dtype=np.int64)
        order = np.argsort(hist_slots[ia], kind="mergesort")
        ia = ia[order]
        by_host[h] = (
            hist_slots[ia].astype(np.int64),
            hist_n_events[ia].astype(np.int64),
            hist_escalated[ia].astype(bool),
            hist_ood[ia].astype(np.float64),
        )

    n = len(target_hosts)
    prior_count = np.zeros(n, dtype=np.int64)
    has_any_prior = np.zeros(n, dtype=bool)
    has_dense_prior = np.zeros(n, dtype=bool)
    has_prior_escalated = np.zeros(n, dtype=bool)
    has_prior_dense_escalated = np.zeros(n, dtype=bool)
    max_prior_ood = np.full(n, -np.inf, dtype=np.float64)
    max_prior_dense_ood = np.full(n, -np.inf, dtype=np.float64)

    for i in range(n):
        h_raw = str(target_hosts[i])
        h_key = host_remap.get(h_raw, h_raw) if host_remap is not None else h_raw
        rec = by_host.get(h_key)
        if rec is None:
            continue
        h_sl, h_nev, h_esc, h_od = rec
        cur_s = int(target_slots[i])
        # Strictly causal: prior_slot < cur_slot
        hi = int(np.searchsorted(h_sl, cur_s, side="left"))
        if hi == 0:
            continue
        lo = (
            int(np.searchsorted(h_sl, cur_s - lookback_slots, side="left"))
            if lookback_slots is not None
            else 0
        )
        if lo >= hi:
            continue
        sl_nev = h_nev[lo:hi]
        sl_esc = h_esc[lo:hi]
        sl_od = h_od[lo:hi]
        prior_count[i] = hi - lo
        has_any_prior[i] = True
        dense_m = sl_nev >= 3
        has_dense_prior[i] = bool(dense_m.any())
        has_prior_escalated[i] = bool(sl_esc.any())
        has_prior_dense_escalated[i] = bool((dense_m & sl_esc).any())
        max_prior_ood[i] = float(np.max(sl_od))
        if dense_m.any():
            max_prior_dense_ood[i] = float(np.max(sl_od[dense_m]))

    return {
        "prior_count": prior_count,
        "has_any_prior": has_any_prior,
        "has_dense_prior": has_dense_prior,
        "has_prior_escalated": has_prior_escalated,
        "has_prior_dense_escalated": has_prior_dense_escalated,
        "max_prior_ood": max_prior_ood,
        "max_prior_dense_ood": max_prior_dense_ood,
    }


def _run_exp8_causal_sparse_history(
    cfg: Config,
    scorer: Scorer,
    th: Thresholds,
    tr: WindowSet,
    va: WindowSet,
    te: WindowSet,
    sb_va: ScoredBatch,
    sb_te: ScoredBatch,
    *,
    n_shuffle_seeds: int = 50,
) -> dict[str, object]:
    """Exp #8: Strictly causal same-host sparse history feasibility & shuffled-host lookback control."""
    # Score train once with frozen scorer (strictly non-sealed!) so every historical window has shipped verdict/OOD
    sb_tr = score_window_set(scorer, tr, th, cfg, short_circuit_tier1=True)

    def _extract_meta(ws: WindowSet, sb: ScoredBatch) -> dict[str, np.ndarray]:
        return {
            "hosts": ws.meta["orig_h"].to_numpy().astype(str),
            "slots": ws.meta["slot"].to_numpy().astype(np.int64),
            "n_events": np.array([len(e) for e in ws.events], dtype=np.int64),
            "escalated": (sb.verdict != "normal").astype(bool),
            "ood": sb.ood_distance.astype(np.float64),
            "groups": ws.meta["group"].to_numpy().astype(str),
        }

    m_tr = _extract_meta(tr, sb_tr)
    m_va = _extract_meta(va, sb_va)
    m_te = _extract_meta(te, sb_te)

    # Strictly non-sealed causal history pools: val sees train+val (< cur_slot); report_test sees train+val+report_test (< cur_slot)
    hist_va = {
        k: np.concatenate([m_tr[k], m_va[k]]) for k in ("hosts", "slots", "n_events", "escalated", "ood")
    }
    hist_te = {
        k: np.concatenate([m_tr[k], m_va[k], m_te[k]])
        for k in ("hosts", "slots", "n_events", "escalated", "ood")
    }

    slot_sec = int(cfg.data.window_seconds)
    lookbacks: dict[str, int | None] = {
        "30m": max(1, (30 * 60) // slot_sec),
        "2h": max(1, (2 * 3600) // slot_sec),
        "24h": max(1, (24 * 3600) // slot_sec),
        "any_prior": None,
    }

    def _cov_block(feats: dict[str, np.ndarray], mask: np.ndarray) -> dict[str, object]:
        cnt = int(mask.sum())
        if cnt == 0:
            return {"n_windows": 0}
        return {
            "n_windows": cnt,
            "with_any_causal_prior": int(feats["has_any_prior"][mask].sum()),
            "share_any_causal_prior": round(float(feats["has_any_prior"][mask].mean()), 6),
            "with_dense_ge3_causal_prior": int(feats["has_dense_prior"][mask].sum()),
            "share_dense_ge3_causal_prior": round(float(feats["has_dense_prior"][mask].mean()), 6),
            "with_prior_escalated": int(feats["has_prior_escalated"][mask].sum()),
            "share_prior_escalated": round(float(feats["has_prior_escalated"][mask].mean()), 6),
            "with_prior_dense_escalated": int(feats["has_prior_dense_escalated"][mask].sum()),
            "share_prior_dense_escalated": round(float(feats["has_prior_dense_escalated"][mask].mean()), 6),
            "mean_prior_count": round(float(feats["prior_count"][mask].mean()), 3),
        }

    val_cap = float(cfg.pipeline.benign_false_escalation_budget)
    va_ben, va_unk = (va.y == 0), (va.y == UNKNOWN)
    te_ben, te_unk = (te.y == 0), (te.y == UNKNOWN)
    va_sp = m_va["n_events"] <= 2
    te_sp = m_te["n_events"] <= 2

    base_te_s1 = float(cost_per_1000(cfg.cost_scenarios.S1, te.y, sb_te.verdict, sb_te.family))
    base_te_leak = float(unknown_to_normal_leakage(te.y, sb_te.verdict))
    base_te_fpr = float(benign_false_escalation(te.y, sb_te.verdict))

    # Full sparse unknown denominator breakdown (all families & per-host concentration)
    te_sp_unk_mask = te_sp & te_unk
    total_sparse_unknowns = int(te_sp_unk_mask.sum())
    sparse_unk_by_family: dict[str, int] = {}
    for g_val in m_te["groups"][te_sp_unk_mask].tolist():
        fam_k = str(g_val).removeprefix("attack:")
        sparse_unk_by_family[fam_k] = sparse_unk_by_family.get(fam_k, 0) + 1
    sparse_unk_by_host_raw: dict[str, int] = {}
    for h_val in m_te["hosts"][te_sp_unk_mask].tolist():
        hk = str(h_val)
        sparse_unk_by_host_raw[hk] = sparse_unk_by_host_raw.get(hk, 0) + 1
    sparse_unk_by_host = dict(sorted(sparse_unk_by_host_raw.items(), key=lambda kv: (-kv[1], kv[0])))
    top2_hosts = list(sparse_unk_by_host.items())[:2]
    top2_share = (
        round(sum(v for _, v in top2_hosts) / max(total_sparse_unknowns, 1), 6)
        if total_sparse_unknowns
        else 0.0
    )

    uniq_te_hosts = sorted(set(m_te["hosts"].tolist()))
    by_lookback: dict[str, object] = {}
    lookback_recovery_summary: dict[str, object] = {}

    for lb_name, lb_slots in lookbacks.items():
        f_va = causal_same_host_history_features(
            m_va["hosts"],
            m_va["slots"],
            hist_va["hosts"],
            hist_va["slots"],
            hist_va["n_events"],
            hist_va["escalated"],
            hist_va["ood"],
            lookback_slots=lb_slots,
        )
        f_te = causal_same_host_history_features(
            m_te["hosts"],
            m_te["slots"],
            hist_te["hosts"],
            hist_te["slots"],
            hist_te["n_events"],
            hist_te["escalated"],
            hist_te["ood"],
            lookback_slots=lb_slots,
        )
        # Also compute within-report_test-only causal coverage for transparency
        f_te_within = causal_same_host_history_features(
            m_te["hosts"],
            m_te["slots"],
            m_te["hosts"],
            m_te["slots"],
            m_te["n_events"],
            m_te["escalated"],
            m_te["ood"],
            lookback_slots=lb_slots,
        )

        # Coverage breakdown
        cov_val = {
            "all_sparse_n_le_2": _cov_block(f_va, va_sp),
            "benign_sparse": _cov_block(f_va, va_sp & va_ben),
            "known_attack_sparse": _cov_block(f_va, va_sp & (va.y > 0)),
            "unknown_attack_sparse": _cov_block(f_va, va_sp & va_unk),
        }
        cov_te: dict[str, object] = {
            "all_sparse_n_le_2": _cov_block(f_te, te_sp),
            "benign_sparse": _cov_block(f_te, te_sp & te_ben),
            "known_attack_sparse": _cov_block(f_te, te_sp & (te.y > 0)),
            "unknown_attack_sparse": _cov_block(f_te, te_sp & te_unk),
            "report_test_within_split_only_unknown_sparse": _cov_block(f_te_within, te_sp & te_unk),
        }
        unk_fams = sorted(
            {
                g.removeprefix("attack:")
                for g in m_te["groups"][te_unk].tolist()
                if str(g).startswith("attack:")
            }
        )
        for fam in unk_fams:
            fm = te_sp & (m_te["groups"] == f"attack:{fam}")
            if fm.any():
                cov_te[f"unknown_{fam}_sparse"] = _cov_block(f_te, fm)
                cov_te[f"unknown_{fam}_sparse_within_split_only"] = _cov_block(f_te_within, fm)

        # Tune strictly causal OOD-history escalation threshold tau_hist on val under <= 2% val FPR
        # Rule: if window is sparse (n_events <= 2) AND currently normal AND max_prior_ood >= tau_hist -> anomalous
        va_norm_sp = va_sp & (sb_va.verdict == "normal")
        cand_scores = np.unique(f_va["max_prior_ood"][va_norm_sp & np.isfinite(f_va["max_prior_ood"])])
        tau_cands = [float("inf"), *cand_scores.tolist()]
        best_tau = float("inf")
        best_val_s1 = float(cost_per_1000(cfg.cost_scenarios.S1, va.y, sb_va.verdict, sb_va.family))
        for tau_c in tau_cands:
            trig_v = va_norm_sp & (f_va["max_prior_ood"] >= tau_c)
            vv = np.where(trig_v, "anomalous", sb_va.verdict)
            ff = np.where(trig_v, -1, sb_va.family)
            fpr_v = float((vv[va_ben] != "normal").mean()) if va_ben.any() else 0.0
            if fpr_v <= val_cap + 1e-12:
                c_v = float(cost_per_1000(cfg.cost_scenarios.S1, va.y, vv, ff))
                if c_v < best_val_s1 - 1e-9:
                    best_val_s1 = c_v
                    best_tau = float(tau_c)

        def _apply_rule(feats: dict[str, np.ndarray], mode: str, tau_val: float) -> dict[str, object]:
            te_norm_sp = te_sp & (sb_te.verdict == "normal")
            if mode == "ood_threshold":
                trig = te_norm_sp & (feats["max_prior_ood"] >= tau_val)
            else:
                trig = te_norm_sp & feats["has_prior_escalated"]
            vt = np.where(trig, "anomalous", sb_te.verdict)
            ft = np.where(trig, -1, sb_te.family)
            rec_unk = int((trig & te_unk).sum())
            rec_kn = int((trig & (te.y > 0)).sum())
            added_fp = int((trig & te_ben).sum())
            rec_by_host_raw: dict[str, int] = {}
            for h_v in m_te["hosts"][trig & te_unk].tolist():
                rec_by_host_raw[str(h_v)] = rec_by_host_raw.get(str(h_v), 0) + 1
            rec_by_host = dict(sorted(rec_by_host_raw.items(), key=lambda kv: (-kv[1], kv[0])))
            return {
                "triggered_sparse_windows": int(trig.sum()),
                "recovered_sparse_unknowns": rec_unk,
                "total_sparse_unknowns": total_sparse_unknowns,
                "recovered_share_of_all_sparse_unknowns": round(rec_unk / max(total_sparse_unknowns, 1), 6),
                "recovered_by_host": rec_by_host,
                "recovered_sparse_known_attacks": rec_kn,
                "added_benign_fp": added_fp,
                "unknown_to_normal_leakage": round(float(unknown_to_normal_leakage(te.y, vt)), 6),
                "benign_false_escalation": round(float(benign_false_escalation(te.y, vt)), 6),
                "cost_s1_per_1000": round(float(cost_per_1000(cfg.cost_scenarios.S1, te.y, vt, ft)), 2),
                "delta_s1_vs_shipped": round(
                    float(cost_per_1000(cfg.cost_scenarios.S1, te.y, vt, ft)) - base_te_s1, 2
                ),
            }

        # Evaluate both rules causally
        causal_ood_te = _apply_rule(f_te, "ood_threshold", best_tau)
        causal_esc_te = _apply_rule(f_te, "prior_escalated", best_tau)
        # Also check val FPR of binary prior_escalated rule
        trig_v_esc = va_norm_sp & f_va["has_prior_escalated"]
        vv_esc = np.where(trig_v_esc, "anomalous", sb_va.verdict)
        val_fpr_prior_esc = float((vv_esc[va_ben] != "normal").mean()) if va_ben.any() else 0.0

        # 50-seed Shuffled-Host-History Control on report_test
        rng = np.random.default_rng(cfg.seed + 8000 + (lb_slots or 9999))
        shuf_ood_recs: list[dict[str, object]] = []
        shuf_esc_recs: list[dict[str, object]] = []
        for _ in range(n_shuffle_seeds):
            perm_hosts = rng.permutation(uniq_te_hosts).tolist()
            h_map = dict(zip(uniq_te_hosts, perm_hosts, strict=True))
            f_shuf = causal_same_host_history_features(
                m_te["hosts"],
                m_te["slots"],
                hist_te["hosts"],
                hist_te["slots"],
                hist_te["n_events"],
                hist_te["escalated"],
                hist_te["ood"],
                lookback_slots=lb_slots,
                host_remap=h_map,
            )
            shuf_ood_recs.append(_apply_rule(f_shuf, "ood_threshold", best_tau))
            shuf_esc_recs.append(_apply_rule(f_shuf, "prior_escalated", best_tau))

        def _agg_shuf(recs: list[dict[str, object]]) -> dict[str, object]:
            out_a: dict[str, object] = {"seeds": len(recs)}
            for k in (
                "recovered_sparse_unknowns",
                "added_benign_fp",
                "unknown_to_normal_leakage",
                "benign_false_escalation",
                "cost_s1_per_1000",
            ):
                vals = np.array([float(r[k]) for r in recs], dtype=np.float64)  # type: ignore[arg-type]
                out_a[k] = {
                    "mean": round(float(vals.mean()), 6),
                    "sd": round(float(vals.std(ddof=1)) if len(vals) > 1 else 0.0, 6),
                }
            return out_a

        shuf_ood_agg = _agg_shuf(shuf_ood_recs)
        shuf_esc_agg = _agg_shuf(shuf_esc_recs)
        by_lookback[lb_name] = {
            "lookback_slots": lb_slots,
            "val_coverage": cov_val,
            "report_test_coverage": cov_te,
            "causal_ood_history_rule_val_tuned_2pct": {
                "tau_hist_val_selected": None if not np.isfinite(best_tau) else round(best_tau, 6),
                "rule_activated_on_val": bool(np.isfinite(best_tau)),
                "report_test_causal": causal_ood_te,
                "report_test_shuffled_host_control": shuf_ood_agg,
                "causal_minus_shuffled_unknown_gain": round(
                    float(causal_ood_te["recovered_sparse_unknowns"])  # type: ignore[arg-type]
                    - float(shuf_ood_agg["recovered_sparse_unknowns"]["mean"]),  # type: ignore[index]
                    3,
                ),
            },
            "causal_prior_escalated_binary_rule": {
                "val_benign_fpr": round(val_fpr_prior_esc, 6),
                "val_within_2pct_cap": bool(val_fpr_prior_esc <= val_cap + 1e-12),
                "report_test_causal": causal_esc_te,
                "report_test_shuffled_host_control": shuf_esc_agg,
                "causal_minus_shuffled_unknown_gain": round(
                    float(causal_esc_te["recovered_sparse_unknowns"])  # type: ignore[arg-type]
                    - float(shuf_esc_agg["recovered_sparse_unknowns"]["mean"]),  # type: ignore[index]
                    3,
                ),
            },
        }
        lookback_recovery_summary[lb_name] = {
            "total_sparse_unknowns": total_sparse_unknowns,
            "recovered_ood_rule": int(causal_ood_te["recovered_sparse_unknowns"]),  # type: ignore[arg-type]
            "recovered_prior_escalated_rule": int(causal_esc_te["recovered_sparse_unknowns"]),  # type: ignore[arg-type]
            "recovered_share_of_total_ood": float(causal_ood_te["recovered_share_of_all_sparse_unknowns"]),  # type: ignore[arg-type]
            "added_benign_fp_ood": int(causal_ood_te["added_benign_fp"]),  # type: ignore[arg-type]
            "cost_s1_ood": float(causal_ood_te["cost_s1_per_1000"]),  # type: ignore[arg-type]
            "recovered_by_host_ood": causal_ood_te["recovered_by_host"],
        }

    # Cold-start vs history-rich breakdown for the val-frozen 24h causal host-history rule (PDF Rec #14)
    cold_start_audit: dict[str, object] = {"available": False}
    if "24h" in by_lookback:
        lb_24 = lookbacks["24h"]
        f_te_24 = causal_same_host_history_features(
            m_te["hosts"],
            m_te["slots"],
            hist_te["hosts"],
            hist_te["slots"],
            hist_te["n_events"],
            hist_te["escalated"],
            hist_te["ood"],
            lookback_slots=lb_24,
        )
        f_te_any = causal_same_host_history_features(
            m_te["hosts"],
            m_te["slots"],
            hist_te["hosts"],
            hist_te["slots"],
            hist_te["n_events"],
            hist_te["escalated"],
            hist_te["ood"],
            lookback_slots=None,
        )
        tau_24_raw = by_lookback["24h"]["causal_ood_history_rule_val_tuned_2pct"]["tau_hist_val_selected"]  # type: ignore[index]
        tau_24 = float(tau_24_raw) if tau_24_raw is not None else float("inf")
        trig_24 = te_sp & (sb_te.verdict == "normal") & (f_te_24["max_prior_ood"] >= tau_24)
        v_24 = np.where(trig_24, "anomalous", sb_te.verdict)
        f_24 = np.where(trig_24, -1, sb_te.family)

        te_hh = host_hour_clusters(te.meta, cfg.data.window_seconds)
        base_esc_unk_eps = set(te_hh[(sb_te.verdict != "normal") & te_unk].tolist())
        after_esc_unk_eps = set(te_hh[(v_24 != "normal") & te_unk].tolist())
        newly_caught_unk_eps = sorted(after_esc_unk_eps - base_esc_unk_eps)
        recovered_unk_eps_any = sorted(set(te_hh[trig_24 & te_unk].tolist()))

        # Compare net gain vs Connection-only + 256-d kNN (2.0% val cap, identical to fair_comparison.py)
        names = classes(cfg)
        _, zc_tr = predict_conn(scorer.conn, tr, return_both=True)
        _, zc_va = predict_conn(scorer.conn, va, return_both=True)
        _, zc_te = predict_conn(scorer.conn, te, return_both=True)
        sb_va_full = score_window_set(scorer, va, th, cfg, short_circuit_tier1=False)
        sb_te_full = score_window_set(scorer, te, th, cfg, short_circuit_tier1=False)
        knn_c = DeepKNN(k=int(cfg.ood.k), metric=cfg.ood.metric, space="fused").fit(
            l2_normalize(zc_tr[tr.y != UNKNOWN])
        )
        ood_c_va = knn_c.score(l2_normalize(zc_va))
        ood_c_te = knn_c.score(l2_normalize(zc_te))
        req_argmax = bool(getattr(cfg.triage, "require_normal_argmax", True))
        sel_c = _tune_on_val_for_cap(
            y_val=va.y,
            probs_val=sb_va_full.probs_conn,
            scenario=cfg.cost_scenarios.S1,
            cap=val_cap,
            ood_val=ood_c_va,
            rules_val=sb_va_full.rules,
            require_normal_argmax=req_argmax,
            class_names=names,
        )
        v_c, _, f_c = _decide_compat(
            sb_te_full.probs_conn,
            np.full(len(te), np.nan, dtype=np.float64),
            sb_te_full.rules,
            float(sel_c["theta"]),
            float(sel_c["tau_m"]),
            ood_distance=ood_c_te if np.isfinite(float(sel_c["lambda_ood"])) else None,
            lambda_ood=float(sel_c["lambda_ood"]),
            require_normal_argmax=req_argmax,
            class_names=names,
        )
        conn_s1 = float(cost_per_1000(cfg.cost_scenarios.S1, te.y, v_c, f_c))
        conn_leak = float(unknown_to_normal_leakage(te.y, v_c))
        conn_fpr = float(benign_false_escalation(te.y, v_c))
        h24_s1 = float(cost_per_1000(cfg.cost_scenarios.S1, te.y, v_24, f_24))
        h24_leak = float(unknown_to_normal_leakage(te.y, v_24))
        h24_fpr = float(benign_false_escalation(te.y, v_24))

        def _stratum_stats(mask_s: np.ndarray) -> dict[str, object]:
            unk_s = mask_s & te_unk
            sp_unk_s = mask_s & te_sp & te_unk
            ben_s = mask_s & te_ben
            rec_hosts = sorted(set(m_te["hosts"][trig_24 & unk_s].tolist()))
            return {
                "n_windows": int(mask_s.sum()),
                "n_sparse_windows": int((mask_s & te_sp).sum()),
                "n_unknown_windows": int(unk_s.sum()),
                "n_sparse_unknown_windows": int(sp_unk_s.sum()),
                "shipped_unknown_missed": int(((sb_te.verdict == "normal") & unk_s).sum()),
                "recovered_sparse_unknowns": int((trig_24 & unk_s).sum()),
                "remaining_unknown_missed": int(((v_24 == "normal") & unk_s).sum()),
                "added_benign_fp": int((trig_24 & ben_s).sum()),
                "recovered_hosts": rec_hosts,
                "n_recovered_hosts": len(rec_hosts),
            }

        is_cold_24h = f_te_24["prior_count"] == 0
        is_cold_any = f_te_any["prior_count"] == 0
        rec_hosts_all = sorted(set(m_te["hosts"][trig_24 & te_unk].tolist()))
        cold_start_audit = {
            "available": True,
            "frozen_val_tau_hist_24h": None if not np.isfinite(tau_24) else round(tau_24, 6),
            "cold_start_0_prior_in_24h": _stratum_stats(is_cold_24h),
            "history_rich_ge1_prior_in_24h": _stratum_stats(~is_cold_24h),
            "cold_start_0_any_prior": _stratum_stats(is_cold_any),
            "history_rich_ge1_any_prior": _stratum_stats(~is_cold_any),
            "recovered_hosts": rec_hosts_all,
            "n_recovered_hosts": len(rec_hosts_all),
            "distinct_unknown_episodes_touched_by_recovery": len(recovered_unk_eps_any),
            "newly_recovered_unknown_episodes_previously_missed": len(newly_caught_unk_eps),
            "newly_recovered_unknown_episode_ids": newly_caught_unk_eps,
            "extra_benign_referrals": int((trig_24 & te_ben).sum()),
            "comparison_vs_shipped_and_conn_only": {
                "trilens_24h_history_s1": round(h24_s1, 2),
                "trilens_24h_history_leakage": round(h24_leak, 6),
                "trilens_24h_history_fpr": round(h24_fpr, 6),
                "shipped_trilens_s1": round(base_te_s1, 2),
                "shipped_trilens_leakage": round(base_te_leak, 6),
                "shipped_trilens_fpr": round(base_te_fpr, 6),
                "conn_only_knn_2pct_s1": round(conn_s1, 2),
                "conn_only_knn_2pct_leakage": round(conn_leak, 6),
                "conn_only_knn_2pct_fpr": round(conn_fpr, 6),
                "delta_s1_vs_shipped": round(h24_s1 - base_te_s1, 2),
                "delta_s1_vs_conn_only_2pct": round(h24_s1 - conn_s1, 2),
                "delta_leakage_vs_conn_only_2pct": round(h24_leak - conn_leak, 6),
                "delta_fpr_vs_conn_only_2pct": round(h24_fpr - conn_fpr, 6),
            },
        }

    return {
        "experiment": "Exp #8: Causal Same-Host Sparse History Feasibility & Shuffled-Host Lookback Control",
        "strictly_causal": True,
        "sealed_test_touched": False,
        "sparse_definition": "n_events <= 2",
        "sparse_unknown_denominator": {
            "total_sparse_unknown_windows": total_sparse_unknowns,
            "by_family": dict(sorted(sparse_unk_by_family.items())),
            "by_host": sparse_unk_by_host,
            "top2_hosts": [h for h, _ in top2_hosts],
            "top2_hosts_share": top2_share,
        },
        "lookback_recovery_summary": lookback_recovery_summary,
        "cold_start_vs_history_rich_24h_audit": cold_start_audit,
        "baseline_shipped_report_test": {
            "unknown_to_normal_leakage": round(base_te_leak, 6),
            "benign_false_escalation": round(base_te_fpr, 6),
            "cost_s1_per_1000": round(base_te_s1, 2),
        },
        "by_lookback": by_lookback,
    }


def run_site_onboarding_later_block_audit(
    cfg: Config,
    scorer: Scorer,
    th: Thresholds,
    va: WindowSet,
    te: WindowSet,
    cic_ws: WindowSet | None,
    *,
    early_fractions: tuple[float, ...] = (0.30, 0.50),
) -> dict[str, object]:
    """Chronological later-block benign site-onboarding evaluation on report_test & CIC-IDS2017 benign (PDF Rec #14).

    Splits benign traffic strictly chronologically into an early onboarding block (first 30% / 50%) and a
    subsequent later evaluation block. Fits the benign-string cache and monitoring ``SiteBaseline`` ONLY on
    the early block, then evaluates on the later block:
    1. False-referral rate overall and broken down by trigger (``ood_knn``, ``views_disagree``, ``low_confidence``)
       — transparently confirming whether onboarding alters frozen Deep kNN distance referrals.
    2. Tier-1 fast-exit routing rate & Tier-2 compute savings from cached site benign strings.
    3. Monitoring drift-alarm false warnings/criticals under default ``val`` baseline vs early-block ``SiteBaseline``.
    """
    # Build default val-calibrated SiteBaseline from benign validation windows (zero file mutation)
    va_ben_idx = np.flatnonzero(va.y == 0)
    va_ben_ws = _slice_window_set(va, va_ben_idx)
    sb_va_ben = score_window_set(scorer, va_ben_ws, th, cfg, short_circuit_tier1=True)
    va_raw_ss = (
        [list(x or []) for x in va_ben_ws.meta["strings"].to_list()]
        if "strings" in va_ben_ws.meta.columns
        else [[] for _ in range(len(va_ben_ws))]
    )
    val_baseline = _baseline_from_scored(
        {"fused_probs": sb_va_ben.probs_fused, "reason": sb_va_ben.reason, "verdict": sb_va_ben.verdict},
        va_raw_ss,
        [5.0] * len(va_ben_ws),
        site_source="toniot_val_benign_default",
        psi_bins=cfg.monitoring.psi_bins,
    )

    def _eval_monitor_stream(
        baseline, sb_block: ScoredBatch, raw_ss_block: list[list[str]]
    ) -> dict[str, object]:  # noqa: ANN001
        mon = DriftMonitor(baseline, cfg.monitoring)
        warn_or_crit = 0
        crit_count = 0
        sig_counts: dict[str, int] = {}
        for i in range(len(sb_block.verdict)):
            r_code = str(sb_block.reason[i])
            p_n = float(sb_block.probs_fused[i, 0])
            mon.observe_raw(
                p_normal=p_n,
                is_ood_or_disagree=(r_code in ("ood_knn", "views_disagree")),
                has_strings=(len(raw_ss_block[i]) > 0),
                is_cannot_assess=False,
                latency_ms=None,
            )
            rep = mon.evaluate(emit_logs=False)
            if rep.overall_level != "ok":
                warn_or_crit += 1
            if rep.overall_level == "critical":
                crit_count += 1
            for a in rep.alerts:
                sig_counts[a.signal] = sig_counts.get(a.signal, 0) + 1
        return {
            "n_windows_replayed": int(len(sb_block.verdict)),
            "alarm_windows_warn_or_crit": warn_or_crit,
            "alarm_windows_crit": crit_count,
            "alarm_rate": round(warn_or_crit / max(len(sb_block.verdict), 1), 6),
            "alerts_by_signal": dict(sorted(sig_counts.items())),
        }

    def _reason_counts(sb_b: ScoredBatch) -> dict[str, int]:
        esc = sb_b.verdict != "normal"
        out_r: dict[str, int] = {}
        for r_v in sb_b.reason[esc].tolist():
            out_r[str(r_v)] = out_r.get(str(r_v), 0) + 1
        return dict(sorted(out_r.items()))

    def _audit_dataset(ds_name: str, ws_all: WindowSet) -> dict[str, object]:
        ben_idx = np.flatnonzero(ws_all.y == 0)
        if len(ben_idx) < 20:
            return {"available": False, "n_benign": int(len(ben_idx))}
        # Strictly chronological ordering by (slot, window_id)
        slots_b = ws_all.meta["slot"].to_numpy()[ben_idx].astype(np.int64)
        wids_b = (
            ws_all.meta["window_id"].to_numpy()[ben_idx].astype(str)
            if "window_id" in ws_all.meta.columns
            else np.array([f"w{i}" for i in range(len(ben_idx))], dtype=str)
        )
        order = np.lexsort((wids_b, slots_b))
        chron_idx = ben_idx[order]
        chron_slots = slots_b[order]

        splits_out: dict[str, object] = {}
        for frac in early_fractions:
            cut = max(10, int(round(len(chron_idx) * frac)))
            if cut >= len(chron_idx) - 5:
                continue
            early_ws = _slice_window_set(ws_all, chron_idx[:cut])
            late_ws = _slice_window_set(ws_all, chron_idx[cut:])
            causal_ok = bool(int(chron_slots[cut - 1]) <= int(chron_slots[cut]))

            early_raw_ss = (
                [list(x or []) for x in early_ws.meta["strings"].to_list()]
                if "strings" in early_ws.meta.columns
                else [[] for _ in range(len(early_ws))]
            )
            late_raw_ss = (
                [list(x or []) for x in late_ws.meta["strings"].to_list()]
                if "strings" in late_ws.meta.columns
                else [[] for _ in range(len(late_ws))]
            )
            late_flt_ss = [_filter_strings_for_text(scorer.rules, ss) for ss in late_raw_ss]

            # 1. Cold later block (NO site onboarding: clear LRU benign cache before scoring late_ws)
            scorer.lru_cache.clear()
            sb_late_cold = score_window_set(scorer, late_ws, th, cfg, short_circuit_tier1=True)

            # 2. Early onboarding block ONLY (strictly causal: clear cache, score early_ws -> warms site cache + SiteBaseline)
            scorer.lru_cache.clear()
            sb_early = score_window_set(scorer, early_ws, th, cfg, short_circuit_tier1=True)
            site_baseline = _baseline_from_scored(
                {"fused_probs": sb_early.probs_fused, "reason": sb_early.reason, "verdict": sb_early.verdict},
                early_raw_ss,
                [5.0] * len(early_ws),
                site_source=f"{ds_name}_early_{int(round(frac * 100))}pct",
                psi_bins=cfg.monitoring.psi_bins,
            )
            # Measure cached benign strings learned strictly from early block
            early_ben_cache = {
                s
                for ss in early_raw_ss
                for s in _filter_strings_for_text(scorer.rules, ss)
                if (s in scorer.lru_cache) and (scorer.lru_cache.score_prob(s, default=1.0) < 0.5)
            }
            late_with_str = sum(1 for ss in late_flt_ss if len(ss) > 0)
            late_fully_cached = sum(
                1 for ss in late_flt_ss if len(ss) > 0 and all(s in early_ben_cache for s in ss)
            )

            # 3. Later block WITH early-block onboarding (LRU cache holds ONLY early-block strings!)
            sb_late_onb = score_window_set(scorer, late_ws, th, cfg, short_circuit_tier1=True)

            # Compare false-referral rates, trigger breakdown, Tier-1 fast-routing, and drift alarms
            fpr_cold = float((sb_late_cold.verdict != "normal").mean())
            fpr_onb = float((sb_late_onb.verdict != "normal").mean())
            r_cold = _reason_counts(sb_late_cold)
            r_onb = _reason_counts(sb_late_onb)
            t1_cold = int(sb_late_cold.tier1_filtered.sum())
            t1_onb = int(sb_late_onb.tier1_filtered.sum())

            mon_val = _eval_monitor_stream(val_baseline, sb_late_cold, late_raw_ss)
            mon_site = _eval_monitor_stream(site_baseline, sb_late_onb, late_raw_ss)

            s_key = f"early_{int(round(frac * 100))}_late_{int(round((1.0 - frac) * 100))}"
            splits_out[s_key] = {
                "strictly_chronological_causal": causal_ok,
                "early_n_benign": int(len(early_ws)),
                "late_n_benign": int(len(late_ws)),
                "early_slot_range": [int(chron_slots[0]), int(chron_slots[cut - 1])],
                "late_slot_range": [int(chron_slots[cut]), int(chron_slots[-1])],
                "early_benign_strings_cached": len(early_ben_cache),
                "late_windows_with_scorable_strings": late_with_str,
                "late_windows_fully_covered_by_early_cache": late_fully_cached,
                "false_referral_rate_without_onboarding": round(fpr_cold, 6),
                "false_referral_rate_with_onboarding": round(fpr_onb, 6),
                "delta_false_referral_rate": round(fpr_onb - fpr_cold, 6),
                "false_referrals_by_reason_without_onboarding": r_cold,
                "false_referrals_by_reason_with_onboarding": r_onb,
                "ood_knn_referrals_without_onboarding": int(r_cold.get("ood_knn", 0)),
                "ood_knn_referrals_with_onboarding": int(r_onb.get("ood_knn", 0)),
                "ood_knn_referrals_unchanged_by_onboarding": bool(
                    r_cold.get("ood_knn", 0) == r_onb.get("ood_knn", 0)
                ),
                "tier1_fast_exit_count_without_onboarding": t1_cold,
                "tier1_fast_exit_count_with_onboarding": t1_onb,
                "tier1_fast_exit_rate_without_onboarding": round(t1_cold / len(late_ws), 6),
                "tier1_fast_exit_rate_with_onboarding": round(t1_onb / len(late_ws), 6),
                "extra_windows_fast_exited_by_onboarding": t1_onb - t1_cold,
                "monitoring_drift_alarms_default_val_baseline": mon_val,
                "monitoring_drift_alarms_site_onboarded_baseline": mon_site,
                "drift_alarm_windows_reduction": int(mon_val["alarm_windows_warn_or_crit"])
                - int(mon_site["alarm_windows_warn_or_crit"]),  # type: ignore[arg-type]
            }
        return {
            "available": True,
            "total_benign_windows": int(len(chron_idx)),
            "splits": splits_out,
        }

    datasets: dict[str, object] = {"report_test_benign": _audit_dataset("report_test_benign", te)}
    if cic_ws is not None and len(cic_ws) > 0:
        datasets["cic2017_benign"] = _audit_dataset("cic2017_benign", cic_ws)

    return {
        "experiment": "Chronological Later-Block Benign Site-Onboarding Validation (PDF Rec #14)",
        "strictly_causal": True,
        "sealed_test_touched": False,
        "datasets": datasets,
        "honest_finding": (
            "Label-free site onboarding does NOT modify frozen neural weights or Deep kNN OOD thresholds, "
            "so it does not eliminate distance-based ood_knn false referrals on unseen benign services; its "
            "measured later-block benefits are (1) expanding Tier-1 fast-exit routing on repeated benign site "
            "strings when strings are present, and (2) calibrating the monitoring SiteBaseline to suppress "
            "false PSI / view-availability drift alarms on benign site traffic."
        ),
    }


# ---------------------------------------------------------------- Exp #12: Faithfulness Audit & Cost-Ratio Frontier


def cost_ratio_frontier_grid(
    y: np.ndarray,
    systems: dict[str, dict[str, object]],
    *,
    c_miss_grid: tuple[float, ...] = (5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 500.0),
    c_wrong_fam_grid: tuple[float, ...] = (0.5, 1.0, 3.0, 5.0, 10.0, 25.0),
    benign_to_anomalous: float = 1.0,
    benign_to_malicious: float = 3.0,
    attack_to_anomalous: float = 0.5,
) -> dict[str, object]:
    """Sweep ``(C_miss, C_wrong_fam)`` cost ratios across fixed-threshold systems and identify the winning frontier."""
    cells: list[dict[str, object]] = []
    feasible_names = [k for k, v in systems.items() if bool(v.get("feasible_at_2pct_cap", True))]
    win_counts_feasible: dict[str, int] = {k: 0 for k in feasible_names}
    win_counts_all: dict[str, int] = {k: 0 for k in systems}
    trilens_key = "trilens_shipped"

    for c_wf in c_wrong_fam_grid:
        for c_miss in c_miss_grid:
            w_sc = CostScenario(
                missed_attack=float(c_miss),
                benign_to_anomalous=float(benign_to_anomalous),
                benign_to_malicious=float(benign_to_malicious),
                wrong_family_attack=float(c_wf),
                attack_to_anomalous=float(attack_to_anomalous),
            )
            costs_cell: dict[str, float] = {}
            for s_name, s_info in systems.items():
                v_arr = np.asarray(s_info["verdict"])
                f_arr = np.asarray(s_info["family"])
                costs_cell[s_name] = round(float(cost_per_1000(w_sc, y, v_arr, f_arr)), 2)

            best_feas = min(feasible_names, key=lambda k: costs_cell[k])
            best_all = min(systems.keys(), key=lambda k: costs_cell[k])
            win_counts_feasible[best_feas] += 1
            win_counts_all[best_all] += 1

            other_feas = [k for k in feasible_names if k != trilens_key]
            best_other_feas_cost = min(costs_cell[k] for k in other_feas) if other_feas else float("nan")
            delta_tri = (
                round(costs_cell[trilens_key] - best_other_feas_cost, 2)
                if trilens_key in costs_cell
                else None
            )

            cells.append(
                {
                    "c_miss": float(c_miss),
                    "c_wrong_fam": float(c_wf),
                    "costs_per_1000": costs_cell,
                    "best_feasible_system": best_feas,
                    "best_overall_including_infeasible": best_all,
                    "trilens_minus_best_feasible_baseline": delta_tri,
                }
            )

    # Crossover summary: for each C_wrong_fam, smallest C_miss where TriLens beats each feasible comparator
    crossover: dict[str, dict[str, float | None]] = {}
    for c_wf in c_wrong_fam_grid:
        row_cells = [c for c in cells if float(c["c_wrong_fam"]) == float(c_wf)]  # type: ignore[arg-type]
        row_x: dict[str, float | None] = {}
        for comp_k in feasible_names:
            if comp_k == trilens_key:
                continue
            wins = [
                float(c["c_miss"])  # type: ignore[arg-type]
                for c in row_cells
                if float(c["costs_per_1000"][trilens_key]) < float(c["costs_per_1000"][comp_k])  # type: ignore[index]
            ]
            row_x[f"trilens_beats_{comp_k}_from_c_miss"] = min(wins) if wins else None
        crossover[f"c_wrong_fam_{c_wf}"] = row_x

    n_cells = len(cells)
    tri_wins = win_counts_feasible.get(trilens_key, 0)
    return {
        "fixed_weights": {
            "benign_to_anomalous": benign_to_anomalous,
            "benign_to_malicious": benign_to_malicious,
            "attack_to_anomalous": attack_to_anomalous,
        },
        "c_miss_grid": list(c_miss_grid),
        "c_wrong_fam_grid": list(c_wrong_fam_grid),
        "n_grid_cells": n_cells,
        "system_metadata": {
            k: {
                "label": v["label"],
                "benign_fpr": v["benign_fpr"],
                "feasible_at_2pct_cap": v["feasible_at_2pct_cap"],
            }
            for k, v in systems.items()
        },
        "feasible_win_counts": win_counts_feasible,
        "all_including_infeasible_win_counts": win_counts_all,
        "trilens_feasible_win_share": round(tri_wins / max(n_cells, 1), 6),
        "crossover_by_c_wrong_fam": crossover,
        "grid_cells": cells,
    }


def _run_exp12_faithfulness_and_cost_frontier(
    cfg: Config,
    scorer: Scorer,
    th: Thresholds,
    tr: WindowSet,
    va: WindowSet,
    te: WindowSet,
    sb_va: ScoredBatch,
    sb_te: ScoredBatch,
    ledger: Ledger,
) -> dict[str, object]:
    """Exp #12: Counterfactual single-view/mechanism faithfulness audit + (C_miss, C_wrong_fam) frontier."""
    names = classes(cfg)
    n_cls = len(names)

    # Part A: Single-mechanism counterfactuals on report_test
    cf_specs: dict[str, dict[str, bool]] = {
        "ablate_ood_knn": {"use_knn": False},
        "ablate_disagreement": {"use_disagreement": False},
        "ablate_text_view": {"use_text": False},
        "ablate_image_view": {"use_image": False},
        "ablate_conn_view": {"use_conn": False},
        "ablate_rules": {"use_rules": False},
        "ablate_tier1": {"use_tier1": False},
    }
    cf_batches: dict[str, ScoredBatch] = {
        cf_name: score_window_set(scorer, te, th, cfg, short_circuit_tier1=True, **kw)
        for cf_name, kw in cf_specs.items()
    }

    # Annotate views_disagree sub-strata by dissenting_view
    n = len(te)
    reasons = sb_te.reason.astype(str)
    diss_labels: list[str] = []
    tau_hi = float(getattr(th, "tau_text_high", OFF))
    tau_sp = str(getattr(th, "tau_text_high_space", "raw"))
    for i in range(n):
        if reasons[i] != "views_disagree":
            diss_labels.append("")
            continue
        q_c = float(1.0 - sb_te.probs_conn[i, 0])
        q_i = float(1.0 - sb_te.probs_img[i, 0]) if sb_te.probs_img is not None else None
        dv = dissenting_view_for_window(
            float(sb_te.d_traffic[i]),
            float(th.delta_traffic),
            float(sb_te.d_text[i]) if np.isfinite(sb_te.d_text[i]) else None,
            float(th.delta_text),
            q_c,
            q_i,
            float(sb_te.q_text_adj[i]) if np.isfinite(sb_te.q_text_adj[i]) else None,
            float(sb_te.q_traffic[i]),
            tau_text_high=tau_hi,
            q_text_raw=float(sb_te.q_text[i]) if np.isfinite(sb_te.q_text[i]) else None,
            tau_text_high_space=tau_sp,
        )
        diss_labels.append(f"views_disagree:{dv or 'unknown'}")
    diss_arr = np.asarray(diss_labels, dtype=str)

    strata_masks: dict[str, np.ndarray] = {}
    for r_code in sorted(set(reasons.tolist())):
        strata_masks[r_code] = reasons == r_code
    for dv_code in sorted({d for d in diss_labels if d}):
        strata_masks[dv_code] = diss_arr == dv_code

    faithfulness_matrix: dict[str, dict[str, object]] = {}
    for st_name, m in strata_masks.items():
        cnt = int(m.sum())
        row_out: dict[str, object] = {
            "n_windows": cnt,
            "emitted_verdicts": {
                lbl: int((sb_te.verdict[m] == lbl).sum())
                for lbl in ("normal", "malicious", "anomalous")
                if int((sb_te.verdict[m] == lbl).sum()) > 0
            },
            "counterfactuals": {},
        }
        cf_map: dict[str, object] = {}
        for cf_name, sb_cf in cf_batches.items():
            v_chg = sb_cf.verdict[m] != sb_te.verdict[m]
            r_chg = sb_cf.reason[m] != sb_te.reason[m]
            flip_to_norm = (sb_te.verdict[m] != "normal") & (sb_cf.verdict[m] == "normal")
            cf_map[cf_name] = {
                "any_verdict_change_rate": round(float(v_chg.mean()), 6),
                "reason_change_rate": round(float(r_chg.mean()), 6),
                "verdict_flip_to_normal_rate": round(float(flip_to_norm.mean()), 6),
                "verdict_flip_to_normal_count": int(flip_to_norm.sum()),
                "any_verdict_change_count": int(v_chg.sum()),
            }
        row_out["counterfactuals"] = cf_map
        faithfulness_matrix[st_name] = row_out

    # Mechanism necessity & specificity summary for primary abstention / escalation causes
    mech_pairs = (
        ("ood_knn", "ablate_ood_knn"),
        ("views_disagree", "ablate_disagreement"),
        ("tier0_rule", "ablate_rules"),
        ("tier1_filtered", "ablate_tier1"),
    )
    mech_summary: dict[str, object] = {}
    for r_code, cf_name in mech_pairs:
        m_pos = reasons == r_code
        m_neg = ~m_pos
        sb_cf = cf_batches[cf_name]
        mech_summary[r_code] = {
            "ablation": cf_name,
            "n_with_reason": int(m_pos.sum()),
            "direct_attribution_reason_change_rate": round(
                float((sb_cf.reason[m_pos] != sb_te.reason[m_pos]).mean()), 6
            )
            if m_pos.any()
            else None,
            "unique_verdict_necessity_flip_to_normal_rate": round(
                float(((sb_te.verdict[m_pos] != "normal") & (sb_cf.verdict[m_pos] == "normal")).mean()), 6
            )
            if m_pos.any()
            else None,
            "any_verdict_change_when_reason_present": round(
                float((sb_cf.verdict[m_pos] != sb_te.verdict[m_pos]).mean()), 6
            )
            if m_pos.any()
            else None,
            "specificity_verdict_unchanged_when_reason_absent": round(
                float((sb_cf.verdict[m_neg] == sb_te.verdict[m_neg]).mean()), 6
            )
            if m_neg.any()
            else None,
        }

    # Part B: Cost-ratio sensitivity frontier comparing 5 fixed-threshold systems on report_test
    hgb_m, hgb_cal, p_va_raw, p_va_cal = _fit_hgb_bundle(cfg, tr, va, ledger, n_cls)
    x_te = bl.window_aggregates(te)
    p_te_raw = bl.proba_full(hgb_m, x_te, n_cls)  # type: ignore[arg-type]
    p_te_cal = bl.calibrated_hgb_proba(hgb_m, x_te, n_cls, hgb_cal)  # type: ignore[arg-type]

    # 1. Calibrated HGB (same-proc <=2% FPR)
    (v_cal, _, f_cal), _, _ = _open_world_with_thresholds(cfg, p_va_cal, va.y, p_te_cal)
    # 2. Raw HGB (same-proc, infeasible ~6.3% FPR)
    (v_raw_sp, _, f_raw_sp), _, _ = _open_world_with_thresholds(cfg, p_va_raw, va.y, p_te_raw)
    # 3. Raw HGB (relaxed argmax, feasible <=2% FPR)
    t_raw_rel = _tune_on_val_for_cap(
        y_val=va.y,
        probs_val=p_va_raw,
        scenario=cfg.cost_scenarios.S1,
        cap=float(cfg.pipeline.benign_false_escalation_budget),
        require_normal_argmax=False,
        class_names=names,
    )
    v_raw_rel, _, f_raw_rel = _decide_compat(
        p_te_raw,
        np.full(len(te), np.nan),
        [[] for _ in range(len(te))],
        float(t_raw_rel["theta"]),
        float(t_raw_rel["tau_m"]),
        require_normal_argmax=False,
        class_names=names,
    )
    # 4. Connection-only + 256-d Conn kNN (val-tuned <=2% FPR, matching fair_comparison.py)
    sb_va_full = score_window_set(scorer, va, th, cfg, short_circuit_tier1=False)
    sb_te_full = score_window_set(scorer, te, th, cfg, short_circuit_tier1=False)
    sb_tr_full = score_window_set(scorer, tr, th, cfg, short_circuit_tier1=False)
    knn_conn = DeepKNN(k=int(cfg.ood.k), metric=cfg.ood.metric, space="conn_only").fit(sb_tr_full.z_conn)
    ood_va_c = knn_conn.score(sb_va_full.z_conn).astype(np.float64)
    ood_te_c = knn_conn.score(sb_te_full.z_conn).astype(np.float64)
    t_conn = _tune_on_val_for_cap(
        y_val=va.y,
        probs_val=sb_va_full.probs_conn,
        scenario=cfg.cost_scenarios.S1,
        cap=float(cfg.pipeline.benign_false_escalation_budget),
        ood_val=ood_va_c,
        require_normal_argmax=bool(cfg.triage.require_normal_argmax),
        class_names=names,
    )
    v_conn, _, f_conn = _decide_compat(
        sb_te_full.probs_conn,
        np.full(len(te), np.nan),
        [[] for _ in range(len(te))],
        float(t_conn["theta"]),
        float(t_conn["tau_m"]),
        ood_distance=ood_te_c,
        lambda_ood=float(t_conn["lambda_ood"]),
        require_normal_argmax=bool(cfg.triage.require_normal_argmax),
        class_names=names,
    )

    cap = float(cfg.pipeline.benign_false_escalation_budget)

    def _sys_entry(label: str, v: np.ndarray, f: np.ndarray) -> dict[str, object]:
        fpr = float(benign_false_escalation(te.y, v))
        return {
            "label": label,
            "verdict": v,
            "family": f,
            "benign_fpr": round(fpr, 6),
            "feasible_at_2pct_cap": bool(fpr <= cap + 1e-12),
        }

    systems = {
        "trilens_shipped": _sys_entry("Full TriLens (shipped)", sb_te.verdict, sb_te.family),
        "conn_only_knn_2pct": _sys_entry("Connection-only + 256-d kNN (val <=2%)", v_conn, f_conn),
        "calibrated_hgb_same_proc": _sys_entry("Calibrated HGB (same-proc, <=2%)", v_cal, f_cal),
        "raw_hgb_relaxed_argmax": _sys_entry("Raw HGB (relaxed argmax, <=2%)", v_raw_rel, f_raw_rel),
        "raw_hgb_same_proc_infeasible_6pct": _sys_entry(
            "Raw HGB (same-proc, INFEASIBLE ~6.3% FPR)", v_raw_sp, f_raw_sp
        ),
    }
    frontier = cost_ratio_frontier_grid(te.y, systems)

    return {
        "experiment": "Exp #12: Explanation Faithfulness Audit & Cost-Ratio Sensitivity Frontier",
        "explanation_faithfulness_audit": {
            "split": "report_test",
            "n_windows": len(te),
            "mechanism_necessity_and_specificity": mech_summary,
            "reason_x_counterfactual_matrix": faithfulness_matrix,
        },
        "cost_ratio_sensitivity_frontier": frontier,
    }


# ---------------------------------------------------------------- Entry point


def run_workbook_experiments(
    cfg: Config,
    *,
    scorer: Scorer | None = None,
    th: Thresholds | None = None,
    tr: WindowSet | None = None,
    va: WindowSet | None = None,
    te: WindowSet | None = None,
    cic_ws: WindowSet | None = None,
    ledger: Ledger | None = None,
) -> dict[str, object]:
    """Run all 4 non-sealed Workbook Experiments (#9, #3, #8, #12) and write ``outputs/eval/workbook_experiments.json``."""
    scorer_obj = scorer or Scorer(cfg)
    th_obj = th or load_thresholds(cfg.pipeline.thresholds_file)
    led = ledger or Ledger(cfg.paths.outputs / "ledger.json", cfg.ledger)
    tr_ws = tr or load_windows(cfg, ("train",), purpose="workbook-experiments-train")
    va_ws = va or load_windows(cfg, ("val",), purpose="workbook-experiments-val")
    te_ws = te or load_windows(cfg, ("report_test",), purpose="workbook-experiments-report-test")
    cic_w = cic_ws if cic_ws is not None else _load_cic_window_set(cfg, floor_1s=False)

    sb_va = score_window_set(scorer_obj, va_ws, th_obj, cfg, short_circuit_tier1=True)
    sb_te = score_window_set(scorer_obj, te_ws, th_obj, cfg, short_circuit_tier1=True)

    exp9 = _run_exp9_text_counterfactuals_and_hard_neg(
        cfg, scorer_obj, th_obj, va_ws, te_ws, sb_va, sb_te, led
    )
    exp3 = _run_exp3_analyst_queue(cfg, scorer_obj, th_obj, te_ws, sb_te, cic_w)
    exp8 = _run_exp8_causal_sparse_history(cfg, scorer_obj, th_obj, tr_ws, va_ws, te_ws, sb_va, sb_te)
    onboarding_audit = run_site_onboarding_later_block_audit(cfg, scorer_obj, th_obj, va_ws, te_ws, cic_w)
    exp12 = _run_exp12_faithfulness_and_cost_frontier(
        cfg, scorer_obj, th_obj, tr_ws, va_ws, te_ws, sb_va, sb_te, led
    )

    payload = stamp(
        cfg,
        tier="B_reused_dev",
        sealed_test_touched=False,
        exp9_natural_text_counterfactuals_and_hard_neg=exp9,
        exp3_analyst_queue_simulation=exp3,
        exp8_causal_same_host_sparse_history=exp8,
        site_onboarding_later_block_audit=onboarding_audit,
        exp12_explanation_faithfulness_and_cost_frontier=exp12,
    )
    out_dir = cfg.paths.outputs / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "workbook_experiments.json"
    write_json(out_path, payload)
    logger.bind(path=out_path.as_posix()).info("Workbook Experiments (#9, #3, #8, #12) written")
    return payload
