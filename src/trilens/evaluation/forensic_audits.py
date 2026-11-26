"""Comprehensive forensic scientific audits: H1, H4, H5, H6, H7, H12, and conn_ofat loss justification.

Executes strictly read-only forensic analyses using existing frozen checkpoints and non-sealed splits
(ZERO retraining of Stage-1 models, ZERO reads of ``sealed_test``, ZERO mutation of ``outputs/test_access.jsonl``):
- ``H1``: Seen-host vs brand-new-host stratification on ``report_test``, per-host leakage, host-clustered
  95% CIs vs host x hour CIs, and exact Clopper-Pearson 95% binomial CIs for 3-host held-out families.
- ``H4`` (``outputs/eval/text_audit.json``): String coverage, A2 restricted to string-bearing windows,
  complete enumeration of verdict-flipping windows, MiniLM FPR on real benign TON_IoT train/val strings,
  exact ``source x field x label x split`` table, and trivial dataset-identity shortcut probe.
- ``H5``: Cost sensitivity curves over ``theta``, ``lambda_ood``, and ``delta_traffic`` plus 4->1 LOFO
  threshold transfer spread across the 5 held-out known families.
- ``H6``: Deeper calibration — class-wise ECE, Roelofs et al. (2022) monotonic sweep ECE, NLL, Brier score,
  top-bin concentration, confidence distribution on unknown windows, and CIC-IDS2017 shift calibration.
- ``H7``: Base-rate precision (16.2%, 1.0%, 0.1%), 24,000 / 12,000 clinic daily alert arithmetic, and
  empirical per-host-per-hour alert deduplication & host concentration on ``report_test`` and ``CIC-IDS2017``.
- ``H12`` (``outputs/eval/near_duplicate_audit.json``): Cosine nearest-neighbor audit (``>= 0.995``,
  ``>= 0.999``) on standardized features and Stage-1 embeddings across all 15 non-sealed split pairs,
  5 LOFO folds, and 3 host-disjoint folds, identical-feature opposite-label check, and ``report_test``
  metrics with near-duplicates removed.
- ``conn_ofat_loss_justification``: Logged-evidence comparison of Logit-Adjusted CE + SupCon vs
  Inverse-Frequency CE strictly on ``train + val``.
"""

from __future__ import annotations

import json
import math
import re
from itertools import combinations
from pathlib import Path

import numpy as np
import polars as pl
from loguru import logger
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from trilens.data.dataset import UNKNOWN, WindowSet, classes, load_windows
from trilens.data.ledger import Ledger
from trilens.evaluation import baselines as bl
from trilens.evaluation.bootstrap import cluster_bootstrap
from trilens.evaluation.calibration import (
    apply_calibration,
    brier_score_binary,
    brier_score_multiclass,
    classwise_ece,
    ece_table,
    fit_validated_calibrator,
    nll_score,
    sweep_ece,
)
from trilens.evaluation.costs import NO_FAMILY, cost_per_1000, window_costs_v2
from trilens.evaluation.evaluate import _fit_hgb_bundle, _load_cic_window_set, _open_world
from trilens.evaluation.host_disjoint import MULTI_HOST_FAMILIES, _assign_host_folds, _concat_ws
from trilens.evaluation.lofo import host_hour_clusters
from trilens.evaluation.matched_budget import _decide_compat, _load_lofo_val_pool, _tune_on_val_for_cap
from trilens.evaluation.metrics import (
    benign_false_escalation,
    known_macro_f1,
    macro_f1_breakdown,
    ood_auroc,
    ood_auroc_comparators,
    paired_known_attack_attribution,
    safe_ci_dict,
    unknown_to_normal_leakage,
)
from trilens.evaluation.scoring import ScoredBatch, score_window_set
from trilens.models.conn import ConnTransformer
from trilens.models.ood import DeepKNN, l2_normalize, stage1_concat_embeddings
from trilens.models.text import score_and_embed_strings
from trilens.models.train import predict_conn
from trilens.pipeline.triage import (
    OFF,
    Scorer,
    Thresholds,
    _filter_strings_for_text,
    load_thresholds,
)
from trilens.utils.config import Config
from trilens.utils.provenance import stamp, write_json


def _binom_tail_sum(n: int, p: float, start: int, end: int) -> float:
    """Overflow-safe exact binomial probability sum ``sum_{i=start..end} C(n, i) p^i (1-p)^(n-i)``."""
    if p <= 0.0:
        return 1.0 if start <= 0 <= end else 0.0
    if p >= 1.0:
        return 1.0 if start <= n <= end else 0.0
    lp = math.log(p)
    lq = math.log1p(-p)
    ln_fact_n = math.lgamma(n + 1)
    total = 0.0
    for i in range(start, end + 1):
        log_term = ln_fact_n - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * lp + (n - i) * lq
        if log_term > -745.0:
            total += math.exp(log_term)
    return total


def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact two-sided ``(1 - alpha)`` Clopper-Pearson binomial confidence interval (stdlib math bisection)."""
    if n <= 0:
        return float("nan"), float("nan")
    target = alpha / 2.0
    if k <= 0:
        lo = 0.0
    else:
        a, b = 0.0, 1.0
        for _ in range(60):
            mid = 0.5 * (a + b)
            if _binom_tail_sum(n, mid, k, n) < target:
                a = mid
            else:
                b = mid
        lo = 0.5 * (a + b)
    if k >= n:
        hi = 1.0
    else:
        a, b = 0.0, 1.0
        for _ in range(60):
            mid = 0.5 * (a + b)
            if _binom_tail_sum(n, mid, 0, k) > target:
                a = mid
            else:
                b = mid
        hi = 0.5 * (a + b)
    return lo, hi


def _ci_dict(fn, clusters: np.ndarray, n_boot: int, seed: int, level: float) -> dict[str, float] | None:  # noqa: ANN001
    p, lo, hi = cluster_bootstrap(fn, clusters, n_boot, seed, level)
    return safe_ci_dict(p, lo, hi, digits=6, value_key="value")


# ---------------------------------------------------------------- H1: Seen vs New Hosts & Host-Clustered CIs


def _audit_h1_hosts(
    cfg: Config,
    tr: WindowSet,
    te: WindowSet,
    sb_te: ScoredBatch,
    n_cls: int,
) -> dict[str, object]:
    train_hosts = set(tr.meta["orig_h"].to_list())
    te_hosts = te.meta["orig_h"].to_numpy().astype(str)
    te_groups = te.meta["group"].to_numpy().astype(str)
    is_seen = np.array([h in train_hosts for h in te_hosts], dtype=bool)
    is_new = ~is_seen
    y = te.y
    n_boot = int(cfg.evaluation.bootstrap_resamples)
    ci_lvl = float(cfg.evaluation.ci_level)

    def _subset_summary(mask: np.ndarray) -> dict[str, object]:
        n = int(mask.sum())
        if n == 0:
            return {"windows": 0}
        ys, vs, fs, ps = y[mask], sb_te.verdict[mask], sb_te.family[mask], sb_te.probs_fused[mask]
        os_ = sb_te.ood_distance[mask]
        ben, unk, kn, kn_atk = (ys == 0), (ys == UNKNOWN), (ys != UNKNOWN), (ys > 0)
        f1_bd = macro_f1_breakdown(ys, ps, n_cls, class_names=classes(cfg), digits=6)
        ood_comp = ood_auroc_comparators(ys, os_, digits=6)
        benign_only_f1 = (
            round(
                float(
                    f1_score((ys[kn] == 0).astype(int), (ps[kn].argmax(1) == 0).astype(int), zero_division=0)
                ),
                6,
            )
            if (ben.any() and not kn_atk.any())
            else None
        )
        return {
            "windows": n,
            "hosts": int(len(set(te_hosts[mask].tolist()))),
            "benign_windows": int(ben.sum()),
            "known_attack_windows": int(kn_atk.sum()),
            "unknown_windows": int(unk.sum()),
            "known_macro_f1": round(float(known_macro_f1(ys, ps, n_cls)), 6)
            if (kn.any() and kn_atk.any())
            else None,
            "macro_f1_all_6_classes": f1_bd.get("macro_f1_all_6_classes", f1_bd["macro_f1_all_classes"]),
            "macro_f1_present_classes": f1_bd["macro_f1_present_classes"],
            "known_class_support": f1_bd["class_support"],
            "benign_only_f1": benign_only_f1,
            "known_macro_f1_note": (
                "undefined (0 known attack windows in subset; see benign_only_f1)"
                if (kn.any() and not kn_atk.any())
                else None
            ),
            "unknown_to_normal_leakage": round(float(unknown_to_normal_leakage(ys, vs)), 6)
            if unk.any()
            else None,
            "benign_false_escalation": round(float(benign_false_escalation(ys, vs)), 6)
            if ben.any()
            else None,
            "known_attack_missed": round(float((vs[kn_atk] == "normal").mean()), 6) if kn_atk.any() else None,
            "ood_auroc_heldout": round(float(ood_auroc(ys, os_)), 6) if (unk.any() and kn.any()) else None,
            **ood_comp,
            "cost_s1_per_1000": round(float(cost_per_1000(cfg.cost_scenarios.S1, ys, vs, fs)), 2),
        }

    # Per-group seen-host share
    seen_share_by_group: dict[str, dict[str, object]] = {}
    for g in sorted(set(te_groups.tolist())):
        gm = te_groups == g
        seen_share_by_group[g] = {
            "windows": int(gm.sum()),
            "seen_host_windows": int((gm & is_seen).sum()),
            "new_host_windows": int((gm & is_new).sum()),
            "seen_host_share": round(float((gm & is_seen).sum() / max(int(gm.sum()), 1)), 4),
            "distinct_hosts": int(len(set(te_hosts[gm].tolist()))),
            "new_hosts": int(len(set(te_hosts[gm & is_new].tolist()))),
        }

    # Per-host leakage table for held-out unknown families + exact Clopper-Pearson CIs
    unk_host_rows: list[dict[str, object]] = []
    clopper_pearson_families: dict[str, dict[str, object]] = {}
    for fam_g in sorted({str(g) for g in te_groups[y == UNKNOWN]}):
        fm = (y == UNKNOWN) & (te_groups == fam_g)
        f_hosts = sorted(set(te_hosts[fm].tolist()))
        hosts_any_detected = 0
        hosts_maj_detected = 0
        for h in f_hosts:
            hm = fm & (te_hosts == h)
            n_h = int(hm.sum())
            n_miss = int((sb_te.verdict[hm] == "normal").sum())
            n_det = n_h - n_miss
            if n_det > 0:
                hosts_any_detected += 1
            if n_det * 2 >= n_h:
                hosts_maj_detected += 1
            cp_lo, cp_hi = clopper_pearson_ci(n_miss, n_h)
            unk_host_rows.append(
                {
                    "family": fam_g,
                    "host": h,
                    "seen_in_train": bool(h in train_hosts),
                    "windows": n_h,
                    "detected": n_det,
                    "missed": n_miss,
                    "leakage_rate": round(n_miss / max(n_h, 1), 6),
                    "leakage_clopper_pearson_95ci": [round(cp_lo, 6), round(cp_hi, 6)],
                }
            )
        n_hosts_f = len(f_hosts)
        any_lo, any_hi = clopper_pearson_ci(hosts_any_detected, n_hosts_f)
        maj_lo, maj_hi = clopper_pearson_ci(hosts_maj_detected, n_hosts_f)
        clopper_pearson_families[fam_g] = {
            "n_hosts": n_hosts_f,
            "hosts_any_window_detected": hosts_any_detected,
            "hosts_any_detected_clopper_pearson_95ci": [round(any_lo, 6), round(any_hi, 6)],
            "hosts_majority_detected": hosts_maj_detected,
            "hosts_majority_detected_clopper_pearson_95ci": [round(maj_lo, 6), round(maj_hi, 6)],
        }

    # Compare host-clustered 95% CIs vs host x hour 95% CIs on report_test
    host_cl = te_hosts
    hh_cl = host_hour_clusters(te.meta, cfg.data.window_seconds)
    ben, unk, in_dist = (y == 0), (y == UNKNOWN), (y != UNKNOWN)
    c_s1 = window_costs_v2(cfg.cost_scenarios.S1, y, sb_te.verdict, sb_te.family)
    pred = sb_te.probs_fused.argmax(axis=1)
    labels = list(range(n_cls))

    metric_fns = {
        "known_macro_f1": lambda idx: (
            float(
                f1_score(
                    y[idx[in_dist[idx]]],
                    pred[idx[in_dist[idx]]],
                    average="macro",
                    labels=labels,
                    zero_division=0,
                )
            )
            if in_dist[idx].any()
            else float("nan")
        ),
        "unknown_to_normal_leakage": lambda idx: (
            float((sb_te.verdict[idx][unk[idx]] == "normal").mean()) if unk[idx].any() else float("nan")
        ),
        "benign_false_escalation": lambda idx: (
            float((sb_te.verdict[idx][ben[idx]] != "normal").mean()) if ben[idx].any() else float("nan")
        ),
        "ood_auroc_heldout": lambda idx: (
            float(roc_auc_score(unk[idx], sb_te.ood_distance[idx]))
            if (unk[idx].any() and in_dist[idx].any())
            else float("nan")
        ),
        "ood_auroc_vs_all_known": lambda idx: (
            float(roc_auc_score(unk[idx], sb_te.ood_distance[idx]))
            if (unk[idx].any() and in_dist[idx].any())
            else float("nan")
        ),
        "ood_auroc_vs_benign": lambda idx: (
            float(roc_auc_score(unk[idx][unk[idx] | ben[idx]], sb_te.ood_distance[idx][unk[idx] | ben[idx]]))
            if (unk[idx].any() and ben[idx].any())
            else float("nan")
        ),
        "cost_s1_per_1000": lambda idx: float(c_s1[idx].mean() * 1000.0),
    }
    ci_comparison: dict[str, dict[str, object]] = {}
    for mk, fn in metric_fns.items():
        h_ci = _ci_dict(fn, host_cl, n_boot, cfg.seed, ci_lvl)
        hh_ci = _ci_dict(fn, hh_cl, n_boot, cfg.seed, ci_lvl)
        if h_ci is not None and hh_ci is not None:
            w_h = h_ci["ci_high"] - h_ci["ci_low"]
            w_hh = hh_ci["ci_high"] - hh_ci["ci_low"]
            ratio: float | None = round(w_h / max(w_hh, 1e-12), 3)
        else:
            ratio = None
        ci_comparison[mk] = {
            "host_clustered_95ci": h_ci,
            "host_hour_clustered_95ci": hh_ci,
            "host_to_hosthour_width_ratio": ratio,
        }

    # Programmatic seen-host shares for report_test & sealed_test from outputs/data/host_family_matrix.csv (0 sealed model reads)
    matrix_overlap: dict[str, dict[str, object]] = {}
    mat_path = cfg.paths.outputs / "data" / "host_family_matrix.csv"
    if mat_path.is_file():
        mat_df = pl.read_csv(mat_path)
        if {"split", "orig_h", "windows"}.issubset(set(mat_df.columns)):
            mat_train_hosts = set(mat_df.filter(pl.col("split") == "train")["orig_h"].to_list())
            for sp_name in ("val", "report_test", "sealed_test"):
                sp_df = mat_df.filter(pl.col("split") == sp_name)
                if sp_df.height > 0:
                    tot_w = int(sp_df["windows"].sum())
                    seen_w = int(sp_df.filter(pl.col("orig_h").is_in(list(mat_train_hosts)))["windows"].sum())
                    matrix_overlap[sp_name] = {
                        "total_windows": tot_w,
                        "seen_host_windows": seen_w,
                        "new_host_windows": tot_w - seen_w,
                        "seen_host_share": round(float(seen_w / max(tot_w, 1)), 6),
                        "distinct_hosts": int(sp_df["orig_h"].n_unique()),
                    }

    return {
        "tier": "B_reused_dev",
        "split": "report_test",
        "overall_seen_host_window_share": round(float(is_seen.mean()), 6),
        "n_distinct_hosts_report_test": int(len(np.unique(host_cl))),
        "n_distinct_host_hour_clusters": int(len(np.unique(hh_cl))),
        "host_overlap_from_matrix": matrix_overlap,
        "seen_training_hosts": _subset_summary(is_seen),
        "brand_new_hosts": _subset_summary(is_new),
        "seen_host_share_by_group": seen_share_by_group,
        "heldout_unknown_per_host_leakage": unk_host_rows,
        "clopper_pearson_3host_families": clopper_pearson_families,
        "ci_comparison_host_vs_host_hour": ci_comparison,
    }


# ---------------------------------------------------------------- H4: Text Audit & Dataset-Identity Shortcut Probe


def _surface_identity_features(texts: list[str], top_tlds: list[str]) -> np.ndarray:
    """Trivial surface features (length, char-class ratios, entropy, TLD indicators) for shortcut probe."""
    rows: list[list[float]] = []
    tld_idx = {t: i for i, t in enumerate(top_tlds)}
    for raw in texts:
        # Strip field tag [dns]/[uri]/[ua]/[tls]/[weird] so probe tests string surface shape, not tag
        body = re.sub(r"^\[[a-z]+\]\s*", "", str(raw).strip())
        n = max(len(body), 1)
        n_dig = sum(ch.isdigit() for ch in body)
        n_alp = sum(ch.isalpha() for ch in body)
        n_upp = sum(ch.isupper() for ch in body)
        n_dot = body.count(".")
        n_hyp = body.count("-")
        n_sl = body.count("/")
        n_pct = body.count("%") + body.count("?") + body.count("&") + body.count("=")
        # Shannon entropy
        counts: dict[str, int] = {}
        for ch in body:
            counts[ch] = counts.get(ch, 0) + 1
        ent = -sum((c / n) * math.log2(c / n) for c in counts.values())
        # Extract trailing label as TLD candidate
        host_part = body.split("/", 1)[0].split(":", 1)[0].strip(".").lower()
        tld = host_part.rsplit(".", 1)[-1] if "." in host_part else "<none>"
        tld_vec = [0.0] * len(top_tlds)
        if tld in tld_idx:
            tld_vec[tld_idx[tld]] = 1.0
        rows.append(
            [
                float(len(body)),
                math.log1p(len(body)),
                n_dig / n,
                n_alp / n,
                n_upp / n,
                n_dot / n,
                n_hyp / n,
                n_sl / n,
                n_pct / n,
                ent,
                float(n_dot),
                *tld_vec,
            ]
        )
    return np.asarray(rows, dtype=np.float64)


def _audit_h4_text(
    cfg: Config,
    scorer: Scorer,
    th: Thresholds,
    tr: WindowSet,
    va: WindowSet,
    te: WindowSet,
    sb_te: ScoredBatch,
) -> dict[str, object]:
    n_cls = len(classes(cfg))
    sb_a2 = score_window_set(scorer, te, th, cfg, use_text=False)

    # 1. String coverage on report_test (raw strings vs non-allowlisted scorable strings)
    raw_ss_te = [list(x or []) for x in te.meta["strings"].to_list()]
    flt_ss_te = [_filter_strings_for_text(scorer.rules, ss) for ss in raw_ss_te]
    has_raw = np.array([len(ss) > 0 for ss in raw_ss_te], dtype=bool)
    has_scorable = np.array([len(ss) > 0 for ss in flt_ss_te], dtype=bool)
    has_q = ~np.isnan(sb_te.q_text)
    y = te.y
    groups = te.meta["group"].to_numpy().astype(str)

    def _cov(m: np.ndarray) -> dict[str, object]:
        cnt = int(m.sum())
        return {
            "windows": cnt,
            "with_raw_strings": int((m & has_raw).sum()),
            "raw_string_share": round(float((m & has_raw).sum() / max(cnt, 1)), 6),
            "with_scorable_strings": int((m & has_scorable).sum()),
            "scorable_string_share": round(float((m & has_scorable).sum() / max(cnt, 1)), 6),
            "with_scored_q_text": int((m & has_q).sum()),
        }

    coverage = {
        "all_report_test": _cov(np.ones(len(te), dtype=bool)),
        "all_attacks": _cov(y != 0),
        "known_attacks": _cov(y > 0),
        "unknown_attacks": _cov(y == UNKNOWN),
        "all_benign": _cov(y == 0),
        "normal_non_http": _cov(groups == "normal"),
        "normal_http": _cov(groups == f"normal:{cfg.data.heldout_service}"),
    }

    # 2. A2 restricted strictly to string-bearing windows (has_scorable)
    m_str = has_scorable
    a2_subset: dict[str, object] = {"n_string_bearing_windows": int(m_str.sum())}
    if m_str.any():
        ys = y[m_str]
        for label, sb_x in (("a0_full_with_text", sb_te), ("a2_drop_text", sb_a2)):
            vs, fs, ps = sb_x.verdict[m_str], sb_x.family[m_str], sb_x.probs_fused[m_str]
            a2_subset[label] = {
                "known_macro_f1": round(float(known_macro_f1(ys, ps, n_cls)), 6),
                "unknown_to_normal_leakage": round(float(unknown_to_normal_leakage(ys, vs)), 6)
                if (ys == UNKNOWN).any()
                else None,
                "benign_false_escalation": round(float(benign_false_escalation(ys, vs)), 6)
                if (ys == 0).any()
                else None,
                "cost_s1_per_1000": round(float(cost_per_1000(cfg.cost_scenarios.S1, ys, vs, fs)), 2),
                "verdicts": {lbl: int((vs == lbl).sum()) for lbl in ("normal", "malicious", "anomalous")},
            }

    # 3. Complete list of every single window in report_test where Text flips the verdict
    flip_idx = np.flatnonzero(sb_te.verdict != sb_a2.verdict)
    verdict_flips: list[dict[str, object]] = []
    wids_te = te.meta["window_id"].to_list()
    hosts_te = te.meta["orig_h"].to_list()
    for i in flip_idx.tolist():
        verdict_flips.append(
            {
                "window_id": str(wids_te[i]),
                "orig_h": str(hosts_te[i]),
                "group": str(groups[i]),
                "y": int(y[i]),
                "n_events": int(len(te.events[i])),
                "raw_strings": raw_ss_te[i],
                "scorable_strings": flt_ss_te[i],
                "verdict_with_text": str(sb_te.verdict[i]),
                "reason_with_text": str(sb_te.reason[i]),
                "verdict_no_text": str(sb_a2.verdict[i]),
                "reason_no_text": str(sb_a2.reason[i]),
                "q_text": round(float(sb_te.q_text[i]), 6) if np.isfinite(sb_te.q_text[i]) else None,
                "q_text_adj": round(float(sb_te.q_text_adj[i]), 6)
                if np.isfinite(sb_te.q_text_adj[i])
                else None,
                "d_text": round(float(sb_te.d_text[i]), 6) if np.isfinite(sb_te.d_text[i]) else None,
            }
        )

    # 4. MiniLM FPR on REAL benign TON_IoT train/val strings
    real_benign_audit: dict[str, object] = {}
    toniot_benign_dns: list[str] = []
    if scorer.text is not None and scorer.tok is not None:
        max_len = scorer._active_text_max_length()
        for sp_name, ws_sp in (("train", tr), ("val", va)):
            ben_m = ws_sp.y == 0
            raw_b = [
                list(x or []) for x, is_b in zip(ws_sp.meta["strings"].to_list(), ben_m, strict=True) if is_b
            ]
            flt_b = [_filter_strings_for_text(scorer.rules, ss) for ss in raw_b]
            uniq_b = sorted({s for ss in flt_b for s in ss})
            if not uniq_b:
                real_benign_audit[sp_name] = {"unique_scorable_strings": 0}
                continue
            lg_b, _ = score_and_embed_strings(scorer.text, scorer.tok, uniq_b, max_len)
            p_raw = 1.0 / (1.0 + np.exp(-np.clip(lg_b.astype(np.float64), -40.0, 40.0)))
            p_cal = 1.0 / (
                1.0
                + np.exp(
                    -np.clip(
                        lg_b.astype(np.float64) / float(th.text_temperature) + float(th.text_bias),
                        -40.0,
                        40.0,
                    )
                )
            )
            tau_hi = float(th.tau_text_high)
            by_field: dict[str, dict[str, object]] = {}
            fields = [(m.group(1) if (m := re.match(r"^\[(\w+)\]", s)) else "other") for s in uniq_b]
            for fld in sorted(set(fields)):
                fm = np.array([f == fld for f in fields], dtype=bool)
                by_field[fld] = {
                    "unique_strings": int(fm.sum()),
                    "fpr_raw_at_0_50": round(float((p_raw[fm] >= 0.5).mean()), 6),
                    "fpr_cal_at_0_50": round(float((p_cal[fm] >= 0.5).mean()), 6),
                    "fpr_cal_at_tau_text_high": round(float((p_cal[fm] >= tau_hi).mean()), 6),
                }
            # Collect unique DNS strings for the dataset-identity probe
            for s in uniq_b:
                if s.startswith("[dns] "):
                    toniot_benign_dns.append(s)
            top_idx = np.argsort(p_cal)[::-1][:10]
            real_benign_audit[sp_name] = {
                "benign_windows_total": int(ben_m.sum()),
                "benign_windows_with_scorable_strings": int(sum(len(ss) > 0 for ss in flt_b)),
                "unique_scorable_strings": len(uniq_b),
                "fpr_raw_at_0_50": round(float((p_raw >= 0.5).mean()), 6),
                "fpr_cal_at_0_50": round(float((p_cal >= 0.5).mean()), 6),
                "fpr_cal_at_tau_text_high": round(float((p_cal >= tau_hi).mean()), 6),
                "tau_text_high_used": tau_hi,
                "by_field": by_field,
                "top_scoring_benign_strings": [
                    {
                        "text": uniq_b[int(i)],
                        "p_cal": round(float(p_cal[int(i)]), 4),
                        "p_raw": round(float(p_raw[int(i)]), 4),
                    }
                    for i in top_idx
                ],
            }

    # 5. Exact source x field x label x split count table from strings.parquet
    s_path = cfg.paths.processed / "strings.parquet"
    source_table: list[dict[str, object]] = []
    shortcut_probe: dict[str, object] = {}
    if s_path.is_file():
        sdf = pl.read_parquet(s_path).with_columns(
            field=pl.col("text").str.extract(r"^\[(\w+)\]", 1).fill_null("other")
        )
        tbl = (
            sdf.group_by("source", "field", "label", "split").len().sort("source", "field", "label", "split")
        )
        source_table = [
            {
                "source": str(r["source"]),
                "field": str(r["field"]),
                "label": int(r["label"]),
                "split": str(r["split"]),
                "count": int(r["len"]),
            }
            for r in tbl.iter_rows(named=True)
        ]

        # 6. Trivial Dataset-Identity Shortcut Probe (DNS domain sources: Tranco vs UMUDGA vs TON_IoT vs Hard-Neg)
        dns_tranco = sdf.filter(pl.col("source") == "tranco")["text"].to_list()
        dns_umudga = sdf.filter(pl.col("source") == "umudga")["text"].to_list()
        dns_hneg = sdf.filter((pl.col("source") == "hard_neg") & (pl.col("field") == "dns"))["text"].to_list()
        dns_toniot = sorted(set(toniot_benign_dns))

        all_probe_texts = dns_tranco + dns_umudga + dns_hneg + dns_toniot
        all_probe_y = (
            ["tranco"] * len(dns_tranco)
            + ["umudga"] * len(dns_umudga)
            + ["hard_neg"] * len(dns_hneg)
            + ["toniot_benign"] * len(dns_toniot)
        )
        # Top 20 TLDs across probe corpus
        tld_counts: dict[str, int] = {}
        for t in all_probe_texts:
            body = re.sub(r"^\[[a-z]+\]\s*", "", str(t).strip())
            hp = body.split("/", 1)[0].split(":", 1)[0].strip(".").lower()
            tld = hp.rsplit(".", 1)[-1] if "." in hp else "<none>"
            tld_counts[tld] = tld_counts.get(tld, 0) + 1
        top_tlds = [k for k, _ in sorted(tld_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:20]]

        def _cv_probe(texts_sub: list[str], labels_sub: list[str]) -> dict[str, object]:
            x = _surface_identity_features(texts_sub, top_tlds)
            y_arr = np.array(labels_sub, dtype=object)
            uniq_c = sorted(set(labels_sub))
            y_int = np.array([uniq_c.index(c) for c in labels_sub], dtype=np.int64)
            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=cfg.seed)
            oof_pred = np.zeros(len(y_int), dtype=np.int64)
            oof_prob = np.zeros((len(y_int), len(uniq_c)), dtype=np.float64)
            for tr_i, ev_i in skf.split(x, y_int):
                sc = StandardScaler().fit(x[tr_i])
                clf = LogisticRegression(C=1.0, max_iter=2000, random_state=cfg.seed)
                clf.fit(sc.transform(x[tr_i]), y_int[tr_i])
                oof_pred[ev_i] = clf.predict(sc.transform(x[ev_i]))
                oof_prob[ev_i] = clf.predict_proba(sc.transform(x[ev_i]))
            res: dict[str, object] = {
                "classes": uniq_c,
                "class_counts": {c: int((y_arr == c).sum()) for c in uniq_c},
                "cv5_accuracy": round(float(accuracy_score(y_int, oof_pred)), 6),
                "cv5_macro_f1": round(float(f1_score(y_int, oof_pred, average="macro", zero_division=0)), 6),
            }
            if len(uniq_c) == 2:
                res["cv5_auroc"] = round(float(roc_auc_score(y_int, oof_prob[:, 1])), 6)
            return res

        shortcut_probe = {
            "features": "length, log_length, char-class ratios (digit/alpha/upper/dot/hyphen/slash/query-punct), Shannon entropy, dot count, top-20 TLD indicators (ZERO lexical tokens or embeddings)",
            "4way_source_identity_tranco_vs_umudga_vs_hardneg_vs_toniot": _cv_probe(
                all_probe_texts, all_probe_y
            ),
            "2way_tranco_vs_umudga_without_hardneg": _cv_probe(
                dns_tranco + dns_umudga,
                ["benign_tranco"] * len(dns_tranco) + ["mal_umudga"] * len(dns_umudga),
            ),
            "2way_tranco_plus_hardneg_benign_vs_umudga": _cv_probe(
                dns_tranco
                + sdf.filter(
                    (pl.col("source") == "hard_neg") & (pl.col("field") == "dns") & (pl.col("label") == 0)
                )["text"].to_list()
                + dns_umudga,
                ["benign_tranco_hneg"]
                * (
                    len(dns_tranco)
                    + int(
                        sdf.filter(
                            (pl.col("source") == "hard_neg")
                            & (pl.col("field") == "dns")
                            & (pl.col("label") == 0)
                        ).height
                    )
                )
                + ["mal_umudga"] * len(dns_umudga),
            ),
            "2way_all_dns_label_with_hardneg": _cv_probe(
                sdf.filter(pl.col("field") == "dns")["text"].to_list(),
                [f"label_{int(v)}" for v in sdf.filter(pl.col("field") == "dns")["label"].to_list()],
            ),
        }

    return stamp(
        cfg,
        tier="B_reused_dev",
        split="report_test",
        report_test_string_coverage=coverage,
        a2_restricted_to_string_bearing_windows=a2_subset,
        n_verdict_flips_on_report_test=len(verdict_flips),
        verdict_flip_windows=verdict_flips,
        minilm_fpr_on_real_toniot_benign_strings=real_benign_audit,
        strings_parquet_source_field_label_split_counts=source_table,
        dataset_identity_shortcut_probe=shortcut_probe,
    )


# ---------------------------------------------------------------- H5: Threshold Stability & 4->1 LOFO Transfer


def _audit_h5_thresholds(
    cfg: Config,
    va: WindowSet,
    te: WindowSet,
    sb_va: ScoredBatch,
    sb_te: ScoredBatch,
    th: Thresholds,
) -> dict[str, object]:
    names = classes(cfg)
    lofo_pool = _load_lofo_val_pool(cfg, va, sb_va, th)
    y_v = lofo_pool["y"] if lofo_pool is not None else va.y
    p_v = lofo_pool["probs"] if lofo_pool is not None else sb_va.probs_fused
    ood_v = lofo_pool["ood"] if lofo_pool is not None else sb_va.ood_distance
    dtr_v = lofo_pool["d_traffic"] if lofo_pool is not None else sb_va.d_traffic
    dtx_v = lofo_pool["d_text"] if lofo_pool is not None else sb_va.d_text
    qt_v = lofo_pool["q_text"] if lofo_pool is not None else sb_va.q_text
    qta_v = lofo_pool["q_text_adj"] if lofo_pool is not None else sb_va.q_text_adj
    qtr_v = lofo_pool["q_traffic"] if lofo_pool is not None else sb_va.q_traffic
    r_v = lofo_pool["rules"] if lofo_pool is not None else sb_va.rules

    req_argmax = bool(cfg.triage.require_normal_argmax)
    tau_hi = float(getattr(th, "tau_text_high", OFF))
    tau_sp = str(getattr(th, "tau_text_high_space", "raw"))

    def _eval_point(theta_val: float, lam_val: float, dtr_val: float) -> dict[str, float]:
        v_va, _, f_va = _decide_compat(
            p_v,
            qt_v,
            r_v,
            theta_val,
            float(th.tau_m),  # type: ignore[arg-type]
            ood_distance=ood_v,
            lambda_ood=lam_val,  # type: ignore[arg-type]
            d_traffic=dtr_v,
            delta_traffic=dtr_val,  # type: ignore[arg-type]
            d_text=dtx_v,
            delta_text=float(th.delta_text),  # type: ignore[arg-type]
            q_text_adj=qta_v,
            q_traffic=qtr_v,  # type: ignore[arg-type]
            tau_text_high=tau_hi,
            tau_text_high_space=tau_sp,
            require_normal_argmax=req_argmax,
            class_names=names,
        )
        v_te, _, f_te = _decide_compat(
            sb_te.probs_fused,
            sb_te.q_text,
            sb_te.rules,
            theta_val,
            float(th.tau_m),
            ood_distance=sb_te.ood_distance,
            lambda_ood=lam_val,
            d_traffic=sb_te.d_traffic,
            delta_traffic=dtr_val,
            d_text=sb_te.d_text,
            delta_text=float(th.delta_text),
            q_text_adj=sb_te.q_text_adj,
            q_traffic=sb_te.q_traffic,
            tau_text_high=tau_hi,
            tau_text_high_space=tau_sp,
            require_normal_argmax=req_argmax,
            tier1_filtered=sb_te.tier1_filtered,
            class_names=names,
        )
        ben_va, unk_va = (y_v == 0), (y_v == UNKNOWN)
        ben_te, unk_te = (te.y == 0), (te.y == UNKNOWN)
        return {
            "val_cost_s1": round(float(cost_per_1000(cfg.cost_scenarios.S1, y_v, v_va, f_va)), 2),
            "val_benign_fpr": round(float((v_va[ben_va] != "normal").mean()), 6),
            "val_unknown_leakage": round(float((v_va[unk_va] == "normal").mean()), 6),
            "test_cost_s1": round(float(cost_per_1000(cfg.cost_scenarios.S1, te.y, v_te, f_te)), 2),
            "test_benign_fpr": round(float((v_te[ben_te] != "normal").mean()), 6),
            "test_unknown_leakage": round(float((v_te[unk_te] == "normal").mean()), 6),
        }

    # 1. Theta sensitivity sweep (quantifying flatness across [0.034, 0.974])
    theta_vals = [0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95]
    theta_curve = [
        {"theta": t, **_eval_point(t, float(th.lambda_ood), float(th.delta_traffic))} for t in theta_vals
    ]
    val_costs_th = [r["val_cost_s1"] for r in theta_curve]
    te_costs_th = [r["test_cost_s1"] for r in theta_curve]

    # 2. lambda_ood sensitivity sweep
    lam_vals = [0.10, 0.14, 0.18, 0.22, 0.26, 0.30, 0.34, 0.38, 0.45, 0.60, 1e9]
    lam_curve = [
        {
            "lambda_ood": (lam if lam < 1e8 else None),
            **_eval_point(float(th.theta), lam, float(th.delta_traffic)),
        }
        for lam in lam_vals
    ]

    # 3. delta_traffic sensitivity sweep
    dtr_vals = [0.25, 0.35, 0.45, 0.55, 0.65, 0.70, 0.733, 0.77, 0.85, 0.95, OFF]
    dtr_curve = [
        {"delta_traffic": dt, **_eval_point(float(th.theta), float(th.lambda_ood), dt)} for dt in dtr_vals
    ]

    # 4. 4-family -> 1-family LOFO threshold transfer across the 5 held-out known families
    transfer_folds: list[dict[str, object]] = []
    if lofo_pool is not None:
        va_groups = va.meta["group"].to_numpy().astype(str)
        n_va = len(va)
        fam_slices: dict[str, tuple[int, int]] = {}
        offset = n_va
        for fam in cfg.data.known_families:
            cnt = int((va_groups == f"attack:{fam}").sum())
            if offset + cnt <= len(y_v) and cnt > 0:
                fam_slices[fam] = (offset, offset + cnt)
                offset += cnt
        for held_fam, (a, b) in fam_slices.items():
            # Tune strictly on val + the OTHER 4 LOFO families (excluding held_fam's slice [a, b))
            keep = np.ones(len(y_v), dtype=bool)
            keep[a:b] = False
            tuned_4 = _tune_on_val_for_cap(
                y_val=y_v[keep],
                probs_val=p_v[keep],
                scenario=cfg.cost_scenarios.S1,  # type: ignore[index]
                cap=min(float(cfg.pipeline.benign_false_escalation_budget), 0.015),
                ood_val=ood_v[keep],
                q_text_val=qt_v[keep],  # type: ignore[index]
                rules_val=[r_v[i] for i in np.flatnonzero(keep).tolist()],  # type: ignore[index]
                d_traffic_val=dtr_v[keep],
                delta_traffic=float(th.delta_traffic),  # type: ignore[index]
                d_text_val=dtx_v[keep],
                delta_text=float(th.delta_text),  # type: ignore[index]
                q_text_adj_val=qta_v[keep],
                q_traffic_val=qtr_v[keep],  # type: ignore[index]
                tau_text_high=tau_hi,
                tau_text_high_space=tau_sp,
                require_normal_argmax=req_argmax,
                class_names=names,
            )
            use_d = bool(tuned_4["used_disagreement"])
            lam_4 = float(tuned_4["lambda_ood"])
            # Apply transferred thresholds to the held-out 5th family slice [a, b) and benign val
            v_h, _, _ = _decide_compat(
                p_v[a:b],
                qt_v[a:b] if use_d else np.full(b - a, np.nan),
                r_v[a:b],  # type: ignore[index]
                float(tuned_4["theta"]),
                float(tuned_4["tau_m"]),
                ood_distance=ood_v[a:b] if np.isfinite(lam_4) else None,
                lambda_ood=lam_4,  # type: ignore[index]
                d_traffic=dtr_v[a:b] if use_d else None,
                delta_traffic=float(th.delta_traffic) if use_d else OFF,  # type: ignore[index]
                d_text=dtx_v[a:b] if use_d else None,
                delta_text=float(th.delta_text) if use_d else OFF,  # type: ignore[index]
                q_text_adj=qta_v[a:b] if use_d else None,
                q_traffic=qtr_v[a:b] if use_d else None,  # type: ignore[index]
                tau_text_high=tau_hi if use_d else OFF,
                tau_text_high_space=tau_sp,
                require_normal_argmax=req_argmax,
                class_names=names,
            )
            transfer_folds.append(
                {
                    "heldout_family": held_fam,
                    "n_heldout_windows": int(b - a),
                    "tuned_theta": round(float(tuned_4["theta"]), 6),
                    "tuned_lambda_ood": round(lam_4, 6) if np.isfinite(lam_4) else None,
                    "tuned_tau_m": round(float(tuned_4["tau_m"]), 4),
                    "train4_benign_fpr": round(float(tuned_4["achieved_val_fpr"]), 6),
                    "heldout_family_leakage": round(float((v_h == "normal").mean()), 6),
                    "heldout_family_abstained": round(float((v_h == "anomalous").mean()), 6),
                    "heldout_family_named_malicious": round(float((v_h == "malicious").mean()), 6),
                }
            )

    t_leaks = [float(r["heldout_family_leakage"]) for r in transfer_folds]
    t_lams = [float(r["tuned_lambda_ood"]) for r in transfer_folds if r["tuned_lambda_ood"] is not None]
    return {
        "shipped_thresholds": {
            "theta": float(th.theta),
            "tau_m": float(th.tau_m),
            "lambda_ood": float(th.lambda_ood),
            "delta_traffic": float(th.delta_traffic),
            "delta_text": float(th.delta_text),
            "tau_text_high": tau_hi,
            "beta_text": float(th.beta_text),
        },
        "stored_threshold_cis": dict(th.threshold_cis),
        "theta_flatness_summary": {
            "val_cost_s1_range_over_0_05_to_0_95": round(float(max(val_costs_th) - min(val_costs_th)), 2),
            "test_cost_s1_range_over_0_05_to_0_95": round(float(max(te_costs_th) - min(te_costs_th)), 2),
            "val_cost_s1_min": round(float(min(val_costs_th)), 2),
            "val_cost_s1_max": round(float(max(val_costs_th)), 2),
            "test_cost_s1_min": round(float(min(te_costs_th)), 2),
            "test_cost_s1_max": round(float(max(te_costs_th)), 2),
            "interpretation": (
                "With require_normal_argmax=True and Stage-1 Deep kNN handling OOD, expected S1 cost is nearly "
                "flat across theta in [0.05, 0.90], explaining why theta's bootstrap CI spans [0.034, 0.974] "
                "and why theta=0.50 acts as an unidentifiable grid midpoint rather than a sharp optimum."
            ),
        },
        "theta_sensitivity_curve": theta_curve,
        "lambda_ood_sensitivity_curve": lam_curve,
        "delta_traffic_sensitivity_curve": dtr_curve,
        "lofo_4to1_threshold_transfer": {
            "folds": transfer_folds,
            "heldout_leakage_mean": round(float(np.mean(t_leaks)), 6) if t_leaks else None,
            "heldout_leakage_std": round(float(np.std(t_leaks, ddof=0)), 6) if t_leaks else None,
            "heldout_leakage_min_max": [round(float(min(t_leaks)), 6), round(float(max(t_leaks)), 6)]
            if t_leaks
            else None,
            "tuned_lambda_ood_min_max": [round(float(min(t_lams)), 6), round(float(max(t_lams)), 6)]
            if t_lams
            else None,
        },
    }


# ---------------------------------------------------------------- H6: Deeper Calibration & Shift Calibration


def _audit_h6_calibration(
    cfg: Config,
    scorer: Scorer,
    th: Thresholds,
    tr: WindowSet,
    va: WindowSet,
    te: WindowSet,
    sb_te_full: ScoredBatch,
    cic_ws: WindowSet | None,
    ledger: Ledger,
    *,
    sb_te_shipped: ScoredBatch | None = None,
) -> dict[str, object]:
    names = classes(cfg)
    n_cls = len(names)
    known = te.y != UNKNOWN
    unk = te.y == UNKNOWN
    pk = sb_te_full.probs_fused[known]
    yk = te.y[known]

    conf_k = pk.max(axis=1)
    corr_k = pk.argmax(axis=1) == yk
    ece_w, tbl_w = ece_table(conf_k, corr_k, cfg.evaluation.ece_bins, "width")
    ece_m, _ = ece_table(conf_k, corr_k, cfg.evaluation.ece_bins, "mass")
    ece_sw, b_sw = sweep_ece(conf_k, corr_k, max_bins=50)
    cw_ece, cw_per_idx = classwise_ece(pk, yk, bins=cfg.evaluation.ece_bins, scheme="width")
    nll_k = nll_score(pk, yk)
    brier_k = brier_score_multiclass(pk, yk)

    top_bin_lo = 1.0 - 1.0 / float(cfg.evaluation.ece_bins)
    top_bin_share = float((conf_k >= top_bin_lo).mean())
    overconf_gap = float(conf_k.mean() - corr_k.mean())

    # Confidence distribution on UNKNOWN held-out windows (backdoor + ransomware)
    unk_block: dict[str, object] = {}
    if unk.any():
        pu = sb_te_full.probs_fused[unk]
        conf_u = pu.max(axis=1)
        pred_u = pu.argmax(axis=1)
        unk_block = {
            "n_unknown_windows": int(unk.sum()),
            "mean_max_prob": round(float(conf_u.mean()), 6),
            "quantiles_max_prob": {
                f"p{q}": round(float(np.quantile(conf_u, q / 100.0)), 6) for q in (10, 25, 50, 75, 90)
            },
            "share_max_prob_ge_0_90": round(float((conf_u >= 0.90).mean()), 6),
            "share_max_prob_ge_0_95": round(float((conf_u >= 0.95).mean()), 6),
            "share_max_prob_ge_0_99": round(float((conf_u >= 0.99).mean()), 6),
            "argmax_class_distribution": {
                names[c]: int((pred_u == c).sum()) for c in range(n_cls) if int((pred_u == c).sum()) > 0
            },
            "p_normal_mean_on_unknown": round(float(pu[:, 0].mean()), 6),
        }

    # Calibration under domain shift on CIC-IDS2017 (binary attack vs benign: TriLens vs Cal-HGB vs Raw HGB)
    cic_cal_block: dict[str, object] = {"evaluated": False}
    if cic_ws is not None and len(cic_ws) > 0:
        sb_cic = score_window_set(scorer, cic_ws, th, cfg, short_circuit_tier1=False)
        y_cic_bin = (cic_ws.y != 0).astype(np.float64)
        hgb_m, hgb_cal, _, _ = _fit_hgb_bundle(cfg, tr, va, ledger, n_cls)
        x_cic = bl.window_aggregates(cic_ws)
        p_cic_raw = bl.proba_full(hgb_m, x_cic, n_cls)  # type: ignore[arg-type]
        p_cic_cal = bl.calibrated_hgb_proba(hgb_m, x_cic, n_cls, hgb_cal)  # type: ignore[arg-type]

        def _bin_cal_stats(q_atk: np.ndarray) -> dict[str, object]:
            q = np.clip(np.asarray(q_atk, dtype=np.float64), 1e-7, 1.0 - 1e-7)
            conf = np.maximum(q, 1.0 - q)
            corr = (q >= 0.5) == (y_cic_bin >= 0.5)
            ew_c, _ = ece_table(conf, corr, cfg.evaluation.ece_bins, "width")
            em_c, _ = ece_table(conf, corr, cfg.evaluation.ece_bins, "mass")
            sw_c, bs_c = sweep_ece(conf, corr, max_bins=50)
            pos_ew_c, _ = ece_table(q, y_cic_bin, cfg.evaluation.ece_bins, "width")
            nll_c = float(-(y_cic_bin * np.log(q) + (1.0 - y_cic_bin) * np.log(1.0 - q)).mean())
            brier_c = brier_score_binary(q, y_cic_bin)
            return {
                "ece_top_width": round(float(ew_c), 6),
                "ece_top_mass": round(float(em_c), 6),
                "ece_sweep": round(float(sw_c), 6),
                "ece_sweep_bins": int(bs_c),
                "ece_attack_prob_width": round(float(pos_ew_c), 6),
                "binary_nll": round(nll_c, 6),
                "binary_brier": round(float(brier_c), 6),
                "mean_predicted_attack_prob": round(float(q.mean()), 6),
                "empirical_attack_prevalence": round(float(y_cic_bin.mean()), 6),
            }

        cic_cal_block = {
            "evaluated": True,
            "tier": "B_reused_dev",
            "windows": len(cic_ws),
            "attack_prevalence": round(float(y_cic_bin.mean()), 6),
            "trilens_fused": _bin_cal_stats(1.0 - sb_cic.probs_fused[:, 0]),
            "calibrated_hgb": _bin_cal_stats(1.0 - p_cic_cal[:, 0]),
            "raw_hgb": _bin_cal_stats(1.0 - p_cic_raw[:, 0]),
        }

    # Separate held-out conditional reliability & counts by route (Tier-1 fast-exit vs Tier-2 full-neural, PDF Finding 9).
    # Always score with a cold string LRU cache so route split matches standalone `trilens evaluate` deterministically
    # (218 fast-exit: 217 benign + 1 scanning vs 2,677 Tier-2 full-neural on report_test).
    route_reliability: dict[str, object] = {}
    if sb_te_shipped is not None:
        scorer.lru_cache.clear()
        sb_te_route = score_window_set(scorer, te, th, cfg, short_circuit_tier1=True)
        t1_mask = np.asarray(sb_te_route.tier1_filtered, dtype=bool)
        t2_mask = ~t1_mask
        te_groups_arr = te.meta["group"].to_numpy().astype(str)

        # Route 1: Tier-1 fast-exit (Tier-2 neural models skipped)
        n_t1 = int(t1_mask.sum())
        t1_ben = int((t1_mask & (te.y == 0)).sum())
        t1_ka = int((t1_mask & (te.y > 0)).sum())
        t1_unk = int((t1_mask & (te.y == UNKNOWN)).sum())
        t1_missed_grps: dict[str, int] = {}
        for g_v in te_groups_arr[t1_mask & (te.y != 0)].tolist():
            t1_missed_grps[str(g_v)] = t1_missed_grps.get(str(g_v), 0) + 1
        if n_t1 > 0:
            p_t1_atk = np.clip(sb_te_route.tier1_probs[t1_mask].astype(np.float64), 1e-6, 1.0 - 1e-6)
            p_t1_norm = 1.0 - p_t1_atk
            y_t1_is_norm = (te.y[t1_mask] == 0).astype(np.float64)
            t1_ew, _ = ece_table(p_t1_norm, y_t1_is_norm >= 0.5, cfg.evaluation.ece_bins, "width")
            t1_em, _ = ece_table(p_t1_norm, y_t1_is_norm >= 0.5, cfg.evaluation.ece_bins, "mass")
            t1_brier = float(brier_score_binary(p_t1_norm, y_t1_is_norm))
            t1_entry: dict[str, object] = {
                "score_origin": "tier1_screen",
                "tier2_skipped": True,
                "n_windows": n_t1,
                "benign_windows": t1_ben,
                "known_attack_windows": t1_ka,
                "unknown_windows": t1_unk,
                "missed_attack_groups": dict(sorted(t1_missed_grps.items())),
                "empirical_accuracy": round(float(y_t1_is_norm.mean()), 6),
                "mean_confidence_tier1_p_normal": round(float(p_t1_norm.mean()), 6),
                "mean_tier1_attack_prob": round(float(p_t1_atk.mean()), 6),
                "mean_confidence_minus_accuracy": round(float(p_t1_norm.mean() - y_t1_is_norm.mean()), 6),
                "ece_equal_width": round(float(t1_ew), 6),
                "ece_equal_mass": round(float(t1_em), 6),
                "brier_score": round(t1_brier, 6),
                "note": "Tier-2 neural encoders (Conn, Image, Text, Fusion, kNN) were skipped (cold LRU cache); confidence reflects Tier-1 42k MLP screen only.",
            }
        else:
            t1_entry = {"score_origin": "tier1_screen", "tier2_skipped": True, "n_windows": 0}

        # Route 2: Tier-2 full neural path
        n_t2 = int(t2_mask.sum())
        t2_kn_mask = t2_mask & (te.y != UNKNOWN)
        t2_unk_mask = t2_mask & (te.y == UNKNOWN)
        n_t2_kn = int(t2_kn_mask.sum())
        if n_t2_kn > 0:
            p_t2_kn = sb_te_route.probs_fused[t2_kn_mask]
            y_t2_kn = te.y[t2_kn_mask]
            conf_t2 = p_t2_kn.max(axis=1)
            corr_t2 = p_t2_kn.argmax(axis=1) == y_t2_kn
            t2_ew, _ = ece_table(conf_t2, corr_t2, cfg.evaluation.ece_bins, "width")
            t2_em, _ = ece_table(conf_t2, corr_t2, cfg.evaluation.ece_bins, "mass")
            t2_brier = float(brier_score_multiclass(p_t2_kn, y_t2_kn))
            t2_nll = float(nll_score(p_t2_kn, y_t2_kn))
            t2_kn_stats: dict[str, object] = {
                "n_known_windows": n_t2_kn,
                "benign_windows": int((t2_mask & (te.y == 0)).sum()),
                "known_attack_windows": int((t2_mask & (te.y > 0)).sum()),
                "empirical_accuracy": round(float(corr_t2.mean()), 6),
                "mean_confidence": round(float(conf_t2.mean()), 6),
                "mean_confidence_minus_accuracy": round(float(conf_t2.mean() - corr_t2.mean()), 6),
                "ece_equal_width": round(float(t2_ew), 6),
                "ece_equal_mass": round(float(t2_em), 6),
                "brier_score": round(t2_brier, 6),
                "nll": round(t2_nll, 6),
            }
        else:
            t2_kn_stats = {"n_known_windows": 0}
        n_t2_unk = int(t2_unk_mask.sum())
        if n_t2_unk > 0:
            v_t2_unk = sb_te_route.verdict[t2_unk_mask]
            p_t2_unk = sb_te_route.probs_fused[t2_unk_mask]
            t2_unk_stats: dict[str, object] = {
                "n_unknown_windows": n_t2_unk,
                "mean_max_prob": round(float(p_t2_unk.max(axis=1).mean()), 6),
                "escalated_rate": round(float((v_t2_unk != "normal").mean()), 6),
                "abstained_rate": round(float((v_t2_unk == "anomalous").mean()), 6),
                "named_malicious_rate": round(float((v_t2_unk == "malicious").mean()), 6),
                "leaked_normal_rate": round(float((v_t2_unk == "normal").mean()), 6),
            }
        else:
            t2_unk_stats = {"n_unknown_windows": 0}
        t2_entry: dict[str, object] = {
            "score_origin": "tier2_neural",
            "tier2_skipped": False,
            "n_windows": n_t2,
            "known_windows_reliability": t2_kn_stats,
            "unknown_windows_behavior": t2_unk_stats,
        }
        route_reliability = {
            "split": "report_test",
            "cache_state": "cold_lru_cache_matching_standalone_evaluate",
            "total_windows": len(te),
            "route_count_identity_ok": bool(n_t1 + n_t2 == len(te)),
            "tier1_fast_exit": t1_entry,
            "tier2_full_neural": t2_entry,
        }

    return {
        "tier": "B_reused_dev",
        "report_test_known": {
            "items": int(known.sum()),
            "ece_equal_width": round(float(ece_w), 6),
            "ece_equal_mass": round(float(ece_m), 6),
            "ece_sweep_roelofs2022": round(float(ece_sw), 6),
            "ece_sweep_optimal_bins": int(b_sw),
            "classwise_ece": round(float(cw_ece), 6),
            "per_class_ece": {names[k]: round(float(v), 6) for k, v in cw_per_idx.items()},
            "nll": round(float(nll_k), 6),
            "brier_score": round(float(brier_k), 6),
            "top_bin_lower_edge": round(top_bin_lo, 4),
            "top_bin_item_share": round(top_bin_share, 6),
            "mean_confidence_minus_accuracy": round(overconf_gap, 6),
            "calibration_direction": "slight_overconfidence"
            if overconf_gap > 0.001
            else ("slight_underconfidence" if overconf_gap < -0.001 else "well_calibrated"),
            "bin_counts_width": [int(c) for c in tbl_w["count"].to_list()],
        },
        "conditional_route_reliability_report_test": route_reliability,
        "report_test_unknown_confidence_distribution": unk_block,
        "cic2017_shift_calibration": cic_cal_block,
    }


# ---------------------------------------------------------------- H7: Base-Rate Precision & Host x Hour Grouping


def _bayes_precision(tpr: float, fpr: float, prevalence: float) -> float:
    num = tpr * prevalence
    den = num + fpr * (1.0 - prevalence)
    return float(num / den) if den > 0.0 else 0.0


def _host_hour_dedup_stats(ws: WindowSet, verdict: np.ndarray, window_seconds: int) -> dict[str, object]:
    esc = verdict != "normal"
    ben = ws.y == 0
    atk = ws.y != 0
    hosts = ws.meta["orig_h"].to_numpy().astype(str)
    hh = host_hour_clusters(ws.meta, window_seconds)

    raw_esc = int(esc.sum())
    raw_ben_fp = int((esc & ben).sum())
    raw_atk_tp = int((esc & atk).sum())

    uniq_esc_hh = set(hh[esc].tolist())
    uniq_ben_hh = set(hh[esc & ben].tolist())
    uniq_atk_hh = set(hh[esc & atk].tolist())
    mixed_hh = uniq_atk_hh & uniq_ben_hh
    atk_only_hh = uniq_atk_hh - uniq_ben_hh
    ben_only_hh = uniq_ben_hh - uniq_atk_hh

    # Benign false-escalation concentration by host
    fp_by_host: dict[str, int] = {}
    for h in hosts[esc & ben].tolist():
        fp_by_host[h] = fp_by_host.get(h, 0) + 1
    ranked_hosts = sorted(fp_by_host.items(), key=lambda kv: (-kv[1], kv[0]))

    def _top_k_share(k: int) -> float:
        if raw_ben_fp == 0:
            return 0.0
        return round(float(sum(c for _, c in ranked_hosts[:k]) / raw_ben_fp), 4)

    return {
        "total_windows": len(ws),
        "raw_escalated_windows": raw_esc,
        "raw_attack_escalations": raw_atk_tp,
        "raw_benign_false_escalations": raw_ben_fp,
        "dedup_host_hour_alerts_total": len(uniq_esc_hh),
        "dedup_host_hour_alerts_attack": len(uniq_atk_hh),
        "dedup_host_hour_alerts_benign_fp": len(uniq_ben_hh),
        "dedup_host_hour_attack_only": len(atk_only_hh),
        "dedup_host_hour_benign_only": len(ben_only_hh),
        "mixed_attack_and_benign_buckets": len(mixed_hh),
        "disjoint_bucket_identity_ok": bool(
            len(atk_only_hh) + len(ben_only_hh) + len(mixed_hh) == len(uniq_esc_hh)
        ),
        "total_alert_reduction_factor": round(raw_esc / max(len(uniq_esc_hh), 1), 3),
        "benign_fp_reduction_factor": round(raw_ben_fp / max(len(uniq_ben_hh), 1), 3),
        "n_distinct_benign_fp_hosts": len(ranked_hosts),
        "n_distinct_benign_hosts_total": int(len(set(hosts[ben].tolist()))),
        "benign_fp_top1_host_share": _top_k_share(1),
        "benign_fp_top3_hosts_share": _top_k_share(3),
        "benign_fp_top5_hosts_share": _top_k_share(5),
        "top_benign_fp_hosts": [{"host": h, "fp_windows": c} for h, c in ranked_hosts[:10]],
    }


def _audit_h7_base_rate(
    cfg: Config,
    scorer: Scorer,
    th: Thresholds,
    te: WindowSet,
    sb_te: ScoredBatch,
    cic_ws: WindowSet | None,
) -> dict[str, object]:
    ben_te, atk_te = (te.y == 0), (te.y != 0)
    tpr_te = float((sb_te.verdict[atk_te] != "normal").mean())
    fpr_te = float((sb_te.verdict[ben_te] != "normal").mean())
    emp_prev_te = float(atk_te.mean())

    # Read stored sealed_metrics.json + split_sizes.csv metadata (0 sealed_test model reads!) for exact weighted TPR
    sealed_fpr = 0.0365
    sealed_tpr = 0.890538
    sealed_n_known_atk = 309
    sealed_n_unk_atk = 230
    ss_path = cfg.paths.outputs / "data" / "split_sizes.csv"
    if ss_path.is_file():
        ss_df = pl.read_csv(ss_path)
        if {"group", "sealed_test"}.issubset(set(ss_df.columns)):
            kn_set = {f"attack:{f}" for f in cfg.data.known_families}
            un_set = {f"attack:{f}" for f in cfg.data.heldout_families}
            kn_cnt = int(ss_df.filter(pl.col("group").is_in(list(kn_set)))["sealed_test"].sum())
            un_cnt = int(ss_df.filter(pl.col("group").is_in(list(un_set)))["sealed_test"].sum())
            if kn_cnt > 0 and un_cnt > 0:
                sealed_n_known_atk, sealed_n_unk_atk = kn_cnt, un_cnt
    sealed_p = cfg.paths.outputs / "eval" / "sealed_metrics.json"
    if sealed_p.is_file():
        sm = json.loads(sealed_p.read_text(encoding="utf-8"))
        if isinstance(sm.get("systems"), list) and sm["systems"]:
            s0 = sm["systems"][0]
            sealed_fpr = float(s0["benign_false_escalation"]["value"])
            kn_miss_rate = float(s0["known_attack_missed"]["value"])
            unk_leak_rate = float(s0["unknown_to_normal_leakage"]["value"])
            tot_sealed_atk = sealed_n_known_atk + sealed_n_unk_atk
            sealed_tpr = 1.0 - (kn_miss_rate * sealed_n_known_atk + unk_leak_rate * sealed_n_unk_atk) / max(
                tot_sealed_atk, 1
            )

    cic_stats: dict[str, object] = {}
    tpr_cic, fpr_cic = 0.8850, 0.0252
    if cic_ws is not None and len(cic_ws) > 0:
        sb_cic = score_window_set(scorer, cic_ws, th, cfg)
        tpr_cic = float((sb_cic.verdict[cic_ws.y != 0] != "normal").mean())
        fpr_cic = float((sb_cic.verdict[cic_ws.y == 0] != "normal").mean())
        cic_stats = _host_hour_dedup_stats(cic_ws, sb_cic.verdict, cfg.data.window_seconds)

    prevalences = (emp_prev_te, 0.01, 0.001)
    precision_table = {
        "report_test_operating_point": {
            "tpr": round(tpr_te, 6),
            "fpr": round(fpr_te, 6),
            "empirical_prevalence": round(emp_prev_te, 6),
            "precision_by_prevalence": {
                f"{p * 100:.2f}pct": round(_bayes_precision(tpr_te, fpr_te, p), 6) for p in prevalences
            },
        },
        "cic2017_operating_point": {
            "tpr": round(tpr_cic, 6),
            "fpr": round(fpr_cic, 6),
            "precision_by_prevalence": {
                f"{p * 100:.2f}pct": round(_bayes_precision(tpr_cic, fpr_cic, p), 6)
                for p in (0.162, 0.01, 0.001)
            },
        },
        "sealed_v12_stored_reference": {
            "fpr": round(sealed_fpr, 6),
            "tpr": round(sealed_tpr, 6),
            "approx_tpr": round(sealed_tpr, 6),
            "known_attack_windows": int(sealed_n_known_atk),
            "unknown_attack_windows": int(sealed_n_unk_atk),
            "attack_windows_total": int(sealed_n_known_atk + sealed_n_unk_atk),
            "detected_attacks_weighted": int(round(sealed_tpr * (sealed_n_known_atk + sealed_n_unk_atk))),
            "precision_by_prevalence": {
                f"{p * 100:.2f}pct": round(_bayes_precision(sealed_tpr, sealed_fpr, p), 6)
                for p in (0.162, 0.01, 0.001)
            },
        },
    }

    # Exact clinic daily workload arithmetic (250 hosts x 8h x 12 win/h = 24,000 full; 12,000 at 50% occupancy)
    clinic_math: dict[str, dict[str, float]] = {}
    for occ_lbl, win_day in (
        ("full_occupancy_24000_win_day", 24000),
        ("half_occupancy_12000_win_day", 12000),
    ):
        clinic_math[occ_lbl] = {
            "windows_per_day": float(win_day),
            "false_escalations_day_at_report_test_fpr": round(win_day * fpr_te, 1),
            "false_escalations_day_at_cic_fpr": round(win_day * fpr_cic, 1),
            "false_escalations_day_at_sealed_fpr": round(win_day * sealed_fpr, 1),
            "triage_hours_day_at_2min_per_fp_report_test": round(win_day * fpr_te * 2.0 / 60.0, 2),
            "triage_hours_day_at_2min_per_fp_sealed": round(win_day * sealed_fpr * 2.0 / 60.0, 2),
        }

    return {
        "base_rate_precision": precision_table,
        "clinic_daily_workload_math": clinic_math,
        "report_test_host_hour_dedup": _host_hour_dedup_stats(te, sb_te.verdict, cfg.data.window_seconds),
        "cic2017_host_hour_dedup": cic_stats,
    }


# ---------------------------------------------------------------- H12: Near-Duplicate Audit (ZERO sealed_test reads!)


def _max_cosine_nn(a: np.ndarray, b: np.ndarray, batch_size: int = 512) -> tuple[np.ndarray, np.ndarray]:
    """For each row in ``a``, return ``(max_cosine_sim, argmax_idx_in_b)`` against ``b``."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros(len(a), dtype=np.float32), np.zeros(len(a), dtype=np.int64)
    na = l2_normalize(a)
    nb_t = l2_normalize(b).T
    max_s = np.empty(len(na), dtype=np.float32)
    max_i = np.empty(len(na), dtype=np.int64)
    for i in range(0, len(na), batch_size):
        sim = np.clip(na[i : i + batch_size] @ nb_t, -1.0, 1.0)
        idx = np.argmax(sim, axis=1)
        max_i[i : i + batch_size] = idx
        max_s[i : i + batch_size] = sim[np.arange(len(idx)), idx]
    return max_s, max_i


def _audit_h12_near_duplicates(
    cfg: Config,
    scorer: Scorer,
    th: Thresholds,
    tr: WindowSet,
    va: WindowSet,
    te: WindowSet,
    sb_te: ScoredBatch,
    sb_va_full: ScoredBatch | None = None,
    sb_te_full: ScoredBatch | None = None,
) -> dict[str, object]:
    """Cosine NN near-duplicate audit across all 15 non-sealed split pairs + LOFO + host-disjoint folds."""
    n_cls = len(classes(cfg))
    non_sealed_splits = ("train", "val", "report_test", "train_unused", "embargo", "excluded_ambiguous")
    ws_map: dict[str, WindowSet] = {"train": tr, "val": va, "report_test": te}
    for sp in ("train_unused", "embargo", "excluded_ambiguous"):
        try:
            w_s = load_windows(cfg, (sp,), purpose=f"h12-neardup-{sp}")
            if len(w_s) > 0:
                ws_map[sp] = w_s
        except Exception:
            continue

    # Standardize window aggregate features strictly using train mean & std (sd_floor=0.1)
    x_tr_raw = bl.window_aggregates(tr).astype(np.float64)
    mu_x = x_tr_raw.mean(axis=0)
    sd_x = np.maximum(x_tr_raw.std(axis=0), 0.1)

    feat_norm: dict[str, np.ndarray] = {}
    emb_norm: dict[str, np.ndarray] = {}
    for sp, ws in ws_map.items():
        x_s = (bl.window_aggregates(ws).astype(np.float64) - mu_x) / sd_x
        feat_norm[sp] = l2_normalize(np.clip(x_s, -10.0, 10.0).astype(np.float32))
        _, zc = scorer.conn_logits_and_embed(ws)
        if scorer.image is not None and ws.rasters is not None and ws.series is not None:
            _, zi = scorer.image_logits_and_embed(ws.rasters, ws.series)
            assert zi is not None
            emb_norm[sp] = stage1_concat_embeddings(zc, zi)
        else:
            emb_norm[sp] = l2_normalize(zc)

    # 1. All C(6, 2) = 15 non-sealed split pairs
    pair_rows: list[dict[str, object]] = []
    avail = [s for s in non_sealed_splits if s in ws_map]
    te_vs_tr_feat_sim: np.ndarray | None = None
    te_vs_tr_emb_sim: np.ndarray | None = None
    top_pairs_te_tr: list[dict[str, object]] = []

    for sp_a, sp_b in combinations(avail, 2):
        # Evaluate target split sp_b against reference split sp_a
        f_sim, f_idx = _max_cosine_nn(feat_norm[sp_b], feat_norm[sp_a])
        e_sim, e_idx = _max_cosine_nn(emb_norm[sp_b], emb_norm[sp_a])
        y_a, y_b = ws_map[sp_a].y, ws_map[sp_b].y
        opp_feat_exact = int(((f_sim >= 0.999999) & (y_b != y_a[f_idx])).sum())
        opp_feat_999 = int(((f_sim >= 0.999) & (y_b != y_a[f_idx])).sum())
        pair_rows.append(
            {
                "ref_split": sp_a,
                "query_split": sp_b,
                "n_ref": len(ws_map[sp_a]),
                "n_query": len(ws_map[sp_b]),
                "feat_ge_0_995_count": int((f_sim >= 0.995).sum()),
                "feat_ge_0_995_rate": round(float((f_sim >= 0.995).mean()), 6),
                "feat_ge_0_999_count": int((f_sim >= 0.999).sum()),
                "feat_ge_0_999_rate": round(float((f_sim >= 0.999).mean()), 6),
                "emb_ge_0_995_count": int((e_sim >= 0.995).sum()),
                "emb_ge_0_995_rate": round(float((e_sim >= 0.995).mean()), 6),
                "emb_ge_0_999_count": int((e_sim >= 0.999).sum()),
                "emb_ge_0_999_rate": round(float((e_sim >= 0.999).mean()), 6),
                "identical_feature_opposite_label_count": opp_feat_exact,
                "near_dup_999_opposite_label_count": opp_feat_999,
            }
        )
        if sp_a == "train" and sp_b == "report_test":
            te_vs_tr_feat_sim = f_sim
            te_vs_tr_emb_sim = e_sim
            top_i = np.argsort(f_sim)[::-1][:15]
            tr_wids = tr.meta["window_id"].to_list()
            te_wids = te.meta["window_id"].to_list()
            tr_grps = tr.meta["group"].to_list()
            te_grps = te.meta["group"].to_list()
            for idx_q in top_i.tolist():
                idx_r = int(f_idx[idx_q])
                top_pairs_te_tr.append(
                    {
                        "report_test_window_id": str(te_wids[idx_q]),
                        "report_test_group": str(te_grps[idx_q]),
                        "train_window_id": str(tr_wids[idx_r]),
                        "train_group": str(tr_grps[idx_r]),
                        "feature_cosine_sim": round(float(f_sim[idx_q]), 6),
                        "embedding_cosine_sim": round(float(e_sim[idx_q]), 6),
                        "same_label": bool(te.y[idx_q] == tr.y[idx_r]),
                    }
                )

    # 2. Within-split identical-feature opposite-label check (on train, val, report_test)
    within_conflicts: dict[str, int] = {}
    for sp in ("train", "val", "report_test"):
        xm = feat_norm[sp]
        ym = ws_map[sp].y
        # Compare all pairs in batches excluding diagonal
        conflicts = 0
        xm_t = xm.T
        for i in range(0, len(xm), 512):
            sim = xm[i : i + 512] @ xm_t
            for r_off in range(sim.shape[0]):
                g_i = i + r_off
                sim[r_off, g_i] = -1.0
                hits = np.flatnonzero((sim[r_off] >= 0.999999) & (ym != ym[g_i]))
                if len(hits) > 0:
                    conflicts += 1
        within_conflicts[sp] = int(conflicts)

    # 3. LOFO 5-fold near-duplicate rates (val heldout family vs train excluding heldout family)
    names = classes(cfg)
    lofo_nd: list[dict[str, object]] = []
    for fam in cfg.data.known_families:
        fam_idx = names.index(fam)
        tr_m = tr.y != fam_idx
        va_m = va.y == fam_idx
        if not va_m.any():
            continue
        fs, _ = _max_cosine_nn(feat_norm["val"][va_m], feat_norm["train"][tr_m])
        es, _ = _max_cosine_nn(emb_norm["val"][va_m], emb_norm["train"][tr_m])
        lofo_nd.append(
            {
                "heldout_family": fam,
                "n_val_family": int(va_m.sum()),
                "feat_ge_0_995_rate": round(float((fs >= 0.995).mean()), 6),
                "feat_ge_0_999_rate": round(float((fs >= 0.999).mean()), 6),
                "emb_ge_0_995_rate": round(float((es >= 0.995).mean()), 6),
                "emb_ge_0_999_rate": round(float((es >= 0.999).mean()), 6),
            }
        )

    # 4. 3-fold host-disjoint CV near-duplicate rates (eval hosts vs train hosts)
    pool = _concat_ws(tr, va)
    is_tr_p = np.concatenate([np.ones(len(tr), dtype=bool), np.zeros(len(va), dtype=bool)])
    pool_feat = np.concatenate([feat_norm["train"], feat_norm["val"]], axis=0)
    pool_emb = np.concatenate([emb_norm["train"], emb_norm["val"]], axis=0)
    h_map = _assign_host_folds(pool.meta, MULTI_HOST_FAMILIES, n_folds=3)
    h_arr = np.array([h_map[str(h)] for h in pool.meta["orig_h"].to_list()], dtype=np.int64)
    hd_nd: list[dict[str, object]] = []
    for f_i in range(3):
        ev_m = h_arr == f_i
        tr_m = is_tr_p & (~ev_m) & (pool.y != UNKNOWN)
        fs, _ = _max_cosine_nn(pool_feat[ev_m], pool_feat[tr_m])
        es, _ = _max_cosine_nn(pool_emb[ev_m], pool_emb[tr_m])
        hd_nd.append(
            {
                "fold": f_i,
                "n_eval": int(ev_m.sum()),
                "feat_ge_0_995_rate": round(float((fs >= 0.995).mean()), 6),
                "feat_ge_0_999_rate": round(float((fs >= 0.999).mean()), 6),
                "emb_ge_0_995_rate": round(float((es >= 0.995).mean()), 6),
                "emb_ge_0_999_rate": round(float((es >= 0.999).mean()), 6),
            }
        )

    # 5. report_test metrics with near-duplicates to train removed
    filtered_metrics: dict[str, dict[str, object]] = {}
    if te_vs_tr_feat_sim is not None and te_vs_tr_emb_sim is not None:
        for label, keep in (
            ("all_report_test_baseline", np.ones(len(te), dtype=bool)),
            ("remove_feat_sim_ge_0_999", te_vs_tr_feat_sim < 0.999),
            ("remove_feat_sim_ge_0_995", te_vs_tr_feat_sim < 0.995),
            ("remove_emb_sim_ge_0_999", te_vs_tr_emb_sim < 0.999),
            ("remove_emb_sim_ge_0_995", te_vs_tr_emb_sim < 0.995),
        ):
            ys = te.y[keep]
            ps, vs, fs = sb_te.probs_fused[keep], sb_te.verdict[keep], sb_te.family[keep]
            os_ = sb_te.ood_distance[keep]
            ben_k, unk_k, kn_k = (ys == 0), (ys == UNKNOWN), (ys != UNKNOWN)
            filtered_metrics[label] = {
                "windows_kept": int(keep.sum()),
                "windows_removed": int((~keep).sum()),
                "removed_share": round(float((~keep).mean()), 6),
                "known_macro_f1": round(float(known_macro_f1(ys, ps, n_cls)), 6) if kn_k.any() else None,
                "unknown_to_normal_leakage": round(float(unknown_to_normal_leakage(ys, vs)), 6)
                if unk_k.any()
                else None,
                "benign_false_escalation": round(float(benign_false_escalation(ys, vs)), 6)
                if ben_k.any()
                else None,
                "ood_auroc_heldout": round(float(ood_auroc(ys, os_)), 6)
                if (unk_k.any() and kn_k.any())
                else None,
                "cost_s1_per_1000": round(float(cost_per_1000(cfg.cost_scenarios.S1, ys, vs, fs)), 2),
            }

    # 5b. Re-score Conn-only, Raw HGB, and Calibrated HGB on the same sim<0.999 deduplicated report_test
    # PLUS per-class retained/dropped counts explaining the Macro-F1 drop across all 4 models!
    baselines_filtered: dict[str, dict[str, object]] = {}
    per_class_retention_999: dict[str, dict[str, object]] = {}
    per_class_retention_995: dict[str, dict[str, object]] = {}
    if te_vs_tr_feat_sim is not None:
        from trilens.evaluation.evaluate import _fit_hgb_bundle, _open_world_with_thresholds

        te_grps_arr = te.meta["group"].to_numpy().astype(str)
        for thresh_val, out_dict in ((0.999, per_class_retention_999), (0.995, per_class_retention_995)):
            km_t = te_vs_tr_feat_sim < thresh_val
            for grp_name in sorted(set(te_grps_arr.tolist())):
                gm = te_grps_arr == grp_name
                tot_g = int(gm.sum())
                ret_g = int((gm & km_t).sum())
                drp_g = tot_g - ret_g
                out_dict[grp_name] = {
                    "total": tot_g,
                    "retained": ret_g,
                    "dropped": drp_g,
                    "dropped_rate": round(drp_g / max(tot_g, 1), 6),
                }

        ledger_h12 = Ledger(cfg.paths.outputs / "ledger.json", cfg.ledger)
        hgb_m_h, hgb_cal_h, p_va_raw_h, p_va_cal_h = _fit_hgb_bundle(cfg, tr, va, ledger_h12, n_cls)
        x_te_h = bl.window_aggregates(te)
        p_te_raw_h = bl.proba_full(hgb_m_h, x_te_h, n_cls)
        p_te_cal_h = bl.calibrated_hgb_proba(hgb_m_h, x_te_h, n_cls, hgb_cal_h)
        d_raw_h, _, _ = _open_world_with_thresholds(cfg, p_va_raw_h, va.y, p_te_raw_h)
        d_cal_h, _, _ = _open_world_with_thresholds(cfg, p_va_cal_h, va.y, p_te_cal_h)
        sb_va_tmp = (
            sb_va_full
            if sb_va_full is not None
            else score_window_set(scorer, va, th, cfg, short_circuit_tier1=False)
        )
        sb_te_tmp = (
            sb_te_full
            if sb_te_full is not None
            else score_window_set(scorer, te, th, cfg, short_circuit_tier1=False)
        )
        d_conn_h, _, _ = _open_world_with_thresholds(cfg, sb_va_tmp.probs_conn, va.y, sb_te_tmp.probs_conn)
        keep_999 = te_vs_tr_feat_sim < 0.999
        for bname, bprobs, (bv, bf) in (
            ("TriLens (shipped)", sb_te.probs_fused, (sb_te.verdict, sb_te.family)),
            ("Conn-only", sb_te_tmp.probs_conn, (d_conn_h[0], d_conn_h[2])),
            ("Raw HGB (same-proc)", p_te_raw_h, (d_raw_h[0], d_raw_h[2])),
            ("Calibrated HGB (same-proc)", p_te_cal_h, (d_cal_h[0], d_cal_h[2])),
        ):
            sub_res: dict[str, dict[str, object]] = {}
            for skey, km in (
                ("all_report_test", np.ones(len(te), dtype=bool)),
                ("remove_feat_sim_ge_0_999", keep_999),
            ):
                ys, ps, vs, fs = te.y[km], bprobs[km], bv[km], bf[km]
                sub_res[skey] = {
                    "windows": int(km.sum()),
                    "known_macro_f1": round(float(known_macro_f1(ys, ps, n_cls)), 4),
                    "unknown_to_normal_leakage": round(float(unknown_to_normal_leakage(ys, vs)), 4),
                    "benign_false_escalation": round(float(benign_false_escalation(ys, vs)), 4),
                    "cost_s1_per_1000": round(float(cost_per_1000(cfg.cost_scenarios.S1, ys, vs, fs)), 2),
                }
            baselines_filtered[bname] = sub_res

    return stamp(
        cfg,
        tier="B_reused_dev",
        sealed_test_touched=False,
        audited_splits=avail,
        n_split_pairs=len(pair_rows),
        split_pair_near_duplicates=pair_rows,
        within_split_identical_feature_opposite_label_windows=within_conflicts,
        lofo_fold_near_duplicates=lofo_nd,
        host_disjoint_fold_near_duplicates=hd_nd,
        top_report_test_to_train_feature_pairs=top_pairs_te_tr,
        report_test_metrics_with_near_duplicates_removed=filtered_metrics,
        per_class_retention_under_feat_sim_lt_0_999=per_class_retention_999,
        per_class_retention_under_feat_sim_lt_0_995=per_class_retention_995,
        baselines_with_near_duplicates_removed=baselines_filtered,
        note=(
            "Audits all 15 pairs among the 6 non-sealed partitions (train, val, report_test, train_unused, "
            "embargo, excluded_ambiguous) plus LOFO and host-disjoint folds without touching sealed_test."
        ),
    )


# ---------------------------------------------------------------- conn_ofat Loss Justification (LA-CE+SupCon vs Inv-Freq CE)


def _audit_conn_ofat_loss(cfg: Config, tr: WindowSet, va: WindowSet) -> dict[str, object]:
    """Compare Logit-Adjusted CE + SupCon (anchor) vs Inverse-Frequency CE strictly on ``train + val``."""
    ofat_path = cfg.paths.experiments / "sweeps" / "conn_ofat.json"
    if not ofat_path.is_file():
        return {"available": False}
    doc = json.loads(ofat_path.read_text(encoding="utf-8"))
    by_name = {r["name"]: r for r in doc.get("runs", [])}
    va_clusters = host_hour_clusters(va.meta, cfg.data.window_seconds)
    known_va = va.y != UNKNOWN
    unk_va = va.y == UNKNOWN

    runs_eval: dict[str, dict[str, object]] = {}
    for run_key in (
        "anchor_adamw_1.5e-4_la1_sup01",
        "loss_inv_freq_ce",
        "loss_la0_unweighted",
        "loss_nosupcon",
        "loss_focal_g2",
    ):
        r = by_name.get(run_key)
        if not isinstance(r, dict):
            continue
        entry: dict[str, object] = {
            "logged_val_macro_f1": r.get("val_macro_f1"),
            "logged_val_selection_score": r.get("val_selection_score"),
            "selected_epoch": r.get("selected_epoch"),
        }
        # Epoch CSV stability & val_loss
        csv_p = cfg.paths.outputs / "training" / f"sweep_conn_{run_key}_epochs.csv"
        if csv_p.is_file():
            df = pl.read_csv(csv_p)
            sel_ep = int(r.get("selected_epoch", 1))
            sel_row = df.filter(pl.col("epoch") == sel_ep)
            if sel_row.height > 0:
                sr = sel_row.row(0, named=True)
                entry["selected_epoch_val_loss"] = round(float(sr["val_loss"]), 6)
                entry["selected_epoch_val_ece_adj"] = round(float(sr["val_ece_adj"]), 6)
                entry["selected_epoch_val_unknown_auroc_msp"] = round(float(sr["val_unknown_auroc_msp"]), 6)
            f1_late = df.filter(pl.col("epoch") >= 2)["val_macro_f1"].to_numpy()
            if len(f1_late) > 0:
                entry["val_f1_mean_ep2_plus"] = round(float(f1_late.mean()), 6)
                entry["val_f1_std_ep2_plus"] = round(float(f1_late.std(ddof=0)), 6)

        # Direct val calibration & Deep kNN OOD AUROC from saved sweep checkpoint (0 test reads!)
        ckpt_rel = str(r.get("checkpoint", ""))
        ckpt_p = Path(ckpt_rel) if Path(ckpt_rel).is_absolute() else (cfg.paths.checkpoints.parent / ckpt_rel)
        if ckpt_p.is_file():
            cm, cmeta = ConnTransformer.load(ckpt_p)
            _, z_tr = predict_conn(cm, tr, return_both=True)
            lg_va, z_va = predict_conn(cm, va, return_both=True)
            cal = fit_validated_calibrator(
                lg_va[known_va],
                va.y[known_va],
                clusters=va_clusters[known_va],
                log_prior=cmeta.log_prior,
                tau_la=float(cmeta.tau_la),
                class_weights=None if float(cmeta.tau_la) > 0.0 else cmeta.class_weights,
                l2_bias=cfg.calibration.l2_bias,
                cv_folds=cfg.calibration.cv_folds,
                ece_bins=cfg.calibration.ece_bins,
                max_ece_regression=cfg.calibration.max_ece_regression,
            )
            p_va = apply_calibration(lg_va, cal)
            ew_va, _ = ece_table(
                p_va[known_va].max(1),
                p_va[known_va].argmax(1) == va.y[known_va],
                cfg.evaluation.ece_bins,
                "width",
            )
            em_va, _ = ece_table(
                p_va[known_va].max(1),
                p_va[known_va].argmax(1) == va.y[known_va],
                cfg.evaluation.ece_bins,
                "mass",
            )
            knn = DeepKNN(k=int(cfg.ood.k), metric=cfg.ood.metric, space="fused").fit(l2_normalize(z_tr))
            d_va = knn.score(l2_normalize(z_va))
            knn_auc = (
                float(roc_auc_score(unk_va.astype(int), d_va))
                if (unk_va.any() and known_va.any())
                else float("nan")
            )
            entry["post_cal_val_ece_width"] = round(float(ew_va), 6)
            entry["post_cal_val_ece_mass"] = round(float(em_va), 6)
            entry["post_cal_val_nll"] = round(float(nll_score(p_va[known_va], va.y[known_va])), 6)
            entry["post_cal_val_brier"] = round(
                float(brier_score_multiclass(p_va[known_va], va.y[known_va])), 6
            )
            entry["val_deep_knn_unknown_auroc"] = round(knn_auc, 6) if np.isfinite(knn_auc) else None
        runs_eval[run_key] = entry

    return {
        "available": True,
        "seed": int(doc.get("seed", 101)),
        "scope": "train + val strictly (0 test reads)",
        "runs": runs_eval,
        "honest_explanation": (
            "On seed 101's single-seed OFAT sweep, Inverse-Frequency CE (inv_freq_ce) reached higher val Macro-F1 "
            "(0.9898 vs 0.9745), higher val selection score (0.9849 vs 0.9722), lower post-calibration val ECE "
            "(0.0011 vs 0.0028) and NLL (0.0099 vs 0.0122), and higher validation Deep kNN unknown AUROC "
            "(0.9848 vs 0.9732). Logit-Adjusted CE (tau_la=1.0) + SupCon (0.1) was retained as the pre-selected "
            "release anchor because (1) it was chosen upfront for exact analytical prior recovery "
            "(z_adj = z + tau_la * log(pi)) after 59.4x inverse-frequency weights broke naive temperature scaling "
            "in v0.2.0rc1, (2) on a single seed the 0.015 Macro-F1 difference lies well within the 5-seed SD "
            "(0.053), and (3) dropping SupCon (loss_nosupcon) drops val Macro-F1 (0.9745 -> 0.9413) and collapses "
            "validation Deep kNN unknown AUROC (0.9732 -> 0.8508). Raw validation losses across weighted vs "
            "logit-adjusted objectives are on different scales and are not directly compared. Because inv_freq_ce "
            "(with exact -log(w) prior recovery) was only swept on seed 101, it remains a genuine candidate for "
            "future 5-seed comparison."
        ),
    }


def _audit_sparse_discount_ablation(
    cfg: Config,
    scorer: Scorer,
    th: Thresholds,
    va: WindowSet,
    te: WindowSet,
    sb_va: ScoredBatch,
    sb_te: ScoredBatch,
    *,
    sb_va_shipped: ScoredBatch | None = None,
    sb_te_shipped: ScoredBatch | None = None,
) -> dict[str, object]:
    """Programmatic ablation of sparse-window (<3 events) Deep kNN image imputation on ``val`` and ``report_test``.

    Evaluates:
    1. ``sparse_discount_off`` vs ``sparse_discount_on`` at shipped ``lambda_ood`` (consistent ``tier1_filtered``).
    2. ``sparse_discount_off_val_retuned_2pct``: ``lambda_ood`` re-tuned strictly on ``val`` under ``<= 2%`` val FPR.
    3. ``two_stratum_ood_val_tuned_2pct``: separate ``(<3 events, >=3 events)`` OOD thresholds jointly tuned
       strictly on ``val`` under ``<= 2%`` val FPR (zero test peeking!).
    """
    from trilens.evaluation.matched_budget import _decide_compat
    from trilens.models.ood import stage1_concat_embeddings
    from trilens.models.train import predict_image

    if scorer.knn is None or scorer.image is None:
        return {"available": False}
    names = classes(cfg)
    req_argmax = bool(getattr(cfg.triage, "require_normal_argmax", True))
    tau_tx_hi = float(getattr(th, "tau_text_high", OFF))
    tau_tx_sp = str(getattr(th, "tau_text_high_space", cfg.triage.tau_text_high_space))
    val_cap = float(cfg.pipeline.benign_false_escalation_budget)

    # Extract undiscounted (512-d) and discounted (shipped) OOD distances + consistent tier1_filtered masks
    split_data: dict[str, dict[str, object]] = {}
    for split_name, ws, sb, sb_ship in (
        ("val", va, sb_va, sb_va_shipped),
        ("report_test", te, sb_te, sb_te_shipped),
    ):
        _, z_c = predict_conn(scorer.conn, ws, return_both=True)
        assert ws.rasters is not None and ws.series is not None
        _, z_i = predict_image(scorer.image, ws.rasters, ws.series, return_both=True)
        cat_z = l2_normalize(stage1_concat_embeddings(z_c, z_i))
        n_ev = ws.meta["n_events"].to_numpy()
        d_off = scorer.knn.score(cat_z, n_events=None).astype(np.float64)
        d_on = scorer.knn.score(cat_z, n_events=n_ev).astype(np.float64)
        # On sparse (<3) windows, d_on == 0.5 * d_conn, so 2.0 * d_on recovers exact undiscounted Conn-only distance!
        d_conn_sparse_hybrid = np.where(n_ev < 3, 2.0 * d_on, d_off).astype(np.float64)
        t1_f = sb_ship.tier1_filtered if sb_ship is not None else sb.tier1_filtered
        split_data[split_name] = {
            "ws": ws,
            "sb": sb,
            "n_ev": n_ev,
            "d_off": d_off,
            "d_on": d_on,
            "d_conn_hybrid": d_conn_sparse_hybrid,
            "t1_filtered": t1_f,
        }

    def _run_with_ood(
        sp_d: dict[str, object],
        d_arr: np.ndarray,
        lam_val: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        sb_s: ScoredBatch = sp_d["sb"]  # type: ignore[assignment]
        t1_f: np.ndarray | None = sp_d["t1_filtered"]  # type: ignore[assignment]
        return _decide_compat(
            sb_s.probs_fused,
            sb_s.q_text,
            sb_s.rules,
            float(th.theta),
            float(th.tau_m),
            ood_distance=d_arr,
            lambda_ood=float(lam_val),
            d_traffic=sb_s.d_traffic,
            delta_traffic=float(th.delta_traffic),
            d_text=sb_s.d_text,
            delta_text=float(th.delta_text),
            q_text_adj=sb_s.q_text_adj,
            q_traffic=sb_s.q_traffic,
            tau_text_high=tau_tx_hi,
            tau_text_high_space=tau_tx_sp,
            require_normal_argmax=req_argmax,
            tier1_filtered=t1_f,
            class_names=names,
        )

    def _summarize(
        sp_d: dict[str, object], d_arr: np.ndarray, lam_eff: float | np.ndarray, v: np.ndarray, f: np.ndarray
    ) -> dict[str, object]:
        ws_s: WindowSet = sp_d["ws"]  # type: ignore[assignment]
        n_ev: np.ndarray = sp_d["n_ev"]  # type: ignore[assignment]
        ben = ws_s.y == 0
        unk = ws_s.y == UNKNOWN
        sparse_unk = unk & (n_ev <= 2)
        if isinstance(lam_eff, np.ndarray):
            ood_flag = d_arr >= lam_eff
        else:
            ood_flag = d_arr >= float(lam_eff)
        return {
            "benign_ood_only_fpr": round(float(ood_flag[ben].mean()), 6) if ben.any() else 0.0,
            "benign_total_fpr": round(float((v[ben] != "normal").mean()), 6) if ben.any() else 0.0,
            "benign_escalations": int((v[ben] != "normal").sum()),
            "benign_windows": int(ben.sum()),
            "unknown_to_normal_leakage": round(float((v[unk] == "normal").mean()), 6) if unk.any() else 0.0,
            "sparse_unknown_windows": int(sparse_unk.sum()),
            "sparse_unknown_missed": int((v[sparse_unk] == "normal").sum()) if sparse_unk.any() else 0,
            "cost_s1_per_1000": round(float(cost_per_1000(cfg.cost_scenarios.S1, ws_s.y, v, f)), 2),
        }

    # 1. Re-tune single lambda_ood on val with sparse_discount=OFF under <= 2% val FPR
    va_d = split_data["val"]
    va_y = va.y
    va_ben = va_y == 0
    va_nev: np.ndarray = va_d["n_ev"]  # type: ignore[assignment]
    va_doff: np.ndarray = va_d["d_off"]  # type: ignore[assignment]
    cand_lams_off = sorted(
        {
            float(th.lambda_ood),
            float(np.nextafter(float(va_doff[va_ben].max()), float("inf"))) if va_ben.any() else 1.0,
            *(
                float(np.quantile(va_doff[va_ben], 1.0 - q))
                for q in (0.002, 0.004, 0.006, 0.008, 0.010, 0.012, 0.015, 0.018, 0.020, 0.025)
            ),
        }
    )
    if va_ben.any():
        # Include top-45 benign order statistics for exact threshold resolution
        top_b = np.sort(va_doff[va_ben])[::-1][:45]
        cand_lams_off = sorted(
            {*cand_lams_off, *(float(np.nextafter(float(x), float("inf"))) for x in top_b)}
        )

    best_retuned: tuple[float, float, float] | None = None
    for lam_c in cand_lams_off:
        vv, _, ff = _run_with_ood(va_d, va_doff, lam_c)
        fpr_v = float((vv[va_ben] != "normal").mean()) if va_ben.any() else 0.0
        if fpr_v <= val_cap + 1e-12:
            c_v = float(cost_per_1000(cfg.cost_scenarios.S1, va_y, vv, ff))
            cand = (c_v, fpr_v, lam_c)
            if best_retuned is None or cand[:2] < best_retuned[:2]:
                best_retuned = cand
    lam_off_retuned = (
        float(best_retuned[2])
        if best_retuned is not None
        else float(np.nextafter(float(va_doff[va_ben].max()), float("inf")))
    )

    # 2. Tune 2-stratum (<3 events vs >=3 events) OOD thresholds strictly on val under <= 2% val FPR
    # Uses undiscounted 512-d d_off on >=3 events and undiscounted 256-d d_conn (== 2*d_on) on <3 events
    va_dhyb: np.ndarray = va_d["d_conn_hybrid"]  # type: ignore[assignment]
    va_sp = va_nev < 3
    va_dn = ~va_sp
    sp_ben = va_dhyb[va_ben & va_sp]
    dn_ben = va_dhyb[va_ben & va_dn]
    q_sp_grid = (0.002, 0.005, 0.010, 0.015, 0.020, 0.030, 0.050, 0.080)
    q_dn_grid = (0.002, 0.004, 0.006, 0.008, 0.010, 0.012, 0.015, 0.018, 0.020)
    lam_sp_cands = sorted(
        {
            float(th.lambda_ood),
            float(np.nextafter(float(sp_ben.max()), float("inf"))) if len(sp_ben) else 1.0,
            *(float(np.quantile(sp_ben, 1.0 - q)) for q in q_sp_grid if len(sp_ben)),
        }
    )
    lam_dn_cands = sorted(
        {
            float(th.lambda_ood),
            float(np.nextafter(float(dn_ben.max()), float("inf"))) if len(dn_ben) else 1.0,
            *(float(np.quantile(dn_ben, 1.0 - q)) for q in q_dn_grid if len(dn_ben)),
        }
    )
    best_2s: tuple[float, float, float, float] | None = None
    for lsp in lam_sp_cands:
        for ldn in lam_dn_cands:
            # Rescale sparse distances to compare cleanly against a single threshold 1.0 via ratio d / lambda_stratum
            ratio_va = np.where(va_sp, va_dhyb / max(lsp, 1e-9), va_dhyb / max(ldn, 1e-9))
            vv, _, ff = _run_with_ood(va_d, ratio_va, 1.0)
            fpr_v = float((vv[va_ben] != "normal").mean()) if va_ben.any() else 0.0
            if fpr_v <= val_cap + 1e-12:
                c_v = float(cost_per_1000(cfg.cost_scenarios.S1, va_y, vv, ff))
                cand_2s = (c_v, fpr_v, lsp, ldn)
                if best_2s is None or cand_2s[:2] < best_2s[:2]:
                    best_2s = cand_2s
    lam_sp_sel = float(best_2s[2]) if best_2s is not None else float(th.lambda_ood) * 2.0
    lam_dn_sel = float(best_2s[3]) if best_2s is not None else float(th.lambda_ood)

    results: dict[str, dict[str, object]] = {}
    for split_name in ("val", "report_test"):
        sp_d = split_data[split_name]
        d_off_s: np.ndarray = sp_d["d_off"]  # type: ignore[assignment]
        d_on_s: np.ndarray = sp_d["d_on"]  # type: ignore[assignment]
        d_hyb_s: np.ndarray = sp_d["d_conn_hybrid"]  # type: ignore[assignment]
        nev_s: np.ndarray = sp_d["n_ev"]  # type: ignore[assignment]
        sp_out: dict[str, object] = {}

        # A. Fixed shipped lambda_ood (discount OFF vs ON) with consistent tier1_filtered
        for mode_key, d_arr in (("sparse_discount_off", d_off_s), ("sparse_discount_on", d_on_s)):
            v, _, f = _run_with_ood(sp_d, d_arr, float(th.lambda_ood))
            sp_out[mode_key] = _summarize(sp_d, d_arr, float(th.lambda_ood), v, f)

        # B. Discount OFF re-tuned strictly on val under <= 2% val FPR
        v_rt, _, f_rt = _run_with_ood(sp_d, d_off_s, lam_off_retuned)
        sp_out["sparse_discount_off_val_retuned_2pct"] = {
            "lambda_ood_retuned": round(lam_off_retuned, 6),
            **_summarize(sp_d, d_off_s, lam_off_retuned, v_rt, f_rt),
        }

        # C. Two-stratum (<3 events 256-d Conn kNN vs >=3 events 512-d Stage-1 kNN) tuned strictly on val <= 2% FPR
        lam_vec = np.where(nev_s < 3, lam_sp_sel, lam_dn_sel)
        ratio_s = d_hyb_s / np.maximum(lam_vec, 1e-9)
        v_2s, _, f_2s = _run_with_ood(sp_d, ratio_s, 1.0)
        sp_out["two_stratum_ood_val_tuned_2pct"] = {
            "lambda_sparse_lt3_conn256": round(lam_sp_sel, 6),
            "lambda_dense_ge3_stage1_512": round(lam_dn_sel, 6),
            **_summarize(sp_d, d_hyb_s, lam_vec, v_2s, f_2s),
        }
        results[split_name] = sp_out

    return {
        "available": True,
        "min_image_events": 3,
        "tier1_filtered_consistent": True,
        "lambda_ood_shipped": float(th.lambda_ood),
        "lambda_ood": float(th.lambda_ood),
        "lambda_ood_off_val_retuned_2pct": round(lam_off_retuned, 6),
        "two_stratum_thresholds_val_2pct": {
            "lambda_sparse_lt3_conn256": round(lam_sp_sel, 6),
            "lambda_dense_ge3_stage1_512": round(lam_dn_sel, 6),
        },
        "splits": results,
    }


def _audit_clinic_prevalence_sensitivity(
    cfg: Config,
    scorer: Scorer,
    th: Thresholds,
    tr: WindowSet,
    va: WindowSet,
    te: WindowSet,
    sb_te: ScoredBatch,
    sb_va: ScoredBatch,
    sb_te_full: ScoredBatch,
    ledger: Ledger,
) -> dict[str, object]:
    """Model prevalence-adjusted S1 cost (with host-clustered 95% CIs) & clinic staffing across prevalences 0.1%..16.2%."""
    import csv as _csv

    from trilens.evaluation.bootstrap import paired_difference
    from trilens.evaluation.evaluate import _fit_hgb_bundle, _open_world_with_thresholds

    n_cls = len(classes(cfg))
    names = classes(cfg)
    hgb_m_p, hgb_cal_p, p_va_raw, p_va_cal = _fit_hgb_bundle(cfg, tr, va, ledger, n_cls)
    x_te_p = bl.window_aggregates(te)
    p_te_raw = bl.proba_full(hgb_m_p, x_te_p, n_cls)
    p_te_cal = bl.calibrated_hgb_proba(hgb_m_p, x_te_p, n_cls, hgb_cal_p)
    d_raw, _, _ = _open_world_with_thresholds(cfg, p_va_raw, va.y, p_te_raw)
    d_cal, _, _ = _open_world_with_thresholds(cfg, p_va_cal, va.y, p_te_cal)
    d_conn, _, _ = _open_world_with_thresholds(cfg, sb_va.probs_conn, va.y, sb_te_full.probs_conn)

    # Also build matched-cap (1.5% and 2.0%) val-tuned policies per Workbook Rank 5
    _, zc_tr = predict_conn(scorer.conn, tr, return_both=True)
    _, zc_va = predict_conn(scorer.conn, va, return_both=True)
    _, zc_te = predict_conn(scorer.conn, te, return_both=True)
    knn_conn = DeepKNN(k=int(cfg.ood.k), metric=cfg.ood.metric, space="fused").fit(
        l2_normalize(zc_tr[tr.y != UNKNOWN])
    )
    ood_c_va = knn_conn.score(l2_normalize(zc_va))
    ood_c_te = knn_conn.score(l2_normalize(zc_te))
    req_argmax = bool(getattr(cfg.triage, "require_normal_argmax", True))
    tau_tx_hi = float(getattr(th, "tau_text_high", OFF))
    tau_tx_sp = str(getattr(th, "tau_text_high_space", cfg.triage.tau_text_high_space))
    nv_te_q = np.full(len(te), np.nan, dtype=np.float64)
    nv_te_r: list[list[str]] = [[] for _ in range(len(te))]

    matched_cap_policies: list[tuple[str, np.ndarray, np.ndarray]] = []
    for cap in (0.015, 0.020):
        clbl = f"{cap * 100:.1f}%"
        t_f = _tune_on_val_for_cap(
            y_val=va.y,
            probs_val=sb_va.probs_fused,
            scenario=cfg.cost_scenarios.S1,
            cap=cap,
            ood_val=sb_va.ood_distance,
            q_text_val=sb_va.q_text,
            rules_val=sb_va.rules,
            d_traffic_val=sb_va.d_traffic,
            delta_traffic=float(th.delta_traffic),
            d_text_val=sb_va.d_text,
            delta_text=float(th.delta_text),
            q_text_adj_val=sb_va.q_text_adj,
            q_traffic_val=sb_va.q_traffic,
            tau_text_high=tau_tx_hi,
            tau_text_high_space=tau_tx_sp,
            require_normal_argmax=req_argmax,
            class_names=names,
        )
        ud = bool(t_f["used_disagreement"])
        vf, _, ff = _decide_compat(
            sb_te_full.probs_fused,
            sb_te_full.q_text if ud else nv_te_q,
            sb_te_full.rules,
            float(t_f["theta"]),
            float(t_f["tau_m"]),
            ood_distance=sb_te_full.ood_distance if np.isfinite(float(t_f["lambda_ood"])) else None,
            lambda_ood=float(t_f["lambda_ood"]),
            d_traffic=sb_te_full.d_traffic if ud else None,
            delta_traffic=float(th.delta_traffic) if ud else OFF,
            d_text=sb_te_full.d_text if ud else None,
            delta_text=float(th.delta_text) if ud else OFF,
            q_text_adj=sb_te_full.q_text_adj if ud else None,
            q_traffic=sb_te_full.q_traffic if ud else None,
            tau_text_high=tau_tx_hi if ud else OFF,
            tau_text_high_space=tau_tx_sp,
            require_normal_argmax=req_argmax,
            class_names=names,
        )
        matched_cap_policies.append((f"Full TriLens (val-cap {clbl})", vf, ff))

        t_c = _tune_on_val_for_cap(
            y_val=va.y,
            probs_val=sb_va.probs_conn,
            scenario=cfg.cost_scenarios.S1,
            cap=cap,
            ood_val=ood_c_va,
            rules_val=sb_va.rules,
            require_normal_argmax=req_argmax,
            class_names=names,
        )
        vc, _, fc = _decide_compat(
            sb_te_full.probs_conn,
            nv_te_q,
            sb_te_full.rules,
            float(t_c["theta"]),
            float(t_c["tau_m"]),
            ood_distance=ood_c_te if np.isfinite(float(t_c["lambda_ood"])) else None,
            lambda_ood=float(t_c["lambda_ood"]),
            require_normal_argmax=req_argmax,
            class_names=names,
        )
        matched_cap_policies.append((f"Connection-only + kNN (val-cap {clbl})", vc, fc))

        t_ch = _tune_on_val_for_cap(
            y_val=va.y,
            probs_val=p_va_cal,
            scenario=cfg.cost_scenarios.S1,
            cap=cap,
            require_normal_argmax=req_argmax,
            class_names=names,
        )
        vch, _, fch = _decide_compat(
            p_te_cal,
            nv_te_q,
            nv_te_r,
            float(t_ch["theta"]),
            float(t_ch["tau_m"]),
            require_normal_argmax=req_argmax,
            class_names=names,
        )
        matched_cap_policies.append((f"Calibrated HGB (val-cap {clbl})", vch, fch))

    n_te = len(te)
    v_all_anom = np.full(n_te, "anomalous", dtype=object)
    f_none = np.full(n_te, NO_FAMILY, dtype=np.int64)
    v_all_norm = np.full(n_te, "normal", dtype=object)

    policies = [
        ("Full TriLens", sb_te.verdict, sb_te.family),
        ("Connection-only", d_conn[0], d_conn[2]),
        ("Raw HGB (same-proc)", d_raw[0], d_raw[2]),
        ("Calibrated HGB (same-proc)", d_cal[0], d_cal[2]),
        ("Flag-Everything", v_all_anom, f_none),
        ("Flag-Nothing", v_all_norm, f_none),
        *matched_cap_policies,
    ]
    ben = te.y == 0
    atk = te.y != 0
    hist_prev = float(atk.mean())
    prevalences = [0.001, 0.0015, 0.01, 0.05, round(hist_prev, 6)]
    windows_per_shift = 12_000
    minutes_per_review = 2.0
    available_minutes = 60.0
    fpr_cap = 0.02
    host_clusters = te.meta["orig_h"].to_numpy().astype(str)
    n_boot = int(cfg.evaluation.bootstrap_resamples)
    ci_lvl = float(cfg.evaluation.ci_level)

    def _s1_prev_fn(per_s1: np.ndarray, prev: float):  # noqa: ANN202
        def _fn(idx: np.ndarray) -> float:
            b_m = ben[idx]
            a_m = atk[idx]
            if not b_m.any() or not a_m.any():
                return float("nan")
            return float(1000.0 * ((1.0 - prev) * per_s1[idx][b_m].mean() + prev * per_s1[idx][a_m].mean()))

        return _fn

    def _fpr_fn(v_arr: np.ndarray):  # noqa: ANN202
        def _fn(idx: np.ndarray) -> float:
            b_m = ben[idx]
            return float((v_arr[idx][b_m] != "normal").mean()) if b_m.any() else float("nan")

        return _fn

    policy_rates: list[dict[str, object]] = []
    grid_rows: list[dict[str, object]] = []
    per_s1_map: dict[str, np.ndarray] = {}
    for pname, v_arr, f_arr in policies:
        per_s1 = window_costs_v2(cfg.cost_scenarios.S1, te.y, v_arr, f_arr)
        per_s1_map[pname] = per_s1
        cost_ben = float(per_s1[ben].mean())
        cost_atk = float(per_s1[atk].mean())
        ben_fpr = float((v_arr[ben] != "normal").mean())
        atk_esc = float((v_arr[atk] != "normal").mean())
        _, fpr_lo, fpr_hi = cluster_bootstrap(_fpr_fn(v_arr), host_clusters, n_boot, cfg.seed, ci_lvl)
        policy_rates.append(
            {
                "policy": pname,
                "cost_per_benign": round(cost_ben, 6),
                "cost_per_attack": round(cost_atk, 6),
                "dev_benign_fpr": round(ben_fpr, 6),
                "dev_benign_fpr_ci_low": round(float(fpr_lo) if np.isfinite(fpr_lo) else ben_fpr, 6),
                "dev_benign_fpr_ci_high": round(float(fpr_hi) if np.isfinite(fpr_hi) else ben_fpr, 6),
                "dev_attack_escalation_rate": round(atk_esc, 6),
                "within_2pct_fpr_cap": bool(ben_fpr <= fpr_cap + 1e-12),
            }
        )
        for prev in prevalences:
            exp_s1_1k = 1000.0 * ((1.0 - prev) * cost_ben + prev * cost_atk)
            _, s1_lo, s1_hi = cluster_bootstrap(
                _s1_prev_fn(per_s1, prev), host_clusters, n_boot, cfg.seed, ci_lvl
            )
            ben_rev = windows_per_shift * (1.0 - prev) * ben_fpr
            atk_rev = windows_per_shift * prev * atk_esc
            tot_rev = ben_rev + atk_rev
            mins_needed = tot_rev * minutes_per_review
            grid_rows.append(
                {
                    "policy": pname,
                    "prevalence": prev,
                    "expected_s1_per_1000": round(exp_s1_1k, 2),
                    "expected_s1_ci_low": round(float(s1_lo) if np.isfinite(s1_lo) else exp_s1_1k, 2),
                    "expected_s1_ci_high": round(float(s1_hi) if np.isfinite(s1_hi) else exp_s1_1k, 2),
                    "dev_benign_fpr": round(ben_fpr, 4),
                    "benign_fpr_ci_low": round(float(fpr_lo) if np.isfinite(fpr_lo) else ben_fpr, 4),
                    "benign_fpr_ci_high": round(float(fpr_hi) if np.isfinite(fpr_hi) else ben_fpr, 4),
                    "within_2pct_fpr_cap": bool(ben_fpr <= fpr_cap + 1e-12),
                    "benign_reviews_per_shift": round(ben_rev, 1),
                    "all_reviews_per_shift": round(tot_rev, 1),
                    "analyst_minutes_needed": round(mins_needed, 1),
                    "overflow_reviews_at_60min": round(
                        max(0.0, tot_rev - (available_minutes / minutes_per_review)), 1
                    ),
                }
            )

    # Paired host-clustered 95% CIs on S1(p) across prevalences (Full TriLens vs Cal-HGB & Conn-only)
    paired_by_prevalence: list[dict[str, object]] = []
    for prev in prevalences:
        d_ch, lo_ch, hi_ch = paired_difference(
            _s1_prev_fn(per_s1_map["Full TriLens"], prev),
            _s1_prev_fn(per_s1_map["Calibrated HGB (same-proc)"], prev),
            host_clusters,
            n_boot,
            cfg.seed,
            ci_lvl,
        )
        d_co, lo_co, hi_co = paired_difference(
            _s1_prev_fn(per_s1_map["Full TriLens"], prev),
            _s1_prev_fn(per_s1_map["Connection-only"], prev),
            host_clusters,
            n_boot,
            cfg.seed,
            ci_lvl,
        )
        paired_by_prevalence.append(
            {
                "prevalence": prev,
                "trilens_minus_cal_hgb_s1": {
                    "diff": round(float(d_ch), 2),
                    "ci_low": round(float(lo_ch), 2),
                    "ci_high": round(float(hi_ch), 2),
                },
                "trilens_minus_conn_only_s1": {
                    "diff": round(float(d_co), 2),
                    "ci_low": round(float(lo_co), 2),
                    "ci_high": round(float(hi_co), 2),
                },
            }
        )

    csv_path = cfg.paths.outputs / "eval" / "clinic_prevalence_sensitivity.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        w = _csv.DictWriter(
            fh,
            fieldnames=[
                "policy",
                "prevalence",
                "expected_s1_per_1000",
                "expected_s1_ci_low",
                "expected_s1_ci_high",
                "dev_benign_fpr",
                "benign_fpr_ci_low",
                "benign_fpr_ci_high",
                "within_2pct_fpr_cap",
                "benign_reviews_per_shift",
                "all_reviews_per_shift",
                "analyst_minutes_needed",
                "overflow_reviews_at_60min",
            ],
            lineterminator="\n",
        )
        w.writeheader()
        for r in grid_rows:
            w.writerow(r)

    # Exact staffing ceiling algebra (PDF Finding 7): 12,000 windows/shift, 2 min/review, K=30 (60 min) & K=15 (30 min)
    tri_rate_row = next(r for r in policy_rates if r["policy"] == "Full TriLens")
    tri_tpr = float(tri_rate_row["dev_attack_escalation_rate"])
    tri_fpr = float(tri_rate_row["dev_benign_fpr"])
    slots_30 = available_minutes / minutes_per_review  # 30.0 slots
    slots_15 = 30.0 / minutes_per_review  # 15.0 slots
    p_low = 0.001
    true_ref_at_0_1pct = windows_per_shift * p_low * tri_tpr
    max_ben_fpr_30_at_0_1pct = max(0.0, slots_30 - true_ref_at_0_1pct) / (windows_per_shift * (1.0 - p_low))
    max_ben_fpr_15_at_0_1pct = max(0.0, slots_15 - true_ref_at_0_1pct) / (windows_per_shift * (1.0 - p_low))
    sat_prev_30 = slots_30 / (windows_per_shift * tri_tpr) if tri_tpr > 0.0 else None
    sat_prev_15 = slots_15 / (windows_per_shift * tri_tpr) if tri_tpr > 0.0 else None

    ci_cross_count = 0
    ci_total_count = 0
    for row_p in paired_by_prevalence:
        for k_pair in ("trilens_minus_cal_hgb_s1", "trilens_minus_conn_only_s1"):
            iv_p = row_p[k_pair]
            ci_total_count += 1
            if float(iv_p["ci_low"]) <= 0.0 <= float(iv_p["ci_high"]):  # type: ignore[index]
                ci_cross_count += 1

    staffing_ceiling_algebra = {
        "windows_per_shift": windows_per_shift,
        "minutes_per_review": minutes_per_review,
        "slots_60min_shift": int(slots_30),
        "slots_30min_shift": int(slots_15),
        "trilens_dev_tpr_used": round(tri_tpr, 6),
        "trilens_dev_benign_fpr": round(tri_fpr, 6),
        "at_0_1pct_prevalence_60min_30_slots": {
            "prevalence": p_low,
            "true_attack_referrals_per_shift": round(true_ref_at_0_1pct, 3),
            "remaining_benign_slots": round(max(0.0, slots_30 - true_ref_at_0_1pct), 3),
            "max_benign_fpr_to_stay_within_30_slots": round(max_ben_fpr_30_at_0_1pct, 6),
            "max_benign_fpr_pct": round(max_ben_fpr_30_at_0_1pct * 100.0, 4),
            "fpr_reduction_factor_needed_vs_dev": round(tri_fpr / max(max_ben_fpr_30_at_0_1pct, 1e-12), 2),
        },
        "at_0_1pct_prevalence_30min_15_slots": {
            "prevalence": p_low,
            "true_attack_referrals_per_shift": round(true_ref_at_0_1pct, 3),
            "remaining_benign_slots": round(max(0.0, slots_15 - true_ref_at_0_1pct), 3),
            "max_benign_fpr_to_stay_within_15_slots": round(max_ben_fpr_15_at_0_1pct, 6),
            "max_benign_fpr_pct": round(max_ben_fpr_15_at_0_1pct * 100.0, 4),
        },
        "true_referral_only_saturation_prevalence_30_slots": round(sat_prev_30, 6)
        if sat_prev_30 is not None
        else None,
        "true_referral_only_saturation_prevalence_30_slots_pct": round(sat_prev_30 * 100.0, 4)
        if sat_prev_30 is not None
        else None,
        "true_referral_only_saturation_prevalence_15_slots": round(sat_prev_15, 6)
        if sat_prev_15 is not None
        else None,
        "true_referral_only_saturation_prevalence_15_slots_pct": round(sat_prev_15 * 100.0, 4)
        if sat_prev_15 is not None
        else None,
        "paired_prevalence_cis_crossing_zero_count": ci_cross_count,
        "paired_prevalence_cis_total_count": ci_total_count,
        "all_paired_prevalence_cis_cross_zero": bool(ci_cross_count == ci_total_count and ci_total_count > 0),
        "note": (
            f"At W={windows_per_shift:,} windows/shift and TPR={tri_tpr:.4f}, staying within 30 ungrouped slots "
            f"(60 min) at 0.1% prevalence requires benign FPR <= {max_ben_fpr_30_at_0_1pct * 100:.3f}%, and at "
            f"prevalence >= {(sat_prev_30 or 0.0) * 100:.3f}% true attack referrals alone saturate all 30 slots "
            f"even at 0% benign FPR (motivating episode grouping and reserved-lane chronological triage). "
            f"{ci_cross_count}/{ci_total_count} paired host-clustered S1(p) 95% CIs across prevalences cross zero."
        ),
    }

    return {
        "assumptions": {
            "windows_per_shift": windows_per_shift,
            "minutes_per_review": minutes_per_review,
            "available_minutes_per_shift": available_minutes,
            "benign_fpr_cap": fpr_cap,
            "historical_dev_prevalence": round(hist_prev, 6),
            "ci_clustering": "host (orig_h)",
            "bootstrap_resamples": n_boot,
            "note": (
                "Sensitivity analysis holding conditional error rates and within-attack mix fixed from "
                "report_test (n=2,895), with host-clustered 95% CIs on S1(p) and matched-cap (1.5%/2.0%) "
                "policies alongside shipped policies; does not price delay or host-hour grouping."
            ),
        },
        "staffing_ceiling_algebra": staffing_ceiling_algebra,
        "policy_conditional_rates": policy_rates,
        "prevalence_grid": grid_rows,
        "paired_differences_by_prevalence": paired_by_prevalence,
        "csv_path": csv_path.as_posix(),
    }


def run_forensic_audits(
    cfg: Config,
    *,
    scorer: Scorer | None = None,
    th: Thresholds | None = None,
    tr: WindowSet | None = None,
    va: WindowSet | None = None,
    te: WindowSet | None = None,
    cic_ws: WindowSet | None = None,
    ledger: Ledger | None = None,
    run_workbook: bool = True,
) -> tuple[dict[str, object], dict[str, object], dict[str, object]]:
    """Run H1, H4, H5, H6, H7, H12, sparse-discount ablation, clinic prevalence, conn_ofat, and Workbook Exps."""
    scorer_obj = scorer or Scorer(cfg)
    th_obj = th or load_thresholds(cfg.pipeline.thresholds_file)
    led = ledger or Ledger(cfg.paths.outputs / "ledger.json", cfg.ledger)
    tr_ws = tr or load_windows(cfg, ("train",), purpose="forensic-audits-train")
    va_ws = va or load_windows(cfg, ("val",), purpose="forensic-audits-val")
    te_ws = te or load_windows(cfg, ("report_test",), purpose="forensic-audits-report-test")
    cic_w = cic_ws if cic_ws is not None else _load_cic_window_set(cfg, floor_1s=False)
    n_cls = len(classes(cfg))

    sb_va_shipped = score_window_set(scorer_obj, va_ws, th_obj, cfg, short_circuit_tier1=True)
    sb_va_full = score_window_set(scorer_obj, va_ws, th_obj, cfg, short_circuit_tier1=False)
    sb_te_shipped = score_window_set(scorer_obj, te_ws, th_obj, cfg, short_circuit_tier1=True)
    sb_te_full = score_window_set(scorer_obj, te_ws, th_obj, cfg, short_circuit_tier1=False)

    h1 = _audit_h1_hosts(cfg, tr_ws, te_ws, sb_te_shipped, n_cls)
    h4 = _audit_h4_text(cfg, scorer_obj, th_obj, tr_ws, va_ws, te_ws, sb_te_shipped)
    h5 = _audit_h5_thresholds(cfg, va_ws, te_ws, sb_va_full, sb_te_shipped, th_obj)
    h6 = _audit_h6_calibration(
        cfg, scorer_obj, th_obj, tr_ws, va_ws, te_ws, sb_te_full, cic_w, led, sb_te_shipped=sb_te_shipped
    )
    h7 = _audit_h7_base_rate(cfg, scorer_obj, th_obj, te_ws, sb_te_shipped, cic_w)
    h12 = _audit_h12_near_duplicates(
        cfg, scorer_obj, th_obj, tr_ws, va_ws, te_ws, sb_te_shipped, sb_va_full, sb_te_full
    )
    conn_ofat_loss = _audit_conn_ofat_loss(cfg, tr_ws, va_ws)
    sparse_ablation = _audit_sparse_discount_ablation(
        cfg,
        scorer_obj,
        th_obj,
        va_ws,
        te_ws,
        sb_va_full,
        sb_te_full,
        sb_va_shipped=sb_va_shipped,
        sb_te_shipped=sb_te_shipped,
    )
    clinic_prev = _audit_clinic_prevalence_sensitivity(
        cfg, scorer_obj, th_obj, tr_ws, va_ws, te_ws, sb_te_shipped, sb_va_full, sb_te_full, led
    )

    # Paired known-attack final-action family attribution (Shipped TriLens vs Conn-only on 230 known attacks)
    names = classes(cfg)
    dec_conn_eval = _open_world(cfg, sb_va_full.probs_conn, va_ws.y, sb_te_full.probs_conn)
    paired_ka_attr = paired_known_attack_attribution(
        te_ws.y,
        sb_te_shipped.verdict,
        sb_te_shipped.family,
        dec_conn_eval[0],
        dec_conn_eval[-1],
        names,
        label_a="TriLens (shipped)",
        label_b="Conn Transformer only",
    )

    if run_workbook:
        from trilens.evaluation.workbook_experiments import run_workbook_experiments

        run_workbook_experiments(
            cfg,
            scorer=scorer_obj,
            th=th_obj,
            tr=tr_ws,
            va=va_ws,
            te=te_ws,
            cic_ws=cic_w,
            ledger=led,
        )

    forensic_payload = stamp(
        cfg,
        tier="B_reused_dev",
        sealed_test_touched=False,
        H1_seen_vs_new_hosts_and_host_cis=h1,
        H5_threshold_stability_and_lofo_transfer=h5,
        H6_deeper_calibration=h6,
        route_conditional_reliability_report_test=h6["conditional_route_reliability_report_test"],
        paired_known_attack_family_attribution=paired_ka_attr,
        H7_base_rate_and_host_hour_grouping=h7,
        sparse_discount_ablation=sparse_ablation,
        clinic_prevalence_sensitivity=clinic_prev,
        conn_ofat_loss_justification=conn_ofat_loss,
        linked_audits={
            "H4_text_audit": "outputs/eval/text_audit.json",
            "H12_near_duplicate_audit": "outputs/eval/near_duplicate_audit.json",
            "clinic_prevalence_csv": "outputs/eval/clinic_prevalence_sensitivity.csv",
            "workbook_experiments": "outputs/eval/workbook_experiments.json",
        },
    )

    out_dir = cfg.paths.outputs / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "forensic_audits.json", forensic_payload)
    write_json(out_dir / "text_audit.json", h4)
    write_json(out_dir / "near_duplicate_audit.json", h12)

    logger.bind(
        h1_seen_share=h1["overall_seen_host_window_share"],
        h4_flips=h4["n_verdict_flips_on_report_test"],
        h6_cw_ece=h6["report_test_known"]["classwise_ece"],  # type: ignore[index]
        h12_pairs=h12["n_split_pairs"],
    ).info("H1/H4/H5/H6/H7/H12 forensic audits written")
    return forensic_payload, h4, h12
