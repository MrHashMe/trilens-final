r"""5-Fold Leave-One-Family-Out (LOFO) validation harness, non-fragile threshold tuning, and Gate G1 kill-gate.

Operates strictly inside ``train + val`` (zero test reads, zero extra ledger items; Spec §4.2, §5.4, §5.5):
- Each fold ``f`` in ``known_families`` (scanning, dos, ddos, password, xss) trains on ``normal + (Known \\ {f})``
  (strict subset of registered ``windows``) and evaluates on ``val`` treating ``val(f)`` as unseen (``UNKNOWN``).
- Pooling all 5 out-of-fold held-out families plus ``val(injection)`` yields ~332 unseen attack windows across
  6 diverse families for macro-averaged LOFO leakage, macro-averaged LOFO OOD AUROC, and cluster-bootstrap
  threshold selection (90th-percentile upper bound on benign false escalation <= 2.0%).
- Evaluates the pre-registered Hybrid Fallback Kill-Gate (Gate G1) strictly on 5-seed LOFO validation.
"""

from typing import Literal

import numpy as np
import polars as pl
from loguru import logger
from pydantic import Field
from sklearn.metrics import f1_score, roc_auc_score

from trilens.data.dataset import UNKNOWN, WindowSet, classes
from trilens.data.ledger import Ledger
from trilens.evaluation import baselines as bl
from trilens.evaluation.bootstrap import cluster_index
from trilens.evaluation.costs import NO_FAMILY, cost_per_1000, window_costs_v2
from trilens.utils.config import Config, CostScenario, StrictModel


class FoldSummary(StrictModel):
    """Per-fold LOFO validation metrics for one held-out family."""

    family: str
    n_unseen: int = Field(ge=0)
    known_macro_f1: float = Field(ge=0.0, le=1.0)
    unseen_leakage: float = Field(ge=0.0, le=1.0)
    unseen_ood_auroc: float = Field(ge=0.0, le=1.0)
    benign_false_escalation: float = Field(ge=0.0, le=1.0)
    cost_s1_per_1000: float = Field(ge=0.0)
    cost_s0_per_1000: float = Field(ge=0.0)


class LofoSummary(StrictModel):
    """Aggregated 5-fold LOFO + validation-injection summary across 6 unseen attack families."""

    system: str
    seeds: list[int]
    known_macro_f1_mean: float = Field(ge=0.0, le=1.0)
    known_macro_f1_std: float = Field(ge=0.0, le=1.0)
    macro_lofo_leakage_mean: float = Field(ge=0.0, le=1.0)
    macro_lofo_leakage_std: float = Field(ge=0.0, le=1.0)
    macro_lofo_ood_auroc_mean: float = Field(ge=0.0, le=1.0)
    macro_lofo_ood_auroc_std: float = Field(ge=0.0, le=1.0)
    benign_false_escalation_mean: float = Field(ge=0.0, le=1.0)
    cost_s1_mean: float = Field(ge=0.0)
    cost_s0_mean: float = Field(ge=0.0)
    n_unseen_pooled: int = Field(ge=0)
    per_family_leakage: dict[str, float]
    per_family_ood_auroc: dict[str, float]


class KillGateDecision(StrictModel):
    """Pre-registered Gate G1 Hybrid Fallback Kill-Gate verdict evaluated strictly on 5-seed LOFO validation."""

    decision: Literal["PASS_PURE_NEURAL", "ACTIVATE_D_HYBRID"]
    activate_hybrid: bool
    neural_known_macro_f1: float
    hgb_known_macro_f1: float
    f1_delta: float
    f1_gate_passed: bool
    neural_lofo_leakage: float
    hgb_lofo_leakage: float
    leakage_gain_pp: float
    leakage_gate_passed: bool
    neural_benign_fpr: float
    benign_fpr_within_budget: bool
    reason: str


def slice_window_set(ws: WindowSet, mask: np.ndarray, new_y: np.ndarray | None = None) -> WindowSet:
    """Create a sub-WindowSet from a boolean mask without re-featurising events."""
    idx = np.flatnonzero(mask)
    return WindowSet(
        meta=ws.meta[idx.tolist()],
        events=[ws.events[int(i)] for i in idx],
        context=np.ascontiguousarray(ws.context[idx]),
        y=np.ascontiguousarray(ws.y[idx] if new_y is None else new_y[idx], dtype=np.int64),
        rasters=None if ws.rasters is None else np.ascontiguousarray(ws.rasters[idx]),
        series=None if ws.series is None else np.ascontiguousarray(ws.series[idx]),
        periodicity_peak=None
        if ws.periodicity_peak is None
        else np.ascontiguousarray(ws.periodicity_peak[idx]),
    )


def lofo_fold_views(
    tr: WindowSet,
    va: WindowSet,
    heldout_family: str,
    cfg: Config,
) -> tuple[WindowSet, WindowSet, int]:
    """Construct one LOFO fold strictly from ``train`` and ``val`` (0 test reads, 0 extra ledger items).

    - Training fold excludes ``heldout_family`` (strict subset of registered ``windows``).
    - Validation fold relabels ``val(heldout_family)`` as ``UNKNOWN (-1)`` so it is evaluated as unseen.

    Returns:
        ``(train_fold, val_fold, heldout_class_idx)`` where ``heldout_class_idx`` is the class index in
        ``classes(cfg)``.
    """
    names = classes(cfg)
    if heldout_family not in cfg.data.known_families:
        raise ValueError(f"{heldout_family!r} is not in cfg.data.known_families={cfg.data.known_families}")
    fam_idx = names.index(heldout_family)
    tr_mask = tr.y != fam_idx
    tr_fold = slice_window_set(tr, tr_mask)
    va_y = np.where(va.y == fam_idx, UNKNOWN, va.y).astype(np.int64)
    va_fold = WindowSet(
        meta=va.meta,
        events=va.events,
        context=va.context,
        y=va_y,
        rasters=va.rasters,
        series=va.series,
        periodicity_peak=va.periodicity_peak,
    )
    return tr_fold, va_fold, fam_idx


def host_hour_clusters(meta: pl.DataFrame, window_seconds: int = 300) -> np.ndarray:
    """Host x clock-hour cluster identifiers for cluster-bootstrap CIs and FPR upper bounds."""
    hour = (meta["slot"] * window_seconds // 3600).cast(pl.String)
    return (meta["orig_h"] + "|" + hour).to_numpy()


def bootstrap_upper_fpr_threshold(
    benign_scores: np.ndarray,
    benign_clusters: np.ndarray,
    *,
    budget: float = 0.02,
    quantile: float = 0.90,
    n_resamples: int = 1000,
    seed: int = 7,
) -> tuple[float, float, float]:
    """Pick the largest threshold ``theta`` whose ``quantile`` cluster-bootstrap upper bound on benign FPR <= ``budget``.

    A benign window is escalated when ``score < theta``. Uses pre-drawn cluster resamples so searching
    over candidate thresholds is O(R * G) and deterministic (Spec §5.4).

    Returns:
        ``(theta, point_fpr, upper_bound_fpr)``.
    """
    n = len(benign_scores)
    if n == 0:
        return 0.0, 0.0, 0.0
    groups = cluster_index(benign_clusters)
    rng = np.random.default_rng(seed)
    n_g = len(groups)
    # Draw bootstrap cluster weights (R, n_g) and compute per-cluster score distributions once
    draws = rng.integers(0, n_g, size=(n_resamples, n_g))
    counts = np.zeros((n_resamples, n_g), dtype=np.int32)
    for r in range(n_resamples):
        counts[r] = np.bincount(draws[r], minlength=n_g)
    g_sizes = np.array([len(g) for g in groups], dtype=np.float64)
    boot_totals = counts @ g_sizes  # (R,)

    # Candidate thresholds: sorted unique benign scores + 0.0
    cands = np.unique(np.r_[0.0, benign_scores])
    # Binary search for the largest candidate threshold with quantile(boot_fpr) <= budget
    lo, hi = 0, len(cands) - 1
    best_idx = 0
    best_ub = 0.0
    while lo <= hi:
        mid = (lo + hi) // 2
        t = float(cands[mid])
        g_esc = np.array([(benign_scores[g] < t).sum() for g in groups], dtype=np.float64)
        boot_fpr = (counts @ g_esc) / np.maximum(boot_totals, 1.0)
        ub = float(np.quantile(boot_fpr, quantile))
        if ub <= budget + 1e-12:
            best_idx = mid
            best_ub = ub
            lo = mid + 1
        else:
            hi = mid - 1
    theta = float(cands[best_idx])
    point_fpr = float((benign_scores < theta).mean())
    return theta, point_fpr, best_ub


def select_cost_optimal_tau_m(
    probs: np.ndarray,
    y: np.ndarray,
    theta: float,
    scenario: CostScenario,
    *,
    ood_escalated: np.ndarray | None = None,
    disagree_escalated: np.ndarray | None = None,
) -> float:
    """Choose ``tau_m`` (name a known family vs ``anomalous``) minimising expected cost under ``scenario``."""
    forced = np.zeros(len(y), dtype=bool)
    if ood_escalated is not None:
        forced |= ood_escalated
    if disagree_escalated is not None:
        forced |= disagree_escalated
    escalated = ~forced & (probs[:, 0] < theta)
    atk_p = probs[:, 1:].max(axis=1)
    atk_cls = 1 + probs[:, 1:].argmax(axis=1)
    grid = np.unique(np.r_[atk_p[escalated], 1.01]) if escalated.any() else np.array([1.01])

    best_tau = 1.01
    best_cost = float("inf")
    for t in grid:
        verdict = np.full(len(y), "normal", dtype=object)
        family = np.full(len(y), NO_FAMILY, dtype=np.int64)
        verdict[forced] = "anomalous"
        mal = escalated & (atk_p >= t)
        low = escalated & (atk_p < t)
        verdict[mal] = "malicious"
        family[mal] = atk_cls[mal]
        verdict[low] = "anomalous"
        c = float(window_costs_v2(scenario, y, verdict, family).sum())
        if c <= best_cost + 1e-9:  # ties favour higher tau_m (fewer wrong-family names)
            best_cost = c
            best_tau = float(t)
    return best_tau


def evaluate_hybrid_kill_gate(
    neural: LofoSummary,
    hgb_ref: LofoSummary,
    *,
    max_f1_lag: float = 0.025,
    min_leakage_gain_pp: float = 5.0,
    max_benign_fpr: float = 0.02,
) -> KillGateDecision:
    """Evaluate pre-registered Gate G1 Hybrid Fallback Kill-Gate strictly on 5-seed LOFO validation (Spec §5.5).

    Activates ``D-HYBRID`` if:
    - 5-seed LOFO ``known_macro_f1`` trails HGB by ``> 0.025``, OR
    - 5-seed LOFO ``macro_lofo_leakage`` fails to beat HGB by ``>= 5.0 pp`` (at ``<= 2.0%`` benign FPR).
    """
    f1_delta = neural.known_macro_f1_mean - hgb_ref.known_macro_f1_mean
    leakage_gain_pp = (hgb_ref.macro_lofo_leakage_mean - neural.macro_lofo_leakage_mean) * 100.0
    f1_ok = f1_delta >= -max_f1_lag - 1e-12
    fpr_ok = neural.benign_false_escalation_mean <= max_benign_fpr + 1e-12
    leak_margin_ok = leakage_gain_pp >= min_leakage_gain_pp - 1e-12
    leak_ok = fpr_ok and leak_margin_ok
    activate = not (f1_ok and leak_ok)

    reasons: list[str] = []
    if not f1_ok:
        reasons.append(f"known_macro_f1 trails HGB by {-f1_delta:.4f} (> {max_f1_lag:.3f})")
    if not fpr_ok:
        reasons.append(f"benign FPR {neural.benign_false_escalation_mean:.4f} exceeds {max_benign_fpr:.3f}")
    if not leak_margin_ok:
        reasons.append(f"LOFO leakage gain {leakage_gain_pp:.2f} pp (< {min_leakage_gain_pp:.1f} pp)")
    elif not fpr_ok:
        reasons.append(
            f"LOFO leakage gain {leakage_gain_pp:+.2f} pp (>= {min_leakage_gain_pp:.1f} pp) "
            f"achieved above {max_benign_fpr:.3f} benign FPR budget"
        )
    reason = (
        "; ".join(reasons)
        if reasons
        else (
            f"pure-neural passes Gate G1 (F1 delta {f1_delta:+.4f}, LOFO leakage gain {leakage_gain_pp:+.2f} pp)"
        )
    )
    decision: Literal["PASS_PURE_NEURAL", "ACTIVATE_D_HYBRID"] = (
        "ACTIVATE_D_HYBRID" if activate else "PASS_PURE_NEURAL"
    )
    out = KillGateDecision(
        decision=decision,
        activate_hybrid=activate,
        neural_known_macro_f1=neural.known_macro_f1_mean,
        hgb_known_macro_f1=hgb_ref.known_macro_f1_mean,
        f1_delta=f1_delta,
        f1_gate_passed=f1_ok,
        neural_lofo_leakage=neural.macro_lofo_leakage_mean,
        hgb_lofo_leakage=hgb_ref.macro_lofo_leakage_mean,
        leakage_gain_pp=leakage_gain_pp,
        leakage_gate_passed=leak_ok,
        neural_benign_fpr=neural.benign_false_escalation_mean,
        benign_fpr_within_budget=fpr_ok,
        reason=reason,
    )
    logger.bind(
        decision=out.decision, f1_delta=round(f1_delta, 4), leakage_gain_pp=round(leakage_gain_pp, 2)
    ).info("Gate G1 LOFO kill-gate evaluated")
    return out


def run_hgb_lofo_benchmark(
    cfg: Config,
    tr: WindowSet,
    va: WindowSet,
    ledger: Ledger,
    seeds: list[int] | None = None,
) -> LofoSummary:
    """Run the 5-fold LOFO x multi-seed HGB reference benchmark strictly on ``train + val`` (ledger-verified)."""
    seeds = list(seeds or cfg.scratch_seeds)
    names = classes(cfg)
    n_cls = len(names)
    x_tr_full = bl.window_aggregates(tr)
    x_va = bl.window_aggregates(va)
    tr_ids_full = tr.meta["window_id"].to_list()
    va_clusters = host_hour_clusters(va.meta, cfg.data.window_seconds)
    va_groups = va.meta["group"].to_numpy()
    val_inj_mask = va_groups == f"attack:{cfg.data.validation_family}"
    benign_va = va.y == 0
    s1 = cfg.cost_scenarios.S1
    s0 = cfg.cost_scenarios.S0

    seed_f1: list[float] = []
    seed_leak: list[float] = []
    seed_auroc: list[float] = []
    seed_fpr: list[float] = []
    seed_s1: list[float] = []
    seed_s0: list[float] = []
    per_fam_leak_acc: dict[str, list[float]] = {
        f: [] for f in (*cfg.data.known_families, cfg.data.validation_family)
    }
    per_fam_auroc_acc: dict[str, list[float]] = {
        f: [] for f in (*cfg.data.known_families, cfg.data.validation_family)
    }

    for seed in seeds:
        # Full-known model for val(injection) & known_macro_f1
        full_model = bl.fit_hgb(x_tr_full, tr.y, seed, ledger=ledger, ids=tr_ids_full)
        p_full_va = bl.proba_full(full_model, x_va, n_cls)
        known_mask = va.y != UNKNOWN
        f1_known = float(
            f1_score(
                va.y[known_mask],
                p_full_va[known_mask].argmax(1),
                average="macro",
                labels=list(range(n_cls)),
                zero_division=0,
            )
        )
        theta_full, _, _ = bootstrap_upper_fpr_threshold(
            p_full_va[benign_va, 0],
            va_clusters[benign_va],
            budget=cfg.pipeline.benign_false_escalation_budget,
            quantile=cfg.pipeline.benign_fpr_bootstrap_quantile,
            n_resamples=cfg.evaluation.bootstrap_resamples,
            seed=seed,
        )
        tau_full = select_cost_optimal_tau_m(p_full_va, va.y, theta_full, s1)
        v_full = np.where(
            p_full_va[:, 0] >= theta_full,
            "normal",
            np.where(p_full_va[:, 1:].max(1) >= tau_full, "malicious", "anomalous"),
        ).astype(object)
        f_full = np.where(v_full == "malicious", 1 + p_full_va[:, 1:].argmax(1), NO_FAMILY).astype(np.int64)
        ood_full = 1.0 - p_full_va.max(1)
        if val_inj_mask.any():
            per_fam_leak_acc[cfg.data.validation_family].append(
                float((v_full[val_inj_mask] == "normal").mean())
            )
            sel = val_inj_mask | known_mask
            per_fam_auroc_acc[cfg.data.validation_family].append(
                float(roc_auc_score(val_inj_mask[sel], ood_full[sel]))
            )
        fpr_vals = [float((v_full[benign_va] != "normal").mean())]
        s1_vals = [cost_per_1000(s1, va.y, v_full, f_full)]
        s0_vals = [cost_per_1000(s0, va.y, v_full, f_full)]

        # 5 LOFO folds
        for fam in cfg.data.known_families:
            fam_idx = names.index(fam)
            keep_tr = tr.y != fam_idx
            tr_ids_f = [tr_ids_full[i] for i in np.flatnonzero(keep_tr)]
            m_f = bl.fit_hgb(x_tr_full[keep_tr], tr.y[keep_tr], seed, ledger=ledger, ids=tr_ids_f)
            p_va_f = bl.proba_full(m_f, x_va, n_cls)
            va_y_f = np.where(va.y == fam_idx, UNKNOWN, va.y)
            theta_f, _, _ = bootstrap_upper_fpr_threshold(
                p_va_f[benign_va, 0],
                va_clusters[benign_va],
                budget=cfg.pipeline.benign_false_escalation_budget,
                quantile=cfg.pipeline.benign_fpr_bootstrap_quantile,
                n_resamples=cfg.evaluation.bootstrap_resamples,
                seed=seed,
            )
            tau_f = select_cost_optimal_tau_m(p_va_f, va_y_f, theta_f, s1)
            v_f = np.where(
                p_va_f[:, 0] >= theta_f,
                "normal",
                np.where(p_va_f[:, 1:].max(1) >= tau_f, "malicious", "anomalous"),
            ).astype(object)
            f_f = np.where(v_f == "malicious", 1 + p_va_f[:, 1:].argmax(1), NO_FAMILY).astype(np.int64)
            unseen_f = va.y == fam_idx
            id_f = va_y_f != UNKNOWN
            ood_f = 1.0 - p_va_f.max(1)
            if unseen_f.any():
                per_fam_leak_acc[fam].append(float((v_f[unseen_f] == "normal").mean()))
                sel = unseen_f | id_f
                per_fam_auroc_acc[fam].append(float(roc_auc_score(unseen_f[sel], ood_f[sel])))
            fpr_vals.append(float((v_f[benign_va] != "normal").mean()))
            s1_vals.append(cost_per_1000(s1, va_y_f, v_f, f_f))
            s0_vals.append(cost_per_1000(s0, va_y_f, v_f, f_f))

        seed_f1.append(f1_known)
        seed_leak.append(float(np.mean([v[-1] for v in per_fam_leak_acc.values() if v])))
        seed_auroc.append(float(np.mean([v[-1] for v in per_fam_auroc_acc.values() if v])))
        seed_fpr.append(float(np.mean(fpr_vals)))
        seed_s1.append(float(np.mean(s1_vals)))
        seed_s0.append(float(np.mean(s0_vals)))

    n_unseen_pooled = int(
        val_inj_mask.sum() + sum(int((va.y == names.index(fam)).sum()) for fam in cfg.data.known_families)
    )
    return LofoSummary(
        system="HGB on window aggregates (LOFO baseline)",
        seeds=seeds,
        known_macro_f1_mean=float(np.mean(seed_f1)),
        known_macro_f1_std=float(np.std(seed_f1, ddof=0)),
        macro_lofo_leakage_mean=float(np.mean(seed_leak)),
        macro_lofo_leakage_std=float(np.std(seed_leak, ddof=0)),
        macro_lofo_ood_auroc_mean=float(np.mean(seed_auroc)),
        macro_lofo_ood_auroc_std=float(np.std(seed_auroc, ddof=0)),
        benign_false_escalation_mean=float(np.mean(seed_fpr)),
        cost_s1_mean=float(np.mean(seed_s1)),
        cost_s0_mean=float(np.mean(seed_s0)),
        n_unseen_pooled=n_unseen_pooled,
        per_family_leakage={k: float(np.mean(v)) for k, v in per_fam_leak_acc.items() if v},
        per_family_ood_auroc={k: float(np.mean(v)) for k, v in per_fam_auroc_acc.items() if v},
    )


def sync_lofo_gate_thresholds(cfg: Config, th: object) -> dict[str, object] | None:
    """Sync exact final released thresholds and refreshed Gate G1 reason into ``lofo_gate_g1.json`` & ``lofo_summary.json``."""
    import json

    from trilens.utils.provenance import stamp, write_json

    out_dir = cfg.paths.outputs / "eval"
    gate_path = out_dir / "lofo_gate_g1.json"
    summary_path = out_dir / "lofo_summary.json"
    if not gate_path.is_file():
        return None
    report = json.loads(gate_path.read_text(encoding="utf-8"))
    released = {
        "gamma_t1": float(getattr(th, "gamma_t1", 0.0)),
        "theta": float(getattr(th, "theta", 0.0)),
        "tau_m": float(getattr(th, "tau_m", 0.0)),
        "lambda_ood": float(getattr(th, "lambda_ood", 0.0)),
        "delta_traffic": float(getattr(th, "delta_traffic", 1.01)),
        "delta_text": float(getattr(th, "delta_text", 1.01)),
        "tau_text_high": float(getattr(th, "tau_text_high", 1.01)),
        "tau_text_high_space": str(getattr(th, "tau_text_high_space", cfg.triage.tau_text_high_space)),
        "beta_text": float(getattr(th, "beta_text", 0.0)),
    }
    report["released_thresholds"] = released
    if isinstance(report.get("neural_lofo"), dict) and isinstance(report.get("hgb_lofo"), dict):
        neural_s = LofoSummary.model_validate(report["neural_lofo"])
        hgb_s = LofoSummary.model_validate(report["hgb_lofo"])
        gate = evaluate_hybrid_kill_gate(
            neural_s,
            hgb_s,
            max_benign_fpr=float(cfg.pipeline.benign_false_escalation_budget),
        )
        report["gate_g1"] = gate.model_dump()
        report["gate_g1_decision"] = gate.decision
        report["decision"] = gate.decision
    report.update(stamp(cfg))
    write_json(gate_path, report)
    write_json(summary_path, report)
    return report
