"""Asymmetric cost model (D-COST-V2), S0-S4 sensitivity analysis, naive baselines, and selective risk-coverage curves.

Resolves intermediate Bug #7 where proposal literal S0 priced ``benign_to_anomalous = 2.0 > false_malicious = 1.0``,
mathematically rewarding ``malicious`` over ``anomalous`` on uncertain benign windows. Primary optimisation uses
SOC-realistic ``S1`` (``benign_to_anomalous=1.0 < benign_to_malicious=3.0``), while reporting both TriLens and HGB
side-by-side under both ``S1`` and literal ``S0`` alongside sensitivity scenarios ``S2``-``S4`` (Spec §5.3).
"""

import inspect
from collections.abc import Mapping

import numpy as np
import polars as pl

from trilens.utils.config import CostScenario, CostScenariosConfig

NO_FAMILY = -1
UNKNOWN = -1
SCENARIO_NAMES = ("S0", "S1", "S2", "S3", "S4")
DEFAULT_FPR_CAPS = (0.005, 0.01, 0.02, 0.03, 0.05)


def scenario_weights(scenario: CostScenario | Mapping[str, float]) -> dict[str, float]:
    """Normalise either a ``CostScenario`` or legacy cost dict into the 5-key D-COST-V2 weight dict."""
    if isinstance(scenario, CostScenario):
        return {
            "missed_attack": float(scenario.missed_attack),
            "benign_to_anomalous": float(scenario.benign_to_anomalous),
            "benign_to_malicious": float(scenario.benign_to_malicious),
            "wrong_family_attack": float(scenario.wrong_family_attack),
            "attack_to_anomalous": float(scenario.attack_to_anomalous),
        }
    d = dict(scenario)
    return {
        "missed_attack": float(d["missed_attack"]),
        "benign_to_anomalous": float(d["benign_to_anomalous"]),
        "benign_to_malicious": float(d.get("benign_to_malicious", d["false_malicious"])),
        "wrong_family_attack": float(d.get("wrong_family_attack", d["false_malicious"])),
        "attack_to_anomalous": float(d["attack_to_anomalous"]),
    }


def window_costs_v2(
    scenario: CostScenario | Mapping[str, float],
    y: np.ndarray,
    verdict: np.ndarray,
    family: np.ndarray,
) -> np.ndarray:
    """Compute per-window asymmetric cost under D-COST-V2 (separating benign_to_malicious vs wrong_family_attack).

    Args:
        scenario: ``CostScenario`` (e.g. ``cfg.cost_scenarios.S1``) or legacy cost mapping.
        y: Ground-truth labels (``0`` benign, ``>0`` known attack family, ``UNKNOWN=-1`` unseen family).
        verdict: Array of emitted verdict labels (``"normal"``, ``"malicious"``, ``"anomalous"``).
        family: Array of emitted known-family indices (or ``NO_FAMILY=-1``).

    Returns:
        Per-window float64 cost array of shape ``(N,)``.
    """
    w = scenario_weights(scenario)
    y_arr = np.asarray(y)
    v_arr = np.asarray(verdict)
    f_arr = np.asarray(family)
    attack = y_arr != 0
    benign = y_arr == 0
    wrong_family = (v_arr == "malicious") & (f_arr != NO_FAMILY) & (f_arr != y_arr)
    return (
        (attack & (v_arr == "normal")).astype(np.float64) * w["missed_attack"]
        + (attack & (v_arr == "anomalous")).astype(np.float64) * w["attack_to_anomalous"]
        + (benign & (v_arr == "anomalous")).astype(np.float64) * w["benign_to_anomalous"]
        + (benign & (v_arr == "malicious")).astype(np.float64) * w["benign_to_malicious"]
        + (attack & wrong_family).astype(np.float64) * w["wrong_family_attack"]
    )


def cost_per_1000(
    scenario: CostScenario | Mapping[str, float],
    y: np.ndarray,
    verdict: np.ndarray,
    family: np.ndarray,
) -> float:
    """Mean asymmetric cost per 1,000 windows."""
    if len(y) == 0:
        return float("nan")
    return float(window_costs_v2(scenario, y, verdict, family).mean() * 1000.0)


def cost_sensitivity_rows(
    scenarios: CostScenariosConfig,
    system: str,
    y: np.ndarray,
    verdict: np.ndarray,
    family: np.ndarray,
) -> list[dict[str, object]]:
    """Evaluate one system across all five cost scenarios ``S0``-``S4``."""
    rows: list[dict[str, object]] = []
    benign = y == 0
    unknown = y == UNKNOWN
    for name in SCENARIO_NAMES:
        sc = scenarios.get(name)
        rows.append(
            {
                "system": system,
                "scenario": name,
                "is_primary": name == scenarios.primary,
                "cost_per_1000": cost_per_1000(sc, y, verdict, family),
                "benign_false_escalation": float((verdict[benign] != "normal").mean()) if benign.any() else float("nan"),
                "unknown_to_normal_leakage": float((verdict[unknown] == "normal").mean())
                if unknown.any()
                else float("nan"),
                "escalations_per_1000": float((verdict != "normal").mean() * 1000.0),
            }
        )
    return rows


def optimize_thresholds_for_scenario(
    scenario: CostScenario,
    *,
    y_val: np.ndarray,
    probs_val: np.ndarray,
    q_text_val: np.ndarray,
    rules_val: list[list[str]],
    ood_val: np.ndarray | None,
    d_traffic_val: np.ndarray | None,
    d_text_val: np.ndarray | None,
    q_text_adj_val: np.ndarray | None,
    q_traffic_val: np.ndarray | None,
    tier1_filtered_val: np.ndarray | None,
    base_theta: float,
    base_tau_m: float,
    base_lambda_ood: float,
    base_delta_traffic: float,
    base_delta_text: float,
    base_tau_text_high: float = 1.01,
    tau_text_high_space: str = "raw",
    require_normal_argmax: bool = True,
    max_benign_fpr: float = 0.02,
    class_names: list[str] | None = None,
) -> dict[str, float]:
    """Re-optimize ``(theta, tau_m, lambda_ood, delta_traffic, delta_text)`` on ``val`` for one cost scenario.

    Uses deterministic coordinate descent over validation quantiles so each cost scenario (``S0``-``S4``)
    selects its own cost-optimal operating thresholds strictly on validation (zero test-set peeking).
    """
    from trilens.pipeline.triage import OFF, decide

    decide_params = inspect.signature(decide).parameters
    extra_kw: dict[str, object] = {}
    if "tau_text_high" in decide_params:
        extra_kw["tau_text_high"] = float(base_tau_text_high)
    if "tau_text_high_space" in decide_params:
        extra_kw["tau_text_high_space"] = str(tau_text_high_space)
    if "require_normal_argmax" in decide_params:
        extra_kw["require_normal_argmax"] = bool(require_normal_argmax)

    ben = y_val == 0
    best = {
        "theta": float(base_theta),
        "tau_m": float(base_tau_m),
        "lambda_ood": float(base_lambda_ood),
        "delta_traffic": float(base_delta_traffic),
        "delta_text": float(base_delta_text),
    }

    def _eval_cand(cand: dict[str, float]) -> tuple[float, float]:
        v, _, f = decide(
            probs_val,
            q_text_val,
            rules_val,
            cand["theta"],
            cand["tau_m"],
            OFF,
            ood_distance=ood_val,
            lambda_ood=cand["lambda_ood"],
            d_traffic=d_traffic_val,
            delta_traffic=cand["delta_traffic"],
            d_text=d_text_val,
            delta_text=cand["delta_text"],
            q_text_adj=q_text_adj_val,
            q_traffic=q_traffic_val,
            tier1_filtered=tier1_filtered_val,
            class_names=class_names,
            **extra_kw,
        )
        fpr = float((v[ben] != "normal").mean()) if ben.any() else 0.0
        cost = cost_per_1000(scenario, y_val, v, f)
        # Soft barrier above max_benign_fpr keeps cost optimization within operational escalation budget
        if fpr > max_benign_fpr + 1e-9:
            cost += 1e6 * (fpr - max_benign_fpr)
        return cost, fpr

    best_cost, _ = _eval_cand(best)

    # Build deterministic validation candidate grids per parameter
    p_norm_ben = probs_val[ben, 0] if ben.any() else probs_val[:, 0]
    theta_grid = sorted(
        {
            float(base_theta),
            *[float(np.quantile(p_norm_ben, q)) for q in (0.002, 0.005, 0.01, 0.015, 0.02, 0.03, 0.05, 0.08)],
            0.05,
            0.15,
            0.30,
            0.50,
            0.70,
            0.85,
            0.95,
        }
    )
    tau_m_grid = sorted({float(base_tau_m), 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.90, 0.95, 0.98, 1.01})

    if ood_val is not None and np.isfinite(ood_val).any() and float(np.nanmax(ood_val)) > 0.0:
        ood_ben = ood_val[ben] if ben.any() else ood_val
        lam_grid = sorted(
            {
                float(base_lambda_ood),
                *[float(np.quantile(ood_ben, q)) for q in (0.95, 0.97, 0.98, 0.985, 0.99, 0.995, 0.998)],
                float(np.nanmax(ood_val)) + 1.0,
            }
        )
    else:
        lam_grid = [float(base_lambda_ood)]

    if d_traffic_val is not None and np.isfinite(d_traffic_val).any() and float(np.nanmax(d_traffic_val)) > 0.0:
        dtr_ben = d_traffic_val[ben] if ben.any() else d_traffic_val
        dtr_grid = sorted(
            {
                float(base_delta_traffic),
                *[float(np.quantile(dtr_ben, q)) for q in (0.96, 0.98, 0.99, 0.995, 0.998)],
                OFF,
            }
        )
    else:
        dtr_grid = [float(base_delta_traffic)]

    if d_text_val is not None and np.isfinite(d_text_val).any():
        dtx_ben = d_text_val[ben & np.isfinite(d_text_val)] if ben.any() else d_text_val[np.isfinite(d_text_val)]
        dtx_grid = (
            sorted(
                {
                    float(base_delta_text),
                    *[float(np.quantile(dtx_ben, q)) for q in (0.96, 0.98, 0.99, 0.995, 0.998)],
                    OFF,
                }
            )
            if len(dtx_ben) > 0
            else [float(base_delta_text)]
        )
    else:
        dtx_grid = [float(base_delta_text)]

    grids = (
        ("theta", theta_grid),
        ("tau_m", tau_m_grid),
        ("lambda_ood", lam_grid),
        ("delta_traffic", dtr_grid),
        ("delta_text", dtx_grid),
    )
    # 2 sweeps of coordinate descent converge cleanly in <0.1s per scenario
    for _ in range(2):
        improved = False
        for key, vals in grids:
            for val in vals:
                cand = {**best, key: float(val)}
                c_val, _ = _eval_cand(cand)
                if c_val < best_cost - 1e-6:
                    best = cand
                    best_cost = c_val
                    improved = True
        if not improved:
            break
    return best


def reoptimized_cost_sensitivity_rows(
    scenarios: CostScenariosConfig,
    system: str,
    *,
    y_val: np.ndarray,
    probs_val: np.ndarray,
    q_text_val: np.ndarray,
    rules_val: list[list[str]],
    ood_val: np.ndarray | None,
    d_traffic_val: np.ndarray | None,
    d_text_val: np.ndarray | None,
    q_text_adj_val: np.ndarray | None,
    q_traffic_val: np.ndarray | None,
    tier1_filtered_val: np.ndarray | None,
    y_eval: np.ndarray,
    probs_eval: np.ndarray,
    q_text_eval: np.ndarray,
    rules_eval: list[list[str]],
    ood_eval: np.ndarray | None,
    d_traffic_eval: np.ndarray | None,
    d_text_eval: np.ndarray | None,
    q_text_adj_eval: np.ndarray | None,
    q_traffic_eval: np.ndarray | None,
    tier1_filtered_eval: np.ndarray | None,
    base_theta: float,
    base_tau_m: float,
    base_lambda_ood: float,
    base_delta_traffic: float,
    base_delta_text: float,
    base_tau_text_high: float = 1.01,
    tau_text_high_space: str = "raw",
    require_normal_argmax: bool = True,
    primary_verdict: np.ndarray,
    primary_family: np.ndarray,
    benign_budget: float = 0.02,
    class_names: list[str] | None = None,
) -> list[dict[str, object]]:
    """Independently re-optimize validation operating thresholds for each scenario ``S0``-``S4`` and score eval.

    ``S1`` (primary) preserves the exact shipped operating point ``primary_verdict``/``primary_family``;
    ``S0``, ``S2``, ``S3``, and ``S4`` each re-optimize ``(theta, tau_m, lambda_ood, delta_traffic, delta_text)``
    on ``val`` under their respective cost matrix, reporting both re-optimized and fixed-S1 costs.
    """
    from trilens.pipeline.triage import OFF, decide

    decide_params = inspect.signature(decide).parameters
    extra_kw: dict[str, object] = {}
    if "tau_text_high" in decide_params:
        extra_kw["tau_text_high"] = float(base_tau_text_high)
    if "tau_text_high_space" in decide_params:
        extra_kw["tau_text_high_space"] = str(tau_text_high_space)
    if "require_normal_argmax" in decide_params:
        extra_kw["require_normal_argmax"] = bool(require_normal_argmax)

    ben = y_eval == 0
    unk = y_eval == UNKNOWN
    rows: list[dict[str, object]] = []
    for name in SCENARIO_NAMES:
        sc = scenarios.get(name)
        fixed_c = cost_per_1000(sc, y_eval, primary_verdict, primary_family)
        if name == scenarios.primary:
            th_sc = {
                "theta": float(base_theta),
                "tau_m": float(base_tau_m),
                "lambda_ood": float(base_lambda_ood),
                "delta_traffic": float(base_delta_traffic),
                "delta_text": float(base_delta_text),
            }
            v_ev, f_ev = primary_verdict, primary_family
        else:
            # High-miss S2 (missed_attack=200) relaxes benign escalation cap slightly (up to 5%) to trade FPs for misses;
            # high-FP S3 naturally prefers stricter FPR <= budget; S0/S4 stay within budget.
            sc_cap = 0.05 if name == "S2" else benign_budget
            th_sc = optimize_thresholds_for_scenario(
                sc,
                y_val=y_val,
                probs_val=probs_val,
                q_text_val=q_text_val,
                rules_val=rules_val,
                ood_val=ood_val,
                d_traffic_val=d_traffic_val,
                d_text_val=d_text_val,
                q_text_adj_val=q_text_adj_val,
                q_traffic_val=q_traffic_val,
                tier1_filtered_val=tier1_filtered_val,
                base_theta=base_theta,
                base_tau_m=base_tau_m,
                base_lambda_ood=base_lambda_ood,
                base_delta_traffic=base_delta_traffic,
                base_delta_text=base_delta_text,
                base_tau_text_high=base_tau_text_high,
                tau_text_high_space=tau_text_high_space,
                require_normal_argmax=require_normal_argmax,
                max_benign_fpr=sc_cap,
                class_names=class_names,
            )
            v_ev, _, f_ev = decide(
                probs_eval,
                q_text_eval,
                rules_eval,
                th_sc["theta"],
                th_sc["tau_m"],
                OFF,
                ood_distance=ood_eval,
                lambda_ood=th_sc["lambda_ood"],
                d_traffic=d_traffic_eval,
                delta_traffic=th_sc["delta_traffic"],
                d_text=d_text_eval,
                delta_text=th_sc["delta_text"],
                q_text_adj=q_text_adj_eval,
                q_traffic=q_traffic_eval,
                tier1_filtered=tier1_filtered_eval,
                class_names=class_names,
                **extra_kw,
            )
        rows.append(
            {
                "system": system,
                "scenario": name,
                "is_primary": name == scenarios.primary,
                "cost_per_1000": round(cost_per_1000(sc, y_eval, v_ev, f_ev), 2),
                "fixed_s1_cost_per_1000": round(fixed_c, 2),
                "theta": round(th_sc["theta"], 4),
                "tau_m": round(th_sc["tau_m"], 4),
                "lambda_ood": round(th_sc["lambda_ood"], 4) if np.isfinite(th_sc["lambda_ood"]) else float("nan"),
                "delta_traffic": round(th_sc["delta_traffic"], 4),
                "delta_text": round(th_sc["delta_text"], 4),
                "benign_false_escalation": round(float((v_ev[ben] != "normal").mean()), 4) if ben.any() else float("nan"),
                "unknown_to_normal_leakage": round(float((v_ev[unk] == "normal").mean()), 4) if unk.any() else float("nan"),
                "escalations_per_1000": round(float((v_ev != "normal").mean() * 1000.0), 1),
            }
        )
    return rows


def naive_baseline_decisions(
    probs: np.ndarray,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Construct the three naive baselines required by Rubric 4b (Always-Normal, Always-Anomalous, Argmax@0.5)."""
    n = len(probs)
    all_normal = (np.full(n, "normal", dtype=object), np.full(n, NO_FAMILY, dtype=np.int64))
    all_anom = (np.full(n, "anomalous", dtype=object), np.full(n, NO_FAMILY, dtype=np.int64))
    top = probs.argmax(axis=1)
    top_p = probs.max(axis=1)
    v_arg = np.where(top == 0, "normal", np.where(top_p >= 0.5, "malicious", "anomalous")).astype(object)
    f_arg = np.where(v_arg == "malicious", top, NO_FAMILY).astype(np.int64)
    return {
        "Always-Normal (naive)": all_normal,
        "Always-Anomalous (naive)": all_anom,
        "Argmax @ 0.5 (naive)": (v_arg, f_arg),
    }


def selective_risk_coverage_sweep(
    y_val: np.ndarray,
    p_val: np.ndarray,
    y_eval: np.ndarray,
    p_eval: np.ndarray,
    scenarios: CostScenariosConfig,
    caps: tuple[float, ...] = DEFAULT_FPR_CAPS,
    *,
    system: str = "TriLens",
    ood_val: np.ndarray | None = None,
    ood_eval: np.ndarray | None = None,
) -> pl.DataFrame:
    """Sweep benign false-escalation caps to generate selective risk-coverage & cost-vs-cap curves (Rubric 4b/4c).

    Uses validation benign windows to pick the operating threshold for each target FPR cap, then reports
    coverage (1 - abstention rate), selective accuracy on auto-decided windows, unknown leakage, benign FPR,
    and S1/S0 costs on the evaluation split.
    """
    benign_va = y_val == 0
    # Unified normalcy confidence score: lower = more suspicious (combining P(normal) and optional OOD rank)
    score_va = p_val[:, 0].copy()
    score_ev = p_eval[:, 0].copy()
    if ood_val is not None and ood_eval is not None:
        # Higher ood score reduces normalcy score symmetrically using validation quantile scale
        scale = float(np.std(ood_val[benign_va])) + 1e-6
        mu = float(np.mean(ood_val[benign_va]))
        score_va = score_va - 0.15 * np.maximum(0.0, (ood_val - mu) / scale)
        score_ev = score_ev - 0.15 * np.maximum(0.0, (ood_eval - mu) / scale)

    rows: list[dict[str, object]] = []
    benign_ev = y_eval == 0
    unknown_ev = y_eval == UNKNOWN
    for cap in caps:
        s_sorted = np.sort(score_va[benign_va])
        allowed = int(np.floor(cap * len(s_sorted)))
        thresh = float(s_sorted[allowed]) if 0 < allowed < len(s_sorted) else (float(s_sorted[0]) if allowed <= 0 else 1.0)
        is_norm = score_ev >= thresh
        atk_cls = 1 + p_eval[:, 1:].argmax(axis=1)
        atk_p = p_eval[:, 1:].max(axis=1)
        verdict = np.where(is_norm, "normal", np.where(atk_p >= 0.7, "malicious", "anomalous")).astype(object)
        family = np.where(verdict == "malicious", atk_cls, NO_FAMILY).astype(np.int64)

        abstain = verdict == "anomalous"
        covered = ~abstain
        # Selective error on covered windows: benign called malicious OR attack called normal OR wrong known family
        correct_cov = (
            ((y_eval == 0) & (verdict == "normal"))
            | ((y_eval > 0) & (verdict == "malicious") & (family == y_eval))
        )
        sel_acc = float(correct_cov[covered].mean()) if covered.any() else float("nan")
        rows.append(
            {
                "system": system,
                "fpr_cap": cap,
                "abstention_rate": float(abstain.mean()),
                "coverage": float(covered.mean()),
                "selective_accuracy": sel_acc,
                "selective_risk": float(1.0 - sel_acc) if np.isfinite(sel_acc) else float("nan"),
                "benign_false_escalation": float((verdict[benign_ev] != "normal").mean()) if benign_ev.any() else float("nan"),
                "unknown_to_normal_leakage": float((verdict[unknown_ev] == "normal").mean())
                if unknown_ev.any()
                else float("nan"),
                "cost_S1_per_1000": cost_per_1000(scenarios.S1, y_eval, verdict, family),
                "cost_S0_per_1000": cost_per_1000(scenarios.S0, y_eval, verdict, family),
            }
        )
    return pl.DataFrame(rows)
