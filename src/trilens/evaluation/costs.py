"""Asymmetric cost model (D-COST-V2), S0-S4 sensitivity analysis, naive baselines, and selective risk-coverage curves.

Resolves intermediate Bug #7 where proposal literal S0 priced ``benign_to_anomalous = 2.0 > false_malicious = 1.0``,
mathematically rewarding ``malicious`` over ``anomalous`` on uncertain benign windows. Primary optimisation uses
SOC-realistic ``S1`` (``benign_to_anomalous=1.0 < benign_to_malicious=3.0``), while reporting both TriLens and HGB
side-by-side under both ``S1`` and literal ``S0`` alongside sensitivity scenarios ``S2``-``S4`` (Spec §5.3).
"""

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
