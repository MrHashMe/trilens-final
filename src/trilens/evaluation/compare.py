"""Side-by-side comparison of TriLens vs Raw/Calibrated HGB, naive baselines, controls, host-disjoint folds & targets."""

import json
from pathlib import Path

import polars as pl
from loguru import logger

from trilens.evaluation.evaluate import evaluate
from trilens.evaluation.results import EvaluationResult
from trilens.utils.config import Config
from trilens.utils.provenance import stamp, write_json


def _load_json(path: Path) -> dict[str, object] | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _target_status(met: bool, partial: bool = False) -> str:
    if met:
        return "met"
    return "partially met" if partial else "not met"


def run_compare(cfg: Config) -> dict[str, object]:
    """Build ``outputs/eval/comparison_summary.json`` and ``outputs/eval/generalization_gap.csv``."""
    out = cfg.paths.outputs / "eval"
    metrics_path = out / "metrics.json"
    if not metrics_path.is_file():
        res = evaluate(cfg)
    else:
        res = EvaluationResult.model_validate_json(metrics_path.read_text(encoding="utf-8"))

    by_sys = {s.system: s for s in res.systems}
    tri = next((s for k, s in by_sys.items() if k.startswith("TriLens")), res.systems[0])
    hgb_same = next((s for k, s in by_sys.items() if k.startswith("HGB on window")), None)
    hgb_maxp = next((s for k, s in by_sys.items() if k.startswith("HGB + max-probability")), None)
    chgb_same = next((s for k, s in by_sys.items() if k == "Calibrated HGB (same procedure)"), None)
    chgb_maxp = next((s for k, s in by_sys.items() if k == "Calibrated HGB + max-probability threshold"), None)

    cal_after = next((c for k, c in res.calibration.items() if "after" in k.lower()), None)
    cal_before = next((c for k, c in res.calibration.items() if "before" in k.lower()), None)

    x_same = hgb_same.unknown_to_normal_leakage.value if hgb_same else float("nan")
    x_maxp = hgb_maxp.unknown_to_normal_leakage.value if hgb_maxp else float("nan")
    x_csame = chgb_same.unknown_to_normal_leakage.value if chgb_same else float("nan")
    x_cmaxp = chgb_maxp.unknown_to_normal_leakage.value if chgb_maxp else float("nan")
    tri_leak = tri.unknown_to_normal_leakage.value
    tri_f1 = tri.known_macro_f1.value
    tri_fpr = tri.benign_false_escalation.value
    tri_ood = tri.ood_auroc_heldout.value if tri.ood_auroc_heldout else float("nan")
    tri_s1 = (tri.cost_s1_per_1000 or tri.cost_per_1000).value
    hgb_s1 = (hgb_same.cost_s1_per_1000 or hgb_same.cost_per_1000).value if hgb_same else float("nan")
    chgb_s1 = (chgb_same.cost_s1_per_1000 or chgb_same.cost_per_1000).value if chgb_same else float("nan")
    tri_s0 = (tri.cost_s0_per_1000 or tri.cost_per_1000).value
    hgb_s0 = (hgb_same.cost_s0_per_1000 or hgb_same.cost_per_1000).value if hgb_same else float("nan")
    ece_after = cal_after.ece_equal_width if cal_after else float("nan")
    ece_before = cal_before.ece_equal_width if cal_before else float("nan")

    targets = [
        {
            "metric": "Known-family macro-F1",
            "target": ">= 0.90",
            "observed": round(tri_f1, 4),
            "status": _target_status(tri_f1 >= 0.90, partial=tri_f1 >= 0.85),
        },
        {
            "metric": "Unknown->normal leakage vs Calibrated HGB (same-proc X)",
            "target": f"<= X/2 ({x_csame / 2:.4f})" if x_csame == x_csame else "<= X/2",
            "observed": round(tri_leak, 4),
            "status": _target_status(tri_leak <= x_csame / 2.0, partial=tri_leak < x_csame)
            if x_csame == x_csame
            else "not met",
        },
        {
            "metric": "Unknown->normal leakage vs Calibrated HGB (max-prob X)",
            "target": f"<= X/2 ({x_cmaxp / 2:.4f})" if x_cmaxp == x_cmaxp else "<= X/2",
            "observed": round(tri_leak, 4),
            "status": _target_status(tri_leak <= x_cmaxp / 2.0, partial=tri_leak < x_cmaxp)
            if x_cmaxp == x_cmaxp
            else "not met",
        },
        {
            "metric": "Unknown->normal leakage vs HGB raw (same-proc X)",
            "target": f"<= X/2 ({x_same / 2:.4f})" if x_same == x_same else "<= X/2",
            "observed": round(tri_leak, 4),
            "status": _target_status(tri_leak <= x_same / 2.0, partial=tri_leak < x_same)
            if x_same == x_same
            else "not met",
        },
        {
            "metric": "Benign false escalation",
            "target": "<= 0.020",
            "observed": round(tri_fpr, 4),
            "status": _target_status(tri_fpr <= 0.020, partial=tri_fpr <= 0.030),
        },
        {
            "metric": "OOD AUROC (held-out families)",
            "target": ">= 0.90",
            "observed": round(tri_ood, 4) if tri_ood == tri_ood else None,
            "status": _target_status(tri_ood >= 0.90, partial=tri_ood >= 0.85) if tri_ood == tri_ood else "not met",
        },
        {
            "metric": "Calibration ECE (15-bin width, improved)",
            "target": "<= 0.05 and <= before",
            "observed": round(ece_after, 4) if ece_after == ece_after else None,
            "status": _target_status(
                ece_after <= 0.05 and ece_after <= ece_before + 1e-4,
                partial=ece_after <= 0.05,
            )
            if ece_after == ece_after
            else "not met",
        },
        {
            "metric": "Asymmetric Cost S1 / 1,000 vs Calibrated HGB (same-proc)",
            "target": f"< Cal-HGB ({chgb_s1:.1f})" if chgb_s1 == chgb_s1 else "< Cal-HGB",
            "observed": round(tri_s1, 2),
            "status": _target_status(tri_s1 < chgb_s1, partial=tri_s1 <= chgb_s1 * 1.05)
            if chgb_s1 == chgb_s1
            else "not met",
        },
        {
            "metric": "Tier-2 p95 latency (CPU)",
            "target": "<= 2000 ms",
            "observed": round(res.latency.window_total_ms.p95, 1),
            "status": _target_status(res.latency.window_total_ms.p95 <= 2000.0),
        },
    ]

    eff_doc = _load_json(out / "efficiency.json")
    stream_rss = res.latency.peak_rss_mb
    if isinstance(eff_doc, dict) and isinstance(eff_doc.get("rows"), list):
        prod_row = next(
            (r for r in eff_doc["rows"] if isinstance(r, dict) and r.get("lever") == "E5_minilm_text"),
            None,
        ) or next(
            (r for r in eff_doc["rows"] if isinstance(r, dict) and r.get("lever") == "E3_tier1_skip"),
            None,
        )
        if prod_row and isinstance(prod_row.get("peak_rss_mb"), (int, float)):
            stream_rss = float(prod_row["peak_rss_mb"])
    targets.append(
        {
            "metric": "Peak RSS memory (streaming inference)",
            "target": "<= 8192 MB",
            "observed": round(stream_rss, 1),
            "status": _target_status(stream_rss <= 8192.0),
        }
    )
    if isinstance(eff_doc, dict) and isinstance(eff_doc.get("best_throughput_conn_s"), (int, float)):
        best_tput = float(eff_doc["best_throughput_conn_s"])
        targets.append(
            {
                "metric": "Replay throughput (500 conn/s target)",
                "target": ">= 500 conn/s",
                "observed": round(best_tput, 1),
                "status": _target_status(best_tput >= 500.0),
            }
        )

    # Cross-domain generalization gap table (LOFO -> Host-Disjoint -> report_test -> sealed -> CIC -> UWF)
    gap_rows: list[dict[str, object]] = []
    lofo_sum = _load_json(out / "lofo_summary.json")
    if lofo_sum and isinstance(lofo_sum.get("neural"), dict):
        ns = lofo_sum["neural"]
        gap_rows.append(
            {
                "regime": "TON_IoT 5-Fold LOFO (val)",
                "known_macro_f1": ns.get("known_macro_f1_mean"),
                "attack_or_unseen_leakage": ns.get("macro_lofo_leakage_mean"),
                "benign_false_escalation": ns.get("benign_false_escalation_mean"),
                "ood_auroc": ns.get("macro_lofo_ood_auroc_mean"),
                "cost_s1_per_1000": ns.get("cost_s1_mean"),
            }
        )
    hd_eval = _load_json(out / "host_disjoint_folds.json")
    if hd_eval and isinstance(hd_eval.get("host_disjoint_oof"), dict):
        hd_conn = hd_eval["host_disjoint_oof"].get("conn_transformer")
        hd_hgb = hd_eval["host_disjoint_oof"].get("calibrated_hgb")
        if isinstance(hd_conn, dict):
            gap_rows.append(
                {
                    "regime": "TON_IoT 3-Fold Host-Disjoint Multi-Host (ConnTransformer, 0% host overlap)",
                    "known_macro_f1": hd_conn.get("multi_host_macro_f1"),
                    "attack_or_unseen_leakage": (
                        round(1.0 - float(hd_conn["attack_detection_recall"]), 4)
                        if isinstance(hd_conn.get("attack_detection_recall"), (int, float))
                        else None
                    ),
                    "benign_false_escalation": hd_conn.get("benign_fpr_argmax"),
                    "ood_auroc": hd_conn.get("attack_vs_benign_auroc"),
                    "cost_s1_per_1000": None,
                }
            )
        if isinstance(hd_hgb, dict):
            gap_rows.append(
                {
                    "regime": "TON_IoT 3-Fold Host-Disjoint Multi-Host (Calibrated HGB, 0% host overlap)",
                    "known_macro_f1": hd_hgb.get("multi_host_macro_f1"),
                    "attack_or_unseen_leakage": (
                        round(1.0 - float(hd_hgb["attack_detection_recall"]), 4)
                        if isinstance(hd_hgb.get("attack_detection_recall"), (int, float))
                        else None
                    ),
                    "benign_false_escalation": hd_hgb.get("benign_fpr_argmax"),
                    "ood_auroc": hd_hgb.get("attack_vs_benign_auroc"),
                    "cost_s1_per_1000": None,
                }
            )
    gap_rows.append(
        {
            "regime": "TON_IoT report_test (held-out backdoor/ransomware + http)",
            "known_macro_f1": tri_f1,
            "attack_or_unseen_leakage": tri_leak,
            "benign_false_escalation": tri_fpr,
            "ood_auroc": tri_ood if tri_ood == tri_ood else None,
            "cost_s1_per_1000": tri_s1,
        }
    )
    cic_eval = _load_json(out / "cic2017_eval.json")
    if cic_eval:
        gap_rows.append(
            {
                "regime": "CIC-IDS2017 (100% cross-network zero-shot, Conn+Image)",
                "known_macro_f1": None,
                "attack_or_unseen_leakage": cic_eval.get("attack_to_normal_leakage"),
                "benign_false_escalation": cic_eval.get("benign_false_escalation"),
                "ood_auroc": cic_eval.get("ood_auroc_attack_vs_benign"),
                "cost_s1_per_1000": cic_eval.get("cost_s1_per_1000"),
            }
        )
    sealed_eval = _load_json(out / "sealed_metrics.json")
    if sealed_eval and isinstance(sealed_eval.get("systems"), list) and sealed_eval["systems"]:
        st0 = sealed_eval["systems"][0]
        gap_rows.append(
            {
                "regime": f"TON_IoT sealed_test ({sealed_eval.get('mode', 'final')})",
                "known_macro_f1": st0["known_macro_f1"]["value"],
                "attack_or_unseen_leakage": st0["unknown_to_normal_leakage"]["value"],
                "benign_false_escalation": st0["benign_false_escalation"]["value"],
                "ood_auroc": (st0.get("ood_auroc_heldout") or {}).get("value"),
                "cost_s1_per_1000": (st0.get("cost_s1_per_1000") or st0["cost_per_1000"])["value"],
            }
        )
    uwf_eval = _load_json(out / "uwf_metrics.json")
    if uwf_eval:
        has_atk = int(uwf_eval.get("attack_windows", 0) or 0) > 0
        gap_rows.append(
            {
                "regime": "UWF-ZeekData24 (blind sensor local_orig=false; 21 benign / 0 attack)",
                "known_macro_f1": None,
                "attack_or_unseen_leakage": uwf_eval.get("attack_to_normal_leakage") if has_atk else None,
                "benign_false_escalation": uwf_eval.get("benign_false_escalation"),
                "ood_auroc": uwf_eval.get("ood_auroc_attack_vs_benign") if has_atk else None,
                "cost_s1_per_1000": uwf_eval.get("cost_s1_per_1000"),
            }
        )
    uwf_post = _load_json(out / "uwf_posthoc_localnets.json")
    if uwf_post:
        gap_rows.append(
            {
                "regime": "UWF-ZeekData24 (post-hoc --local-nets 143.88.0.0/16 diagnostic, frozen model)",
                "known_macro_f1": None,
                "attack_or_unseen_leakage": uwf_post.get("attack_to_normal_leakage"),
                "benign_false_escalation": uwf_post.get("benign_false_escalation"),
                "ood_auroc": uwf_post.get("ood_auroc_attack_vs_benign"),
                "cost_s1_per_1000": uwf_post.get("cost_s1_per_1000"),
            }
        )
    pl.DataFrame(gap_rows, infer_schema_length=None).write_csv(out / "generalization_gap.csv")

    multiseed_path = cfg.paths.experiments / "multiseed_summary.csv"
    multiseed = pl.read_csv(multiseed_path).to_dicts() if multiseed_path.is_file() else None

    v10_sealed = _load_json(out / "v1_0_sealed_metrics.json")
    v10_summary = None
    if v10_sealed and isinstance(v10_sealed.get("systems"), list) and v10_sealed["systems"]:
        s0 = v10_sealed["systems"][0]
        v10_summary = {
            "git_sha": v10_sealed.get("git_sha"),
            "mode": v10_sealed.get("mode"),
            "known_macro_f1": s0["known_macro_f1"]["value"],
            "unknown_to_normal_leakage": s0["unknown_to_normal_leakage"]["value"],
            "benign_false_escalation": s0["benign_false_escalation"]["value"],
            "cost_s1_per_1000": (s0.get("cost_s1_per_1000") or s0["cost_per_1000"])["value"],
        }

    summary = stamp(
        cfg,
        headline={
            "trilens_known_macro_f1": tri_f1,
            "trilens_leakage": tri_leak,
            "trilens_benign_fpr": tri_fpr,
            "trilens_heldout_http_fpr": tri.heldout_service_false_escalation.value,
            "trilens_ood_auroc": tri_ood if tri_ood == tri_ood else None,
            "trilens_cost_s1": tri_s1,
            "trilens_cost_s0": tri_s0,
            "hgb_same_cost_s1": hgb_s1 if hgb_s1 == hgb_s1 else None,
            "hgb_same_cost_s0": hgb_s0 if hgb_s0 == hgb_s0 else None,
            "hgb_same_leakage": x_same if x_same == x_same else None,
            "hgb_maxp_leakage": x_maxp if x_maxp == x_maxp else None,
            "cal_hgb_same_cost_s1": chgb_s1 if chgb_s1 == chgb_s1 else None,
            "cal_hgb_same_leakage": x_csame if x_csame == x_csame else None,
            "cal_hgb_maxp_leakage": x_cmaxp if x_cmaxp == x_cmaxp else None,
            "cal_hgb_known_macro_f1": chgb_same.known_macro_f1.value if chgb_same else None,
            "cal_hgb_ood_auroc": (
                chgb_same.ood_auroc_heldout.value if (chgb_same and chgb_same.ood_auroc_heldout) else None
            ),
        },
        v1_0_archived_sealed_baseline=v10_summary,
        targets=targets,
        multiseed=multiseed,
        generalization_gap=gap_rows,
    )
    write_json(out / "comparison_summary.json", summary)
    logger.bind(targets_met=sum(1 for t in targets if t["status"] == "met"), total_targets=len(targets)).info(
        "comparison summary written"
    )
    return summary
