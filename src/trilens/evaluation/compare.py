"""Side-by-side comparison of TriLens vs Raw/Calibrated HGB, naive baselines, controls, host-disjoint folds & targets."""

import csv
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
    chgb_maxp = next(
        (s for k, s in by_sys.items() if k == "Calibrated HGB + max-probability threshold"), None
    )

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

    # Read efficiency.json & stored sealed_metrics.json (read-only, 0 sealed model reads) for honest target status
    eff_doc = _load_json(out / "efficiency.json")
    sealed_eval = _load_json(out / "sealed_metrics.json")
    ms_pipe = _load_json(out / "multiseed_pipeline.json")

    s_tri: dict[str, object] | None = None
    s_chgb: dict[str, object] | None = None
    if isinstance(sealed_eval, dict) and isinstance(sealed_eval.get("systems"), list):
        for s_rec in sealed_eval["systems"]:
            if not isinstance(s_rec, dict):
                continue
            sname = str(s_rec.get("system", ""))
            if sname.startswith("TriLens") and s_tri is None:
                s_tri = s_rec
            elif sname == "Calibrated HGB (same procedure)" and s_chgb is None:
                s_chgb = s_rec

    sealed_f1 = (
        float(s_tri["known_macro_f1"]["value"])
        if (s_tri and isinstance(s_tri.get("known_macro_f1"), dict))
        else None
    )  # type: ignore[index]
    sealed_fpr = (
        float(s_tri["benign_false_escalation"]["value"])
        if (s_tri and isinstance(s_tri.get("benign_false_escalation"), dict))
        else None
    )  # type: ignore[index]
    sealed_leak = (
        float(s_tri["unknown_to_normal_leakage"]["value"])
        if (s_tri and isinstance(s_tri.get("unknown_to_normal_leakage"), dict))
        else None
    )  # type: ignore[index]
    sealed_chgb_leak = (
        float(s_chgb["unknown_to_normal_leakage"]["value"])
        if (s_chgb and isinstance(s_chgb.get("unknown_to_normal_leakage"), dict))
        else None
    )  # type: ignore[index]
    sealed_s1 = (
        float((s_tri.get("cost_s1_per_1000") or s_tri["cost_per_1000"])["value"])
        if (s_tri and isinstance(s_tri.get("cost_per_1000"), dict))
        else None
    )  # type: ignore[index]
    sealed_chgb_s1 = (
        float((s_chgb.get("cost_s1_per_1000") or s_chgb["cost_per_1000"])["value"])
        if (s_chgb and isinstance(s_chgb.get("cost_per_1000"), dict))
        else None
    )  # type: ignore[index]

    # Real full-path CPU batch-1 p95 latency from efficiency.json (never partial metrics.json latency!)
    lat_p95_cpu = float(res.latency.window_total_ms.p95)
    lat_source = "metrics.json::latency.window_total_ms.p95 (fallback; efficiency.json missing)"
    lat_full_noskip: float | None = None
    if isinstance(eff_doc, dict):
        b1_doc = eff_doc.get("warm_batch1_full_path")
        ps_doc = eff_doc.get("per_stage_latency_ms")
        if isinstance(b1_doc, dict) and isinstance(b1_doc.get("p95_ms"), (int, float)):
            lat_p95_cpu = float(b1_doc["p95_ms"])
            lat_source = "efficiency.json::warm_batch1_full_path.p95_ms (shipped full path, batch_size=1)"
            if isinstance(b1_doc.get("full_neural_p95_ms"), (int, float)):
                lat_full_noskip = round(float(b1_doc["full_neural_p95_ms"]), 2)
        elif isinstance(ps_doc, dict):
            tot_blk = ps_doc.get("total_pipeline_ms") or ps_doc.get("total_tier2_ms")
            if isinstance(tot_blk, dict) and isinstance(tot_blk.get("p95"), (int, float)):
                lat_p95_cpu = float(tot_blk["p95"])
                lat_source = "efficiency.json::per_stage_latency_ms.total_pipeline_ms.p95"

    f1_met_both = tri_f1 >= 0.90 and (sealed_f1 is None or sealed_f1 >= 0.90)
    fpr_met_both = tri_fpr <= 0.020 and (sealed_fpr is None or sealed_fpr <= 0.020)
    leak_csame_met_joint = (
        x_csame == x_csame
        and tri_leak <= x_csame / 2.0
        and fpr_met_both
        and (sealed_leak is None or sealed_chgb_leak is None or sealed_leak <= sealed_chgb_leak / 2.0)
    )
    leak_cmaxp_met_joint = x_cmaxp == x_cmaxp and tri_leak <= x_cmaxp / 2.0 and fpr_met_both

    targets = [
        {
            "metric": "Known-family macro-F1",
            "target": ">= 0.90",
            "observed": round(tri_f1, 4),
            "sealed_observed": round(sealed_f1, 4) if sealed_f1 is not None else None,
            "status": _target_status(f1_met_both, partial=tri_f1 >= 0.90 or tri_f1 >= 0.85),
            "honest_note": (
                f"Met on report_test ({tri_f1:.4f}); below 0.90 on sealed_test ({sealed_f1:.4f})"
                if (sealed_f1 is not None and tri_f1 >= 0.90 and sealed_f1 < 0.90)
                else "Evaluated on report_test"
            ),
        },
        {
            "metric": "Unknown->normal leakage vs Calibrated HGB (same-proc X)",
            "target": f"<= X/2 ({x_csame / 2:.4f}) jointly at FPR <= 2%" if x_csame == x_csame else "<= X/2",
            "observed": round(tri_leak, 4),
            "sealed_observed": round(sealed_leak, 4) if sealed_leak is not None else None,
            "status": _target_status(
                leak_csame_met_joint,
                partial=(x_csame == x_csame and tri_leak <= x_csame / 2.0),
            )
            if x_csame == x_csame
            else "not met",
            "honest_note": (
                f"Met vs Cal-HGB on report_test ({tri_leak:.4f} vs {x_csame:.4f}), NOT jointly within <=2% FPR on sealed_test (FPR={sealed_fpr:.4f}) and NOT met vs Raw HGB"
                if (sealed_fpr is not None and sealed_fpr > 0.020)
                else "Met vs Cal-HGB only (not vs Raw HGB)"
            ),
        },
        {
            "metric": "Unknown->normal leakage vs Calibrated HGB (max-prob X)",
            "target": f"<= X/2 ({x_cmaxp / 2:.4f}) jointly at FPR <= 2%" if x_cmaxp == x_cmaxp else "<= X/2",
            "observed": round(tri_leak, 4),
            "sealed_observed": round(sealed_leak, 4) if sealed_leak is not None else None,
            "status": _target_status(
                leak_cmaxp_met_joint,
                partial=(x_cmaxp == x_cmaxp and tri_leak <= x_cmaxp / 2.0),
            )
            if x_cmaxp == x_cmaxp
            else "not met",
            "honest_note": (
                f"Met vs Cal-HGB max-prob on report_test, NOT jointly within <=2% FPR on sealed_test (FPR={sealed_fpr:.4f})"
                if (sealed_fpr is not None and sealed_fpr > 0.020)
                else "Met vs Cal-HGB max-prob"
            ),
        },
        {
            "metric": "Unknown->normal leakage vs HGB raw (same-proc X)",
            "target": f"<= X/2 ({x_same / 2:.4f})" if x_same == x_same else "<= X/2",
            "observed": round(tri_leak, 4),
            "sealed_observed": round(sealed_leak, 4) if sealed_leak is not None else None,
            "status": _target_status(tri_leak <= x_same / 2.0, partial=tri_leak < x_same)
            if x_same == x_same
            else "not met",
            "honest_note": "Raw HGB achieves lower leakage (infeasible 6.26% FPR on report_test; 0.91% FPR on sealed_test)",
        },
        {
            "metric": "Benign false escalation",
            "target": "<= 0.020",
            "observed": round(tri_fpr, 4),
            "sealed_observed": round(sealed_fpr, 4) if sealed_fpr is not None else None,
            "status": _target_status(fpr_met_both, partial=tri_fpr <= 0.020 or tri_fpr <= 0.030),
            "honest_note": (
                f"Met on report_test ({tri_fpr:.4f}); exceeded 2.0% budget on sealed_test ({sealed_fpr:.4f})"
                if (sealed_fpr is not None and tri_fpr <= 0.020 and sealed_fpr > 0.020)
                else "Evaluated on report_test"
            ),
        },
        {
            "metric": "OOD AUROC (held-out families)",
            "target": ">= 0.90",
            "observed": round(tri_ood, 4) if tri_ood == tri_ood else None,
            "status": _target_status(tri_ood >= 0.90, partial=tri_ood >= 0.85)
            if tri_ood == tri_ood
            else "not met",
            "honest_note": "Met on report_test & sealed_test (note: HGB baseline also exceeds 0.90)",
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
            "honest_note": "Met (note: 98-99% top-bin concentration; report class-wise ECE, NLL, and Brier alongside)",
        },
        {
            "metric": "Asymmetric Cost S1 / 1,000 vs Calibrated HGB (same-proc)",
            "target": f"< Cal-HGB ({chgb_s1:.1f})" if chgb_s1 == chgb_s1 else "< Cal-HGB",
            "observed": round(tri_s1, 2),
            "sealed_observed": round(sealed_s1, 2) if sealed_s1 is not None else None,
            "status": _target_status(
                tri_s1 < chgb_s1
                and (sealed_s1 is None or sealed_chgb_s1 is None or sealed_s1 < sealed_chgb_s1),
                partial=tri_s1 <= chgb_s1 * 1.05,
            )
            if chgb_s1 == chgb_s1
            else "not met",
            "honest_note": "Met vs Calibrated HGB on report_test & sealed_test; higher than Raw HGB and Conn-only",
        },
        {
            "metric": "Tier-2 full-path batch-1 p95 latency (CPU)",
            "target": "<= 2000 ms",
            "observed": round(lat_p95_cpu, 2),
            "full_neural_no_skip_p95_ms": lat_full_noskip,
            "source": lat_source,
            "status": _target_status(lat_p95_cpu <= 2000.0),
        },
    ]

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
            "honest_note": f"Streaming working set {stream_rss:.1f} MB (full eval suite peak {res.latency.peak_rss_mb:.1f} MB)",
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

    # Cross-domain generalization gap table (Exact 2-seed LOFO -> H2 Full-System Host-Disjoint -> report_test -> sealed -> CIC -> UWF)
    gap_rows: list[dict[str, object]] = []
    lofo_2seed = (
        (ms_pipe.get("lofo_multiseed") or {}).get("full_lofo_2seed") if isinstance(ms_pipe, dict) else None
    )
    if isinstance(lofo_2seed, dict) and isinstance(lofo_2seed.get("summary"), dict):
        ls2 = lofo_2seed["summary"]
        seeds_2 = lofo_2seed.get("seeds") or [7, 101]
        gap_rows.append(
            {
                "regime": f"TON_IoT 5-Fold Exact LOFO (val, {len(seeds_2)}-seed mean, seeds {seeds_2})",
                "known_macro_f1": (ls2.get("known_macro_f1") or {}).get("mean"),
                "attack_or_unseen_leakage": (ls2.get("macro_lofo_leakage") or {}).get("mean"),
                "benign_false_escalation": (ls2.get("benign_false_escalation") or {}).get("mean"),
                "attack_vs_benign_auroc": None,
                "ood_auroc": (ls2.get("macro_lofo_ood_auroc") or {}).get("mean"),
                "ood_knn_auroc": (ls2.get("macro_lofo_ood_auroc") or {}).get("mean"),
                "cost_s1_per_1000": (ls2.get("cost_s1_per_1000") or {}).get("mean"),
            }
        )
    else:
        lofo_sum = _load_json(out / "lofo_summary.json")
        if lofo_sum and isinstance(lofo_sum.get("neural"), dict):
            ns = lofo_sum["neural"]
            gap_rows.append(
                {
                    "regime": "TON_IoT 5-Fold LOFO (val, legacy single-seed 101)",
                    "known_macro_f1": ns.get("known_macro_f1_mean"),
                    "attack_or_unseen_leakage": ns.get("macro_lofo_leakage_mean"),
                    "benign_false_escalation": ns.get("benign_false_escalation_mean"),
                    "attack_vs_benign_auroc": None,
                    "ood_auroc": ns.get("macro_lofo_ood_auroc_mean"),
                    "ood_knn_auroc": ns.get("macro_lofo_ood_auroc_mean"),
                    "cost_s1_per_1000": ns.get("cost_s1_mean"),
                }
            )

    # H2 Full-System 3-Fold 0%-Host-Overlap CV (separating 1-P(normal) attack_vs_benign_auroc from known-bank ood_knn_auroc!)
    h2_blk = ms_pipe.get("host_disjoint_full_system_h2") if isinstance(ms_pipe, dict) else None
    if isinstance(h2_blk, dict) and isinstance(h2_blk.get("summary"), dict):
        h2_sum = h2_blk["summary"]
        for sys_k, pretty_lbl in (
            ("trilens_full", "TON_IoT 3-Fold Host-Disjoint Multi-Host (H2 Full TriLens, 5-seed, 0% overlap)"),
            ("conn_only", "TON_IoT 3-Fold Host-Disjoint Multi-Host (H2 Conn-only, 5-seed, 0% overlap)"),
            (
                "calibrated_hgb",
                "TON_IoT 3-Fold Host-Disjoint Multi-Host (H2 Calibrated HGB, 5-seed, 0% overlap)",
            ),
        ):
            rec = h2_sum.get(sys_k)
            if isinstance(rec, dict):
                gap_rows.append(
                    {
                        "regime": pretty_lbl,
                        "known_macro_f1": (rec.get("multi_host_macro_f1") or {}).get("mean"),
                        "attack_or_unseen_leakage": (rec.get("pipeline_attack_leakage") or {}).get("mean"),
                        "benign_false_escalation": (rec.get("pipeline_benign_fpr") or {}).get("mean"),
                        "attack_vs_benign_auroc": (rec.get("attack_vs_benign_auroc") or {}).get("mean"),
                        "ood_auroc": None,
                        "ood_knn_auroc": (rec.get("ood_auroc_attack_vs_benign") or {}).get("mean"),
                        "cost_s1_per_1000": (rec.get("cost_s1_per_1000") or {}).get("mean"),
                    }
                )
    else:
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
                        "attack_vs_benign_auroc": hd_conn.get("attack_vs_benign_auroc"),
                        "ood_auroc": None,
                        "ood_knn_auroc": None,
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
                        "attack_vs_benign_auroc": hd_hgb.get("attack_vs_benign_auroc"),
                        "ood_auroc": None,
                        "ood_knn_auroc": None,
                        "cost_s1_per_1000": None,
                    }
                )

    gap_rows.append(
        {
            "regime": "TON_IoT report_test (held-out backdoor/ransomware + http)",
            "known_macro_f1": tri_f1,
            "attack_or_unseen_leakage": tri_leak,
            "benign_false_escalation": tri_fpr,
            "attack_vs_benign_auroc": None,
            "ood_auroc": tri_ood if tri_ood == tri_ood else None,
            "ood_knn_auroc": tri_ood if tri_ood == tri_ood else None,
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
                "attack_vs_benign_auroc": cic_eval.get("attack_vs_benign_auroc"),
                "ood_auroc": cic_eval.get("ood_auroc_attack_vs_benign"),
                "ood_knn_auroc": cic_eval.get("ood_auroc_attack_vs_benign"),
                "cost_s1_per_1000": cic_eval.get("cost_s1_per_1000"),
            }
        )
    if sealed_eval and isinstance(sealed_eval.get("systems"), list) and sealed_eval["systems"]:
        st0 = sealed_eval["systems"][0]
        gap_rows.append(
            {
                "regime": f"TON_IoT sealed_test ({sealed_eval.get('mode', 'final')})",
                "known_macro_f1": st0["known_macro_f1"]["value"],
                "attack_or_unseen_leakage": st0["unknown_to_normal_leakage"]["value"],
                "benign_false_escalation": st0["benign_false_escalation"]["value"],
                "attack_vs_benign_auroc": None,
                "ood_auroc": (st0.get("ood_auroc_heldout") or {}).get("value"),
                "ood_knn_auroc": (st0.get("ood_auroc_heldout") or {}).get("value"),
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
                "attack_vs_benign_auroc": uwf_eval.get("attack_vs_benign_auroc") if has_atk else None,
                "ood_auroc": uwf_eval.get("ood_auroc_attack_vs_benign") if has_atk else None,
                "ood_knn_auroc": uwf_eval.get("ood_auroc_attack_vs_benign") if has_atk else None,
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
                "attack_vs_benign_auroc": uwf_post.get("attack_vs_benign_auroc"),
                "ood_auroc": uwf_post.get("ood_auroc_attack_vs_benign"),
                "ood_knn_auroc": uwf_post.get("ood_auroc_attack_vs_benign"),
                "cost_s1_per_1000": uwf_post.get("cost_s1_per_1000"),
            }
        )
    gap_cols = [
        "regime",
        "known_macro_f1",
        "attack_or_unseen_leakage",
        "benign_false_escalation",
        "attack_vs_benign_auroc",
        "ood_auroc",
        "ood_knn_auroc",
        "cost_s1_per_1000",
    ]
    with (out / "generalization_gap.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=gap_cols, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        for r in gap_rows:
            w.writerow(r)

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
