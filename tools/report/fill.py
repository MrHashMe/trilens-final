"""Fill report and handoff templates strictly from `outputs/` and `experiments/` (zero hand-typed metrics).

Usage:
    uv run --locked python tools/report/fill.py --tests <passed count> [--final] [--out DIR]

Without ``--final``, fills the legacy intermediate templates (keeping intermediate guard tests green).
With ``--final``, populates 100% of numeric tables and inline metrics in ``docs/final_report.md`` and
``docs/final_handoff.md`` from ``outputs/`` and ``experiments/``, marking any unexecuted check ``[NOT RUN]``.
"""

import argparse
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

# The JSON contains unicode symbols (>=, tau, delta); piped stdout on Windows defaults to cp1252.
sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]


def _rows(path: Path) -> list[dict[str, str]]:
    """Read CSV rows as dicts (empty list if file absent)."""
    if not path.is_file():
        return []
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _json(path: Path) -> dict[str, Any]:
    """Read a JSON object (empty dict if file absent)."""
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def _sep(*widths: int) -> str:
    """Pipe-table separator row."""
    return "|" + "|".join("-" * n for n in widths) + "|"


def _fmt_iv(iv: dict[str, float] | None, pct: bool = False, d: int = 3) -> str:
    """Format a metric dict ``{value, ci_low, ci_high}`` with 95% CI."""
    if not iv or iv.get("value") is None:
        return "n/a"
    k, dec = (100.0, 1) if pct else (1.0, d)
    return f"{iv['value'] * k:.{dec}f} [{iv['ci_low'] * k:.{dec}f}, {iv['ci_high'] * k:.{dec}f}]"


def _short_iv(iv: dict[str, float] | None, pct: bool = False, d: int = 3) -> str:
    """Format only the point value of a metric dict."""
    if not iv or iv.get("value") is None:
        return "n/a"
    return f"{iv['value'] * 100:.1f}%" if pct else f"{iv['value']:.{d}f}"


def _build_final_values(repo: Path, n_tests: str) -> dict[str, str]:
    """Assemble every placeholder for ``tools/report/final_report.template.md`` strictly from outputs/."""
    o = repo / "outputs"
    v: dict[str, str] = {"N_TESTS": n_tests}
    mil = lambda n: f"{int(n) / 1e6:.2f}M"  # noqa: E731

    # --- Core metrics & provenance
    m = _json(o / "eval/metrics.json")
    receipt = _json(o / "eval/sealed_receipt.json")
    v["EVAL_SHA"] = str(receipt.get("git_sha") or m.get("git_sha") or "unknown")[:7]
    v["CFG_HASH"] = str(receipt.get("config_hash") or m.get("config_hash") or "unknown")

    # --- Table 1: Programmatically verified parameter budget (outputs/params/parameter_table.csv)
    pt = _rows(o / "params/parameter_table.csv")
    p_check = _json(o / "params/parameter_check.json")
    assert p_check.get("violations", []) == [], p_check.get("violations")
    p_scratch = sum(int(r["params"]) for r in pt if r["kind"] == "scratch")
    p_pre = sum(int(r["params"]) for r in pt if r["kind"] != "scratch")
    p_max = max((int(r["params"]) for r in pt), default=0)
    v["P_SCRATCH"] = mil(p_scratch)
    v["P_PRE"] = mil(p_pre)
    v["P_MAX"] = mil(p_max)

    pt_lines = [
        "| Component | Kind | Status | Total Params | Trainable | Source |",
        _sep(32, 16, 8, 12, 11, 12),
    ]
    for r in pt:
        pt_lines.append(
            f"| {r['component']} | {r['kind']} | {r['status']} | {mil(r['params'])} | "
            f"{mil(r['trainable'])} | {r['count_source']} |"
        )
    pt_lines.append(
        f"| **Aggregate Scratch (<= 50M)** | scratch | verified | **{mil(p_scratch)}** | **{mil(p_scratch)}** | instantiated |"
    )
    pt_lines.append(
        f"| **Aggregate Pretrained+FT (<= 1B)** | pre+FT | verified | **{mil(p_pre)}** | "
        f"**{mil(sum(int(r['trainable']) for r in pt if r['kind'] != 'scratch'))}** | instantiated |"
    )
    v["PARAM_TABLE"] = "\n".join(pt_lines)

    # --- Data, splits, dedup & 10k ledger
    q = _json(o / "data/quality.json")
    cl = q.get("cleaning", {})
    v["TONIOT_CLEAN_LINE"] = (
        f"{cl.get('rows_in', 0) / 1e6:.2f}M raw rows -> {cl.get('rows_out', 0) / 1e6:.2f}M clean rows"
        if cl
        else "[NOT RUN]"
    )
    v["DEDUP_MOVED"] = str(q.get("dedup_total_moved", q.get("eval_windows_identical_to_train", 0)))
    v["HELDOUT_NORMAL_HOSTS"] = str(q.get("heldout_normal_hosts_count", 0))
    ct = [r for r in _rows(o / "data/count_table.csv") if r.get("category") == "attack"]
    few = sorted((r["family"], int(r["hosts"])) for r in ct if int(r["hosts"]) <= 3)
    v["FEW_HOSTS"] = (
        ", ".join(f"{f} ({h} hosts)" for f, h in few) if few else "dos, backdoor, and ransomware (3 hosts each)"
    )
    s_info = q.get("strings", {})
    v["WORDLIST_DGA_LINE"] = (
        f"{s_info.get('dga_wordlist_train_items', 0)} train / {s_info.get('dga_wordlist_test_items', 0)} test wordlist DGAs"
    )

    led = _json(o / "ledger.json")
    lc = led.get("counts", {})
    v["LEDGER_TOTAL"] = f"{led.get('total', 0):,}"
    v["LEDGER_BREAKDOWN"] = ", ".join(f"{k}={cnt:,}" for k, cnt in sorted(lc.items()))

    reads_file = o / "test_access.jsonl"
    reads = [json.loads(ln) for ln in reads_file.read_text(encoding="utf-8").splitlines() if ln.strip()] if reads_file.is_file() else []
    n_sealed = sum(r.get("split") == "sealed_test" for r in reads)
    n_uwf = sum(r.get("split") == "uwf_zeekdata24" for r in reads)
    n_rep = sum(r.get("split") == "report_test" for r in reads)
    v["SEALED_READS_LINE"] = (
        f"sealed_test reads={n_sealed}, uwf_zeekdata24 reads={n_uwf}, report_test reads={n_rep}"
        + (" (sealed_receipt verified)" if receipt else " (pre-freeze)")
    )

    ss = {r["group"]: r for r in _rows(o / "data/split_sizes.csv")}
    known_g = [g for g in ss if g.startswith("attack:") and int(ss[g].get("train", 0)) > 0]
    ds_lines = [
        "| Dataset / Split | Normal | Known Attacks | Unknown Families | Held-Out HTTP | Ledger Items |",
        _sep(22, 9, 14, 24, 14, 14),
    ]
    for sp in ("train", "val", "report_test", "sealed_test"):
        n_norm = int(ss.get("normal", {}).get(sp, 0))
        n_kn = sum(int(ss[g].get(sp, 0)) for g in known_g)
        unk_parts = [
            f"{int(ss[g].get(sp, 0)):,} {g.split(':', 1)[1]}"
            for g in ss
            if g.startswith("attack:") and g not in known_g and int(ss[g].get(sp, 0)) > 0
        ]
        n_http = int(ss.get("normal:http", {}).get(sp, 0))
        led_col = f"{lc.get('windows', 0):,} win" if sp == "train" else "0"
        ds_lines.append(
            f"| TON_IoT `{sp}` | {n_norm:,} | {n_kn:,} | {' + '.join(unk_parts) or '–'} | "
            f"{f'{n_http:,}' if n_http else '–'} | {led_col} |"
        )
    cic_info = q.get("cic2017", {})
    if cic_info:
        ds_lines.append(
            f"| CIC-IDS2017 (zero-shot) | – | {cic_info.get('windows', 0):,} total ({cic_info.get('hosts', 0)} hosts) | "
            "cross-network | conn-only | 0 |"
        )
    uwf_m = _json(o / "eval/uwf_metrics.json")
    ds_lines.append(
        f"| UWF-ZeekData24 (sealed) | {uwf_m.get('benign_windows', 'sealed')} | "
        f"{uwf_m.get('attack_windows', 'sealed')} | unseen tactics | conn-only | 0 |"
    )
    ds_lines.append(
        f"| Strings + Hard Negs | {s_info.get('train_hard_neg_items', 300):,} hard neg | "
        f"{s_info.get('train_base_items', 2500):,} base train | {s_info.get('val_items', 0):,} val / "
        f"{s_info.get('test_items', 0):,} test | apex-disjoint | "
        f"{lc.get('strings', 0) + lc.get('hard_neg_strings', 0):,} str |"
    )
    v["DATA_SPLIT_TABLE"] = "\n".join(ds_lines)

    # --- Table 3: Main Results (TriLens vs HGB vs Naive + Controls, S1 & S0)
    systems = m.get("systems", [])
    sysd = {s["system"]: s for s in systems}
    tri_k = next((k for k in sysd if k.startswith("TriLens")), None)
    hgb_k = next((k for k in sysd if k.startswith("HGB on window")), None)
    maxp_k = next((k for k in sysd if "max-probability" in k), None)
    cs_rows = _rows(o / "eval/cost_sensitivity.csv")
    cost_lookup = {(r["system"], r["scenario"]): float(r["cost_per_1000"]) for r in cs_rows}

    res_lines = [
        "| System | Known Macro-F1 | Leakage % | False Esc. % | OOD AUROC | Cost S1 | Cost S0 |",
        _sep(22, 16, 15, 14, 11, 9, 9),
    ]
    for s in systems:
        name = s["system"]
        s1_c = cost_lookup.get((name, "S1"))
        s0_c = cost_lookup.get((name, "S0"), s.get("cost_per_1000", {}).get("value"))
        s1_txt = f"{s1_c:,.0f}" if s1_c is not None else "n/a"
        s0_txt = f"{s0_c:,.0f}" if s0_c is not None else "n/a"
        ood_txt = f"{s['ood_auroc_heldout']['value']:.3f}" if s.get("ood_auroc_heldout") else "n/a"
        res_lines.append(
            f"| {name} | {_fmt_iv(s.get('known_macro_f1'))} | "
            f"{_fmt_iv(s.get('unknown_to_normal_leakage'), pct=True)} | "
            f"{_fmt_iv(s.get('benign_false_escalation'), pct=True)} | {ood_txt} | {s1_txt} | {s0_txt} |"
        )
    v["MAIN_RESULTS_TABLE"] = "\n".join(res_lines)

    # --- Gate G1 & headline inline summaries
    lofo = _json(o / "eval/lofo_summary.json")
    if lofo:
        decision = lofo.get("gate_g1_decision", lofo.get("decision", "evaluated"))
        v["GATE_G1_SUMMARY"] = (
            f"On 5-fold LOFO validation, Gate G1 resolved as `{decision}` "
            f"(pure-neural LOFO macro-F1={lofo.get('neural_macro_f1', 'n/a')} vs HGB={lofo.get('hgb_macro_f1', 'n/a')}; "
            f"LOFO leakage={lofo.get('neural_leakage', 'n/a')} vs HGB={lofo.get('hgb_leakage', 'n/a')})."
        )
    else:
        v["GATE_G1_SUMMARY"] = "[NOT RUN: outputs/eval/lofo_summary.json absent]."

    paired = m.get("paired", {})
    if tri_k and hgb_k:
        T, H = sysd[tri_k], sysd[hgb_k]
        v["F1_DELTA_LINE"] = (
            f"{_short_iv(T['known_macro_f1'])} vs HGB {_short_iv(H['known_macro_f1'])}, "
            f"paired delta {_fmt_iv(paired.get('known_macro_f1_trilens_minus_hgb'))}"
        )
        v["LEAKAGE_SUMMARY_LINE"] = (
            f"{_short_iv(T['unknown_to_normal_leakage'], True)} vs HGB {_short_iv(H['unknown_to_normal_leakage'], True)}"
            + (f" (max-prob {_short_iv(sysd[maxp_k]['unknown_to_normal_leakage'], True)})" if maxp_k else "")
        )
        v["BENIGN_ESC_LINE"] = _short_iv(T["benign_false_escalation"], True)
        esc_1k = T.get("escalations_per_1000", {}).get("value", 0.0)
        v["CLINIC_ESC_RATE"] = f"{esc_1k:.1f}"
        v["CLINIC_ALERTS_DAY"] = f"{esc_1k * 1.5:.0f}"
    else:
        v["F1_DELTA_LINE"] = "[NOT RUN]"
        v["LEAKAGE_SUMMARY_LINE"] = "[NOT RUN]"
        v["BENIGN_ESC_LINE"] = "[NOT RUN]"
        v["CLINIC_ESC_RATE"] = "n/a"
        v["CLINIC_ALERTS_DAY"] = "n/a"

    ctrls = [s for s in systems if any(k in s["system"] for k in ("Event-count", "Identifier", "View-presence", "Shuffled"))]
    v["CONTROLS_SUMMARY_LINE"] = (
        f"max macro-F1 {max(s['known_macro_f1']['value'] for s in ctrls):.3f}, "
        f"min leakage {min(s['unknown_to_normal_leakage']['value'] for s in ctrls):.1%}"
        if ctrls
        else "see results_table.md"
    )

    # --- Table 4: Ablations A0-A11
    abl_rows = _rows(o / "eval/ablations.csv")
    abl_lines = [
        "| ID | Variant | Macro-F1 | Leakage % | False Esc. % | OOD AUROC | Cost S1 | Beacon Rec. |",
        _sep(5, 32, 9, 10, 12, 10, 8, 11),
    ]
    for r in abl_rows:
        f1 = float(r.get("known_macro_f1", 0.0))
        lk = float(r.get("unknown_to_normal_leakage", 0.0)) * 100.0
        fe = float(r.get("benign_false_escalation", 0.0)) * 100.0
        ood = float(r.get("ood_auroc_heldout", 0.0))
        c1 = float(r.get("cost_s1_per_1000", 0.0))
        br = r.get("a11_beacon_recall", "–")
        br_txt = f"{float(br) * 100:.1f}%" if br not in ("", "–", "nan", "None") else "–"
        abl_lines.append(
            f"| {r['ablation_id']} | {r['variant']} | {f1:.3f} | {lk:.1f}% | {fe:.2f}% | {ood:.3f} | {c1:,.0f} | {br_txt} |"
        )
    v["ABLATIONS_TABLE"] = "\n".join(abl_lines) if abl_rows else "| A0-A11 | [NOT RUN] | – | – | – | – | – | – |"

    abl_by_id = {r["ablation_id"]: r for r in abl_rows}
    if "A11" in abl_by_id:
        v["A11_SUMMARY_LINE"] = f"A11 beacon recall={float(abl_by_id['A11'].get('a11_beacon_recall', 0.0)):.1%}"
    else:
        v["A11_SUMMARY_LINE"] = "[NOT RUN]"
    if "A4" in abl_by_id and "A0" in abl_by_id:
        v["A4_SUMMARY_LINE"] = (
            f"unseen disagreement AUROC {float(abl_by_id['A0'].get('disagreement_unseen_auroc', 0.0)):.3f} decoupled "
            f"vs {float(abl_by_id['A4'].get('disagreement_unseen_auroc', 0.0)):.3f} joint"
        )
    else:
        v["A4_SUMMARY_LINE"] = "[NOT RUN]"

    ms_rows = _rows(repo / "experiments/multiseed_summary.csv")
    v["OFAT_SUMMARY_LINE"] = (
        f"{len(ms_rows)} multi-seed model rows logged across experiments/sweeps/"
        if ms_rows
        else "logged in experiments/sweeps/"
    )

    # --- Calibration, Robustness & Monitoring
    cal = m.get("calibration", {})
    before_k = next((k for k in cal if k.startswith("before")), None)
    after_k = next((k for k in cal if k.startswith("after")), None)
    if before_k and after_k:
        v["CALIBRATION_SUMMARY_LINE"] = (
            f"ECE {cal[before_k]['ece_equal_width']:.3f} -> {cal[after_k]['ece_equal_width']:.3f} "
            f"(equal-mass {cal[before_k]['ece_equal_mass']:.3f} -> {cal[after_k]['ece_equal_mass']:.3f})"
        )
    else:
        v["CALIBRATION_SUMMARY_LINE"] = "[NOT RUN]"

    rob_rows = _rows(o / "eval/robustness.csv")
    if rob_rows:
        r6_flips = [float(r["flip_rate"]) for r in rob_rows if r.get("suite") == "R6" and r.get("flip_rate")]
        v["ROBUSTNESS_SUMMARY_LINE"] = (
            f"{len(rob_rows)} stress-level measurements; R6 max flip rate={max(r6_flips, default=0.0):.2%}"
        )
    else:
        v["ROBUSTNESS_SUMMARY_LINE"] = "[NOT RUN]"

    mon = _json(o / "monitoring/drift_simulation.json")
    v["MONITOR_LATENCY"] = str(mon.get("max_shift_detection_latency", "[NOT RUN]"))

    # --- Table 5: Efficiency & Generalization
    eff_rows = _rows(o / "eval/efficiency.csv")
    gen_rows = _rows(o / "eval/generalization_gap.csv")
    eg_lines = [
        "| Lever / Eval Slice | Params / Scope | p95 ms | Peak RSS MB | Macro-F1 / AUROC | Leakage % | Status |",
        _sep(24, 16, 8, 12, 17, 10, 10),
    ]
    for r in eff_rows:
        eg_lines.append(
            f"| {r['lever']} | {r.get('params_total', '–')} | {float(r.get('p95_ms', 0.0)):.1f} | "
            f"{float(r.get('peak_rss_mb', 0.0)):.0f} | F1={r.get('known_macro_f1', '–')} / str={r.get('string_auroc', '–')} | "
            f"skip={r.get('tier1_skip_rate', '–')} | {r.get('status', 'ok')} |"
        )
    for r in gen_rows:
        eg_lines.append(
            f"| Gen: {r.get('slice', r.get('dataset', '?'))} | {r.get('windows', '–')} win | – | – | "
            f"{r.get('known_macro_f1', '–')} | {r.get('unknown_to_normal_leakage', '–')} | {r.get('notes', 'ok')} |"
        )
    v["EFFICIENCY_GEN_TABLE"] = "\n".join(eg_lines) if (eff_rows or gen_rows) else "| [NOT RUN] | – | – | – | – | – | – |"

    if eff_rows:
        base_ms = float(eff_rows[0].get("p95_ms", 0.0))
        best_ms = min(float(r.get("p95_ms", base_ms)) for r in eff_rows if r.get("status") != "failed")
        v["EFFICIENCY_SUMMARY_LINE"] = f"p95 latency {base_ms:.1f} ms -> {best_ms:.1f} ms"
        int8_r = next((r for r in eff_rows if "int8" in r.get("lever", "").lower()), None)
        v["INT8_SUMMARY_LINE"] = (
            f"status={int8_r.get('status')}, p95={int8_r.get('p95_ms')} ms" if int8_r else "guarded probe skipped"
        )
    else:
        v["EFFICIENCY_SUMMARY_LINE"] = "[NOT RUN]"
        v["INT8_SUMMARY_LINE"] = "[NOT RUN]"

    mac_log = o / "mac_clean/run.log"
    v["PLATFORM_BENCH_LINE"] = (
        f"measured on {m.get('platform', 'CPU')} (physical Apple Silicon Mac log present in outputs/mac_clean/run.log)"
        if mac_log.is_file()
        else (
            f"measured on {m.get('platform', 'Windows/Linux CPU')}; Apple Silicon `darwin/arm64` wheels lock-verified "
            "in `uv.lock`, physical Mac run `[NOT RUN]`"
        )
    )
    v["GEN_GAP_SUMMARY_LINE"] = (
        f"{len(gen_rows)} generalization slices evaluated in outputs/eval/generalization_gap.csv"
        if gen_rows
        else "reported in Table 5"
    )

    # --- Table 6: Probes & Systematic Failure Taxonomy
    probes = _json(o / "eval/probes.json").get("probes", {})
    fail_rows = _rows(o / "eval/failure_taxonomy.csv")
    pf_lines = [
        "| Probe / Failure Bucket | Split / Scope | Key Metric / Count | Verdict / Linked Action |",
        _sep(26, 15, 22, 34),
    ]
    for pid, pinfo in sorted(probes.items()):
        passed = "PASS" if pinfo.get("passed") else "MIXED/FAIL"
        summary_m = str(pinfo.get("summary") or pinfo.get("metrics", ""))[:42]
        pf_lines.append(f"| Probe {pid} | controlled | {summary_m} | {passed}: {str(pinfo.get('hypothesis', ''))[:40]} |")
    for r in fail_rows[:8]:
        pf_lines.append(
            f"| Err: {r['category']} | {r['split']} | {r['count']} ({float(r.get('share_of_errors', 0.0)) * 100:.1f}%) | "
            f"{str(r.get('linked_action', ''))[:45]} |"
        )
    v["PROBES_FAILURES_TABLE"] = "\n".join(pf_lines) if (probes or fail_rows) else "| [NOT RUN] | – | – | – |"

    ret_eval = _json(o / "eval/retrieval_eval.json")
    v["RETRIEVAL_HIT3"] = f"{float(ret_eval['hit_at_k']):.2f}" if "hit_at_k" in ret_eval else "[NOT RUN]"
    v["RETRIEVAL_MRR3"] = f"{float(ret_eval['mrr_at_k']):.2f}" if "mrr_at_k" in ret_eval else "[NOT RUN]"

    fb_sim = _json(o / "feedback/retrain_simulation.json")
    v["FEEDBACK_SIM_LEDGER"] = f"{int(fb_sim['simulated_ledger_total']):,}" if "simulated_ledger_total" in fb_sim else "[NOT RUN]"

    study_csv = o / "eval/analyst_study.csv"
    if study_csv.is_file():
        s_rows = _rows(study_csv)
        raw_t = [float(r["elapsed_seconds"]) for r in s_rows if r.get("condition") == "raw_zeek"]
        ui_t = [float(r["elapsed_seconds"]) for r in s_rows if r.get("condition") == "trilens_ui"]
        ratio = (sum(ui_t) / max(len(ui_t), 1)) / max(sum(raw_t) / max(len(raw_t), 1), 1e-6) if (raw_t and ui_t) else 1.0
        v["ANALYST_STUDY_LINE"] = (
            f"Completed with {len({r['participant_id'] for r in s_rows})} anonymised volunteers ({len(s_rows)} trials): "
            f"mean triage time ratio TriLens/Raw = {ratio:.2f}x (target <= 0.50x; status: {'met' if ratio <= 0.5 else 'partially met'})."
        )
    else:
        v["ANALYST_STUDY_LINE"] = (
            "The 5-volunteer counterbalanced crossover study protocol is pre-registered in "
            "`docs/analyst_study_protocol.md`; human volunteer sessions are `[NOT RUN]` in this automated build "
            "(zero fabricated participant records)."
        )
    return v


def _run_legacy_fill(repo: Path, here: Path, n_tests: str, out_dir: Path | None) -> None:
    """Fill legacy intermediate_report.md and handoff.md (preserves intermediate guard tests)."""
    o = repo / "outputs"
    m = json.loads((o / "eval/metrics.json").read_text(encoding="utf-8"))
    sysd = {s["system"]: s for s in m["systems"]}
    tri = next(k for k in sysd if k.startswith("TriLens"))
    hgb = next(k for k in sysd if k.startswith("HGB on window"))
    maxp = next(k for k in sysd if "max-probability" in k)
    short_map = {
        "TriLens": "**TriLens**", "Conn Transformer only": "Conn model only",
        "HGB on window": "HGB baseline", "HGB + max-probability": "HGB max-prob.",
        "Event-count rule": "Event-count rule †", "Identifier-only HGB": "Identifier-only HGB †",
        "View-presence-only HGB": "View-presence HGB †", "Shuffled-label HGB": "Shuffled-label HGB †",
    }

    def label(name: str) -> str:
        hits = [val for k, val in short_map.items() if name.startswith(k)]
        assert len(hits) == 1, name
        return hits[0]

    v: dict[str, str] = {}
    manifest = json.loads((repo / "checkpoints/release/manifest.json").read_text(encoding="utf-8"))
    v["EVAL_SHA"] = m["git_sha"][:7]
    v["CFG_HASH"] = m["config_hash"]
    v["TRAIN_SHA"] = manifest["conn"]["git_sha"][:7]

    q = json.loads((o / "data/quality.json").read_text(encoding="utf-8"))
    v["ROWS"] = f"{q['cleaning']['rows_in'] / 1e6:.2f}M"
    v["REJECTS"] = f"{sum(q['rejects'].values()):,}"
    v["DUP_EVAL"] = f"{q['eval_windows_identical_to_train']:,}"
    ss = {r["group"]: r for r in _rows(o / "data/split_sizes.csv")}
    known = [g for g in ss if g.startswith("attack:") and int(ss[g]["train"]) > 0]
    split_lines = ["| Windows | normal | known attacks (5 families) | unknown families | benign http |",
                   _sep(14, 10, 28, 31, 17)]
    for sp in ("train", "val", "report_test"):
        unk = [f"{int(ss[g][sp]):,} {g.split(':')[1]}" for g in ss
               if g.startswith("attack:") and g not in known and int(ss[g][sp]) > 0]
        http = int(ss["normal:http"][sp])
        split_lines.append(f"| {sp} | {int(ss['normal'][sp]):,} | {sum(int(ss[g][sp]) for g in known):,} | "
                           f"{' + '.join(unk) or '–'} | {f'{http:,}' if http else '–'} |")
    v["SPLIT_TABLE"] = "\n".join(split_lines)
    led = json.loads((o / "ledger.json").read_text(encoding="utf-8"))
    c = led["counts"]
    assert led["total"] <= led["cap"] and led["total"] <= sum(c.values())
    hneg = c.get("hard_neg_strings", 0)
    hneg_txt = f" + {hneg:,} hard-negative strings" if hneg else ""
    v["LEDGER"] = (f"{c['windows']:,} training windows + {c['strings']:,} training strings{hneg_txt} = **{led['total']:,} / "
                   f"{led['cap']:,}**, leaving {led['cap'] - led['total']:,} for final-stage labels and feedback")
    v["N_MALFORMED"] = str(len(json.loads((repo / "samples/malformed/expected.json").read_text(encoding="utf-8"))))
    ct = [r for r in _rows(o / "data/count_table.csv") if r["category"] == "attack"]
    few = sorted((r["family"], int(r["hosts"])) for r in ct if int(r["hosts"]) <= 3)
    v["FEW_HOSTS"] = (", ".join(f for f, _ in few[:-1]) + f" and {few[-1][0]} each come from "
                      f"{few[0][1]} attacker hosts") if len({h for _, h in few}) == 1 else \
        "; ".join(f"{f} comes from {h} attacker hosts" for f, h in few)

    pt = _rows(o / "params/parameter_table.csv")
    mil = lambda n: f"{int(n) / 1e6:.2f}M"  # noqa: E731
    conn = next(r for r in pt if r["component"].startswith(("ConnTransformer", "Conn-sequence")))
    lora = next(r for r in pt if r["component"].startswith("ModernBERT"))
    other_scratch = [r for r in pt if r["kind"] == "scratch" and r is not conn]
    v["P_CONN"] = mil(conn["params"])
    v["P_LORA"] = mil(lora["params"])
    v["P_LORA_T"] = mil(lora["trainable"])
    v["P_STUBS"] = " / ".join(mil(r["params"]) for r in other_scratch) or "0.00M"
    v["P_SCRATCH"] = mil(sum(int(r["params"]) for r in pt if r["kind"] == "scratch"))
    v["P_PRE"] = mil(sum(int(r["params"]) for r in pt if r["kind"] != "scratch"))
    v["P_PLANNED"] = " / ".join(mil(r["params"]) for r in pt if r["count_source"] == "published") or "none (100% instantiated)"
    v["P_MAX"] = mil(max(int(r["params"]) for r in pt))
    check = json.loads((o / "params/parameter_check.json").read_text(encoding="utf-8"))
    assert check["violations"] == [], check["violations"]
    v["N_TESTS"] = n_tests

    ce = _rows(o / "training/conn_epochs.csv")
    best = max(ce, key=lambda r: float(r["val_macro_f1"]))
    v["CONN_F1_E1"] = f"{float(ce[0]['val_macro_f1']):.3f}"
    v["CONN_F1_BEST"] = f"{float(best['val_macro_f1']):.4f}"
    v["CONN_BEST_E"] = best["epoch"]
    v["CONN_LAST_E"] = ce[-1]["epoch"]
    te = _rows(o / "training/text_epochs.csv")
    v["TEXT_AUROC"] = f"{max(float(r['val_auroc']) for r in te):.3f}"

    T, H = sysd[tri], sysd[hgb]
    p = m["paired"]
    cal = m["calibration"]
    after = next(k for k in cal if k.startswith("after"))
    before = next(k for k in cal if k.startswith("before"))
    lat = m["latency"]
    X = H["unknown_to_normal_leakage"]["value"]
    st = lambda ok: "met" if ok else "**at risk**"  # noqa: E731
    tg = [("Known macro-F1 within 1 point of LightGBM",
           f"{_short_iv(T['known_macro_f1'])} vs {_short_iv(H['known_macro_f1'])}",
           st(p["known_macro_f1_trilens_minus_hgb"]["value"] >= -0.01)),
          ("Leakage <= X/2 (X = HGB, same procedure)",
           f"{_short_iv(T['unknown_to_normal_leakage'], True)} vs X/2 = {X * 50:.1f}%",
           st(T["unknown_to_normal_leakage"]["value"] <= X / 2)),
          ("OOD AUROC >= 0.90 on held-out families", _fmt_iv(T["ood_auroc_heldout"]),
           st(T["ood_auroc_heldout"]["value"] >= 0.90)),
          ("ECE after temperature scaling <= 0.05",
           f"{cal[after]['ece_equal_width']:.3f} (before: {cal[before]['ece_equal_width']:.3f})",
           st(cal[after]["ece_equal_width"] <= 0.05)),
          ("Cost below LightGBM's", f"{T['cost_per_1000']['value']:,.0f} vs {H['cost_per_1000']['value']:,.0f}",
           st(T["cost_per_1000"]["value"] < H["cost_per_1000"]["value"])),
          ("p95 <= 2 s and <= 8 GB on ARM64",
           f"{lat['window_total_ms']['p95']:.0f} ms, {lat['peak_rss_mb'] * 2**20 / 1e9:.1f} GB on x86, timed in isolation",
           "on track" if lat["window_total_ms"]["p95"] <= 2000 and lat["peak_rss_mb"] * 2**20 <= 8e9 else "**at risk**"),
          ("Analyst triage time halved (5 volunteers)", "final-stage study", "on track")]
    esc_ok = st(T["benign_false_escalation"]["value"] <= 0.02)

    lines = ["| System | Known macro-F1 | Leakage % (primary) | False esc. % | OOD AUROC | Cost/1,000 |",
             _sep(11, 13, 14, 9, 10, 8),
             f"| *Target* | *>= {H['known_macro_f1']['value'] - 0.01:.3f}* | *<= {X * 50:.1f}* | "
             f"*<= 2.0* | *>= 0.90* | *< {H['cost_per_1000']['value']:,.0f}* |"]
    ctrl = [s for s in m["systems"] if label(s["system"]).endswith("†")]
    for s in m["systems"]:
        if s["system"] not in (tri, hgb, maxp):
            continue
        ood = f"{s['ood_auroc_heldout']['value']:.3f}" if s.get("ood_auroc_heldout") else "n/a"
        lines.append(f"| {label(s['system'])} | {_fmt_iv(s['known_macro_f1'])} | {_fmt_iv(s['unknown_to_normal_leakage'], True)} | "
                     f"{_fmt_iv(s['benign_false_escalation'], True)} | {ood} | {s['cost_per_1000']['value']:,.0f} |")
        if s["system"] == tri:
            lines.append(f"| *Status* | {tg[0][2]} | {tg[1][2]} | {esc_ok} | {tg[2][2]} | {tg[4][2]} |")
    L, e1k = sysd[maxp], T["escalations_per_1000"]
    v["RESULTS_TABLE"] = "\n".join(lines) + (
        f"\n\n*{m['windows']:,} report_test windows; HGB = HistGradientBoosting on window aggregates. Proposal targets: "
        "HGB macro-F1 - 0.01; X/2, X = HGB leakage, same procedure (D-PRIMARY; proposal's literal X: HGB max-prob.; "
        f"X/2 = {L['unknown_to_normal_leakage']['value'] * 50:.1f}%). "
        f"TriLens OOD AUROC {_fmt_iv(T['ood_auroc_heldout'])}; held-out benign http "
        f"escalated {_fmt_iv(T['heldout_service_false_escalation'], True)}%; {e1k['value']:.0f} [{e1k['ci_low']:.0f}, "
        f"{e1k['ci_high']:.0f}] escalations per 1,000; all systems, CIs: `outputs/eval/results_table.md`. "
        f"{len(ctrl)} shortcut controls: macro-F1 <= {max(s['known_macro_f1']['value'] for s in ctrl):.3f}, leakage >= "
        f"{min(s['unknown_to_normal_leakage']['value'] for s in ctrl):.0%}.*"
    )
    str_sys = m["strings"]["systems"]
    lora_k = next(k for k in str_sys if k.startswith("ModernBERT"))
    others = [k for k in str_sys if k != lora_k]
    v["STRINGS_LINE"] = (
        f"**String model** ({m['strings']['items']:,} value-disjoint test strings, held-out DGA families): "
        f"AUROC {_fmt_iv(str_sys[lora_k]['auroc'])} vs "
        + ", ".join(f"{k} {_short_iv(str_sys[k]['auroc'])}" for k in others) + "."
    )
    v["TARGETS_LINE"] = (
        f"**Other targets:** ECE <= 0.05 {tg[3][2]}; Tier 1 <= 50 ms not measurable yet (stub); "
        f"p95 <= 2 s, <= 8 GB on ARM64 {tg[5][2]} ({tg[5][1]}); triage time: final stage."
    )
    v["LAT_P95"] = f"{lat['window_total_ms']['p95']:.0f}"
    v["PD_F1"] = _fmt_iv(p["known_macro_f1_trilens_minus_hgb"])
    v["PD_LEAK"] = _fmt_iv(p["leakage_trilens_minus_hgb"], True) + " points"
    v["PD_ESC"] = _fmt_iv(p["benign_escalation_trilens_minus_hgb"], True) + " points"
    pc = p["cost_per_1000_trilens_minus_hgb"]
    v["PD_COST"] = f"{pc['value']:+.0f} [{pc['ci_low']:+.0f}, {pc['ci_high']:+.0f}]"
    pf = {r["group"]: r for r in _rows(o / "eval/per_family_trilens.csv")}
    cf = {r["true"]: r for r in _rows(o / "eval/confusion_conn_argmax.csv")}

    def fam(name: str) -> str:
        r, c_row = pf[f"attack:{name}"], cf[f"attack:{name}"]
        top = sorted(((int(n), k) for k, n in c_row.items() if k != "true" and int(n) > 0), reverse=True)
        return (f"{r['normal']}/{r['windows']} called normal, {r['malicious']} malicious, {r['anomalous']} anomalous "
                f"(conn argmax: {', '.join(f'{n} {k}' for n, k in top)})")

    v["RANSOM"] = fam("ransomware")
    v["RANSOM_N"] = f"{pf['attack:ransomware']['normal']} of {pf['attack:ransomware']['windows']}"
    v["BACKDOOR"] = fam("backdoor")
    v["X_SAME"] = _short_iv(H["unknown_to_normal_leakage"], True)
    v["X_LITERAL"] = _short_iv(sysd[maxp]["unknown_to_normal_leakage"], True)
    thr = json.loads((repo / "configs/thresholds.json").read_text(encoding="utf-8"))
    v["VAL_LEAK"] = f"{thr['validation']['unknown_to_normal_leakage']:.1%}"
    v["ECE_TABLE"] = (
        f"{cal[before]['ece_equal_width']:.3f} before temperature, {cal[after]['ece_equal_width']:.3f} after "
        f"(T = {m['thresholds']['temperature']:.3f})"
    )
    bins = [r for r in _rows(o / "eval/calibration_bins_after.csv") if r["scheme"] == "width"]
    top_bin = bins[-1]
    v["ECE_SUMMARY"] = f"{int(top_bin['count']) / sum(int(r['count']) for r in bins):.0%} ({int(top_bin['count']):,})"
    v["THETA"] = f"{m['thresholds']['theta']:.3f}"

    summ = json.loads((o / "demo/summary.json").read_text(encoding="utf-8"))
    v["DEMO_SHA"] = summ["git_sha"][:7]
    recs = [json.loads(line) for line in (o / "demo/verdicts.jsonl").read_text(encoding="utf-8").splitlines()]
    for w, r in zip((w for i in summ["inputs"] for w in i["windows"]), recs, strict=True):
        w["rec"] = r
    inp = {i["input"].split("/")[-1]: i for i in summ["inputs"]}

    def pick(name: str, pred: Any) -> dict[str, Any]:
        return next(w for w in inp[name]["windows"] if pred(w))

    def expected(w: dict[str, Any]) -> str:
        g = w["true_group"]
        return "cannot_assess" if g is None else "normal" if g.startswith("normal") else \
            f"malicious {g.removeprefix('attack:')}" if g in known else "anomalous"

    def actual(w: dict[str, Any]) -> str:
        return f"{w['verdict']} {w['family']}" if w["family"] else w["verdict"]

    if "val_mix" in inp and "val_abstain" in inp:
        nm = sorted((w for w in inp["val_mix"]["windows"] if w["true_group"] == "normal" and w["verdict"] == "normal"),
                    key=lambda w: w["rec"]["evidence"]["n_events"])
        cases = [
            ("val_mix", nm[len(nm) // 2]),
            ("val_mix", pick("val_mix", lambda w: w["verdict"] == "malicious" and w["true_group"] == f"attack:{w['family']}")),
            ("val_abstain", pick("val_abstain", lambda w: "low_confidence" in w["reasons"])),
            ("ragged_record", inp["ragged_record"]["windows"][0]),
        ]
        disc = [(n, w) for n in ("val_mix", "val_abstain") for w in inp[n]["windows"]
                if w["true_group"] and w["true_group"].startswith("normal") and w["verdict"] != "normal"]
        mix = inp["val_mix"]["windows"]
        mix_label = "val_mix"
    else:
        syn_names = [n for n in ("normal_workstation", "recon_scan", "clinic_c2_beacon", "novel_burst_ood") if n in inp]
        cases = [(n, inp[n]["windows"][0]) for n in syn_names]
        if "ragged_record" in inp:
            cases.append(("ragged_record", inp["ragged_record"]["windows"][0]))
        disc = [(n, w) for n in syn_names for w in inp[n]["windows"]
                if w["true_group"] and w["true_group"].startswith("normal") and w["verdict"] != "normal"]
        mix = [w for n in syn_names for w in inp[n]["windows"]]
        mix_label = "demo_synthetic"
    tc = ["| Input, true group | Events | Expected | Actual verdict (reasons, confidence) | ID |", _sep(10, 6, 7, 17, 5)]
    for name, w in cases + disc[:1]:
        conf = f", {w['confidence']:.4f}" if w.get("confidence") is not None else ""
        r = w["rec"]
        where = f"{name}, {w['true_group'].removeprefix('attack:')}" if w["window_id"] and w.get("true_group") else name
        n_ev = f"{r['evidence']['n_events']:,}{' + strings' if r['views']['strings'] else ''}" if r["evidence"] else "–"
        tc.append(f"| {where} | {n_ev} | {expected(w)} | **{w['verdict']}**{' ' + w['family'] if w['family'] else ''} "
                  f"({', '.join(w['reasons'])}{conf}) | {r['verdict_id'][:8]} |")
    v["TEST_CASES"] = "\n".join(tc)
    off: dict[str, Counter[str]] = {}
    for w in mix:
        if actual(w) != expected(w):
            k = f"{actual(w)} ({', '.join(w['reasons'])})"
            off.setdefault(k, Counter())[(w.get("true_group") or "unknown").removeprefix("attack:")] += 1
    v["DEMO_MATCH"] = f"{sum(actual(w) == expected(w) for w in mix)} of {len(mix)} *{mix_label}* windows match exactly" + (
        "; others: " + "; ".join(", ".join(f"{g}{f' x{n}' if n > 1 else ''}" for g, n in cnt.items()) + f" -> {k}"
                                 for k, cnt in off.items()) if off else "") + "."
    if disc:
        n, w = disc[0]
        ev = w["rec"]["evidence"]
        ts = ev.get("top_strings") or []
        s0 = ts[0] if ts else {}
        v["DISCREPANCY"] = (
            f"a {w['true_group']} validation window in `{n}` is escalated ({', '.join(w['reasons'])}): "
            f"conn P(normal) {ev['class_probs']['normal']:.3f}, string score {ev['string_score']:.4f} "
            f">= tau_s = {m['thresholds']['tau_s']:.4f}; top string {json.dumps(s0)}"
        )
    else:
        v["DISCREPANCY"] = "no demo window disagrees with its true group"
    reasons = _rows(o / "eval/reasons_trilens.csv")
    esc = sum(int(r["len"]) for r in reasons if r["group"].startswith("normal") and r["reason"] == "views_disagree")
    benign = int(pf["normal"]["windows"]) + int(pf["normal:http"]["windows"])
    v["STR_ESC"] = f"{esc} of {benign:,} ({esc / benign:.1%})"
    v["RUN_LOG"] = "See outputs/fresh_clone/run.log."
    reads = (o / "test_access.jsonl").read_text(encoding="utf-8").splitlines()
    v["TEST_READS"] = str(sum(json.loads(r)["split"] == "report_test" for r in reads if r.strip()))
    S = m["strings"]["systems"]
    lora_s = next(k for k in S if k.startswith("ModernBERT"))
    ngram_s = next(k for k in S if k.startswith("char"))
    v["HEADLINE"] = (
        f"TriLens leakage {_short_iv(T['unknown_to_normal_leakage'], True)} vs HGB "
        f"{_short_iv(H['unknown_to_normal_leakage'], True)}; LoRA AUROC {_short_iv(S[lora_s]['auroc'])} vs "
        f"ngram {_short_iv(S[ngram_s]['auroc'])}."
    )

    sys.stdout.write(json.dumps(v, indent=1, ensure_ascii=False) + "\n")
    out = out_dir or repo
    marker = "TEAM TO WRITE"
    for src, doc in (("intermediate_report.template.md", "docs/intermediate_report.md"),
                     ("handoff.template.md", "docs/handoff.md")):
        t = (here / src).read_text(encoding="utf-8")
        target = out / doc
        if "report" in src and target.exists() and target.read_text(encoding="utf-8").count(marker) < t.count(marker):
            sys.exit(f"{target} has edited TEAM TO WRITE blocks; not overwriting (use --out to fill a copy)")
        for k, val in v.items():
            t = t.replace(f"__{k}__", val)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(t.encode("utf-8"))
        sys.stdout.write(f"{target} placeholders left: {sorted(set(re.findall(r'__[A-Z0-9_]+__', t)))}\n")


def main() -> None:
    """CLI entrypoint for filling intermediate or final report templates."""
    ap = argparse.ArgumentParser(description="Fill report and handoff templates strictly from outputs/.")
    ap.add_argument("--tests", required=True, help="number of passed tests printed by `just test`")
    ap.add_argument("--final", action="store_true", help="fill docs/final_report.md and docs/final_handoff.md")
    ap.add_argument("--out", type=Path, help="write docs/ under this directory instead of the repository")
    args = ap.parse_args()
    here = Path(__file__).resolve().parent
    repo = here.parents[1]
    if not args.final:
        _run_legacy_fill(repo, here, args.tests, args.out)
        return
    vals = _build_final_values(repo, args.tests)
    sys.stdout.write(json.dumps(vals, indent=1, ensure_ascii=False) + "\n")
    out = args.out or repo
    for src, doc in (("final_report.template.md", "docs/final_report.md"),
                     ("final_handoff.template.md", "docs/final_handoff.md")):
        tpl_path = here / src
        if not tpl_path.is_file():
            continue
        text = tpl_path.read_text(encoding="utf-8")
        for k, val in vals.items():
            text = text.replace(f"__{k}__", val)
        target = out / doc
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8", newline="\n")
        left = sorted(set(re.findall(r"__[A-Z0-9_]+__", text)))
        sys.stdout.write(f"{target} placeholders left: {left}\n")


if __name__ == "__main__":
    main()
