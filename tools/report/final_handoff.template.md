# TriLens v1.2.0 — Final Submission Handoff & Reproducibility Checklist

**Release:** `v1.2.0` (untouched `v1.0.0` blind baseline archived under `outputs/eval/v1_0_*`; `v1.1.0` archived under `outputs/eval/v1_1_*`)  
**Commit:** `__EVAL_SHA__` | **Config:** `__CFG_HASH__` | **Tests:** `__N_TESTS__` passed (`just test`, `just lint`, `just presubmit`)

## 1. Headline Results (Auto-Filled from `outputs/`)

__MAIN_RESULTS_TABLE__

### Untouched `v1.0.0` Blind Baseline vs. `v1.1.0` vs. `v1.2.0` Precision Polish

__V10_VS_V11_TABLE__

## 2. Invariants & Governance Verification

- **Parameter Caps (`just params`):** 6/6 instantiated final modules, zero stubs (`__P_SCRATCH__` scratch <= 50M; `__P_PRE__` pretrained+FT <= 1B; `__P_MAX__` max <= 200M).
- **10,000-Item Supervised Ledger (`outputs/ledger.json`):** `__LEDGER_TOTAL__ / 10,000` (`__LEDGER_BREAKDOWN__`).
- **Sealed-Test & Cross-Dataset Governance (`outputs/test_access.jsonl`, `outputs/eval/sealed_receipt.json`):** `__SEALED_READS_LINE__`.
- **Host-Disjoint Auxiliary Folds (`outputs/eval/host_disjoint_folds.json`):** `__HOST_DISJOINT_LINE__`.
- **Ambiguous-Label Sensitivity (`outputs/eval/ambiguous_label_sensitivity.json`):** `__AMBIGUOUS_SENSITIVITY_LINE__`.
- **Frozen Generalization Summary (`sealed_test`, `CIC-IDS2017`, `UWF-ZeekData24`):** __GEN_GAP_SUMMARY_LINE__.
- **Evidence Retrieval (`outputs/eval/retrieval_eval.json`):** `Hit@3 = __RETRIEVAL_HIT3__`, `MRR@3 = __RETRIEVAL_MRR3__` (`>= 0.85` target).
- **Real Frozen-Verdict Drift Monitoring (`outputs/monitoring/drift_simulation.json`):** `__MONITOR_FALSE_ALERTS__` Regime-1 false alerts, max shift detection latency = `__MONITOR_LATENCY__` windows (`<= 25` SLA).
- **Embedding-Space Feedback Dry-Run (`outputs/feedback/retrain_simulation.json`):** `__FEEDBACK_EMB_LINE__`, simulated ledger `__FEEDBACK_SIM_LEDGER__ / 10,000`, `release_checkpoints_mutated = false`.
- **Platform & Analyst Study Honesty (Human/Team Pending Next Steps):** __PLATFORM_BENCH_LINE__ | __ANALYST_STUDY_LINE__

## 3. Clean-Checkout Verification Commands

```bash
just install
just evaluate
just demo-cli
just predict samples/demo_synthetic/clinic_c2_beacon
just test
just lint
just presubmit
quarto render docs/final_report.md --to typst
```
