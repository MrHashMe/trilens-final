# TriLens v1.4.3 — Final Submission Handoff & Reproducibility Checklist

**Release:** `v1.4.3` (frozen `v1.2.0` weights & sealed receipt `__SEALED_SHA__`; untouched `v1.0.0` blind baseline archived under `outputs/eval/v1_0_*`; `v1.1.0` archived under `outputs/eval/v1_1_*`)  
**Audit Commit:** `__EVAL_SHA__` | **Config:** `__CFG_HASH__` | **Tests:** `__N_TESTS__` passed (`just test`, `just lint`, `just presubmit`)

## 1. Evidence-Tiered Headline Results (Auto-Filled from `outputs/`)

Every table labels its evidence tier explicitly: **Tier A (Blind)** = untouched `v1.0.0` sealed read only; **Tier B (Held-Out Reused)** = `report_test`, post-audit `v1.1/v1.2` sealed, `CIC-IDS2017`, and post-hoc `UWF-ZeekData24`; **Tier C (Validation)** = 5-fold LOFO and 3-fold host-disjoint CV.

__TIERED_RESULTS_TABLE__

### Proposal Targets & Honest Status

__PROPOSAL_TARGETS_TABLE__

## 2. Invariants & Governance Verification

- **Parameter Caps (`just params`):** 6/6 instantiated modules, zero stubs (`__P_SCRATCH__` scratch <= 50M; `__P_PRE__` pretrained+FT <= 1B; `__P_MAX__` max <= 200M).
- **10,000-Item Supervised Ledger (`outputs/ledger.json`):** `__LEDGER_TOTAL__ / 10,000` (`__LEDGER_BREAKDOWN__`).
- **Sealed-Test & Split Access Ledger (`outputs/test_access.jsonl`, `outputs/eval/sealed_receipt.json`):** `__SEALED_READS_LINE__` (frozen at `__LEDGER_LINES_TOTAL__` lines; 0 further sealed reads).
- **Host-Disjoint Full-System & Auxiliary Folds (`outputs/eval/multiseed_pipeline.json`, `outputs/eval/host_disjoint_folds.json`):** __HOST_DISJOINT_LINE__.
- **Ambiguous-Label Sensitivity (`outputs/eval/ambiguous_label_sensitivity.json`):** __AMBIGUOUS_SENSITIVITY_LINE__.
- **Cross-Network Generalization (`CIC-IDS2017`, `UWF-ZeekData24`):** __GEN_GAP_SUMMARY_LINE__.
- **Evidence Retrieval (`outputs/eval/retrieval_eval.json`):** `Hit@3 = __RETRIEVAL_HIT3__` (`>= 0.85` target; `22/25` vs `18/25` LOCO family-frequency baseline, all `+4` gains on family-absent abstentions `10/12` vs `6/12`); `MRR@3 = __RETRIEVAL_MRR3__`.
- **Real Frozen-Verdict Drift Monitoring (`outputs/monitoring/drift_simulation.json`):** `__MONITOR_FALSE_ALERTS__` Regime-1 false alerts, max shift detection latency = `__MONITOR_LATENCY__` windows (`<= 25` SLA), per-window Tier-2 `timing_ms` scoping, and feedback observation denominators.
- **Embedding-Space Feedback Dry-Run (`outputs/feedback/retrain_simulation.json`):** `__FEEDBACK_EMB_LINE__`, simulated ledger `__FEEDBACK_SIM_LEDGER__ / 10,000`, truthful Confirm dispositions (`confirmed_benign` / `appropriate_referral_unresolved` / `confirmed_malicious_family`), fail-closed `insufficient_evidence` gate with paired flips & 95% binomial UB, `release_checkpoints_mutated = false`.
- **Privacy & Case-Identity Trace (`--sensor-id`, `--pseudonymize-ips`):** Raw host IPs and `/16` CIDRs are read strictly inside local Zeek parsing/windowing; when `--pseudonymize-ips` is active (optional `TRILENS_PSEUDONYM_SALT`), `verdicts.jsonl`, `summary.json`, Streamlit UI, and stderr `logger.warning()` emit zero raw IPs while preserving internal `(sensor_id, verdict_id)` feedback joins (`tests/test_v142_product.py`).
- **Platform & Analyst Study Honesty (Human-Only Pending Items):** __PLATFORM_BENCH_LINE__ | __ANALYST_STUDY_LINE__

## 3. Claim-to-Evidence Index

| Report Claim / Audit Area | Primary Verifiable File(s) |
|---|---|
| Test-access counts (`__N_REP_READS__` / `__N_SEALED_READS__` / `__N_UWF_READS__`) & sealed receipt | `outputs/test_access.jsonl`, `outputs/eval/sealed_receipt.json` |
| Untouched Tier A blind baseline (`v1.0.0`) & `v1.1.0` archive | `outputs/eval/v1_0_sealed_metrics.json`, `outputs/eval/v1_1_sealed_metrics.json`, `outputs/eval/v1_1_cic2017_eval.json` |
| `report_test` & post-audit `sealed_test` metrics + CIs | `outputs/eval/metrics.json`, `outputs/eval/sealed_metrics.json`, `outputs/eval/reasons_trilens.csv` |
| Matched-FPR curves & exact S0/S1/S2 cost decomposition (`C2`) | `outputs/eval/matched_workload.json`, `outputs/eval/cost_decomposition.json` |
| 7-subset × 5-seed refit ablations, Shapley & late fusion (`C3`) | `outputs/eval/refit_modality_ablations.json`, `outputs/eval/ablations.csv` |
| Same-budget (0 extra val labels) fair fusion, `conn_only_policy_thresholds` & selective switch | `outputs/eval/fair_fusion_and_switch.json`, `outputs/eval/fair_fusion_and_switch.csv` |
| Workbook Exps #3 (chronological shift replay), #8 (cold-start/history-rich + later-block onboarding), #9 (protocol-split text AP + stability), #12 | `outputs/eval/workbook_experiments.json` |
| 5-seed full pipeline, host-disjoint CV & 5-seed ensemble (`C4`/`H2`/`M5`) | `outputs/eval/multiseed_pipeline.json`, `outputs/eval/multiseed_pipeline.csv`, `experiments/multiseed_summary.csv` |
| Seen vs. new hosts, route reliability, `215/230 vs 207/230` family attribution, staffing ceiling (`0.163%`/`0.285%`), clinic prevalence | `outputs/eval/forensic_audits.json`, `outputs/eval/clinic_prevalence_sensitivity.csv`, `outputs/eval/lofo_gate_g1.json` |
| Text subset value, benign string FPR & dataset-identity shortcut probe (`H4`) | `outputs/eval/text_audit.json`, `outputs/eval/strings_table.md` |
| Raw & Calibrated HGB on CIC-IDS2017 & UWF-ZeekData24 (`H8`) | `outputs/eval/cic2017_eval.json`, `outputs/eval/uwf_posthoc_localnets.json` |
| Near-duplicate audit (`H12`, incl. baseline symmetry & DoS drop) & 15-pair exact dedup | `outputs/eval/near_duplicate_audit.json`, `outputs/data/quality.json` |
| Scoped batch-1 (full + Conn-only + per-stage) vs. batch-16 latency & streaming vs. eval RSS | `outputs/eval/efficiency.json`, `outputs/eval/efficiency.csv` |
| Build provenance manifest (recipe -> artifact SHA-256) | `outputs/eval/build_manifest.json` |
| Explainability probes (`X1–X6`) + ConnTransformer feature-group probe (`X7`), failure taxonomy & rule traceability (`H13`) | `outputs/eval/probes.json`, `outputs/eval/conn_feature_probe.json`, `outputs/eval/failure_taxonomy.csv`, `configs/rules.toml` |
| Known-failure captures (Log4Shell `dissent_note`, silent base32 DNS tunnel, R5 `degraded_input` gate), 6-step pre-flight suite & 7-round red-team regressions | `samples/known_failures/`, `tests/test_training_preflight.py`, `tests/test_v143_enhancements.py`, `tests/test_v144_redteam.py` |
| Ownership timeline, AI disclosure, 4-min defense script, viva Q&A & Multi-round QA | `docs/development_timeline.md`, `docs/defense_viva_guide.md`, `docs/redteam_verification_log.md` |

### Report-Number-to-Recipe Reproducibility Map

| Evidence Category | Recipe | Touches Sealed Splits? | Artifacts Covered |
|---|---|---|---|
| Non-sealed core, params, audits, probes (`X1–X7`), INT8 (`E6`), retrieval, feedback sim, drift replay & figures | `just evaluate` (or `just reproduce`) | **No (0 reads)** | `outputs/params/{parameter_table.csv,parameter_check.json}`, `outputs/eval/{metrics,matched_workload,cost_decomposition,forensic_audits,workbook_experiments,fair_fusion_and_switch,text_audit,near_duplicate_audit,efficiency,probes,conn_feature_probe,retrieval_eval,robustness,build_manifest}.json`, `outputs/monitoring/drift_simulation.json`, `outputs/feedback/retrain_simulation.json`, `outputs/figures/*.png` |
| 5-seed refit ablations, 5-seed pipeline variance & 3-fold host-disjoint CV | `just evaluate-full` (after `just train-multiseed`) | **No (0 reads)** | `outputs/eval/{refit_modality_ablations,multiseed_pipeline,host_disjoint_folds}.json` |
| Frozen `v1.2.0` sealed & post-hoc UWF verification replay | `just evaluate-repro-sealed` (opt-in) | Opt-in receipt replay (gitignored `logs/repro_access.jsonl`) | `outputs/eval/{sealed_metrics,uwf_posthoc_localnets}.json` |
| Historical Tier A blind (`v1.0.0`) & `v1.1.0` archives | Read-only immutable archive | Frozen | `outputs/eval/v1_0_sealed_metrics.json`, `outputs/eval/v1_1_*.json`, `outputs/test_access.jsonl` (50 lines) |

## 4. Clean-Checkout Verification & Human-Only Handoff Commands

### Standard Offline Verification
```bash
just install-runtime      # fast ~100 MB setup (demo, predict, UI, tests); or `just install` for full `just evaluate`
just reproduce            # single command: `just evaluate` + `just report` + `just presubmit` (0 sealed reads)
just evaluate-full        # full non-sealed scientific rebuild (adds 5-seed refit, 5-seed pipeline, host-disjoint CV)
# just evaluate-repro-sealed  # opt-in sealed replay ONLY when auditing the frozen receipt
just demo-cli
just predict samples/demo_synthetic/clinic_c2_beacon
just predict samples/known_failures/log4shell_ua          # demonstrates normal + yellow strings dissent_note
just predict samples/known_failures/r5_corrupted_telemetry # demonstrates R5 degraded_input sanity gate
uv run --locked trilens predict samples/demo_synthetic/clinic_c2_beacon --disable-text           # live text-toggle check
uv run --locked trilens predict samples/demo_synthetic/clinic_c2_beacon --policy conn_only       # runnable Conn-only + kNN
uv run --locked trilens predict samples/demo_synthetic/clinic_c2_beacon --sensor-id clinic-a --pseudonymize-ips
just test
just lint
just presubmit
just report-pdf
```

### Physical Apple Silicon Mac Clean-Checkout Run (`C7`)
Run on a physical macOS arm64 clone or transfer bundle of the submission tag (writes `outputs/mac_clean/{run.log,bench.json}` atomically without dirtying tracked `outputs/demo/`):
```bash
bash tools/handoff/mac_clean_run.sh --expected-tag v1.4.4-mac-ready
```

### Pre-Registered Blinded Analyst Mini-Study (`TRILENS-STUDY-01`, Optional)
20 genuinely distinct single-window synthetic clinic captures (`samples/study_cases/BlockA/CASE-01..10`, `BlockB/CASE-01..10`, all live-verified against the released scorer, including 2 genuine benign PACS/DICOM false positives `BlockA/CASE-05` & `BlockB/CASE-06`) are ready. Run ONLY with real consented volunteers (`V1`–`V5`, zero PII; never write fabricated rows):
```bash
# 1. Verify blinding & round-trip without touching outputs/eval/analyst_study.csv:
uv run --locked python tools/handoff/analyst_study_runner.py --dry-run-self-test

# 2. Run a real volunteer session (repeat for V1..V5):
uv run --locked python tools/handoff/analyst_study_runner.py --participant V1

# 3. Summarize preregistered paired-median + accuracy + Buçinca et al. reliance stats:
uv run --locked python tools/handoff/analyst_study_runner.py --summary
```

### Submission Preflight Verifier
```bash
uv run --locked python tools/handoff/p0_student_wizard.py
```
