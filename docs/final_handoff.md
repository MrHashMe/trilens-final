# TriLens v1.4.3 — Final Submission Handoff & Reproducibility Checklist

**Release:** `v1.4.3` (frozen `v1.2.0` weights & sealed receipt `86049f5`; untouched `v1.0.0` blind baseline archived under `outputs/eval/v1_0_*`; `v1.1.0` archived under `outputs/eval/v1_1_*`)  
**Audit Commit:** `a32a13b` | **Config:** `404bae16586b59c3` | **Tests:** `340` passed (`just test`, `just lint`, `just presubmit`)

## 1. Evidence-Tiered Headline Results (Auto-Filled from `outputs/`)

Every table labels its evidence tier explicitly: **Tier A (Blind)** = untouched `v1.0.0` sealed read only; **Tier B (Held-Out Reused)** = `report_test`, post-audit `v1.1/v1.2` sealed, `CIC-IDS2017`, and post-hoc `UWF-ZeekData24`; **Tier C (Validation)** = 5-fold LOFO and 3-fold host-disjoint CV.

| Evidence Tier | System | Macro-F1 | Unk. Missed | Benign FPR | Unk. Named | OOD AUC | Cost S1 |
|-------------------|---------------------------|---------------|-------------|-----------|----------|----------|---------|
| **Tier A (Blind)** | **TriLens v1.0 (only blind)** | 0.875 | 25.2% | 3.1% | 5.7% | 0.937 | 1,042 |
| **Tier A (Blind)** | Raw HGB + max-prob (v1.0) | 0.898 | 5.2% | 0.9% | 62.2% | 0.954 | 659 |
| Tier B (Sealed v1.2) | **TriLens v1.2 (sealed)** | 0.879 | 20.9% | 3.7% | 3.0% | 0.946 | 890 |
| Tier B (Sealed v1.2) | Raw HGB (same-proc, sealed) | 0.898 | 5.2% | 0.9% | 0.0% | 0.954 | 629 |
| Tier B (Sealed v1.2) | Calibrated HGB (sealed) | 0.912 | 50.0% | 0.3% | 0.0% | 0.985 | 2,201 |
| Tier B (`report_test`) | **TriLens s101 (`report_test`)** | 0.941 [0.843, 0.966] | 22.3% [13.6, 35.0] | 1.4% [0.9, 1.9] | 2.9% | 0.953 | 1,050 |
| Tier B (`report_test`) | Conn-only (`report_test`) | 0.956 | 16.4% | 1.9% | 0.0% | 0.967 | 814 |
| Tier B (`report_test`) | Raw HGB (`report_test`, infeas.) | 0.802 | 14.7% | 6.3% | 0.0% | 0.888 | 766 |
| Tier B (`report_test`) | Calibrated HGB (`report_test`) | 0.930 | 47.5% | 0.9% | 0.4% | 0.956 | 2,157 |
| Tier B (`report_test`) | Always-Anomalous (infeas.) | 0.000 | 0.0% | 100.0% | 0.0% | – | 919 |
| Tier B (`report_test`) | TriLens 5-seed (mean±SD) | 0.920±0.035 | 22.6±1.9% | 2.06±1.27% | 29.7±30.3% | 0.898±.029 | 1,106±92 |
| Tier B (`report_test`) | **TriLens 5-seed Ensemble** | 0.960 | 24.8% | 0.62% | 2.5% | 0.921 | 1,148 |
| Tier C (Val LOFO) | TriLens 2-seed exact LOFO | 0.968±0.002 | 22.4±0.8% | 1.22% | – | 0.902 | 1,436 |
| Tier C (Host-Disj.) | TriLens Full 3-Fold CV | 0.913±0.002 | – | 3.13% | – | 0.541† | 1,094 |

### Proposal Targets & Honest Status

| Proposal Target | `report_test` (Tier B) | `sealed_test` (Tier A/B) | Honest Status |
|--------------------------|----------------------|------------------------|------------------------------------------|
| Known F1 >= Cal-HGB - 0.01 | 0.941 vs 0.930 | 0.879 vs 0.912 (blind 0.875 vs 0.898) | **Partial:** dev pt met (+0.011 [-0.018, +0.041], CI crosses -0.01); missed sealed/blind |
| Unk. missed <= X/2 (FPR<=2%) | 22.3% vs Cal 47.5% / Raw 14.7% | 20.9% vs Cal 50.0% / Raw 5.2% | **Not met jointly:** sealed FPR 3.65%; met vs Cal-HGB only |
| Benign FPR <= 2.0% | 1.40% | 3.65% [2.16%–5.61%] | **Partial:** met dev (1.40%); missed sealed (3.65%) |
| Cost S1 < Calibrated HGB | 1,050 vs 2,157 | 890 vs 2,201 (raw 629) | **Met vs Cal-HGB:** trails raw HGB (629), Conn (814), & infeas. AA (919) |
| Held-out OOD AUROC >= 0.90 | 0.953 | 0.946 (raw HGB 0.954) | **Met** (baseline also meets) |
| Calibrated ECE <= 0.05 | 0.0052 (mass 0.0086) | 0.0250 (mass 0.0263) | **Met (caveat):** <=0.05 both; sealed width rises vs prior-only (0.0112) while mass improves (0.0317->0.0263) |
| CPU p95 <= 2 s, RSS <= 8 GB | Streaming 1.27 GB; full eval 9.3 GB | Mac ARM64: 46.4/54.0 ms, 0.87 GB | **Both met** (streaming 1.27 GB vs full eval 9.3 GB) |
| Triage time <= 0.5x (acc. kept) | Protocol pre-registered | Human sessions pending | **Not run** |

## 2. Invariants & Governance Verification

- **Parameter Caps (`just params`):** 6/6 instantiated modules, zero stubs (`5.90M` scratch <= 50M; `45.43M` pretrained+FT <= 1B; `22.71M` max <= 200M).
- **10,000-Item Supervised Ledger (`outputs/ledger.json`):** `9,050 / 10,000` (`hard_neg_strings=550, strings=2,500, windows=6,000`).
- **Sealed-Test & Split Access Ledger (`outputs/test_access.jsonl`, `outputs/eval/sealed_receipt.json`):** `sealed_test reads=3, uwf_zeekdata24 reads=3, report_test reads=44 (sealed_receipt verified)` (frozen at `50` lines; 0 further sealed reads).
- **Host-Disjoint Full-System & Auxiliary Folds (`outputs/eval/multiseed_pipeline.json`, `outputs/eval/host_disjoint_folds.json`):** Full TriLens 3-fold host-disjoint F1=0.913 ± 0.002; Conn-only F1=0.920; Calibrated HGB F1=0.873.
- **Ambiguous-Label Sensitivity (`outputs/eval/ambiguous_label_sensitivity.json`):** 75 excluded ambiguous windows (30%: 17 atk, F1=0.929; 50%: 0 atk, F1=0.941; 70%: 0 atk, F1=0.941).
- **Cross-Network Generalization (`CIC-IDS2017`, `UWF-ZeekData24`):** CIC-IDS2017 (`n=6,064`, 373 mixed excl.): TriLens recall=88.5%, FPR=2.52%; UWF `--local-nets` (`n=23,693`): TriLens micro recall=78.8%, 5-tactic macro=59.3%, FPR=2.17%.
- **Evidence Retrieval (`outputs/eval/retrieval_eval.json`):** `Hit@3 = 0.88` (`>= 0.85` target; `22/25` vs `18/25` LOCO family-frequency baseline, all `+4` gains on family-absent abstentions `10/12` vs `6/12`); `MRR@3 = 0.83`.
- **Real Frozen-Verdict Drift Monitoring (`outputs/monitoring/drift_simulation.json`):** `0` Regime-1 false alerts, max shift detection latency = `12` windows (`<= 25` SLA), per-window Tier-2 `timing_ms` scoping, and feedback observation denominators.
- **Embedding-Space Feedback Dry-Run (`outputs/feedback/retrain_simulation.json`):** `frozen_trilens_z_fused, dim=256, loss 0.6931->0.2552`, simulated ledger `9,060 / 10,000`, truthful Confirm dispositions (`confirmed_benign` / `appropriate_referral_unresolved` / `confirmed_malicious_family`), fail-closed `insufficient_evidence` gate with paired flips & 95% binomial UB, `release_checkpoints_mutated = false`.
- **Privacy & Case-Identity Trace (`--sensor-id`, `--pseudonymize-ips`):** Raw host IPs and `/16` CIDRs are read strictly inside local Zeek parsing/windowing; when `--pseudonymize-ips` is active (optional `TRILENS_PSEUDONYM_SALT`), `verdicts.jsonl`, `summary.json`, Streamlit UI, and stderr `logger.warning()` emit zero raw IPs while preserving internal `(sensor_id, verdict_id)` feedback joins (`tests/test_v142_product.py`).
- **Platform & Analyst Study Honesty (Human-Only Pending Items):** measured on Windows-AMD64; Apple Silicon verified on Apple M5 Pro (46.4/54.0 ms warm batch-1, cold-start 7.53 s, 2,620 conn/s, peak RSS 0.87 GB in `outputs/mac_clean/bench.json`) | Our five-volunteer blinded crossover (20 live-verified cases) tracks time, accuracy, and automation bias (Buçinca et al., 2021), but remains not run.

## 3. Claim-to-Evidence Index

| Report Claim / Audit Area | Primary Verifiable File(s) |
|---|---|
| Test-access counts (`44` / `3` / `3`) & sealed receipt | `outputs/test_access.jsonl`, `outputs/eval/sealed_receipt.json` |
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
