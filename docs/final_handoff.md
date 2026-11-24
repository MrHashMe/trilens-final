# TriLens v1.2.0 — Final Submission Handoff & Reproducibility Checklist

**Release:** `v1.2.0` (untouched `v1.0.0` blind baseline archived under `outputs/eval/v1_0_*`; `v1.1.0` archived under `outputs/eval/v1_1_*`)  
**Commit:** `86049f5` | **Config:** `404bae16586b59c3` | **Tests:** `199` passed (`just test`, `just lint`, `just presubmit`)

## 1. Headline Results (Auto-Filled from `outputs/`)

| System | Known Macro-F1 | Leakage % | False Esc. % | OOD AUC | Cost S1 | Cost S0 |
|----------------------------|----------------|---------------|--------------|---------|---------|---------|
| TriLens (tri-modal + Tier 0/1) | 0.941 [0.843, 0.966] | 22.3 [13.6, 35.0] | 1.4 [0.9, 1.9] | 0.953 | 1,050 | 1,059 |
| Conn Transformer only | 0.956 [0.871, 0.978] | 16.4 [9.6, 25.8] | 1.9 [1.4, 2.6] | 0.274 | 814 | 830 |
| HGB on window aggregates (same procedure) | 0.802 [0.707, 0.848] | 14.7 [6.2, 25.4] | 6.3 [5.0, 7.5] | 0.888 | 766 | 818 |
| HGB + max-probability threshold (proposal literal) | 0.802 [0.707, 0.848] | 14.7 [6.2, 25.4] | 6.3 [5.0, 7.5] | 0.888 | 895 | 794 |
| Calibrated HGB (same procedure) | 0.930 [0.836, 0.961] | 47.5 [38.6, 58.0] | 0.9 [0.5, 1.4] | 0.956 | 2,157 | 2,165 |
| Calibrated HGB + max-probability threshold | 0.930 [0.836, 0.961] | 47.5 [38.6, 58.0] | 0.9 [0.5, 1.4] | 0.956 | 2,172 | 2,162 |
| Always-Normal (naive) | 0.159 [0.156, 0.162] | 100.0 [100.0, 100.0] | 0.0 [0.0, 0.0] | – | 8,083 | 8,083 |
| Always-Anomalous (naive) | 0.000 [0.000, 0.000] | 0.0 [0.0, 0.0] | 100.0 [100.0, 100.0] | – | 919 | 1,758 |
| Argmax @ 0.5 (naive) | 0.941 [0.843, 0.966] | 25.2 [16.5, 38.1] | 0.7 [0.4, 1.1] | – | 1,271 | 1,259 |
| Event-count rule (control) | 0.159 [0.156, 0.162] | 27.3 [16.5, 42.5] | 3.8 [1.9, 6.0] | 0.734 | 1,959 | 1,991 |
| Identifier-only HGB (control) | 0.279 [0.172, 0.345] | 50.8 [29.9, 68.8] | 7.5 [5.2, 10.4] | 0.569 | 2,298 | 2,362 |
| View-presence-only HGB (control) | 0.019 [0.008, 0.033] | 0.0 [0.0, 0.0] | 100.0 [100.0, 100.0] | 0.404 | 919 | 1,758 |
| Shuffled-label HGB (control) | 0.157 [0.154, 0.160] | 98.3 [96.2, 99.6] | 2.4 [1.8, 3.1] | 0.713 | 7,898 | 7,918 |

### Untouched `v1.0.0` Blind Baseline vs. `v1.1.0` vs. `v1.2.0` Precision Polish

| `sealed_test` System (Mode) | Macro-F1 | Leakage % | FPR % | Cost S1 | Unk->Known Halluc. % | Known Missed % |
|--------------------------------|---------|----------|--------|---------|--------------------|---------------|
| TriLens `v1.0.0` (1st blind) | 0.875 | 25.2% | 3.1% | 1,042 | 5.7% | 3.9% |
| HGB + max-prob (`v1.0.0` blind) | 0.898 | 5.2% | 0.9% | 659 | 62.2% | 9.7% |
| TriLens `v1.1.0` (post-audit) | 0.862 | 20.9% | 5.1% | 1,272 | 1.7% | 12.3% |
| TriLens `v1.2.0` (polish) | 0.879 | 20.9% | 3.7% | 890 | 3.0% | 3.6% |
| HGB (same-proc, raw) | 0.898 | 5.2% | 0.9% | 629 | 0.0% | 9.7% |
| Calibrated HGB (same-proc) | 0.912 | 50.0% | 0.3% | 2,201 | 0.0% | 13.6% |
| Calibrated HGB + max-prob | 0.912 | 50.0% | 0.3% | 2,205 | 7.8% | 13.6% |

## 2. Invariants & Governance Verification

- **Parameter Caps (`just params`):** 6/6 instantiated final modules, zero stubs (`5.90M` scratch <= 50M; `45.43M` pretrained+FT <= 1B; `22.71M` max <= 200M).
- **10,000-Item Supervised Ledger (`outputs/ledger.json`):** `9,050 / 10,000` (`hard_neg_strings=550, strings=2,500, windows=6,000`).
- **Sealed-Test & Cross-Dataset Governance (`outputs/test_access.jsonl`, `outputs/eval/sealed_receipt.json`):** `sealed_test reads=3, uwf_zeekdata24 reads=3, report_test reads=44 (sealed_receipt verified)`.
- **Host-Disjoint Auxiliary Folds (`outputs/eval/host_disjoint_folds.json`):** `Calibrated HGB F1=0.873 (delta -0.123 vs in-host val, recall delta -0.254); ConnTransformer host-disjoint F1=0.920`.
- **Ambiguous-Label Sensitivity (`outputs/eval/ambiguous_label_sensitivity.json`):** `75 excluded ambiguous windows (30%: 17 atk, esc=52.9%, F1=0.929; 50%: 0 atk, F1=0.941; 70%: 0 atk, F1=0.941)`.
- **Frozen Generalization Summary (`sealed_test`, `CIC-IDS2017`, `UWF-ZeekData24`):** `sealed_test` (`n=3,604`): F1=0.879, leakage=20.9%, OOD=0.946, FPR=3.7%; CIC-IDS2017 (`n=6,064`): recall=88.5%, unseen-family leakage=26.3%, FPR=2.5%; UWF `--local-nets` (`n=23,693`): recall=78.8%, FPR=2.17%, Recon=31.7%.
- **Evidence Retrieval (`outputs/eval/retrieval_eval.json`):** `Hit@3 = 0.88`, `MRR@3 = 0.83` (`>= 0.85` target).
- **Real Frozen-Verdict Drift Monitoring (`outputs/monitoring/drift_simulation.json`):** `0` Regime-1 false alerts, max shift detection latency = `12` windows (`<= 25` SLA).
- **Embedding-Space Feedback Dry-Run (`outputs/feedback/retrain_simulation.json`):** `frozen_trilens_z_fused, dim=256, loss 0.6931->0.2552`, simulated ledger `9,060 / 10,000`, `release_checkpoints_mutated = false`.
- **Platform & Analyst Study Honesty (Human/Team Pending Next Steps):** measured on Windows-AMD64; Apple Silicon `darwin/arm64` wheels lock-verified in `uv.lock`, physical Mac run `[NOT RUN]` | The 5-volunteer counterbalanced crossover study protocol is pre-registered in `docs/analyst_study_protocol.md`; human volunteer sessions are `[NOT RUN]` in this build (zero fabricated participant records).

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
