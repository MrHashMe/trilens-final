# TriLens v1.0.0 — Final Submission Handoff & Reproducibility Checklist

**Commit:** `bd1461a` | **Config:** `c986aca4ba87e9f9` | **Tests:** `183` passed (`just test`, `just lint`, `just presubmit`)

## 1. Headline Results (Auto-Filled from `outputs/`)

| System | Known Macro-F1 | Leakage % | False Esc. % | OOD AUROC | Cost S1 | Cost S0 |
|----------------------|----------------|---------------|--------------|-----------|---------|---------|
| TriLens (tri-modal + Tier 0/1) | 0.936 [0.835, 0.962] | 23.9 [14.9, 36.8] | 2.5 [1.8, 3.2] | 0.916 | 1,166 | 1,185 |
| Conn Transformer only | 0.856 [0.736, 0.904] | 37.8 [29.4, 48.7] | 8.8 [6.1, 11.7] | 0.849 | 1,796 | 1,868 |
| HGB on window aggregates (same procedure) | 0.802 [0.707, 0.848] | 87.0 [78.6, 92.1] | 0.9 [0.5, 1.4] | 0.888 | 3,919 | 3,927 |
| HGB + max-probability threshold (proposal literal) | 0.802 [0.707, 0.848] | 14.7 [6.2, 25.4] | 6.3 [5.0, 7.5] | 0.888 | 895 | 794 |
| Always-Normal (naive) | 0.159 [0.156, 0.162] | 100.0 [100.0, 100.0] | 0.0 [0.0, 0.0] | – | 8,083 | 8,083 |
| Always-Anomalous (naive) | 0.000 [0.000, 0.000] | 0.0 [0.0, 0.0] | 100.0 [100.0, 100.0] | – | 919 | 1,758 |
| Argmax @ 0.5 (naive) | 0.936 [0.835, 0.962] | 26.5 [17.5, 39.7] | 0.8 [0.5, 1.2] | – | 1,342 | 1,329 |
| Event-count rule (control) | 0.159 [0.156, 0.162] | 27.3 [16.5, 42.5] | 3.8 [1.9, 6.0] | 0.734 | 1,959 | 1,991 |
| Identifier-only HGB (control) | 0.279 [0.172, 0.345] | 50.8 [29.9, 68.8] | 7.5 [5.2, 10.4] | 0.569 | 2,298 | 2,362 |
| View-presence-only HGB (control) | 0.019 [0.008, 0.033] | 100.0 [100.0, 100.0] | 0.0 [0.0, 0.0] | 0.404 | 8,083 | 8,083 |
| Shuffled-label HGB (control) | 0.157 [0.154, 0.160] | 99.2 [97.6, 100.0] | 1.6 [1.2, 2.1] | 0.713 | 7,960 | 7,974 |

## 2. Invariants & Governance Verification

- **Parameter Caps (`just params`):** 6/6 instantiated final modules, zero stubs (`5.94M` scratch <= 50M; `173.99M` pretrained+FT <= 1B; `151.28M` max <= 200M).
- **10,000-Item Supervised Ledger (`outputs/ledger.json`):** `8,800 / 10,000` (`hard_neg_strings=300, strings=2,500, windows=6,000`).
- **Sealed-Test & Cross-Dataset Governance (`outputs/test_access.jsonl`, `outputs/eval/sealed_receipt.json`):** `sealed_test reads=1, uwf_zeekdata24 reads=1, report_test reads=20 (sealed_receipt verified)`.
- **Frozen Generalization Summary (`sealed_test`, `CIC-IDS2017`, `UWF-ZeekData24`):** `sealed_test` (`n=3,604`): F1=0.875, leakage=25.2% vs HGB 87.0%, OOD=0.937, FPR=3.1%, ECE=0.0154; CIC-IDS2017 (`n=6,064`): recall=76.1% (AUROC 0.808, FPR 29.0%); UWF blind (`outputs/eval/uwf_metrics.json`): 21 benign / 0 attack (`local_orig=false`); UWF frozen `--local-nets` (`outputs/eval/uwf_posthoc_localnets.json`, `n=23,693`): recall=72.3%, FPR=0.43%, OOD=0.798 (Cred 99.1%, Init 99.1%, unseen Exfil 94.7%, honest Recon gap 1.6%).
- **Evidence Retrieval (`outputs/eval/retrieval_eval.json`):** `Hit@3 = 0.88`, `MRR@3 = 0.83` (`>= 0.85` target).
- **Monitoring Drift SLA (`outputs/monitoring/drift_simulation.json`):** max shift detection latency = `13` windows (`<= 25` SLA).
- **Feedback Reservoir Simulation (`outputs/feedback/retrain_simulation.json`):** simulated ledger `8,808 / 10,000`, `release_checkpoints_mutated = false`.
- **Platform & Analyst Study Honesty (Human/Team Pending Next Steps):** measured on Windows-AMD64; Apple Silicon `darwin/arm64` wheels lock-verified in `uv.lock`, physical Mac run `[NOT RUN]` | The 5-volunteer counterbalanced crossover study protocol is pre-registered in `docs/analyst_study_protocol.md`; human volunteer sessions are `[NOT RUN]` in this automated build (zero fabricated participant records).

## 3. Clean-Checkout Verification Commands

```bash
just install
just evaluate
just demo-cli
just predict samples/demo_synthetic/clinic_c2_beacon
just test
just lint
just presubmit
```
