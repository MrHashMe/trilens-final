# TriLens Figures Index (`outputs/figures/`)

All figures in this directory are rendered headlessly from real committed evaluation, monitoring,
training, and parameter-audit artifacts via `src/trilens/evaluation/figures.py` (never fabricated
or hand-edited).

## Active Final-Report Figures (`docs/final_report.md` & `docs/final_report.pdf`)

| File | Renderer | Data Sources | Description |
| --- | --- | --- | --- |
| `fig1_architecture.png` | `render_fig1_architecture` | `outputs/ledger.json`, `outputs/eval/metrics.json`, `outputs/params/parameter_check.json` | Decoupled tri-modal architecture with Tier-0/1 short-circuit bypass, frozen Stage-1 boundary, Stage-1 `[conn \|\| img]` kNN rail, and ATT&CK triage layer. |
| `fig2_matched_fpr.png` | `render_fig2_matched_fpr` | `outputs/eval/matched_workload.json` | Tier B (`report_test`) matched-FPR comparison of unknown attacks missed vs. benign escalations (core systems with host-clustered 95% CIs + A6 novelty detectors). |
| `fig3_refit_ablations.png` | `render_fig3_refit_ablations` | `outputs/eval/refit_modality_ablations.json` | 7-subset × 5-seed refit modality ablations & late-fusion baselines (2% validation cap) alongside exact modality Shapley values. |
| `fig4_reliability_cost_decomp.png` | `render_fig4_reliability_cost_decomp` | `outputs/eval/metrics.json`, `outputs/eval/calibration_bins_*.csv`, `outputs/eval/risk_coverage.csv`, `outputs/eval/cost_decomposition.json` | 3-panel trust & cost figure: (a) 15-bin fusion reliability & log bin counts, (b) selective risk-coverage trade-off, and (c) exact S1 expected-cost decomposition. |
| `fig5_robustness_monitoring.png` | `render_fig5_robustness_monitoring` | `outputs/eval/robustness.csv`, `outputs/monitoring/drift_simulation.json` | (a) 5-level R1–R6 domain robustness stress curves with concrete perturbation scales; (b) 300-window 3-regime real frozen-verdict drift monitor timeline across all 5 active drift signals. |

## Legacy & Intermediate Compatibility Figures

Retained intentionally for backwards compatibility with `tests/test_decision.py` and the archived
intermediate report / handoff documents (`docs/intermediate_report.md`, `docs/handoff.md`). They are
**not** embedded in `docs/final_report.md`.

| File | Renderer | Retained For | Notes |
| --- | --- | --- | --- |
| `fig2_trust_calibration_cost.png` | `render_fig2_trust_calibration_cost` | `tests/test_decision.py` | Earlier v1.2 3-panel calibration / risk-coverage / S0–S4 sensitivity layout (superseded by `fig4_reliability_cost_decomp.png`). |
| `fig3_robustness_monitoring.png` | `render_fig3_robustness_monitoring` | `tests/test_decision.py` | Compatibility filename alias rendered identically to active `fig5_robustness_monitoring.png` (re-numbered to Figure 5 in the final report). |
| `fig4_beacon_conflict_probes.png` | `render_fig4_beacon_conflict_probes` | `tests/test_decision.py` | Earlier v1.2 X2 beacon autocorrelation + X4 cross-view conflict plot (summarized in final report Table 6a). |
| `learning_curves.png` | `evaluate.learning_curves` | `docs/intermediate_report.md`, `docs/handoff.md` | Training/validation epoch curves rendered from `outputs/training/*_epochs.csv`. |
| `reliability_conn.png` | `calibration.reliability_diagram` | `docs/intermediate_report.md`, `docs/handoff.md` | Intermediate connection-only before/after temperature scaling reliability plot. |
| `reliability_all_views.png` | `calibration.reliability_diagram_all_views` | `trilens.evaluation.calibration` | Per-view (Conn, Image, Text, Fused) calibration diagnostic grid. |

## Regeneration

```bash
uv run --locked python -c "from trilens.utils.config import load_config; from trilens.evaluation.figures import render_all_figures; render_all_figures(load_config())"
```

Pass `out_dir=Path(...)` to `render_all_figures(cfg, out_dir=...)` to render into a staging directory
without overwriting tracked files under `outputs/figures/`.
