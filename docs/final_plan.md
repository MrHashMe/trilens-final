# Final-stage plan (draft for the team to edit)

Status: **draft**, written by the AI assistant from the proposal, `docs/decisions.md` and the intermediate results.
Your own wording of the plan goes in report §5 (TEAM TO WRITE). Change anything here. The final deadline is not in our
sources: check the course page.

**Starting point.** Every system shares one pipeline, a clean split and one evaluation. The from-scratch conn model loses
to HistGradientBoosting (HGB) on macro-F1, OOD AUROC and cost, and only ties it on the primary metric: 34.9% of
held-out-family windows called normal, vs X = 35.3%, target ≤ 17.6%. The final stage has to cut that leakage, or show
honestly why it cannot.

## Order of work (owners by role)

| # | Work | Owner | Depends on | Kill test / decision gate (validation only) |
|---|---|---|---|---|
| 0 | Instructor answers → update D-LEDGER, D-PRIMARY, length; sign off Provisional decisions | A | – | – |
| 0b | Fix model selection first: injection-only validation leakage (6.2%) badly under-predicted test leakage (34.9%), and validation MSP AUROC swung 0.95 → 0.53 → 0.81 across epochs. Use leave-one-family-out over the known families as the selection and gate metric for every row below. | A + B | 0 | Gate metric must rank checkpoints stably (same top-2 across 2 seeds) |
| 1 | Fix the operating point: prior-corrected temperature, then re-select θ / τ_m; bring string-view extra escalation ≤ 0.5% (higher τ_s or a visible site allowlist) | A + C | 0 | Benign false escalation must stay ≤ 2% on validation |
| 2 | SSL pretraining of the conn encoder (masked-event modelling on unlabelled windows; not counted in the 10k ledger if the instructor agrees, Q1) | B | 0b | Keep only if leave-one-family-out leakage drops by ≥ 5 points vs supervised-only |
| 3 | kNN OOD on encoder embeddings (+ energy score), compared with MSP | B | 2 | Keep the best of kNN / energy / MSP on leave-one-family-out OOD AUROC |
| 4 | CIC-IDS2017 Zeek conn (Zenodo + CNS2022 labels, CC BY) through the existing adapter; second dataset for training and cross-dataset checks | A | – | Join rate ≥ 95% and adapter parity test passes, else conn-only subset |
| 5 | Edge-GNN host-graph view + learned fusion; view disagreement as an abstention signal | B | 2, 3 | Fusion must beat the best single view on leakage at equal benign escalation |
| 6 | Cost-aware thresholds with a sensitivity study over the D-COST prices | A | 1, 5 | Report the cost curve; choose the price set before the final test read |
| 7 | Tier-1 MLP gate (≤ 50 ms/record) and the ARM64 container latency benchmark at 500 conn/s (p95 ≤ 2 s, ≤ 8 GB) | B (gate), C (container) | 5 | If ARM64 p95 > 2 s: smaller encoder or event cap |
| 8 | Evidence retrieval: frozen all-MiniLM-L6-v2 over ATT&CK v19.2 tactic texts (pinned); evidence in each verdict | C | – | Retrieval hit@3 on a small hand-checked set |
| 9 | ~300 hand-labelled windows + feedback reservoir (the 1,500 reserved ledger items) | A + C | 1 | Ledger stays ≤ 10,000 (enforced in code) |
| 10 | Ablations (each view, fusion, SSL, OOD), robustness probes (event dropout, time shift, padding), failure analysis, monitoring/drift note, explainability | all | 5–8 | – |
| 11 | Analyst study: 5 volunteers, triage time with vs without TriLens (target: halved) | C | 8, demo | Pre-register the protocol before running it |
| 12 | One read each of `sealed_test` and UWF-ZeekData24, logged in `outputs/test_access.jsonl`; final report and demo | A (reads), all (report) | everything frozen | No change to models or thresholds after these reads |

## Result that would change the design

If, after SSL, kNN OOD and fusion (steps 2–5), validation leakage is still no better than HGB's, the honest fallback is
a hybrid: HGB on window aggregates as the known-class view, with the deep views used only for OOD and disagreement
signals. Decide this at the gate after step 5, before the final test read.

## Weekly rhythm

- Monday: each role states which gate it is working towards.
- Before any merge: `just test` and `just lint` pass.
- After any change to training or evaluation code: `just train` (≈ 35 min) and `just evaluate`. Then refresh the
  report numbers with `uv run --locked python tools/report/fill.py --tests <n> --out <dir>`.
