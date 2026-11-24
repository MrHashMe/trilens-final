# TriLens Development Timeline, Ownership & AI-Use Disclosure

**Course:** MAAI-7103-001 Deep Learning — From Foundations to Application  
**Team:** Ahmed Alhashmi, Majed Zawbaa, Abdullah Alhamadi  
**Document Purpose:** Transparent, evidence-backed development timeline, honest explanation of repository history, specific AI-use disclosure, and team contribution & sign-off record. Nothing in this document was backdated or reconstructed.

---

## 1. Evidence-Backed Development Timeline

Every milestone below is tied to a real artifact committed in the repository or preserved from the intermediate submission archive.

| Phase / Date (UTC) | Milestone | Verifiable Repository Artifact(s) |
|---|---|---|
| **Proposal Stage** | Problem scoping, clinic persona (Mariam), open-world Zeek host-window design, 10,000-item budget, and target criteria | `docs/proposal.md` |
| **2026-10-12 18:21–19:45 UTC** | Intermediate baseline training (`v0.2.0rc1`): `ConnTransformer` + `ModernBERT+LoRA` training runs, deterministic Windows CPU reproducibility verification (byte-identical checkpoint SHA-256 `e044a01e…` and `b41acd77…`), and intermediate evaluation on `report_test` | `outputs/training/tensorboard/conn/events.out.tfevents.1791830306.UFRED2.48588.0` (`2026-10-12 18:38 UTC`); `outputs/training/tensorboard/text/events.out.tfevents.1791830916.UFRED2.3808.0` (`2026-10-12 18:48 UTC`); `outputs/test_access.jsonl` lines 1–6 (`2026-10-12T18:21:38Z`–`19:45:57Z`); `docs/decisions.md` (`D-REPRO`); `docs/intermediate_report.md`; `docs/handoff.md`; `outputs/training/train_{scratch,finetune}.log` |
| **2026-11-22 23:00 UTC – 2026-11-23 02:06 UTC** | Final-stage repository initialization from the intermediate submission archive (`v0.2.0rc1`) and start of final-stage multi-seed, LOFO, and ablation runs | Commit `cdbb8d7` (`chore: import trilens v0.2.0rc1 intermediate baseline`, tag `v0.2.0rc1`); 109 TensorBoard event files under `experiments/tensorboard/` (`2026-11-22 23:00 UTC` – `2026-11-23 23:17 UTC`); per-epoch training CSVs in `outputs/training/*_epochs.csv` |
| **2026-11-23 02:17–04:26 UTC** | **`v1.0.0` blind release build & single blind unseal:** 15-pair causal deduplication, pure-normal host holdout, locked 10k ledger, Dual-Branch `TrafficImageCNN`, `DecoupledFusionModule`, `Tier1MLP`, Stage-1/Dual-Mode Deep kNN, offline ATT&CK v19.2 retrieval, Streamlit UI, CIC-IDS2017 zero-shot evaluation, and **the only blind read** of `sealed_test` and `uwf_zeekdata24` (`bd1461aaa15f`) | Commits `967a302`..`bd1461a`; `outputs/test_access.jsonl` lines 7–22 (`mode="final_unseal"` at `2026-11-23T04:25:12Z` and `04:26:03Z`); permanently archived untouched blind baselines in `outputs/eval/v1_0_{metrics,sealed_metrics,sealed_receipt,uwf_metrics,uwf_posthoc_localnets}.json`; `docs/decisions.md` (`D-UI-STREAMLIT` through `D-UWF-POSTHOC`) |
| **2026-11-23 06:23–14:46 UTC** | **Verification Rounds 1–6 & `v1.1.0` post-audit iteration:** Clean-room air-gap QA, adversarial Zeek/Security Onion fuzzing, UI/security hardening, promotion of `22.71M` `all-MiniLM-L6-v2`, Stage-1 `[z_conn \|\| z_img]` Deep kNN, `Calibrated HGB` comparators, real frozen-verdict drift replay, and post-audit sealed evaluation (`8057b3a8c570`) | `outputs/test_access.jsonl` lines 23–36 (`mode="v1_1_post_audit_eval"` at `2026-11-23T14:45:36Z` and `14:46:11Z`); archived `outputs/eval/v1_1_*.json`; `docs/redteam_verification_log.md` (§3–§8); `docs/decisions.md` (`D-V11-POST-AUDIT`) |
| **2026-11-23 23:00 UTC – 2026-11-24 06:00 UTC** | **Round 7 (`v1.2.0` / `v1.2.1-submission`):** Multi-TLD CDN hard negatives (`550/125/230`, locked ledger `9,050/10,000`), raw-space text escalation + `R004` null-byte URI rule, DNS-row dropout (`p=0.25`), full-tensor `R1`/`R5` robustness, `D-LABEL` sensitivity audit, 19/19 clinic regression checks, and post-audit sealed freeze (`86049f53f015`, polished at `d7c3905`) | `outputs/test_access.jsonl` lines 37–50 (`mode="v1_2_post_audit_eval"` at `2026-11-24T00:40:34Z` and `00:41:09Z`); `outputs/eval/sealed_receipt.json`; tag `v1.2.1-submission` (`d7c3905`); `docs/redteam_verification_log.md` (§9); `docs/decisions.md` (`D-V12-PRECISION-POLISH`) |
| **2026-11-24 – 2026-11-25 (Submission Hardening — `v1.3.0`)** | **Zero-retrain scientific rigor, reproducibility wiring, parser hardening, & plain-English submission pass (0 new sealed reads):** Explicit 3-tier evidence hierarchy (`Tier A / B / C`), one-command `evaluate-all` wiring all analysis producers (`matched-budget`, `forensic-audits`, `fair-fusion`, `refit-ablations`, `multiseed-eval`, `lofo-gate`) + `build_manifest.json`, opt-in `--repro-sealed` (zero sealed reads during default `just evaluate`), same-budget fair fusion & selective multimodal switch study, clinic prevalence & staffing model, live Zeek/batch/NUL-byte/truncated-tail/dedup/nested-sensor fixes, modernized auto-generated parity test, 20 distinct live-verified study cases with completion gate, MIT `LICENSE`, plain-English report (`<= 8` pages), and 20-question viva guide | `outputs/test_access.jsonl` verified byte-identical at exact 50 lines (SHA-256 `C399443B25EA0F16DDFD3BFD1277EF5D6B0A29DE465F94A5F52B9050108238C8`); `outputs/eval/{build_manifest,matched_workload,cost_decomposition,refit_modality_ablations,multiseed_pipeline,forensic_audits,text_audit,near_duplicate_audit,fair_fusion_and_switch,clinic_prevalence_sensitivity}.*`; `docs/{final_report,final_handoff,development_timeline,defense_viva_guide}.md` |

---

## 2. Explanation of Repository & Git History

An examiner inspecting `git log` on `main` will immediately notice three facts:
1. History begins on **23 November 2026** with commit `cdbb8d7` (`chore: import trilens v0.2.0rc1 intermediate baseline`), followed by **92 commits** through `v1.2.1-submission` (`d7c3905`) and **101 commits** through `v1.3.0-submission` (`a89b771`) across 23–25 November.
2. Those commits share a single generic git identity (`TriLens Team <trilens@maai7103.local>`), and a few sequential commits share timestamps.
3. Local gitignored `logs/repro_access.jsonl` recorded 33 historical receipt-verified frozen-reproduction reads during local evaluation runs before default `just evaluate` was changed to `refresh_sealed=False` (making sealed replay explicit opt-in via `just evaluate-repro-sealed`), and three diagnostic MiniLM scratch runs in `experiments/wandb_export/runs.jsonl` (lines 103–105) originally wrote absolute local scratch paths from an AI-assisted session before being normalized to relative `checkpoints/scratch/` paths.

**Why this happened (stated plainly):**
- The intermediate submission was packaged and handed in as a source archive (`trilens_intermediate.zip`) without a `.git` folder. Earlier intermediate-stage work is evidenced by the **12 October 2026** TensorBoard event files (`outputs/training/tensorboard/{conn,text}/events.out.tfevents.*`), the **12 October 2026** lines 1–6 of `outputs/test_access.jsonl`, and the intermediate logs (`outputs/training/train_{scratch,finetune}.log`).
- Final-stage development initialized a fresh git repository directly from that intermediate archive on 23 November 2026 using a single shared project git identity during intensive multi-step engineering and automated verification passes.
- **No history was rewritten, grafted, or backdated** to manufacture an artificial multi-week commit graph.
- **Branch discipline:** Experimental post-submission prototypes (`v2.0-research`, e.g., extra handshake modality, SIEM exporters, watch daemon) were explicitly kept off `main` to preserve submission scope, respect the professor's feedback against over-scoping, and avoid a fourth sealed-test read.
- **Forward commit policy:** Every subsequent human team action (Apple Silicon Mac clean-checkout verification, volunteer analyst study execution if completed, and final team sign-off) is committed under each individual author's real git name and email in small, descriptive commits.

---

## 3. Specific AI-Use Disclosure

In accordance with course academic-integrity policy, we disclose the exact role of AI tools rather than minimizing or obscuring it:

- **Where AI assistance was used extensively:**
  - **Code implementation & refactoring:** Writing and refactoring substantial Python modules across `src/trilens/` (data parsers, windowing, neural architectures, calibration, evaluation harnesses, monitoring, Streamlit UI, CLI) and tooling scripts (`tools/report/fill.py`, `tools/handoff/*`, `tools/convert_conn_labeled.py`).
  - **Automated testing & red-team auditing:** Generating comprehensive pytest unit, schema-fuzzing, Zeek-parser, UI `AppTest`, and instructor-gauntlet test suites, and executing automated diagnostic checks (`docs/redteam_verification_log.md`).
  - **Planning, critique & drafting:** Producing structured audit checklists, external literature checks, diagnostic experiment scripts, and initial report/documentation drafts.
- **Where human judgment, direction, and verification own the work:**
  - Defining the clinic persona, open-world triage problem framing, asymmetric SOC cost structure, dataset/split governance, and the decision to freeze `sealed_test` rather than re-unseal for a fourth time.
  - Auditing every claim directly against raw repository outputs (`outputs/`, `experiments/`, `outputs/test_access.jsonl`) — including explicitly surfacing findings unfavorable to our model (e.g., raw HGB beating TriLens on `sealed_test`, `report_test` reuse, epoch-1 fusion selection, inverted learned CNN periodicity in Probe X2, and unexecuted Mac/human study items).
  - Running end-to-end deterministic verification (`just evaluate`, `just test`, `just lint`, `just presubmit`) and taking full collective responsibility for defending every architectural, statistical, and ethical decision orally without notes (`docs/defense_viva_guide.md`).
- **Repository hygiene:** Internal AI scorecards, master plans, and prompt transcripts are excluded from the submitted repository; only reproducible code, verified outputs, and honest technical documentation are committed.

---

## 4. Team Contribution & Sign-Off Table

*Status: Roles reflect planned/primary ownership across the three project tracks. Each team member must review, verify, and record their real-name sign-off commit before final submission.*

| Team Member | Primary Ownership Track | Specific Responsibilities & Verification Areas | Individual Viva / Sign-Off Status |
|---|---|---|---|
| **Ahmed Alhashmi** | **Data, Splits, Governance & Evaluation Integrity** | Canonical Zeek schema, 15-pair causal deduplication, pure-normal host holdout, locked 10k supervised ledger, CIC-IDS2017 & UWF adapters, `test_access.jsonl` 3-tier evidence audit, host-clustered CIs, near-duplicate audit, and clean-checkout verification | `[Pending individual git sign-off]` |
| **Majed Zawbaa** | **Models, Calibration, Open-World OOD & Ablations** | `Tier1MLP`, `ConnTransformer` (MEM SSL, Logit-Adjusted CE + SupCon), `TrafficImageCNN`, fine-tuned `all-MiniLM-L6-v2`, `DecoupledFusionModule`, Stage-1 Deep kNN OOD, sign-verified Bias+Temp calibration, 7-subset refit ablations, 5-seed evaluation, and explainability probes | `[Pending individual git sign-off]` |
| **Abdullah Alhamadi** | **Triage Product, UI/CLI, Monitoring, Handoff & Report** | Tier-0 deterministic rules & traceability, OCSF `Verdict` schema (separated confidence semantics), Streamlit triage dashboard, offline ATT&CK v19.2 evidence retrieval, 6-signal drift monitor, bounded feedback dry-run, instructor-readiness gauntlet, plain-English final report, and handoff protocol | `[Pending individual git sign-off]` |

### Pre-Submission Human-Only Gate Checklist

1. **Physical Apple Silicon Mac clean-checkout run:** Run `bash tools/handoff/mac_clean_run.sh` on a real Mac checkout of the submission tag and commit `outputs/mac_clean/{run.log,bench.json}` under a real student git identity (or leave transparently marked `[NOT RUN]`).
2. **Optional volunteer analyst mini-study (`TRILENS-STUDY-01`):** If executed with real consented volunteers (`N = 3–5`, zero PII), run `uv run --locked python tools/handoff/analyst_study_runner.py`, commit `outputs/eval/analyst_study.csv`, and re-run `tools/report/fill.py --final`; otherwise keep `[NOT RUN]` verbatim.
3. **Individual team commits & viva rehearsal:** Each member reviews `docs/final_report.md` and `docs/defense_viva_guide.md`, updates their row in Section 4 above under their own real git author identity, and verifies `uv run --locked python tools/handoff/p0_student_wizard.py`.
