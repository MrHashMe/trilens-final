# TriLens: Open-World Zeek Host-Window Triage

**MAAI-7103-001 Final Report** — Ahmed Alhashmi, Majed Zawbaa, Abdullah Alhamadi  
**Release:** v1.4.0 (frozen v1.2.0 weights; sealed receipt __SEALED_SHA__) | **Audit:** __EVAL_SHA__ | **Config:** __CFG_HASH__ | **Tests:** __N_TESTS__ passing  
*AI Disclosure:* AI assisted with code, tests, audits, and drafts; the team directed decisions, verified outputs programmatically, and owns all analyses (timeline).

## 1. User, Problem, and Core Finding

TriLens is an offline triage assistant for Mariam, lone IT admin at a 250-person clinic running Zeek without a 24/7 SOC. Benign triggers dominate alerts (Alahmadi et al., 2022), while closed-world models clear novel attacks.

On CPU, TriLens maps five-minute host-windows to **normal**, **malicious** (known family, ATT&CK tactic), **anomalous** (abstention), or **cannot assess** (corrupt-log guidance), separating **calibrated probability**, **review priority**, and **rule evidence** (Guo et al., 2017); inline blocking and PCAPs stay out of scope.

__PAGE1_MECHANISM_PROSE__

## 2. System Design and Parameter Budget

TriLens separates validation, rules, fast screening, three encoders, decoupled fusion, distance abstention, and offline retrieval (Figure 1), keeping scanner, null-byte URI, allowlist, and multicast DNS rules auditable without editing weights.

![](../outputs/figures/fig1_architecture.png)

*Figure 1: TriLens pipeline showing Tier-0 rules, Tier-1 screening (with short-circuit bypass), pre-subsampling traffic image extraction, frozen Stage-1 encoders (`ConnTransformer`, `all-MiniLM-L6-v2`, `TrafficImageCNN`), Stage-1 `DeepKNN` distance, cross-view disagreement, and ATT&CK v19.2 retrieval.*

### 2.1 Three Modality-Specific Encoders

- **Connection sequence (scratch, 3.92M):** Four-layer Transformer (<=256 events) with continuous scaling, relative times, masked pretraining, and DNS-row dropout.
- **Protocol strings (fine-tuned MiniLM, 22.71M):** Scores DNS, TLS, HTTP, user agents, and notices, where text transfers while flow LLMs lag trees (Mehavilla et al., 2026); MiniLM (Wang et al., 2020) replaced ModernBERT using external strings and hard negatives.
- **Traffic image (scratch, 0.58M):** Built pre-subsampling from all records: semantic grid, rate/byte series, 150s lag autocorrelation, and outbound asymmetry.

### 2.2 Decoupled Fusion and Verified Budget

Frozen encoders feed fusion trained with absent-view tokens and modality dropout; a fast gate skips routine traffic. Table 1 verifies all six modules meet caps.

__PARAM_TABLE__

*Table 1: Verified parameter counts across all six instantiated TriLens modules (`outputs/params/parameter_table.csv`; zero stubs).*

## 3. Data, Splits, and Evaluation Integrity

Three Zeek datasets share one 46-column schema (Table 2): TON_IoT (Moustafa, 2021) spans five known families, validation unknown injection, held-out ransomware/backdoor, and benign HTTP (__TONIOT_CLEAN_LINE__); CIC-IDS2017 (Engelen et al., 2021) and UWF-ZeekData24 (Elam et al., 2025) test zero-shot transfer.

### 3.1 Deduplication, Host Overlap, and Ledger Cap

Time-ordered blocks and ten-minute embargoes prevent temporal leakage; deduplication drops __DEDUP_MOVED__ cross-split duplicates. __NEAR_DUP_PROSE__ Holding out eight pure-normal hosts prevents bridging, yet **__HOST_OVERLAP_DEV__** of dev test and **__HOST_OVERLAP_SEALED__** of sealed windows share dual-role training hosts (Saeb et al., 2017), handled via host stratification, clustered CIs, and host-disjoint folds. Our locked ledger caps training at **__LEDGER_TOTAL__/10,000** items (0 hand-labeled; 75 ambiguous audited; Flood et al., 2024).

### 3.2 Three-Tier Evidence Hierarchy

Our immutable __LEDGER_LINES_TOTAL__-line ledger logs **__N_REP_READS__ dev test**, **__N_SEALED_READS__ sealed**, and **__N_UWF_READS__ UWF** reads (plus CIC-IDS2017 and historical 6 sealed / 6 UWF local replays; 0 new sealed). Only the first sealed read was blind; later reads followed audit fixes, blind UWF yielded 21 benign windows before adding the campus subnet, and defaults skip sealed splits. Because reuse biases holdouts (Dwork et al., 2015; Arp et al., 2022), sealed splits stay frozen and tables label tiers:

- **Tier A (Blind):** Initial sealed read only.
- **Tier B (Reused):** Dev test, post-audit sealed, CIC-IDS2017, post-hoc UWF.
- **Tier C (Val):** Leave-one-family-out and host-disjoint CV.

__DATA_SPLIT_TABLE__

*Table 2: Canonical alignment, post-dedup counts, evidence tiers, and locked 10k ledger (`outputs/data/quality.json`, `outputs/ledger.json`, `outputs/test_access.jsonl`).*

## 4. Results: Baselines, Matched Budgets, Ablations, and Training

Our **primary metric** is **unknown attacks missed at <= 2.0% benign FPR**, summarized by cost **S1** per 1,000 windows (missed 50, false malicious 3, benign review 1, wrong family 1, attack abstention 0.5), replacing proposal S0 (missed 50, benign review 2, false malicious 1), which inverted incentives. We also track **known macro-F1** and **unknowns named as known**.

### 4.1 Honest Baseline Comparison Across Tiers

On Tier A blind traffic, max-probability trees beat TriLens on F1, misses, FPR, and cost (naming 62.2% of unknowns; same-procedure trees missed 87.0%, S1 3,507 before repair). On Tier B sealed traffic, repaired same-procedure trees beat TriLens with non-overlapping CIs on misses and FPR (Table 3a). On dev test, TriLens beats raw trees on F1 and feasibility (1.40% vs 6.3% FPR) and calibrated trees on misses and cost, trailing connection-only and infeasible always-escalate. Shortcut controls fail (__CONTROLS_SUMMARY_PROSE__).

__TIERED_RESULTS_TABLE__

*Table 3a: Evidence-tiered comparison across Tier A blind (`outputs/eval/v1_0_sealed_metrics.json`), Tier B reused (`outputs/eval/metrics.json`, `outputs/eval/sealed_metrics.json`, `outputs/eval/multiseed_pipeline.json`), and Tier C validation (`outputs/eval/lofo_gate_g1.json`). Bracketed intervals use `host×hour` clustering (521 clusters); 82-host intervals appear in §6.2. †Host-disjoint Stage-1 kNN distance AUC on known attacks vs. benign (`__H2_OOD_KNN_AUC__`; `1-P(normal)` attack-vs-benign AUC = `__H2_ATK_VS_BEN_AUC__` vs. Conn-only `__H2_CONN_ATK_VS_BEN_AUC__`, Cal-HGB `__H2_CAL_HGB_ATK_VS_BEN_AUC__`).*

__PROPOSAL_TARGETS_TABLE__

*Table 3b: Proposal targets evaluated candidly across `report_test`, `sealed_test`, and `v1.0.0` blind splits (`outputs/eval/metrics.json`, `outputs/eval/sealed_metrics.json`).*

**Product takeaway:** TriLens trails tuned trees on TON_IoT. Its niche is avoiding false family labels vs max-probability trees (5.7% blind, 3.0% sealed vs 62.2%; same-procedure trees 0.0%, five-seed TriLens 0.4%–74.4%), fewer missed known sealed attacks (3.6% vs 9.7%), string beacons, and cross-network threshold transfer.

### 4.2 Matched Budgets and Multi-Seed Variance

Validation-matched caps (0.5%–2.0%) remove threshold confounding (Figure 2): __MATCHED_FPR_PROSE__ Across five pipeline seeds (Table 3a), __MULTISEED_PROSE__ Five-seed averaging without retraining __ENSEMBLE_PROSE__

![](../outputs/figures/fig2_matched_fpr.png)

*Figure 2: Tier B (`report_test`) matched-budget evaluation (`outputs/eval/matched_workload.json`): (a) unknown attacks missed vs. benign false escalation across core systems at 0.5%–2.0% validation caps with host-clustered 95% CIs (highlighting infeasible raw-tree floor and relaxed argmax); (b) five A6 novelty detectors (`Stage-1 kNN`, `Fused kNN`, `MSP`, `Energy`, `Mahalanobis`) across validation caps.*

### 4.3 Refit Modality Ablations and Stacking Diagnosis

Test-time masking biases importance (Hooker et al., 2019): masking image keeps F1 flat (0.940 vs 0.941) but spikes FPR to 58.8% via zeroed distance inputs. Seven-subset, five-seed refits at matched caps isolate true gains (Table 4, Figure 3): __REFIT_ABLATION_PROSE__

Epoch-1 selection in 4/5 seeds reflects stacking leakage on in-sample Stage-1 embeddings (Wolpert, 1992) and checkpointing on a non-deployed score over 113 injection windows. Our string audit isolates text's niche: __TEXT_AUDIT_PROSE__

![](../outputs/figures/fig3_refit_ablations.png)

*Figure 3: Tier B (`report_test`) modality attribution (`outputs/eval/refit_modality_ablations.json`): (a) 7-subset × 5-seed refit ablations and two late-fusion baselines (`Logit Avg`, `Val LogReg +2.2k lbl`) at 2% val cap (mean ± SD); (b) exact 5-seed modality Shapley values across Known F1, Unknown Caught, and Beacon Challenge.*

__REFIT_AND_ABLATION_TABLE__

*Table 4: Tier B (`report_test`) 7-subset × 5-seed refit ablations, late-fusion baselines, 0-val-label fair fusion & joint-cap selective switch (matched-window no-skip latencies __FAIR_LAT_CAPTION__; `outputs/eval/fair_fusion_and_switch.json`), and structural ablations (`outputs/eval/ablations.csv`).*

### 4.4 Training and Loss Choices

Dropping contrastive loss cuts connection val F1 to 0.941, dropping hard negatives hurts strings, and dropping pretraining drops test F1 to 0.906 (cost 596 at infeasible 4.08% FPR). Weight averaging gave zero lift; SGD stalled at 0.564.

Inverse-frequency cross-entropy led single-seed val F1 (0.990 vs 0.975), __LOSS_CHOICE_PROSE__

## 5. Trust and Safety: Calibration, Cost, Robustness, and Monitoring

### 5.1 Calibration and Cost Decomposition

__CAL_HEADLINE_PROSE__ Because 98–99% of known items sit top-bin, headline ECE reflects easy cases (Roelofs et al., 2022). __CALIBRATION_DEEP_PROSE__ Calibration degrades under shift (Ovadia et al., 2019); abstention shares track the first gate firing.

Cost decomposition exposes our main bottleneck (Figure 4c): __COST_DECOMP_PROSE__ __SPARSE_DISCOUNT_PROSE__ __COST_SAVINGS_PROSE__

![](../outputs/figures/fig4_reliability_cost_decomp.png)

*Figure 4: (a) 15-bin reliability diagram with per-bin counts before and after calibration; (b) Selective risk-coverage trade-off (`outputs/eval/risk_coverage.csv`); (c) Exact S1 expected-cost decomposition showing __SPARSE_COST_COUNT__ sparse 1–2 event unknown windows driving __SPARSE_COST_SHARE__ of total cost (`outputs/eval/cost_decomposition.json`).*

### 5.2 Threshold Stability, Robustness, and Drift Monitoring

Bootstraps confirm acceptance threshold flatness across [0.03, 0.97], while distance ([0.18, 0.34]) and disagreement ([0.69, 0.77]) stay tightly identified. __THRESHOLD_TRANSFER_PROSE__

__ROBUSTNESS_PROSE__

Online, our Wilson-bounded monitor (Figure 5b) emits **__MONITOR_FALSE_ALERTS__** normal false alerts and catches shifts in **__MONITOR_LATENCY__ windows**; maintainers check Zeek health, recalibrate, or update allowlists.

![](../outputs/figures/fig5_robustness_monitoring.png)

*Figure 5: (a) Five-level stress curves across R1–R6 (`L0–L4`: R1 10%–75% dropout, R2 25%–100% blackout, R3 ±2–30s jitter, R4 +50..+5k decoys, R5 25%–100% corruption, R6 IP/port/+37d shift; `outputs/eval/robustness.csv`); (b) 300-window real frozen-verdict drift replay across Regime 1 (`Clean baseline`), Regime 2 (`Backdoor + String Blackout`), and Regime 3 (`HTTP Rollout + Malformed Burst`, first alerts `w=109, 212`; `outputs/monitoring/drift_simulation.json`).*

## 6. Efficiency and Cross-Network Generalization

### 6.1 Scoped CPU Latency and Memory

Table 5a separates single-window latency from batched throughput and streaming from full-eval RAM. __EFFICIENCY_SCOPED_PROSE__ __PER_STAGE_LATENCY_PROSE__ MiniLM cuts parameters >80% vs ModernBERT, speeds CPU scoring >5×, and lifts string AUROC. __PLATFORM_HONEST_PROSE__

__EFFICIENCY_TABLE__

*Table 5a: Scoped CPU latency (warm batch-1 full shipped path with Tier-1 skip, warm batch-1 Conn-only path, and batch-16 throughput; __EFFICIENCY_LAT_NOTE__) and peak memory (streaming vs. full eval; `outputs/eval/efficiency.json`, `outputs/eval/metrics.json`).*

### 6.2 Host Novelty and Cross-Network Transfer

Host stratification exposes severe confounding (Table 5b): __SEEN_NEW_HOST_PROSE__ Across unseen networks (Tier B), __CROSS_NET_PROSE__ CIC-IDS2017 excludes 373 mixed windows (371 botnet); UWF-ZeekData24 retains a seasonal confound.

__GENERALIZATION_TABLE__

*Table 5b: Seen-vs-new-host split, 3-fold host-disjoint CV, and cross-network transfer on CIC-IDS2017 and UWF-ZeekData24 alongside raw and calibrated HGB (`outputs/eval/forensic_audits.json`, `outputs/eval/cic2017_eval.json`, `outputs/eval/uwf_posthoc_localnets.json`). †kNN distance on known attacks vs. benign (`1-P(normal)` = `__H2_ATK_VS_BEN_AUC__`).*

## 7. Explainability Probes, Rules, and Failure Analysis

### 7.1 Controlled Explainability Probes

Six probes test each view (Table 6a): MiniLM separates DGAs from CDN hashes (2.67% FPR), keeps 0% suppression, resists TLD swaps, and rises on 11/12 minimal pairs; deterministic 90-second autocorrelation isolates beacons (**0.973 AUROC**) while **learned image scores 0.219 (inverted)**; outbound asymmetry catches direct-IP uploads, triggers backup FPs (>100 KB), and misses chunked exfiltration (<10 KB/flow). ATT&CK retrieval hits **Hit@3 = __RETRIEVAL_HIT3__** (target 0.85), **MRR@3 = __RETRIEVAL_MRR3__**. __PROBE_SYNTHESIS_PROSE__

__PROBES_TABLE__

*Table 6a: Controlled explainability probes (`outputs/eval/probes.json`), mechanism counterfactual faithfulness (`outputs/eval/workbook_experiments.json`), and ATT&CK retrieval (`outputs/eval/retrieval_eval.json`).*

### 7.2 Rule Traceability and Failure Buckets

Table 6b separates failure-driven rules (credential/SQLi mislabelling, null-byte fuzzing, multicast DNS strings) from scanner and allowlist policies; disabling rules leaves TON_IoT cost flat. Table 6c links failure buckets to actions; nine-round QA and clinic regressions (19/19) sit in the companion log.

__RULE_TRACE_TABLE__

*Table 6b: Deterministic Tier-0 rule traceability separating observed development failures from proactive/policy rules (`configs/rules.toml`, `docs/decisions.md`).*

__FAILURES_TABLE__

*Table 6c: Top mutually exclusive failure buckets per split with linked actions (`outputs/eval/failure_taxonomy.csv`).*

## 8. Insights, Alert Budget, Study, Limitations, and Ethics

### 8.1 Practical Insights and Clinic Alert Budget

- **Sparse-window dominance:** __SPARSE_COST_SHARE__ of cost stems from __SPARSE_COST_COUNT__ 1–2-event unknowns, best solved via causal host history.
- **Thresholds fail before rankings:** Calibrated trees rank UWF at 0.926 AUC yet recall 0.6% frozen.
- **Base-rate fallacy (Axelsson, 2000):** Precision falls from **92.3%** (16.2%) to **38.7%** (1%) and **5.9%** (0.1%).
- **Distance drives sealed errors:** Over half of sealed benign errors (93 windows) stem from distance, needing onboarding.

Per eight-hour shift, 250 hosts produce **12,000 active windows** (half occupancy): **~168 false alerts/day** at 1.40% dev FPR or **~438/day** at 3.65% sealed FPR. __ALERT_DEDUP_PROSE__ Policy winner shifts with prevalence (Table 7): calibrated trees edge TriLens at 0.1%, TriLens leads at 0.15%, connection-only leads at 1%–16.2%, and raw trees breach 2.0%.

__CLINIC_PREVALENCE_TABLE__

*Table 7: Clinic prevalence & staffing sensitivity holding conditional rates fixed from `report_test` (`12,000` active windows/shift, `2` min/review before grouping; `Min/Shift` at 1.0% counts benign + attack reviews [543 m ≈ 9.1 h] vs. prose benign-only `5.6–14.6 h/day`, far above Mariam's 60-min / `K=30` shift budget; `outputs/eval/clinic_prevalence_sensitivity.csv`, `outputs/eval/workbook_experiments.json`).*

Bounded feedback fits a linear head on frozen embeddings (loss 0.693 to 0.255 within 10k). __ANALYST_STUDY_LINE__

### 8.2 Deployment Recommendation, Harms, Privacy, and Open Work

**Recommendation:** Deploy connection-only plus distance on lean clinics, or full TriLens after onboarding when string beacons matter; never deploy uncalibrated trees solo.

Missed ransomware risks downtime; false malicious labels risk isolating vital hosts. TriLens forbids inline blocking, escalates unfamiliar traffic, separates probability, urgency, and rules, and guides on corrupt logs. Local metadata, optional IP pseudonymization, and bounded retention protect privacy; commercial use requires replacing non-commercial Tranco and TON_IoT. Open work: Mac run, volunteer study, pre-registered external test, sparse-label audit, and rarity-preserving sampling.

## References

1. Alahmadi et al. (2022). *99% False Positives*. USENIX Security.
2. Arp et al. (2022). *ML in Computer Security*. USENIX Security.
3. Axelsson (2000). *Base-Rate Fallacy in IDS*. ACM TISSEC.
4. Buçinca et al. (2021). *To Trust or to Think*. CSCW.
5. Dwork et al. (2015). *Reusable Holdout*. Science.
6. Elam et al. (2025). *UWF-ZeekData24*. Data 10(5):59.
7. Engelen et al. (2021). *CICIDS2017 Audit*. IEEE SPW.
8. Flood et al. (2024). *NIDS Dataset Smells*. EuroS&P.
9. Guo et al. (2017). *Calibration of Neural Networks*. ICML.
10. Hooker et al. (2019). *ROAR Benchmark*. NeurIPS.
11. Mehavilla et al. (2026). *Flow-Based IDS LLMs*. AI Review 59(2).
12. Menon et al. (2021). *Logit Adjustment*. ICLR.
13. Moustafa (2021). *TON_IoT Datasets*. SCS 72.
14. Ovadia et al. (2019). *Uncertainty Under Shift*. NeurIPS.
15. Roelofs et al. (2022). *Calibration Error Bias*. AISTATS.
16. Saeb et al. (2017). *Subject-Wise Splits*. GigaScience.
17. Wang et al. (2020). *MiniLM*. NeurIPS.
18. Wolpert (1992). *Stacked Generalization*. Neural Networks 5(2).
