# TriLens: Open-World Zeek Host-Window Triage

**MAAI-7103-001 Final Report** — Ahmed Alhashmi, Majed Zawbaa, Abdullah Alhamadi  
**Release:** v1.3.0 (frozen v1.2.0 weights; sealed receipt __SEALED_SHA__) | **Audit:** __EVAL_SHA__ | **Config:** __CFG_HASH__ | **Tests:** __N_TESTS__ passing  
*AI Disclosure:* AI assisted with code, tests, audits, planning, and drafts; the team directed every decision, verified all outputs programmatically, and owns all analyses (see companion timeline).

## 1. User, Problem, and Core Finding

TriLens is an offline triage assistant for Mariam, the lone IT admin at a 250-person clinic running Zeek without a 24/7 SOC. Most alerts come from benign triggers (Alahmadi et al., 2022), while closed-world classifiers silently clear novel attacks.

Running on local CPU without cloud APIs, TriLens maps five-minute host-windows to four verdicts: **normal**, **malicious** (known family and ATT&CK tactic), **anomalous** (open-world abstention with a reason), or **cannot assess** (guidance on corrupt or unconfigured logs).

Outputs separate **calibrated class probability**, **deferral review priority**, and **deterministic rule evidence** (Guo et al., 2017). Inline blocking, raw PCAPs, and cloud APIs stay out of scope.

__PAGE1_MECHANISM_PROSE__

## 2. System Design and Parameter Budget

TriLens separates validation, deterministic rules, fast benign screening, three modality encoders, decoupled fusion, nearest-neighbor open-world distance, and offline retrieval (Figure 1).

Isolating deterministic rules from neural weights keeps scanner, null-byte URI, host-allowlist, and multicast DNS checks auditable without altering learned weights.

![](../outputs/figures/fig1_architecture.png)

*Figure 1: TriLens pipeline showing Tier-0 rules, Tier-1 screening, pre-subsampling traffic image extraction, frozen Stage-1 encoders (`ConnTransformer`, `all-MiniLM-L6-v2`, `TrafficImageCNN`), Stage-1 `DeepKNN` distance, cross-view disagreement, and ATT&CK v19.2 retrieval.*

### 2.1 Three Modality-Specific Encoders

- **Connection sequence (scratch, 3.92M):** A four-layer Transformer reads up to 256 ordered events with continuous-only normalization and relative-time encodings. Masked pretraining precedes classification; DNS-row dropout keeps encrypted-DNS workstations normal.
- **Protocol strings (fine-tuned MiniLM, 22.71M):** Pretrained capacity targets DNS, TLS server names, HTTP hosts, user agents, and notices — where text transfers while flow language models lag trees (Mehavilla et al., 2026). MiniLM (Wang et al., 2020) replaced ModernBERT and trains strictly on external strings and enterprise hard negatives.
- **Traffic image (scratch, 0.58M):** Built from all raw records before subsampling, a dual-branch convolutional network pairs a semantic grid with rate/byte series, autocorrelation, and outbound asymmetry.

### 2.2 Decoupled Fusion and Verified Budget

Stage-1 encoders freeze before a fusion head trains with absent-view tokens and modality dropout. A fast gate skips routine traffic, and Table 1 verifies all six modules meet parameter caps.

__PARAM_TABLE__

*Table 1: Verified parameter counts across all six instantiated TriLens modules (`outputs/params/parameter_table.csv`; zero stubs).*

## 3. Data, Splits, and Evaluation Integrity

Three Zeek datasets align into one 46-column schema (Table 2). TON_IoT (Moustafa, 2021) spans five known families, one validation unknown (injection), two held-out unknowns (ransomware, backdoor), and held-out benign HTTP (__TONIOT_CLEAN_LINE__). CIC-IDS2017 (Engelen et al., 2021) and UWF-ZeekData24 (Elam et al., 2025) are zero-shot external benchmarks.

### 3.1 Deduplication, Host Overlap, and Ledger Cap

Time-ordered blocks with ten-minute embargoes block temporal leakage; exact deduplication removes __DEDUP_MOVED__ cross-split duplicates. __NEAR_DUP_PROSE__

Holding out eight pure-normal hosts removes pure-normal bridging, yet **94.5%** of development test and **87.2%** of sealed windows come from dual-role training hosts (Saeb et al., 2017). We address this via seen-versus-new stratification, host-clustered intervals, and host-disjoint folds.

A locked ledger enforces **__LEDGER_TOTAL__ of 10,000** supervised items (zero hand-labeled windows; 75 ambiguous windows audited across cutoffs; dataset noise noted in Flood et al., 2024).

### 3.2 Three-Tier Evidence Hierarchy

Our ledger logs **44 development test**, **three sealed**, and **three UWF** reads; CIC-IDS2017 was also re-run. Only the first sealed read was blind; later reads followed audit fixes, and blind UWF returned 21 benign windows before adding the campus subnet.

Because holdout reuse biases estimates (Dwork et al., 2015; Arp et al., 2022), we froze sealed splits and tag every table:

- **Tier A (Blind):** Initial sealed read only.
- **Tier B (Held-Out Reused):** Development test, post-audit sealed, CIC-IDS2017, and post-hoc UWF.
- **Tier C (Validation):** Leave-one-family-out and host-disjoint cross-validation.

__DATA_SPLIT_TABLE__

*Table 2: Canonical alignment, post-dedup counts, evidence tiers, and locked 10k ledger (`outputs/data/quality.json`, `outputs/ledger.json`, `outputs/test_access.jsonl`).*

## 4. Results: Baselines, Matched Budgets, Ablations, and Training

We track **known macro-F1**, **unknown attacks missed**, **benign false escalation** (budgeted at 2.0% or below), **unknown named as known**, and **expected cost per 1,000 windows** (missed attack 50, false malicious 3, benign escalation 1, wrong family 1, attack abstention 0.5).

### 4.1 Honest Baseline Comparison Across Tiers

On Tier A blind and Tier B sealed traffic, a plain gradient-boosted tree using the same threshold procedure beats TriLens on macro-F1, missed unknowns, escalations, and cost, with non-overlapping intervals on missed unknowns and escalations (Table 3a).

On development test traffic, TriLens beats the raw tree on macro-F1 and feasibility (1.40% vs 6.3% FPR) and beats the calibrated tree on missed unknowns and cost, yet trails connection-only and infeasible always-escalate. Four shortcut controls fail cleanly (__CONTROLS_SUMMARY_PROSE__).

__TIERED_RESULTS_TABLE__

*Table 3a: Evidence-tiered comparison across Tier A blind (`outputs/eval/v1_0_sealed_metrics.json`), Tier B reused (`outputs/eval/metrics.json`, `outputs/eval/sealed_metrics.json`, `outputs/eval/multiseed_pipeline.json`), and Tier C validation (`outputs/eval/lofo_gate_g1.json`).*

__PROPOSAL_TARGETS_TABLE__

*Table 3b: Proposal targets evaluated candidly across `report_test`, `sealed_test`, and `v1.0.0` blind splits (`outputs/eval/metrics.json`, `outputs/eval/sealed_metrics.json`).*

**Product takeaway:** TriLens does not beat a tuned tree on TON_IoT. Its narrower value is rarely inventing known families on unknown threats (5.7% blind, 3.0% post-audit vs 62.2% for max-probability trees), missing fewer known sealed attacks (3.6% vs 9.7%), catching string beacons, and transferring thresholds across networks.

### 4.2 Matched Budgets and Multi-Seed Variance

Validation-matched caps (0.5%–2.0%) remove threshold confounding (Figure 2): __MATCHED_FPR_PROSE__

Across five full-pipeline seeds (Table 3a), __MULTISEED_PROSE__ Five-seed averaging without retraining __ENSEMBLE_PROSE__

![](../outputs/figures/fig2_matched_fpr.png)

*Figure 2: Tier B (`report_test`) unknown attacks missed vs. benign false escalation at validation-matched caps (0.5%–2.0%) with host-clustered 95% intervals (`outputs/eval/matched_workload.json`).*

### 4.3 Refit Modality Ablations and Stacking Diagnosis

Test-time masking biases importance (Hooker et al., 2019). Masking our traffic image leaves macro-F1 flat (0.940 vs 0.941) while spiking escalations to 58.8% solely because the distance detector never saw zeroed embeddings.

Refitting fusion and the distance bank across all seven subsets and five seeds at matched caps yields a fair test (Table 4, Figure 3): __REFIT_ABLATION_PROSE__

Epoch-1 selection in four of five seeds reflects stacking leakage on in-sample Stage-1 embeddings (Wolpert, 1992) plus checkpointing on a non-deployed score over 113 injection windows. Our string audit isolates text's niche: __TEXT_AUDIT_PROSE__

![](../outputs/figures/fig3_refit_ablations.png)

*Figure 3: Tier B (`report_test`) 7-subset × 5-seed refit modality ablations (mean ± SD) with Shapley values and two simple late-fusion baselines (`outputs/eval/refit_modality_ablations.json`).*

__REFIT_AND_ABLATION_TABLE__

*Table 4: Tier B (`report_test`) 7-subset × 5-seed refit modality ablations, Shapley shares, simple late-fusion baselines, and structural checks (`outputs/eval/refit_modality_ablations.json`, `outputs/eval/ablations.csv`).*

### 4.4 Training and Loss Choices

Removing contrastive loss drops connection validation F1 to 0.941, removing pretraining drops test F1 to 0.906, and removing hard negatives hurts strings; weight averaging gave zero lift and SGD stalled at 0.564.

Inverse-frequency cross-entropy led single-seed validation F1 (0.990 vs 0.975); __LOSS_CHOICE_PROSE__

## 5. Trust and Safety: Calibration, Cost, Robustness, and Monitoring

### 5.1 Calibration and Cost Decomposition

Prior recovery plus regularized bias-and-temperature scaling (Menon et al., 2021) cuts fused expected calibration error (ECE) from 0.3422 to 0.0052 (Figure 4a). Because 98–99% of known items sit in the top bin, headline ECE mostly reflects easy cases (Roelofs et al., 2022). __CALIBRATION_DEEP_PROSE__ Scaling restores probabilities that soften under shift (Ovadia et al., 2019).

Cost decomposition exposes our main bottleneck (Figure 4b): __COST_DECOMP_PROSE__ Discounting distance below three events cut benign alarms from 2.39% to 0.49% at zero recall on 55 sparse unknowns. TriLens stays 48–56% cheaper than calibrated trees across five scenarios, though cost barely rewards abstaining (0.5) over wrong families (1.0).

![](../outputs/figures/fig4_reliability_cost_decomp.png)

*Figure 4: (a) 15-bin reliability diagram with per-bin counts before and after calibration; (b) Exact S1 expected-cost decomposition showing __SPARSE_COST_COUNT__ sparse 1–2 event unknown windows driving __SPARSE_COST_SHARE__ of total cost (`outputs/eval/cost_decomposition.json`).*

### 5.2 Threshold Stability, Robustness, and Drift Monitoring

Bootstrap intervals confirm the acceptance threshold is flat across [0.03, 0.97], while distance ([0.18, 0.34]) and disagreement ([0.69, 0.77]) are tightly identified. __THRESHOLD_TRANSFER_PROSE__

Across stress suites (Figure 5a), IP, port, and 37-day clock shifts cause **0.0%** flips, TLS blackouts hold __R2_BLACKOUT_F1__ F1, and corruption holds through 75% severity. Two limits remain: 5,000 decoy benign events drop F1 to **0.210** (256-event subsampling drowns attacks), and un-stringed beacons evade single-window detection.

Online, our Wilson-bounded monitor (Figure 5b) emits **__MONITOR_FALSE_ALERTS__** normal false alerts and catches shifts in **__MONITOR_LATENCY__ windows**; maintainers check Zeek health, refresh site calibration, or update allowlists.

![](../outputs/figures/fig5_robustness_monitoring.png)

*Figure 5: (a) Five-level stress curves across R1–R6 (`outputs/eval/robustness.csv`); (b) 300-window real frozen-verdict drift replay with Wilson bounds (`outputs/monitoring/drift_simulation.json`).*

## 6. Efficiency and Cross-Network Generalization

### 6.1 Scoped CPU Latency and Memory

We separate single-window latency from batched throughput and streaming RAM from full evaluation RAM (Table 5a). __EFFICIENCY_SCOPED_PROSE__

MiniLM cuts parameters over 80% vs ModernBERT while speeding CPU scoring over 5× and lifting string AUROC. __PLATFORM_HONEST_PROSE__

__EFFICIENCY_TABLE__

*Table 5a: Scoped CPU latency (warm batch-1 full path vs. batch-16 throughput) and peak memory (streaming vs. full eval; `outputs/eval/efficiency.json`, `outputs/eval/metrics.json`).*

### 6.2 Host Novelty and Cross-Network Transfer

Host-history stratification isolates novelty (Table 5b): __SEEN_NEW_HOST_PROSE__

Across unseen networks (Tier B), __CROSS_NET_PROSE__ CIC-IDS2017 excludes 373 mixed windows (371 botnet); UWF-ZeekData24 retains a seasonal capture confound.

__GENERALIZATION_TABLE__

*Table 5b: Seen-vs-new-host split, 3-fold host-disjoint CV, and cross-network transfer on CIC-IDS2017 and UWF-ZeekData24 alongside raw and calibrated HGB (`outputs/eval/forensic_audits.json`, `outputs/eval/cic2017_eval.json`, `outputs/eval/uwf_posthoc_localnets.json`).*

## 7. Explainability Probes, Rules, and Failure Analysis

### 7.1 Controlled Explainability Probes

Six controlled probes separate mechanisms from shortcuts (Table 6a). MiniLM separates generated domains from CDN hashes (2.67% FPR), preserves 0% attack suppression, resists TLD swaps, and raises risk on 11 of 12 minimal pairs.

Crucially, deterministic 90-second autocorrelation isolates beacons at **0.973 AUROC**, while the **learned traffic-image network scores 0.219 (inverted)** because training attacks lack beacons. Offline ATT&CK retrieval hits **Hit@3 = __RETRIEVAL_HIT3__** (meeting 0.85) and **MRR@3 = __RETRIEVAL_MRR3__**.

__PROBES_TABLE__

*Table 6a: Controlled explainability probes (`outputs/eval/probes.json`) and ATT&CK retrieval (`outputs/eval/retrieval_eval.json`).*

### 7.2 Rule Traceability and Failure Buckets

Every deterministic rule traces to an observed development failure (Table 6b); disabling rules leaves TON_IoT cost flat because rules target live scanners, null-byte URIs, and multicast DNS.

Our failure taxonomy (Table 6c) maps top buckets to mitigations; eight-round QA, live clinic regressions (19 of 19), and automated input tests live in the companion verification log.

__RULE_TRACE_TABLE__

*Table 6b: Deterministic Tier-0 rule traceability linking each active rule to an observed development failure (`configs/rules.toml`, `docs/decisions.md`).*

__FAILURES_TABLE__

*Table 6c: Top mutually exclusive failure buckets per split with linked actions (`outputs/eval/failure_taxonomy.csv`).*

## 8. Insights, Alert Budget, Study, Limitations, and Ethics

### 8.1 Practical Insights and Clinic Alert Budget

- **Sparse-window dominance:** __SPARSE_COST_SHARE__ of cost comes from __SPARSE_COST_COUNT__ one-or-two-event unknown windows, questioning standalone scoring of two connections.
- **Thresholds fail before rankings:** Calibrated trees rank UWF at 0.926 AUROC yet recall 0.6% at their frozen threshold.
- **Base-rate fallacy (Axelsson, 2000):** Precision falls from **92.3%** at 16.2% prevalence to **38.7%** at 1% and **5.9%** at 0.1%.
- **Distance alarms drive sealed errors:** Over half of sealed benign errors (93 windows) stem from nearest-neighbor distance, requiring onboarding.

Across an eight-hour shift, 250 clinic hosts generate **24,000 windows**, or **12,000 active windows** at half occupancy. At the 1.40% development rate, Mariam gets **~168 false alerts/day**, rising to **~438/day** at the 3.65% sealed rate. __ALERT_DEDUP_PROSE__

Bounded feedback fits a linear head on frozen embeddings (loss 0.693 to 0.255 within 10k). __ANALYST_STUDY_LINE__

### 8.2 Harms, Licensing, and Open Work

Missed ransomware risks downtime, while false malicious alarms risk isolating vital hosts. TriLens limits both by forbidding inline blocking, routing unfamiliar traffic to human review, separating probability from urgency and rules, and guiding on corrupt logs.

Commercial use requires retraining off non-commercial Tranco and academic TON_IoT. Open priorities: physical Mac run, volunteer study, pre-registered external test, sparse-window label audit, and rarity-preserving sampling.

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
