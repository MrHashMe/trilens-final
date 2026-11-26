# TriLens: Open-World Zeek Host-Window Triage

**MAAI-7103-001 Final Report** — Ahmed Alhashmi, Majed Zawbaa, Abdullah Alhamadi  
**Release:** v1.4.3 (frozen v1.2.0 weights; sealed receipt __SEALED_SHA__) | **Audit:** __EVAL_SHA__ | **Config:** __CFG_HASH__ | **Tests:** __N_TESTS__ passing  
*AI Disclosure:* AI assisted with code, tests, and audits; the team directed all design decisions, verified outputs programmatically, and authored this analysis (see development timeline).

## 1. User, Problem, Evidence Tiers, and Core Finding

TriLens triages Zeek logs offline for Mariam, sole IT admin at a 250-person clinic lacking a 24/7 SOC, where benign alerts dominate (Alahmadi et al., 2022) and closed-world models miss novel attacks. On CPU, five-minute host-windows map to **normal**, **malicious** (family, ATT&CK tactic), **anomalous** (abstention), or **cannot assess** (corrupt-log guidance), separating **calibrated probability**, **Tier-1 screen**, **review priority**, and **rule evidence** (Guo et al., 2017); blocking and PCAPs are excluded.

To control holdout-reuse bias (Dwork et al., 2015; Arp et al., 2022), tables label **evidence tiers**: **Tier A (Blind)** is our sole untouched v1.0 sealed read; **Tier B (Reused)** covers dev test, post-audit sealed, and cross-network sets; **Tier C (Validation)** covers leave-one-family-out and host-disjoint folds.

**Core finding and recommendation:** Across five seeds on dev test, full TriLens averages **__MS_F1_MEAN__ ± __MS_F1_SD__** known F1 and **__MS_LK_MEAN__ ± __MS_LK_SD__** missed unknowns; shipped seed 101 (**__S101_F1__** F1) is the best of five. On __UNK_TOTAL__ unseen attacks, **__UNK_KNN__/__UNK_ABST__ abstentions (__UNK_KNN_PCT__)** use distance and **__UNK_DIS__** disagreement; dropping disagreement holds misses at __A0_LK_PCT__ yet cuts string-beacon recall **__A0_BC_PCT__ to __A5_BC_PCT__**. Trees and connection-only beat full TriLens on static TON_IoT cost. **Recommendation:** deploy connection-only plus distance on lean clinics, full TriLens only for string/beacon triage, and never uncalibrated trees solo.

## 2. System Design and Parameter Budget

TriLens separates validation, rules, fast screening, three encoders, decoupled fusion, distance abstention, and ATT&CK retrieval (Figure 1), keeping scanner, null-byte URI, allowlist, and local-discovery rules outside weights.

![](../outputs/figures/fig1_architecture.png)

*Figure 1: TriLens pipeline showing Tier-0 rules, Tier-1 screen (short-circuit bypass; Tier-2 neural skipped), pre-subsampling traffic image extraction, frozen Stage-1 encoders (`ConnTransformer`, `all-MiniLM-L6-v2`, `TrafficImageCNN`), Stage-1 `DeepKNN` distance, cross-view disagreement, runnable `full` vs. `conn_only` policies, and ATT&CK v19.2 retrieval.*

### 2.1 Three Modality-Specific Encoders

- **Connection sequence (scratch, 3.92M):** Four-layer Transformer (<=256 events) with continuous-only scaling, relative timestamps, masked pretraining, and DNS-row dropout.
- **Protocol strings (MiniLM, 22.71M):** Fine-tunes MiniLM's top two layers (Wang et al., 2020) strictly on external DNS, URI, TLS, and user-agent strings plus hard negatives—transferring language where flow LLMs trail trees (Mehavilla et al., 2026)—replacing 151M ModernBERT after profiling.
- **Traffic image (scratch, 0.58M):** Built pre-subsampling (60×32 semantic raster, spectral branches, 150s autocorrelation, outbound byte asymmetry). This 2D encoder replaced our proposed Edge-GNN because single-host Zeek windows form star ego graphs with no multi-hop topology.

### 2.2 Decoupled Fusion and Verified Budget

Stage-1 encoders freeze before Stage-2 fusion trains with absent-view tokens and modality dropout, keeping distance blackout-safe. Tier-1 screens routine traffic separately, and runnable connection-only skips text, image, and fusion with verified parity (Table 1).

__PARAM_TABLE__

*Table 1: Verified parameter counts across all six instantiated TriLens modules (`outputs/params/parameter_table.csv`; zero stubs).*

## 3. Data, Splits, and Evaluation Integrity

Three Zeek datasets share a 46-column schema (Table 2): TON_IoT (Moustafa, 2021) spans five known families, val injection, held-out backdoor/ransomware, and benign HTTP (__TONIOT_CLEAN_LINE__); CIC-IDS2017 (Engelen et al., 2021) and UWF-ZeekData24 (Elam et al., 2025) test zero-shot transfer.

### 3.1 Deduplication, Host Overlap, and Ledger Cap

Time-ordered blocks and ten-minute embargoes block leakage, removing __DEDUP_MOVED__ exact cross-split duplicates. Removing near-duplicates (>=0.999 train cosine: dev __NDUP_DEV_PCT__) shifts F1 to __NDUP_F1__ and misses to __NDUP_LK_PCT__ (calibrated trees __NDUP_CAL_ALL_F1__ to __NDUP_CAL_RM_F1__), dropping __NDUP_DOS_DROPPED__/__NDUP_DOS_TOTAL__ repetitive DoS bursts. Eight held-out benign hosts stop normal bridging, yet **__HOST_OVERLAP_DEV__** dev and **__HOST_OVERLAP_SEALED__** sealed windows share dual-role train hosts (Saeb et al., 2017), addressed via host stratification, clustered CIs, and host-disjoint folds. Our locked ledger caps supervision at **__LEDGER_TOTAL__/10,000** (zero hand-labelled; 75 ambiguous audited; Flood et al., 2024).

### 3.2 Split-Access Accounting

Our immutable __LEDGER_LINES_TOTAL__-line ledger logs **__N_REP_READS__ dev**, **__N_SEALED_READS__ sealed**, and **__N_UWF_READS__ UWF** reads (plus CIC-IDS2017); separate gitignored local logs add __N_REPRO_SEA__ historical sealed and __N_REPRO_UWF__ UWF replays plus dev rebuilds (zero new sealed reads since v1.2). Only read 1 was blind, and blind UWF gave 21 benign windows before adding the campus subnet; defaults skip sealed splits and freeze the v1.2 receipt.

__DATA_SPLIT_TABLE__

*Table 2: Canonical alignment, post-dedup counts, evidence tiers, and locked 10k ledger (`outputs/data/quality.json`, `outputs/ledger.json`, `outputs/test_access.jsonl`).*

## 4. Results: Baselines, Matched Budgets, Ablations, and Training

Our **primary metric** is **unknown attacks missed at <=2.0% benign false escalation**, summarized by expected **cost S1 per 1,000 windows**. One unit equals one routine two-minute benign alert triage: missing an attack costs 50 (~2 hours incident response), false malicious risking host isolation costs 3, wrong family costs 1, and abstention costs 0.5—fixing incentive-inverted S0 (benign 2, false malicious 1).

### 4.1 Honest Baseline Comparison Across Tiers

On Tier A blind and Tier B sealed data, tuned trees beat TriLens on F1, misses, FPR, and cost while falsely naming __V10_MAX_NAMED_PCT__ of blind unknowns (Table 3a). On dev test, TriLens beats raw trees on F1 and alert feasibility (__DEV_TRI_FPR_PCT__ vs __DEV_RAW_FPR_PCT__ FPR) and beats calibrated trees on misses and cost, trailing connection-only and infeasible always-escalate; four shortcut controls fail (max F1 __CTRL_MAX_F1__).

__TIERED_RESULTS_TABLE__

*Table 3a: Evidence-tiered comparison across Tier A blind (`outputs/eval/v1_0_sealed_metrics.json`), Tier B reused (`outputs/eval/metrics.json`, `outputs/eval/sealed_metrics.json`, `outputs/eval/multiseed_pipeline.json`), and Tier C validation (`outputs/eval/multiseed_pipeline.json`). __OOD_DENOM_CAPTION__ Bracketed intervals use `host×hour` clustering (521 clusters); 82-host intervals appear in §6.2. †Host-disjoint Stage-1 kNN distance AUC on known attacks vs. benign (`__H2_OOD_KNN_AUC__`; `1-P(normal)` attack-vs-benign AUC = `__H2_ATK_VS_BEN_AUC__` vs. Conn-only `__H2_CONN_ATK_VS_BEN_AUC__`, Cal-HGB `__H2_CAL_HGB_ATK_VS_BEN_AUC__`).*

__PROPOSAL_TARGETS_TABLE__

*Table 3b: Proposal targets evaluated candidly across `report_test`, `sealed_test`, and `v1.0.0` blind splits (`outputs/eval/metrics.json`, `outputs/eval/sealed_metrics.json`).*

**Takeaway:** TriLens trails tuned trees on static TON_IoT averages; its verified strengths are suppressing false family names on unknowns (__V10_TRI_NAMED_PCT__ blind, __S_TRI_NAMED_PCT__ sealed vs __V10_MAX_NAMED_PCT__ max-prob), paired known-attack naming (**__PFAM_A__/__PFAM_N__** vs **__PFAM_B__/__PFAM_N__** connection-only, **__PFAM_D__**), fewer missed sealed known attacks (__S_TRI_KM_PCT__ vs __S_RAW_KM_PCT__), string beacons, and cross-network recall.

### 4.2 Matched Budgets and Multi-Seed Variance

Matched validation caps (0.5%–2.0%) remove threshold confounding (Figure 2). At 2.0%, raw trees fail feasibility (__RAW2_ORIG_FPR__ FPR); relaxed argmax misses **__RAW2_FEAS_LK__** vs **__CAL2_LK__** calibrated, **__TRI2_LK__** TriLens, and **__CONN2_LK__** connection-only (diff __PD_TC_LK__ [__PD_TC_LO__, __PD_TC_HI__]), while softmax (__A6_MSP_LK__) and energy (__A6_EN_LK__) match distance (Figure 2b). Across five seeds (Table 3a), false naming swings __UK_MS_LO_PCT__–__UK_MS_HI_PCT__ and host-disjoint CV averages **__H2_F1_MEAN__ ± __H2_F1_SD__**; zero-retrain five-seed averaging hits **__ENS_F1__** F1 and **__ENS_FPR__** FPR.

![](../outputs/figures/fig2_matched_fpr.png)

*Figure 2: Tier B (`report_test`) matched-budget evaluation (`outputs/eval/matched_workload.json`): (a) unknown attacks missed vs. benign false escalation across core systems at 0.5%–2.0% validation caps with host-clustered 95% CIs (highlighting infeasible raw-tree floor and relaxed argmax); (b) five A6 novelty detectors (`Stage-1 kNN`, `Fused kNN`, `MSP`, `Energy`, `Mahalanobis`) across validation caps.*

### 4.3 Refit Modality Ablations and Stacking Diagnosis

Masking views without refitting biases attribution (Hooker et al., 2019): masking image keeps F1 at 0.940 yet spikes FPR to 58.8%. Five-seed, seven-subset refits isolate true contributions (Table 4, Figure 3): Shapley F1 shares are **__SHAP_C_F1__** connection, **__SHAP_I_F1__** image, and **__SHAP_T_F1__** text, whereas text drives beacons (**__SHAP_T_BC__**, image **__SHAP_I_BC__**). At zero extra val labels, logit averaging hits **__FAIR_LOGIT_F1__** F1, connection-only hits **__FAIR_CONN_S1__** (__FAIR_CONN_P50__/__FAIR_CONN_P95__ ms) vs full **__FAIR_FULL_S1__** (__FAIR_FULL_P50__/__FAIR_FULL_P95__ ms), and selective routing (__FAIR_SW_FRAC__ full) hits **__FAIR_SW_S1__**. Training a stacker fails via __FAIR_STACK_TR_ACC__ in-sample overfit (Wolpert, 1992), explaining epoch-1 fusion peaking in 4/5 seeds. Disabling rules or Tier-1 leaves static TON_IoT cost flat because those guards target live exploit signatures and latency.

In the text audit, __TXT_ATK_SHARE__ of attacks and __TXT_BEN_SHARE__ of benign windows carry strings; text flips __TXT_DEV_FLIPS__ benign verdicts (__TXT_VAL_FPR__ val FPR), and string shape identifies dataset source at __TXT_SHAPE_ACC__. On hard negatives (n=__TXT_HN_N__), MiniLM leads pooled AP (**__TXT_MINILM_AP__** vs **__TXT_NGRAM_AP__** char n-gram) via cross-prefix suppression, yet char n-grams win DNS and URI individually; MiniLM still dominates held-out DGA recall (**__TXT_DGA_MINILM__** vs **__TXT_DGA_NGRAM__**) and beacons (**__TXT_BC_ON__** vs **__TXT_BC_OFF__**).

![](../outputs/figures/fig3_refit_ablations.png)

*Figure 3: Tier B (`report_test`) modality attribution (`outputs/eval/refit_modality_ablations.json`): (a) 7-subset × 5-seed refit ablations and two late-fusion baselines (`Logit Avg`, `Val LogReg +2.2k lbl`) at 2% val cap (mean ± SD); (b) exact 5-seed modality Shapley values across Known F1, Unknown Caught, and Beacon Challenge.*

__REFIT_AND_ABLATION_TABLE__

*Table 4: Tier B (`report_test`) 7-subset × 5-seed refit ablations, late-fusion baselines, 0-val-label fair fusion & joint-cap selective switch (matched-window no-skip latencies __FAIR_LAT_CAPTION__; `outputs/eval/fair_fusion_and_switch.json`), and structural ablations (`outputs/eval/ablations.csv`). __PAIRED_FAM_CAPTION__.*

### 4.4 Training Hygiene and Loss Choices

A six-step pre-flight test suite verifies RNG determinism, untrained initial cross-entropy near uniform baseline, stop-grad isolation, four-sample single-batch overfit (<0.05 loss across all five models), strict deterministic ops, and finite pre-clip gradient norms. In sweeps, dropping contrastive loss cuts val F1 to __OFAT_NOSUP_F1__, omitting pretraining cuts test F1 to __A7_F1__, and SGD stalls (__OFAT_SGD_F1__). Inverse-frequency CE (__OFAT_INV_F1__) edged our anchor (__OFAT_ANC_F1__) within one five-seed val SD (__CONN_VAL_SD__); we kept logit-adjusted CE plus contrastive loss for analytical prior recovery and embedding separation (__OFAT_NOSUP_KNN__ to __OFAT_ANC_KNN__), plus a multi-seed sweep recipe.

## 5. Trust and Safety: Calibration, Cost, Robustness, and Monitoring

### 5.1 Calibration and Cost Decomposition

Prior recovery plus bias-temperature scaling (Menon et al., 2021) lowers dev fused ECE from __CAL_RAW_ECE__ to __CAL_AFT_ECE__ (Figure 4a); on sealed data, scaling over-sharpens width ECE (__CAL_SEA_PRI_ECE__ to __CAL_SEA_AFT_ECE__, still <=0.05) while improving equal-mass ECE (__CAL_SEA_PRI_MASS__ to __CAL_SEA_AFT_MASS__). Because 98.7% of knowns fall in the top bin (Roelofs et al., 2022), Figure 4a adds a 15-quantile equal-count inset exposing lowest-quantile overconfidence; deeper metrics confirm equal-mass __CAL_EM_ECE__, class-wise __CAL_CW_ECE__, NLL __CAL_NLL__, Brier __CAL_BRIER__, and CIC shift to __CAL_CIC_ECE__ (Ovadia et al., 2019). Unknowns stay overconfident (__UNK_MEAN_P__ mean, __UNK_GE90_PCT__ >=0.90), proving distance abstention is essential. At 2% cap (Figure 4b, star = shipped point), selective error is **__RC_TRI_RISK__** at __RC_TRI_COV__ coverage vs __RC_CAL_RISK__ calibrated trees; Tier-1 exits __T1_EXIT_N__ windows (__T1_EXIT_ACC__ acc) vs __T2_N_WIN__ neural (__T2_ECE__ ECE).

Cost decomposition (Figure 4c) shows **__SPARSE_COST_COUNT__ sparse 1–2-event unknowns drive __SPARSE_COST_SHARE__ of S1** (__MISSED_ALL_N__ total misses drive __MISSED_ALL_SHARE__). Discounting <3-event distance cuts benign distance alarms __SP_OOD_OFF__ to __SP_OOD_ON__ while raising sparse misses __SP_MISS_OFF__ to __SP_MISS_ON__/__SP_TOT_N__; frozen 24h causal host history recovers 0 cold-start yet **__H24_REC__/__SP_TOT_N__** history-rich windows (__H24_FPR__ FPR), cutting S1 **__SP_S1_ON__ to __H24_S1__** vs __H24_SHUF_REC__ shuffled. TriLens saves __COST_FIX_LO__–__COST_FIX_HI__ over calibrated trees fixed, winning **__COST_WIN_CAL_REL__/__COST_GRID_N__** grid cells while connection-only leads __COST_WIN_CONN__/__COST_GRID_N__.

![](../outputs/figures/fig4_reliability_cost_decomp.png)

*Figure 4: (a) 15-bin equal-width reliability diagram with log bin counts and 15-quantile equal-count (`mass`, ~177/bin) inset; (b) Selective risk-coverage trade-off with the shipped TriLens operating point (`outputs/eval/risk_coverage.csv`, `outputs/eval/cost_decomposition.json`); (c) Exact S1 expected-cost decomposition showing __SPARSE_COST_COUNT__ sparse 1–2 event unknown windows driving __SPARSE_COST_SHARE__ of total cost.*

### 5.2 Thresholds, Robustness, Safety Gates, and Monitoring

Bootstraps show flat acceptance [__TH_CI_LO__, __TH_CI_HI__] beside tight distance [__LA_CI_LO__, __LA_CI_HI__] and disagreement [__DT_CI_LO__, __DT_CI_HI__] bounds; 4-to-1 leave-one-family-out transfer misses __H5_LOFO_LK__ ± __H5_LOFO_SD__. Under stress (Figure 5a), aligned IP/clock shifts yield **0.0%** flips (+150s boundary F1 __R6_150S_F1__) and string blackouts hold **__R2_BLACKOUT_F1__** F1; field corruption collapses F1 to **__R5_100_F1__** (75% misses __R5_75_LK__), decoys drop F1 to **__R4_5K_F1__**, 75% dropout hits __R1_75_FPR__ FPR, and un-stringed beacons evade detection.

With weights frozen, v1.4.3 adds two safeguards plus three failure captures: an input gate intercepts captures (>=10 rows) with unset service, unset/other state, and null or zero bytes/duration as **cannot assess** (degraded input) while preserving SYN scans; and any **normal** verdict where a view exceeds 0.50 malicious emits a **dissent warning** (Log4Shell stays normal at 0.9954 with a 0.68 strings warning, whereas base32 DNS tunnelling remains a silent blind spot at 0.9966 normal, 0.085 strings).

Online, our 50-window monitor tracks **six signals** after a 20-window warmup with one-sided 90% Wilson guards (Figure 5b): confidence PSI (warn 0.10/crit 0.25 -> recalibrate), novelty/disagreement (4%/8% -> page SOC), string drop (15/30 pp -> audit Zeek), cannot-assess rate (1%/5% -> inspect schema), feedback overrides over 50 reviews (10%/20% -> audit family), and Tier-2 p95 latency (1.5/2.0 s -> check cache/disable text). Replay emits **__MONITOR_FALSE_ALERTS__** clean false alerts, detects shifts in **__MONITOR_LATENCY__ windows**, passes override/latency probes, and ships in the UI.

![](../outputs/figures/fig5_robustness_monitoring.png)

*Figure 5: (a) Five-level stress curves across R1–R6 (`L0–L4`: R1 10%–75% dropout, R2 25%–100% blackout, R3 ±2–30s jitter, R4 +50..+5k decoys, R5 25%–100% corruption, R6 aligned IP/clock `0s..+180d` + `+150s` boundary diagnostic; `outputs/eval/robustness.csv`, `outputs/eval/robustness.json`); (b) 300-window real frozen-verdict drift replay across Regime 1 (`Clean baseline`), Regime 2 (`Backdoor + String Blackout`), and Regime 3 (`HTTP Rollout + Malformed Burst`, first alerts `w=__MONITOR_FIRST_ALERTS__`, plus isolated Signal #5/#6 override & latency probes; `outputs/monitoring/drift_simulation.json`).*

## 6. Efficiency and Cross-Network Generalization

### 6.1 Scoped CPU Latency, Quantization, and Memory

Table 5a scopes latency and RAM. Warm batch-1 takes **__B1_P50__ ms p50 / __B1_P95__ ms p95**, batch-16 **__B16_P95__ ms p95** (__B16_TP_K__ conn/s). Streaming uses **__STREAM_RSS_GB__ GB** RAM (__OS_PEAK_GB__ GB OS peak) vs **__EVAL_RSS_GB__ GB** for full eval. Medians (ms): rules __PS_RULES__, gate __PS_GATE__, conn __PS_CONN__, image __PS_IMG__, cached text __PS_TEXT__ (__PS_TEXT_P95__ p95 miss), fusion __PS_FUS__, distance __PS_DIST__. MiniLM cuts params >80% vs ModernBERT, cuts CPU p95 latency >5× (p50 1.9×), and lifts string AUC. Disabling PyTorch's attention fast-path unlocks a real dynamic INT8 probe: INT8 attains __E6_F1__ F1, __E6_SAUC__ string AUC, and __E6_AGREE__ agreement (max diff __E6_DIFF__), __E6_STATUS_TEXT__ (Table 5a). Measured on __PLATFORM_NAME__; __PLATFORM_STATUS_NOTE__.

__EFFICIENCY_TABLE__

*Table 5a: Scoped CPU latency (warm batch-1 full shipped path with Tier-1 skip, warm batch-1 Conn-only path, and batch-16 throughput including real dynamic INT8 probe `E6`; __EFFICIENCY_LAT_NOTE__) and peak memory (streaming vs. full eval; `outputs/eval/efficiency.json`, `outputs/eval/metrics.json`).*

### 6.2 Host Novelty and Cross-Network Transfer

Host stratification exposes confounding (Table 5b): seen hosts average __SEEN_FPR__ false escalation (__SEEN_LK__ missed) vs __NEW_FPR__ (__NEW_LK__, zero known) on new hosts, widening 82-host missed CIs to [__H82_LK_LO__, __H82_LK_HI__]; three hosts drive all 238 unknowns. Across unseen networks, TriLens holds __CIC_TRI_REC__ CIC-IDS2017 and __UWF_TRI_REC__ UWF recall (__UWF_MACRO_REC__ macro), while frozen calibrated trees collapse (__CIC_CAL_REC__/__UWF_CAL_REC__). CIC excludes 373 mixed windows; UWF retains a seasonal confound.

__GENERALIZATION_TABLE__

*Table 5b: Seen-vs-new-host split, 3-fold host-disjoint CV, and cross-network transfer on CIC-IDS2017 and UWF-ZeekData24 alongside raw and calibrated HGB (`outputs/eval/forensic_audits.json`, `outputs/eval/cic2017_eval.json`, `outputs/eval/uwf_posthoc_localnets.json`). †kNN distance on known attacks vs. benign (`1-P(normal)` = `__H2_ATK_VS_BEN_AUC__`).*

## 7. Explainability Probes, Rules, and Failure Analysis

### 7.1 Controlled Explainability Probes and Attribution

Seven probes audit all views (Table 6a): MiniLM separates DGAs from CDN hashes (__X1_FPR__ FPR), enforces __X4_SUPP__ suppression, resists TLD swaps, and rises on __X3_UP__/__X3_TOT__ minimal pairs (partial: __X3_BFPR__ benign FPR); 90s autocorrelation isolates beacons (**__X2_FFT__ AUC**) while **learned image scores __X2_CNN__ (inverted, __SHAP_I_BC__ Shapley)**; asymmetry flags direct-IP uploads yet trips backups. Crucially, our new **connection-encoder occlusion and permutation probe** on validation (baseline __X7_BASE_F1__ F1, __X7_BASE_UNK_AUC__ unknown AUC) proves causal reliance on traffic volume and timing—**__X7_G1_NAME__** (**__X7_G1_PERM_DF1__** perm / __X7_G1_OCC_DF1__ occ F1 drop) and **__X7_G2_NAME__** (**__X7_G2_PERM_DF1__** F1 drop, unknown AUC dropping to **__X7_G2_OCC_UNK_AUC__**)—rather than metadata shortcuts.

ATT&CK retrieval hits **Hit@3 = __RETRIEVAL_HIT3__** (**__RET_OV_HITS__/__RET_OV_N__** vs **__RET_LOCO_HITS__/__RET_OV_N__** prior, MRR@3 = __RETRIEVAL_MRR3__), with all **__RET_ABS_GAIN__** gains on family-absent abstentions. Counterfactuals verify **__FAITH_MIN_PCT__** attribution/specificity (**__FAITH_DIS_NEC__** disagreement vs __FAITH_KNN_NEC__ distance necessity).

__PROBES_TABLE__

*Table 6a: Controlled explainability probes X1–X6 and Connection Transformer feature-group probe X7 (`outputs/eval/probes.json`, `outputs/eval/conn_feature_probe.json`), mechanism counterfactual faithfulness (`outputs/eval/workbook_experiments.json`), and ATT&CK retrieval (`outputs/eval/retrieval_eval.json`).*

### 7.2 Rule Traceability and Failure Buckets

Table 6b separates failure-driven rules from scanner and allowlist policies; Table 6c maps dominant error buckets to measured mitigations.

__RULE_TRACE_TABLE__

*Table 6b: Deterministic Tier-0 rule traceability separating observed development failures from proactive/policy rules (`configs/rules.toml`, `docs/decisions.md`).*

__FAILURES_TABLE__

*Table 6c: Top mutually exclusive failure buckets per split with linked actions (`outputs/eval/failure_taxonomy.csv`).*

## 8. Insights, Alert Budget, Study, Limitations, and Ethics

### 8.1 Practical Insights and Clinic Alert Budget

- **Thresholds fail before rankings:** Calibrated trees rank UWF at __UWF_CAL_AUC__ AUC yet recall __UWF_CAL_REC_1D__ frozen.
- **Base-rate fallacy (Axelsson, 2000):** Precision falls from **__BR_16__** (16.2%) to **__BR_1__** (1%) and **__BR_01__** (0.1%).
- **Distance & onboarding:** __SEA_OOD_FP__ sealed benign errors stem from distance; onboarding leaves distance flat (**0** drop), adding **+__ONB_T1_ADD__** fast-exits and trimming CIC drift alarms **__ONB_CIC_B__ to __ONB_CIC_A__**.

At 12,000 windows/shift (K=30), 0.1% prevalence requires **<= __STF_FPR__** benign false escalation (true alerts saturate at **__STF_SAT__**); dev (__DEV_TRI_FPR_PCT__) and sealed (__SEA_FPR_PCT__) rates yield **~__ALERTS_DEV_D__–__ALERTS_SEA_D__ false alerts/shift** (**__HRS_DEV_D__–__HRS_SEA_D__ h**). Host-hour grouping trims total alerts __DEDUP_RED__ yet benign only **__DEDUP_RAW_BEN__ to __DEDUP_GRP_BEN__** (top 3 hosts: __DEDUP_TOP3_PCT__). In multi-shift replay (__Q_ALL_U__ unknown episodes), FIFO catches **0/__Q_ALL_U__**, whereas episode priority catches **__Q_EP30_C__/__Q_ALL_U__** with **0 backlog** at K=30 (CIC **__Q_CIC30_C__/__Q_CIC_U__** vs __Q_CIC30_FIFO__ FIFO; reserved delay __Q_RES30_MED__). Policy winner shifts with prevalence (Table 7; all 10 CIs cross zero).

__CLINIC_PREVALENCE_TABLE__

*Table 7: Clinic prevalence & staffing sensitivity holding conditional rates fixed from `report_test` (`12,000` active windows/shift, `2` min/review before grouping; `Min/Shift` at 1.0% counts benign + attack reviews [__CLINIC_1PCT_MINUTES__] vs. prose benign-only `__BENIGN_HOURS_RANGE__`, far above Mariam's 60-min / `K=30` shift budget; __CLINIC_STAFFING_CAPTION__; `outputs/eval/clinic_prevalence_sensitivity.csv`, `outputs/eval/workbook_experiments.json`).*

Confirm dispositions separate benign (0), unresolved abstentions (excluded), and confirmed malicious (1, indexed) for bounded updates (loss __FB_LB__ to __FB_LA__ within 10k; __FB_CV_F__-fold CV __FB_CV_LA__, fail-closed gate, 95% bound __FB_UB_PCT__). __ANALYST_STUDY_LINE__

### 8.2 Harms, Privacy, and Open Work

Missed ransomware risks downtime; false malicious labels risk isolating vital hosts. TriLens forbids blocking, escalates unfamiliar traffic, separates scores, surfaces dissent warnings on normal verdicts, and halts gracefully on degraded inputs. Stable namespaces, IP pseudonymization preserving feedback joins, and bounded retention protect privacy; commercial use requires replacing non-commercial Tranco and TON_IoT. Human-only open work: Apple Silicon Mac run, five-volunteer study, hand-auditing the 55 sparse unknowns, external blind test, and site-local distance adaptation.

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
