# TriLens: Open-World Zeek Host-Window Triage

**MAAI-7103-001 Final Report** — Ahmed Alhashmi, Majed Zawbaa, Abdullah Alhamadi  
**Release:** v1.3.0 (frozen v1.2.0 weights; sealed receipt 86049f5) | **Audit:** 227bb32 | **Config:** 404bae16586b59c3 | **Tests:** 229 passing  
*AI Disclosure:* AI assisted with code, tests, audits, planning, and drafts; the team directed every decision, verified all outputs programmatically, and owns all analyses (see companion timeline).

## 1. User, Problem, and Core Finding

TriLens is an offline triage assistant for Mariam, the lone IT admin at a 250-person clinic running Zeek without a 24/7 SOC. Most alerts come from benign triggers (Alahmadi et al., 2022), while closed-world classifiers silently clear novel attacks.

Running on local CPU without cloud APIs, TriLens maps five-minute host-windows to four verdicts: **normal**, **malicious** (known family and ATT&CK tactic), **anomalous** (open-world abstention with a reason), or **cannot assess** (guidance on corrupt or unconfigured logs).

Outputs separate **calibrated class probability**, **deferral review priority**, and **deterministic rule evidence** (Guo et al., 2017). Inline blocking, raw PCAPs, and cloud APIs stay out of scope.

**Core mechanistic finding:** On 238 held-out backdoor and ransomware windows, **173 of 178 abstentions (97.2%)** came from nearest-neighbor distance, 5 from low confidence, and **0 from cross-view disagreement**. Disabling disagreement leaves aggregate missed unknowns flat at 22.3%, yet drops suspicious-string beacon detection from **58% to 2%** (matching text removal). Candidly, a plain gradient-boosted tree still beats TriLens on most sealed metrics; TriLens's value lies in avoiding false known-family labels on unknown threats, catching string beacons, and transferring thresholds across networks.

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

| Component | Kind | Status | Total Params | Trainable | Source |
|------------------------------|--------------|--------|------------|-----------|------------|
| Tier1MLP (32->256->128->1) | scratch | final | 0.04M | 0.04M | instantiated |
| ConnTransformer (4Lx256 + summary MLP) | scratch | final | 3.92M | 3.92M | instantiated |
| TrafficImageCNN (Dual-Branch 2D + 2ch STFT/Autocorr + Asym) | scratch | final | 0.58M | 0.58M | instantiated |
| DecoupledFusionModule (2Lx256, 384->256, FFN=512) | scratch | final | 1.36M | 1.36M | instantiated |
| all-MiniLM-L6-v2 (fine-tuned last-2-layers + head, Modality 2) | pretrained+fine-tuned | final | 22.71M | 3.55M | instantiated |
| all-MiniLM-L6-v2 (frozen, ATT&CK v19.2 retrieval) | pretrained (frozen) | final | 22.71M | 0.00M | instantiated |
| **Aggregate Scratch (<= 50M)** | scratch | verified | **5.90M** | **5.90M** | instantiated |
| **Aggregate Pretrained+FT (<= 1B)** | pre+FT | verified | **45.43M** | **3.55M** | instantiated |

*Table 1: Verified parameter counts across all six instantiated TriLens modules (`outputs/params/parameter_table.csv`; zero stubs).*

## 3. Data, Splits, and Evaluation Integrity

Three Zeek datasets align into one 46-column schema (Table 2). TON_IoT (Moustafa, 2021) spans five known families, one validation unknown (injection), two held-out unknowns (ransomware, backdoor), and held-out benign HTTP (22.34M raw rows cleaned to 19.13M rows). CIC-IDS2017 (Engelen et al., 2021) and UWF-ZeekData24 (Elam et al., 2025) are zero-shot external benchmarks.

### 3.1 Deduplication, Host Overlap, and Ledger Cap

Time-ordered blocks with ten-minute embargoes block temporal leakage; exact deduplication removes 38 cross-split duplicates. Nearest-neighbor checks flag 14.9% of development test windows within 0.999 similarity of training (0.0% in leave-one-family-out); removing them shifts macro-F1 to 0.825 and missed unknowns to 20.1%.

Holding out eight pure-normal hosts removes pure-normal bridging, yet **94.5%** of development test and **87.2%** of sealed windows come from dual-role training hosts (Saeb et al., 2017). We address this via seen-versus-new stratification, host-clustered intervals, and host-disjoint folds.

A locked ledger enforces **9,050 of 10,000** supervised items (zero hand-labeled windows; 75 ambiguous windows audited across cutoffs; dataset noise noted in Flood et al., 2024).

### 3.2 Three-Tier Evidence Hierarchy

Our ledger logs **44 development test**, **three sealed**, and **three UWF** reads; CIC-IDS2017 was also re-run. Only the first sealed read was blind; later reads followed audit fixes, and blind UWF returned 21 benign windows before adding the campus subnet.

Because holdout reuse biases estimates (Dwork et al., 2015; Arp et al., 2022), we froze sealed splits and tag every table:

- **Tier A (Blind):** Initial sealed read only.
- **Tier B (Held-Out Reused):** Development test, post-audit sealed, CIC-IDS2017, and post-hoc UWF.
- **Tier C (Validation):** Leave-one-family-out and host-disjoint cross-validation.

| Dataset / Split | Evidence Tier | Normal | Known Atk | Unknown Families | Ledger |
|----------------------|--------------------------|---------|----------|----------------------|----------|
| TON_IoT `train` | Train | 5,108 | 892 | – | 6,000 |
| TON_IoT `val` | Tier C (Val) | 1,934 | 219 | 113 injection | 0 |
| TON_IoT `report_test` | Tier B (Reused, 44 reads) | 2,427 | 230 | 212 backdoor + 26 ransomware | 0 |
| TON_IoT `sealed_test` | Tier A (v1.0) / B (v1.1–1.2) | 3,065 | 309 | 210 backdoor + 20 ransomware | 0 |
| CIC-IDS2017 (zero-shot) | Tier B (Reused, 0 ledger) | 5,951 | 113 | cross-net (373 mixed excl.) | 0 |
| UWF (`--local-nets`) | Tier B (Post-hoc; blind=21 ben) | 16,204 | 7,489 | 5 ATT&CK tactics | 0 |
| External Strings + HN | Train / Val / Test (disjoint) | 550 HN | 2,500 base | 725v / 1,430t | 3,050 |

*Table 2: Canonical alignment, post-dedup counts, evidence tiers, and locked 10k ledger (`outputs/data/quality.json`, `outputs/ledger.json`, `outputs/test_access.jsonl`).*

## 4. Results: Baselines, Matched Budgets, Ablations, and Training

We track **known macro-F1**, **unknown attacks missed**, **benign false escalation** (budgeted at 2.0% or below), **unknown named as known**, and **expected cost per 1,000 windows** (missed attack 50, false malicious 3, benign escalation 1, wrong family 1, attack abstention 0.5).

### 4.1 Honest Baseline Comparison Across Tiers

On Tier A blind and Tier B sealed traffic, a plain gradient-boosted tree using the same threshold procedure beats TriLens on macro-F1, missed unknowns, escalations, and cost, with non-overlapping intervals on missed unknowns and escalations (Table 3a).

On development test traffic, TriLens beats the raw tree on macro-F1 and feasibility (1.40% vs 6.3% FPR) and beats the calibrated tree on missed unknowns and cost, yet trails connection-only and infeasible always-escalate. Four shortcut controls fail cleanly (maximum known macro-F1 0.279 across all four controls).

| Evidence Tier | System | Macro-F1 | Unk. Missed | Benign FPR | Unk->Known | OOD AUC | Cost S1 |
|------------------|----------------------------|----------------|-------------|------------|----------|--------|--------|
| **Tier A (Blind)** | **TriLens v1.0 (only blind)** | 0.875 | 25.2% | 3.1% | 5.7% | 0.937 | 1,042 |
| **Tier A (Blind)** | Raw HGB + max-prob (v1.0) | 0.898 | 5.2% | 0.9% | 62.2% | 0.954 | 659 |
| Tier B (Sealed v1.2) | **TriLens v1.2 (sealed)** | 0.879 | 20.9% | 3.7% | 3.0% | 0.946 | 890 |
| Tier B (Sealed v1.2) | Raw HGB (same-proc, sealed) | 0.898 | 5.2% | 0.9% | 0.0% | 0.954 | 629 |
| Tier B (Sealed v1.2) | Calibrated HGB (sealed) | 0.912 | 50.0% | 0.3% | 0.0% | 0.985 | 2,201 |
| Tier B (`report_test`) | **TriLens s101 (`report_test`)** | 0.941 [0.843, 0.966] | 22.3 [13.6, 35.0] | 1.4 [0.9, 1.9] | 2.9% | 0.953 | 1,050 |
| Tier B (`report_test`) | Conn-only (`report_test`) | 0.956 | 16.4% | 1.9% | 0.0% | 0.967 | 814 |
| Tier B (`report_test`) | Raw HGB (`report_test`, infeas.) | 0.802 | 14.7% | 6.3% | 0.0% | 0.888 | 766 |
| Tier B (`report_test`) | Calibrated HGB (`report_test`) | 0.930 | 47.5% | 0.9% | 0.4% | 0.956 | 2,157 |
| Tier B (`report_test`) | Always-Anomalous (infeas.) | 0.000 | 0.0% | 100.0% | 0.0% | – | 919 |
| Tier B (`report_test`) | TriLens 5-seed (mean±SD) | 0.920±0.035 | 22.6±1.9% | 2.06±1.27% | – | 0.898 | 1,106 |
| Tier B (`report_test`) | **TriLens 5-seed Ensemble** | 0.960 | 24.8% | 0.62% | – | 0.921 | 1,148 |
| Tier C (Val LOFO) | TriLens 2-seed exact LOFO | 0.968±0.002 | 22.4±0.8% | 1.22% | – | 0.902 | 1,436 |
| Tier C (Host-Disj.) | TriLens Full 3-Fold CV | 0.915±0.004 | – | 3.08% | – | – | 1,090 |

*Table 3a: Evidence-tiered comparison across Tier A blind (`outputs/eval/v1_0_sealed_metrics.json`), Tier B reused (`outputs/eval/metrics.json`, `outputs/eval/sealed_metrics.json`, `outputs/eval/multiseed_pipeline.json`), and Tier C validation (`outputs/eval/lofo_gate_g1.json`).*

| Proposal Target | `report_test` (Tier B) | `sealed_test` (Tier A/B) | Honest Status |
|----------------------------|----------------------|------------------------|------------------------------------------|
| Known macro-F1 >= Cal-HGB - 0.01 | 0.941 vs 0.930 | 0.879 vs 0.912 (blind 0.875 vs 0.898) | **Met on `report_test` (+0.011 [-0.018, +0.041]); not met on sealed or blind v1.0** |
| Unknown leakage <= X/2 at FPR <= 2% | 22.3% vs Cal 47.5% / Raw 14.7% | 20.9% vs Cal 50.0% / Raw 5.2% | **Not established jointly (sealed FPR 3.65% [2.16%–5.61%]); met vs Cal-HGB only, not vs raw HGB** |
| Benign false escalation <= 2.0% | 1.40% | 3.65% [2.16%–5.61%] | **Met on `report_test` (1.40%); not met on sealed (3.65%)** |
| Cost S1 < Calibrated HGB | 1,050 vs 2,157 | 890 vs 2,201 (raw 629) | **Met vs Cal-HGB only; higher than raw HGB (629 sealed), Conn-only (814), & infeasible Always-Anomalous (919)** |
| Held-out OOD AUROC >= 0.90 | 0.953 | 0.946 (raw HGB 0.954) | **Met (note: baseline also meets)** |
| Calibrated ECE <= 0.05 | 0.0052 | 0.0250 | **Met (note: 98–99% top-bin concentration; report class-wise/NLL/Brier)** |
| CPU p95 <= 2 s, RSS <= 8 GB | Streaming 1.18 GB; full eval 9.1 GB | Mac ARM64 `[NOT RUN]` | **Met for inference (warm batch-1 & batch-16 stated separately; streaming ~1.2 GB vs full eval 9.1 GB)** |
| Analyst triage time <= 0.5x (acc. preserved) | Protocol pre-registered | Human sessions pending | **Not run** |

*Table 3b: Proposal targets evaluated candidly across `report_test`, `sealed_test`, and `v1.0.0` blind splits (`outputs/eval/metrics.json`, `outputs/eval/sealed_metrics.json`).*

**Product takeaway:** TriLens does not beat a tuned tree on TON_IoT. Its narrower value is rarely inventing known families on unknown threats (5.7% blind, 3.0% post-audit vs 62.2% for max-probability trees), missing fewer known sealed attacks (3.6% vs 9.7%), catching string beacons, and transferring thresholds across networks.

### 4.2 Matched Budgets and Multi-Seed Variance

Validation-matched caps (0.5%–2.0%) remove threshold confounding (Figure 2): forcing the raw tree under the 2.0% cap pushes missed unknowns to **89.9%** and the calibrated tree to **48.7%**, while TriLens holds **19.3%** and connection-only **20.2%**.

Across five full-pipeline seeds (Table 3a), five-seed macro-F1 averages **0.920 ± 0.035** with **22.6% ± 1.9%** missed unknowns, while three-fold host-disjoint CV averages **0.915 ± 0.004**. Five-seed averaging without retraining reaches **0.960** macro-F1 and **0.62%** benign escalation (Table 3a).

![](../outputs/figures/fig2_matched_fpr.png)

*Figure 2: Tier B (`report_test`) unknown attacks missed vs. benign false escalation at validation-matched caps (0.5%–2.0%) with host-clustered 95% intervals (`outputs/eval/matched_workload.json`).*

### 4.3 Refit Modality Ablations and Stacking Diagnosis

Test-time masking biases importance (Hooker et al., 2019). Masking our traffic image leaves macro-F1 flat (0.940 vs 0.941) while spiking escalations to 58.8% solely because the distance detector never saw zeroed embeddings.

Refitting fusion and the distance bank across all seven subsets and five seeds at matched caps yields a fair test (Table 4, Figure 3): Shapley macro-F1 shares attribute +0.319 to connections, +0.303 to images, and +0.144 to strings (+48.5 percentage points to beacon recall). Simple late fusion outperforms the learned fusion head (0.970 vs 0.924).

Epoch-1 selection in four of five seeds reflects stacking leakage on in-sample Stage-1 embeddings (Wolpert, 1992) plus checkpointing on a non-deployed score over 113 injection windows. Our string audit isolates text's niche: only 41.5% of attack and 25.6% of benign windows carry scorable strings, text flips just 4 benign development verdicts (9.1% validation string FPR), and a length-and-character probe hits 79.7% source accuracy.

![](../outputs/figures/fig3_refit_ablations.png)

*Figure 3: Tier B (`report_test`) 7-subset × 5-seed refit modality ablations (mean ± SD) with Shapley values and two simple late-fusion baselines (`outputs/eval/refit_modality_ablations.json`).*

| Variant / Subset (5-Seed Refit @ 2% Val Cap or Ablation) | Macro-F1 | Unk. Missed | Benign FPR | Cost S1 | Beacon Rec. |
|--------------------------------------------|-------------|-------------|------------|---------|-----------|
| Refit `C` | 0.893±0.053 | 19.9±2.3% | 3.97% | 1,030 | 1% |
| Refit `T` | 0.585±0.006 | 99.7±0.4% | 0.83% | 6,247 | 75% |
| Refit `I` | 0.886±0.034 | 27.7±11.4% | 3.89% | 1,382 | 4% |
| Refit `C+T` | 0.913±0.034 | 19.2±1.9% | 4.07% | 1,006 | 63% |
| Refit `C+I` | 0.931±0.016 | 20.8±2.9% | 3.08% | 1,025 | 2% |
| Refit `T+I` | 0.889±0.033 | 22.5±3.6% | 3.32% | 1,143 | 14% |
| Refit `C+T+I` | 0.924±0.017 | 22.0±3.8% | 2.13% | 1,058 | 36% |
| Late Fusion: Logit Avg (5-seed) | 0.965±0.007 | 22.5% | 1.89% | 1,075 | 63% |
| Late Fusion: LogReg Stack (5-seed) | 0.970±0.008 | 23.0% | 2.32% | 1,099 | 64% |
| Shipped A0 (MiniLM + Stage-1 kNN) | 0.941 | 22.3% | 1.40% | 1,050 | 58% |
| Masking artifact A1 (Drop Img, no refit) | 0.940 | 18.5% | 58.76% | 1,374 | 96% |
| Masking artifact A2 (Drop Text, no refit) | 0.939 | 22.3% | 1.24% | 1,049 | 2% |
| Joint Fusion A4 (co-adapted, >2% FPR) | 0.916 | 16.4% | 2.14% | 821 | – |
| No Disagreement A5 | 0.941 | 22.3% | 1.07% | 1,048 | 2% |
| No SSL Pretraining A7 | 0.906 | 10.9% | 4.08% | 596 | – |

*Table 4: Tier B (`report_test`) 7-subset × 5-seed refit modality ablations, Shapley shares, simple late-fusion baselines, and structural checks (`outputs/eval/refit_modality_ablations.json`, `outputs/eval/ablations.csv`).*

### 4.4 Training and Loss Choices

Removing contrastive loss drops connection validation F1 to 0.941, removing pretraining drops test F1 to 0.906, and removing hard negatives hurts strings; weight averaging gave zero lift and SGD stalled at 0.564.

Inverse-frequency cross-entropy led single-seed validation F1 (0.990 vs 0.975); it also led on single-seed post-calibration ECE (0.0011 vs 0.0028) and validation distance AUROC (0.985 vs 0.973). We kept logit-adjusted cross-entropy plus contrastive loss as our pre-selected anchor for its 5× lower raw validation loss and contrastive lift (0.851 to 0.973), leaving five-seed inverse-frequency sweeps as open work.

## 5. Trust and Safety: Calibration, Cost, Robustness, and Monitoring

### 5.1 Calibration and Cost Decomposition

Prior recovery plus regularized bias-and-temperature scaling (Menon et al., 2021) cuts fused expected calibration error (ECE) from 0.3422 to 0.0052 (Figure 4a). Because 98–99% of known items sit in the top bin, headline ECE mostly reflects easy cases (Roelofs et al., 2022). Beyond the top bin, equal-mass ECE is 0.0086, class-wise ECE is 0.0033, negative log-likelihood is 0.0451, Brier score is 0.0172, and CIC-IDS2017 shift binary ECE is 0.0089. Scaling restores probabilities that soften under shift (Ovadia et al., 2019).

Cost decomposition exposes our main bottleneck (Figure 4b): missed attacks (58 windows at cost 50) drive **95.4%** of cost, unseen unknowns drive **87.2%**, and **44 sparse one-or-two-event unknowns drive 72.4%**. Discounting distance below three events cut benign alarms from 2.39% to 0.49% at zero recall on 55 sparse unknowns. TriLens stays 48–56% cheaper than calibrated trees across five scenarios, though cost barely rewards abstaining (0.5) over wrong families (1.0).

![](../outputs/figures/fig4_reliability_cost_decomp.png)

*Figure 4: (a) 15-bin reliability diagram with per-bin counts before and after calibration; (b) Exact S1 expected-cost decomposition showing 44 sparse 1–2 event unknown windows driving 72.4% of total cost (`outputs/eval/cost_decomposition.json`).*

### 5.2 Threshold Stability, Robustness, and Drift Monitoring

Bootstrap intervals confirm the acceptance threshold is flat across [0.03, 0.97], while distance ([0.18, 0.34]) and disagreement ([0.69, 0.77]) are tightly identified. Tuning on four leave-one-family-out families and testing on the fifth yields 25.1% ± 23.6% missed unknowns, confirming real family-to-family spread.

Across stress suites (Figure 5a), IP, port, and 37-day clock shifts cause **0.0%** flips, TLS blackouts hold 0.939 F1, and corruption holds through 75% severity. Two limits remain: 5,000 decoy benign events drop F1 to **0.210** (256-event subsampling drowns attacks), and un-stringed beacons evade single-window detection.

Online, our Wilson-bounded monitor (Figure 5b) emits **0** normal false alerts and catches shifts in **12 windows**; maintainers check Zeek health, refresh site calibration, or update allowlists.

![](../outputs/figures/fig5_robustness_monitoring.png)

*Figure 5: (a) Five-level stress curves across R1–R6 (`outputs/eval/robustness.csv`); (b) 300-window real frozen-verdict drift replay with Wilson bounds (`outputs/monitoring/drift_simulation.json`).*

## 6. Efficiency and Cross-Network Generalization

### 6.1 Scoped CPU Latency and Memory

We separate single-window latency from batched throughput and streaming RAM from full evaluation RAM (Table 5a). Warm batch-1 scoring takes **12.6 ms median / 21.7 ms p95**, and batch-16 hits **11.5 ms p95** (167.7k conn/s). Streaming uses **1.18 GB** RAM (2.36 GB OS peak), versus **9.1 GB** for full evaluation.

MiniLM cuts parameters over 80% vs ModernBERT while speeding CPU scoring over 5× and lifting string AUROC. Timings come from Windows-AMD64; Apple Silicon wheels are locked, but the physical Mac run remains unexecuted (not run).

| Scope / Lever | Params | p50 / p95 ms | Peak RSS | Quality (F1 / Str AUC) | Thru / Status |
|----------------------------|--------|--------------|------------|--------------------|--------------|
| **Warm batch-1 full shipped path** | 28.62M | 12.6 / 21.7 | 1.18 GB WS / 2.36 GB OS Peak | F1 0.941 / 0.952 | single-win |
| `E1_baseline_fp32` (batch-16) | 157.18M | 12.3 / 71.2 | 1.80 GB | 0.939 / 0.934 | 48.9k/s |
| `E4_max_len_32` (batch-16) | 157.18M | 10.8 / 34.8 | 1.75 GB | 0.939 / 0.925 | 73.5k/s |
| `E5_minilm_text` (batch-16) | 28.62M | 5.9 / 11.5 | 1.18 GB | 0.941 / 0.952 | 167.7k/s |
| `E6_dynamic_int8_probe` (batch-16) | 28.62M | – / – | – | – / – | unsupported |
| Full `just evaluate` process | all | – | 9.1 GB | full suite | multi-model |

*Table 5a: Scoped CPU latency (warm batch-1 full path vs. batch-16 throughput) and peak memory (streaming vs. full eval; `outputs/eval/efficiency.json`, `outputs/eval/metrics.json`).*

### 6.2 Host Novelty and Cross-Network Transfer

Host-history stratification isolates novelty (Table 5b): seen hosts average 1.00% benign escalation (14.7% missed unknowns) versus 9.40% (58.5%) on new hosts, widening host-clustered unknown-missed intervals to [1.3%, 65.9%].

Across unseen networks (Tier B), TriLens holds 88.5% recall on CIC-IDS2017 and 78.8% micro (59.3% five-tactic macro) on UWF-ZeekData24, while frozen calibrated trees collapse (15.9% and 0.6%) and raw trees drop to 41.6% and 10.4%. CIC-IDS2017 excludes 373 mixed windows (371 botnet); UWF-ZeekData24 retains a seasonal capture confound.

| Regime / Dataset (System) | Tier | Benign FPR | Recall / F1 | OOD AUC | Cost S1 |
|--------------------------------|----------|----------|----------------|--------|---------|
| TON_IoT `report_test` (Seen hosts) | Tier B | 1.00% | Unk lk 14.7% | – | – |
| TON_IoT `report_test` (New hosts) | Tier B | 9.40% | Unk lk 58.5% | – | – |
| TON_IoT 3-Fold Host-Disjoint (TriLens) | Tier C | 3.08% | F1 0.915 | – | 1,090 |
| CIC-IDS2017 (TriLens, 0-shot) | Tier B | 2.52% | Rec 88.5% | 0.958 | 141 |
| CIC-IDS2017 (Raw HGB, same-proc) | Tier B | 0.97% | Rec 41.6% | 0.759 | 557 |
| CIC-IDS2017 (Calibrated HGB) | Tier B | 0.08% | Rec 15.9% | 0.844 | 785 |
| UWF `--local-nets` (TriLens) | Tier B | 2.17% | 78.8% (59.3% mac) | 0.893 | 3,536 |
| UWF `--local-nets` (Raw HGB) | Tier B | 6.40% | Rec 10.4% | 0.960 | 14,225 |
| UWF `--local-nets` (Calibrated HGB) | Tier B | 0.00% | Rec 0.6% | 0.926 | 15,708 |

*Table 5b: Seen-vs-new-host split, 3-fold host-disjoint CV, and cross-network transfer on CIC-IDS2017 and UWF-ZeekData24 alongside raw and calibrated HGB (`outputs/eval/forensic_audits.json`, `outputs/eval/cic2017_eval.json`, `outputs/eval/uwf_posthoc_localnets.json`).*

## 7. Explainability Probes, Rules, and Failure Analysis

### 7.1 Controlled Explainability Probes

Six controlled probes separate mechanisms from shortcuts (Table 6a). MiniLM separates generated domains from CDN hashes (2.67% FPR), preserves 0% attack suppression, resists TLD swaps, and raises risk on 11 of 12 minimal pairs.

Crucially, deterministic 90-second autocorrelation isolates beacons at **0.973 AUROC**, while the **learned traffic-image network scores 0.219 (inverted)** because training attacks lack beacons. Offline ATT&CK retrieval hits **Hit@3 = 0.88** (meeting 0.85) and **MRR@3 = 0.83**.

| Probe | Hypothesis Tested | Key Result | Status |
|-------|------------------------------|--------------------------------------------|----------------|
| `X1` | Distinguish DGA strings from CDN noise | WL AUC=0.983, CDN FPR=2.67% | **PASS** |
| `X2` | Separate periodic vs. random timing | FFT 90s=0.973; **CNN=0.219 (inv.)**; e2e 87%/90% | **PARTIAL (FFT/CNN)** |
| `X3` | Monotonic risk rise on exploit token | 91.7% up (11/12; 1 inverted: `ua_hydra`) | **PASS** |
| `X4` | Escalate DGA; 0% benign suppression | top30=100%, rnd30=57%, supp=0.0% | **PASS** |
| `X5` | Modest shift on TLD swap alone | shift 0.073/0.154 | **PASS** |
| `X6` | 0% flips on identity/clock shift | max prob diff=0.0000, flips=0.0% | **PASS** |

*Table 6a: Controlled explainability probes (`outputs/eval/probes.json`) and ATT&CK retrieval (`outputs/eval/retrieval_eval.json`).*

### 7.2 Rule Traceability and Failure Buckets

Every deterministic rule traces to an observed development failure (Table 6b); disabling rules leaves TON_IoT cost flat because rules target live scanners, null-byte URIs, and multicast DNS.

Our failure taxonomy (Table 6c) maps top buckets to mitigations; eight-round QA, live clinic regressions (19 of 19), and automated input tests live in the companion verification log.

| Rule | Action / Field | Observed Development Failure | Before/After Evidence |
|------|--------------------|----------------------------------------|--------------------------------------|
| `R001` | `malicious` (`ua`) | TON_IoT val scanner UAs; split from intermediate R001 to preserve family/tactic precision | 0 val benign FPs; catches live Nmap/Nikto/Gobuster UAs |
| `R002` | `malicious` (`ua`) | Intermediate `outputs/demo/verdicts.jsonl` (lines 21-22) mislabelled Hydra/Medusa as Reconnaissance | Maps credential tools to `password` / TA0006 with 0 benign FPs |
| `R003` | `malicious` (`ua`) | Intermediate `outputs/demo/verdicts.jsonl` (line 20) mislabelled SQLmap as Reconnaissance | Maps web exploit tools to `injection` / TA0001 with 0 benign FPs |
| `R004` | `malicious` (`uri`) | Round-2 fuzzing `R2-H2a/b/c`: raw `\x00`/`%00`/JSON `\u0000` URI bypassed display-stripped text | Passes 3/3 live null-byte URI tests before display stripping |
| `A001` | `normal` (`host`) | Operator need to exempt vetted clinic servers without mutating neural weights | Empty default allowlist; zero unvetted suppression |
| `A002` | `ignore_string` (`dns`) | Intermediate `outputs/demo/verdicts.jsonl` (line 9) false escalation on `_ipp._tcp.local` mDNS | Ignores `.local`/`.arpa` in string view only; never suppresses traffic views |

*Table 6b: Deterministic Tier-0 rule traceability linking each active rule to an observed development failure (`configs/rules.toml`, `docs/decisions.md`).*

| Split | Failure Bucket | Count (%) | Action & Before/After Effect |
|------------|--------------------------|-------------|----------------------------------------------|
| `sealed_test` | `ood_knn_fp` | 93 (50.8%) | Site onboarding (`calibrate-site`); cuts unseen-service FPs |
| `sealed_test` | `low_event_stealth` | 50 (27.3%) | Sparse 0.5× discount cut benign OOD 2.39%->0.49% (cost: 0/55 recall) |
| `report_test` | `low_event_stealth` | 49 (48.5%) | Sparse 0.5× discount cut benign OOD 2.39%->0.49% (cost: 0/55 recall) |
| `report_test` | `zero_string_attack` | 13 (12.9%) | Stage-1 `[z_conn+z_img]` kNN immune to string blackouts |
| `cic2017` | `cross_network_benign_fp` | 150 (91.5%) | DNS-row dropout cut CIC FPR 23.1%->2.52%; needs site calibration |
| `cic2017` | `cross_network_missed_attack` | 13 (7.9%) | `--local-nets` + outbound byte asymmetry lifted CIC rec 80.5%->88.5% |

*Table 6c: Top mutually exclusive failure buckets per split with linked actions (`outputs/eval/failure_taxonomy.csv`).*

## 8. Insights, Alert Budget, Study, Limitations, and Ethics

### 8.1 Practical Insights and Clinic Alert Budget

- **Sparse-window dominance:** 72.4% of cost comes from 44 one-or-two-event unknown windows, questioning standalone scoring of two connections.
- **Thresholds fail before rankings:** Calibrated trees rank UWF at 0.926 AUROC yet recall 0.6% at their frozen threshold.
- **Base-rate fallacy (Axelsson, 2000):** Precision falls from **92.3%** at 16.2% prevalence to **38.7%** at 1% and **5.9%** at 0.1%.
- **Distance alarms drive sealed errors:** Over half of sealed benign errors (93 windows) stem from nearest-neighbor distance, requiring onboarding.

Across an eight-hour shift, 250 clinic hosts generate **24,000 windows**, or **12,000 active windows** at half occupancy. At the 1.40% development rate, Mariam gets **~168 false alerts/day**, rising to **~438/day** at the 3.65% sealed rate. Grouping alerts per host per hour cuts development alerts 4.4× (444 to 100). Three hosts drive 53% of benign alarms, and the same grouping trims CIC benign escalations from 150 to 107.

Bounded feedback fits a linear head on frozen embeddings (loss 0.693 to 0.255 within 10k). Our five-volunteer blinded crossover protocol tracks paired median triage time with accuracy preservation and automation bias (Buçinca et al., 2021), but remains unexecuted (not run; zero fabricated records).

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
