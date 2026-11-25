# TriLens: Open-World Zeek Host-Window Triage

**MAAI-7103-001 Final Report** — Ahmed Alhashmi, Majed Zawbaa, Abdullah Alhamadi  
**Release:** v1.3.0 (frozen v1.2.0 weights; sealed receipt 86049f5) | **Audit:** 818b45c | **Config:** 404bae16586b59c3 | **Tests:** 238 passing  
*AI Disclosure:* AI assisted with code, tests, audits, and drafts; the team directed decisions, verified outputs programmatically, and owns all analyses (timeline).

## 1. User, Problem, and Core Finding

TriLens is an offline triage assistant for Mariam, lone IT admin at a 250-person clinic running Zeek without a 24/7 SOC. Benign triggers dominate alerts (Alahmadi et al., 2022), while closed-world models clear novel attacks.

On CPU, TriLens maps five-minute host-windows to **normal**, **malicious** (known family, ATT&CK tactic), **anomalous** (abstention with reason), or **cannot assess** (corrupt-log guidance), separating **calibrated probability**, **review priority**, and **rule evidence** (Guo et al., 2017); inline blocking and PCAPs remain out of scope.

**Core mechanistic finding:** On 238 held-out backdoor/ransomware windows, **173/178 abstentions (97.2%)** come from nearest-neighbor distance, 5 from low confidence, and **0 from cross-view disagreement**. Dropping disagreement keeps missed unknowns at 22.3% yet cuts string-beacon recall **58% to 2%**. A gradient-boosted tree still beats TriLens on most sealed metrics; TriLens's narrower value is avoiding false family labels on unknowns, catching string beacons, and transferring thresholds across networks.

## 2. System Design and Parameter Budget

TriLens separates validation, rules, fast screening, three encoders, decoupled fusion, distance abstention, and offline retrieval (Figure 1), keeping scanner, null-byte URI, allowlist, and multicast DNS rules auditable without editing weights.

![](../outputs/figures/fig1_architecture.png)

*Figure 1: TriLens pipeline showing Tier-0 rules, Tier-1 screening, pre-subsampling traffic image extraction, frozen Stage-1 encoders (`ConnTransformer`, `all-MiniLM-L6-v2`, `TrafficImageCNN`), Stage-1 `DeepKNN` distance, cross-view disagreement, and ATT&CK v19.2 retrieval.*

### 2.1 Three Modality-Specific Encoders

- **Connection sequence (scratch, 3.92M):** Four-layer Transformer over <=256 events with continuous scaling, relative times, masked pretraining, and DNS-row dropout.
- **Protocol strings (fine-tuned MiniLM, 22.71M):** Scores DNS, TLS names, HTTP hosts, user agents, and notices, where text transfers while flow LLMs lag trees (Mehavilla et al., 2026); MiniLM (Wang et al., 2020) replaced ModernBERT using external strings and hard negatives.
- **Traffic image (scratch, 0.58M):** Built pre-subsampling from all records, combining a semantic grid with rate/byte series, autocorrelation, and outbound asymmetry.

### 2.2 Decoupled Fusion and Verified Budget

Frozen encoders feed fusion trained with absent-view tokens and modality dropout; a fast gate skips routine traffic. Table 1 verifies all six modules meet caps.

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

Three Zeek datasets share one 46-column schema (Table 2): TON_IoT (Moustafa, 2021) spans five known families, validation unknown injection, held-out ransomware/backdoor, and benign HTTP (22.34M raw rows cleaned to 19.13M rows); CIC-IDS2017 (Engelen et al., 2021) and UWF-ZeekData24 (Elam et al., 2025) test zero-shot transfer.

### 3.1 Deduplication, Host Overlap, and Ledger Cap

Time-ordered blocks and ten-minute embargoes prevent temporal leakage; deduplication drops 38 cross-split duplicates. Near-duplicate checks flag val (28.2%) and dev test (14.9%) within 0.999 similarity of train; dropping test near-duplicates shifts TriLens F1 to 0.825 and misses to 20.1% (cal-HGB 0.930 to 0.821). Holding out eight pure-normal hosts prevents bridging, yet **94.5%** of dev test and **87.2%** of sealed windows share dual-role training hosts (Saeb et al., 2017), handled via host stratification, clustered CIs, and host-disjoint folds. Our locked ledger caps training at **9,050/10,000** items (0 hand-labeled; 75 ambiguous audited; Flood et al., 2024).

### 3.2 Three-Tier Evidence Hierarchy

Our ledger logs **44 dev test**, **three sealed**, and **three UWF** reads (plus CIC-IDS2017 and 33 local replays). Only the first sealed read was blind; later reads followed audit fixes, blind UWF yielded 21 benign windows before adding the campus subnet, and default runs skip sealed splits. Because holdout reuse biases estimates (Dwork et al., 2015; Arp et al., 2022), sealed splits stay frozen and every table states its tier:

- **Tier A (Blind):** Initial sealed read only.
- **Tier B (Reused):** Dev test, post-audit sealed, CIC-IDS2017, post-hoc UWF.
- **Tier C (Val):** Leave-one-family-out and host-disjoint CV.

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

Our **primary metric** is **unknown attacks missed at <= 2.0% benign FPR**, summarized by cost **S1** per 1,000 windows (missed 50, false malicious 3, benign review 1, wrong family 1, attack abstention 0.5), replacing proposal S0 (missed 50, benign review 2, false malicious 1), which inverted incentives by pricing false malicious alarms below review. We also track **known macro-F1** and **unknowns named as known**.

### 4.1 Honest Baseline Comparison Across Tiers

On Tier A blind traffic, max-probability trees beat TriLens on F1, misses, escalations, and cost (naming 62.2% of unknowns as known; same-procedure trees missed 87.0%, S1 3,507 before post-blind repair). On Tier B sealed traffic, repaired same-procedure trees beat TriLens with non-overlapping CIs on misses and escalations (Table 3a). On dev test, TriLens beats raw trees on F1 and feasibility (1.40% vs 6.3% FPR) and calibrated trees on misses and cost, but trails connection-only and infeasible always-escalate. Shortcut controls fail cleanly (maximum known macro-F1 0.279 across all four controls).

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
| Tier B (`report_test`) | TriLens 5-seed (mean±SD) | 0.920±0.035 | 22.6±1.9% | 2.06±1.27% | 29.7±30.3% | 0.898 | 1,106 |
| Tier B (`report_test`) | **TriLens 5-seed Ensemble** | 0.960 | 24.8% | 0.62% | 2.5% | 0.921 | 1,148 |
| Tier C (Val LOFO) | TriLens 2-seed exact LOFO | 0.968±0.002 | 22.4±0.8% | 1.22% | – | 0.902 | 1,436 |
| Tier C (Host-Disj.) | TriLens Full 3-Fold CV | 0.915±0.004 | – | 3.08% | – | 0.535† | 1,090 |

*Table 3a: Evidence-tiered comparison across Tier A blind (`outputs/eval/v1_0_sealed_metrics.json`), Tier B reused (`outputs/eval/metrics.json`, `outputs/eval/sealed_metrics.json`, `outputs/eval/multiseed_pipeline.json`), and Tier C validation (`outputs/eval/lofo_gate_g1.json`). Bracketed intervals use `host×hour` clustering (521 clusters); 82-host intervals appear in §6.2. †Host-disjoint OOD AUC scores attack-vs-benign (distinct from held-out-family OOD).*

| Proposal Target | `report_test` (Tier B) | `sealed_test` (Tier A/B) | Honest Status |
|----------------------------|----------------------|------------------------|------------------------------------------|
| Known macro-F1 >= Cal-HGB - 0.01 | 0.941 vs 0.930 | 0.879 vs 0.912 (blind 0.875 vs 0.898) | **Point estimate met on `report_test` (+0.011 [-0.018, +0.041], CI crosses -0.01); not met on sealed or blind v1.0** |
| Unknown leakage <= X/2 at FPR <= 2% | 22.3% vs Cal 47.5% / Raw 14.7% | 20.9% vs Cal 50.0% / Raw 5.2% | **Not established jointly (sealed FPR 3.65% [2.16%–5.61%]); met vs Cal-HGB only, not vs raw HGB** |
| Benign false escalation <= 2.0% | 1.40% | 3.65% [2.16%–5.61%] | **Met on `report_test` (1.40%); not met on sealed (3.65%)** |
| Cost S1 < Calibrated HGB | 1,050 vs 2,157 | 890 vs 2,201 (raw 629) | **Met vs Cal-HGB only; higher than raw HGB (629 sealed), Conn-only (814), & infeasible Always-Anomalous (919)** |
| Held-out OOD AUROC >= 0.90 | 0.953 | 0.946 (raw HGB 0.954) | **Met (note: baseline also meets)** |
| Calibrated ECE <= 0.05 | 0.0052 | 0.0250 | **Met (note: 98–99% top-bin concentration; report class-wise/NLL/Brier)** |
| CPU p95 <= 2 s, RSS <= 8 GB | Streaming 1.07 GB; full eval 9.1 GB | Mac ARM64 `[NOT RUN]` | **Windows met; Mac ARM64 pending (streaming 1.07 GB vs full eval 9.1 GB)** |
| Analyst triage time <= 0.5x (acc. preserved) | Protocol pre-registered | Human sessions pending | **Not run** |

*Table 3b: Proposal targets evaluated candidly across `report_test`, `sealed_test`, and `v1.0.0` blind splits (`outputs/eval/metrics.json`, `outputs/eval/sealed_metrics.json`).*

**Product takeaway:** TriLens trails tuned trees on TON_IoT. Its niche is avoiding false family labels vs max-probability trees (5.7% blind, 3.0% sealed vs 62.2%; same-procedure trees 0.0%, five-seed TriLens 0.4%–74.4%), fewer missed known sealed attacks (3.6% vs 9.7%, overlapping CIs), string beacons, and cross-network threshold transfer.

### 4.2 Matched Budgets and Multi-Seed Variance

Validation-matched caps (0.5%–2.0%) remove threshold confounding (Figure 2): at 2.0% cap, original raw trees fail feasibility (6.22% FPR (literal max-prob names 85.3% unknowns as known)); relaxed argmax hits 0.95% FPR and **89.9%** missed vs **48.7%** calibrated trees (0.95%), **19.3%** TriLens (2.14%), and **20.2%** connection-only (1.44%) (diff -0.8 pp [-4.9, +2.4]). Softmax/energy (20.6%/20.2% missed) match distance (Figure 2b). Across five pipeline seeds (Table 3a), five-seed macro-F1 averages **0.920 ± 0.035** with **22.6% ± 1.9%** missed unknowns, while false-family naming swings widely (**29.7% ± 30.3%**, range 0.4%–74.4%); three-fold host-disjoint CV averages **0.915 ± 0.004**. Five-seed averaging without retraining reaches **0.960** macro-F1, **0.62%** benign escalation and **2.5%** false-family naming (Table 3a).

![](../outputs/figures/fig2_matched_fpr.png)

*Figure 2: Tier B (`report_test`) unknown attacks missed vs. benign false escalation at validation-matched caps (0.5%–2.0%) with host-clustered 95% intervals (`outputs/eval/matched_workload.json`).*

### 4.3 Refit Modality Ablations and Stacking Diagnosis

Test-time masking biases importance (Hooker et al., 2019): masking image keeps F1 flat (0.940 vs 0.941) but spikes FPR to 58.8% via zeroed distance inputs. Seven-subset, five-seed refits at matched caps isolate true gains (Table 4, Figure 3): Shapley macro-F1 shares attribute +0.319 to connections, +0.303 to images, and +0.144 to strings (beacons: text +48.5 pp, image -17.5 pp). Validation stacking adds 2,153 labels; at zero extra labels and identical rules, logit averaging hits **0.972** F1, connection-only hits **915** (5.0/12.5 ms) vs full **983** (11.6/18.1 ms), and selective routing (34% full) hits **919** (oracle 839) at 2.39% FPR (diff +3 [+1, +7], no S1 gain). MiniLM fine-tuning lifts string AUROC (0.902 to 0.952); fusion, rules, and fast gate add no aggregate TON_IoT gain.

Epoch-1 selection in 4/5 seeds reflects stacking leakage on in-sample Stage-1 embeddings (Wolpert, 1992) and checkpointing on a non-deployed score over 113 injection windows. Our string audit isolates text's niche: only 41.5% of attack and 25.6% of benign windows carry scorable strings, text flips just 4 benign development verdicts (9.1% validation string FPR), and a length-and-character probe hits 79.7% source accuracy.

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
| Late Fusion: Logit Avg (0-param, 5-seed) | 0.965±0.007 | 22.5% | 1.89% | 1,075 | 63% |
| Late Fusion: Val LogReg (+2,153 val lbl) | 0.970±0.008 | 23.0% | 2.32% | 1,099 | 64% |
| Fair 0-val-lbl: Conn-only + kNN (5.0 ms) | 0.956 | 18.5% | 1.98% | 915 | – |
| Fair 0-val-lbl: Train Stack, in-sample (11.6 ms) | 0.924 | 18.9% | 1.98% | 898 | – |
| Fair 0-val-lbl: Selective Switch (34% full) | 0.956 | 18.5% | 2.39% | 919 | – |
| Shipped A0 (MiniLM + Stage-1 kNN) | 0.941 | 22.3% | 1.40% | 1,050 | 58% |
| Masking artifact A1 (Drop Img, no refit) | 0.940 | 18.5% | 58.76% | 1,374 | 96% |
| Masking artifact A2 (Drop Text, no refit) | 0.939 | 22.3% | 1.24% | 1,049 | 2% |
| Joint Fusion A4 (co-adapted, >2% FPR) | 0.916 | 16.4% | 2.14% | 821 | – |
| No Disagreement A5 | 0.941 | 22.3% | 1.07% | 1,048 | 2% |
| No SSL Pretraining A7 (>2% FPR) | 0.906 | 10.9% | 4.08% | 596 | – |
| No Rules A9 / No Tier-1 A10 (identical) | 0.941 | 22.3% | 1.40% | 1,050 | 58% |

*Table 4: Tier B (`report_test`) 7-subset × 5-seed refit modality ablations, Shapley shares, late-fusion baselines, 0-val-label fair fusion & selective switch (`outputs/eval/fair_fusion_and_switch.json`), and structural checks (`outputs/eval/refit_modality_ablations.json`, `outputs/eval/ablations.csv`).*

### 4.4 Training and Loss Choices

Dropping contrastive loss cuts connection val F1 to 0.941, dropping hard negatives hurts strings, and dropping pretraining drops test F1 to 0.906 (cost 596 at infeasible 4.08% FPR). Weight averaging gave zero lift; SGD stalled at 0.564.

Inverse-frequency cross-entropy led single-seed val F1 (0.990 vs 0.975), with higher learning rate (0.990), no dropout (0.988), and unweighted loss (0.984) — all within five-seed SD (0.053) — plus lower ECE (0.0011 vs 0.0028) and distance AUROC (0.985 vs 0.973). We kept logit adjustment plus contrastive loss for analytical prior recovery and contrastive lift (0.851 to 0.973); multi-seed sweeps remain open.

## 5. Trust and Safety: Calibration, Cost, Robustness, and Monitoring

### 5.1 Calibration and Cost Decomposition

Prior recovery and regularized bias-temperature scaling (Menon et al., 2021) cut fused ECE 0.3422 to 0.0052 (Figure 4a; sealed over-sharpening worsens ECE 0.0112 to 0.0250 vs prior-only). Because 98–99% of known items sit top-bin, headline ECE reflects easy cases (Roelofs et al., 2022). Beyond top-bin ECE: equal-mass 0.0086, class-wise 0.0033, NLL 0.0451, Brier 0.0172, CIC-IDS2017 0.0089 (cal-HGB 0.0076). Unknowns keep high confidence (mean 0.844, 49.6% >= 0.90), needing distance abstention. Selective error (Figure 4b): **2.29%** at 92.1% coverage vs 4.54% at 94.4% for calibrated trees. Calibration degrades under shift (Ovadia et al., 2019); abstention shares track the first gate firing.

Cost decomposition exposes our main bottleneck (Figure 4c): missed attacks (58 at cost 50) drive **95.4%** of cost, unknowns drive **87.2%**, and **44 sparse 1–2-event unknowns drive 72.4%**. Discounting <3-event distance cuts benign distance alarms 2.39% to 0.49% (FPR 2.68% to 1.40%) but raises sparse misses 27 to 44/55 (S1 752 to 1,050). Over five regimes, TriLens saves 44.5%–52.4% vs calibrated trees fixed (2.3%–56.7% re-tuned); infeasible raw trees (6.3% FPR) beat it on 4/5.

![](../outputs/figures/fig4_reliability_cost_decomp.png)

*Figure 4: (a) 15-bin reliability diagram with per-bin counts before and after calibration; (b) Selective risk-coverage trade-off (`outputs/eval/risk_coverage.csv`); (c) Exact S1 expected-cost decomposition showing 44 sparse 1–2 event unknown windows driving 72.4% of total cost (`outputs/eval/cost_decomposition.json`).*

### 5.2 Threshold Stability, Robustness, and Drift Monitoring

Bootstraps confirm acceptance threshold flatness across [0.03, 0.97], while distance ([0.18, 0.34]) and disagreement ([0.69, 0.77]) stay tightly identified. Four-to-one leave-one-family-out transfer yields 25.1% ± 23.6% missed unknowns, confirming family spread.

Under stress (Figure 5a), IP/port/clock shifts cause **0.0%** flips and string blackouts hold **0.939** F1. Limits: field corruption cuts F1 0.941 to **0.606** at 75% and lifts missed unknowns 22.3% to **71.4%** at 25% (**86.1%** at 75%); background mixing cuts F1 0.964 to **0.590** at +50 decoys (below 256-cap) and **0.210** at +5,000; event dropout hits 6.4% FPR at 75%; un-stringed beacons evade single-window detection.

Online, our Wilson-bounded monitor (Figure 5b) emits **0** normal false alerts and catches shifts in **12 windows**; maintainers check Zeek health, recalibrate, or update allowlists.

![](../outputs/figures/fig5_robustness_monitoring.png)

*Figure 5: (a) Five-level stress curves across R1–R6 (`outputs/eval/robustness.csv`, noting R5 unknown-missed spike at 25%–75% corruption); (b) 300-window real frozen-verdict drift replay with Wilson bounds (`outputs/monitoring/drift_simulation.json`).*

## 6. Efficiency and Cross-Network Generalization

### 6.1 Scoped CPU Latency and Memory

Table 5a separates single-window latency from batched throughput and streaming from full-eval RAM. Warm batch-1 takes **12.1 ms p50 / 21.9 ms p95**, batch-16 **16.3 ms p95** (128.2k conn/s). Streaming uses **1.07 GB** RAM (2.44 GB OS peak) vs **9.1 GB** for full eval. Medians (ms): rules 0.2, gate 0.4, conn 2.0, image 3.3, cached text 0.1 (9.6 p95 miss), fusion 0.7, distance 2.8. MiniLM cuts parameters >80% vs ModernBERT, speeds CPU scoring >5×, and lifts string AUROC. Measured on Windows-AMD64; Apple Silicon wheels are locked, physical Mac run pending (not run).

| Scope / Lever | Params | p50 / p95 ms | Peak RSS | Quality (F1 / Str AUC) | Thru / Status |
|----------------------------|--------|--------------|------------|--------------------|--------------|
| **Warm batch-1 full shipped path** | 28.62M | 12.1 / 21.9 | 1.07 GB WS / 2.44 GB OS Peak | F1 0.941 / 0.952 | single-win |
| `E1_baseline_fp32` (batch-16) | 157.18M | 13.6 / 98.3 | 1.82 GB | 0.939 / 0.934 | 36.5k/s |
| `E4_max_len_32` (batch-16) | 157.18M | 13.3 / 50.0 | 1.76 GB | 0.939 / 0.925 | 54.8k/s |
| `E5_minilm_text` (batch-16) | 28.62M | 7.3 / 16.3 | 1.07 GB | 0.941 / 0.952 | 128.2k/s |
| `E6_dynamic_int8_probe` (batch-16) | 28.62M | – / – | – | – / – | unsupported |
| Full `just evaluate` process | all | – | 9.1 GB | full suite | multi-model |

*Table 5a: Scoped CPU latency (warm batch-1 full path vs. batch-16 throughput) and peak memory (streaming vs. full eval; `outputs/eval/efficiency.json`, `outputs/eval/metrics.json`).*

### 6.2 Host Novelty and Cross-Network Transfer

Host stratification exposes severe confounding (Table 5b): seen hosts average 1.00% FPR (14.7% missed) vs 9.40% (58.5%, 0 known attacks) on new hosts, widening 82-host missed intervals to [1.3%, 65.9%]; three hosts produce all 238 unknowns (seen .33 misses 65.9% vs new .37 at 58.5%), confounding novelty with host identity. Across unseen networks (Tier B), TriLens holds 88.5% CIC-IDS2017 recall and 78.8% UWF micro (59.3% five-tactic macro), while frozen calibrated trees collapse (15.9% / 0.6%) and raw trees drop to 41.6% / 10.4%. CIC-IDS2017 excludes 373 mixed windows (371 botnet); UWF-ZeekData24 retains a seasonal confound.

| Regime / Dataset (System) | Tier | Benign FPR | Recall / F1 | OOD AUC | Cost S1 |
|--------------------------------|----------|----------|----------------|--------|---------|
| TON_IoT `report_test` (Seen hosts) | Tier B | 1.00% | Unk lk 14.7% | 0.971 | 664 |
| TON_IoT `report_test` (New hosts) | Tier B | 9.40% | Unk lk 58.5% | 0.803 | 7,747 |
| TON_IoT 3-Fold Host-Disjoint (TriLens) | Tier C | 3.08% | F1 0.915 | 0.535 | 1,090 |
| TON_IoT 3-Fold Host-Disjoint (Conn-only) | Tier C | 1.31% | F1 0.920 | – | 1,094 |
| CIC-IDS2017 (TriLens, 0-shot) | Tier B | 2.52% | Rec 88.5% | 0.958 | 141 |
| CIC-IDS2017 (Raw HGB, same-proc) | Tier B | 0.97% | Rec 41.6% | 0.759 | 557 |
| CIC-IDS2017 (Calibrated HGB) | Tier B | 0.08% | Rec 15.9% | 0.844 | 785 |
| UWF `--local-nets` (TriLens) | Tier B | 2.17% | 78.8% (59.3% mac) | 0.893 | 3,536 |
| UWF `--local-nets` (Raw HGB) | Tier B | 6.40% | Rec 10.4% | 0.960 | 14,225 |
| UWF `--local-nets` (Calibrated HGB) | Tier B | 0.00% | Rec 0.6% | 0.926 | 15,708 |

*Table 5b: Seen-vs-new-host split, 3-fold host-disjoint CV, and cross-network transfer on CIC-IDS2017 and UWF-ZeekData24 alongside raw and calibrated HGB (`outputs/eval/forensic_audits.json`, `outputs/eval/cic2017_eval.json`, `outputs/eval/uwf_posthoc_localnets.json`).*

## 7. Explainability Probes, Rules, and Failure Analysis

### 7.1 Controlled Explainability Probes

Six probes test each view (Table 6a). MiniLM separates generated domains from CDN hashes (2.67% FPR), keeps 0% attack suppression, resists TLD swaps, and raises risk on 11/12 minimal pairs. Deterministic 90-second autocorrelation isolates beacons (**0.973 AUROC**), whereas the **learned image network scores 0.219 (inverted)** because training lacks beacons. Outbound asymmetry catches large direct-IP uploads, triggers benign backup FPs (>100 KB), and misses chunked slow exfiltration (<10 KB/flow). Offline ATT&CK retrieval hits **Hit@3 = 0.88** (target 0.85) and **MRR@3 = 0.83**.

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

Table 6b separates failure-driven rules (credential/SQLi mislabelling, null-byte fuzzing, multicast DNS strings) from scanner and allowlist policies; disabling rules leaves TON_IoT cost flat. Table 6c links failure buckets to actions; eight-round QA and clinic regressions (19/19) sit in the companion log.

| Rule | Action / Field | Origin (Observed Failure vs. Policy) | Before/After Evidence |
|------|--------------------|--------------------------------------------|------------------------------------|
| `R001` | `malicious` (`ua`) | Proactive scanner-UA rule from tool docs; split from intermediate R001 for tactic precision | 0 val benign FPs; catches live Nmap/Nikto/Gobuster UAs |
| `R002` | `malicious` (`ua`) | Observed failure: intermediate `verdicts.jsonl` (lines 21-22) mislabelled Hydra/Medusa as Recon | Maps credential tools to `password` / TA0006 (0 benign FPs) |
| `R003` | `malicious` (`ua`) | Observed failure: intermediate `verdicts.jsonl` (line 20) mislabelled SQLmap as Recon | Maps web exploit tools to `injection` / TA0001 (0 benign FPs) |
| `R004` | `malicious` (`uri`) | Observed red-team fuzzing `R2-H2a/b/c`: raw `\x00`/`%00`/`\u0000` URI bypassed display strip | Passes 3/3 live null-byte URI tests before display stripping |
| `A001` | `normal` (`host`) | Operator policy allowlist (exempts vetted clinic servers without mutating neural weights) | Empty default allowlist; zero unvetted suppression |
| `A002` | `ignore_string` (`dns`) | Observed string FP: intermediate `verdicts.jsonl` line 9 (`normal` 0.996, string score 0.811 on `_ipp._tcp.local`) | Ignores `.local`/`.arpa` in string view only; traffic views active |

*Table 6b: Deterministic Tier-0 rule traceability separating observed development failures from proactive/policy rules (`configs/rules.toml`, `docs/decisions.md`).*

| Split | Failure Bucket | Count (%) | Action & Before/After Effect |
|------------|--------------------------|-------------|----------------------------------------------|
| `sealed_test` | `ood_knn_fp` | 93 (50.8%) | Proposed mitigation: site onboarding (`calibrate-site`, unverified before/after) |
| `sealed_test` | `low_event_stealth` | 50 (27.3%) | Sparse 0.5× discount (dev test: benign OOD 2.39%->0.49%, sparse misses 27->44/55; sealed un-ablated) |
| `report_test` | `low_event_stealth` | 49 (48.5%) | Sparse 0.5× discount cut benign OOD 2.39%->0.49% (sparse misses 27->44/55; 0/55 via kNN) |
| `report_test` | `zero_string_attack` | 13 (12.9%) | Stage-1 `[z_conn+z_img]` kNN immune to string blackouts |
| `cic2017` | `cross_network_benign_fp` | 150 (91.5%) | DNS-row dropout cut CIC FPR 23.1%->2.52%; needs site calibration |
| `cic2017` | `cross_network_missed_attack` | 13 (7.9%) | `--local-nets` + outbound asymmetry lifted CIC rec 80.5%->88.5% |

*Table 6c: Top mutually exclusive failure buckets per split with linked actions (`outputs/eval/failure_taxonomy.csv`).*

## 8. Insights, Alert Budget, Study, Limitations, and Ethics

### 8.1 Practical Insights and Clinic Alert Budget

- **Sparse-window dominance:** 72.4% of cost stems from 44 1–2-event unknowns, questioning standalone scoring of two connections.
- **Thresholds fail before rankings:** Calibrated trees rank UWF at 0.926 AUROC yet recall 0.6% at their frozen threshold.
- **Base-rate fallacy (Axelsson, 2000):** Precision falls from **92.3%** (16.2%) to **38.7%** (1%) and **5.9%** (0.1%).
- **Distance drives sealed errors:** Over half of sealed benign errors (93 windows) stem from distance, needing onboarding.

Per eight-hour shift, 250 hosts produce **12,000 active windows** (half occupancy): **~168 false alerts/day** at 1.40% dev FPR or **~438/day** at 3.65% sealed FPR. At two min/review, that demands **5.6–14.6 h/day**. Analysis-only host-hour grouping (unshipped) trims all dev alerts 4.4× (444 to 100) but benign alarms only **34 to 32** (three hosts drive 53%; CIC benign 150 to 107). Best policy shifts with prevalence (Table 7): calibrated trees edge TriLens at 0.1%, TriLens leads at 0.15%, connection-only leads at 1%–16.2%, and raw trees breach 2.0%.

| Archived Policy (Dev Conditional Rates) | Dev FPR (<=2%?) | S1/1k @ 0.1% | S1/1k @ 1.0% (Min/Shift) | S1/1k @ 16.2% |
|----------------------------------|---------------|-------------|------------------------|-------------|
| **Full TriLens** | 1.40% (Within) | 22.9 | 80.4 (543 m) | 1,050 |
| Connection-only | 1.94% (Within) | 24.3 | 68.5 (678 m) | 814 |
| Calibrated HGB | 0.95% (Within) | 22.8 | 142.3 (402 m) | 2,157 |
| Raw HGB (exceeds cap) | 6.26% (**Exceeds**) | 67.0 | 106.1 (1,708 m) | 766 |

*Table 7: Clinic prevalence & staffing sensitivity holding conditional rates fixed from `report_test` (`12,000` active windows/shift, `2` min/review before grouping; `outputs/eval/clinic_prevalence_sensitivity.csv`).*

Bounded feedback fits a linear head on frozen embeddings (loss 0.693 to 0.255 within 10k). Our five-volunteer blinded crossover (20 distinct live-verified cases) tracks triage time, accuracy, and automation bias (Buçinca et al., 2021), but remains unexecuted (not run).

### 8.2 Deployment Recommendation, Harms, Privacy, and Open Work

**Recommendation:** Deploy connection-only plus distance on lean clinics, or full TriLens after benign onboarding when string beacons matter; never deploy uncalibrated trees solo.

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
