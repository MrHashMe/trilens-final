# TriLens: Open-World Zeek Host-Window Triage

**MAAI-7103-001 Final Report** — Ahmed Alhashmi, Majed Zawbaa, Abdullah Alhamadi  
**Release:** v1.4.2 (frozen v1.2.0 weights; sealed receipt 86049f5) | **Audit:** 1239ef7 | **Config:** 404bae16586b59c3 | **Tests:** 302 passing  
*AI Disclosure:* AI assisted with code, tests, audits, and drafts; the team directed decisions, verified outputs programmatically, and owns all analyses (timeline).

## 1. User, Problem, and Core Finding

TriLens triages Zeek logs offline for Mariam, sole IT admin at a 250-person clinic lacking a 24/7 SOC, where benign alerts dominate (Alahmadi et al., 2022) and closed-world models miss novel attacks.

On CPU, five-minute host-windows map to **normal**, **malicious** (family, ATT&CK tactic), **anomalous** (abstention), or **cannot assess** (corrupt-log guidance), separating **calibrated probability**, **Tier-1 screen**, **review priority**, and **rule evidence** (Guo et al., 2017); blocking and PCAPs are excluded.

**Core mechanistic finding:** On 238 unseen backdoor/ransomware windows, **173/178 abstentions (97.2%)** use distance, 5 low confidence, and **0 disagreement**. Dropping disagreement holds misses at 22.3% yet cuts beacon recall **58% to 2%**. Trees beat TriLens on most sealed metrics; TriLens's niche is fewer false family labels, string beacons, and cross-network transfer.

## 2. System Design and Parameter Budget

TriLens separates validation, rules, fast screening, three encoders, decoupled fusion, distance abstention, and retrieval (Figure 1), isolating scanner, null-byte URI, allowlist, and mDNS rules outside weights.

![](../outputs/figures/fig1_architecture.png)

*Figure 1: TriLens pipeline showing Tier-0 rules, Tier-1 screen (short-circuit bypass; Tier-2 neural skipped), pre-subsampling traffic image extraction, frozen Stage-1 encoders (`ConnTransformer`, `all-MiniLM-L6-v2`, `TrafficImageCNN`), Stage-1 `DeepKNN` distance, cross-view disagreement, runnable `full` vs. `conn_only` policies, and ATT&CK v19.2 retrieval.*

### 2.1 Three Modality-Specific Encoders

- **Connection (scratch, 3.92M):** Four-layer Transformer (<=256 events) with continuous scaling, relative times, masked pretraining, and DNS dropout.
- **Strings (MiniLM, 22.71M):** Scores DNS, TLS, HTTP, user agents, and notices—text transfers where flow LLMs lag trees (Mehavilla et al., 2026); MiniLM (Wang et al., 2020) replaced ModernBERT via external strings and hard negatives.
- **Traffic image (scratch, 0.58M):** Built pre-subsampling: semantic grid, rate/byte series, 150s autocorrelation, outbound asymmetry.

### 2.2 Decoupled Fusion and Verified Budget

Frozen encoders feed fusion with absent-view tokens and modality dropout; Tier-1 screens routine traffic separately, and runnable connection-only skips text/image (100% parity; Table 1).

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

Three Zeek datasets share a 46-column schema (Table 2): TON_IoT (Moustafa, 2021) spans five known families, val unknown injection, held-out ransomware/backdoor, and benign HTTP (22.34M to 19.13M rows); CIC-IDS2017 (Engelen et al., 2021) and UWF-ZeekData24 (Elam et al., 2025) test zero-shot transfer.

### 3.1 Deduplication, Host Overlap, and Ledger Cap

Time-ordered blocks and ten-minute embargoes block leakage; deduplication removes 38 cross-split duplicates. Near-duplicates (>=0.999 train cosine: val 28.2%, dev 14.9%) shift F1 to 0.825, misses to 20.1% (cal-HGB 0.930 to 0.821), dropping 34/36 DoS. Holding out eight pure-normal hosts stops bridging, yet **94.5%** dev and **87.2%** sealed windows share dual-role train hosts (Saeb et al., 2017), addressed via host stratification, clustered CIs, and host-disjoint folds. Our locked ledger caps training at **9,050/10,000** (0 hand-labeled; 75 ambiguous audited; Flood et al., 2024).

### 3.2 Three-Tier Evidence Hierarchy

Our 50-line ledger logs **44 dev**, **3 sealed**, and **3 UWF** reads (plus CIC-IDS2017; historical 8 sealed / 6 UWF local replays; 0 new sealed in v1.4.2). Only read 1 was blind; later reads followed audit fixes, blind UWF gave 21 benign windows before adding the campus subnet, and defaults skip sealed splits. Because reuse biases holdouts (Dwork et al., 2015; Arp et al., 2022), sealed splits stay frozen:

- **Tier A (Blind):** First sealed read only.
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

Our **primary metric** is **unknowns missed at <= 2.0% benign FPR**, summarized by cost **S1**/1k windows (missed 50, false malicious 3, benign review 1, wrong family 1, abstention 0.5), replacing incentive-inverted S0 (benign 2, false malicious 1). We also track **known macro-F1** and **unknowns named as known**.

### 4.1 Honest Baseline Comparison Across Tiers

On Tier A blind, max-prob trees beat TriLens on F1, misses, FPR, and cost (naming 62.2% unknowns; same-proc missed 87.0%, S1 3,507 pre-repair). On Tier B sealed, repaired trees beat TriLens on misses/FPR (Table 3a). On dev, TriLens beats raw trees on F1/feasibility (1.40% vs 6.3% FPR) and cal-HGB on misses/cost, trailing connection-only and infeasible always-escalate. Shortcut controls fail (max F1 0.279 across four controls).

| Evidence Tier | System | Macro-F1 | Unk. Missed | Benign FPR | Unk. Named | OOD AUC | Cost S1 |
|-------------------|---------------------------|---------------|-------------|-----------|----------|----------|---------|
| **Tier A (Blind)** | **TriLens v1.0 (only blind)** | 0.875 | 25.2% | 3.1% | 5.7% | 0.937 | 1,042 |
| **Tier A (Blind)** | Raw HGB + max-prob (v1.0) | 0.898 | 5.2% | 0.9% | 62.2% | 0.954 | 659 |
| Tier B (Sealed v1.2) | **TriLens v1.2 (sealed)** | 0.879 | 20.9% | 3.7% | 3.0% | 0.946 | 890 |
| Tier B (Sealed v1.2) | Raw HGB (same-proc, sealed) | 0.898 | 5.2% | 0.9% | 0.0% | 0.954 | 629 |
| Tier B (Sealed v1.2) | Calibrated HGB (sealed) | 0.912 | 50.0% | 0.3% | 0.0% | 0.985 | 2,201 |
| Tier B (`report_test`) | **TriLens s101 (`report_test`)** | 0.941 [0.843, 0.966] | 22.3% [13.6, 35.0] | 1.4% [0.9, 1.9] | 2.9% | 0.953 | 1,050 |
| Tier B (`report_test`) | Conn-only (`report_test`) | 0.956 | 16.4% | 1.9% | 0.0% | 0.967 | 814 |
| Tier B (`report_test`) | Raw HGB (`report_test`, infeas.) | 0.802 | 14.7% | 6.3% | 0.0% | 0.888 | 766 |
| Tier B (`report_test`) | Calibrated HGB (`report_test`) | 0.930 | 47.5% | 0.9% | 0.4% | 0.956 | 2,157 |
| Tier B (`report_test`) | Always-Anomalous (infeas.) | 0.000 | 0.0% | 100.0% | 0.0% | – | 919 |
| Tier B (`report_test`) | TriLens 5-seed (mean±SD) | 0.920±0.035 | 22.6±1.9% | 2.06±1.27% | 29.7±30.3% | 0.898±.029 | 1,106±92 |
| Tier B (`report_test`) | **TriLens 5-seed Ensemble** | 0.960 | 24.8% | 0.62% | 2.5% | 0.921 | 1,148 |
| Tier C (Val LOFO) | TriLens 2-seed exact LOFO | 0.968±0.002 | 22.4±0.8% | 1.22% | – | 0.902 | 1,436 |
| Tier C (Host-Disj.) | TriLens Full 3-Fold CV | 0.913±0.002 | – | 3.13% | – | 0.541† | 1,094 |

*Table 3a: Evidence-tiered comparison across Tier A blind (`outputs/eval/v1_0_sealed_metrics.json`), Tier B reused (`outputs/eval/metrics.json`, `outputs/eval/sealed_metrics.json`, `outputs/eval/multiseed_pipeline.json`), and Tier C validation (`outputs/eval/multiseed_pipeline.json`). OOD AUC: `238` vs. `2,657` known (`0.952` Full, `0.956` Conn); benign-only (`2,427`): `0.952`/`0.955`; 0-pos=`None`. Bracketed intervals use `host×hour` clustering (521 clusters); 82-host intervals appear in §6.2. †Host-disjoint Stage-1 kNN distance AUC on known attacks vs. benign (`0.541`; `1-P(normal)` attack-vs-benign AUC = `0.917` vs. Conn-only `0.979`, Cal-HGB `0.980`).*

| Proposal Target | `report_test` (Tier B) | `sealed_test` (Tier A/B) | Honest Status |
|--------------------------|----------------------|------------------------|------------------------------------------|
| Known F1 >= Cal-HGB - 0.01 | 0.941 vs 0.930 | 0.879 vs 0.912 (blind 0.875 vs 0.898) | **Partial:** dev pt met (+0.011 [-0.018, +0.041], CI crosses -0.01); missed sealed/blind |
| Unk. missed <= X/2 (FPR<=2%) | 22.3% vs Cal 47.5% / Raw 14.7% | 20.9% vs Cal 50.0% / Raw 5.2% | **Not met jointly:** sealed FPR 3.65%; met vs Cal-HGB only |
| Benign FPR <= 2.0% | 1.40% | 3.65% [2.16%–5.61%] | **Partial:** met dev (1.40%); missed sealed (3.65%) |
| Cost S1 < Calibrated HGB | 1,050 vs 2,157 | 890 vs 2,201 (raw 629) | **Met vs Cal-HGB:** trails raw HGB (629), Conn (814), & infeas. AA (919) |
| Held-out OOD AUROC >= 0.90 | 0.953 | 0.946 (raw HGB 0.954) | **Met** (baseline also meets) |
| Calibrated ECE <= 0.05 | 0.0052 | 0.0250 | **Met** (98–99% top-bin; see class-wise/NLL/Brier) |
| CPU p95 <= 2 s, RSS <= 8 GB | Streaming 1.15 GB; full eval 9.0 GB | Mac ARM64 `[NOT RUN]` | **Windows met; Mac pending** (streaming 1.15 GB vs full eval 9.0 GB) |
| Triage time <= 0.5x (acc. kept) | Protocol pre-registered | Human sessions pending | **Not run** |

*Table 3b: Proposal targets evaluated candidly across `report_test`, `sealed_test`, and `v1.0.0` blind splits (`outputs/eval/metrics.json`, `outputs/eval/sealed_metrics.json`).*

**Takeaway:** TriLens trails tuned trees on TON_IoT; its niche is fewer false family labels (5.7% blind, 3.0% sealed vs 62.2% max-prob; 5-seed 0.4%–74.4%), paired known-attack naming (**215/230** vs **207/230** connection-only, **+8**), fewer missed sealed known attacks (3.6% vs 9.7%), string beacons, and cross-network transfer.

### 4.2 Matched Budgets and Multi-Seed Variance

Matched val caps (0.5%–2.0%) remove threshold confounding (Figure 2): at 2.0% cap, raw trees fail feasibility (6.22% FPR; literal max-prob names 70.6% unknowns); relaxed argmax hits 0.95% FPR and **89.9%** missed vs **48.7%** calibrated (0.95%), **19.3%** TriLens (2.14%), and **20.2%** connection-only (1.44%, diff -0.8 pp [-4.9, +2.4]). Softmax/energy (20.6%/20.2%) match distance (Figure 2b). Across five seeds (Table 3a), five-seed F1 averages **0.920 ± 0.035** with **22.6% ± 1.9%** missed unknowns, while false naming swings **29.7% ± 30.3%** (0.4%–74.4%); host-disjoint CV averages **0.913 ± 0.002**. Zero-retrain five-seed averaging reaches **0.960** F1, **0.62%** FPR, **2.5%** false naming (Table 3a).

![](../outputs/figures/fig2_matched_fpr.png)

*Figure 2: Tier B (`report_test`) matched-budget evaluation (`outputs/eval/matched_workload.json`): (a) unknown attacks missed vs. benign false escalation across core systems at 0.5%–2.0% validation caps with host-clustered 95% CIs (highlighting infeasible raw-tree floor and relaxed argmax); (b) five A6 novelty detectors (`Stage-1 kNN`, `Fused kNN`, `MSP`, `Energy`, `Mahalanobis`) across validation caps.*

### 4.3 Refit Modality Ablations and Stacking Diagnosis

Masking biases attribution (Hooker et al., 2019): masking image keeps F1 flat (0.940 vs 0.941) yet spikes FPR to 58.8%. Five-seed, seven-subset refits isolate true gains (Table 4, Figure 3): Shapley F1 shares: +0.319 conn, +0.303 image, +0.144 text (beacons: text +48.5 pp, image -17.5 pp). At 0 extra val labels, logit avg hits **0.972** F1 (S1 1,033), connection-only hits **917** (2.5/7.7 ms) vs full **982** (10.0/18.8 ms), and selective routing (28% full) hits **918** (oracle 841, 2.22% FPR; beacons full 60%, conn 4%, switch 58%). Train stacking hits 899 via 100% in-sample overfit. MiniLM lifts string AUC (0.902 to 0.952).

Epoch-1 selection in 4/5 seeds reflects in-sample stacking leakage (Wolpert, 1992) and checkpointing on a non-deployed score over 113 injections. Strings: 41.5% attack / 25.6% benign carry strings; text flips 4 benign dev verdicts (3 early/1 late; 9.1% val FPR; vs 5.3/10.0 shuffled), shape hits 79.7% source acc. On hard negatives (n=230), MiniLM leads pooled AP (**0.625** vs **0.421** char n-gram, 0.115 shape) via cross-prefix suppression, yet **char n-gram wins both positive prefixes** (DNS **0.656** vs 0.569; URI **0.986** vs 0.908; TLS/UA 0 pos); MiniLM wins held-out DGA median recall (**96.2%** vs **54.7%**) and beacons (**58%** vs **2%**).

![](../outputs/figures/fig3_refit_ablations.png)

*Figure 3: Tier B (`report_test`) modality attribution (`outputs/eval/refit_modality_ablations.json`): (a) 7-subset × 5-seed refit ablations and two late-fusion baselines (`Logit Avg`, `Val LogReg +2.2k lbl`) at 2% val cap (mean ± SD); (b) exact 5-seed modality Shapley values across Known F1, Unknown Caught, and Beacon Challenge.*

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
| Fair 0-val-lbl: Full TriLens s101 (10.0 ms) | 0.941 | 21.0% | 1.81% | 982 | 60% |
| Fair 0-val-lbl: Conn-only + kNN (2.5 ms) | 0.956 | 18.5% | 1.98% | 917 | 4% |
| Fair 0-val-lbl: Fixed Logit Avg s101 (10.0 ms) | 0.972 | 22.3% | 1.57% | 1,033 | 60% |
| Fair 0-val-lbl: Train Stack, 100% in-sample (10.0 ms) | 0.924 | 18.9% | 1.98% | 899 | 60% |
| Fair 0-val-lbl: Selective Switch, 28% full (2.9 ms) | 0.956 | 18.5% | 2.22% | 918 | 58% |
| Shipped A0 (MiniLM + Stage-1 kNN) | 0.941 | 22.3% | 1.40% | 1,050 | 58% |
| Masking artifact A1 (Drop Img, no refit) | 0.940 | 18.5% | 58.71% | 1,374 | 96% |
| Masking artifact A2 (Drop Text, no refit) | 0.939 | 22.3% | 1.24% | 1,049 | 2% |
| Joint Fusion A4 (co-adapted, >2% FPR) | 0.916 | 16.4% | 2.14% | 821 | – |
| No Disagreement A5 | 0.941 | 22.3% | 1.07% | 1,048 | 2% |
| No SSL Pretraining A7 (>2% FPR) | 0.906 | 10.9% | 4.08% | 596 | – |
| No Rules A9 / No Tier-1 A10 (identical) | 0.941 | 22.3% | 1.40% | 1,050 | 58% |

*Table 4: Tier B (`report_test`) 7-subset × 5-seed refit ablations, late-fusion baselines, 0-val-label fair fusion & joint-cap selective switch (matched-window no-skip latencies `10.0/18.8 ms` full, `2.5/7.7 ms` Conn-only, `2.9/18.8 ms` Switch; `outputs/eval/fair_fusion_and_switch.json`), and structural ablations (`outputs/eval/ablations.csv`). Paired known-attack naming: TriLens `215/230` vs. Conn-only `207/230` (`+8` net).*

### 4.4 Training and Loss Choices

Dropping contrastive loss cuts val F1 to 0.941, hard negatives hurt strings, pretraining cuts test F1 to 0.906 (S1 596, 4.08% FPR); weight averaging gave 0 lift, SGD stalled (0.564).

Inverse-frequency CE led 1-seed val F1 (0.990 vs 0.975), beside higher LR (0.990), no dropout (0.988), and unweighted CE (0.984)—near one 5-seed SD (0.0133)—with lower ECE (0.0011 vs 0.0028) and kNN AUC (0.985 vs 0.973); we kept logit adjustment + contrastive loss for prior recovery and separation (0.851 to 0.973).

## 5. Trust and Safety: Calibration, Cost, Robustness, and Monitoring

### 5.1 Calibration and Cost Decomposition

Prior recovery + bias-temperature scaling (Menon et al., 2021) cut fused ECE 0.3422 to 0.0190 prior-only and 0.0052 calibrated (Figure 4a; sealed over-sharpens 0.0112 to 0.0250). With 98–99% knowns top-bin (Roelofs et al., 2022): equal-mass 0.0086, class-wise 0.0033, NLL 0.0451, Brier 0.0172, CIC 0.0089 (cal-HGB 0.0076). Unknowns stay confident (0.844, 49.6% >=0.90). 2%-cap risk (Figure 4b): **2.37%** at 91.7% cov vs 4.54% (94.4%) cal-HGB. By route, Tier-1 screen exits 218 dev windows (217 ben/1 scan; 99.5% acc, 0.0414 ECE, model skipped) vs 2,677 neural (0.0055 ECE). Shift degrades calibration (Ovadia et al., 2019).

Cost decomposition (Figure 4c): 58 missed attacks drive **95.4%** of S1, unknowns **87.2%**, and **44 sparse 1–2-event unknowns 72.4%**. Discounting <3-event distance cuts benign OOD 2.39% to 0.49% (FPR 2.68% to 1.40%) but raises sparse misses 27 to 44/55 (S1 752 to 1,050); two-stratum distance trims S1 to 959. Val-frozen 24h host history recovers 0 cold-start yet **40/55** history-rich (51 backdoor/4 ransomware; 30m=0, 2h=0; hosts .37/.33, 18 new episodes, +4 FPs, 1.57% FPR), cutting S1 **1,050 to 350** vs 1.7 shuffled. TriLens saves 44.5%–52.4% vs cal-HGB fixed (2.3%–56.7% re-tuned). Across 42 cost cells, TriLens beats calibrated and relaxed trees in **42/42**; connection-only leads 42/42 static and infeasible raw trees (6.3% FPR) 30/42.

![](../outputs/figures/fig4_reliability_cost_decomp.png)

*Figure 4: (a) 15-bin reliability diagram with per-bin counts before and after calibration; (b) Selective risk-coverage trade-off (`outputs/eval/risk_coverage.csv`); (c) Exact S1 expected-cost decomposition showing 44 sparse 1–2 event unknown windows driving 72.4% of total cost (`outputs/eval/cost_decomposition.json`).*

### 5.2 Threshold Stability, Robustness, and Drift Monitoring

Bootstraps show flat acceptance [0.03, 0.97], with tight distance [0.18, 0.34] and disagreement [0.69, 0.77]. 4-to-1 leave-one-family-out transfer yields 25.1% ± 23.6% missed unknowns.

Under stress (Figure 5a), aligned IP/clock shifts (0s..+180d) yield **0.0%** flips (non-aligned +150s boundary shift: F1 0.861) and string blackouts hold **0.939** F1. Field corruption drops F1 0.941 to **0.588** (75%) and **0.473** (**8.53%** FPR at 100%), raising misses 22.3% to **71.4%** (25%) / **86.1%** (75%); decoys drop F1 to **0.590** (+50) / **0.210** (+5k); event dropout hits 6.0% FPR at 75%; un-stringed beacons evade single-window detection.

Online, our Wilson-bounded monitor (Figure 5b) logs true per-window neural timing and feedback denominators, emitting **0** normal false alerts and catching shifts in **12 windows** (plus verified override/latency probes).

![](../outputs/figures/fig5_robustness_monitoring.png)

*Figure 5: (a) Five-level stress curves across R1–R6 (`L0–L4`: R1 10%–75% dropout, R2 25%–100% blackout, R3 ±2–30s jitter, R4 +50..+5k decoys, R5 25%–100% corruption, R6 aligned IP/clock `0s..+180d` + `+150s` boundary diagnostic; `outputs/eval/robustness.csv`, `outputs/eval/robustness.json`); (b) 300-window real frozen-verdict drift replay across Regime 1 (`Clean baseline`), Regime 2 (`Backdoor + String Blackout`), and Regime 3 (`HTTP Rollout + Malformed Burst`, first alerts `w=109, 212`, plus isolated Signal #5/#6 override & latency probes; `outputs/monitoring/drift_simulation.json`).*

## 6. Efficiency and Cross-Network Generalization

### 6.1 Scoped CPU Latency and Memory

Table 5a scopes latency and RAM. Warm batch-1 takes **10.3 ms p50 / 19.1 ms p95**, batch-16 **12.1 ms p95** (163.8k conn/s). Streaming uses **1.15 GB** RAM (2.48 GB OS peak) vs **9.0 GB** for full eval. Medians (ms): rules 0.2, gate 0.3, conn 2.0, image 2.6, cached text 0.1 (8.2 p95 miss), fusion 0.7, distance 0.6. MiniLM cuts params >80% vs ModernBERT, cuts CPU p95 latency >5× (p50 1.9×), lifts string AUC. Measured on Windows-AMD64; Apple Silicon wheels are locked, physical Mac run pending (not run).

| Scope / Lever | Params | p50 / p95 ms | Peak RSS | Quality (F1 / Str AUC) | Thru / Status |
|----------------------------|--------|--------------|------------|--------------------|--------------|
| **Warm batch-1 full shipped path** | 28.62M | 10.3 / 19.1 | 1.15 GB WS / 2.48 GB OS Peak | F1 0.941 / 0.952 | single-win |
| Warm batch-1 Conn-only path | 3.92M | 2.5 / 7.7 | 1.15 GB WS | F1 0.956 / – | single-win |
| `E1_baseline_fp32` (batch-16) | 157.18M | 10.0 / 75.2 | 1.84 GB | 0.939 / 0.934 | 49.6k/s |
| `E4_max_len_32` (batch-16) | 157.18M | 9.5 / 38.0 | 1.76 GB | 0.939 / 0.925 | 74.2k/s |
| `E5_minilm_text` (batch-16) | 28.62M | 5.3 / 12.1 | 1.15 GB | 0.941 / 0.952 | 163.8k/s |
| `E6_dynamic_int8_probe` (batch-16) | 28.62M | – / – | – | – / – | unsupported |
| ATT&CK retriever (lazy, escalated) | 22.7M (51.3M) | 3.9 / 4.6 | 1.24 GB | Hit@3 0.88 | escalated-only |
| Full `just evaluate` process | all | – | 9.0 GB | full suite | multi-model |

*Table 5a: Scoped CPU latency (warm batch-1 full shipped path with Tier-1 skip, warm batch-1 Conn-only path, and batch-16 throughput; no-skip neural 10.0/18.8 ms; summed per-stage 9.8/18.2 ms) and peak memory (streaming vs. full eval; `outputs/eval/efficiency.json`, `outputs/eval/metrics.json`).*

### 6.2 Host Novelty and Cross-Network Transfer

Host stratification exposes severe confounding (Table 5b): seen hosts average 1.00% FPR (14.7% missed) vs 9.40% (58.5%, 0 known) on new hosts, widening 82-host missed intervals to [1.3%, 65.9%]; three hosts drive all 238 unknowns (.33: 65.9%, new .37: 58.5%). Across unseen networks (Tier B), TriLens holds 88.5% CIC-IDS2017 and 78.8% UWF micro recall (59.3% macro), while frozen calibrated trees collapse (15.9%/0.6%) and raw trees drop (41.6%/10.4%). CIC-IDS2017 excludes 373 mixed windows (371 botnet); UWF-ZeekData24 retains a seasonal confound.

| Regime / Dataset (System) | Tier | Benign FPR | Recall / F1 | OOD AUC | Cost S1 |
|--------------------------------|----------|----------|----------------|--------|---------|
| TON_IoT `report_test` (Seen hosts) | Tier B | 1.00% | Unk lk 14.7% | 0.971 | 664 |
| TON_IoT `report_test` (New hosts) | Tier B | 9.40% | Unk lk 58.5% | 0.803 | 7,747 |
| TON_IoT 3-Fold Host-Disjoint (TriLens) | Tier C | 3.13% | F1 0.913 | 0.541† | 1,094 |
| TON_IoT 3-Fold Host-Disjoint (Conn-only) | Tier C | 1.34% | F1 0.920 | – | 1,092 |
| CIC-IDS2017 (TriLens, 0-shot) | Tier B | 2.52% | Rec 88.5% | 0.958 | 141 |
| CIC-IDS2017 (Raw HGB, same-proc) | Tier B | 0.97% | Rec 41.6% | 0.759 | 557 |
| CIC-IDS2017 (Calibrated HGB) | Tier B | 0.08% | Rec 15.9% | 0.844 | 785 |
| UWF `--local-nets` (TriLens) | Tier B | 2.17% | 78.8% (59.3% mac) | 0.893 | 3,536 |
| UWF `--local-nets` (Raw HGB) | Tier B | 6.40% | Rec 10.4% | 0.960 | 14,225 |
| UWF `--local-nets` (Calibrated HGB) | Tier B | 0.00% | Rec 0.6% | 0.926 | 15,708 |

*Table 5b: Seen-vs-new-host split, 3-fold host-disjoint CV, and cross-network transfer on CIC-IDS2017 and UWF-ZeekData24 alongside raw and calibrated HGB (`outputs/eval/forensic_audits.json`, `outputs/eval/cic2017_eval.json`, `outputs/eval/uwf_posthoc_localnets.json`). †kNN distance on known attacks vs. benign (`1-P(normal)` = `0.917`).*

## 7. Explainability Probes, Rules, and Failure Analysis

### 7.1 Controlled Explainability Probes

Six probes test views (Table 6a): MiniLM separates DGAs from CDN hashes (2.67% FPR), keeps 0% suppression, resists TLD swaps, rises on 11/12 minimal pairs (PARTIAL: 42% benign FPR@0.5); 90s autocorrelation isolates beacons (**0.973 AUC**) while **learned image scores 0.219 (inverted)**; asymmetry flags direct-IP uploads yet trips backups and misses chunked exfiltration. ATT&CK retrieval hits **Hit@3 = 0.88** (**22/25** vs **18/25** leave-one-out prior, MRR@3 = 0.83), with all **+4** gains on family-absent abstentions (**10/12** vs **6/12**; supplied 12/13). Counterfactuals verify **100%** attribution/specificity (**80%** disagreement vs 7.3% distance necessity). Connections and FFT work; CNN fails periodicity (-17.5 pp Shapley); text rescues synthetic/DGA strings without TON_IoT attack flips.

| Probe | Hypothesis Tested | Key Result | Status |
|-------|------------------------------|--------------------------------------------|----------------|
| `X1` | Distinguish DGA strings from CDN noise | WL AUC=0.983, CDN FPR=2.67% | **PASS** |
| `X2` | Separate periodic vs. random timing | FFT 90s=0.973; **CNN=0.219 (inv.)**; e2e 87%/90% | **PARTIAL (FFT/CNN)** |
| `X3` | Monotonic risk rise on exploit token | 91.7% up (11/12; 1 inv: `ua_hydra`, ben FPR@0.5=42%) | **PARTIAL** |
| `X4` | Escalate DGA; 0% benign suppression | top30=100%, rnd30=57%, supp=0.0% | **PASS** |
| `X5` | Modest shift on TLD swap alone | shift 0.073/0.154 | **PASS** |
| `X6` | 0% flips on identity/clock shift | max prob diff=0.0000, flips=0.0% | **PASS** |

*Table 6a: Controlled explainability probes (`outputs/eval/probes.json`), mechanism counterfactual faithfulness (`outputs/eval/workbook_experiments.json`), and ATT&CK retrieval (`outputs/eval/retrieval_eval.json`).*

### 7.2 Rule Traceability and Failure Buckets

Table 6b separates failure-driven rules (credential/SQLi, null-byte URI, mDNS) from scanner/allowlist policies (disabling rules leaves TON_IoT cost flat); Table 6c maps failures to actions (19/19 clinic checks in companion log).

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
| `sealed_test` | `ood_knn_fp` | 93 (50.8%) | Later-block onboarding: 0 kNN drop (+47 fast-exit, CIC drift 4,147->103); needs site kNN |
| `sealed_test` | `low_event_stealth` | 50 (27.3%) | Sparse 0.5× (dev OOD 2.39%->0.49%, misses 27->44/55; sealed un-ablated) |
| `report_test` | `low_event_stealth` | 49 (48.5%) | Sparse 0.5× cut benign OOD 2.39%->0.49% (misses 27->44/55; 0/55 kNN) |
| `report_test` | `zero_string_attack` | 13 (12.9%) | Stage-1 `[z_conn+z_img]` kNN immune to string blackouts |
| `cic2017` | `cross_network_benign_fp` | 150 (91.5%) | DNS-row dropout cut CIC FPR 23.1%->2.52%; needs site calibration |
| `cic2017` | `cross_network_missed_attack` | 13 (7.9%) | `--local-nets` + outbound asymmetry lifted CIC rec 80.5%->88.5% |

*Table 6c: Top mutually exclusive failure buckets per split with linked actions (`outputs/eval/failure_taxonomy.csv`).*

## 8. Insights, Alert Budget, Study, Limitations, and Ethics

### 8.1 Practical Insights and Clinic Alert Budget

- **Sparse dominance:** 72.4% of cost stems from 44 1–2-event unknowns, best solved via causal host history.
- **Thresholds fail first:** Calibrated trees rank UWF at 0.926 AUC yet recall 0.6% frozen.
- **Base-rate fallacy (Axelsson, 2000):** Precision falls from **92.3%** (16.2%) to **38.7%** (1%) and **5.9%** (0.1%).
- **Distance & onboarding:** 93 sealed benign errors stem from distance; later-block onboarding leaves distance unchanged (**0** drop), adding **+47** dev fast-exits and cutting CIC drift alarms **4,147 to 103**.

At 12,000 windows/shift (K=30), 0.1% prevalence requires **<=0.163%** benign FPR (true alerts saturate 30 slots at **0.285%**); dev (1.40%) and sealed (3.65%) FPRs yield **~168–438 false alerts/shift** (**5.6–14.6 h**). Host-hour grouping trims dev alerts 4.4× (444 to 100) yet benign only **34 to 32** (top 3 hosts: 53%; CIC benign 150 to 107). In causal multi-shift replay (47 unknown episodes), FIFO catches **0/47** (368/293 backlog, K=15/30); episode priority catches **15/47** (55.6% elig; reserved 12/47) at K=15, and at K=30 clears **0 backlog** catching **27/47** (100% elig; CIC **16/17** vs 0 FIFO; reserved median delay 426m). Policy winner shifts with prevalence (Table 7, though all 10 paired CIs cross zero): calibrated trees edge TriLens at 0.1%, TriLens leads at 0.15%, connection-only leads at 1%–16.2%, and raw trees breach 2.0%.

| Archived Policy (Dev Conditional Rates) | Dev FPR (<=2%?) | S1/1k @ 0.1% | S1/1k @ 1.0% (Min/Shift) | S1/1k @ 16.2% |
|----------------------------------|---------------|-------------|------------------------|-------------|
| **Full TriLens** | 1.40% (Within) | 22.9 | 80.4 (543 m) | 1,050 |
| Connection-only | 1.94% (Within) | 24.3 | 68.5 (678 m) | 814 |
| Calibrated HGB | 0.95% (Within) | 22.8 | 142.3 (402 m) | 2,157 |
| Raw HGB (exceeds cap) | 6.26% (**Exceeds**) | 67.0 | 106.1 (1,708 m) | 766 |

*Table 7: Clinic prevalence & staffing sensitivity holding conditional rates fixed from `report_test` (`12,000` active windows/shift, `2` min/review before grouping; `Min/Shift` at 1.0% counts benign + attack reviews [543 m ≈ 9.1 h] vs. prose benign-only `5.6–14.6 h/day`, far above Mariam's 60-min / `K=30` shift budget; Staffing ceiling (`12,000` win/shift, `K=30`): `<=0.163%` benign FPR at `0.1%` prev., `0.285%` true-referral saturation; `10/10` host-clustered prevalence CIs cross zero; `outputs/eval/clinic_prevalence_sensitivity.csv`, `outputs/eval/workbook_experiments.json`).*

Confirm dispositions separate benign (0), unresolved abstentions (excluded), and confirmed malicious (1, indexed) for bounded frozen-embedding updates (loss 0.693 to 0.255 within 10k; 3-fold CV 0.284; fail-closed insufficient-evidence gate, paired flips, 95% upper bound 2.35%). Our five-volunteer blinded crossover (20 live-verified cases) tracks time, accuracy, and automation bias (Buçinca et al., 2021), but remains not run.

### 8.2 Deployment Recommendation, Harms, Privacy, and Open Work

**Recommendation:** Deploy runnable connection-only plus distance on lean clinics, or full TriLens when string beacons matter; never deploy uncalibrated trees solo.

Missed ransomware risks downtime; false malicious labels risk isolating vital hosts. TriLens forbids blocking, escalates unfamiliar traffic, separates probability, screen provenance, urgency, and rules, and guides on corrupt logs. Stable sensor/capture namespaces, end-to-end IP pseudonymization (preserving feedback joins across logs/UI), and bounded retention protect privacy; commercial use requires replacing non-commercial Tranco and TON_IoT. Open work: Mac run, volunteer study, external blind test, sparse-label audit, site-local distance adaptation.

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
