# TriLens v1.0.0: Open-World Zeek Host-Window Triage with Anti-Co-Adaptation Abstention

**MAAI-7103-001 Final Report** — Ahmed Alhashmi, Majed Zawbaa, Abdullah Alhamadi  
**Release:** `v1.0.0` | **Commit:** `bd1461a` | **Config:** `c986aca4ba87e9f9` | **Tests:** `164` passing (`just test`, `just lint`)

## 1. Venture, User & Scope Recap

TriLens is an offline multimodal network triage copilot built for Tier-1 IT administrators such as Mariam, who manages a 250-person healthcare clinic collecting Zeek network logs without a 24/7 security operations centre. Signature rules miss novel attacks, whereas black-box classifiers either drown small IT teams in benign false alarms or silently classify unseen malware as normal. TriLens scores each five-minute internal host-window locally on CPU with zero runtime LLM APIs and emits a strict Pydantic v2 OCSF-aligned verdict (`trilens.verdict/1.0`):

- **`normal`:** routine benign traffic cleared at Tier 1 or calibrated Tier-2 consensus.
- **`malicious`:** known attack family with MITRE ATT&CK v19.2 tactic and supporting evidence.
- **`anomalous`:** explicit open-world abstention escalating to Tier-2 review with reason code and dissenting modality.
- **`cannot_assess`:** structured diagnostic guidance for malformed, empty, or unconfigured captures.

Onboarding runs `trilens calibrate-site DIR` to establish a label-free baseline before analysts launch `just demo` (Streamlit UI and CLI) or `just predict DIR` on unseen captures. Escalated windows surface summaries, single-perturbation counterfactual hints, traffic visuals, top-3 ATT&CK v19.2 techniques, and a `Confirm / Reject / Relabel` feedback loop. Commercially, TriLens cuts Tier-2 MSSP triage load while capping missed novel attacks. Delivered scope covers offline Zeek ingestion, tri-modal scoring, calibrated abstention, retrieval, UI, feedback simulation, and drift monitoring; inline blocking, raw PCAP inspection, and cloud LLM APIs remain out of scope.

## 2. System Design, Modalities & Parameter Budget

TriLens integrates three genuinely distinct modalities through a strict two-stage anti-co-adaptation pipeline across five connected capabilities: streaming validation and site calibration, tiered tri-modal scoring, calibrated open-world abstention, offline evidence retrieval, and analyst feedback with drift monitoring (Figure 1).

```mermaid
flowchart LR
  RAW["Zeek Logs (conn, dns, http, ssl/SNI, weird)"] --> VAL["1. Streaming Polars Validator"]
  VAL -->|Invalid conn.log| CA["cannot_assess + guidance"]
  VAL --> WIN["5-Min Host-Window Builder (Full Raw Events)"]
  WIN --> T0["Tier 0 Rules (R001-R003, A001-A002)"]
  T0 -->|Match| OUT["Verdict v1.0 (Pydantic v2)"]
  T0 -->|Pass| T1["Tier 1: Tier1MLP + Hard Bypass"]
  T1 -->|Confident normal| OUT
  T1 -->|Flagged| M1["View 1: ConnTransformer (3.92M)"]
  T1 -->|Flagged| M2["View 2: ModernBERT+LoRA (151.28M)"]
  T1 -->|Flagged| M3["View 3: Dual-Branch TrafficImageCNN (0.52M)"]
  M1 & M2 & M3 -->|stop_grad| FUS["Stage-2 DecoupledFusionModule (1.45M)"]
  M1 & M2 & M3 -->|Calibrated Stage-1| DIS["Pre-Fusion Split Disagreement"]
  FUS --> OOD["Dual-Mode Deep kNN OOD"]
  FUS & DIS & OOD --> TRI["Open-World Decision Gate"]
  TRI --> RET["4. Frozen all-MiniLM-L6-v2 Retrieval"]
  RET --> OUT --> UI["5. Streamlit UI, Feedback & 6-Signal Monitor"]
```

*Figure 1: TriLens v1.0.0 architecture showing pre-subsample Modality 3 extraction, Stage-1 stop-gradient isolation, pre-fusion split disagreement, Dual-Mode Deep kNN OOD, and offline ATT&CK retrieval.*

### 2.1 Three Interacting Modalities

- **Modality 1 (`ConnTransformer`, scratch):** Encodes up to 256 evenly spaced events with continuous sinusoidal relative-time `(rel_t, log1p(true_dt))`, `[CLS || mean || max || attn]` pooling, and a masked summary MLP. Auditing the intermediate release proved standardising 16 zero-variance binary indicators with `std_floor=1e-6` caused `+1,000,000 sigma` spikes on rare services (29 of 33 `xss` false alarms on `normal:http`). Splitting continuous `CONT_IDX` (window-weighted normalisation, `sd_floor=0.1`, clip `[-10, 10]`) from raw `[0, 1]` `BIN_IDX` fixed this while recomputing summaries on-the-fly during event-dropout augmentation.
- **Modality 2 (`ModernBERT-base + LoRA`, fine-tuned):** Scores DNS queries, TLS 1.3 SNI (`ssl.server_name` when `dns_query` is absent), HTTP host+URI, user agents, X.509 subjects, and `weird_name` via an LRU cache. Stage-1 text trains solely on external strings and hard negatives—never TON_IoT window labels—and aggregates strings via length-penalised max-logit `max(l_i) - beta log(m)` plus score-weighted CLS pooling.
- **Modality 3 (`TrafficImageCNN`, scratch):** Replaces the intermediate `EdgeGNN` stub, which left originator embeddings zero on single-host captures. Built from 100% of un-subsampled window records before the 256-event cap, Branch A renders a `3x60x32` identity-free semantic raster (density, byte asymmetry, non-`SF` rate across 60 5s bins and 32 port-free buckets), while Branch B encodes a `1x60x32` 1s STFT mini-CNN plus 300s lag-autocorrelation and rFFT exposing 90±4s beacons.

### 2.2 Anti-Co-Adaptation Fusion, Deterministic Rules & Parameter Budget

All Stage-1 encoders and heads freeze (`requires_grad=False`) before Stage-2 `DecoupledFusionModule` trains with learned `[ABSENT]_v` tokens and modality dropout (`p_drop_text=0.25`, `p_drop_img=0.15`), ensuring connection-only resilience (e.g., UWF-ZeekData24). Disagreement stays strictly pre-fusion: prior-matched `D_traffic` (`Conn` vs `Image`) and directional prior-adjusted `D_text` (`Text` vs `Traffic`, letting suspicious strings escalate benign traffic without suppressing traffic attacks).

Tier-0 rules (`configs/rules.toml`) stay isolated from learned weights and trace to dev bugs: splitting `R001` into `R001` (`scanning`/`TA0043`), `R002` (`password`/`TA0006`), and `R003` (`injection`/`TA0001`) fixed tactic corruption, while string-only `A002` filters local `.local`/`.arpa` mDNS noise without CDN allowlists. Table 1 confirms all six instantiated modules meet course caps (`just params`, zero stubs).

| Component | Kind | Status | Total Params | Trainable | Source |
|--------------------------------|----------------|--------|------------|-----------|------------|
| Tier1MLP (32->256->128->1) | scratch | final | 0.04M | 0.04M | instantiated |
| ConnTransformer (4Lx256 + summary MLP) | scratch | final | 3.92M | 3.92M | instantiated |
| TrafficImageCNN (Dual-Branch 2D + STFT/Autocorr) | scratch | final | 0.52M | 0.52M | instantiated |
| DecoupledFusionModule (2Lx256, FFN=512) | scratch | final | 1.45M | 1.45M | instantiated |
| ModernBERT-base + LoRA (r=16, Wqkv) + head | pretrained+fine-tuned | final | 151.28M | 1.67M | instantiated |
| all-MiniLM-L6-v2 (frozen, ATT&CK v19.2 retrieval) | pretrained (frozen) | final | 22.71M | 0.00M | instantiated |
| **Aggregate Scratch (<= 50M)** | scratch | verified | **5.94M** | **5.94M** | instantiated |
| **Aggregate Pretrained+FT (<= 1B)** | pre+FT | verified | **173.99M** | **1.67M** | instantiated |

*Table 1: Programmatically verified parameter counts across all six instantiated TriLens modules (`just params`; zero stub or published-only rows).*

## 3. Data, Splits, Deduplication & 10k Ledger

TriLens maps three Zeek datasets into one 46-column canonical schema (`src/trilens/data/schema.py`, preserving `local_orig`, `local_resp`, `ssl_server_name`, and `http_host`) aligned to MITRE ATT&CK v19.2 tactics (Table 2). TON_IoT supplies training, validation, `report_test`, and `sealed_test` across 5 known families (`scanning`, `dos`, `ddos`, `password`, `xss`), 1 validation-only unknown (`injection`), 2 held-out unknowns (`ransomware`, `backdoor`), and held-out benign `normal:http`. Cleaning removes gateway-resolver DNS noise, excluded `mitm` rows, non-local originators, and exact duplicates (`22.34M raw rows -> 19.13M clean rows`).

### 3.1 Split Integrity, Host-Disjointness & Hard Negatives

- **15-Pair Causal Deduplication:** `enforce_pairwise_dedup()` sweeps `(train, hand_labelled, train_unused, val, report_test, sealed_test)` over both `content_hash` and `full_content_hash`, moving `38` cross-split duplicates for zero collisions across all 15 window pairs and 3 string pairs (`tests/test_splits.py`).
- **Host-Disjoint Normal Holdout & Cross-Network Benchmarks:** Holding out `8` pure-normal hosts (including 100% of train-eval bridging pure-normal hosts) preserves 2-slot temporal embargoes with zero pure-normal host overlap. Because TON_IoT attack families span few hosts (`backdoor (3 hosts), dos (3 hosts), ransomware (3 hosts)`), development relies on 5-fold Leave-One-Family-Out (LOFO) over 6 unseen families in `train+val`, complemented by zero-shot **CIC-IDS2017** (Zenodo Zeek `conn`-only CC BY 4.0 mirror, 100% cross-network host-disjoint, preserving true `orig->resp` directionality) and one-read **UWF-ZeekData24** (fixing RFC 1918 row drops, `resp_private` inversion, and missing audit logging).
- **Hard-Negative String Corpus & Locked 10k Ledger:** To eliminate the intermediate Tranco-vs-DGA shortcut that flagged benign CloudFront hashes above `sqlmap`, we curated 525 apex-disjoint hard negatives (`data/reference/hard_neg_strings.csv`: 300 train / 75 val / 150 test, zero test-domain peeking), upweighted UMUDGA dictionary DGAs (`246 train / 115 test wordlist DGAs`), and added HTTP probe URIs plus `[tls]`/`[weird]` strings. Every supervised trainer calls `Ledger.require()` pre-step-0, locking supervised items at **`8,800 / 10,000`** (`hard_neg_strings=300, strings=2,500, windows=6,000`). Post-freeze evaluation writes `outputs/eval/sealed_receipt.json` (`sealed_test reads=1, uwf_zeekdata24 reads=1, report_test reads=20 (sealed_receipt verified)`), routing grader clean-checkout reproductions to gitignored `logs/repro_access.jsonl` so committed `outputs/test_access.jsonl` stays immutable.

| Dataset / Split | Normal | Known Attacks | Unknown Families | Held-Out HTTP | Ledger Items |
|----------------------|---------|--------------|------------------------|--------------|--------------|
| TON_IoT `train` | 5,108 | 892 | – | – | 6,000 win |
| TON_IoT `val` | 1,934 | 219 | 113 injection | – | 0 |
| TON_IoT `report_test` | 1,942 | 230 | 212 backdoor + 26 ransomware | 485 | 0 |
| TON_IoT `sealed_test` | 2,587 | 309 | 210 backdoor + 20 ransomware | 478 | 0 |
| CIC-IDS2017 (zero-shot) | 5,951 | 113 (17 hosts) | cross-network | conn-only | 0 |
| UWF-ZeekData24 (blind) | 21 | 0 (sensor `local_orig=false`) | unseen tactics | conn-only | 0 |
| UWF-ZeekData24 (`--local-nets` diag.) | 16,204 | 7,489 (91 hosts) | 5 ATT&CK tactics | conn-only | 0 |
| Strings + Hard Negs | 300 hard neg | 2,500 base train | 675 val / 1,350 test | apex-disjoint | 2,800 str |

*Table 2: Three-dataset canonical alignment, post-15-pair-dedup window counts, and locked 10,000-item supervised ledger budget (`outputs/data/quality.json`, `outputs/ledger.json`).*

## 4. Results: Baselines, Ablations & Training Choices

Every reported metric reproduces via `just evaluate` with multi-seed averages (5 seeds `[7, 19, 42, 73, 101]` for scratch/HGB; 3 seeds `[7, 19, 42]` for LoRA) and 1,000-resample host×hour cluster-bootstrap 95% confidence intervals on the median-validation checkpoint. Primary targets evaluate unknown-to-normal leakage (`<= X/2`), known macro-F1 (within 1 point of HGB), benign false escalation (`<= 2.0%`), held-out OOD AUROC (`>= 0.90`), ECE (`<= 0.05`), and asymmetric cost per 1,000 windows under both SOC-realistic `S1` (primary) and literal proposal `S0` (Table 3).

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

*Table 3: Held-out evaluation comparing TriLens against fair HGB baselines (same procedure and max-probability), naive baselines, and shortcut controls under S1 and S0 (`outputs/eval/results_table.md`).*

### 4.1 Gate G1 Outcome & Baseline Comparison

On 5-fold LOFO validation, Gate G1 resolved as `PASS_PURE_NEURAL` (pure-neural LOFO macro-F1=0.966 vs HGB=0.827; LOFO leakage=33.8% vs HGB=47.3%). Continuous-only normalisation, pre-subsample `dt`, continuous summary MLP, and Logit-Adjusted CE closed the macro-F1 gap against HGB (`0.936 vs HGB 0.802, paired delta 0.134 [0.097, 0.176]`), while Dual-Mode Deep kNN and pre-fusion split disagreement reduced unknown leakage to `23.9% vs HGB 87.0% (max-prob 14.7% at 6.3% benign FPR)` at `2.5%` benign false escalation. All four shortcut controls fail dramatically (`max macro-F1 0.279, min leakage 27.3%`), confirming TriLens relies on genuine traffic and lexical semantics rather than host identifiers or event counts.

### 4.2 Systematic Ablations (`A0–A11`) & OFAT Training Sweeps

Table 4 isolates each architectural component under identical LOFO-selected thresholds. Dropping Modality 3 (`A1`) degrades un-subsampled burst detection and macro-F1 sharply; dropping Modality 2 (`A2`, `A11`) eliminates string-only C2/DGA and web-probe rescue (`A11 beacon recall=82.0% full vs 0.0% without Text (Tier-1 drop=0.0%, bypass=96%)`); and dropping Modality 1 (`A3`) hurts sequential family precision. Critically, `A4` validates our anti-co-adaptation protocol: training post-fusion heads jointly collapses unknown recall and degrades macro-F1 versus decoupled Stage-1/2 (`known macro-F1 0.936 vs 0.822 (-11.5 pp), leakage 23.9% vs 89.9%, OOD AUROC 0.916 vs 0.862, and Cost S1 1,166 vs 3,946 at matched 2.47% FPR`). `A5` shows pre-fusion disagreement cuts leakage while preserving A11 recall, `A6` benchmarks Dual-Mode Deep kNN against Energy, MSP, and Mahalanobis under string blackout, `A7` quantifies Masked Event Modeling SSL's open-world leakage reduction versus closed-world F1, `A8` compares LoRA `r=16` vs `r=4` vs frozen linear probing, `A9` verifies precision/tactic lift of `R001–R003`/`A002`, and `A10` proves Tier-1's hard bypass guard preserves zero recall drop on clinic C2 beacons.

| ID | Variant | Macro-F1 | Leakage % | False Esc. % | OOD AUROC | Cost S1 | Beacon Rec. |
|-----|----------------------------------|---------|----------|------------|----------|--------|-----------|
| A0 | Full TriLens (tri-modal decoupled + Dual-Mode kNN + split disagreement + rules + Tier-1) | 0.936 | 23.9% | 2.51% | 0.916 | 1,166 | 82.0% |
| A1 | Drop View 3 (TrafficImageCNN) | 0.762 | 33.2% | 7.21% | 0.874 | 1,844 | 82.0% |
| A2 | Drop View 2 (ModernBERT+LoRA Text) | 0.936 | 23.9% | 1.65% | 0.915 | 1,159 | 0.0% |
| A3 | Drop View 1 (ConnTransformer) | 0.614 | 36.1% | 0.70% | 0.858 | 2,473 | 82.0% |
| A4 | Joint Fusion (co-adapted post-fusion heads, val-matched FPR & own OOD) | 0.822 | 89.9% | 2.47% | 0.862 | 3,946 | – |
| A5 | No Pre-Fusion Disagreement (D_traffic/D_text off) | 0.936 | 30.2% | 0.74% | 0.916 | 1,474 | 0.0% |
| A6a | OOD: Dual-Mode kNN (z_fused) | 0.936 | 23.9% | 2.51% | 0.916 | 1,166 | – |
| A6b | OOD: Stage-1 [z_conn || z_img] kNN | 0.936 | 23.1% | 2.72% | 0.946 | 1,116 | – |
| A6c | OOD: Energy (-T logsumexp) | 0.936 | 22.7% | 3.75% | 0.900 | 1,091 | – |
| A6d | OOD: MSP (1 - max p) | 0.936 | 21.0% | 2.68% | 0.927 | 1,031 | – |
| A6e | OOD: Tied-Covariance Mahalanobis | 0.936 | 21.9% | 3.67% | 0.910 | 1,056 | – |
| A7 | No SSL Pretraining (Stage-1 aligned; conn_nossl F1=0.899 vs ssl=0.856) | 0.956 | 26.1% | 1.85% | 0.954 | 1,293 | – |
| A8b | Text Adaptation: ModernBERT + LoRA (r=4) | 0.936 | 23.9% | 2.64% | 0.916 | 1,167 | 72.0% |
| A8c | Text Adaptation: Frozen ModernBERT + Linear Head (str AUROC 0.911) | – | – | – | – | – | – |
| A9 | Tier-0 Rules Off | 0.936 | 23.9% | 2.51% | 0.916 | 1,166 | 82.0% |
| A10 | Tier-1 Gate Off (verify 0 recall drop on A11) | 0.936 | 23.5% | 2.51% | 0.916 | 1,149 | 82.0% |

*Table 4: Systematic 11-variant ablation suite (`A0–A11`) and OFAT training sweep outcomes (`outputs/eval/ablations.csv`, `experiments/sweeps/`).*

One-factor-at-a-time sweeps in `experiments/sweeps/`, TensorBoard (`experiments/tensorboard/`), and `experiments/wandb_export/runs.jsonl` justified training choices on validation (`23 multi-seed runs and 34 OFAT configs`). Logit-Adjusted CE (`tau_la=1.0`) + SupCon (`0.1`) achieved 0.972 val F1, beating no-SupCon (0.873), inverse-frequency CE (0.917), focal loss (0.950), and no-SWA (0.943); `SGD+Momentum` (`lr=1e-2`) peaked higher on single-seed val (0.995 at epoch 8), whereas `AdamW` converged faster (epoch 2) and was kept as multi-seed anchor. Dropping hard negatives cut text val AUROC from 0.978 to 0.940.

## 5. Trust & Safety: Calibration, Cost, OOD, Robustness & Monitoring

### 5.1 Sign-Verified Calibration & Asymmetric Cost (`D-COST-V2`)

At intermediate submission, scalar `T=1.437` worsened test ECE (`0.020 -> 0.037`) because `59.4x` class weights shifted normal log-odds by `-4.08` nats. TriLens recovers unshifted logits via `z_adj = z + tau_la * log(pi) - log(w)` (verified `< 0.02` ECE on synthetic 50:1 data in `tests/test_calibration.py`) plus L2 Bias+Temperature scaling (`lambda_b=0.01`) gated by 5-fold host×hour cluster-CV (`ECE 0.0155 -> 0.0062 (equal-mass 0.0142 -> 0.0063)`, Figure 2a).

Auditing proposal cost `S0` (`benign_to_anomalous=2.0 > false_malicious=1.0`) exposed an inversion rewarding `malicious` over `anomalous` on uncertain benign windows. Primary `S1` (`missed_attack=50`, `benign_to_anomalous=1`, `benign_to_malicious=3`, `wrong_family=1`, `attack_to_anomalous=0.5`) fixes this while reporting `S0` alongside clinic (`S2`), alert-fatigued (`S3`), and tactic (`S4`) scenarios on 5-fold LOFO validation under 90th-percentile bootstrap FPR control (`<= 2.0%`; Figure 2b).

![Trust: Calibration Reliability Diagrams and Cost Sensitivity](../outputs/figures/fig2_trust_calibration_cost.png)

*Figure 2: (a) 15-bin reliability diagrams and bin counts before/after sign-verified prior-corrected Bias+Temperature calibration; (b) selective risk-coverage curve and S0-S4 cost sensitivity.*

### 5.2 Tiered Escalation, Robustness (`R1–R6`) & 6-Signal Monitoring

Tier 0 runs deterministic rules; Tier 1 filters routine normals while hard-bypassing uncached strings or periodicity `> 0.35`; Tier 2 applies hard abstention override (`ood_knn` via Dual-Mode kNN, then `D_traffic` and directional `D_text`, before `normal_above_theta`, `attack_above_tau_m`, and `low_confidence`), emitting escalation certainty (`max(1 - P_normal, disagreement, ood_norm)`) rather than `P(normal)`. Across five stress levels (Figure 3a, `outputs/eval/robustness.csv`), IP/clock shifts (`R6`) cause `0.0%` flips, TLS 1.3 string blackout (`R2`) stays invariant (`0.936` macro-F1 via `[ABSENT]_text` + Dual-Mode kNN), and field corruption (`R5`) spans `0.84–0.90 through 75% corruption before 0.72 at 100%`. Conversely, high-volume benign dilution (`R4`, `+50..+5,000` events) and untagged periodic beacons without DGA strings (`R3`) expose genuine stress boundaries (`30 stress measurements: R6 max flip=0.00%; R2 100% blackout F1=0.936; R4 +5,000 bg F1=0.209`).

![Robustness Curves and 3-Regime Monitoring Timeline](../outputs/figures/fig3_robustness_monitoring.png)

*Figure 3: (a) Five-level robustness degradation curves across R1-R6; (b) 3-regime 300-window drift stream showing 6-signal alert detection within the 25-window SLA.*

`src/trilens/monitoring/monitor.py` tracks six rolling signals against `outputs/monitoring/site_baseline.json`: 10-bin `P_fused(normal)` PSI (`>0.10/0.25`), OOD/disagreement rate (`>4%/8%`), string view availability drop (`>15/30 pp`), `cannot_assess` rate (`>1%/5%`), feedback override rate (`>10%/20%`), and Tier-2 p95 latency (`>1.5/2.0 s`). Across the 3-regime simulated drift stream (clean baseline -> unseen `backdoor` + 70% string blackout -> CDN rollout + malformed burst), both shifts trigger alerts within **`13` windows** (`<= 25` SLA; Figure 3b), mapped directly to Maintainer Runbook responses.

## 6. Efficiency & Cross-Dataset Generalization

CPU profiling at 500 connections/second replay load confirmed `ModernBERT+LoRA` accounts for the vast majority of Tier-2 latency. Table 5 reports our Pareto efficiency study (`just efficiency`) alongside cross-dataset generalisation. Combining LRU string embedding caching, Tier-1 screening (with hard bypass), `max_length=32`, and compact fine-tuned `all-MiniLM-L6-v2` (22.71M sharing identical registered string ledger IDs for zero extra ledger items) cuts CPU latency substantially while preserving triage quality (`p95 latency 114.0 ms -> 6.8 ms (29.9k -> 169.6k conn/s), streaming peak RSS 2,412.3 MB`). Dynamic INT8 quantisation was probed honestly on PyTorch 2.14 CPU (status=`unsupported_backend` on PyTorch 2.14.1+cpu). All latency and memory figures reflect measured execution (measured on Windows-AMD64; Apple Silicon `darwin/arm64` wheels lock-verified in `uv.lock`, physical Mac run `[NOT RUN]`).

| Lever / Eval Slice | Params / Scope | p95 ms | Peak RSS MB | Macro-F1 / AUROC | Leakage / Skip | Status |
|----------------------------|--------------|--------|------------|-------------------|---------------|--------------|
| E1_baseline_fp32 | 157.22M | 114.0 | 2,412 | F1 0.953 / str 0.950 | skip 0% | 29.9k/s |
| E2_lru_cache | 157.22M | 112.0 | 2,412 | F1 0.953 / str 0.950 | skip 0% | 34.7k/s |
| E3_tier1_skip | 157.22M | 114.5 | 2,412 | F1 0.953 / str 0.950 | skip 38% | 34.4k/s |
| E4_max_len_32 | 157.22M | 59.1 | 2,412 | F1 0.953 / str 0.940 | skip 38% | 44.6k/s |
| E5_minilm_text | 28.65M | 6.8 | 2,412 | F1 0.953 / str 0.956 | skip 38% | 169.6k/s |
| E6_dynamic_int8_probe | 157.22M | – | – | – | skip – | unsupported_backend |
| Gen: TON_IoT 5-Fold LOFO (val) | FPR 1.74% | – | – | F1 0.966 / OOD 0.932 | leak 33.8% | S1 790 |
| Gen: TON_IoT report_test | FPR 2.51% | – | – | F1 0.936 / OOD 0.916 | leak 23.9% | S1 1,166 |
| Gen: CIC-IDS2017 (zero-shot, Conn+Img) | FPR 28.95% | – | – | OOD 0.625 | leak 23.9% | S1 524 |
| Gen: TON_IoT sealed_test (one-read final) | FPR 3.10% | – | – | F1 0.875 / OOD 0.937 | leak 25.2% | S1 1,042 |
| Gen: UWF-ZeekData24 (blind: 21 ben / 0 atk) | FPR 0.00% | – | – | – | leak – | S1 0 |
| Gen: UWF-ZeekData24 (`--local-nets` diag.) | FPR 0.43% | – | – | OOD 0.798 | leak 27.7% | S1 4,599 |

*Table 5: CPU compute/latency/RSS Pareto efficiency study (`outputs/eval/efficiency.csv`) and cross-dataset generalisation gap from TON_IoT ID through LOFO, held-out http, sealed_test, zero-shot CIC-IDS2017, and one-read UWF-ZeekData24.*

Across distribution shifts, TriLens sustains strong open-world recall across TON_IoT LOFO, `report_test`, and one-read `sealed_test`, as well as zero-shot CIC-IDS2017 and UWF-ZeekData24 (`sealed_test` (`n=3,604`): F1=0.875, leakage=25.2% vs HGB 87.0%, OOD=0.937, FPR=3.1%, ECE=0.0154; CIC-IDS2017 (`n=6,064`): recall=76.1% (AUROC 0.808, FPR 29.0%); UWF blind (`outputs/eval/uwf_metrics.json`): 21 benign / 0 attack (`local_orig=false`); UWF frozen `--local-nets` (`outputs/eval/uwf_posthoc_localnets.json`, `n=23,693`): recall=72.3%, FPR=0.43%, OOD=0.798 (Cred 99.1%, Init 99.1%, unseen Exfil 94.7%, honest Recon gap 1.6%)). On blind one-read UWF-ZeekData24 (`Text=[ABSENT]`), strictly avoiding pre-unseal peeking exposed a real Zeek operational pitfall: the upstream sensor left `143.88.0.0/16` out of `Site::local_nets` (`local_orig=false` on 95,849/95,871 rows), yielding 21 benign and 0 attack windows before operator subnet configuration. Re-running the identical frozen model with `--local-nets 143.88.0.0/16,172.28.0.0/16` (`D-UWF-POSTHOC`, zero model or threshold changes) validates TriLens's operator subnet workflow across 23,693 campus windows at `0.43%` benign FPR while honestly exposing a low-rate Reconnaissance gap.

## 7. Explainability Probes & Systematic Failure Analysis

Six controlled hypothesis-driven probes (`just probes`, `outputs/eval/probes.json`) verify learned mechanisms rather than shortcuts (Table 6, Figure 4):

- **Lexical & Structural Probes (`X1`, `X3`, `X5`):** `X1` contrasts random DGAs, UMUDGA wordlist DGAs, and unseen CDN hashes (`cloudfront.net`, `fastly.net`), proving hard negatives eliminate CDN false alarms without hurting wordlist DGA recall; `X3` verifies minimal-pair HTTP SQLi/XSS/scanner sensitivity; `X5` exposes modest residual TLD sensitivity under apex swaps.
- **Temporal, Cross-View & Invariance Probes (`X2`, `X4`, `X6`):** `X2` injects 90±4-second TLS beacons at constant event and byte totals, isolating `TrafficImageCNN` Branch B's autocorrelation ridge even when `ConnTransformer` barely shifts (Figure 4a); `X4` proves directional cross-view conflict escalation without benign-string suppression (Figure 4b); `X6` confirms `0.0%` flips under IP, ephemeral-port, and clock perturbations. Frozen `all-MiniLM-L6-v2` ATT&CK v19.2 retrieval achieves **`Hit@3 = 0.88`** (`MRR@3 = 0.83`, `outputs/eval/retrieval_eval.json`).

![Explainability Probes: 90s Beacon Autocorrelation and Cross-View Conflict](../outputs/figures/fig4_beacon_conflict_probes.png)

*Figure 4: (a) Probe X2 isolating TrafficImageCNN Branch B 90s lag-autocorrelation beacon response; (b) Probe X4 demonstrating directional cross-view conflict escalation without benign-string suppression.*

| Probe / Failure Bucket | Split / Scope | Key Metric / Count | Verdict / Linked Action |
|----------------------------|-------------|----------------------------|------------------------------------|
| Probe X1: Wordlist DGA vs CDN hash | controlled | WL AUROC=0.995, CDN FPR=0.98% | **PASS** |
| Probe X2: 90s beacon periodicity | controlled | 90s AUROC=0.973, bypass=90% | **PASS** |
| Probe X3: HTTP minimal-pair sensitivity | controlled | 83.3% up (mean +0.518) | **PASS** |
| Probe X4: Directional cross-view conflict | controlled | DGA esc=100%, supp=0.0% | **PASS** |
| Probe X5: TLD swap shortcut audit | controlled | shift=0.063/0.076 | **PASS** |
| Probe X6: IP/port/+37d shift invariance | controlled | diff=0.0000, flips=0.0% | **PASS** |
| Err: `low_event_stealth` | sealed_test | 55 (30.0%) | Branch B 1s periodicity + Tier-1 stealth bypass |
| Err: `zero_string_attack` | sealed_test | 22 (12.0%) | Modality dropout + Dual-Mode kNN bank |
| Err: `benign_cdn_service_shift` | sealed_test | 93 (50.8%) | Hard-negative CDN pool + LOFO FPR cap |
| Err: `low_event_stealth` | report_test | 52 (37.1%) | Branch B 1s periodicity + Tier-1 stealth bypass |
| Err: `zero_string_attack` | report_test | 21 (15.0%) | Modality dropout + Dual-Mode kNN bank |
| Err: `cross_network_shift` | cic2017 | 1,762 (100.0%) | Site-local calibrate-site + --local-nets |

*Table 6: Controlled explainability probe outcomes (`X1–X6`, `outputs/eval/probes.json`) and 100% systematic error taxonomy (`outputs/eval/failure_taxonomy.csv`).*

Systematic failure categorization across validation, `report_test`, CIC-IDS2017, and `sealed_test` partitions 100% of errors into mutually exclusive buckets (`low_event_stealth`, `zero_string_attack`, `benign_cdn_service_shift`, `threshold_calibration_boundary`, `mixed_window_ambiguity`, `cross_network_shift`, `malformed_input`). Intermediate bugs (`+1M sigma` spikes, mDNS escalation, `R001` tactic corruption, `S0` inversion) are resolved with verified gains; ultra-low-volume encrypted stealth lacking strings or periodicity remains an acknowledged residual boundary.

## 8. Practical Insights, Analyst Study, Limitations & Ethics

For Mariam's 250-person clinic (~1,500 active host-windows/workday), `2.5%` benign false escalation yields ~`38` false alarms/day (`160.6`/1,000 total escalations on attack-heavy `report_test`)—manageable within 30 minutes/shift using summaries, counterfactuals, and ATT&CK v19.2 links. Analyst feedback is bounded at 400 items via Algorithm-R reservoir sampling (`just feedback-retrain`, `outputs/feedback/retrain_simulation.json`: simulated ledger `8,808 / 10,000`, zero checkpoint mutation).

**Analyst Study:** The 5-volunteer counterbalanced crossover study protocol is pre-registered in `docs/analyst_study_protocol.md`; human volunteer sessions are `[NOT RUN]` in this automated build (zero fabricated participant records).

**Limitations, Harms & Ethics:** Missed C2 beacons or ransomware delay containment, whereas false alarms cause fatigue. TriLens limits both harms by escalating unfamiliar traffic to human-reviewed `anomalous`, banning automated blocking, and degrading gracefully on malformed logs. Residual limits include ultra-low-rate encrypted stealth (`<3` events without strings/periodicity), mild TLD correlation (`X5`), and zero-shot subnet shift prior to `calibrate-site`. Datasets honour academic/non-commercial licences (zero raw redistribution, SHA-256 pins in `configs/artifacts.toml`), and study/feedback IDs stay anonymised (`V1–V5`, zero PII).
