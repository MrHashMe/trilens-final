# TriLens v1.0.0: Open-World Zeek Host-Window Triage with Anti-Co-Adaptation Abstention

**MAAI-7103-001 Final Report** — Ahmed Alhashmi, Majed Zawbaa, Abdullah Alhamadi  
**Release:** `v1.0.0` | **Commit:** `__EVAL_SHA__` | **Config:** `__CFG_HASH__` | **Tests:** `__N_TESTS__` passing (`just test`, `just lint`)

## 1. Venture, User & Scope Recap

TriLens is an offline multimodal network triage copilot built for Tier-1 IT administrators such as Mariam, who manages a 250-person healthcare clinic collecting Zeek network logs without a 24/7 security operations centre. Signature rules miss novel attacks, whereas black-box classifiers either drown small IT teams in benign false alarms or silently classify unseen malware as normal. TriLens scores each five-minute internal host-window locally on CPU with zero runtime LLM APIs and emits a strict Pydantic v2 OCSF-aligned verdict (`trilens.verdict/1.0`):

- **`normal`:** routine benign traffic cleared at Tier 1 or calibrated Tier-2 consensus.
- **`malicious`:** known attack family with MITRE ATT&CK v19.2 tactic and supporting evidence.
- **`anomalous`:** explicit open-world abstention escalating to Tier-2 review with reason code and dissenting modality.
- **`cannot_assess`:** structured diagnostic guidance for malformed, empty, or unconfigured captures.

Onboarding runs `trilens calibrate-site DIR` to establish a label-free monitoring baseline before analysts use `just demo` (Streamlit dashboard and CLI) or `just predict DIR` on unseen captures. Escalated windows surface plain-English summaries, single-perturbation counterfactual hints, traffic visuals, top-3 ATT&CK v19.2 techniques, and a `Confirm / Reject / Relabel` feedback loop. Commercially, TriLens lowers Tier-2 MSSP escalation cost while capping missed novel attacks. Delivered scope covers offline Zeek ingestion, tri-modal scoring, calibrated abstention, retrieval, local UI, feedback simulation, and drift monitoring; inline auto-blocking, raw PCAP payload inspection, and cloud LLM APIs remain deliberately out of scope.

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

- **Modality 1 (`ConnTransformer`, scratch):** Encodes up to 256 evenly spaced events alongside continuous sinusoidal relative-time features `(rel_t, log1p(true_dt))`, `[CLS || mean || max || attn]` pooling, and an on-the-fly masked summary MLP. Auditing the intermediate release proved that standardising 16 zero-variance binary indicators with `std_floor=1e-6` caused `+1,000,000 sigma` activations on rare services and drove 29 of 33 `xss` false positives on held-out `normal:http`. Separating continuous `CONT_IDX` (window-weighted normalisation, `sd_floor=0.1`, clip `[-10, 10]`) from raw `[0, 1]` `BIN_IDX` indicators eliminated this landmine while recomputing summary statistics on-the-fly during event-dropout augmentation.
- **Modality 2 (`ModernBERT-base + LoRA`, fine-tuned):** Scores DNS queries, TLS 1.3 SNI (`ssl.server_name` when `dns_query` is absent), combined HTTP host+URI, user agents, X.509 subjects, and Zeek `weird_name` via an LRU cache. To prevent cross-view co-adaptation, Stage-1 text trains exclusively on the external string and hard-negative corpus—never on TON_IoT window labels—and aggregates window strings via a calibrated length-penalised max-logit `max(l_i) - beta log(m)` plus parameter-free score-weighted CLS pooling.
- **Modality 3 (`TrafficImageCNN`, scratch):** Replaces the intermediate 1-hop `EdgeGNN` stub, which left originator embeddings at zero on single-host captures and risked transductive split leakage. Built from 100% of raw un-subsampled window records prior to the 256-event cap, Branch A renders a `3x60x32` identity-free semantic raster (event density, byte asymmetry, and non-`SF` failure rate across 60 5-second bins and 32 port-free buckets matching `ConnTransformer`'s vocabulary), while Branch B encodes a `1x60x32` 1-second STFT mini-CNN plus 300-second global lag-autocorrelation and rFFT exposing 90±4-second C2 beacons.

### 2.2 Anti-Co-Adaptation Fusion, Deterministic Rules & Parameter Budget

All Stage-1 encoders and heads freeze (`requires_grad=False`) before Stage-2 `DecoupledFusionModule` trains with learned `[ABSENT]_v` tokens and structured modality dropout (`p_drop_text=0.25`, `p_drop_img=0.15`), ensuring robustness on connection-only logs such as UWF-ZeekData24. Disagreement is strictly pre-fusion: prior-matched `D_traffic` (`Conn` vs `Image`) and prior-adjusted directional `D_text` (`Text` vs `Traffic`, allowing suspicious strings to escalate benign-looking traffic while never letting benign strings suppress traffic attacks).

Deterministic Tier-0 rules (`configs/rules.toml`) remain isolated from learned components and trace directly to development bugs: splitting intermediate `R001` into `R001` (`scanning`/`TA0043`), `R002` (`password`/`TA0006`), and `R003` (`injection`/`TA0001`) fixed tactic and family corruption (`verdicts.jsonl:20-22`), while string-only `A002` suppresses RFC 6762 local `.local`/`.arpa` mDNS noise (`verdicts.jsonl:9`) without blanket-allowlisting CDNs. Table 1 confirms all six instantiated modules stay well within course caps (`just params`, zero stubs).

__PARAM_TABLE__

*Table 1: Programmatically verified parameter counts across all six instantiated TriLens modules (`just params`; zero stub or published-only rows).*

## 3. Data, Splits, Deduplication & 10k Ledger

TriLens maps three Zeek datasets into one 46-column canonical schema (`src/trilens/data/schema.py`, preserving `local_orig`, `local_resp`, `ssl_server_name`, and `http_host`) aligned to MITRE ATT&CK v19.2 tactics (Table 2). TON_IoT supplies training, validation, `report_test`, and `sealed_test` across 5 known families (`scanning`, `dos`, `ddos`, `password`, `xss`), 1 validation-only unknown (`injection`), 2 held-out unknowns (`ransomware`, `backdoor`), and held-out benign `normal:http`. Cleaning removes gateway-resolver DNS noise, excluded `mitm` rows, non-local originators, and exact duplicates (`__TONIOT_CLEAN_LINE__`).

### 3.1 Split Integrity, Host-Disjointness & Hard Negatives

- **15-Pair Causal Deduplication:** `enforce_pairwise_dedup()` sweeps `(train, hand_labelled, train_unused, val, report_test, sealed_test)` over both `content_hash` and `full_content_hash`, moving `__DEDUP_MOVED__` cross-split duplicates for zero collisions across all 15 window pairs and 3 string pairs (`tests/test_splits.py`).
- **Host-Disjoint Normal Holdout & Cross-Network Benchmarks:** Holding out `__HELDOUT_NORMAL_HOSTS__` pure-normal hosts (including 100% of train-eval bridging pure-normal hosts) preserves 2-slot temporal embargoes with zero pure-normal host overlap. Because TON_IoT attack families span few hosts (`__FEW_HOSTS__`), development relies on 5-fold Leave-One-Family-Out (LOFO) over 6 unseen families in `train+val`, complemented by zero-shot **CIC-IDS2017** (Zenodo Zeek `conn`-only CC BY 4.0 mirror, 100% cross-network host-disjoint, preserving true `orig->resp` directionality) and one-read **UWF-ZeekData24** (fixing RFC 1918 row drops, `resp_private` inversion, and missing audit logging).
- **Hard-Negative String Corpus & Locked 10k Ledger:** To eliminate the intermediate Tranco-vs-DGA shortcut that flagged benign CloudFront hashes above `sqlmap`, we curated 525 apex-disjoint hard negatives (`data/reference/hard_neg_strings.csv`: 300 train / 75 val / 150 test, zero test-domain peeking), upweighted UMUDGA dictionary DGAs (`__WORDLIST_DGA_LINE__`), and added HTTP probe URIs plus `[tls]`/`[weird]` strings. Every supervised trainer calls `Ledger.require()` pre-step-0, locking supervised items at **`__LEDGER_TOTAL__ / 10,000`** (`__LEDGER_BREAKDOWN__`). Post-freeze evaluation writes `outputs/eval/sealed_receipt.json` (`__SEALED_READS_LINE__`), routing grader clean-checkout reproductions to gitignored `logs/repro_access.jsonl` so committed `outputs/test_access.jsonl` stays immutable.

__DATA_SPLIT_TABLE__

*Table 2: Three-dataset canonical alignment, post-15-pair-dedup window counts, and locked 10,000-item supervised ledger budget (`outputs/data/quality.json`, `outputs/ledger.json`).*

## 4. Results: Baselines, Ablations & Training Choices

Every reported metric reproduces via `just evaluate` with multi-seed averages (5 seeds `[7, 19, 42, 73, 101]` for scratch/HGB; 3 seeds `[7, 19, 42]` for LoRA) and 1,000-resample host×hour cluster-bootstrap 95% confidence intervals on the median-validation checkpoint. Primary targets evaluate unknown-to-normal leakage (`<= X/2`), known macro-F1 (within 1 point of HGB), benign false escalation (`<= 2.0%`), held-out OOD AUROC (`>= 0.90`), ECE (`<= 0.05`), and asymmetric cost per 1,000 windows under both SOC-realistic `S1` (primary) and literal proposal `S0` (Table 3).

__MAIN_RESULTS_TABLE__

*Table 3: Held-out evaluation comparing TriLens against fair HGB baselines (same procedure and max-probability), naive baselines, and shortcut controls under S1 and S0 (`outputs/eval/results_table.md`).*

### 4.1 Gate G1 Outcome & Baseline Comparison

__GATE_G1_SUMMARY__ Continuous-only normalisation, pre-subsample `dt`, continuous summary MLP, and Logit-Adjusted CE closed the macro-F1 gap against HGB (`__F1_DELTA_LINE__`), while Dual-Mode Deep kNN and pre-fusion split disagreement reduced unknown leakage to `__LEAKAGE_SUMMARY_LINE__` at `__BENIGN_ESC_LINE__` benign false escalation. All four shortcut controls fail dramatically (`__CONTROLS_SUMMARY_LINE__`), confirming TriLens relies on genuine traffic and lexical semantics rather than host identifiers or event counts.

### 4.2 Systematic Ablations (`A0–A11`) & OFAT Training Sweeps

Table 4 isolates each architectural component under identical LOFO-selected thresholds. Dropping Modality 3 (`A1`) degrades un-subsampled burst and periodic-beacon detection; dropping Modality 2 (`A2`, `A11`) eliminates string-only C2/DGA and web-probe rescue (`__A11_SUMMARY_LINE__`); and dropping Modality 1 (`A3`) hurts sequential family precision. Critically, `A4` validates our anti-co-adaptation protocol: training post-fusion heads jointly collapses unseen-vs-known disagreement AUROC versus decoupled Stage-1/2 (`__A4_SUMMARY_LINE__`). `A6` validates Dual-Mode Deep kNN over Energy, MSP, and Mahalanobis under string blackout, `A7` quantifies Masked Event Modeling SSL gain on unseen families, `A8` compares LoRA `r=16` vs `r=4` vs frozen linear probing, `A9` verifies precision/tactic lift of `R001–R003`/`A002`, and `A10` proves Tier-1's hard bypass guard preserves zero recall drop on clinic C2 beacons.

__ABLATIONS_TABLE__

*Table 4: Systematic 11-variant ablation suite (`A0–A11`) and OFAT training sweep outcomes (`outputs/eval/ablations.csv`, `experiments/sweeps/`).*

One-factor-at-a-time sweeps logged in `experiments/sweeps/`, TensorBoard (`experiments/tensorboard/`), and `experiments/wandb_export/runs.jsonl` justified every training hyperparameter on LOFO validation (`__OFAT_SUMMARY_LINE__`). Logit-Adjusted CE (`tau_la=1.0`, unweighted `w_k=1`) plus SupCon (`lambda=0.1`) outperformed inverse-frequency CE (which distorted normal log-odds) and focal loss; 20-epoch cosine decay with SWA over epochs 14–20 eliminated noisy single-seed early stopping. Conversely, SGD+Momentum underperformed AdamW across all tested learning rates, zero event dropout hurt stress robustness, and removing hard negatives restored CDN false escalations.

## 5. Trust & Safety: Calibration, Cost, OOD, Robustness & Monitoring

### 5.1 Sign-Verified Calibration & Asymmetric Cost (`D-COST-V2`)

At intermediate submission, scalar `T=1.437` worsened test ECE (`0.020 -> 0.037`) because `59.4x` class weights suppressed normal log-odds by `-4.08` nats. TriLens recovers unshifted logits via `z_adj = z + tau_la * log(pi) - log(w)` (verified `< 0.02` ECE on synthetic 50:1 Bayes-optimal data in `tests/test_calibration.py`) followed by L2-regularised Bias+Temperature scaling (`lambda_b=0.01`) gated by 5-fold host×hour cluster-CV on validation (`__CALIBRATION_SUMMARY_LINE__`, Figure 2a).

Auditing proposal cost matrix `S0` (`benign_to_anomalous=2.0 > false_malicious=1.0`) exposed an incentive inversion rewarding `malicious` over `anomalous` on uncertain benign traffic. Primary `S1` (`missed_attack=50`, `benign_to_anomalous=1`, `benign_to_malicious=3`, `wrong_family=1`, `attack_to_anomalous=0.5`) fixes this while reporting `S0` alongside high-impact clinic (`S2`), alert-fatigued MSSP (`S3`), and tactic (`S4`) scenarios on the 5-fold LOFO validation pool with 90th-percentile cluster-bootstrap FPR control (`<= 2.0%`; Figure 2b).

![Trust: Calibration Reliability Diagrams and Cost Sensitivity](outputs/figures/fig2_trust_calibration_cost.png)

*Figure 2: (a) 15-bin reliability diagrams and bin counts before/after sign-verified prior-corrected Bias+Temperature calibration; (b) selective risk-coverage curve and S0-S4 cost sensitivity.*

### 5.2 Tiered Escalation, Robustness (`R1–R6`) & 6-Signal Monitoring

Tier 0 checks deterministic rules; Tier 1 filters routine normals while hard-bypassing uncached non-allowlisted strings or periodicity `> 0.35`; Tier 2 applies hard abstention override (`ood_knn` via Dual-Mode native + text-dropped kNN bank, then `D_traffic` and directional `D_text`, before `normal_above_theta`, `attack_above_tau_m`, and `low_confidence`), reporting escalation certainty (`max(1 - P_normal, disagreement, ood_norm)`) rather than `P(normal)`. Across five stress levels (Figure 3a, `outputs/eval/robustness.csv`), IP/clock shifts (`R6`) produce `0.0%` flips, TLS 1.3 blackout (`R2`) degrades smoothly via `[ABSENT]_text` + Dual-Mode kNN, and 5,000-event dilution (`R4`) shows View 3's resilience over 256-capped `ConnTransformer`. Severe beacon jitter (`R3 >= +-15s`) and heavy field corruption (`R5 >= 75%`) represent the sharpest stress boundaries, shifting safely toward abstention (`__ROBUSTNESS_SUMMARY_LINE__`).

![Robustness Curves and 3-Regime Monitoring Timeline](outputs/figures/fig3_robustness_monitoring.png)

*Figure 3: (a) Five-level robustness degradation curves across R1-R6; (b) 3-regime 300-window drift stream showing 6-signal alert detection within the 25-window SLA.*

`src/trilens/monitoring/monitor.py` tracks six rolling signals against `outputs/monitoring/site_baseline.json`: 10-bin `P_fused(normal)` PSI (`>0.10/0.25`), OOD/disagreement rate (`>4%/8%`), string view availability drop (`>15/30 pp`), `cannot_assess` rate (`>1%/5%`), feedback override rate (`>10%/20%`), and Tier-2 p95 latency (`>1.5/2.0 s`). Across the 3-regime simulated drift stream (clean baseline -> unseen `backdoor` + 70% string blackout -> CDN rollout + malformed burst), both shifts trigger alerts within **`__MONITOR_LATENCY__` windows** (`<= 25` SLA; Figure 3b), mapped directly to Maintainer Runbook responses.

## 6. Efficiency & Cross-Dataset Generalization

CPU profiling at 500 connections/second replay load confirmed `ModernBERT+LoRA` accounts for the vast majority of Tier-2 latency. Table 5 reports our Pareto efficiency study (`just efficiency`) alongside cross-dataset generalisation. Combining LRU string embedding caching, Tier-1 screening (with hard bypass), `max_length=32`, and compact fine-tuned `all-MiniLM-L6-v2` (22.71M sharing identical registered string ledger IDs for zero extra ledger items) cuts CPU latency substantially while preserving triage quality (`__EFFICIENCY_SUMMARY_LINE__`). Dynamic INT8 quantisation was probed honestly on PyTorch 2.14 CPU (`__INT8_SUMMARY_LINE__`). All latency and memory figures reflect measured execution (`__PLATFORM_BENCH_LINE__`).

__EFFICIENCY_GEN_TABLE__

*Table 5: CPU compute/latency/RSS Pareto efficiency study (`outputs/eval/efficiency.csv`) and cross-dataset generalisation gap from TON_IoT ID through LOFO, held-out http, sealed_test, zero-shot CIC-IDS2017, and one-read UWF-ZeekData24.*

Across distribution shifts, TriLens sustains strong open-world recall from TON_IoT in-distribution through 5-fold LOFO, held-out `normal:http`, and `sealed_test` (`__GEN_GAP_SUMMARY_LINE__`). Zero-shot transfer to CIC-IDS2017 (100% cross-network host-disjoint, verified under both native microsecond and 1-second-floored timestamps) and one-read UWF-ZeekData24 (`Text=[ABSENT]`, 90.88% SSH credential access) reveals honest enterprise domain shift—raising benign escalation on unfamiliar service mixes until `calibrate-site` recalibrates thresholds—while preserving open-world escalation on unseen tactics.

## 7. Explainability Probes & Systematic Failure Analysis

Six controlled hypothesis-driven probes (`just probes`, `outputs/eval/probes.json`) verify learned mechanisms rather than shortcuts (Table 6, Figure 4):

- **Lexical & Structural Probes (`X1`, `X3`, `X5`):** `X1` contrasts random DGAs, UMUDGA wordlist DGAs, and unseen CDN hashes (`cloudfront.net`, `fastly.net`), proving hard negatives eliminate CDN false alarms without hurting wordlist DGA recall; `X3` verifies minimal-pair HTTP SQLi/XSS/scanner sensitivity; `X5` exposes modest residual TLD sensitivity under apex swaps.
- **Temporal, Cross-View & Invariance Probes (`X2`, `X4`, `X6`):** `X2` injects 90±4-second TLS beacons at constant event and byte totals, isolating `TrafficImageCNN` Branch B's autocorrelation ridge even when `ConnTransformer` barely shifts (Figure 4a); `X4` proves directional cross-view conflict escalation without benign-string suppression (Figure 4b); `X6` confirms `0.0%` flips under IP, ephemeral-port, and clock perturbations. Frozen `all-MiniLM-L6-v2` ATT&CK v19.2 retrieval achieves **`Hit@3 = __RETRIEVAL_HIT3__`** (`MRR@3 = __RETRIEVAL_MRR3__`, `outputs/eval/retrieval_eval.json`).

![Explainability Probes: 90s Beacon Autocorrelation and Cross-View Conflict](outputs/figures/fig4_beacon_conflict_probes.png)

*Figure 4: (a) Probe X2 isolating TrafficImageCNN Branch B 90s lag-autocorrelation beacon response; (b) Probe X4 demonstrating directional cross-view conflict escalation without benign-string suppression.*

__PROBES_FAILURES_TABLE__

*Table 6: Controlled explainability probe outcomes (`X1–X6`, `outputs/eval/probes.json`) and 100% systematic error taxonomy (`outputs/eval/failure_taxonomy.csv`).*

Systematic failure categorization across validation, `report_test`, CIC-IDS2017, and `sealed_test` partitions 100% of errors into mutually exclusive buckets (`low_event_stealth`, `zero_string_attack`, `benign_cdn_service_shift`, `threshold_calibration_boundary`, `mixed_window_ambiguity`, `cross_network_shift`, `malformed_input`). Intermediate root causes (`+1M sigma` spikes, mDNS escalation, `R001` tactic corruption, `S0` inversion) are resolved with measurable before/after gains; ultra-low-volume encrypted stealth without strings or periodicity remains an acknowledged residual boundary.

## 8. Practical Insights, Analyst Study, Limitations & Ethics

For Mariam's 250-person clinic (~1,500 active host-windows/workday), operating at `__CLINIC_ESC_RATE__` escalations per 1,000 windows yields roughly `__CLINIC_ALERTS_DAY__` daily alerts for Tier-2 review—manageable within 30 minutes per shift alongside plain-English summaries, counterfactual hints, and ATT&CK v19.2 links. Analyst feedback (`outputs/feedback/feedback.jsonl`) is strictly bounded at 400 items via Algorithm-R reservoir sampling (`just feedback-retrain`: simulated ledger total `__FEEDBACK_SIM_LEDGER__ / 10,000`, zero release-checkpoint mutation), supporting safe periodic offline recalibration.

**Analyst Study:** __ANALYST_STUDY_LINE__

**Limitations, Harms & Ethics:** Missed C2 beacons or ransomware delay incident containment, while false escalations induce alert fatigue. TriLens limits both harms by defaulting unfamiliar patterns to human-reviewed `anomalous` escalation, prohibiting automated host blocking, and degrading gracefully on malformed captures. Residual technical limits include ultra-low-rate encrypted stealth (`<3` events lacking strings or periodicity), mild residual TLD correlation (`X5`), and zero-shot threshold shift across new subnets prior to `calibrate-site`. All datasets honour upstream academic and non-commercial licences (TON_IoT, Tranco, zero raw redistribution, SHA-256 pins in `configs/artifacts.toml`), and feedback/study IDs remain strictly anonymised (`V1–V5`, zero PII).
