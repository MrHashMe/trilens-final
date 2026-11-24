# TriLens v1.2.0: Open-World Zeek Host-Window Triage

**MAAI-7103-001 Final Report** — Ahmed Alhashmi, Majed Zawbaa, Abdullah Alhamadi  
**Release:** `v1.2.0` (`v1.0.0` blind in `outputs/eval/v1_0_*`; `v1.1.0` in `outputs/eval/v1_1_*`) | **Commit:** `86049f5` | **Config:** `404bae16586b59c3` | **Tests:** `199` passing  
*AI-Assistance Disclosure:* Implementation scaffolding, verification scripts, and prose editing used AI coding assistance under author direction; all architectural choices, audits, and conclusions are owned by the team.

## 1. Venture, User & Scope Recap

TriLens is an offline multimodal triage copilot for Tier-1 IT administrators like Mariam at a 250-person healthcare clinic without a 24/7 SOC. Most SOC alarms stem from benign triggers (Alahmadi et al., 2022), while closed-world classifiers silently label novel malware as normal. TriLens scores each five-minute host-window on CPU with zero LLM APIs and emits strict Pydantic v2 OCSF-aligned verdicts (`trilens.verdict/1.0`): **`normal`** (Tier-1 cleared or calibrated Tier-2 consensus), **`malicious`** (known family + ATT&CK v19.2 tactic), **`anomalous`** (open-world abstention with reason and dissenting view), or **`cannot_assess`** (diagnostic guidance on malformed captures).

Onboarding runs `trilens calibrate-site DIR` for a label-free baseline and benign-string cache before `just demo` (Streamlit UI/CLI) or `just predict DIR [OUT] [LOCAL_NETS]`. Escalations surface summaries, data-driven counterfactuals, traffic visuals, top-3 ATT&CK v19.2 techniques, and `Confirm / Reject / Relabel` feedback. Inline blocking, raw PCAPs, and cloud APIs remain out of scope.

## 2. System Design, Modalities & Parameter Budget

TriLens integrates three modalities via two-stage anti-co-adaptation across streaming validation, tiered tri-modal scoring, calibrated abstention, offline evidence retrieval, and feedback plus drift monitoring (Figure 1). Across `v1.1.0`–`v1.2.0`, TriLens ships `22.71M` fine-tuned `all-MiniLM-L6-v2`, genuine Tier-1 compute skipping, Stage-1 `[z_conn + z_img]` `DeepKNN` with cluster-bootstrap `lambda_ood`, full `service=dns` row/raster dropout (`p=0.25`), external outbound byte-asymmetry features, raw-space `tau_text_high`, `550/125/230` CDN hard negatives, and dev-traced rule `R004`.

![](../outputs/figures/fig1_architecture.png)

*Figure 1: TriLens v1.2.0 architecture showing Tier-0/1 short-circuiting, pre-subsample Modality 3 extraction, Stage-1 stop-gradient isolation, Stage-1 `[z_conn + z_img]` Deep kNN, split disagreement, and ATT&CK retrieval.*

### 2.1 Three Interacting Modalities

Pretrained capacity targets protocol strings because packet foundation models show anisotropy (Beltiukov et al., 2025) and compact flow LLMs trail boosted trees (Mehavilla et al., 2026), while Masked Event Modeling SSL follows GraphIDS reconstruction (Guerra et al., 2025).

- **Modality 1 (`ConnTransformer`, scratch):** Encodes `<=256` events with `(rel_t, log1p(true_dt))`, `[CLS + mean + max + attn]` pooling, and a masked summary MLP. Splitting `CONT_IDX` (`sd_floor=0.1`, clip `[-10, 10]`) from raw `[0, 1]` `BIN_IDX` fixed `+1M sigma` spikes; `v1.2.0` drops `service=dns` rows (`p=0.25`) with `dropout=0.25`, `wd=0.05`, and `ls=0.03` so DNS-absent/DoH workstations stay normal.
- **Modality 2 (Fine-tuned `all-MiniLM-L6-v2`, `22.71M`):** Scores DNS, TLS 1.3 SNI (`ssl.server_name`), HTTP host+URI, user agents, X.509 subjects, and `weird_name` via LRU cache. Promoted from Wang et al. (2020) over `151.28M` ModernBERT+LoRA (Warner et al., 2024; kept in `checkpoints/ablations/` for `A8`/`E1`), it trains strictly on external strings and hard negatives—never TON_IoT window labels—with length-penalised max-logit aggregation.
- **Modality 3 (`TrafficImageCNN`, scratch):** Built from 100% of raw records before the 256-event cap: Branch A renders a `3x60x32` semantic raster (with DNS col-1 dropout), while Branch B combines a 2-channel (`count_s`, `bytes_s`) 1s STFT mini-CNN, 300s autocorrelation/rFFT, and external outbound byte-asymmetry MLP separating direct-IP exfiltration from inbound downloads.

### 2.2 Anti-Co-Adaptation Fusion, Deterministic Rules & Parameter Budget

Stage-1 encoders freeze before Stage-2 `DecoupledFusionModule` trains with `[ABSENT]_v` tokens and modality dropout (`p_drop_text=0.25`, `p_drop_img=0.15`). Pre-fusion `D_traffic`, monotonic raw-space `tau_text_high` + `D_text`, and `argmax(P_fused) == 0` guard drive abstention. Tier-0 rules (`configs/rules.toml`: `R001–R004`, `A001–A002`, with `R004` catching CWE-158 raw `\x00`/`%00` null-byte URIs before display stripping) stay strictly separate. Table 1 verifies all six instantiated modules meet course caps (`just params`).

| Component | Kind | Status | Total Params | Trainable | Source |
|--------------------------------|----------------|--------|------------|-----------|------------|
| Tier1MLP (32->256->128->1) | scratch | final | 0.04M | 0.04M | instantiated |
| ConnTransformer (4Lx256 + summary MLP) | scratch | final | 3.92M | 3.92M | instantiated |
| TrafficImageCNN (Dual-Branch 2D + 2ch STFT/Autocorr + Asym) | scratch | final | 0.58M | 0.58M | instantiated |
| DecoupledFusionModule (2Lx256, 384->256, FFN=512) | scratch | final | 1.36M | 1.36M | instantiated |
| all-MiniLM-L6-v2 (fine-tuned last-2-layers + head, Modality 2) | pretrained+fine-tuned | final | 22.71M | 3.55M | instantiated |
| all-MiniLM-L6-v2 (frozen, ATT&CK v19.2 retrieval) | pretrained (frozen) | final | 22.71M | 0.00M | instantiated |
| **Aggregate Scratch (<= 50M)** | scratch | verified | **5.90M** | **5.90M** | instantiated |
| **Aggregate Pretrained+FT (<= 1B)** | pre+FT | verified | **45.43M** | **3.55M** | instantiated |

*Table 1: Programmatically verified parameter counts across all six instantiated TriLens v1.2.0 modules (`just params`; zero stubs).*

## 3. Data, Splits, Deduplication & 10k Ledger

Three Zeek datasets align into one 46-column canonical schema (`src/trilens/data/schema.py`, Table 2). TON_IoT (Moustafa, 2021) provides `train`, `val`, `report_test`, and `sealed_test` across 5 known families (`scanning`, `dos`, `ddos`, `password`, `xss`), 1 val unknown (`injection`), 2 held-out unknowns (`ransomware`, `backdoor`), and held-out benign `normal:http` (`22.34M raw rows -> 19.13M clean rows`).

- **Dedup, Ambiguous Labels & Host-Overlap Audit:** `enforce_pairwise_dedup()` removes `38` cross-split duplicates (`0` collisions across 15 window and 3 string pairs, `tests/test_splits.py`). A read-only `D-LABEL` threshold sensitivity audit (`outputs/eval/ambiguous_label_sensitivity.json`) across `30% / 50% / 70%` cutoffs checks `75 excluded ambiguous windows (30%: 17 atk, esc=52.9%, F1=0.929; 50%: 0 atk, F1=0.941; 70%: 0 atk, F1=0.941)`. Holding out `8` pure-normal hosts removes pure-normal bridging, yet because attack families span few hosts (`backdoor (3 hosts), dos (3 hosts), ransomware (3 hosts)`), `94.5%` of `report_test` and `87.2%` of `sealed_test` share dual-role hosts with `train`. We therefore add 0%-host-overlap 3-fold attack CV inside `train+val` (`outputs/eval/host_disjoint_folds.json`: `Calibrated HGB F1=0.873 (delta -0.123 vs in-host val, recall delta -0.254); ConnTransformer host-disjoint F1=0.920`), zero-shot **CIC-IDS2017** (Sharafaldin et al., 2018; Engelen et al., 2021; Cacheda et al. Zenodo mirror), and **UWF-ZeekData24** (Elam et al., 2025).
- **Hard Negatives & Locked Ledger:** External strings combine Tranco `4672X` (Le Pochat et al., 2019), UMUDGA DGAs (Zago et al., 2020; `246 train / 115 test wordlist DGAs`), phishing URLs (Hannousse & Yahiouche, 2021), and `data/reference/hard_neg_strings.csv` (550/125/230 apex-disjoint enterprise UPnP/DNS and multi-TLD `.com`/`.net`/`.dev`/`.app`/`.org`/`.io` CDN hashes `label=0` plus dynDNS C2 and SQLi/traversal URIs `label=1`). `Ledger.require()` locks training items at **`9,050 / 10,000`** (`hard_neg_strings=550, strings=2,500, windows=6,000`; `hand_labelled_windows=0`). `outputs/test_access.jsonl` logs all test reads (`sealed_test reads=3, uwf_zeekdata24 reads=3, report_test reads=44 (sealed_receipt verified)`), preserving untouched `v1.0.0` blind and `v1.1.0` archives separately from `v1.2.0`.

| Dataset / Split | Normal | Known Attacks | Unknown Families | Held-Out HTTP | Ledger Items |
|----------------------|---------|--------------|------------------------|--------------|--------------|
| TON_IoT `train` | 5,108 | 892 | – | – | 6,000 win |
| TON_IoT `val` | 1,934 | 219 | 113 injection | – | 0 |
| TON_IoT `report_test` | 1,942 | 230 | 212 backdoor + 26 ransomware | 485 | 0 |
| TON_IoT `sealed_test` | 2,587 | 309 | 210 backdoor + 20 ransomware | 478 | 0 |
| CIC-IDS2017 (zero-shot) | 5,951 | 113 (17 hosts) | cross-network | conn-only | 0 |
| UWF (blind) | 21 | 0 (`local_orig=F`) | unseen tactics | conn-only | 0 |
| UWF (`--local-nets`) | 16,204 | 7,489 (91 hosts) | 5 ATT&CK tactics | conn-only | 0 |
| Strings + Hard Negs | 550 hard neg | 2,500 base train | 725 val / 1,430 test | apex-disjoint | 3,050 str |

*Table 2: Three-dataset canonical alignment, post-15-pair-dedup window counts, and locked 10,000-item supervised ledger (`outputs/data/quality.json`, `outputs/ledger.json`).*

## 4. Results: Fair Baselines, Ablations & Training Choices

All tables reproduce via single-process `just evaluate` (`trilens evaluate-all`) with 1,000-resample host×hour cluster-bootstrap 95% CIs. Because uncalibrated `class_weight="balanced"` HGB suffered `59.4x` prior distortion (`87.0%` leakage), Table 3 pairs **Calibrated HGB** (same prior-recovery + Bias+Temp calibrator under same-proc and max-prob rules) with raw HGB, naive baselines, and shortcut controls.

| System | Known Macro-F1 | Leakage % | False Esc. % | OOD AUC | Cost S1 | Cost S0 |
|----------------------------|----------------|---------------|--------------|---------|---------|---------|
| TriLens (tri-modal + Tier 0/1) | 0.941 [0.843, 0.966] | 22.3 [13.6, 35.0] | 1.4 [0.9, 1.9] | 0.953 | 1,050 | 1,059 |
| Conn Transformer only | 0.956 [0.871, 0.978] | 16.4 [9.6, 25.8] | 1.9 [1.4, 2.6] | 0.274 | 814 | 830 |
| HGB on window aggregates (same procedure) | 0.802 [0.707, 0.848] | 14.7 [6.2, 25.4] | 6.3 [5.0, 7.5] | 0.888 | 766 | 818 |
| HGB + max-probability threshold (proposal literal) | 0.802 [0.707, 0.848] | 14.7 [6.2, 25.4] | 6.3 [5.0, 7.5] | 0.888 | 895 | 794 |
| Calibrated HGB (same procedure) | 0.930 [0.836, 0.961] | 47.5 [38.6, 58.0] | 0.9 [0.5, 1.4] | 0.956 | 2,157 | 2,165 |
| Calibrated HGB + max-probability threshold | 0.930 [0.836, 0.961] | 47.5 [38.6, 58.0] | 0.9 [0.5, 1.4] | 0.956 | 2,172 | 2,162 |
| Always-Normal (naive) | 0.159 [0.156, 0.162] | 100.0 [100.0, 100.0] | 0.0 [0.0, 0.0] | – | 8,083 | 8,083 |
| Always-Anomalous (naive) | 0.000 [0.000, 0.000] | 0.0 [0.0, 0.0] | 100.0 [100.0, 100.0] | – | 919 | 1,758 |
| Argmax @ 0.5 (naive) | 0.941 [0.843, 0.966] | 25.2 [16.5, 38.1] | 0.7 [0.4, 1.1] | – | 1,271 | 1,259 |
| Event-count rule (control) | 0.159 [0.156, 0.162] | 27.3 [16.5, 42.5] | 3.8 [1.9, 6.0] | 0.734 | 1,959 | 1,991 |
| Identifier-only HGB (control) | 0.279 [0.172, 0.345] | 50.8 [29.9, 68.8] | 7.5 [5.2, 10.4] | 0.569 | 2,298 | 2,362 |
| View-presence-only HGB (control) | 0.019 [0.008, 0.033] | 0.0 [0.0, 0.0] | 100.0 [100.0, 100.0] | 0.404 | 919 | 1,758 |
| Shuffled-label HGB (control) | 0.157 [0.154, 0.160] | 98.3 [96.2, 99.6] | 2.4 [1.8, 3.1] | 0.713 | 7,898 | 7,918 |

*Table 3: `report_test` comparison of TriLens v1.2.0 against Calibrated HGB, Raw HGB, naive baselines, and shortcut controls under S1 and S0 (`outputs/eval/results_table.md`).*

| Proposal Target | `report_test` | `sealed_test` | Honest Status |
|----------------------------|----------------------|------------------------|------------------------|
| Known Macro-F1 (>= Cal. HGB - 0.01) | 0.941 vs 0.930 | 0.879 vs 0.912 | **Partially Met** |
| Unknown Leakage <= X/2 (same-proc) | 22.3% vs 47.5% | 20.9% vs 50.0% (mp 50.0%) | **Met** |
| Benign False Esc. <= 2.0% | 1.40% | 3.65% | **Partially Met** |
| Held-Out OOD AUROC >= 0.90 | 0.953 | 0.946 | **Met** |
| Calibrated ECE <= 0.05 | 0.0052 | 0.0250 | **Met** |
| Cost S1 < Calibrated HGB | 1,050 vs 2,157 | 890 vs 2,201 (mp 2,205) | **Met** |
| CPU p95 <= 2 s, RSS <= 8 GB | <= 2 s, <= 8 GB (Table 5a) | Mac ARM64 `[NOT RUN]` | **Met** (x86) / **`[NOT RUN]`** (Mac) |
| Analyst Triage Time <= 0.5x | Protocol pre-registered | Human study pending | **`[NOT RUN]`** |

*Table 3b: Proposal targets and honest status across `report_test` and `sealed_test`, including Calibrated HGB and `HGB + max-prob` comparators (`outputs/eval/metrics.json`, `outputs/eval/sealed_metrics.json`).*

| `sealed_test` System (Mode) | Macro-F1 | Leakage % | FPR % | Cost S1 | Unk->Known Halluc. % | Known Missed % |
|--------------------------------|---------|----------|--------|---------|--------------------|---------------|
| TriLens `v1.0.0` (1st blind) | 0.875 | 25.2% | 3.1% | 1,042 | 5.7% | 3.9% |
| HGB + max-prob (`v1.0.0` blind) | 0.898 | 5.2% | 0.9% | 659 | 62.2% | 9.7% |
| TriLens `v1.1.0` (post-audit) | 0.862 | 20.9% | 5.1% | 1,272 | 1.7% | 12.3% |
| TriLens `v1.2.0` (polish) | 0.879 | 20.9% | 3.7% | 890 | 3.0% | 3.6% |
| HGB (same-proc, raw) | 0.898 | 5.2% | 0.9% | 629 | 0.0% | 9.7% |
| Calibrated HGB (same-proc) | 0.912 | 50.0% | 0.3% | 2,201 | 0.0% | 13.6% |
| Calibrated HGB + max-prob | 0.912 | 50.0% | 0.3% | 2,205 | 7.8% | 13.6% |

*Table 3c: Untouched `v1.0.0` blind `sealed_test` (`outputs/eval/v1_0_sealed_metrics.json`), `v1.1.0` (`outputs/eval/v1_1_sealed_metrics.json`), and `v1.2.0` (`mode=v1_2_post_audit_eval`) alongside raw and calibrated HGB.*

### 4.1 Baseline Honesty, Ablations (`A0–A11`) & Matched-Epoch OFAT

On 5-fold LOFO validation, Gate G1 resolved as `PASS_PURE_NEURAL` (pure-neural LOFO macro-F1=0.966 vs HGB=0.827; LOFO leakage=14.3% vs HGB=47.3%); pure-neural was retained (`+13.9 pp` F1 and `-33.0 pp` leakage vs HGB). Against Calibrated HGB, TriLens achieves `0.941 vs Calibrated HGB (same procedure) 0.930 (delta 0.011 [-0.018, 0.041])` and `unknown leakage 22.3% vs Calibrated HGB (same procedure) 47.5% (Calibrated HGB + max-probability threshold: 47.5% at 0.9% FPR)` at `1.4%` benign false escalation (FPR). On raw `S1`, `Always-Anomalous` scores lower under ~16% lab prevalence (`50:1` ratio) yet breaches the `<= 2.0%` budget (100% FPR). Table 3c clarifies open-world trade-offs: on untouched `v1.0.0` `sealed_test`, `HGB + max-prob` got `5.2%` leakage only by mislabelling **`62.2%` of unknowns as known families** (vs TriLens `5.7%`); `v1.2.0` reaches `20.9%` leakage, `3.0%` hallucinations (vs Calibrated HGB+mp `7.8%`), `3.7%` FPR, and S1 `890` vs `2,201`. Raw `HGB (same-proc)` (S1 `629`, `0.0%` hallucinations on `sealed_test`) fails `report_test` FPR (`6.3%`) and collapses on CIC/UWF. All four shortcut controls fail cleanly (`max macro-F1 0.279, min leakage 0.0%`).

Table 4 isolates each component candidly. Dropping Modality 3 (`A1`) degrades traffic F1; dropping Modality 2 (`A2`, `A11`) removes string C2/SNI rescue (`A11 beacon recall=58.0% full vs 2.0% without Text (Tier-1 drop=0.0%)`); and `A4` compares Joint Fusion under matched calibration (`macro-F1 0.941 vs 0.916, leakage 22.3% vs 16.4%, OOD 0.955 vs 0.887, Cost S1 1,050 vs 821`). Negative/mixed findings: `A2` (Drop Text) shifts `report_test` FPR 1.40%->1.24% and S1 1,050->1,049; `A5` (No Disagreement) matches `A0` on `report_test` (22.3% leak, 1,048 S1; `ood_knn` dominates TON_IoT) yet drops `A11` 58%->2%; `A6d` (MSP) reaches 19.3% leak / 916 S1; `A7` (No SSL) drops F1 to 0.906 at 4.08% FPR (leak=10.9%); `A9` (Tier-0 Off) yields 1,050 S1 (rules target live scanners/NUL URIs); `A10` (Tier-1 Off) gets 22.3% leak / 1,050 S1.

| ID | Variant | Macro-F1 | Leakage % | False Esc. % | OOD AUC | Cost S1 | Beacon Rec. |
|-----|----------------------------------|---------|----------|------------|---------|--------|-----------|
| A0 | Full TriLens v1.2 (MiniLM + Stage-1 kNN + T0/1) | 0.941 | 22.3% | 1.40% | 0.955 | 1,050 | 58.0% |
| A1 | Drop View 3 (TrafficImageCNN) | 0.940 | 18.5% | 58.76% | 0.845 | 1,374 | 96.0% |
| A2 | Drop View 2 (Text Encoder) | 0.939 | 22.3% | 1.24% | 0.955 | 1,049 | 2.0% |
| A3 | Drop View 1 (ConnTransformer) | 0.621 | 0.0% | 87.27% | 0.955 | 813 | 96.0% |
| A4 | Joint Fusion (matched cal/FPR & own OOD) | 0.916 | 16.4% | 2.14% | 0.887 | 821 | – |
| A5 | No Pre-Fusion Disagreement (D_traffic/D_text off) | 0.941 | 22.3% | 1.07% | 0.955 | 1,048 | 2.0% |
| A6a | OOD: Dual-Mode kNN (z_fused) | 0.941 | 19.3% | 2.06% | 0.967 | 916 | – |
| A6b | OOD: Stage-1 [z_conn + z_img] kNN (Stage-1 default) | 0.941 | 22.7% | 1.36% | 0.968 | 1,067 | – |
| A6c | OOD: Energy (-T logsumexp) | 0.941 | 19.3% | 2.14% | 0.273 | 972 | – |
| A6d | OOD: MSP (1 - max p) | 0.941 | 19.3% | 1.94% | 0.964 | 916 | – |
| A6e | OOD: Tied-Covariance Mahalanobis | 0.941 | 19.3% | 2.02% | 0.963 | 915 | – |
| A7 | No SSL Pretraining (Stage-1 aligned) | 0.906 | 10.9% | 4.08% | 0.967 | 596 | – |
| A8a | Text: ModernBERT + LoRA r=16 (151.3M) (str AUROC 0.934) | – | – | – | – | – | – |
| A8b | Text: ModernBERT + LoRA (r=4) (str AUROC 0.937) | – | – | – | – | – | – |
| A8c | Text: Frozen MiniLM + Linear Head (str AUROC 0.902) | – | – | – | – | – | – |
| A9 | Tier-0 Rules Off | 0.941 | 22.3% | 1.40% | 0.955 | 1,050 | 58.0% |
| A10 | Tier-1 Gate Off (verify 0 recall drop on A11) | 0.941 | 22.3% | 1.40% | 0.952 | 1,050 | 58.0% |

*Table 4: Systematic 11-variant ablation suite (`A0–A11`, `outputs/eval/ablations.csv`, matched-calibration `A4`, MiniLM vs. ModernBERT `A8`).*

Matched-epoch OFAT sweeps (`experiments/sweeps/`, `experiments/tensorboard/`, `outputs/figures/learning_curves.png`) justify training choices (`23 multi-seed runs and matched-epoch OFAT sweeps`). Logit-Adjusted CE (`tau_la=1.0`) + SupCon (`0.1`) scored 0.975 val F1 vs no-SupCon (0.941), inverse-freq CE (0.990), focal (0.946), no-dropout (0.988), and active-SWA (0.975, 0.000 lift); `SGD+Momentum` (`lr=1e-2`) reached 0.564 (epoch 1), while `AdamW` was kept for faster stable convergence across seeds. Dropping hard negatives shifted text val AUROC from 0.974 to 0.937 and freezing MiniLM dropped AUROC to 0.900. SWA stays disabled (`use_swa=false`) outside `reg_swa_active`.

## 5. Trust & Safety: Calibration, Cost, OOD, Robustness & Monitoring

### 5.1 Sign-Verified Calibration & Re-Optimized Asymmetric Cost

Sign-verified prior recovery (`z_adj = z + tau_la * log(pi) - log(w)`) plus cluster-CV L2 Bias+Temp (`lambda_b=0.01`) calibrates all four models (`fused ECE 0.3422 -> 0.0052 (equal-mass 0.3278 -> 0.0086)`; Raw->Prior->After test ECE: `conn 0.4091->0.0249->0.0038; image 0.4171->0.0278->0.0097; text 0.0786->0.0315; fusion 0.3422->0.0190->0.0052`, Figure 2a and `outputs/figures/reliability_all_views.png`). Primary SOC cost `S1` fixes `S0`'s false-malicious inversion, and `outputs/eval/cost_sensitivity.csv` re-optimizes validation thresholds per scenario `S0–S4` (`2–57%` vs Calibrated HGB, Figure 2b–c).

![](../outputs/figures/fig2_trust_calibration_cost.png)

*Figure 2: (a) 15-bin reliability diagrams with per-bin counts before/after sign-verified calibration (all-view plots in `outputs/figures/reliability_all_views.png`); (b) selective risk-coverage across TriLens and Calibrated HGB; (c) re-optimized S0–S4 cost sensitivity (`S0 950 vs 2,162; S1 1,050 vs 2,157; S2 2,936 vs 3,006; S3 477 vs 930; S4 933 vs 2,156`).*

### 5.2 Tiered Escalation, Robustness (`R1–R6`) & 6-Signal Monitoring

Tier 1 short-circuits Tier-2 compute on cached benign traffic while bypassing uncached strings, beacons (`>0.35`), and outbound uploads; Tier 2 applies Stage-1 `[z_conn + z_img]` `DeepKNN` (cluster-bootstrap `lambda_ood`), `D_traffic`, raw-space `tau_text_high` + `D_text`, and `argmax(P_fused)==0`. Across `R1–R6` (Figure 3a, direct pre-subsample full-tensor perturbation across `L0–L4`), IP/clock shifts (`R6`) cause `0.0%` flips, TLS blackout (`R2`) preserves `0.939` F1, and corruption (`R5`) spans `0.61–0.91 through 75% corruption before 0.47 at 100%`; benign flood dilution (`R4`) and untagged beacons (`R3`) remain genuine boundaries (`30 stress measurements: R6 max flip=0.00%; R2 100% blackout F1=0.939; R4 +5,000 bg F1=0.210`).

![](../outputs/figures/fig3_robustness_monitoring.png)

*Figure 3: (a) Five-level robustness curves across R1–R6 (full-tensor perturbation across L0–L4); (b) 3-regime 300-window real frozen-verdict drift replay with Wilson bounds (0 Regime-1 false alerts; Regime-1 baseline string rate ~45%, <=25-window SLA).*

`src/trilens/monitoring/monitor.py` tracks six rolling signals against `outputs/monitoring/site_baseline.json` (calibrated on 200 benign `val` windows) with Wilson bounds and a 20-window warm-up guard (`WARMING UP (n/20)` in UI). Replaying **real frozen TriLens verdicts** (`val` benign -> unseen `backdoor` + 80% string blackout -> `normal:http` + `samples/malformed/*`) produces **`0` Regime-1 false alerts** and detects shifts in **`12` windows** (`<= 25` SLA; Figure 3b).

## 6. Efficiency & Cross-Dataset Generalization

Fine-tuned `all-MiniLM-L6-v2` (`22.71M`), LRU caching, and genuine Tier-1 short-circuiting lower CPU latency (p95 latency 74.0 ms -> 11.3 ms (50.6k -> 179.3k conn/s), streaming peak RSS 1,194 MB shipped (max 1,787 MB on ModernBERT), Table 5a; per-batch timings, dynamic INT8 status=`unsupported` on PyTorch 2.14.1+cpu, measured on Windows-AMD64; Apple Silicon `darwin/arm64` wheels lock-verified in `uv.lock`, physical Mac run `[NOT RUN]`).

| Lever | Params | p95 ms | Peak RSS MB | Macro-F1 / str AUROC | Tier-1 Skip | Status / Thru |
|----------------------|---------|--------|------------|---------------------|------------|--------------|
| E1_baseline_fp32 | 157.18M | 74.0 | 1,777 | F1 0.939 / 0.934 | 0% | 50.6k/s |
| E2_lru_cache | 157.18M | 74.6 | 1,787 | F1 0.939 / 0.934 | 0% | 56.4k/s |
| E3_tier1_skip | 157.18M | 74.8 | 1,752 | F1 0.939 / 0.934 | 6% | 57.7k/s |
| E4_max_len_32 | 157.18M | 36.5 | 1,730 | F1 0.939 / 0.925 | 6% | 76.0k/s |
| E5_minilm_text | 28.62M | 11.3 | 1,194 | F1 0.941 / 0.952 | 6% | 179.3k/s |
| E6_dynamic_int8_probe | 28.62M | – | – | – | – | unsupported |

*Table 5a: Measured CPU latency, peak RSS, and quality Pareto frontier (`outputs/eval/efficiency.csv`, streaming replay).*

| Evaluation Regime / Dataset | Benign FPR | Macro-F1 / OOD | Leakage % | Cost S1 |
|----------------------------------|-----------|--------------------|-----------|---------|
| TON_IoT 5-Fold LOFO (val) | 1.23% | F1 0.966 / 0.961 | 14.3% | 360 |
| TON_IoT Host-Disjoint 3-Fold (Conn) | 1.02% | F1 0.920 / 0.974 | 20.9% | – |
| TON_IoT Host-Disjoint 3-Fold (Cal. HGB) | 1.12% | F1 0.873 / 0.980 | 26.1% | – |
| TON_IoT `report_test` (unseen+HTTP) | 1.40% | F1 0.941 / 0.953 | 22.3% | 1,050 |
| CIC-IDS2017 (zero-shot, Conn+Img) | 2.52% | OOD 0.958 | 11.5% | 141 |
| TON_IoT `sealed_test` (`v1.2`) | 3.65% | F1 0.879 / 0.946 | 20.9% | 890 |
| UWF-ZeekData24 (blind: 21 ben) | 0.00% | – | – | 0 |
| UWF-ZeekData24 (`--local-nets`) | 2.17% | OOD 0.893 | 21.2% | 3,536 |
| CIC-IDS2017 (Calibrated HGB) | 0.08% | OOD 0.844 | 84.1% | 785 |
| UWF `--local-nets` (Calibrated HGB) | 0.00% | OOD 0.926 | 99.4% | 15,708 |

*Table 5b: Cross-dataset generalization from TON_IoT through `sealed_test`, zero-shot CIC-IDS2017, and UWF-ZeekData24 with Calibrated HGB anchors (`outputs/eval/generalization_gap.csv`).*

Cross-dataset shifts highlight real domain boundaries (`sealed_test` (`n=3,604`): F1=0.879, leakage=20.9%, OOD=0.946, FPR=3.7%; CIC-IDS2017 (`n=6,064`): recall=88.5%, unseen-family leakage=26.3%, FPR=2.5%; UWF `--local-nets` (`n=23,693`): recall=78.8%, FPR=2.17%, Recon=31.7%). On zero-shot CIC-IDS2017 (`Text=[ABSENT]`), we report all-attack and unseen-family leakage beside Calibrated HGB. On blind UWF-ZeekData24, upstream Zeek omitted `143.88.0.0/16` (`local_orig=F` on 95,849/95,871 rows); frozen `--local-nets` scores 23,693 campus windows at low FPR while exposing a Reconnaissance gap and UWF's **February–March vs. October–November 2024 capture-period confound** (Elam et al., 2025).

## 7. Explainability Probes & Systematic Failure Analysis

Six controlled probes (`outputs/eval/probes.json`, Table 6a, Figure 4) separate mechanisms from shortcuts (`X2` separates deterministic FFT (`0.973`) from learned `TrafficImageCNN` (`0.219`) and end-to-end escalation (periodic `87%` vs random `90%`); `X3` exposes 1 inverted pair (ua_hydra); `X4` reports both top-30 (`100%`) and unbiased random DGA escalation (`57%`) with `0.0%` attack suppression); frozen MiniLM ATT&CK v19.2 retrieval reaches **`Hit@3 = 0.88`** (`MRR@3 = 0.83`).

![](../outputs/figures/fig4_beacon_conflict_probes.png)

*Figure 4: (a) Probe X2 separating deterministic Branch B FFT from learned end-to-end beacon escalation; (b) Probe X4 asymmetric cross-view conflict plotting both top-30 and unbiased random-30 DGA escalation alongside 0% attack suppression.*

| Probe | Mechanism Tested | Key Metric | Status |
|--------|------------------------|------------------------------------------|------------|
| X1 | Wordlist DGA vs CDN | WL AUROC=0.983, CDN FPR=2.67% | **PASS** |
| X2 | 90s beacon periodicity | FFT 90s=0.973, img=0.219, e2e per=87%/rnd=90% | **PASS** |
| X3 | HTTP minimal pairs | 91.7% up (mean +0.549, 1 inverted) | **PASS** |
| X4 | Cross-view conflict | top DGA esc=100% / rnd 57%, supp=0.0% | **PASS** |
| X5 | TLD swap shortcut | shift=0.073/0.154 | **PASS** |
| X6 | IP/port/+37d shift | diff=0.0000, flips=0.0% | **PASS** |

*Table 6a: Controlled explainability probes (`X1–X6`, `outputs/eval/probes.json`), candidly reporting FFT vs. periodic/random end-to-end `X2`, inverted `X3` pairs, and top-30 vs. random `X4` samples.*

| Split | Trigger-Accurate Failure Bucket | Errors (%) | Linked Action |
|------------|------------------------------|--------------|--------------------------------------|
| `sealed_test` | `ood_knn_fp` | 93 (50.8%) | LOFO `lambda_ood` + site kNN baseline |
| `sealed_test` | `low_event_stealth` | 50 (27.3%) | Branch B periodicity + wired `bytes_s` |
| `sealed_test` | `zero_string_attack` | 11 (6.0%) | Modality dropout + Stage-1 kNN |
| `report_test` | `low_event_stealth` | 49 (48.5%) | Branch B periodicity + wired `bytes_s` |
| `report_test` | `zero_string_attack` | 13 (12.9%) | Modality dropout + Stage-1 kNN |
| `report_test` | `ood_knn_fp` | 12 (11.9%) | LOFO `lambda_ood` + site kNN baseline |
| `cic2017` | `cross_network_benign_fp` | 150 (91.5%) | Site `calibrate-site` + domain allowlist |
| `cic2017` | `cross_network_missed_attack` | 13 (7.9%) | `--local-nets` + Stage-1 kNN + `bytes_s` |

*Table 6b: Trigger-accurate, mutually exclusive error taxonomy sorted descending by count per split (`outputs/eval/failure_taxonomy.csv`).*

Replacing `v1.0.0`'s fallback bucket that misdiagnosed 80.6% of `sealed_test` FPs as CDN shift, `failure_analysis.py` separates benign FPs by true trigger (`benign_traffic_disagreement`, `heldout_http_shift`, `benign_text_fp`, `ood_knn_fp`) and splits cross-network errors cleanly. Live unseen-capture audits (`docs/redteam_verification_log.md`) track `R2-H2a/b/c` (`R004` + raw `tau_text_high`), `P2` `duckdns.org`, `P1` DNS-absent SSL, `U9` exfiltration, `R2-H8`, and sparse stealth (Arp et al., 2022).

## 8. Practical Insights, Analyst Study, Limitations & Ethics

**Clinic Shift-Volume & CPU Deployment:** Daily volume depends sharply on concurrency: 1,500 active windows/day at `1.4%` `report_test` benign FPR yields ~`21` false escalations/day (`153.4`/1,000 total escalations), whereas an 8-hour shift across 250 workstations (~12,000 windows/day) scales to ~`168`/day (or `3.7%` `sealed_test` FPR -> ~`55`–`438`/day) before site calibration. This 8× spread makes `trilens calibrate-site`, Tier-0 allowlisting (`A001`/`A002`), and Tier-1 benign-string caching essential. Shipping `all-MiniLM-L6-v2` (`22.71M`) over `151.28M` ModernBERT+LoRA cuts parameters >80% for CPU deployment without GPUs. Bounded feedback dry-runs (`just feedback-retrain`, `outputs/feedback/retrain_simulation.json`) fit an in-memory L2 logistic head over frozen embeddings (`frozen_trilens_z_fused, dim=256, loss 0.6931->0.2552`, ledger `9,060 / 10,000`, zero checkpoint mutation).

**Analyst Study:** The 5-volunteer counterbalanced crossover study protocol is pre-registered in `docs/analyst_study_protocol.md`; human volunteer sessions are `[NOT RUN]` in this build (zero fabricated participant records).

**Clinical Harms, Licensing & Ethics:** Missed ransomware or direct-IP exfiltration risks EHR downtime and HIPAA/PHI exposure, while false-malicious host isolation (e.g., `R2-H8` flagging Windows Update bulk HTTPS as `dos`) could disconnect clinical workstations during patient care. TriLens limits both harms by routing unfamiliar traffic to human-reviewed `anomalous`, prohibiting automated blocking, showing per-view probabilities and counterfactuals, and degrading malformed logs to `cannot_assess`. Because these academic weights train on **Tranco `4672X`** (Cloudflare Radar CC BY-NC 4.0) and academic-only **TON_IoT**, commercial MSSP deployment requires retraining on commercially licensed enterprise Zeek telemetry and permissive domain lists (`NOTICE`). Feedback IDs stay anonymised (`V1–V5`, zero PII).

## References

1. Alahmadi, Axon, Martinovic (2022). *99% False Positives: SOC Analysts' Perspectives on Security Alarms*. USENIX Security, 2783–2800.
2. Arp et al. (2022). *Dos and Don'ts of Machine Learning in Computer Security*. USENIX Security, 3971–3988.
3. Beltiukov et al. (2025). *Demystifying Network Foundation Models*. NeurIPS (`arXiv:2509.23089`).
4. Cacheda et al. *Zeek flows extracted from ISCX IDS 2017 Dataset*. Zenodo, CC BY 4.0, `doi:10.5281/zenodo.21469685`.
5. Elam, Mink, Bagui, Plenkers, Bagui (2025). *Introducing UWF-ZeekData24*. Data 10(5):59, `doi:10.3390/data10050059`.
6. Engelen, Rimmer, Joosen (2021). *Troubleshooting an Intrusion Detection Dataset: CICIDS2017*. IEEE SPW, 7–12.
7. Guerra et al. (2025). *Self-Supervised Learning of Graph Representations for Network Intrusion Detection*. NeurIPS (`arXiv:2509.16625`).
8. Hannousse & Yahiouche (2021). *Web page phishing detection dataset*. Mendeley Data, `doi:10.17632/c2gw7fy2j4.3`.
9. Le Pochat et al. (2019). *Tranco: Research-Oriented Top Sites Ranking*. NDSS (list `4672X`).
10. Mehavilla et al. (2026). *Evaluating LLMs for flow-based intrusion detection*. AI Review 59(2):50, `doi:10.1007/s10462-025-11432-2`.
11. MITRE Corporation. *MITRE ATT&CK Enterprise v19.2* (`attack-stix-data`, commit `a8db2f52`).
12. Moustafa (2021). *Network TON_IoT datasets*. Sustainable Cities and Society 72:102994, `doi:10.1016/j.scs.2021.102994`.
13. Sharafaldin, Lashkari, Ghorbani (2018). *Generating a New IDS Dataset and Intrusion Traffic Characterization*. ICISSP, 108–116.
14. Wang et al. (2020). *MiniLM: Deep Self-Attention Distillation*. NeurIPS (`all-MiniLM-L6-v2`).
15. Warner et al. (2024). *Smarter, Better, Faster, Longer: ModernBERT* (`ModernBERT-base`).
16. Zago, Gil Pérez, Martínez Pérez (2020). *UMUDGA*. Mendeley Data, `doi:10.17632/y8ph45msv8.1`.
