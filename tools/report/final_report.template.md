# TriLens v1.1.0: Open-World Zeek Host-Window Triage

**MAAI-7103-001 Final Report** — Ahmed Alhashmi, Majed Zawbaa, Abdullah Alhamadi  
**Release:** `v1.1.0` (`v1.0.0` blind baseline archived in `outputs/eval/v1_0_*`) | **Commit:** `__EVAL_SHA__` | **Config:** `__CFG_HASH__` | **Tests:** `__N_TESTS__` passing  
*AI-Assistance Disclosure:* Implementation scaffolding, verification scripts, and prose editing used AI coding assistance under author direction; all architectural choices, audits, and conclusions are owned by the team.

## 1. Venture, User & Scope Recap

TriLens is an offline multimodal triage copilot for Tier-1 IT administrators like Mariam, who runs Zeek at a 250-person healthcare clinic without a 24/7 SOC. Most SOC alarms stem from benign triggers (Alahmadi et al., 2022), while closed-world classifiers silently label novel malware as normal. TriLens scores each five-minute host-window locally on CPU with zero LLM APIs and emits strict Pydantic v2 OCSF-aligned verdicts (`trilens.verdict/1.0`): **`normal`** (Tier-1 cleared or calibrated Tier-2 consensus), **`malicious`** (known family with ATT&CK v19.2 tactic), **`anomalous`** (open-world abstention with reason and dissenting view), or **`cannot_assess`** (diagnostic guidance on malformed captures).

Onboarding runs `trilens calibrate-site DIR` to build a label-free baseline and benign-string cache before running `just demo` (Streamlit UI/CLI) or `just predict DIR [OUT] [LOCAL_NETS]`. Escalated windows surface summaries, data-driven counterfactual hints, traffic visuals, top-3 ATT&CK v19.2 techniques, and `Confirm / Reject / Relabel` feedback. Inline blocking, raw PCAP payloads, and cloud APIs remain out of scope.

## 2. System Design, Modalities & Parameter Budget

TriLens integrates three modalities via two-stage anti-co-adaptation across five capabilities: streaming validation, tiered tri-modal scoring, calibrated abstention, offline evidence retrieval, and feedback plus drift monitoring (Figure 1). Following post-`v1.0.0` audit, `v1.1.0` promoted `22.71M` fine-tuned `all-MiniLM-L6-v2` to production Modality 2, wired `bytes_s` into Modality 3, enabled genuine Tier-1 compute short-circuiting, moved `DeepKNN` to Stage-1 `[z_conn + z_img]`, and resolved the `R2-H2` decision blind spot.

![](../outputs/figures/fig1_architecture.png)

*Figure 1: TriLens v1.1.0 architecture showing Tier-0/1 short-circuiting, pre-subsample Modality 3 extraction, Stage-1 stop-gradient isolation, Stage-1 `[z_conn + z_img]` Deep kNN, split disagreement, and ATT&CK retrieval.*

### 2.1 Three Interacting Modalities

Pretrained capacity stays focused on protocol strings because packet foundation models show anisotropy (Beltiukov et al., 2025) and compact flow LLMs trail boosted trees (Mehavilla et al., 2026), whereas Masked Event Modeling SSL follows GraphIDS-style reconstruction (Guerra et al., 2025).

- **Modality 1 (`ConnTransformer`, scratch):** Encodes `<=256` events with continuous `(rel_t, log1p(true_dt))`, `[CLS + mean + max + attn]` pooling, and a masked summary MLP. Splitting continuous `CONT_IDX` (`sd_floor=0.1`, clip `[-10, 10]`) from raw `[0, 1]` `BIN_IDX` fixed intermediate `+1M sigma` spikes; `v1.1.0` adds `has_dns` dropout (`p=0.20`) so DNS-blackout/DoH workstations do not false-alarm.
- **Modality 2 (Fine-tuned `all-MiniLM-L6-v2`, `22.71M`):** Scores DNS, TLS 1.3 SNI (`ssl.server_name`), HTTP host+URI, user agents, X.509 subjects, and `weird_name` via LRU cache. Promoted from Wang et al. (2020) over `151.28M` ModernBERT+LoRA (Warner et al., 2024; kept in `checkpoints/ablations/` for `A8`/`E1`), it trains solely on external strings and hard negatives—never TON_IoT window labels—using length-penalised max-logit aggregation.
- **Modality 3 (`TrafficImageCNN`, scratch):** Built from 100% of raw un-subsampled records before the 256-event cap: Branch A renders a `3x60x32` semantic raster (density, byte asymmetry, non-`SF` rate), while Branch B combines a 2-channel (`count_s`, `bytes_s`) 1s STFT mini-CNN, 300s autocorrelation/rFFT, and an outbound byte-asymmetry MLP targeting direct-IP exfiltration. Because Modality 3 derives from `conn.log`, its complementarity is tested directly in ablations and live captures.

### 2.2 Anti-Co-Adaptation Fusion, Deterministic Rules & Parameter Budget

Stage-1 encoders freeze before Stage-2 `DecoupledFusionModule` trains with `[ABSENT]_v` tokens and modality dropout (`p_drop_text=0.25`, `p_drop_img=0.15`). Pre-fusion `D_traffic` (`Conn` vs `Image`), monotonic `D_text` / `tau_text_high` (fixing `R2-H2`), and `argmax(P_fused) == 0` guard drive open-world abstention. Tier-0 rules (`configs/rules.toml`: `R001–R003`, `A001–A002`) remain strictly separate. Table 1 verifies all six instantiated modules meet course caps (`just params`).

__PARAM_TABLE__

*Table 1: Programmatically verified parameter counts across all six instantiated TriLens v1.1.0 modules (`just params`; zero stubs).*

## 3. Data, Splits, Deduplication & 10k Ledger

Three Zeek datasets map into one 46-column canonical schema (`src/trilens/data/schema.py`, Table 2). TON_IoT (Moustafa, 2021) provides `train`, `val`, `report_test`, and `sealed_test` across 5 known families (`scanning`, `dos`, `ddos`, `password`, `xss`), 1 val unknown (`injection`), 2 held-out unknowns (`ransomware`, `backdoor`), and held-out benign `normal:http` (`__TONIOT_CLEAN_LINE__`).

- **Dedup & Host-Overlap Audit:** `enforce_pairwise_dedup()` removes `__DEDUP_MOVED__` cross-split duplicates (`0` collisions across 15 window and 3 string pairs, `tests/test_splits.py`). Holding out `__HELDOUT_NORMAL_HOSTS__` pure-normal hosts removes pure-normal train-eval bridging, yet because attack families span few hosts (`__FEW_HOSTS__`), `94.5%` of `report_test` and `87.2%` of `sealed_test` share dual-role hosts with `train`. We therefore add strictly 0%-host-overlap 3-fold attack CV inside `train+val` (`outputs/eval/host_disjoint_folds.json`: `__HOST_DISJOINT_LINE__`), zero-shot **CIC-IDS2017** (Sharafaldin et al., 2018; Engelen et al., 2021; Cacheda et al. Zenodo mirror), and **UWF-ZeekData24** (Elam et al., 2025).
- **Enterprise Hard Negatives & Locked Ledger:** External strings combine Tranco `4672X` (Le Pochat et al., 2019), UMUDGA wordlist/char DGAs (Zago et al., 2020; `__WORDLIST_DGA_LINE__`), phishing/benign URLs (Hannousse & Yahiouche, 2021), and `data/reference/hard_neg_strings.csv` (450 train / 110 val / 200 test strictly apex-disjoint enterprise UPnP/DNS hard negatives `label=0` plus realistic dynDNS C2 `*.duckdns.org`/`*.ddns.net` and SQLi/traversal URIs `label=1`). `Ledger.require()` locks supervised training items at **`__LEDGER_TOTAL__ / 10,000`** (`__LEDGER_BREAKDOWN__`; `hand_labelled_windows=0`, as manual relabelling was skipped). `outputs/test_access.jsonl` logs all test reads (`__SEALED_READS_LINE__`), preserving untouched `v1.0.0` blind outputs separately from `v1.1.0`.

__DATA_SPLIT_TABLE__

*Table 2: Three-dataset canonical alignment, post-15-pair-dedup window counts, and locked 10,000-item supervised ledger (`outputs/data/quality.json`, `outputs/ledger.json`).*

## 4. Results: Fair Baselines, Ablations & Training Choices

All tables reproduce via single-process `just evaluate` (`trilens evaluate-all`) with 1,000-resample host×hour cluster-bootstrap 95% CIs. Post-`v1.0.0` audit showed uncalibrated `class_weight="balanced"` HGB suffered a `59.4x` prior distortion (`87.0%` leakage); Table 3 therefore includes **Calibrated HGB** (TriLens's prior-recovery + Bias+Temp calibrator applied to HGB under both same-procedure and max-prob rules) alongside raw HGB, naive baselines, and shortcut controls.

__MAIN_RESULTS_TABLE__

*Table 3: `report_test` comparison of TriLens v1.1.0 against Calibrated HGB, Raw HGB, naive baselines, and shortcut controls under S1 and S0 (`outputs/eval/results_table.md`).*

__PROPOSAL_TARGETS_TABLE__

*Table 3b: Proposal targets and honest status across `report_test` and `sealed_test`, including Calibrated HGB and `HGB + max-prob` comparators (`outputs/eval/metrics.json`, `outputs/eval/sealed_metrics.json`).*

__V10_VS_V11_TABLE__

*Table 3c: Untouched `v1.0.0` first blind `sealed_test` read (`outputs/eval/v1_0_sealed_metrics.json`) vs. `v1.1.0` post-audit evaluation (`mode=v1_1_post_audit_eval`), showing wrong-family hallucination and missed-known rates.*

### 4.1 Baseline Honesty, Ablations (`A0–A11`) & Matched-Epoch OFAT

__GATE_G1_SUMMARY__ Against Calibrated HGB, TriLens achieves `__F1_DELTA_LINE__` and `__LEAKAGE_SUMMARY_LINE__` at `__BENIGN_ESC_LINE__` benign FPR. On raw `S1` cost, `Always-Anomalous` scores lower under ~16% lab attack prevalence (`50:1` ratio) but violates the `<= 2.0%` shift budget (100% FPR). Table 3c clarifies TriLens's open-world trade-off against `HGB + max-prob`: on untouched `v1.0.0` `sealed_test`, `HGB + max-prob` achieved lower raw leakage (`5.2%` vs `25.2%`) and Cost S1 (`659` vs `1,042`) only by mislabelling **`62.2%` of unknown attacks as known families** (vs TriLens **`5.7%`**, 11× safer) while missing 2.5× more known attacks (`9.7%` vs `3.9%`). All four shortcut controls fail cleanly (`__CONTROLS_SUMMARY_LINE__`).

Table 4 isolates each component candidly, reporting both gains and negative/mixed deltas. Dropping Modality 3 (`A1`) degrades traffic macro-F1; dropping Modality 2 (`A2`, `A11`) eliminates string C2/SNI rescue (`__A11_SUMMARY_LINE__`); and `A4` compares Joint Fusion under matched Bias+Temp calibration (`__A4_SUMMARY_LINE__`). Negative/mixed findings are explicit: __NEGATIVE_ABLATIONS_LINE__

__ABLATIONS_TABLE__

*Table 4: Systematic 11-variant ablation suite (`A0–A11`, `outputs/eval/ablations.csv`, matched-calibration `A4`, MiniLM vs. ModernBERT `A8`).*

Matched-epoch OFAT sweeps (`experiments/sweeps/`, TensorBoard `experiments/tensorboard/`, learning curves in `outputs/figures/learning_curves.png`) justify training choices (`__OFAT_SUMMARY_LINE__`). __OFAT_HIGHLIGHTS_LINE__ Because `v1.0.0` early-stopped before `swa_start=14` (zero checkpoints ran SWA), `v1.1.0` honestly disables SWA in production (`use_swa=false`) and evaluates it only in the matched-epoch `reg_swa` sweep.

## 5. Trust & Safety: Calibration, Cost, OOD, Robustness & Monitoring

### 5.1 Sign-Verified Calibration & Re-Optimized Asymmetric Cost

Sign-verified prior recovery (`z_adj = z + tau_la * log(pi) - log(w)`) plus cluster-CV L2 Bias+Temp (`lambda_b=0.01`) calibrates all four models (`__CALIBRATION_SUMMARY_LINE__`; per-model Raw->Prior->After test ECE: `__PER_MODEL_ECE_LINE__`, Figure 2a). Primary SOC cost `S1` fixes `S0`'s false-malicious inversion, and `outputs/eval/cost_sensitivity.csv` genuinely re-optimizes validation thresholds per scenario `S0–S4` (`__COST_SENS_RANGE__` vs HGB, Figure 2b–c).

![](../outputs/figures/fig2_trust_calibration_cost.png)

*Figure 2: (a) 15-bin reliability diagrams with per-bin counts before/after sign-verified calibration; (b) selective risk-coverage across TriLens and Calibrated HGB; (c) re-optimized S0–S4 cost sensitivity (`__COST_SENS_LINE__`).*

### 5.2 Tiered Escalation, Robustness (`R1–R6`) & 6-Signal Monitoring

Tier 1 now genuinely short-circuits Tier-2 compute on cached benign traffic while hard-bypassing uncached strings, beacons (`>0.35`), and outbound upload asymmetry; Tier 2 applies Stage-1 `[z_conn + z_img]` 512-d `DeepKNN` (replacing `v1.0.0`'s inert `z_fused` kNN), pre-fusion `D_traffic`, monotonic `D_text`/`tau_text_high`, and `argmax(P_fused)==0`. Across `R1–R6` (Figure 3a, fixed full-raster L0 baseline), IP/clock shifts (`R6`) cause `0.0%` flips, TLS blackout (`R2`) preserves `__R2_BLACKOUT_F1__` F1, and corruption (`R5`) spans `__R5_CORRUPT_LINE__`; benign flood dilution (`R4`) and untagged beacons (`R3`) remain genuine boundaries (`__ROBUSTNESS_SUMMARY_LINE__`).

![](../outputs/figures/fig3_robustness_monitoring.png)

*Figure 3: (a) Five-level robustness curves across R1–R6 (full-raster L0); (b) 3-regime 300-window real frozen-verdict drift replay with Wilson bounds (0 Regime-1 false alerts, <=25-window SLA).*

`src/trilens/monitoring/monitor.py` tracks six rolling signals against `outputs/monitoring/site_baseline.json` (calibrated on 200 benign `val` windows) using Wilson bounds and a 20-window warm-up guard (`WARMING UP (n/20)` in UI). Replaying **real frozen TriLens verdicts** (`val` benign -> unseen `backdoor` + 80% string blackout -> `normal:http` + real `samples/malformed/*`) produces **`__MONITOR_FALSE_ALERTS__` Regime-1 false alerts** and detects both shifts in **`__MONITOR_LATENCY__` windows** (`<= 25` SLA; Figure 3b).

## 6. Efficiency & Cross-Dataset Generalization

Promoting fine-tuned `all-MiniLM-L6-v2` (`22.71M`), LRU caching, and genuine Tier-1 short-circuiting lowers CPU latency (`__EFFICIENCY_SUMMARY_LINE__`, Table 5a; per-batch measured timings, dynamic INT8 `__INT8_SUMMARY_LINE__`, `__PLATFORM_BENCH_LINE__`).

__EFFICIENCY_TABLE__

*Table 5a: Measured CPU latency, peak RSS, and quality Pareto frontier (`outputs/eval/efficiency.csv`, streaming replay).*

__GENERALIZATION_TABLE__

*Table 5b: Cross-dataset generalization from TON_IoT through `sealed_test`, zero-shot CIC-IDS2017, and UWF-ZeekData24 with Calibrated HGB anchors (`outputs/eval/generalization_gap.csv`).*

Cross-dataset shifts highlight real domain boundaries (`__GEN_GAP_SUMMARY_LINE__`). On zero-shot CIC-IDS2017 (`Text=[ABSENT]`), we report both all-attack and unseen-family leakage alongside Calibrated HGB. On blind UWF-ZeekData24, upstream Zeek omitted `143.88.0.0/16` (`local_orig=F` on 95,849/95,871 rows); frozen `--local-nets` evaluation scores 23,693 campus windows at low FPR while exposing a Reconnaissance gap and UWF's documented **February–March vs. October–November 2024 capture-period confound** (Elam et al., 2025).

## 7. Explainability Probes & Systematic Failure Analysis

Six controlled probes (`outputs/eval/probes.json`, Table 6a, Figure 4) separate mechanisms from shortcuts (`__PROBES_CANDID_LINE__`); frozen MiniLM ATT&CK v19.2 retrieval reaches **`Hit@3 = __RETRIEVAL_HIT3__`** (`MRR@3 = __RETRIEVAL_MRR3__`).

![](../outputs/figures/fig4_beacon_conflict_probes.png)

*Figure 4: (a) Probe X2 separating deterministic Branch B FFT from learned end-to-end beacon escalation; (b) Probe X4 asymmetric cross-view conflict without benign-string suppression.*

__PROBES_TABLE__

*Table 6a: Controlled explainability probes (`X1–X6`, `outputs/eval/probes.json`), candidly reporting FFT vs. end-to-end `X2`, inverted `X3` pairs, and unbiased random `X4` samples.*

__FAILURES_TABLE__

*Table 6b: Trigger-accurate, mutually exclusive error taxonomy sorted descending by count per split (`outputs/eval/failure_taxonomy.csv`).*

Replacing `v1.0.0`'s fallback bucket that misdiagnosed 80.6% of `sealed_test` FPs as CDN shift, `failure_analysis.py` separates benign FPs by true trigger (`benign_traffic_disagreement`, `heldout_http_shift`, `benign_text_fp`, `ood_knn_fp`) and splits cross-network errors into benign FP, missed attack, and wrong-family buckets. Live-capture limits (`R2-H2` fixed in `v1.1.0`; `R2-H8` enterprise bulk HTTPS/UDP shift mitigated via hard negatives and `calibrate-site`) and sparse un-stringed stealth remain explicitly tracked (Arp et al., 2022).

## 8. Practical Insights, Analyst Study, Limitations & Ethics

**Clinic Shift-Volume Sensitivity & CPU Deployment:** For Mariam's 250-person clinic, daily volume depends sharply on endpoint concurrency: a light baseline of 1,500 active host-windows/day at `__BENIGN_ESC_LINE__` benign FPR yields ~`__CLINIC_BENIGN_ALERTS_1500__` false escalations/day (`__CLINIC_ESC_RATE__`/1,000 escalations on attack-heavy `report_test`), whereas an 8-hour shift across 250 active workstations (~12,000 windows/day) scales to ~`__CLINIC_BENIGN_ALERTS_12000__` false escalations/day before site calibration. This 8× sensitivity shows why site-local `trilens calibrate-site`, Tier-0 allowlisting (`A001`/`A002`), and Tier-1 benign-string caching are operationally essential. Promoting fine-tuned `all-MiniLM-L6-v2` (`22.71M`) over `151.28M` ModernBERT+LoRA cuts parameters by >80% and enables single-node clinic CPU deployment without GPUs. Bounded feedback dry-runs (`just feedback-retrain`, `outputs/feedback/retrain_simulation.json`) update an in-memory L2 logistic head over real frozen TriLens embeddings (`__FEEDBACK_EMB_LINE__`, simulated ledger `__FEEDBACK_SIM_LEDGER__ / 10,000`, zero release-checkpoint mutation).

**Analyst Study:** __ANALYST_STUDY_LINE__

**Clinical Harms, Licensing & Ethics:** In healthcare environments, missed ransomware or direct-IP exfiltration risks EHR downtime and HIPAA/PHI exposure, whereas false-malicious host isolation (e.g., `R2-H8` flagging Windows Update bulk HTTPS as `dos`) could disconnect clinical workstations during patient care. TriLens limits both harms by routing unfamiliar traffic to human-reviewed `anomalous`, strictly prohibiting automated blocking, displaying per-view probabilities and data-driven counterfactuals in the UI, and degrading malformed logs to `cannot_assess`. Finally, while TriLens targets small clinics and MSSPs, these academic weights train on **Tranco `4672X`** (Cloudflare Radar CC BY-NC 4.0: non-commercial only) and academic-only **TON_IoT**; commercial MSSP deployment therefore requires retraining on commercially licensed enterprise Zeek telemetry and permissive domain lists (`NOTICE`). Feedback IDs remain anonymised (`V1–V5`, zero PII).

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
