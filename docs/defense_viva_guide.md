# TriLens Oral Defense & Viva Preparation Guide (23 Core Questions)

**Course:** MAAI-7103-001 Deep Learning — From Foundations to Application  
**Team:** Ahmed Alhashmi, Majed Zawbaa, Abdullah Alhamadi  
**Purpose:** Concise, evidence-backed answers to the 23 toughest questions an examiner can ask during a viva, presentation, or code review (updated for `v1.4.1`). Every team member should be able to answer all 23 without notes. Each entry gives the **Honest Answer**, **Exact Evidence (File / Table)**, and **Next Step**.

---

## Q1. "On the sealed split your baseline beats you on almost every metric. Why should anyone use TriLens?"

- **Honest Answer:** On in-distribution TON_IoT `sealed_test`, raw `HGB (same procedure)` **does** beat TriLens `v1.2.0` on macro-F1 (`0.898` vs `0.879`), unknown attacks missed (`5.2%` vs `20.9%`), benign false escalations (`0.91%` vs `3.65%`), OOD AUROC (`0.954` vs `0.946`), and expected cost S1 (`629` vs `890`). We do not hide this. TriLens's demonstrated advantages are narrower and specific:
  1. **Open-set honesty vs. max-probability baselines:** At the only true blind read (`v1.0.0`), `HGB + max-prob` misclassified **62.2%** of unseen ransomware/backdoor windows as known attack families, versus **5.7%** for TriLens (`3.0%` in `v1.2.0`).
  2. **Fewer missed known attacks:** On `sealed_test`, TriLens misses **3.6%** of known attacks vs **9.7%** for raw HGB and **13.6%** for Calibrated HGB.
  3. **Cross-network threshold transfer:** On unseen enterprise/campus captures (`CIC-IDS2017` and `UWF-ZeekData24`), **both** frozen tree baselines degrade sharply (`Calibrated HGB`: `15.9%` CIC recall and `0.6%` UWF recall despite `0.926` ranking AUROC; `Raw HGB`: `41.6%` CIC recall and `10.4%` UWF recall at `6.40%` FPR), whereas TriLens retains `88.5%` CIC recall (`2.52%` FPR) and `78.8%` micro (`59.35%` equal-weight 5-tactic macro) UWF recall (`2.17%` FPR).
  4. **Matched-FPR feasibility on `report_test`:** At the `<= 2.0%` validation cap, original normal-argmax Raw HGB is infeasible (`6.22%` test FPR floor; literal max-probability names `70.6%` of unknowns as known), and relaxing normal-argmax under the cap explodes Raw HGB leakage to **`89.9%`** (S1 `4,038`), whereas TriLens achieves `19.3%` leakage at `2.14%` test FPR (`19.3%` at `1.73%` test FPR under the `1.0%` validation cap, and `24.4%` at `0.78%` FPR under `0.5%` — lower FPR than Calibrated HGB with half the leakage).
  5. **String-borne C2 rescue:** Window-aggregate trees cannot inspect DNS/SNI/URI strings; on the controlled suspicious-string beacon challenge, removing the text model drops detection from `58%` to `2%`.
  We therefore state candidly that TriLens is **not yet superior to a tuned tree on in-distribution TON_IoT traffic**, and its case rests on open-set abstention, string inspection, and cross-network transfer.
- **Exact Evidence:** `outputs/eval/sealed_metrics.json`, `outputs/eval/v1_0_sealed_metrics.json`, `outputs/eval/cic2017_eval.json`, `outputs/eval/uwf_posthoc_localnets.json`, `outputs/eval/matched_workload.json`, `docs/final_report.md` (Tables 3a, 3b, 5b).
- **Next Step:** Run a pre-registered, one-shot blind external test on a fresh Zeek dataset (e.g., `CTU-SME-11` via `tools/convert_conn_labeled.py`), evaluating TriLens, raw HGB, and Calibrated HGB side by side at matched benign false-escalation rates.

---

## Q2. "Why is your primary cost worse than flagging everything as anomalous?"

- **Honest Answer:** On `report_test` (`n = 2,895`), `Always-Anomalous` scores S1 = `919` vs TriLens `1,050` for two mathematical reasons:
  1. **Lab prevalence + 50:1 penalty ratio:** `report_test` has `16.2%` attack windows (`468 / 2,895`). Escalating every benign window costs `1` (`2,427 × 1`), and escalating every attack costs `0.5` (`468 × 0.5`), totaling `2,661 / 2.895 = 919`. Meanwhile, missing just **58** attacks at cost `50` each contributes `2,900` (`95.4%` of TriLens's `3,040` raw cost), `53` unseen unknowns account for `87.2%`, and **`44` sparse 1–2 event unknown windows alone drive `72.4%`** (`83.0%` of missed unknowns; `49` windows at `<= 5` events in `failure_taxonomy.csv`).
  2. **Feasibility constraint:** `Always-Anomalous` has **100% benign false escalation**, violating the clinic's `<= 2.0%` false-escalation budget by `50×` (producing 12,000–24,000 alerts/day for one analyst). Under the proposal's budget-constrained comparison, `Always-Anomalous` is infeasible. Also, S1 prices a wrong family (`1.0`) barely above abstaining (`0.5`), so it barely rewards avoiding false family attributions.
- **Exact Evidence:** `outputs/eval/cost_decomposition.json`, `outputs/eval/metrics.json`, `outputs/eval/per_family_trilens.csv`, `outputs/eval/cost_sensitivity.csv`, `outputs/eval/workbook_experiments.json` (Exp #8 & #12), `docs/final_report.md` (Table 3a, Figure 4c).
- **Next Step:** Do not alter S1 retroactively; instead report budget-constrained feasibility alongside exact cost decomposition, audit the ~50 sparse 1–2 event windows by hand to verify whether they are genuine attacks or label noise, and test a sparse-window `insufficient_evidence` policy routed to multi-window host history.

---

## Q3. "Removing the text model changes nothing. Why keep a 22.7M-parameter model?"

- **Honest Answer:** On aggregate TON_IoT `report_test`, removing the text model leaves macro-F1 (`0.939` vs `0.941`), unknown attacks missed (`22.3%` vs `22.3%`), and S1 cost (`1,049` vs `1,050`) essentially unchanged, and disabling cross-view disagreement similarly leaves aggregate leakage at `22.3%` (because `173/178 = 97.2%` of held-out abstentions come from embedding distance and `0/178` from disagreement). That is a dataset-coverage limitation: TON_IoT's held-out ransomware windows have `0/26` protocol strings, and most TON_IoT attacks are volumetric rather than string-borne. We keep the 22.7M `all-MiniLM-L6-v2` encoder (an 82% reduction from `151.3M` ModernBERT) because:
  1. On string-borne threats where connection counts look normal (our controlled suspicious-string beacon benchmark and live dynamic-DNS/SQLi captures), removing text or disabling disagreement drops detection from **58% to 2%**.
  2. On the 1,430 held-out external strings, fine-tuned MiniLM achieves AUROC `0.952` (`F1 = 0.864`) vs `0.912` (`F1 = 0.729`) for character 2–5-gram logistic regression, with `2.67%` FPR on unseen CDN hash subdomains.
  3. **Honest string, counterfactual & refit audit:** Only `41.5%` of attack and `25.6%` of benign `report_test` windows carry scorable strings; all `4` verdict flips caused by text on `report_test` are benign FPs (`[tls]` has `0` benign windows, `[ua]/[uri]` has `0` natural flips vs `5.3±0.95` length-matched shuffled flips, `[dns]` has `4` vs `10.5±1.35` shuffled; `outputs/eval/workbook_experiments.json` Exp #9). A trivial shape classifier hits `79.7%` 4-way dataset-identity accuracy (`outputs/eval/text_audit.json`), **yet strictly on the sole mixed-label `hard_neg` test split (`n=230: 22 pos / 208 neg`), MiniLM achieves `0.8691` AUROC (`0.6250` AP) vs `char_ngram_lr` `0.8691` (`0.4215` AP) and `shape_lr` `0.5693` (`0.1149` AP)**. Exact Shapley values over 7-subset × 5-seed refits confirm text contributes `+48.5 pp` to beacon recall (`+0.7 pp` to TON_IoT unknown detection; note Image has `-17.5 pp` negative beacon Shapley because training lacks beacons).
- **Exact Evidence:** `outputs/eval/ablations.csv` (`A0`, `A2`, `A5`, `A11`), `outputs/eval/reasons_trilens.csv`, `outputs/eval/refit_modality_ablations.json`, `outputs/eval/text_audit.json`, `outputs/eval/workbook_experiments.json` (`exp9_natural_text_counterfactuals_and_hard_neg`), `outputs/eval/strings_table.md`, `docs/final_report.md` (Page 1, §4, Table 4).
- **Next Step:** Evaluate on an external dataset rich in real enterprise DNS/HTTP/SNI strings, and replace Stage-2 in-sample embeddings with cross-fitted out-of-fold embeddings so the fusion head does not down-weight text during training.

---

## Q4. "Your fusion head is selected at epoch 1. Was it trained at all? Why does the selection score include a confidence-based unknown detector you don't deploy?"

- **Honest Answer:** Yes, it updates for one full pass over `6,000` training windows, **but selecting epoch 1 in 4 of 5 seeds exposes two real flaws in our Stage-2 training loop** (`src/trilens/models/train.py`):
  1. **Stacking leakage:** `train_fusion()` embeds the exact same training windows that the Stage-1 connection and image encoders were fit on. Those in-sample embeddings are already overly well separated, so the fusion head fits them in epoch 1 and overfits thereafter, while down-weighting the external text encoder.
  2. **Misaligned checkpoint selection:** `_composite_selection_score()` uses `0.45 * F1 + 0.35 * MSP_OOD_AUROC + 0.20 * (1 - ECE)`, where `MSP_OOD_AUROC` measures confidence-based separation (`1 - max p`) on just `113` validation `injection` windows — even though the deployed unknown detector is Stage-1 Deep kNN! As fusion logits sharpen after epoch 1, `MSP_OOD_AUROC` collapses (e.g., seed 101: `0.937 -> 0.711`; seed 7: `0.974 -> 0.289`), forcing early stopping onto epoch 1.
  We confirmed this directly in per-epoch logs and refit ablations (`outputs/eval/refit_modality_ablations.json`), and crucially our two simple late-fusion baselines **beat** the learned Transformer fusion head on Macro-F1 (`late_fusion_logit_avg` `0.965 ± 0.007`, `late_fusion_logreg` `0.970 ± 0.008` vs refit `C+T+I` `0.924 ± 0.017`) with higher beacon recall (`62.8%` vs `36.0%`; at the 2.0% cap `logit_avg` hits `1.89%` FPR vs refit `2.13%`, and at the 1.5% cap `1.41%` vs `1.73%`), directly corroborating Du et al. (ICML 2023). Note that exploratory `late_fusion_logreg` fit logistic weights on `2,153` validation known windows; our zero-val-label fair comparison (`outputs/eval/fair_fusion_and_switch.json`) removes that label-budget confound using identical Tier-0 rules, 0-parameter fixed logit averaging, train-only logistic stacking, and an evidence-based selective switch (confirming that simpler `Connection-only + kNN` wins average TON_IoT S1 cost at lower CPU latency).
- **Exact Evidence:** `outputs/training/fusion_s{7,19,42,73,101}_epochs.csv`, `src/trilens/models/train.py` (`train_fusion`, `_composite_selection_score`), `outputs/eval/refit_modality_ablations.json`, `docs/final_report.md` (§4).
- **Next Step:** Cross-fit Stage-1 encoders across K=5 host groups to generate out-of-fold Stage-2 embeddings (Wolpert, 1992), select checkpoints on validation loss/F1 plus the *deployed* pooled-LOFO kNN OOD score, and drop the Transformer fusion head in favor of simpler late fusion if cross-fitted stacking matches it.

---

## Q5. "How many times did you look at the test sets? What did you change after each look?"

- **Honest Answer:** `outputs/test_access.jsonl` records every TON_IoT and UWF read transparently (exact 50 lines, never edited or deleted):
  - **`report_test`:** **44 reads** (6 at intermediate stage on Oct 12; 38 during Nov 23–24 development). It functioned as a development test set, not an untouched holdout.
  - **`sealed_test`:** **3 reads** — (1) **`v1.0.0` (`bd1461aaa15f`, Nov 23 04:25 UTC)** was the **only true blind read**; (2) **`v1.1.0` (`8057b3a8c570`, Nov 23 14:45 UTC)** followed audit fixes (promoting MiniLM, switching to Stage-1 kNN, adding Calibrated HGB, fixing `R2-H2`); (3) **`v1.2.0` (`86049f53f015`, Nov 24 00:40 UTC)** followed precision fixes (adding `+100` CDN hard negatives, raw-space `tau_text_high`, `R004`, DNS-row dropout, sparse-window kNN imputation).
  - **`uwf_zeekdata24`:** **3 reads** at those same three checkpoints (`v1.0.0` blind returned 21 benign / 0 attack due to upstream `local_orig=F`; post-hoc `--local-nets` ran in frozen reproduction mode).
  - **`CIC-IDS2017`:** Not logged in `test_access.jsonl` and re-run across `v1.0`–`v1.2` commits.
  - **Local reproduction log (`logs/repro_access.jsonl`, gitignored):** Records local receipt-verified frozen-reproduction reads (including historical `8` `sealed_test` — `7` `failure-taxonomy-sealed-repro` + `1` `test` — and `6` `uwf_zeekdata24` frozen replays prior to closing `failure_analysis.py`'s default `include_sealed=False` leak in `v1.4.1`; **0 new sealed or UWF reads** in `v1.4.1`). Default `just evaluate` skips `sealed_test` and `UWF-ZeekData24` completely unless explicitly opted in via `just evaluate-repro-sealed`.
  Because adaptive reuse biases holdouts (Dwork et al., 2015; Arp et al., 2022), we **refused a fourth sealed read** and relabeled every result in the report into three explicit tiers: **Tier A (Blind: `v1.0.0` sealed only)**, **Tier B (Held-out reused: `report_test`, `CIC`, `v1.1/v1.2` sealed, post-hoc `UWF`)**, and **Tier C (Validation: LOFO, host-disjoint folds, `val`)**.
- **Exact Evidence:** `outputs/test_access.jsonl`, `outputs/eval/v1_0_sealed_metrics.json`, `outputs/eval/v1_1_sealed_metrics.json`, `outputs/eval/sealed_metrics.json`, `docs/final_report.md` (§3, Tables 2 & 3a), `docs/development_timeline.md`.
- **Next Step:** Never unseal TON_IoT `sealed_test` again. Establish a new Tier A blind estimate on a fresh, pre-registered external Zeek dataset (`CTU-SME-11` or `IoT-SFC v2`) logged once in `test_access.jsonl`.

---

## Q6. "Most test windows come from hosts seen in training. What happens on a new host?"

- **Honest Answer:** In TON_IoT, holding out 8 pure-normal hosts eliminates pure-normal bridging, yet `94.5%` of `report_test` windows (`100%` of known attacks, `86.3%` of backdoor, `53.8%` of ransomware, `100%` of `normal:http`) and `87.2%` of `sealed_test` windows still come from dual-role hosts already present in `train`. Therefore, our time-ordered TON_IoT split primarily measures **future traffic from mostly seen hosts** (Saeb et al., 2017), not pure unseen-host generalization. To quantify true unseen-host behavior, we report three direct checks:
  1. **Seen-host vs. new-host stratification & host-clustered CIs** on `report_test` (`outputs/eval/forensic_audits.json`): seen hosts (`94.5%` of windows) have `14.7%` unknown leakage and `1.00%` FPR, whereas brand-new hosts (`5.5%`) jump to **`58.5%` unknown leakage and `9.40%` FPR**! Host-clustered CIs widen `1.7×–3.9×` (`[1.3%, 65.9%]` leakage), and exact Clopper–Pearson for `3/3` hosts is `[0.292, 1.000]`.
  2. **3-fold 0%-host-overlap CV inside `train+val` (5 seeds):** Full TriLens reaches `0.913 ± 0.002` macro-F1 (`3.13%` FPR, S1 `1,094`, `1-P(normal)` AUC `0.917`) vs Conn-only `0.920 ± 0.001` (`1.34%` FPR, S1 `1,092`), Calibrated HGB `0.873` (S1 `1,169`), and Raw HGB `0.794` (`6.99%` FPR) (`outputs/eval/multiseed_pipeline.json`).
  3. **100% unseen-network evaluation** on `CIC-IDS2017` (`17` hosts) and `UWF-ZeekData24` (`91` hosts), where benign FPR rises to `2.52%` / `2.17%` and unfamiliar services trigger `ood_knn` escalations.
- **Exact Evidence:** `docs/data_card.md` (§3), `outputs/data/host_family_matrix.csv`, `outputs/eval/forensic_audits.json` (`H1_seen_vs_new_hosts_and_host_cis`), `outputs/eval/multiseed_pipeline.json` (`host_disjoint_full_system_h2`), `outputs/eval/cic2017_eval.json`, `outputs/eval/uwf_posthoc_localnets.json`.
- **Next Step:** Pair onboarding `trilens calibrate-site` with site-local benign kNN adaptation (tested cleanly on a fresh external network) so new benign hosts do not inflate OOD false escalations.

---

## Q7. "Your threshold theta has an interval of 0.03–0.97. How was it chosen, and does it matter?"

- **Honest Answer:** The benign acceptance threshold `theta` (`P(normal) >= theta`) is selected on the pooled 5-fold LOFO validation set (`n = 332` unseen windows across 6 families). Its wide cluster-bootstrap 95% interval `[0.034, 0.974]` proves that **validation cost is nearly flat in `theta`**, meaning `theta` is not statistically identified on our data — its released value (`0.50`) is simply the neutral midpoint of the grid (and `tau_m = 0.95`, `tau_text_high = 0.90`, `beta_text = 0.50` are likewise round/default operating points). Why doesn't `theta` move cost much? Because calibrated `P(normal)` is bimodal (concentrated near `0` or `1`) and **Stage-1 Deep kNN (`lambda_ood = 0.260`, CI `[0.184, 0.340]`) plus `argmax(P_fused) == 0` do almost all the open-set gating** before `theta` is ever binding. We verified this directly with threshold-stability curves and 4-family-to-1-family LOFO transfer spreads (`outputs/eval/forensic_audits.json`).
- **Exact Evidence:** `outputs/eval/lofo_gate_g1.json` (`threshold_cis`), `outputs/eval/forensic_audits.json` (`H5_threshold_stability_and_lofo_transfer`), `outputs/eval/reasons_trilens.csv`, `docs/final_report.md` (§5).
- **Next Step:** Treat `theta = 0.50` explicitly as a fixed neutral default rather than a tuned parameter, and calibrate abstention thresholds on known-benign data for a guaranteed false-escalation rate via split conformal calibration (Angelopoulos & Bates, 2023).

---

## Q8. "Inverse-frequency cross-entropy had higher validation F1. Why did you choose logit-adjusted CE with SupCon?"

- **Honest Answer:** In our matched-epoch single-seed connection sweep (`experiments/sweeps/conn_ofat.json`, seed 101), inverse-frequency CE (`loss_inv_freq_ce`) beat Logit-Adjusted CE (`tau_la = 1.0`) + SupCon (`0.1`) on validation macro-F1 (`0.9898` vs `0.9745`), post-calibration validation ECE (`0.0011` vs `0.0028`), and validation Deep kNN AUROC (`0.9848` vs `0.9732`). We state that candidly rather than rationalizing it away. Why was Logit-Adjusted CE + SupCon kept as the release anchor?
  1. **Pre-selected calibration & loss design:** In intermediate `v0.2.0rc1`, `59.4×` class weights broke naive temperature scaling (`0.020 -> 0.037` test ECE), so we pre-selected Logit Adjustment (Menon et al., ICLR 2021) for clean analytical prior recovery (`z_adj = z + tau_la * log(pi)`). Note that on a single seed (`101`), the `0.0153` F1 gap (`0.9898 - 0.9745`) is roughly **1×** the true 5-seed connection validation SD (`0.0133` pop / `0.0149` sample from `outputs/training/conn_s*_epochs.csv`), NOT negligible; raw validation losses across weighted vs logit-adjusted objectives are on incomparable scales and are not cited as justification.
  2. **Contrastive representation gain:** Removing SupCon (`loss_nosupcon`) dropped validation macro-F1 (`0.9745 -> 0.9413`) and collapsed validation Deep kNN unknown AUROC by `12.2 points` (`0.9732 -> 0.8508`).
  3. **Open candidate:** Because `loss_inv_freq_ce` (with exact `-log(w)` prior recovery) was only swept on seed 101 and never evaluated across all 5 seeds or held-out families, it remains a strong candidate for future multi-seed evaluation.
- **Exact Evidence:** `experiments/sweeps/conn_ofat.json`, `outputs/eval/forensic_audits.json` (`conn_ofat_loss_justification`), `docs/decisions.md` (`D-CAL-PRIOR`), `docs/final_report.md` (§4).
- **Next Step:** Compare inverse-frequency CE (with exact `-log(w)` prior recovery) against Logit-Adjusted CE + SupCon across all 5 seeds on validation macro-F1, NLL, and pooled-LOFO kNN OOD AUROC before finalizing any future model revision.

---

## Q9. "ECE is 0.005, but almost every item is in the top bin. What does that number actually tell us?"

- **Honest Answer:** A headline equal-width ECE of `0.0052` (down from `0.3422` raw) confirms that prior recovery + L2 Bias+Temperature scaling removed massive systematic under-confidence on easy cases, **but it tells us very little about rare or uncertain windows** because ~98–99% of `report_test` known-class items fall into the top `[0.933, 1.0]` confidence bin, where average accuracy matches average confidence. That is why we supplement equal-width ECE with:
  1. **Equal-mass (adaptive) ECE** (`0.0086` on `report_test`) and **class-wise ECE**, **NLL**, and **Brier score** (`outputs/eval/forensic_audits.json`), which penalize confident mistakes and minority-class miscalibration.
  2. **Per-bin counts** on our reliability diagram (Figure 4a) so the reader immediately sees the bin concentration.
  3. **Unknown-window confidence distribution** and **under-shift calibration on `CIC-IDS2017`**, confirming Ovadia et al. (2019)'s warning that post-hoc calibration degrades under network shift.
  4. **Separated UI/schema confidence semantics:** `class_probability` (covered by ECE), `review_priority` (uncalibrated deferral urgency), and `rule_evidence` (deterministic signature match) are no longer conflated.
- **Exact Evidence:** `outputs/eval/metrics.json`, `outputs/eval/calibration_bins_after.csv`, `outputs/eval/forensic_audits.json` (`H6_deeper_calibration`), `docs/final_report.md` (§5, Figure 4a).
- **Next Step:** Monitor calibration drift online via confirmed analyst feedback records (`outputs/feedback/feedback.jsonl`) and re-fit temperature/bias per deployment site once sufficient verified benign/attack windows accumulate.

---

## Q10. "An admin runs this on a network with public IP addresses. What happens?"

- **Honest Answer:** We learned this the hard way during our `v1.0.0` blind UWF-ZeekData24 read: when UWF's Zeek sensor omitted its campus `143.88.0.0/16` range from `Site::local_nets`, `95,849 / 95,871` rows arrived with `local_orig=F, local_resp=F`, leaving only 21 RFC 1918 benign windows and silently dropping all campus attacks. Since `v1.3.0` (`v1.4.0` hardened), we guard this explicitly (`H11`):
  1. `trilens predict` and `just predict` now compute `local_host_coverage` (fraction of `conn` rows with an identified internal originator) and record `local_host_coverage` and `local_net_warning` in `summary.json`.
  2. If `0` local host-windows match on a non-empty `conn.log` (e.g., public university IPs with `local_orig=F`), TriLens **refuses to silently return zero alerts** and instead emits a structured `cannot_assess` verdict telling the admin exactly what happened and how to fix it (`pass --local-nets <CIDR>` or `LOCAL_NETS=<CIDR>`).
  3. Passing `--local-nets 143.88.0.0/16` (CLI or Streamlit UI override) cleanly forces local-host attribution and scores the public-IP network without touching model weights.
- **Exact Evidence:** `src/trilens/pipeline/demo.py`, `src/trilens/data/windows.py`, `tests/test_instructor_gauntlet.py`, `outputs/eval/v1_0_uwf_metrics.json`, `outputs/eval/uwf_posthoc_localnets.json`, `docs/decisions.md` (`D-UWF-POSTHOC`).
- **Next Step:** Validate `--local-nets` + automatic `/16`/`/48` CIDR suggestions (`_suggest_cidr_hint` in `demo.py`, now also pseudonymized when `--pseudonymize-ips` is active) against real multi-subnet campus/clinic sensors beyond UWF.

---

## Q11. "Why 5-minute windows and 256 events? What happens in a busy window?"

- **Honest Answer:** Five-minute host-windows match the clinic triage cadence (short enough to isolate an incident before lateral movement, long enough to capture multi-step scans and 90-second beacons). Because flood attacks in TON_IoT reach `381,943` events in 5 minutes (`outputs/data/count_table.csv`), `ConnTransformer` caps sequence length at **256 evenly spaced events** to keep CPU latency under `20 ms`, while `TrafficImageCNN` (Modality 3) renders its 2D raster and 1-second rate/byte series from **100% of raw rows before subsampling** and passes the true event count as a context feature.
  **Where this breaks (honest failure mode):** In Robustness test `R4` (`+5,000` injected benign background events), evenly spaced 256-event subsampling drowns sparse attack events inside benign noise, dropping known macro-F1 to **`0.210`**. This is a genuine architectural limitation for very busy hosts (e.g., NAT gateways or shared proxy servers).
- **Exact Evidence:** `outputs/data/count_table.csv`, `outputs/eval/robustness.csv` (`R4`), `src/trilens/data/windows.py`, `docs/decisions.md` (`D-MAX-EVENTS`), `docs/final_report.md` (§5, Figure 5a).
- **Next Step:** Replace uniform subsampling with **rarity-preserving event sampling** (keep every rare `(dest_port, service, conn_state)` tuple first and subsample only repeated frequent background events, or aggregate per-destination tokens with multiplicity counts).

---

## Q12. "Show me that the image CNN learns periodicity."

- **Honest Answer:** **It does not — and Probe X2 proves that directly.** On 30 controlled pairs of 90±4-second periodic beacons vs. rate- and byte-matched random Poisson traffic (`outputs/eval/probes.json`), the deterministic signal-processing features in Branch B isolate periodicity cleanly (**90s-lag autocorrelation band AUROC = `0.973`**, peak autocorrelation AUROC = `0.863`, and Tier-1 periodicity bypass fires on `100%` of beacons). However, the **learned `TrafficImageCNN` weights score AUROC `0.219` (inverted)**, and end-to-end escalation does not separate periodic from random beacons (`86.7%` periodic vs `90.0%` random). Why? Because TON_IoT's 5 known training attack families (`scanning`, `dos`, `ddos`, `password`, `xss`) contain virtually no periodic C2 beacons, so supervised training never taught the CNN to associate periodicity with maliciousness.
- **Exact Evidence:** `outputs/eval/probes.json` (`X2`), `docs/final_report.md` (§7, Table 6a).
- **Next Step:** Rather than expecting an unguided CNN to invent beacon detection from volumetric training data, feed explicit per-`(src, dst)` inter-arrival regularity features (inter-arrival MAD/skew, byte regularity, Lomb–Scargle peak power, autocorrelation peak — like RITA) into the connection encoder and evaluate against RITA as a dedicated beacon baseline.

---

## Q13. "Explain logit adjustment, prior recovery and temperature scaling in your own words."

- **Honest Answer:** In TON_IoT training data, `normal` windows outnumber rare attack classes like `xss` by roughly `60:1`.
  1. **Logit adjustment during training (Menon et al., 2021):** Before computing cross-entropy, we add `tau_la * log(pi_k)` to each class logit (`pi_k` is the training class frequency). Because rare classes have more negative `log(pi_k)`, the model must push their raw logits much higher to avoid loss — giving balanced class boundaries without unstable `60×` sample-weight gradients.
  2. **Prior recovery at inference:** Because the trained logits `z` reflect a balanced (uniform-prior) decision boundary, running softmax directly on `z` produces severely over-estimated attack probabilities (raw `fusion` ECE = `0.3422`). Adding `tau_la * log(pi_k)` back (`z_adj = z + tau_la * log(pi)`) analytically restores the true data prior (dropping `fusion` ECE `0.3422 -> 0.0190` before any fitting!). For weighted baselines (`w_k`), the exact analogue is subtracting `log(w_k)`.
  3. **L2 Bias + Temperature scaling:** On validation data, we then fit one scalar temperature `T` (which softens or sharpens all logits uniformly without changing top-1 ranking) plus a tiny L2-regularized zero-sum class bias `b` (`lambda_b = 0.01`), guarded by 5-fold host×hour cluster-CV so calibration is accepted only if both CV-ECE and CV-NLL improve. That takes `fusion` ECE from `0.0190` to `0.0052`.
- **Exact Evidence:** `src/trilens/models/ssl.py` (`logit_adjusted_ce`), `src/trilens/evaluation/calibration.py`, `tests/test_calibration.py` (synthetic Bayes recovery test), `outputs/eval/metrics.json`, `docs/decisions.md` (`D-CAL-PRIOR`).
- **Next Step:** Add per-site recalibration support when local attack prevalence or benign service mix differs sharply from lab data.

---

## Q14. "Explain Deep kNN OOD detection and why you discount sparse windows. What does that cost you?"

- **Honest Answer:** After Stage-1 encoders freeze, we take every training window's L2-normalized `ConnTransformer` embedding (`256`-d) and `TrafficImageCNN` embedding (`256`-d), concatenate them into a `512`-d vector, and store them in a reference bank (excluding text embeddings so DNS/TLS blackouts cannot trigger spurious OOD spikes). At inference, we compute the cosine distance from a test window to its `k = 20`-th nearest training neighbor; if that distance exceeds `lambda_ood = 0.260`, TriLens abstains as `anomalous (ood_knn)`.
  **Why we discount sparse windows (`n_events < 3`):** A window with 1 or 2 connections produces an almost empty 2D traffic raster (`3×60×32`) and no meaningful inter-arrival distribution, which caused spurious image-half distance spikes on routine 1-packet benign hosts (`2.39%` benign OOD FPR). Setting `cos_img := 1.0` (`0.5 * d_conn` on the connection half alone) for `n_events < 3` cut benign OOD FPR from `2.39%` down to `0.49%`.
  **Exact cost & non-sealed mitigations (`Exp #8` & 2-stratum OOD):** Halving the effective distance for 1–2 event windows drops sparse unknown-attack `ood_knn` recall to **`0 / 55`**, causing `44` missed 1–2 event unknown windows (`72.4%` of total S1 expected cost; `49` `<= 5`-event `low_event_stealth` windows on `report_test` and `50` on `sealed_test`). Two non-sealed audits quantify the fix: (a) 2-stratum val-capped OOD (`<3` ev 256-d Conn `0.3891`, `>=3` ev 512-d `0.0844`) trims `report_test` S1 `1,050 -> 959` (`forensic_audits.json::sparse_discount_ablation`); (b) strictly causal **24-hour same-host history** (`workbook_experiments.json::exp8_causal_same_host_sparse_history`) recovers **`40/55`** total sparse unknowns (`51` backdoor + `4` ransomware; **`30m=0`, `2h=0`** under the OOD-threshold rule; concentrated on 2 hosts `192.168.1.33`/`.37`) with only `+4` benign FPs (`1.57%` FPR), slashing S1 **`1,050 -> 350`** vs `1.7` under a 50-seed shuffled-host control.
- **Exact Evidence:** `src/trilens/models/ood.py` (lines 107–127), `outputs/eval/cost_decomposition.json`, `outputs/eval/forensic_audits.json` (`sparse_discount_ablation`), `outputs/eval/workbook_experiments.json` (`exp8_causal_same_host_sparse_history`), `outputs/eval/failure_taxonomy.csv`, `docs/final_report.md` (§5, §7, Figure 4c).
- **Next Step:** First audit those ~50 sparse windows by hand (confirming whether 1–2 events even carry enough evidence for a human analyst); then replace the hard `0.5×` discount with either a dedicated `insufficient_evidence` tier routed to multi-window host history or stratum-specific (Mondrian) conformal thresholds (`<3`, `3–20`, `>20` events).

---

## Q15. "What is the base-rate problem in your deployment, and how many alerts per day would Mariam get?"

- **Honest Answer:** By Bayes' rule (Axelsson, 2000), alert precision depends critically on true attack prevalence `p`: `Precision = (TPR × p) / (TPR × p + FPR × (1 - p))`. Using TriLens's `report_test` detection rate (`87.6%`) and benign escalation rate (`1.40%`):
  - At `16.2%` lab prevalence (`report_test`): precision is **`92.3%`**.
  - At `1.0%` prevalence (busy incident day): precision drops to **`38.7%`**.
  - At `0.1%` prevalence (realistic quiet clinic): precision collapses to **`5.9%`** (~16 false alarms per true attack!).
  **Daily alert volume for Mariam's 250-host clinic:**
  - Full 8-hour shift (`250 hosts × 8h × 12 windows/h = 24,000 windows/day`; **`12,000` active windows/day at 50% host occupancy**, or `1,500` on a quiet off-hours shift).
  - At `1.40%` `report_test` FPR: **~168 false escalations/day** at 12,000 windows (or **~336/day** at 24,000 windows; ~21/day at 1,500 windows).
  - At `3.65%` `sealed_test` FPR: **~438 false escalations/day** at 12,000 windows (~876/day at 24,000) — completely unsustainable for one Tier-1 admin without triage compression!
  - **What mitigates this in practice (exact denominators & Exp #3 queue simulation):** Grouping alerts by **host × hour** cuts **all escalated alerts** `4.44×` on `report_test` (`444 -> 100` tickets, mostly collapsing repeated attack windows) while trimming **benign false escalations only `1.06×`** (`34 -> 32` tickets on `report_test`; `150 -> 107` on `CIC-IDS2017`). At 2 min/review, `168–438` benign alerts/shift equals **5.6–14.6 hours/day** — exceeding Mariam's 60-minute shift budget (`K = 30` reviews) without onboarding. Under a realistic **`K = 30` shift queue** (`workbook_experiments.json::exp3_analyst_queue_simulation`) on `report_test` `anomalous_only` (`22` unknown episodes), FIFO catches **`0/22`** (`44 min` wasted on benign FPs) vs `review_priority` **`12/22`** (`0` FPs) vs **`host_hour_episode_priority` `19/22` (`86.4%`)** (`22/22` attack episodes, TTFR `4.0 min`; on CIC `all_escalated`, `12` vs `0` FIFO attack episodes). Crucially, on `report_test` `all_escalated` (`27` unknown episodes competing with high-confidence `malicious` alerts), raw priority starves unknowns (`0/27` window / `2/27` episode), whereas `v1.4.1`'s **50% reserved-unknown-lane policy** (`reserved_unknown_lane_episode_priority`) reserves half of shift slots for `anomalous` deferrals so known alerts cannot starve unseen attacks. Because **`~50%` of benign false escalations concentrate on just the top 3 hosts** (`52.9%` `report_test`, `49.3%` `CIC`), onboarding `trilens calibrate-site`, native UI host×hour rollup, and allowlisting vetted clinic servers (`A001`) remain essential (`outputs/eval/clinic_prevalence_sensitivity.csv`).
- **Exact Evidence:** `outputs/eval/forensic_audits.json` (`H7_base_rate_and_host_hour_grouping`), `outputs/eval/workbook_experiments.json` (`exp3_analyst_queue_simulation`), `outputs/eval/metrics.json`, `outputs/eval/sealed_metrics.json`, `docs/final_report.md` (§8).
- **Next Step:** Validate our native Streamlit host×hour alert rollup (`build_host_hour_rollup` in `ui/app.py`) and reserved-unknown-lane shift queue with human volunteers in `TRILENS-STUDY-01`, and measure post-onboarding FPR reduction after `calibrate-site` on real clinic-like benign traffic.

---

## Q16. "Who is harmed when the system is wrong, and how does the design limit that harm?"

- **Honest Answer:** Two distinct stakeholder groups face asymmetric clinical harms:
  1. **Missed attacks (false negatives — especially unknown ransomware or direct-IP exfiltration):** Harm falls on **patients and the clinic** via EHR outage, delayed care, and HIPAA/PHI breach. TriLens limits this harm through asymmetric `50:1` cost tuning, Tier-1 recall safeguards (bypassing uncached strings, high periodicity, and direct-IP uploads), and open-world abstention (`anomalous`) rather than forcing unfamiliar traffic into `normal`.
  2. **False alarms (especially false `malicious` verdicts on clinical devices):** Harm falls on **Mariam (alert fatigue causing missed real alerts)** and **patients (if an over-confident `malicious` verdict leads staff to isolate a Windows Update or imaging workstation mid-shift)**. TriLens limits this harm by: (a) **prohibiting automated inline blocking** (advisory triage only); (b) routing uncertain/unfamiliar traffic to `anomalous` rather than inventing a known attack family (`3.0%` hallucination rate vs `62.2%` for raw HGB+max-prob); (c) separating `class_probability`, `review_priority`, and deterministic `rule_evidence` in the UI; (d) surfacing plain-English summaries, counterfactuals, and ATT&CK techniques for verification; and (e) emitting `cannot_assess` with guidance on malformed or misconfigured logs instead of guessing.
  Additionally, because academic weights use non-commercial Tranco (`4672X`) and academic TON_IoT, commercial clinical deployment requires retraining on licensed enterprise telemetry (`NOTICE`).
- **Exact Evidence:** `docs/final_report.md` (§8), `NOTICE`, `src/trilens/pipeline/verdict.py`, `src/trilens/ui/app.py`.
- **Next Step:** Run the blinded human-factors study (`TRILENS-STUDY-01`) specifically measuring automation bias — incorrect acceptance of wrong model verdicts vs. correct human overrides (Buçinca et al., 2021).

---

## Q17. "Who wrote what? Walk me through your git history and your development timeline."

- **Honest Answer:** We document this openly in `docs/development_timeline.md` rather than hiding it:
  - Proposal and intermediate stage (`v0.2.0rc1`) ran through **12 October 2026**, proven by committed Oct 12 TensorBoard event logs (`outputs/training/tensorboard/{conn,text}/events.out.tfevents.*`), Oct 12 lines 1–6 of `outputs/test_access.jsonl`, and intermediate reports.
  - Because the intermediate handoff archive (`trilens_intermediate.zip`) had no `.git` folder, final-stage work initialized a fresh git repository on **23 November 2026** (`cdbb8d7`) under a shared `TriLens Team` identity, producing 92 commits through `v1.2.1-submission` (`d7c3905`), 101 commits through `v1.3.0-submission` (`a89b771`), 107 commits through `v1.4.0-submission` (`3f61ae1`), and zero-unseal audit commits through **`v1.4.1-submission`**, plus 109 final-stage TensorBoard event files and complete per-epoch CSVs. We did **not** rewrite or backdate any commits.
  - Also disclose proactively that committed `outputs/test_access.jsonl` stays frozen at exact **50 lines** (SHA-256 `C399443B...8C8`; 0 new sealed or UWF reads since `v1.2.0`), while gitignored local `logs/repro_access.jsonl` records local receipt-verified replays (including historical `8` sealed and `6` UWF replays before `failure_analysis.py` was locked to `include_sealed=False` in `v1.4.1`, with opt-in `just evaluate-repro-sealed`).
  - Responsibility splits across three tracks (detailed in `docs/development_timeline.md` §4): **Ahmed Alhashmi** (Data, splits, governance, evaluation audits), **Majed Zawbaa** (Models, calibration, OOD, ablations, probes), and **Abdullah Alhamadi** (Triage rules, UI/CLI, monitoring, handoff, final report), with real-name commits used for final human verification and sign-off.
- **Exact Evidence:** `docs/development_timeline.md`, `outputs/training/tensorboard/`, `experiments/tensorboard/`, `outputs/test_access.jsonl`, `git log`.
- **Next Step:** Complete individual real-name sign-off commits and verify `tools/handoff/p0_student_wizard.py` before packaging the submission tag.

---

## Q18. "Which parts did AI write, and how did you check them?"

- **Honest Answer:** AI coding assistance wrote substantial Python implementation code across `src/trilens/` and `tools/`, automated pytest suites, diagnostic audit scripts, structured review plans, and initial report drafts (`docs/development_timeline.md` §3). We explicitly chose **not** to understate this as "minor prose editing."
  **How we verified every piece:**
  1. **Zero hand-typed report numbers:** `tools/report/fill.py --final` injects every metric programmatically from `outputs/` and `experiments/`, enforced by `tests/test_presubmit.py::test_report_numbers_match_outputs`.
  2. **Programmatic invariant guards:** `just params` checks live instantiated parameter counts (`0` stubs); `Ledger.require()` enforces the `10,000`-item cap in code (`outputs/ledger.json`); `tests/test_splits.py` asserts `0` collisions across all 15 window pairs and 3 string pairs; `tests/test_calibration.py` tests analytical Bayes recovery on synthetic data; `tests/test_instructor_gauntlet.py` tests realistic unseen Zeek edge cases.
  3. **Skeptical adversarial checking:** Rather than accepting flattering metrics, we surfaced and fixed bugs that inflated earlier results (e.g., prior-shift calibration sign bug, `A6c` energy logit inversion, `R1`/`R5` subsampling cliff, masking vs. refit ablation bias, stale headers, and contradictory A1 prose) and checked every claim directly against raw JSON/CSV artifacts.
- **Exact Evidence:** `docs/development_timeline.md` (§3), `tests/test_presubmit.py`, `tests/test_splits.py`, `tests/test_calibration.py`, `docs/redteam_verification_log.md`.
- **Next Step:** Ensure every team member independently reviews and runs the full `just evaluate` + `just test` + `just presubmit` pipeline on a clean checkout and can walk through any module in `src/trilens/` live.

---

## Q19. "How would the feedback records actually be used for retraining?"

- **Honest Answer:** Every analyst `Confirm / Reject / Relabel` click writes a strict Pydantic `FeedbackRecord` (anonymized reviewer ID `V1–V5`, `window_id`, `verdict_id`, action, optional corrected family, timestamp, max-500-char note) to `outputs/feedback/feedback.jsonl`.
  **How bounded retraining works (`src/trilens/pipeline/feedback.py`, `just feedback-retrain`):**
  1. **Ledger-bounded reservoir:** Feedback labels enter a dedicated `feedback_reservoir` pool capped at `<= 400` items (keeping total supervised items `9,050 + 400 = 9,450 <= 9,500`, below the 10k hard cap).
  2. **Frozen-embedding adaptation (no catastrophic forgetting):** Rather than full-network retraining on a handful of labels, `just feedback-retrain` extracts real frozen `256`-d TriLens fused embeddings (`z_fused`) for confirmed/relabeled windows and fits an L2-regularized logistic calibration head over those embeddings (`loss 0.6931 -> 0.2552` on our 10-record dry-run, 3-fold stratified CV OOF loss `0.6931 -> 0.2845`, `88.5%` OOF accuracy, simulated ledger `9,060 / 10,000`), leaving `checkpoints/release/` untouched (`release_checkpoints_mutated = false`).
  3. **Safety gates before promotion:** `v1.4.1` enforces an apples-to-apples held-out benign-FPR regression gate on 200 disjoint `val` benign windows (`shadow_combined` vs frozen baseline `delta <= +0.5%`, `shadow_promotion_allowed`) alongside 3-fold CV loss reduction before shadow promotion — never auto-promoting from a single analyst click.
- **Exact Evidence:** `src/trilens/pipeline/feedback.py`, `outputs/feedback/sample_feedback.jsonl`, `outputs/feedback/retrain_simulation.json`, `tests/test_monitoring.py`, `tests/test_v141_upgrades.py`.
- **Next Step:** Require a minimum confirmed-feedback batch threshold and site-local known-family F1 regression check alongside the benign-FPR gate before promoting a shadow head in production.

---

## Q20. "If you had two more weeks, what would you do, and why that first?"

- **Honest Answer:** Following strict scientific priority (fix evidence before adding model complexity):
  1. **Days 1–2 — Execute the two remaining human/hardware gates (`C7`, `H10`):** Run `tools/handoff/mac_clean_run.sh` on a physical Apple Silicon Mac from a clean tag checkout, and run the pre-registered blinded mini-study (`TRILENS-STUDY-01`, `N = 5` IT-literate volunteers) to replace `[NOT RUN]` with real empirical data.
  2. **Days 3–5 — Pre-registered, one-shot blind external benchmark (`H9`):** Freeze a pre-registration for `CTU-SME-11` (3–4 archives via `tools/convert_conn_labeled.py`, pre-registered label map & local CIDRs), run our exact submitted model once alongside raw HGB and Calibrated HGB, and log that single run as a clean **Tier A** generalization benchmark.
  3. **Days 6–8 — Human label audit of the ~50 sparse leaked windows (`H3`) + sparse-window policy (`M1`):** Have two team members independently inspect the 49–50 leaked 1–2 event windows (reporting Cohen's kappa) to verify whether they are genuine stealth attacks or TON_IoT label artifacts; if genuine, introduce a sparse `insufficient_evidence` tier routed to multi-window host aggregation (`M2`, rolling 1-hour host history) and Mondrian conformal OOD thresholds.
  4. **Days 9–12 — Fix Stage-2 stacking leakage (`C3` step 3) & explicit beacon features (`M3`) / rarity-preserving sampling (`M4`):** Cross-fit Stage-1 encoders across 5 host groups for Stage-2 training (or adopt simpler late fusion if it matches), add explicit per-`(src, dst)` periodicity/beacon features to address Probe X2, and replace uniform 256-event subsampling with rarity-preserving sampling to fix Robustness `R4` (`F1 = 0.210`). Every upgrade would follow our strict validation-only 5-seed protocol before a single external test.
- **Exact Evidence:** `docs/final_report.md` (§8), `tools/handoff/`, `tools/convert_conn_labeled.py`, `outputs/eval/cost_decomposition.json`, `outputs/eval/probes.json` (`X2`), `outputs/eval/robustness.csv` (`R4`).
- **Next Step:** Lock the submission tag cleanly now, execute Steps 1–2 on real hardware/volunteers before deadline if feasible, and keep all model changes behind the strict validation-first protocol.

---

## Q21. "[B2] What happens if an attacker does a direct-IP upload AND makes one benign DNS query in the same 5-minute window?"

- **Honest Answer:** This is a **known residual bypass** on the frozen `v1.2.0` weights that we verified live and refuse to paper over. Our Tier-1 outbound-upload bypass (`detect_outbound_upload_nodns`) fires only when a window has **zero** DNS records (`has_dns == 0`) alongside large asymmetric outbound bytes (`orig_bytes >= 100 KB`, `orig / (orig + resp) >= 0.80`). Adding a single benign DNS query sets `has_dns = 1`, disabling that Tier-1 bypass. Worse, if the window has only 1–2 flows (`n_events < 3`), our sparse `0.5×` kNN discount also weakens Stage-2 OOD distance, allowing the exfiltration to clear as `normal`.
- **Exact Evidence:** `src/trilens/models/tier1.py` (`detect_outbound_upload_nodns`), `src/trilens/models/ood.py` (sparse `0.5×` discount), `docs/redteam_verification_log.md` (Round 10 `[B2]`).
- **Next Step:** In post-submission retraining (`v2.0-research`), check per-flow destination IP resolution (whether the specific `resp_h` of the large outbound transfer was ever resolved by a prior DNS response) rather than a window-wide `has_dns == 0` flag, and route sparse windows to causal same-host history.

---

## Q22. "[C2] Why does a routine admin `curl/7.88.1` healthcheck trigger a text false positive?"

- **Honest Answer:** Live adversarial testing confirmed that our fine-tuned `all-MiniLM-L6-v2` string model scores `[ua] curl/7.88.1` with high malicious probability (`>= 0.90`), triggering a `views_disagree` false escalation on an otherwise normal workstation window. Why? Because `mthcht/awesome-lists` suspicious-UA training strings and Probe `X3` minimal pairs (`mean_p_benign = 0.407`, `PARTIAL` status in `v1.4.1`) disproportionately associate CLI HTTP clients (`curl`, `wget`, Python `requests`) with automated exploit scripts while under-representing benign sysadmin healthchecks. We did **not** hide this behind a fragile `curl` allowlist rule, because real attackers also use `curl` for payload staging.
- **Exact Evidence:** `outputs/eval/probes.json` (`X3` `PARTIAL` with explicit `benign_fpr_at_0_5` and `benign_fpr_at_tau_text_high`), `outputs/eval/text_audit.json`, `configs/rules.toml` (intentionally no `curl` allowlist).
- **Next Step:** Site onboarding (`trilens calibrate-site DIR`) adds verified benign site strings to the Tier-1 benign string cache without mutating weights; in post-submission retraining, expand `hard_neg_strings` with realistic benign CLI/monitoring User-Agents (`curl`, `Prometheus`, `kube-probe`, `HealthChecker`).

---

## Q23. "[NEW-1 / NEW-3] Your Tier-0 rules flagged `HydraSync-BackupAgent/2.1` as brute-force and downgraded `Nikto + sqlmap` to scanning. How did you fix that?"

- **Honest Answer:** Both were real bugs caught during live adversarial testing of `v1.4.0` and fixed cleanly in **`v1.4.1`** without touching frozen model weights:
  1. **`[NEW-1]` `"HydraSync-BackupAgent/2.1"` FP:** Previously `R001`–`R003` used raw substring `match_mode = "contains"`, so `"hydra"` matched inside `"HydraSync"`. In `v1.4.1`, `src/trilens/pipeline/rules.py` implements alphanumeric token-boundary matching (`match_mode = "token"`, regex `(?<![a-z0-9])<pat>(?![a-z0-9])`) for `R001`–`R003`, eliminating the `"HydraSync-BackupAgent/2.1"` false positive while still catching genuine `Hydra/9.4`, `THC-Hydra`, `Hydra v9.1`, `sqlmap/1.7`, `Nikto/2.1.6`, and `Nmap Scripting Engine`. (`R004` stays `contains` so embedded `%00`/`\x00` null bytes inside URIs still fire.)
  2. **`[NEW-3]` `Nikto + sqlmap` severity downgrade:** Previously `rules.match()` sorted hits by ascending rule ID (`R001` before `R003`), causing a window with both `Nikto` and `sqlmap` to report `scanning` (`TA0043`) instead of `injection` (`TA0001`). In `v1.4.1`, `rules.match()` sorts malicious hits by explicit severity (`R004` null-byte `40` > `R003` injection `30` > `R002` password `20` > `R001` scanning `10`, with allowlist `normal` always first), so `Nikto + sqlmap` reports `injection` (`TA0001 Initial Access`) while preserving both `["R003", "R001"]` in `rule_ids`.
- **Exact Evidence:** `src/trilens/pipeline/rules.py`, `configs/rules.toml`, `tests/test_v141_upgrades.py`.
- **Next Step:** Maintain token-boundary + severity regression tests on every future Tier-0 rule addition.

---

## Quick Viva Lookup: Non-Sealed Workbook Experiments (`outputs/eval/workbook_experiments.json`)

| Workbook Exp | JSON Key | Key Result (0 Sealed Reads) |
|---|---|---|
| **Exp #3** Analyst Queue (`K=30`) | `exp3_analyst_queue_simulation` | `report_test` `anomalous_only`: FIFO `0/22` unknown episodes (`44 m` FPs) vs `review_priority` `12/22` (`0` FPs) vs `host_hour_episode_priority` **`19/22` (`86.4%`)**; on `all_escalated` (`27` unk), raw priority starves unknowns (`0/27` win, `2/27` ep) while **`reserved_unknown_lane_episode_priority`** rescues **`10/27`** unknowns via 50% reserved anomalous lane; CIC `all_escalated`: `12` vs `0` FIFO attack episodes |
| **Exp #8** Causal Host History | `exp8_causal_same_host_sparse_history` | `24h` causal same-host OOD history recovers **`40/55`** total sparse unknowns (`51` backdoor + `4` ransomware; `30m=0`, `2h=0`; 2-host concentration `.33`/`.37`; `+4` FPs, `1.57%` FPR), cutting S1 **`1,050 -> 350`** vs `1.68 ± 5.78` 50-seed shuffled-host control |
| **Exp #9** Text Counterfactuals & `hard_neg` | `exp9_natural_text_counterfactuals_and_hard_neg` | `replay_exact_match_rate=1.0`; `[tls]` 0 benign, `[ua]/[uri]` 0 natural vs `5.3` shuffled flips, `[dns]` 4 vs `10.5`; on sole mixed-label `hard_neg` test (`n=230`), MiniLM **`0.8691` AUROC / `0.6250` AP** vs `char_ngram_lr` `0.8691`/`0.4215` & `shape_lr` `0.5693`/`0.1149` |
| **Exp #12** Faithfulness & 42-Cell Frontier | `exp12_explanation_faithfulness_and_cost_frontier` | **100%** reason attribution & **100%** specificity (`80%` unique `views_disagree` necessity, `7.3%` `ood_knn`, `0%` redundant rules/Tier-1); beats Cal-HGB & relaxed Raw HGB in **`42/42`** cells (Conn-only leads static dev cells at `4%` vs `60%` beacon recall; infeasible Raw HGB leads `30/42` at `6.3%` FPR) |

---

## Live 5-Minute Defense Script (Professor-Selected Case)

| Time | Action to Run Live | What the Examiner Verifies |
|---|---|---|
| **0:00–0:40** | Open `outputs/eval/build_manifest.json` and `outputs/eval/sealed_receipt.json` on the tested Mac; state the exact `v1.4.1` tag, frozen `v1.2.0` weight hashes, and primary target/baseline. | Report tables and running CLI/UI share identical model weights, thresholds, and evaluation split IDs. |
| **0:40–1:40** | Invite the examiner to pick any blinded capture from `samples/study_cases/` (or supply their own Zeek folder). Run `uv run --locked trilens predict <DIR> --out <TMP>` and inspect `manifest.json` and `verdicts.jsonl` before revealing truth. | Every sensor unit is accounted for (scored or explicit `cannot_assess`), active views are visible, and `class_probability`, `review_priority`, and `rule_evidence` are visibly separated. |
| **1:40–2:40** | Reveal independent case truth; compare full TriLens vs Connection-only (`outputs/eval/fair_fusion_and_switch.json`) and run the live text-encoder diagnostic toggle: `uv run --locked trilens predict samples/demo_synthetic/clinic_c2_beacon` (`anomalous`, `views_disagree`) vs `uv run --locked trilens predict samples/demo_synthetic/clinic_c2_beacon --disable-text` (`normal`), plus `uv run --locked trilens predict samples/study_cases/BlockA/CASE-05` (live benign PACS/DICOM FP). | Controlled `--disable-text` toggle directly alters a user-visible verdict on a live C2 beacon; preselected illustrations and benign FP failures are labeled honestly. |
| **2:40–3:50** | Open `outputs/eval/clinic_prevalence_sensitivity.csv` and `outputs/eval/workbook_experiments.json` (`exp3_analyst_queue_simulation`); step prevalence across `0.10%`, `0.15%`, `1.00%`, `5.00%`, and `16.2%` against Mariam's 60-min (`K=30`) shift budget. | Preferred model shifts with prevalence; raw tree violates the `<= 2%` FPR cap; analyst overflow and `host_hour_episode_priority` queue gains stay visible. |
| **3:50–5:00** | Show one honest failure (`R5` corruption at 25% or `X2` inverted CNN periodicity) and have each student explain one design decision they made and one alternative they discarded. | Narrow, falsifiable claim survives scrutiny even where a simpler baseline wins on average TON_IoT cost. |
