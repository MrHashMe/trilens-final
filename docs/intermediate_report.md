# TriLens: intermediate progress report

**Team:** Ahmed Alhashmi, Majid BinZawbaa, Abdullah Alhamadi · MAAI-7103-001 · numbers from `outputs/`;
decisions (D-…) in `docs/decisions.md`.
Analysis and plan paragraphs drafted with AI assistance (Claude).

## 1. User and workflow

TriLens serves Tier-1 analysts at small organisations and MSSPs that collect Zeek logs without a 24/7 SOC and close
hundreds of mostly benign overnight alerts by pivoting by hand across conn, dns and ssl logs. It reads the same logs
offline and labels each five-minute host-window **normal**, **malicious** (family, ATT&CK tactic, evidence) or
**anomalous** (escalate, with a reason); malformed input gets **cannot_assess**. Analysts answer each escalation with
**confirm / reject / relabel** and a reason, mocked as `trilens feedback` (validated records, written to
outputs/feedback/ on use).

## 2. Work completed

**Data** (one dataset feeding two of the proposal's three views: conn sequences; dns/http/ssl strings;
`docs/data_card.md`). All 23 TON_IoT network CSVs (22.34M rows, sha256-pinned) pass the parse and domain rules
shared with native Zeek logs (869 rows rejected with reasons; missing values logged; Pydantic `ConnRecord` on a
20,000-row sample). Cleaning drops gateway-DNS label noise, mitm, non-local originators, duplicates and 175
evaluation windows identical to training ones. One featuriser (log1p, standardisation fit on training only; no IPs,
timestamps or identity ports) serves training, evaluation and the demo; training adds event dropout and crops. Splits
are time-ordered per family, 10-minute embargo, seed 7; held-out families and benign *http* never train; `sealed_test`
stays unread (report_test reads logged: 6, `outputs/test_access.jsonl`).

| Windows | normal | known attacks (5 families) | unknown families | benign http |
|--------------|----------|----------------------------|-------------------------------|-----------------|
| train | 5,108 | 892 | – | – |
| val | 1,501 | 219 | 113 injection | – |
| report_test | 1,521 | 230 | 212 backdoor + 26 ransomware | 485 |

**10k ledger** (training items only, enforced in code): 6,000 training windows + 2,500 training strings = **8,500 / 10,000**, leaving 1,500 for final-stage labels and feedback.
**Remaining modality:** the per-window host-peer graph from the same conn events (nodes = hosts, edges =
connections with their 95 features; Edge-GNN stub), joined by `window_id`; stretch: Toto rate series. **Extra
datasets:** *CIC-IDS2017* PCAPs converted offline to Zeek logs, entering through the demo's adapter; *UWF-ZeekData24*
conn CSVs as a one-read cross-dataset test (adapter tested on synthetic rows only).

**Models.**

- **Scratch: conn-sequence Transformer** (4 layers, d = 256, 8 heads, ≤ 256 events + window context; class-weighted
  cross-entropy, AdamW, one-cycle LR, early stopping on validation macro-F1). A window is a variable-length ordered set
  of connections; attention sees timing and fan-out without hand-made aggregates (packet models need payloads).
- **Fine-tuned: ModernBERT-base + LoRA** (r = 16, α = 32, frozen backbone) scores DNS names, URIs and user agents;
  pretraining transfers to short strings, and LoRA fits CPU training and the 10k cap.
- **Deterministic:** validation, Tier-0 rules and the decision rule; strings can only *escalate* a window the conn
  model calls normal. Hyperparameters: `configs/default.toml` (strict Pydantic, checked at startup).

**Prototype.** `just demo` builds samples/zeek/ from validation windows and runs Zeek logs through
validator → Tier 0 → both models (`checkpoints/release/`, sha256-checked) → decision rule (D-THRESH), one Pydantic
`Verdict` per window. A Tier-0 hit decides; else **normal** if calibrated P(normal) ≥ θ, unless a string scores
≥ τ_s (**anomalous**, `views_disagree`); else **malicious** if the top family probability ≥ τ_m; else **anomalous**
(`low_confidence`). Confidence: P(normal) for normal, P(family) if named, else the top probability. T, θ, τ_m and τ_s
are fit on validation only (θ: ≤ 2% benign false escalation; `configs/thresholds.json`); malformed input returns
`cannot_assess` with a reason (12 cases). Graph view, fusion, kNN OOD and retrieval are typed stubs;
107 tests pass, ruff is clean.

## 3. Results so far

| Model (`outputs/params/`) | Kind | Status | Parameters |
|----------------------------------|-----------------------|-------------|------------------------------|
| Conn-sequence Transformer | scratch | trained | 3.38M |
| ModernBERT-base + LoRA + head | pretrained, fine-tuned | trained | 151.28M (1.67M trainable) |
| Tier-1 MLP / Edge-GNN / fusion | scratch | typed stubs | 0.16M / 0.29M / 1.59M |
| all-MiniLM-L6-v2 / Toto (stretch) | pretrained, frozen | planned | 22.71M / 151.00M (published) |

Counted from instantiated modules; limits **pass**: scratch 5.42M ≤ 50M, pretrained 324.99M ≤ 1B, largest
151.28M ≤ 200M. **Training** (`outputs/training/`: `*_epochs.csv`, loguru `train_*.log`;
checkpoints `epochNN-<val metric>`, `selected_from` in `checkpoints/release/manifest.json`): conn validation
macro-F1 rises from 0.471 (epoch 1) to 0.9005 (epoch 4, released; early stop at epoch
8); LoRA validation AUROC reaches 0.972.

![Learning curves, both models](../outputs/figures/learning_curves.png)

Mild overfitting: conn macro-F1 peaks at epoch 4, loss bottoms at 6; LoRA loss rises after epoch 2, AUROC holds.
Nothing constrains confidence on unknown families, so their AUROC swings (0.95 → 0.53 → 0.81). Fix: SSL
pretraining, F1-plus-AUROC selection.

**Metrics.** *Primary:* **unknown-to-normal leakage** (held-out-family windows called normal) at ≤ 2% benign false
escalation. *ML:* known-class macro-F1 (argmax, before abstention), OOD AUROC (conn energy; HGB: 1 − max. prob.),
ECE. *Business:* benign false escalation, escalations and cost per 1,000 windows (missed attack 50, benign → anomalous
2, benign → malicious or wrong family 1, attack → anomalous 0.5; D-COST), latency. Every system's operating point is
set on validation the same way; 95% cluster-bootstrap intervals (host × hour).

| System | Known macro-F1 | Leakage % (primary) | False esc. % | OOD AUROC | Cost/1,000 |
|-----------|-------------|--------------|---------|----------|--------|
| *Target* | *≥ 0.944* | *≤ 17.6* | *≤ 2.0* | *≥ 0.90* | *< 1,840* |
| **TriLens** | 0.826 [0.712, 0.878] | 34.9 [21.9, 54.6] | 1.4 [0.9, 2.0] | 0.872 | 1,964 |
| *Status* | **at risk** | **at risk** | met | **at risk** | **at risk** |
| HGB baseline | 0.954 [0.820, 0.987] | 35.3 [25.2, 50.0] | 0.0 [0.0, 0.0] | 0.972 | 1,840 |
| HGB max-prob. | 0.954 [0.820, 0.987] | 27.7 [17.6, 43.5] | 0.1 [0.0, 0.3] | 0.972 | 1,481 |

*2,474 report_test windows; HGB = HistGradientBoosting on window aggregates. Proposal targets: HGB macro-F1 − 0.01; X/2, X = HGB leakage, same procedure (D-PRIMARY; proposal's literal X: HGB max-prob.; X/2 = 13.9%). TriLens OOD AUROC 0.872 [0.831, 0.908]; held-out benign http escalated 2.1 [0.8, 3.7]%; 163 [122, 210] escalations per 1,000; all systems, CIs: `outputs/eval/results_table.md`. 4 shortcut controls: macro-F1 ≤ 0.266, leakage ≥ 29%.*

**String model** (1,200 value-disjoint test strings, held-out DGA families): AUROC 0.969 [0.950, 0.983] vs char 2-5-gram LR 0.930, length/entropy LR (control) 0.805. **Other targets:** ECE ≤ 0.05 met; Tier 1 ≤ 50 ms not measurable yet (stub); p95 ≤ 2 s, ≤ 8 GB on ARM64 on track (136 ms, 3.0 GB on x86, timed in isolation); triage time: final stage.

Not yet: against HGB, macro-F1 is -0.128 [-0.215, -0.057] and leakage ties (-0.4 [-7.5, 9.7] points). Ransomware
leaks through the normal-first rule: conn argmax calls 17 of 26 password, yet 24 pass as normal. Injection (6.2%)
resembles known xss, an optimistic proxy. So kNN and view disagreement must override θ; SSL must separate unseen
families from normal.

**Calibration** (report_test; `calibration_bins_*.csv`): ECE 0.020 before temperature, 0.037 after (T = 1.437).

![Reliability diagram, conn model, before and after temperature scaling](../outputs/figures/reliability_conn.png)

T made every populated bin under-confident, including the top bin (83% of windows), so test ECE rose from 0.020 to
0.037. Class-balanced training depresses P(normal), hence θ = 0.047; we will refit θ and τ_m under a prior-corrected T.

**Test cases** (`outputs/demo/verdicts.jsonl`, ID = committed `verdict_id` prefix; `samples/`: *val_mix* seeded random per group,
*val_abstain* the release's first 3 escalations per reason; expected from the true group): 14 of 18 *val_mix* windows match exactly; others: injection → malicious xss (attack_above_tau_m); injection, password ×2 → malicious (tier0_rule).

| Input, true group | Events | Expected | Actual verdict (reasons, confidence) | ID |
|----------|------|-------|-----------------|-----|
| val_mix, normal | 3 + strings | normal | **normal** (normal_above_theta, 0.9967) | 0de03757 |
| val_mix, scanning | 1,244 | malicious scanning | **malicious** scanning (attack_above_tau_m, 0.9964) | 2d6ca4a2 |
| val_abstain, injection | 343 | anomalous | **anomalous** (low_confidence, 0.5281) | 8f10426c |
| ragged_record | – | cannot_assess | **cannot_assess** (malformed_input) | e85b1b2e |
| val_abstain, normal | 16 + strings | normal | **anomalous** (views_disagree, 0.9941) | 3430598d |

By design: a random-looking CloudFront name scored 0.9997, above τ_s = 0.9996. An allowlist fixes this; raising τ_s
may also miss real DGAs.

## 4. Blockers, risks and deviations

**Deviations from the proposal:** TON_IoT only, CIC-IDS2017 at the final stage (D-DATA); splits time-ordered but
**not host-disjoint** (backdoor, dos and ransomware each come from 3 attacker hosts); HistGradientBoosting for LightGBM (system OpenMP library); P(normal) ≥ θ, then
τ_m, as the max-probability rule missed the 2% budget on validation; TensorBoard + CSV for W&B; ≤ 256 events, not
512 (D-MAX-EVENTS); class weights, not supervised-contrastive; no SSL pretraining, Docker image, dashboard or site
calibration yet.

Leakage (34.9%) ≈ X; mitigation: kNN and view-disagreement abstention. Three attacker hosts per family may inflate
scores; CIC-IDS2017 tests transfer. ARM64 latency is unmeasured; benchmark the container first. TON_IoT
redistribution needs the authors' permission; ask and ship scripts, not data.

## 5. Plan for the final submission

First: A converts CIC-IDS2017 to Zeek logs, B adds SSL pretraining and the graph view, C builds evidence retrieval.
Next: B fuses views, abstaining on kNN or view disagreement; A fits cost-aware thresholds with a sensitivity study.
Last: B builds the Tier-1 gate, C times ARM64 latency; all: ablations, probes, failure analysis, analyst study. If
fusion cannot beat HGB leakage, HGB classifies and deep views abstain.
