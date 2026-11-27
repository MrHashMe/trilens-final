<!--
PRE-SUBMISSION CHECK (delete this comment before submitting; it does not render)
1. `just presubmit` passes: every test, no TEAM TO WRITE markers, length within budget, links resolve.
2. Numbers were copied by `tools/report/fill.py` from `outputs/` (evaluation: commit __EVAL_SHA__; demo: __DEMO_SHA__; training: __TRAIN_SHA__).
   If anyone re-runs `just train` or `just evaluate`, fill a copy (`--out`) and carry the changes over.
3. Render check: at most three pages (6c: 2-3 pages, longer is penalised); command in docs/handoff.md section 0.
4. Decisions marked Provisional in docs/decisions.md are signed off or changed (docs/handoff.md section 4).
-->

# TriLens: intermediate progress report

**Team:** Ahmed Alhashmi, Majid BinZawbaa, Abdullah Alhamadi · MAAI-7103-001 · numbers from `outputs/`;
decisions (D-…) in `docs/decisions.md`.

## 1. User and workflow

TriLens serves Tier-1 analysts at small organisations and MSSPs that collect Zeek logs without a 24/7 SOC and close
hundreds of mostly benign overnight alerts by pivoting by hand across conn, dns and ssl logs. It reads the same logs
offline and labels each five-minute host-window **normal**, **malicious** (family, ATT&CK tactic, evidence) or
**anomalous** (escalate, with a reason); malformed input gets **cannot_assess**. Analysts answer each escalation with
**confirm / reject / relabel** and a reason, mocked as `trilens feedback` (validated records, written to
outputs/feedback/ on use).

## 2. Work completed

**Data** (one dataset feeding two of the proposal's three views: conn sequences; dns/http/ssl strings;
`docs/data_card.md`). All 23 TON_IoT network CSVs (__ROWS__ rows, sha256-pinned) pass the parse and domain rules
shared with native Zeek logs (__REJECTS__ rows rejected with reasons; missing values logged; Pydantic `ConnRecord` on a
20,000-row sample). Cleaning drops gateway-DNS label noise, mitm, non-local originators, duplicates and __DUP_EVAL__
evaluation windows identical to training ones. One featuriser (log1p, standardisation fit on training only; no IPs,
timestamps or identity ports) serves training, evaluation and the demo; training adds event dropout and crops. Splits
are time-ordered per family, 10-minute embargo, seed 7; held-out families and benign *http* never train; `sealed_test`
stays unread (report_test reads logged: __TEST_READS__, `outputs/test_access.jsonl`).

__SPLIT_TABLE__

**10k ledger** (training items only, enforced in code): __LEDGER__.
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
`cannot_assess` with a reason (__N_MALFORMED__ cases). Graph view, fusion, kNN OOD and retrieval are typed stubs;
__N_TESTS__ tests pass, ruff is clean.

## 3. Results so far

| Model (`outputs/params/`) | Kind | Status | Parameters |
|----------------------------------|-----------------------|-------------|------------------------------|
| Conn-sequence Transformer | scratch | trained | __P_CONN__ |
| ModernBERT-base + LoRA + head | pretrained, fine-tuned | trained | __P_LORA__ (__P_LORA_T__ trainable) |
| Tier-1 MLP / Edge-GNN / fusion | scratch | typed stubs | __P_STUBS__ |
| all-MiniLM-L6-v2 / Toto (stretch) | pretrained, frozen | planned | __P_PLANNED__ (published) |

Counted from instantiated modules; limits **pass**: scratch __P_SCRATCH__ ≤ 50M, pretrained __P_PRE__ ≤ 1B, largest
__P_MAX__ ≤ 200M. **Training** (`outputs/training/`: `*_epochs.csv`, loguru `train_*.log`;
checkpoints `epochNN-<val metric>`, `selected_from` in `checkpoints/release/manifest.json`): conn validation
macro-F1 rises from __CONN_F1_E1__ (epoch 1) to __CONN_F1_BEST__ (epoch __CONN_BEST_E__, released; early stop at epoch
__CONN_LAST_E__); LoRA validation AUROC reaches __TEXT_AUROC__.

![Learning curves, both models](../outputs/figures/learning_curves.png)

> **TEAM TO WRITE: training behaviour (≤ 40 words).**
> *Evidence:* conn validation loss bottoms out at epoch 6 while macro-F1 peaks at epoch 4; the validation
> unknown-family AUROC (MSP) swings 0.95 → 0.53 → 0.81 between epochs; LoRA validation loss rises after epoch 2
> while AUROC stays flat.
> *Answer:* Over- or under-fitting? Why is unknown detection unstable when known-class F1 is not? What will you
> change (SSL pretraining, selection metric, regularisation)?

**Metrics.** *Primary:* **unknown-to-normal leakage** (held-out-family windows called normal) at ≤ 2% benign false
escalation. *ML:* known-class macro-F1 (argmax, before abstention), OOD AUROC (conn energy; HGB: 1 − max. prob.),
ECE. *Business:* benign false escalation, escalations and cost per 1,000 windows (missed attack 50, benign → anomalous
2, benign → malicious or wrong family 1, attack → anomalous 0.5; D-COST), latency. Every system's operating point is
set on validation the same way; 95% cluster-bootstrap intervals (host × hour).

__RESULTS_TABLE__

__STRINGS_LINE__ __TARGETS_LINE__

> **TEAM TO WRITE: baseline comparison (≤ 70 words).**
> *Evidence:* paired TriLens − HGB: macro-F1 __PD_F1__, leakage __PD_LEAK__, benign escalation __PD_ESC__, cost
> __PD_COST__. Ransomware: __RANSOM__. Backdoor: __BACKDOOR__ (`per_family_trilens.csv`,
> `confusion_conn_argmax.csv`). Validation-family (injection) leakage was __VAL_LEAK__. The identifier-only,
> view-presence-only and shuffled-label controls show what shortcuts achieve.
> *Answer:* Does the deep model earn its place yet? Why did injection under-predict test-family leakage? What does
> this imply for the fusion, SSL and kNN plan?

**Calibration** (report_test; `calibration_bins_*.csv`): ECE __ECE_TABLE__.

![Reliability diagram, conn model, before and after temperature scaling](../outputs/figures/reliability_conn.png)

> **TEAM TO WRITE: calibration reading (2 sentences).**
> *Evidence:* __ECE_SUMMARY__ of windows sit in the top bin; after T the mid bins (0.3–0.8) are under-confident; T
> was fitted on validation and made test ECE worse; θ (P(normal) ≥ __THETA__) is very low because class-balanced
> training depresses P(normal).
> *Answer:* Over- or under-confident, and where? What does that mean for θ and τ_m? Keep T or fit a prior-corrected T?

**Test cases** (`outputs/demo/verdicts.jsonl`, ID = committed `verdict_id` prefix; `samples/`: *val_mix* seeded random per group,
*val_abstain* the release's first 3 escalations per reason; expected from the true group): __DEMO_MATCH__

__TEST_CASES__

> **TEAM TO WRITE: discrepancy (≤ 25 words).** *Evidence:* __DISCREPANCY__.
> *Answer:* Intended behaviour of the string view? What would a site allowlist or a higher τ_s change?

## 4. Blockers, risks and deviations

**Deviations from the proposal:** TON_IoT only, CIC-IDS2017 at the final stage (D-DATA); splits time-ordered but
**not host-disjoint** (__FEW_HOSTS__); HistGradientBoosting for LightGBM (system OpenMP library); P(normal) ≥ θ, then
τ_m, as the max-probability rule missed the 2% budget on validation; TensorBoard + CSV for W&B; ≤ 256 events, not
512 (D-MAX-EVENTS); class weights, not supervised-contrastive; no SSL pretraining, Docker image, dashboard or site
calibration yet.

> **TEAM TO WRITE: blockers and risks (≤ 50 words).**
> *Evidence:* primary target at risk (leakage ≈ X); __FEW_HOSTS__; latency only timed in isolation (p95 __LAT_P95__ ms
> per window, x86 Windows, not the ARM64 container); redistribution needs the TON_IoT authors' permission; instructor
> questions in `docs/handoff.md`.
> *Answer:* What could stop the final, and your mitigation for each?

## 5. Plan for the final submission

> **TEAM TO WRITE: plan (≤ 70 words).**
> *Evidence:* proposal §2–4; stubs in `pipeline/stages.py`.
> *Answer:* Order and owners (roles A/B/C) for CIC-IDS2017 logs; graph view and fusion; SSL pretraining; kNN OOD and
> view disagreement as abstention signals; cost-aware thresholds with a sensitivity study; Tier-1 gate and ARM64
> latency benchmark; evidence retrieval; ablations, probes, failure analysis and the analyst study. Which result
> would change the design?
