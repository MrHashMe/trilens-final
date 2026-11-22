# Decisions log

Each entry: what we chose, why, its status, and what would make us change it. **Provisional** entries were taken
by the release-candidate build so work could continue; the team confirms or overrides them before submission
(see `docs/handoff.md`, "Decisions awaiting sign-off"). Moving any pinned source, split or threshold is itself a
decision and gets an entry here.

## Data

| ID | Decision | Why | Status | Change if |
|---|---|---|---|---|
| D-DATA | Intermediate modality: TON_IoT Zeek network records (conn + dns/http/ssl fields), all 23 `Network_dataset_*.csv` files from the Hugging Face mirror `mtasfi/ton-iot-with-pcap-payload` at revision `69799b2`, sha256-pinned in `configs/artifacts.toml`. CIC-IDS2017 (Zeek re-processing) joins at the final stage. | Only login-free full copy with timestamps; file sizes match the official CSVs byte for byte. | Adopted | Mirror disappears or a hash changes → re-host on a team account after author permission, or switch to the CIC-IDS2017 Zeek conn files. |
| D-NO-REHOST | Data and anything derived from it (processed parquet, demo logs) is rebuilt at install/run time and never committed. | UNSW terms allow academic use but are silent on redistribution. | Adopted | Authors or instructor allow redistribution. |
| D-LOCAL | Unit = 5-minute host-window; host = originator IP inside RFC 1918 space. Rows whose originator is public are dropped (78,141). | Proposal's unit; the analyst triages internal hosts. | **Provisional** | Count table shows victim-side windows carry the signal → add responder windows. |
| D-ROUTER-DNS | Drop attack-labelled DNS rows to the TON_IoT gateway/resolver 192.168.1.1 (1,351,417 rows). | Known label noise: benign resolver traffic labelled as attacks. | Adopted | – |
| D-MITM | Exclude the mitm family (1,052 rows, about half router DNS noise; 500 left after cleaning). | Too few clean windows to train or test. | Adopted | > 50 clean windows after cleaning. |
| D-DEDUP | Drop exact duplicate rows (1,785,095); move evaluation windows whose content hash equals a training window to `dup_of_train` (175). | Floods and replayed rows inflate scores and leak across splits. | Adopted | – |
| D-LABEL | A window is an attack when at least half its rows are attack rows; other windows with attack rows are `ambiguous` and excluded (75). | One label per window without hand-labelling. The ~300 hand-labelled ambiguous windows are final-stage. | **Provisional** | Hand-labelling shows the 50% rule mislabels > 10% of a family. |
| D-MAX-EVENTS | Keep at most 256 events per window, evenly spaced over the time-ordered rows; the true event count is a context feature. | Attack windows reach 381,943 events (`outputs/data/count_table.csv`); CPU cost must stay bounded. | Adopted | Final-stage probes show truncation hides an attack pattern. |
| D-UID-ORDER | Order rows inside a window by every canonical field except `uid` (and `orig_h`). | Found by the CSV-vs-native-Zeek parity test: TON_IoT rows have no uid and native uids are random, so the same traffic featurised differently by source. | Adopted (bug fix) | – |
| D-NORM | Numeric fields → log1p, then standardised (mean / std, floor 1e-6) with statistics fit on the training split only and stored inside the checkpoint; ports reduced to three range buckets; IPs, timestamps and uid are never inputs. Augmentation (train only): random event dropout (p = 0.1) and contiguous crops keeping ≥ 60% of events. | Heavy-tailed byte/packet counts; identity fields are shortcuts. | Adopted | – |

## Splits and the 10,000-item cap

| ID | Decision | Why | Status | Change if |
|---|---|---|---|---|
| D-SPLIT | Per group, time-ordered blocks: train 50% / val 15% / report_test 15% / sealed_test 20% of the group's 5-minute slots, with a 2-slot (10-minute) embargo at every boundary. `injection` is the validation family (val only, the unknown proxy). `ransomware` and `backdoor` never train (report_test + sealed only). Benign windows whose dominant service is `http` never train. | Attacks in TON_IoT are time-segregated; held-out families make leakage measurable. | Adopted | A family has < 10 windows in a block → merge blocks and disclose. |
| D-NOT-HOST-DISJOINT | **Deviation:** splits are time-ordered but not host-disjoint. | dos has 3 attacker hosts and ransomware 3; per-family host-disjoint blocks are impossible. The identifier-only control measures how far host identity alone gets. | **Provisional** | CIC-IDS2017 joins (more hosts) → host-disjoint split there. |
| D-REPORT-TEST | The intermediate report evaluates on `report_test`; `sealed_test` (the last block) is the final test, read once. Loading it raises unless `TRILENS_UNSEAL=final-test`; every test-split read is appended to `outputs/test_access.jsonl`. UWF-ZeekData24 is not downloaded at this stage (loader tested on synthetic rows only). | Keeps the final test untouched while still reporting held-out numbers now. | Adopted | – |
| D-LEDGER | Project-wide labelled training items ≤ 10,000, enforced in code (`outputs/ledger.json`): 6,000 training windows + 2,500 training strings = 8,500 now; 1,500 reserved for the final stage (~300 hand-labelled windows, feedback reservoir). Validation and test items are not training items. | The cap covers labelled supervised items (proposal's reading). | Adopted | Instructor reads the cap differently → recount. |
| D-STRINGS | String set: Tranco list `4672X` top 10k (benign domains), UMUDGA DGA lists (12 test families never in training), phishing/legitimate URLs (Hannousse & Yahiouche), browser user agents (intoli, 2019-12-31 snapshot) and attack-tool user agents (mthcht). 2,500 train / 600 val / 1,200 test, split so no string value appears in two splits. | Licensed for academic reuse; Tranco is pinned by ID; one Tranco input (Cloudflare Radar) is CC BY-NC 4.0 → research use only. | Adopted | – |

## Models and training

| ID | Decision | Why | Status | Change if |
|---|---|---|---|---|
| D-SCRATCH | From-scratch conn-sequence Transformer (4 layers, d = 256, 8 heads, 3.3M parameters), random init, class-weighted cross-entropy over normal + 5 known families. | Windows are variable-length event sequences; attention handles order and set structure. | Adopted | Fails to beat the shuffled-label control → debug before reporting. |
| D-FINETUNE | ModernBERT-base + LoRA (r = 16, α = 32, on the fused QKV projection; 1.67M trainable incl. the head, of 151.3M; `outputs/params/`), binary benign/malicious string classifier. | Parameter-efficient adaptation fits CPU and the 10k cap; strings are short, so max length 64. | Adopted | char n-gram LR beats it by > 2 F1 points → report it honestly; LoRA stays as the required fine-tuned model. |
| D-HGB | **Deviation:** the "LightGBM" baseline is scikit-learn `HistGradientBoostingClassifier` on window aggregates. | Same histogram-GBDT family; the LightGBM wheel needs a system OpenMP library (libgomp/libomp) that a clean container or Mac may lack, breaking `just install`. | Adopted | LightGBM ships its own OpenMP runtime → switch back. |
| D-TRACKING | Offline tracking: per-epoch CSV (`outputs/training/*_epochs.csv`) + TensorBoard event files + loguru logs. | W&B needs an account to view; the grader has no network. | Adopted | Final stage requires W&B exports → log offline and sync from a team account. |
| D-WEIGHTS | Release checkpoints (conn 13.5 MB, LoRA adapter 6.7 MB) are committed with sha256 in `checkpoints/release/manifest.json`; ModernBERT-base is downloaded at install from a pinned revision over plain HTTPS (no Hub API call). | `just evaluate` / `just demo` must work after a fresh clone without an hour of CPU training. | Adopted | Weights derived from TON_IoT may not be shared → move them to a team Hugging Face repo after asking. |
| D-REPRO | Seed 7 for `random`, NumPy and torch; 8 torch threads; deterministic algorithms requested (warn-only). Stated tolerance: same machine and thread count → identical results (confirmed 2026-10-12: a second full `just train` on the same Windows x86 machine reproduced every conn and LoRA epoch metric to 6 decimals and byte-identical release checkpoints, conn sha256 `e044a01e…`, LoRA adapter `b41acd77…`); across CPUs/OSes BLAS kernels differ, so we promise only that re-running `just train` + `just evaluate` reproduces each reported metric within its 95% interval. | Bit-identical floating point across OSes is not achievable on CPU. | **Provisional** (wording) | Rerun differs on the same machine → find the nondeterministic op. |

## Decision rule and evaluation

| ID | Decision | Why | Status | Change if |
|---|---|---|---|---|
| D-THRESH | Per window: Tier-0 rules decide first. Else **normal** if calibrated P(normal) ≥ θ (unless the string view disagrees); else **malicious** with the most likely attack family if its probability ≥ τ_m; else **anomalous** (low_confidence). θ is the largest value keeping validation benign false escalation (rules + conn) ≤ 2% − 0.5%; τ_m minimises the validation cost; temperature T is fitted on validation known-class windows. All in `configs/thresholds.json`, written by `just train`. | Proposal's rule ("normal follows the analogous benign rule"). The max-probability rule could not meet the 2% budget: on validation 3.8% of benign windows have an attack class as argmax (mostly 1-event windows with no service), because class-balanced training lowers P(normal) on sparse benign windows. Missed attacks cost 50, so the escalation cap binds and θ sits at the cap. | **Provisional** | Prior-corrected calibration (bias-corrected temperature scaling) meets the budget with the plain max-probability rule → use the simpler rule. |
| D-STRING-VIEW | The string view can only escalate: a window the conn view calls normal becomes anomalous (`views_disagree`) when its highest string score ≥ τ_s; τ_s lets strings add at most 0.5% benign escalation, inside the 2%. | Most attack windows carry no strings; benign strings do not make a host benign. | **Provisional** | Validation shows the string view adds nothing at ≤ 0.5% → drop it from the decision. |
| D-COST | Cost model as in the proposal (missed attack 50, benign → anomalous 2, false malicious alarm 1, attack → anomalous 0.5). We read "false malicious alarm" as any malicious verdict that is wrong: on a benign window, or naming the wrong family (an unseen family can never be named correctly). A Tier-0 hit names no family, so on an attack it costs nothing. | The proposal does not price a wrong family; without it, naming unseen families would be free. | **Provisional** | Team prices wrong-family alarms differently → change `window_costs` and re-select τ_m. |
| D-PRIMARY | Primary metric: unknown-to-normal leakage on the held-out families (ransomware + backdoor windows in report_test) at ≤ 2% benign false escalation, operating point chosen on validation. **X** = leakage of the HGB baseline when given its own θ and τ_m by the identical procedure (D-THRESH) — this is what "at equal benign false-escalation rate" requires. The proposal's literal rule (HGB + max-probability threshold) is reported in the same table. Fixed before the first HGB result was computed. | Fair, like-for-like operating points. | **Provisional** | Instructor prefers the literal max-probability definition of X → swap rows; nothing else changes. |
| D-CI | 95% intervals from a cluster bootstrap (1,000 resamples) over host × clock-hour clusters; model-minus-baseline differences are paired (same resampled clusters). | Windows of one host in one hour are correlated; window-level resampling understates uncertainty. | Adopted | – |
| D-ECE | ECE with 15 equal-width bins (rubric) plus 15 equal-mass bins, per-bin counts saved; computed on report_test known-class windows before and after temperature scaling. | Rubric scheme plus a small-bin-robust check. | Adopted | – |
| D-OOD-NOW | OOD AUROC is reported for the energy score of the conn model (the proposal's single-view baseline). kNN OOD distance (λ) is final-stage. | OOD detection is not expected at this stage. | Adopted | – |
| D-RULES | Tier 0: R001 flags default user agents of attack/scanning tools (written from each tool's documentation before any evaluation); A001 is an empty allowlist. New rules must each be traced to a failure seen in development and logged here. | Rules stay transparent and separate from the learned models. | Adopted | A rule fires on validation benign windows → remove or narrow it. |
| D-SAMPLES | Demo inputs are rebuilt as native Zeek TSV logs (conn/dns/http/ssl) from validation windows only (never held-out families, the held-out http service or UWF); labels are removed from the logs and kept in a sidecar file used only for the demo summary. 12 malformed/unsupported cases are committed under `samples/malformed/`. | Real raw logs for TON_IoT are not login-free; validation data is allowed to be seen. | Adopted | – |

## Toolchain

| ID | Decision | Why | Status | Change if |
|---|---|---|---|---|
| D-STACK | Python 3.14 via uv; `uv sync --locked`; torch from the PyTorch CPU index on Linux/Windows (PyPI on macOS); `required-environments` covers Linux x86-64/aarch64 and macOS arm64; polars pinned `<2`. | Avoids the 3 GB CUDA wheel; polars 2.0 is days old and changed ordering semantics. | Adopted | polars 2.x stable for two months and tests pass → lift the pin. |
| D-ATTN | ModernBERT runs with SDPA attention; a test checks SDPA against the math backend with scikit-learn's OpenMP runtime loaded. | A torch 2.14 CPU SDPA bug on Windows can return wrong outputs when two OpenMP runtimes share a process. | Adopted | Test fails on any platform → switch to eager attention there. |

## Deviations from the proposal (summary)

| Proposal | Intermediate RC | Entry |
|---|---|---|
| TON_IoT + CIC-IDS2017 | TON_IoT only; CIC-IDS2017 at the final stage | D-DATA |
| Splits time-ordered and host-disjoint | Time-ordered, not host-disjoint | D-NOT-HOST-DISJOINT |
| LightGBM baseline | scikit-learn HistGradientBoosting | D-HGB |
| Malicious needs P(attack) > τ_m, kNN distance < λ and agreeing views | P(normal) ≥ θ / P(family) ≥ τ_m / string-view escalation; no kNN yet | D-THRESH, D-OOD-NOW |
| Tri-view fusion (conn, strings, graph) | Conn + strings views, rule-combined; Edge-GNN, Tier-1 MLP, fusion head, kNN OOD are typed stubs | `src/trilens/pipeline/stages.py` |
| W&B logs | TensorBoard + CSV, offline | D-TRACKING |
| Final test = last block + UWF | report_test for this report; sealed last block + UWF untouched | D-REPORT-TEST |
