> **[ARCHIVAL INTERMEDIATE HANDOFF — SUPERSEDED BY `docs/final_handoff.md`]**  
> This document is preserved strictly as the historical `v0.2.0rc1` intermediate release-candidate record (October 2026). All current `v1.4.3` submission verification commands, evidence tiers, and preflight checklists live in [`docs/final_handoff.md`](final_handoff.md).

# Handoff: TriLens intermediate release candidate

**For:** Ahmed Alhashmi, Majid BinZawbaa, Abdullah Alhamadi (MAAI-7103-001)

**Release:** the commit this file belongs to, to be tagged `intermediate-submission` (§7); tag `intermediate-rc`
(built 2026-10-12) marks the first candidate, and the commits since fix code, tests and docs around it without
re-running training or evaluation. Training outputs come from commit ca08aea, evaluation outputs from
c918249, demo outputs from eb7cdd1 (the SHA is stamped in every output file). Every commit is labelled as AI-assisted. The demo was re-run at eb7cdd1 so that its provenance names
the committed `configs/thresholds.json` (the Windows working copy it had hashed held CRLF bytes); its verdicts are
otherwise unchanged, with new verdict ids. Two other later changes leave outputs as they are:
`outputs/figures/learning_curves.png` is re-rendered from the committed training CSVs to mark the released checkpoint
(no `just evaluate`), and a fresh evaluation stamps a different config hash than the committed `0ed2575fb13fc3ac` (paths
hashed in POSIX form since f93825d; the LoRA weight decay, warm-up, clip and evaluations per epoch moved into the
config at their old values). Nothing compares the two.

**Submission deadline:** Sunday 25 October 2026, 23:59. Late work loses 25% per day.

## 0. What you need to do, by when

| # | Action | Who | Finish by |
|---|---|---|---|
| 1 | Read this note, the report draft and `docs/decisions.md`. Run the Mac smoke test (§8) on one Apple Silicon Mac | all | Thu 15 Oct |
| 2 | Sign off or change every **Provisional** decision (§4). A changed decision may need `just train` + `just evaluate` (≈ 40 min) | all | Sun 18 Oct |
| 3 | Send the instructor questions (§6). Answers may change D-LEDGER, D-PRIMARY or the report length | Role A | Mon 19 Oct |
| 4 | Write every **TEAM TO WRITE** block in `docs/intermediate_report.md` (§5). The analysis must be your own (rubric) | owners in §5 | **Fri 23 Oct** |
| 5 | Team-account actions (§7): push the repo, check that the clone works | Role C | Fri 23 Oct |
| 6 | `just presubmit` passes; render the report (below) and check it is at most 3 pages; tag and submit | all | Sat 24 Oct |

**Render:** `quarto render docs/intermediate_report.md` writes `docs/intermediate_report.pdf` (Quarto with typst, tested
with 1.9.37; settings in `_quarto.yml`: A4, 10.5 pt, 2.2 cm margins). Measured: with every TEAM TO WRITE block at its
word budget (§5) the report is 3 pages with about 1 line spare; the current draft, with the prompt blocks, is 4.
Submit `docs/intermediate_report.md` itself (the rubric penalises other formats); the PDF is only for the page check and
is gitignored.

**Numbers:** `uv run --locked python tools/report/fill.py --tests <passed count> --out <dir>` recomputes every
number in the report and this note from `outputs/` (templates in `tools/report/`). Use it after any re-run of
`just train` or `just evaluate`; it refuses to overwrite a report whose TEAM TO WRITE blocks you have edited.

**On this RC `just presubmit` fails by design on three checks:** the six TEAM TO WRITE markers, the prompt
scaffolding (*Evidence:* / *Answer:* lines and the header comment), and the word cap (the prompt blocks are longer than
your answers should be). Every other test passes, including the check that the report's numbers match `outputs/`.

## 1. Headline results (report_test, 95% cluster-bootstrap intervals; `outputs/eval/results_table.md`)

All numbers are copied by script from `outputs/` (none typed by hand).

| | TriLens | HGB baseline (same procedure) | Target | Status |
|---|---|---|---|---|
| Unknown → normal leakage (primary) | 34.9% [21.9, 54.6] | 35.3% [25.2, 50.0] = X | ≤ X/2 = 17.6% | **at risk** |
| Known macro-F1 | 0.826 [0.712, 0.878] | 0.954 [0.820, 0.987] | within 1 point | **at risk**: paired Δ -0.128 [-0.215, -0.057] |
| Benign false escalation | 1.4% [0.9, 2.0] | 0.0% | ≤ 2% | met (the string view adds 17 of 2,006 (0.8%) benign windows) |
| OOD AUROC, held-out families | 0.872 [0.831, 0.908] | 0.972 [0.950, 0.986] | ≥ 0.90 | **at risk** |
| ECE (equal-width, 15 bins) | 0.020 before T, 0.037 after | – | ≤ 0.05 | met |
| Cost / 1,000 windows | 1,964 | 1,840 | lower than baseline | **at risk**: paired Δ +124 [-245, +599] |
| String model AUROC (1,200 strings) | LoRA 0.969 [0.950, 0.983] | char n-gram LR 0.930 | – | LoRA ahead |

**Plain reading:** the pipeline, contracts, abstention path and evaluation are complete and reproducible,
and the fine-tuned string model beats its baseline. The from-scratch conn model loses to gradient boosting on
window aggregates on macro-F1, OOD AUROC, benign escalation and cost, and only ties it on the primary leakage
metric; TriLens calls 24 of 26 ransomware windows normal. That is the honest result; the report says so, and
the final-stage work (SSL, fusion, kNN OOD) is what has to change it.

**Test-split access** (`outputs/test_access.jsonl`): `report_test` has been read 6 times, all on
2026-10-12. The first two reads (18:21 and 18:24 UTC) ran on a development tree before the evaluation and prototype
code was committed; the second is not marked dirty because the dirty check then ignored new, untracked files (fixed
in 2f87456). Later reads use the release checkpoints and validation-fit thresholds of the official training run
(ca08aea); the last three gave identical metrics. The log cannot show whether anything changed in response to the
first two reads; the decision rule and X were fixed on validation (D-THRESH, D-PRIMARY). `sealed_test` and
UWF-ZeekData24 have never been read.

## 2. Rubric → evidence map

Status: **pass** = the evidence exists and was checked on the RC; **team** = it needs your text; **at risk** = there
is a known gap.

| Rubric item | Evidence | Status |
|---|---|---|
| 1a uv project | `pyproject.toml` (name, version, description, authors, `requires-python >=3.14,<3.15`, bounded dependencies, dev group), `uv.lock`, `tests/test_guards.py` (no pip or `uv pip` anywhere) | pass |
| 1b just recipes | `justfile`: install, train (+ train-scratch, train-finetune), evaluate, demo, test, clean; fresh-clone log in §3 | pass |
| 1c Pydantic contracts | `utils/config.py` (strict config), `data/schema.py` (records), `data/dataset.py` (`WindowSet` with shape checks), `utils/provenance.py` (release manifest), `models/conn.py` (checkpoint sidecar), `pipeline/verdict.py` (output incl. abstention), `evaluation/results.py` (evaluation result); `tests/test_schemas.py` | pass |
| 1d loguru | `utils/logs.py` (stderr + one rotating `logs/<recipe>.log` per recipe, 10 MB × 5), `bind()` in training, evaluation and the demo; ruff T20 bans `print` | pass |
| 2a acquisition and loading | `data/fetch.py` + `configs/artifacts.toml` (sha256), `data/zeek.py` (validation with reasons), `docs/data_card.md` (sources, licences); remaining modalities in report §2 | pass |
| 2b preprocessing, augmentation | `data/windows.py` (one featuriser for train/eval/demo), `dataset.augment` (event dropout, crops), D-NORM | pass |
| 2c splits and integrity | `data/splits.py`, `outputs/data/split_sizes.csv`, `quality.json` (missing values, class counts), cross-split duplicates, `outputs/ledger.json` (8,500 / 10,000); `tests/test_splits.py` | pass |
| 3a architectures | `models/conn.py`, `models/text.py`; forward-shape tests in `tests/test_models.py`; parameter table `outputs/params/`; justification and pipeline position in report §2 | pass |
| 3b training and logging | `outputs/training/*_epochs.csv`, `logs/train_*.log`, TensorBoard `outputs/training/tensorboard/` (a copy: `just clean` deletes `logs/`), `checkpoints/release/`, figure `outputs/figures/learning_curves.png`; the training-behaviour note is yours | **team** |
| 3c configuration | `configs/default.toml` validated at startup; bad values fail (`tests/test_schemas.py`) | pass |
| 4a metrics | report §3 (primary, ML, business); *Target* and *Status* rows in the results table, "Other targets" line | pass (review the statuses) |
| 4b evaluation code | `evaluation/evaluate.py` via `just evaluate` → `outputs/eval/metrics.json` (validated), CSV tables; report_test only, thresholds on validation; cluster-bootstrap CIs | pass |
| 4c baseline | HGB (same procedure) and HGB + max-prob in the results table, shortcut controls in its caption (every row: `outputs/eval/results_table.md`); the interpretation is yours | **team** |
| 4d calibration | `outputs/figures/reliability_conn.png`, `outputs/eval/calibration_bins_*.csv` (counts), ECE in `metrics.json`; the 2-sentence reading is yours | **team** |
| 5a end-to-end | `just demo`: raw Zeek logs → validated `Verdict`s from local checkpoints; Tier 0 rules separate (`pipeline/rules.py`); stubs in `pipeline/stages.py` | pass |
| 5b abstention | thresholds in `configs/thresholds.json` (chosen on validation), reasons `low_confidence`, `views_disagree`, `cannot_assess`; 12 malformed samples | pass |
| 5c demo CLI | `just demo`, offline (`HF_HUB_OFFLINE`), samples in `samples/` (rebuilt from validation windows) | pass |
| 5d test cases | report §3 test-case table from `outputs/demo/`; the discrepancy note is yours | **team** |
| 6a README | `README.md` (goal, architecture, milestone, `just install` → `just demo`) | pass |
| 6b code quality | `ruff check .` clean (D, ERA, T20), docstrings on public functions | pass |
| 6c report | `docs/intermediate_report.md`; length checked by render (§0); six TEAM TO WRITE blocks | **team** |
| General: seeds, offline, Mac | seed 7 in config, `utils/seed.py`; no runtime API; lock has macOS-arm64 wheels; intermediate smoke steps ran on an Apple Silicon GitHub Actions runner prior to final repo import (§8; superseded by `.github/workflows/mac-smoke.yml`) | pass (a teammate's own Mac run is still advised) |

## 3. Fresh-clone run log

Clean `debian:trixie-slim` container (x86_64), only git, curl and CA certificates added, commit `63b3c4f`; full log in `outputs/fresh_clone/run.log`. `just test`: 75 passed, 3 skipped in 54.25s (the release passes 107: tests were added after that commit).

| Step | Minutes |
|---|---|
| system | 0.3 |
| install uv 0.12.23 (astral installer) | 0.1 |
| clone 63b3c4f | 0.0 |
| just install (README path: uvx --from rust-just just install) | 13.2 |
| just evaluate (prepares data on first use) | 5.0 |
| just demo | 1.9 |
| just test | 0.9 |
| just lint | 0.0 |
| artefacts | 0.0 |

**Linux vs the committed Windows run** (`outputs/fresh_clone/metrics.json`, same checkpoints; this container run is one more `report_test` read, logged only inside the container): largest difference in any metric 1.6e-06 (BLAS rounding); other changed fields: `/config_hash`, `/git_sha`, `/platform`, `/python` (Python 3.14.8 here: uv installs the newest 3.14 patch; the config hash then differed by OS, fixed in f93825d). Container latency p95 208 ms per window, peak RSS 6.1 GB (this process also built the processed data on first use).

Re-run (Docker; from the repository root): `docker run --rm -v "$PWD:/src:ro" debian:trixie-slim sh /src/tools/fresh_clone.sh HEAD full`.

## 4. Decisions awaiting sign-off (`docs/decisions.md`)

| ID | Provisional choice | What to decide |
|---|---|---|
| D-LOCAL | Windows only for internal originators (public originators dropped, 78,141 rows) | Keep, or add responder-side windows? |
| D-LABEL | A window is an attack when ≥ 50% of its rows are attack rows; the 75 windows below that are excluded | Keep 50%? (hand-labelling is final-stage) |
| D-NOT-HOST-DISJOINT | Time-ordered but not host-disjoint splits (backdoor, dos and ransomware each come from 3 attacker hosts) | Accept and disclose (already in the report) |
| D-REPRO | Stated tolerance: exact on the same machine (confirmed: every epoch identical on rerun); within the 95% CI across platforms | Accept the wording |
| D-THRESH | P(normal) ≥ θ, then τ_m; θ at the 2% budget minus 0.5 points for strings | Keep, or try prior-corrected calibration with the plain max-probability rule? |
| D-STRING-VIEW | Strings can only escalate (≤ 0.5% extra benign escalation) | Keep? τ_s was set on validation for ≤ 0.5%; on test the strings escalated 17 of 2,006 (0.8%) benign windows |
| D-COST | Wrong-family malicious costs 1, like a false alarm | Price it differently? |
| D-PRIMARY | X = HGB leakage under the identical procedure (the literal max-prob row is also reported) | Which X does the instructor want? (question 2) |

## 5. TEAM TO WRITE list (in `docs/intermediate_report.md`, finish by **Fri 23 Oct**)

Suggested owners follow the role split. Each block lists its evidence, the questions it must answer and a word
budget.

| Block | Words | Suggested owner |
|---|---|---|
| Training behaviour (§3) | ≤ 40 | B (conn) + C (LoRA) |
| Baseline comparison (§3) | ≤ 70 | A |
| Calibration reading (§3) | 2 sentences, ≈ 45 words (rubric: 2–4) | B |
| Test-case discrepancy (§3) | ≤ 25 | C |
| Blockers and risks (§4) | ≤ 50 | A |
| Plan for the final (§5) | ≤ 70 | all; each role writes its part |

The budgets keep the report at three rendered pages (about 1 line spare); going over them pushes it to a fourth.
`just presubmit` also caps the whole report at 1,600 words as a proxy; the render is the real check.

Also review the *Status* row and the "Other targets" line in report §3: they are computed from the outputs
against the proposal's targets, but the judgement is yours.

## 6. Questions for the instructor

1. **10k cap.** We count labelled training items for every model project-wide: 6,000 windows + 2,500 strings = 8,500,
   with 1,500 reserved for the final stage. Validation and test items, and unlabelled self-supervised data, are not
   counted. Is that the intended reading?
2. **Primary metric baseline.** For "LightGBM + max-probability threshold, X%", is it acceptable to give the baseline
   the same open-world decision procedure as our system (fairer, X = 35.3%)? The literal max-probability rule
   gives 27.7%, and both are in the table.
3. **Test policy.** We report on a held-out `report_test` block now and keep a later `sealed_test` block plus
   UWF-ZeekData24 for one final read. Is that acceptable for the final?
4. **Report length.** The general constraints say 3–4 pages; §6c says 2–3. We aim for 3. Which governs?
5. **Grader container network.** `uv sync` downloads from pypi.org, files.pythonhosted.org, download.pytorch.org and
   download-r2.pytorch.org (CPU torch wheels, avoiding the ~3 GB CUDA wheel); `just install` from huggingface.co,
   data.mendeley.com, raw.githubusercontent.com and tranco-list.eu (Hugging Face and Mendeley may redirect to their
   storage CDNs); uv fetches Python 3.14 from releases.astral.sh if none is installed. Are these hosts reachable?
6. **Deviations.** Are these acceptable: scikit-learn HistGradientBoosting in place of LightGBM (system OpenMP
   dependency), and splits that are time-ordered but not host-disjoint (3 attacker hosts in some families)?

## 7. Actions that need your accounts (exact commands)

Nothing here is required for grading to work; the repo is self-contained.

```bash
# 1. Push the repository to a team GitHub account (private until the deadline)
gh auth login
gh repo create <team-org>/trilens --private --source . --remote origin --push
git push origin intermediate-rc

# 2. After the TEAM TO WRITE blocks are done and `just presubmit` passes
git tag -a intermediate-submission -m "Intermediate submission"
git push origin main intermediate-submission
```

- **TON_IoT redistribution** (only needed if you ever want to publish processed windows or demo logs). Ask the
  dataset authors (UNSW Canberra, Dr Nour Moustafa) for permission first. Until then, keep D-NO-REHOST: the recipes
  rebuild everything from the pinned mirror.
- **Data mirror risk.** TON_IoT comes from a third-party Hugging Face mirror (`mtasfi/ton-iot-with-pcap-payload`,
  pinned revision and sha256). If it disappears, re-host the 23 CSVs on a team Hugging Face dataset (after the
  authors' permission) and update `configs/artifacts.toml`. The sha256 values stay the same.

## 8. Mac smoke test (Apple Silicon, macOS ≥ 14; torch has no macOS wheel for older versions)

```bash
brew install uv just
```

```bash
git clone <repo> trilens && cd trilens && just install && just demo && just test
```

The lock was checked to have a cp314 macOS-arm64 wheel for every compiled package (torch comes from PyPI on macOS,
CPU/MPS; elsewhere from the PyTorch CPU index). During the intermediate milestone (pre-import archive history, now
superseded by `v1.4.2` `.github/workflows/mac-smoke.yml` and `tools/handoff/mac_clean_run.sh`), GitHub Actions ran
smoke checks on Apple Silicon macOS 14 and Linux aarch64 runners. A physical run on your own Mac is still required
for final-submission platform verification (`docs/final_handoff.md`).

## 9. Code map (one page): what each role owns and must be able to explain

Data flows `fetch → zeek (adapters + validation) → windows (featuriser) → splits/ledger → models → triage
(decision) → verdict → demo/evaluate`. Every arrow is a Pydantic contract or a typed array set (`WindowSet`).

**Role A: Data and Evaluation**

| Module | What it does | Key decisions |
|---|---|---|
| `data/fetch.py`, `configs/artifacts.toml` | Pinned downloads with sha256 | D-DATA, D-NO-REHOST |
| `data/prepare.py` | Raw CSV → windows, splits, ledger, quality reports (`outputs/data/`) | – |
| `data/splits.py` | Time-ordered blocks, embargo, held-out families/service, cross-split duplicates | D-SPLIT, D-DEDUP |
| `data/ledger.py` | The 10,000-item cap, enforced | D-LEDGER |
| `data/dataset.py` | Loading; `sealed_test` guard; test-access log | D-REPORT-TEST |
| `evaluation/baselines.py` | HGB baseline (the "LightGBM"), controls, string baselines | D-HGB |
| `evaluation/evaluate.py`, `bootstrap.py`, `results.py` | Every reported number, CIs, result contract | D-CI, D-PRIMARY |
| `pipeline/triage.py` (`operating_point`, `select_thresholds`) | Threshold tuner on validation | D-THRESH, D-COST |
| `pipeline/rules.py`, `configs/rules.toml` | Tier 0 rules | D-RULES |

**Role B: Traffic Models**

| Module | What it does | Key decisions |
|---|---|---|
| `data/windows.py` | Window builder and event featuriser, shared by training, evaluation and demo | D-NORM, D-MAX-EVENTS, D-UID-ORDER |
| `models/conn.py`, `models/train.py` (`train_conn`) | From-scratch Transformer, training loop, checkpoints | D-SCRATCH |
| `evaluation/calibration.py` | Temperature, ECE, reliability diagram | D-ECE |
| `models/stubs.py`, `pipeline/stages.py` | Tier-1 MLP, Edge-GNN, fusion, kNN OOD (typed stubs) | final stage |
| `models/params.py` | Parameter table and limits | – |

**Role C: Text and Product**

| Module | What it does | Key decisions |
|---|---|---|
| `data/strings.py` | Labelled string set from six sources, value-disjoint, held-out DGA families | D-STRINGS |
| `models/text.py`, `models/train.py` (`train_text`) | ModernBERT-base + LoRA | D-FINETUNE, D-ATTN |
| `data/zeek.py` (`read_zeek`) | Native Zeek input validator (TSV/JSON/gzip, size caps, reasons) | – |
| `pipeline/verdict.py`, `demo.py`, `feedback.py` | Verdict contract, `just demo`, mock feedback | D-SAMPLES |
| `data/samples.py` | Demo inputs rebuilt as native Zeek logs from validation windows | D-SAMPLES |

**Shared:**
- `utils/config.py`: every hyperparameter, validated.
- `utils/logs.py`: loguru.
- `utils/seed.py`.
- `utils/provenance.py`.
- `cli.py`: one subcommand per just recipe.

**Tests:**
- `test_schemas`: contracts.
- `test_splits`: split integrity, leakage, ledger.
- `test_models`: forward shapes, parameter limits, LoRA.
- `test_decision`: decision rule, thresholds, costs, ECE, bootstrap.
- `test_zeek`: adapters, malformed input.
- `test_demo`: demo ↔ evaluation parity.
- `test_guards`: ledger, sealed split, offline, dependencies.
