# TriLens v1.0.0 Execution State

**Last Updated:** 2026-11-23  
**Current Phase:** Phase 1 COMPLETE (`G0=LOCKED`, `G1=LOCKED [PASS_PURE_NEURAL]`) -> Advancing into Phase 2 (Multi-Seed Release & Full Non-Sealed Evaluation Suite)  
**Gate Lock Status:**
- `G0` (Phase 0 Forensic Fixes, Data, 15-Pair Dedup, Pure-Normal Holdout, CIC-IDS2017 & Ledger Lock): **`LOCKED`**
- `G1` (Core Tri-View, 5-Fold LOFO, Calibration & Hybrid Kill-Gate): **`LOCKED (PASS_PURE_NEURAL)`** — `activate_hybrid = false` (`outputs/eval/lofo_summary.json`, `outputs/eval/lofo_gate_g1.json`, `D-GATE-G1`)
- `G2` (Ablations, Efficiency, Robustness & Lean UI): `IN_PROGRESS` (Role A eval engine + Role C UI/CLI/report tooling complete; awaiting Role B multi-seed release + `configs/thresholds.json`)
- `G3` (Probes, Failures, Verification & Code Freeze): `PENDING`
- `G4` (One-Time Final Unseal, Clean Reproduction & Report Submission): `PENDING`

## Invariant Status (`I1`–`I7`)
- **I1 (Sealed-Test & Split Hygiene):** `sealed_test` reads = `0`; `UWF-ZeekData24` reads = `0` (all 8 official CSVs, `20.94 MB`, blindly SHA-256 pinned in `configs/artifacts.toml` and verified via `trilens fetch --only uwf_zeekdata24` without opening any rows); `outputs/test_access.jsonl` untouched (6 historical intermediate `report_test` entries only). 15-pair causal dedup removed 38 cross-split duplicates (`dup_of_train=20`, `dup_of_val=14`, `dup_of_report_test=4`) with **0 remaining collisions across all 15 window pairs (both hashes) and all 3 string pairs** (`test_processed_split_integrity` PASS). 8 train-block pure-normal hosts (all 6 bridging hosts + 2 stratified) held out (`1,053` train windows moved to `excluded_host_train_period`), yielding 0 overlap with `train` and strict time monotonicity preserved.
- **I2 (10k Supervised Ledger Cap):** **`8,800 / 10,000`** registered and **`locked: true`** in `outputs/ledger.json` and `outputs/data/quality.json` (`windows=6,000`, `strings=2,500`, `hard_neg_strings=300`; planned supervised cap `9,500`; safety buffer `500`; `ssl_external_unlabelled=false`; CIC-IDS2017 = `0` ledger items). Fixed QA #34 IPv6 `canonical_window_id` prefix check in `src/trilens/data/ledger.py`, normalized all `1,213` IPv6 window keys in `outputs/ledger.json` (6,000/6,000 `toniot:` prefixed, exact same 6,000 windows), and verified `tests/test_splits.py` + `tests/test_guards.py` **`26/26 PASS`**. Anti-swap guard and universal `ledger.require()` verified in `tests/test_guards.py`.
- **I3 (Py 3.14 / uv / Mac arm64 / Offline):** `requires-python = ">=3.14,<3.15"`, zero `pip`/`uv pip`, Day-1 `streamlit==1.67.0` passed `uv lock` across `linux/x86_64`, `linux/aarch64`, `darwin/arm64` + Windows with native `cp314` wheels (`pyarrow 26.0.1`, `pandas 3.1.1`, `rpds-py 2026.9.1`).
- **I4 (Programmatic Param Caps):** `uv run --locked trilens params` PASSED with `violations=[]` across 6/6 instantiated final modules (0 stubs, 0 published-only rows): scratch aggregate `5,940,228 <= 50M`, pretrained+FT `173,993,092 <= 1B`, largest single `151,279,876 <= 200M`.
- **I5 (Dual-Branch View 3 + Anti-Co-Adaptation):** `prepare.py` extracted 16,476 Dual-Branch TON_IoT traffic images (`data/processed/traffic_images.npz`) and 6,437 CIC-IDS2017 traffic images (`data/processed/cic_traffic_images.npz`) BEFORE `sample_events()` and BEFORE `del rows`.
- **I6 (LOFO-Only Selection & Sign-Verified Calibration):** `src/trilens/evaluation/calibration.py` + `tests/test_calibration.py` (5/5 PASS including 50:1 synthetic Bayes recovery `ECE < 0.02`, inverted-sign rejection, and 5-fold cluster-CV gate); `src/trilens/evaluation/lofo.py` + `costs.py` implemented and unit-tested (`tests/test_decision.py` 22/22 PASS).
- **I7 (Honesty & Zero Drift):** Only real executed command outputs recorded below.

## Executed Gate G0 Evidence
| Command / Artifact | Observed Result |
|---|---|
| `uv sync --locked` (Python 3.14.7) | PASS (`streamlit==1.67.0`, `torch==2.14.1+cpu`, `polars==1.44.2`, `transformers==5.19.0`) |
| `uv run --locked trilens fetch` | PASS — all 10 groups / 95 pinned files SHA-256 verified (`toniot` 23, `modernbert` 5, `all_minilm_l6_v2` 6, `attack_v19_2` 1, `cic2017` 6, `tranco` 1, `umudga` 50, `phishing_urls` 1, `ua_browser` 1, `ua_tool` 1) |
| `TRILENS_REBUILD_LEDGER=1 uv run --locked trilens prepare` | PASS (86s) — TON_IoT `16,476` windows / `972,761` events / `16,476` images (digest `79be0e1eada0`); strings `4,825` (`2,800` tr / `675` va / `1,350` te); CIC-IDS2017 `3,239,594` rows -> `6,437` windows / `17` hosts (`0` rejects, `0` ledger items); ledger `8,800 / 10,000` locked (`locked: true`) |
| `uv run --locked trilens params` | PASS — `violations=[]`, 6/6 instantiated final models (`5.94M` scratch, `173.99M` pretrained+FT, `151.28M` max) |
| `uv run --locked trilens fetch --only uwf_zeekdata24` | PASS — 8 official UWF-ZeekData24 CSVs (`20.94 MB`) blindly SHA-256 pinned & verified (`0` rows read, `0` sealed reads) |
| 5-fold LOFO × 5-seed HGB baseline (`outputs/eval/lofo_hgb.json`) | COMPLETE — `known_macro_f1 = 0.8268`, `macro_lofo_leakage = 0.4728 ± 0.0011`, `macro_lofo_ood_auroc = 0.8123`, `benign_false_escalation = 0.0145`, `cost_s1 = 1471.70`, `cost_s0 = 1484.05` (per-family leakage: `scanning=1.000`, `dos=0.605`, `ddos=0.531`, `password=0.021`, `xss=0.000`, `injection=0.680`) |
| 5-fold LOFO Gate G1 (`outputs/eval/lofo_summary.json`, `lofo_gate_g1.json`) | **`PASS_PURE_NEURAL`** (`0` test reads) — TriLens known macro-F1 `0.9657` vs HGB `0.8268` (`+0.1389`), macro 6-family LOFO leakage `33.82%` vs `47.28%` (`-13.46 pp`), LOFO OOD AUROC `0.9316` vs `0.8123` (`+0.1192`), benign FPR `1.74% <= 2.0%`, S1 cost `790.3` vs `1471.7` (`-46.3%`); text val calibration ECE `0.0372 -> 0.0216` (`T=1.315, b=-0.720`) |
| Evaluation Engine (`scoring`, `metrics`, `evaluate`, `compare`, `ablations`, `robustness`, `probes`, `efficiency`, `failure_analysis`, `figures`) | IMPLEMENTED & VERIFIED (`65 passed, 1 skipped`, `ruff check` clean) — offline deterministic suite covering `report_test`, `CIC-IDS2017` + 1s-vs-µs parity, `A0–A11` (+ A6 OOD comparators & A11 C2 beacon injection), `R1–R6` (asserting R6 0.0% flips), `X1–X6`, `E1–E6` Pareto + 500 conn/s replay, 100%-coverage failure taxonomy, and publication PNG figures (`fig2`–`fig4`) |

## Recorded Assumptions & Open Items
- `ssl_external_unlabelled = false` (conservative default pending explicit instructor approval).
- `UWF-ZeekData24` remains unopened (`0` reads) until approved Phase-3 final freeze (`approve_final_unseal`).
- Bumping `pyproject.toml` version `0.2.0rc1` -> `1.0.0` + `uv lock` before Phase 3 freeze.
- Next (Phase 1 -> 2): Evaluate Gate G1 kill-gate once Role B finishes 5-fold neural LOFO, then execute full offline evaluation suite once release + ablation checkpoints and `configs/thresholds.json` are written.
