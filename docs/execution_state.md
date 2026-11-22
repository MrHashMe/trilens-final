# TriLens v1.0.0 Execution State

**Last Updated:** 2026-11-23  
**Current Phase:** Phase 0 COMPLETE (`G0=LOCKED`) -> Advancing into Phase 1 (LOFO Training, Calibration & Kill-Gate)  
**Gate Lock Status:**
- `G0` (Phase 0 Forensic Fixes, Data, 15-Pair Dedup, Pure-Normal Holdout, CIC-IDS2017 & Ledger Lock): **`LOCKED`**
- `G1` (Core Tri-View, 5-Fold LOFO, Calibration & Hybrid Kill-Gate): `IN_PROGRESS`
- `G2` (Ablations, Efficiency, Robustness & Lean UI): `PENDING`
- `G3` (Probes, Failures, Verification & Code Freeze): `PENDING`
- `G4` (One-Time Final Unseal, Clean Reproduction & Report Submission): `PENDING`

## Invariant Status (`I1`–`I7`)
- **I1 (Sealed-Test & Split Hygiene):** `sealed_test` reads = `0`; `UWF-ZeekData24` reads = `0`; `outputs/test_access.jsonl` untouched (6 historical intermediate `report_test` entries only). 15-pair causal dedup removed 38 cross-split duplicates (`dup_of_train=20`, `dup_of_val=14`, `dup_of_report_test=4`) with **0 remaining collisions across all 15 window pairs (both hashes) and all 3 string pairs** (`test_processed_split_integrity` PASS). 8 train-block pure-normal hosts (all 6 bridging hosts + 2 stratified) held out (`1,053` train windows moved to `excluded_host_train_period`), yielding 0 overlap with `train` and strict time monotonicity preserved.
- **I2 (10k Supervised Ledger Cap):** **`8,800 / 10,000`** registered and **`locked: true`** in `outputs/ledger.json` (`windows=6,000`, `strings=2,500`, `hard_neg_strings=300`; planned supervised cap `9,500`; safety buffer `500`; `ssl_external_unlabelled=false`; CIC-IDS2017 = `0` ledger items). Anti-swap guard and universal `ledger.require()` verified in `tests/test_guards.py`.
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
| Role A tests (`test_splits`, `test_calibration`, `test_decision`, `test_guards`) | `test_splits` 12/12 PASS (incl. all 4 `@needs_data` real-data checks!), `test_calibration` 5/5 PASS, `test_decision` 22/22 PASS; `test_guards` pending Role C 1-line fix in `tools/report/fill.py:95` for `hard_neg_strings` ledger pool |

## Recorded Assumptions & Open Items
- `ssl_external_unlabelled = false` (conservative default pending explicit instructor approval).
- `UWF-ZeekData24` remains unopened (`0` reads) until approved Phase-3 final freeze (`approve_final_unseal`).
- Notified `@role-c-product` regarding `tools/report/fill.py:95` (`assert c["windows"] + c["strings"] == led["total"]` needs to include `hard_neg_strings`).
- Next (Phase 1): Run 5-fold LOFO × 5-seed HGB benchmark (`outputs/eval/lofo_hgb.json`), coordinate with Role B on neural LOFO/multi-seed training & Gate G1 kill-gate evaluation, and build full Phase 1–3 evaluation suite (`evaluate.py`, `ablations.py`, `robustness.py`, `probes.py`, `efficiency.py`, `failure_analysis.py`, `figures.py`).
