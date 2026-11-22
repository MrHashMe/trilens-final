# TriLens v1.0.0 Execution State

**Last Updated:** 2026-11-23  
**Current Phase:** Phase 0 (Forensic Fixes & Foundation -> Gate G0)  
**Gate Lock Status:**
- `G0` (Phase 0 Data, Splits, Ledger & Foundation): `IN_PROGRESS` (awaiting Role B `traffic_image.py:226` fix & one-time `TRILENS_REBUILD_LEDGER=1` prepare run)
- `G1` (Core Tri-View, LOFO Calibration & Hybrid Kill-Gate): `PENDING`
- `G2` (Ablations, Efficiency, Robustness & Lean UI): `PENDING`
- `G3` (Probes, Failures, Verification & Freeze): `PENDING`
- `G4` (One-Time Final Unseal, Reproduction & Report Submission): `PENDING`

## Invariant Status (`I1`–`I7`)
- **I1 (Sealed-Test & Split Hygiene):** `sealed_test` reads = `0`; `UWF-ZeekData24` reads = `0`; 15-pair causal dedup + pure-normal holdout implemented in `src/trilens/data/splits.py`.
- **I2 (10k Supervised Ledger Cap):** Planned budget `<= 9,500 / 10,000` (`windows<=6000`, `strings=2500`, `hard_neg_strings=300`, `hand_labelled_windows<=300`, `feedback_reservoir<=400`, `reserved=500`, `ssl_external_unlabelled=false`). Anti-swap guard + canonical window IDs (`toniot:<orig_h>|<slot>`) implemented in `src/trilens/data/ledger.py`.
- **I3 (Py 3.14 / uv / Mac arm64 / Offline):** `requires-python = ">=3.14,<3.15"`, zero `pip`/`uv pip`, Day-1 `streamlit==1.67.0` passed `uv lock` across `linux/x86_64`, `linux/aarch64`, `darwin/arm64` + Windows with native `cp314` wheels (`pyarrow 26.0.1`, `pandas 3.1.1`, `rpds-py 2026.9.1`).
- **I4 (Programmatic Param Caps):** Verified by Role B `models/params.py` (pending G0 verification).
- **I5 (Dual-Branch View 3 + Anti-Co-Adaptation):** `prepare.py` wired to call `windows.build_windows_with_images()` BEFORE `sample_events()` and BEFORE `del rows`, persisting `data/processed/traffic_images.npz`.
- **I6 (LOFO-Only Selection & Sign-Verified Calibration):** `src/trilens/evaluation/calibration.py` + `tests/test_calibration.py` passing (`5/5`, including 50:1 synthetic Bayes recovery `ECE < 0.02` + inverted-sign rejection + 5-fold cluster-CV gate).
- **I7 (Honesty & Zero Drift):** Only real executed outputs recorded below.

## Role A Completed Subtasks & Executed Commands
1. **Baseline repo bootstrap (`cdbb8d7`, tag `v0.2.0rc1`):** Extracted `trilens_intermediate.zip`, `git init -b main`, `uv sync --locked` (Python 3.14.7), baseline `uv run --locked pytest` -> `94 passed, 22 skipped`.
2. **Day-1 UI lock gate & artifact pins (`967a302`):**
   - `streamlit>=1.40,<2` resolved to `streamlit==1.67.0` with native `cp314` wheels across all 3 `required-environments`.
   - Updated `.gitignore` (`!/data/reference/`, `!/checkpoints/ablations/`).
   - Added 4 nullable fields to `src/trilens/data/schema.py` (`local_orig`, `local_resp`, `ssl_server_name`, `http_host`) + `"weird_name": "weird"` in `STRING_FIELDS`.
   - Expanded `src/trilens/utils/config.py`, `configs/default.toml`, and `src/trilens/utils/provenance.py` (`ReleaseManifest` extended with `tier1`, `image`, `fusion`, plus `is_working_tree_clean()`).
   - Pinned SHA-256 artifacts in `configs/artifacts.toml`:
     - `all_minilm_l6_v2`: HF rev `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` (6 files)
     - `attack_v19_2`: MITRE `attack-stix-data` commit `a8db2f52eb933c9c99060c123e088b3326d3a607` (`enterprise-attack-19.2.json`, 53.8 MB)
     - `cic2017`: CC BY 4.0 Zenodo `10.5281/zenodo.21469685` (5 Mon–Fri labeled Zeek Parquet files + summary CSV, 3,239,594 rows, 14 classes, µs timestamps)
3. **Full data & model fetch (`uv run --locked trilens fetch`):** All 10 groups / 95 files downloaded and SHA-256 verified (`exit 0`).
4. **Phase-0 Data Governance & Calibration Modules:**
   - `src/trilens/data/splits.py`: 15-pair `enforce_pairwise_dedup()` on both `content_hash` and `full_content_hash`, 25 `pure_normal_hosts` holdout (`excluded_host_train_period`), `host_family_matrix()`, `verify_zero_cross_split_collisions()`.
   - `src/trilens/data/ledger.py`: 5 active pools, canonical window IDs, post-G0 anti-swap guard, `add()`, `lock()`, universal `require()`.
   - `src/trilens/data/dataset.py`: `SealedReceipt`, `verify_sealed_receipt()`, `DirtyTreeError`, `ReceiptMismatchError`, `frozen_reproduction` logging to `logs/repro_access.jsonl`, View 3 `rasters`/`series`/`periodicity_peak` in `WindowSet`, `augment_with_context()`.
   - `src/trilens/data/uwf.py`: Fixed all 3 UWF bugs (`local_orig`, `local_resp`, `log_test_access("uwf_zeekdata24", ...)`).
   - `src/trilens/data/cic.py`: Directionality-preserving CIC-IDS2017 adapter (`D-CIC-LOCAL`), `floor_timestamps_1s()`, `cic_count_table()`.
   - `src/trilens/data/prepare.py`: Pre-subsampling View 3 image hook, 15-pair dedup assertion, `host_family_matrix.csv`, `cic_count_table.csv`, canonical ledger registration.
   - `src/trilens/evaluation/calibration.py` + `tests/test_calibration.py`: Sign-verified prior-shift recovery, L2 Bias+Temp scaling, binary text calibrator, 5-fold cluster-CV gate (`5/5` tests passed).
   - `ruff check` passed (`All checks passed!`) on all Role A source & test files.

## Open Blockers / Next Steps
- Waiting on Role B's 1-line fix in `src/trilens/data/traffic_image.py:226` (`pl.arange` Expr -> Series) before running one-time `TRILENS_REBUILD_LEDGER=1 TRILENS_LOCK_LEDGER=1 uv run --locked trilens prepare` to lock Gate `G0`.
- Recorded assumption: `ssl_external_unlabelled = false` until instructor explicitly approves external unlabelled SSL; UWF-ZeekData24 remains unopened until Phase-3 `approve_final_unseal`.
