# TriLens — Multi-Round Verification, Adversarial QA & Hardening Log

**Releases Covered:** `v1.0.0` (initial blind freeze `bd1461a`, archived untouched under `outputs/eval/v1_0_*`), `v1.1.0` (post-audit iteration `8057b3a`, archived under `outputs/eval/v1_1_*`), `v1.2.0` (precision polish `86049f5`, tagged `v1.2.1-submission` at `d7c3905`), `v1.3.0` (zero-retrain scientific rigor, `a89b771`), `v1.4.0` (workbook audits & visual/CLI hardening, `3f61ae1`), and `v1.4.1` (zero-unseal strict professor audit & independent adversarial closure — **0 new sealed reads**)  
**Audit Policy:** Independent read-only verification passes execute strictly inside isolated clean clones outside the repository; fixes are implemented by module owners with permanent regression tests in `tests/`. Full Rounds 1–10 audit history lives here so `docs/final_report.md` stays concise and reader-focused.

## 1. Governance & Integrity Invariant

- **Untouched `v1.0.0` Blind & `v1.1.0` Archives:** Every one-read `v1.0.0` blind test artifact (`v1_0_metrics.json`, `v1_0_sealed_metrics.json`, `v1_0_sealed_receipt.json`, `v1_0_uwf_metrics.json`, `v1_0_uwf_posthoc_localnets.json`) and `v1.1.0` post-audit artifact (`v1_1_*`) is permanently archived under `outputs/eval/`.
- **Append-Only Test Audit Trail:** Existing lines in `outputs/test_access.jsonl` are never rewritten or deleted; clean-checkout reproductions route sealed reads to gitignored `logs/repro_access.jsonl`.
- **10,000-Item Supervised Ledger:** Monotonically appended (`8,800 -> 8,950 -> 9,050 / 10,000`, `0` swaps, locked) with universal pre-step-0 `Ledger.require()` enforcement.

## 2. Executive Summary Across Verification Rounds 1–10

| Round | Focus & Attack Surface | Verification Track | Findings (C/H/M/L) | Resolved in Code | Disclosed | Status |
|---|---|---|---|---|---|---|
| Round 1 | Clean-room air-gapped clone, poisoned HTTP/HTTPS proxy, full `just evaluate`, `just clean`, `tools/fresh_clone.sh` | Clean-Room QA | 0 / 2 / 3 / 1 (6) | 6 / 6 | 0 | Verified PASS |
| Round 2 | 53 live CLI runs + 9 deep probes across 20+ adversarial Zeek/Security Onion torture fixtures | Adversarial Fuzz | 2 / 8 / 6 / 2 (18) | 16 / 18 (v1.0) -> 18 / 18 (v1.2) | 2 (`R2-H2`, `R2-H8`, fixed live in v1.2) | Verified PASS |
| Round 3 | Headless Streamlit `AppTest` UI torture, CLI UX, corrupt feedback/baseline recovery, 6-signal monitoring, evidence & counterfactual audit | Product & UI QA | 0 / 3 / 1 / 1 (5) | 5 / 5 | 0 | Verified PASS |
| Round 4 | Security/XSS/deserialization audit, 62 Pydantic `StrictModel` fuzz probes, 100k-event tensor extremes, static hygiene | Security & Fuzz | 0 / 3 / 4 / 2 (9) | 9 / 9 | 0 | Verified PASS |
| Round 5 | Clean-clone air-gap reproduction, visual PNG/PDF inspection, compound nightmare attacks (34/34 pass) | Final Pre-Audit QA | 0 / 3 / 2 / 5 (10) | 10 / 10 | 0 | Verified PASS |
| Round 6 (`v1.1.0`) | Post-audit remediation across baselines, production MiniLM backbone, live unseen captures, Stage-1 kNN, `bytes_s`, Tier-1 skip, real monitoring/feedback, and PDF layout | Full `v1.1.0` Audit Remediation | All Tier 1–3 audit items | Implemented in `v1.1.0` | `v1.0.0` blind vs `v1.1.0` post-audit separated | Archived in `v1_1_*` |
| Round 7 (`v1.2.0`) | Precision polish resolving live `P1`/`P2`/`U9`/`R2-H2`/`R2-H8`, `sealed_test` FPR & `known_missed` regressions, `X1` CDN FPR, `R1`/`R5` tensor perturbation, `D-LABEL` audit, and zero `-dirty` SHAs | `v1.2.0` Precision Polish | All residual `v1.1.0` items | 19/19 live clinic regression PASS, 0 `-dirty` SHAs | All `v1.0`/`v1.1`/`v1.2` + raw/cal HGB reported | Verified PASS |
| Round 8 (`v1.3.0`) | External critical review remediation (`C1–C8`, `H1–H13`, `M5`): 3-tier evidence hierarchy, matched-FPR curves, 7-subset × 5-seed refit ablations + late fusion, 5-seed full pipeline + host-disjoint CV, host-clustered CIs, raw HGB on CIC/UWF, separated verdict confidence semantics, H11 instructor gauntlet, blinded handoff kit, plain-English report rewrite, and honest ownership/viva package | Zero-Retrain Submission Rigor | All critical & high-ROI audit items | Implemented with 0 Stage-1 retraining & 0 new sealed reads | `outputs/test_access.jsonl` locked at exact 50 lines | Verified PASS |
| Round 9 (`v1.4.0`) | Final multi-angle audit across scientific eval, 4 workbook experiments (#3/#8/#9/#12), runtime/CLI/UI/study harness, figure visuals (Fig 1–5), and docs/PDF layout | Final `v1.4.0` Verification | All P0/P1/P2 audit findings | 100% resolved with 0 Stage-1 retraining & 0 new sealed reads | `outputs/test_access.jsonl` locked at exact 50 lines | Verified PASS |
| Round 10 (`v1.4.1`) | Cold-start strict professor A-to-Z review + live adversarial gauntlet (`[A1]`–`[C2]`, `[NEW-1]`, `[NEW-3]`, `[NUL]`, IPv6/`cannot_assess` pseudonymization, R6 bijectivity, feedback gate, monitoring probes) | Strict Professor & Independent Audit | 20+ zero-unseal defects + 2 frozen limitations (`[B2]`, `[C2]`) | 100% of zero-unseal fixes verified with regression tests | `[B2]` 1-DNS bypass & `[C2]` `curl` FP disclosed in viva guide | Verified PASS |

---

## 3. Round 1 — Clean-Room Air-Gapped Reproduction & Recipe Torture

- **Environment:** Isolated `git clone` (`uv sync --locked --offline`) under `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, and poisoned proxies (`http://127.0.0.1:9`).
- **Verified passing:** Zero outbound network attempts across `just demo-cli`, `just predict`, `just calibrate-site`, `just feedback-retrain`, `just params`, and full `just evaluate`, with `0.000000` drift on ML/governance metrics and byte-identical `outputs/test_access.jsonl`.

| ID | Sev | Area | Defect Observed | Fix Commit(s) | Resolution & Verification |
|---|---|---|---|---|---|
| `R1-H1` | HIGH | Product / Report | `just presubmit` failed after `just evaluate` due to CPU wall-clock jitter on `E1–E5` timings. | `08fefe7` | Added `_normalize_hw_timing()` in `tests/test_presubmit.py` masking wall-clock ms/RSS/throughput/OS tokens while preserving exact equality on all ML/governance numbers. |
| `R1-H2` | HIGH | Product / Scripts | `tools/fresh_clone.sh` invoked interactive `just demo` (blocking headless Linux containers). | `08fefe7` | Switched to headless `just demo-cli`, `just predict samples/demo_synthetic/clinic_c2_beacon`, and `just presubmit` with LF line endings. |
| `R1-M1` | MED | Data / Eval | Non-deterministic CSV pivot/sort order and Windows CRLF in `csv.DictWriter`. | `ee57f88` | Enforced deterministic column order, `"family"` tie-breakers, and `lineterminator="\n"` across evaluation CSV writers. |
| `R1-M2` | MED | Evaluation | Single-pass CPU jitter made `E2_lru_cache` measure slower than `E1_baseline_fp32`. | `ee57f88`, `ed7fec7`, `55365ec` | Added warmup batch + median-of-3 replay timing in `efficiency.py`. |
| `R1-M3` | MED | Data / Hygiene | Untracked `outputs/predict/` dirtied `git status`; 2 JSON files retained `-dirty` SHAs. | `4dcca33`, `ed7fec7` | Added `/outputs/predict/` to `.gitignore`; refreshed JSON provenance on clean tree. |
| `R1-L1` | LOW | CLI | `just clean` left temporary multi-seed/sweep checkpoints (`checkpoints/*_s*`, `sweep_*`, `lofo_*`). | `08fefe7` | Extended `cmd_clean` in `src/trilens/cli.py` to prune temp globs while protecting `checkpoints/release/` and `checkpoints/ablations/`. |

---

## 4. Round 2 — Adversarial Unseen-Input & Zeek Protocol Fuzzing

- **Scope:** 53 live `trilens predict` / `just predict` CLI runs + 9 deep probes across 20+ adversarial Zeek TSV/JSON fixtures (`rc=0`, 0 RFC-8259 JSON violations, 0 schema violations).

| ID | Sev | Area | Defect Observed | Fix Commit(s) | Resolution & Verification |
|---|---|---|---|---|---|
| `R2-C1` | CRIT | Zeek Parser | Mid-file `#close` + `#fields` in concatenated rotated Zeek TSV overwrote headers without flushing buffered rows (swapping IPs / `ShapeError`). | `08fefe7` | Flush buffer before header changes in `zeek.py`; `pl.concat(..., how="diagonal_relaxed")`. Verified in `test_zeek.py`. |
| `R2-C2` | CRIT | Windows / CLI | Explicit `--local-nets` ignored on stock `zeek -r` captures (`local_orig=F`), returning `no_local_hosts`. | `eeda35e`, `08fefe7` | Added `force_local_nets: bool` override in `windows.py`/`demo.py` plus safe RFC1918/ULA fallback with warning when all `local_orig=F` (keeping blind `uwf.py` untouched). |
| `R2-H1` | HIGH | Zeek Parser | Over-length HTTP URIs (`>8,192` chars) or user agents (`>2,048`) dropped entire `conn.log` rows. | `08fefe7` | Truncate all 10 `ConnRecord` string fields to exact `max_length` before `contract_rejects` with logging (`zeek.py`). |
| `R2-H2` | HIGH | Triage / Rules | Non-monotonic `D_text` blind spot & prior-shifted `tau_text_high=0.92` (`>=0.979` raw) blocking live `../../etc/passwd\x00.png` & JSON `\u0000` URIs. | `032261a` -> `7a79ca2`, `3a5ddfd` | Fixed end-to-end in `v1.2.0` via dev-traced `R004` CWE-158 null-byte URI rule (matching raw URIs before display stripping) + raw-space `tau_text_high=0.90` + `require_normal_argmax=True`. Verified live 3/3 (`R2-H2a/b/c`). |
| `R2-H3` | HIGH | Zeek / CLI | Rotated Zeek filenames (`conn.*.log*`, `conn-*.log*`), multi-shard dirs, & nested subdirs dropped. | `08fefe7` | Multi-shard discovery under shared byte budget (`zeek.py`) + recursive `_expand_predict_inputs` (`demo.py`). |
| `R2-H4` | HIGH | Zeek Parser | UTF-8 BOM (`\ufeff`) broke Zeek TSV & JSON logs. | `08fefe7` | Strip UTF-8 BOM in streaming TSV and JSON readers (`zeek.py`). |
| `R2-H5` | HIGH | Zeek / UI | `NaN`/`Infinity` bypassed `read_zeek()` and crashed UI visual renderer. | `08fefe7` | Reject non-finite floats via `~is_finite()`, JSON `parse_constant` guard (`zeek.py`), and finite `ts` filter (`ui/app.py`). |
| `R2-H6` | HIGH | Zeek Parser | Millisecond/microsecond/nanosecond epochs shattered 1 real window into far-future windows. | `08fefe7` | Auto-scale ms/us/ns epoch timestamps to seconds with warning (`zeek.py`). |
| `R2-H7` | HIGH | Windows / CLI | Corrupt sibling `.labels.json` & host-bit/invalid `--local-nets` caused uncaught crashes. | `eeda35e`, `08fefe7` | Safe `.labels.json` loader (`demo.py`), `ip_network(..., strict=False)` (`windows.py`, `demo.py`), and clean CLI `SystemExit` (`cli.py`). |
| `R2-H8` | HIGH | Models / Strings | Hard-benign enterprise domain shift (`Windows Update` bulk HTTPS, `Zoom UDP`, Windows UPnP UAs). | `032261a` -> `7a79ca2`, `3a5ddfd` | Resolved live in `v1.2.0`: both `R2-H8a` (Windows Update bulk HTTPS, `normal`, `d_knn=0.256`) and `R2-H8b` (Zoom UDP, `normal`, `d_knn=0.211`) pass cleanly via `550/125/230` hard negatives, DNS-row dropout, and cluster-bootstrap `lambda_ood`. |
| `R2-M1` | MED | Zeek Parser | Custom `#unset_field` / `#empty_field` directives ignored. | `08fefe7` | Dynamically parse and apply per-header `#unset_field` and `#empty_field` (`zeek.py`). |
| `R2-M2` | MED | Zeek Parser | Literal `"-"` `uid` joined unrelated `weird.log` rows onto every connection. | `08fefe7` | Normalize unset/empty `uid` to null before companion joins (`zeek.py`). |
| `R2-M3` | MED | Zeek Parser | Colliding extra site columns (`has_dns`/`dns_query`) in `conn.log` broke validation. | `08fefe7` | Drop colliding extra columns in `conn.log` before companion joins (`zeek.py`). |
| `R2-M4` | MED | Hygiene | `just predict` wrote untracked `outputs/predict/`, tainting `git_sha`. | `4dcca33` | Added `/outputs/predict/` to `.gitignore`. |
| `R2-M5` | MED | Zeek Parser | Duplicate `#fields` / invalid `#separator` leaked raw exceptions instead of `InputError`. | `08fefe7` | Caught and wrapped malformed header errors as structured `InputError` (`zeek.py`). |
| `R2-M6` | MED | Zeek / Windows | Uppercase `proto="TCP"`, `#fields`-only TSV, & root-dot DNS `"."` -> empty `"[dns] "`. | `eeda35e`, `08fefe7` | Lowercased `proto`, supported `#fields`-only TSV (`zeek.py`), skipped empty/root-dot DNS strings (`windows.py`). |
| `R2-L1` | LOW | Zeek Parser | Full host path leaked in `cannot_assess` `detail` on missing paths. | `08fefe7` | Emitted `path.name` only in missing-path diagnostics (`zeek.py`). |
| `R2-L2` | LOW | Windows / Demo | Raw NUL/control bytes & unbounded strings emitted in `evidence.top_strings`. | `eeda35e`, `08fefe7` | Added `sanitize_display_string(text, max_len=256)` (`windows.py`, `demo.py`). |

---

## 5. Round 3 — Interactive UI, CLI UX, Feedback Loop, Monitoring & Evidence Audit

| ID | Sev | Area | Defect Observed | Fix Commit(s) | Resolution & Verification |
|---|---|---|---|---|---|
| `R3-H1` | HIGH | Streamlit UI | `"Custom Path"` hid CIDR override, bypassed `_expand_predict_inputs`, mis-wired `force_local_nets`, and crashed on invalid CIDR. | `0555aad` | Always render `"Local CIDRs override (optional)"`, loop `_expand_predict_inputs` with `force_local_nets=bool(local_nets_str.strip())`, catch `ValueError` -> `st.error(...)` (`ui/app.py`, `test_ui.py`). |
| `R3-H2` | HIGH | UI / Feedback | Corrupt `feedback.jsonl` / `site_baseline.json` bricked UI boot & retrain; >500-char notes crashed Streamlit. | `0555aad` | Skip malformed JSONL lines with warning (`feedback.py`), catch corrupt baseline (`ui/app.py`), enforce `max_chars=500`/`64` and `st.error(...)` guards (`test_ui.py`). |
| `R3-H3` | HIGH | Streamlit UI | Cached UI boot rendered fake all-zero Traffic Image & periodicity plots for non-first captures. | `0555aad` | Built per-verdict source map (`load_cached_demo_sources`) so each capture renders its true raster & periodicity; returns `None` + caption when unavailable (`ui/app.py`, `test_ui.py`). |
| `R3-M1` | MED | Monitoring | `calibrate-site` on 0 assessable windows silently overwrote `site_baseline.json` with empty baseline. | `0555aad` | Refused 0 assessable windows with `ValueError` in `calibrate_site_from_verdicts()` (`monitor.py`) and clean CLI/UI error handling (`test_monitoring.py`). |
| `R3-L1` | LOW | CLI | Invalid CLI feedback/calibration arguments printed raw Python tracebacks. | `0555aad` | Caught argument/validation errors cleanly via `SystemExit` (`cli.py`). |

---

## 6. Round 4 — Security, Deserialization, Pydantic `StrictModel` Fuzzing & Tensor Extremes

- **Scope:** Secrets/host-path scan, zip-bomb/byte-budget guards, extreme tensors across all 6 neural models (including a 100,000-event window in 1.35s), and 62 hostile Pydantic `StrictModel` probes.

| ID | Sev | Area | Defect Observed | Fix Commit(s) | Resolution & Verification |
|---|---|---|---|---|---|
| `R4-H1` | HIGH | Serialization | Unsafe `np.load(..., allow_pickle=True)` on `dtype=object` arrays in `attack_index.npz` and `lofo_oof_seed7.npz`. | `0555aad`, `7706441`, `0e5d90c` | Migrated both `.npz` archives to pure `dtype=np.str_` (zero `object`/pickle arrays), enforced `allow_pickle=False` (`test_retrieval.py`, `test_triage.py`). |
| `R4-H2` | HIGH | Streamlit UI | Untrusted Zeek strings & analyst feedback rendered unescaped in Streamlit Markdown (`![x](http://...)` injection). | `0555aad` | Added `escape_markdown()` across all untrusted interpolated UI text (`ui/app.py`, `test_ui.py`). |
| `R4-H3` | HIGH | Zeek Parser | `_find_logs` regex matched sibling `conn.labels.json`, breaking `read_zeek()`. | `0555aad` | Explicitly excluded `*.labels.json` in `_find_logs()` (`zeek.py`, `test_zeek.py`). |
| `R4-M1` | MED | Schemas | 18/62 hostile Pydantic `StrictModel` semantic & nested-dict probes accepted invalid states. | `1b07912`, `0e5d90c`, `0555aad` | Closed all semantic gaps across `Config`, `Thresholds`, `Verdict`/`Evidence`, `Rule`/`RuleSet`, `FeedbackRecord`, and `SiteBaseline`/`SignalStatus` (62/62 hostile probes rejected). |
| `R4-M2` | MED | Calibration / Triage | `ZeroDivisionError`/`IndexError`/`NaN` on boundary `pi_str`/`pi_win` (`0.0`/`1.0`) or empty calibration arrays. | `1b07912`, `0e5d90c` | Clamped priors to `[1e-7, 1 - 1e-7]` and guarded empty `ece_table`/`nll_score`. |
| `R4-M3` | MED | Triage / UI | Silent `except Exception: pass` blocks in `_filter_strings_for_text` (`triage.py`) and UI periodicity fallback (`ui/app.py`). | `0e5d90c`, `0555aad` | Narrowed exception handling with `logger.warning(...)` and removed silent fallback. |
| `R4-M4` | MED | Streamlit UI | UI `"Custom Path"` hid Local CIDRs override (duplicate of `R3-H1`). | `0555aad` | Resolved jointly with `R3-H1`. |
| `R4-L1` | LOW | Zeek Parser | Zeek TSV starting with `#set_separator` before `#fields` rejected. | `0555aad` | Accepted any leading `#` Zeek header directive (`zeek.py`, `test_zeek.py`). |
| `R4-L2` | LOW | Docs / Lint | Missing docstrings on 4 internal helpers. | `1b07912`, `0e5d90c` | Added concise Google-style docstrings. |

---

## 7. Round 5 — Compound Nightmare Re-Attack & Pre-Audit Presentation Polish

- **Compound Adversarial Re-Attack:** 34 / 34 adversarial checks passed (22/22 Round 2–4 re-attacks + 5 compound nightmare suites: 11-hazard kitchen-sink Zeek directory, 16/16 zero-pickle `.npz` sweep, UI corrupt-state gauntlet, 62/62 Pydantic fuzz probes, boundary math).
- **Presentation Polish (`ad03e2a`, `1d23abe`):** Fixed `A6b` unescaped `||` column split (`_md_cell`), upgraded Fig 2 to 3 panels with per-bin counts and `S0–S4` sensitivity, replaced split Mermaid diagram with static `fig1_architecture.png`, added Table 3b proposal targets, guarded empty Streamlit `"Custom Path"`, and removed deprecated `use_container_width` calls.

---

## 8. Round 6 (`v1.1.0`) — Comprehensive Post-Audit Remediation

Following an independent strict examination of `v1.0.0`, all untouched `v1.0.0` blind baseline results were archived under `outputs/eval/v1_0_*` and a transparently versioned **`v1.1.0`** release resolved every technical, experimental, product, and reporting finding:

1. **Baselines & Evaluation Rigor:** Added **Calibrated HGB** (`fit_validated_calibrator` on HGB, both same-procedure and max-prob) on `report_test`, `sealed_test`, zero-shot CIC-IDS2017, and UWF; added complete `HGB + max-prob` row to Report Table 3b; added auxiliary host-disjoint multi-host attack folds (`scanning`, `ddos`, `password`); reported test ECE for all 4 views (`conn`, `image`, `text`, `fusion`); re-optimized `cost_sensitivity.csv` thresholds per `S0–S4`; fixed `robustness.py` full-raster L0 baseline; replaced fabricated `E5` latency/F1 with real per-batch timings; fixed `failure_analysis.py` benign FP sub-bucketing (`benign_traffic_disagreement`, `heldout_http_shift`, `benign_text_fp`, `ood_knn_fp`).
2. **Models, OOD & Live Reliability:** Promoted fine-tuned **`all-MiniLM-L6-v2` (`22.71M`)** to production Modality 2 (`450/110/200` apex-disjoint enterprise UPnP/DNS + dynamic-DNS C2 + SQLi/traversal corpus, `8,950 / 10,000` locked ledger); wired `series[:, 1, :]` (`bytes_s`) + outbound byte-asymmetry MLP into `TrafficImageCNN`; added `has_dns` dropout (`p=0.20`) to `ConnTransformer`; switched `DeepKNN` to Stage-1 `[z_conn || z_img]` 512-d space; fixed `R2-H2` (`require_normal_argmax=True`, monotonic `tau_text_high`); implemented genuine Tier-1 short-circuit skipping of Tier-2 compute + site-calibrated `benign_string_cache`; disabled phantom SWA and ran matched-epoch OFAT & matched-calibration `A4`.
3. **Monitoring, Feedback, UI, CLI & PDF Polish:** Replaced scripted `rng.beta` drift simulation with a **real frozen-verdict 3-regime replay** (`val` benign -> unseen `backdoor` + 80% string blackout -> `normal:http` + real `samples/malformed/*`) using Wilson score bounds (0 Regime-1 false alerts, `<= 25` window shift SLA) and refit `site_baseline.json` on 200 real benign `val` windows; replaced 8-D Gaussian feedback stub with a **bounded non-mutating logistic calibration dry-run over real frozen TriLens embeddings** + committed 10-record `outputs/feedback/sample_feedback.jsonl`; fixed UI `Monitor: WARMING UP (n/20)` badge and Detail Drawer per-view `conn_probs`/`image_probs` bar/table; replaced hardcoded `"periodic/burst"` counterfactual with data-driven trigger text; wired cached single-process `trilens evaluate-all` and `just predict DIR [OUT] [LOCAL_NETS]`; fixed `_quarto.yml` + `tools/report/typst_figures.lua` so `quarto render docs/final_report.md --to typst` compiles cleanly with exit 0, zero table collisions, and complete References & `NOTICE`.

---

## 9. Round 7 (`v1.2.0`) — Precision Polish & Clinic Regression Suite (19/19 PASS)

Following independent zero-bias re-examination of `v1.1.0` (`outputs/eval/v1_1_*` permanently archived beside untouched `v1_0_*`), `v1.2.0` (`86049f5`, `mode="v1_2_post_audit_eval"`) resolved every remaining live-capture, calibration/FPR, evaluation, and provenance residual:

1. **19 / 19 Live Clinic Regression Suite (`0 FAIL`, built during development):** Verified offline and via `trilens predict` across `U1–U4` (`normal`), `U5` stealth scan (`ood_knn=0.597`), `U6` SSH stuffing (`ood_knn=0.271`), `U7` & `P2` `duckdns.org` C2 (`views_disagree`, raw `text_p=0.961 >= 0.90`), `U8` SQLi (`views_disagree`, `text_p=0.959`), `U9` 70 MB direct-IP exfiltration + 10 bg (`ood_knn=0.512`, `D_tr=0.615`) & `P3` (`ood_knn=0.626`), `U10a/b`, `P1` 150 benign SSL flows without `dns.log` (`normal`, `d_knn=0.209`, fixed via full `service=dns` row + Branch-A col-1 dropout `p=0.25`), `R2-H2a/b/c` (`malicious`, `R004` CWE-158 null-byte URI rule + raw `tau_text_high=0.90`), and `R2-H8a/b` (`normal`).
2. **Metric & Cross-Dataset Gains Without Regressions:** `report_test` F1 `0.9407` (beats Calibrated HGB `0.9296`), benign FPR `1.40% <= 2.0%`, OOD `0.9532`, `0/26` Tier-1 ransomware drops; `sealed_test` F1 `0.8794`, FPR `3.65%` (`normal:http` `11.72% -> 1.67%`), `known_attack_missed` `3.56%` (vs `12.30%`), Cost S1 `890.1` (`-30%` vs `v1.1.0`, `-60%` vs Calibrated HGB `2,201.0`); zero-shot `CIC-IDS2017` recall `88.50%`, FPR slashed 9× (`23.05% -> 2.52%`), Cost S1 `141.4`; `UWF --local-nets` recall `78.80%`, Cost S1 `3,535.6` (vs Calibrated HGB `15,708.1`); `X1` unseen CDN FPR cut `7.38% -> 2.67%` via `550/125/230` multi-TLD apex-disjoint hard negatives (`9,050 / 10,000` locked ledger, 0 swaps); Gate G1 `PASS_PURE_NEURAL`.
3. **Evaluation, Figures, Report & Provenance Hygiene:** Eliminated the `R1`/`R5` `L0 -> L1` subsampling cliff via direct full-tensor perturbation; added read-only `D-LABEL` `30%/50%/70%` sensitivity audit (`outputs/eval/ambiguous_label_sensitivity.json`); updated `probes.py` (`all-MiniLM-L6-v2` hypothesis, `X2` periodic + random e2e, `X4` top-30 + random-30); redesigned `fig1_architecture.png` (0 crossing arrows) and dual-bar `fig4b`; included raw `HGB (same-proc)` in Table 3c, `A5` note in §4.1, `reliability_all_views.png` in §5.1, and `sealed_test` FPR clinic scaling in §8; achieved **0 `-dirty` SHAs** across all `v1.2.0` `outputs/` artifacts.

---

## 10. Round 8 (`v1.3.0`) — Zero-Retrain Scientific Audits, Instructor Hardening & Plain-English Rewrite

Following a comprehensive critical review of `v1.2.1-submission` (`d7c3905`), `v1.3.0` addressed all presentation, statistical, and operational rigor gaps **without retraining Stage-1 encoders and without a fourth sealed-test read** (`outputs/test_access.jsonl` verified byte-identical at 50 lines):

1. **Evaluation Integrity & Scientific Audits (`C1–C4`, `H1–H8`, `H12`, `M5`):** Relabeled every table into explicit evidence tiers (**Tier A Blind**, **Tier B Held-Out Reused**, **Tier C Validation**); added matched-FPR operating curves and exact S1 cost decomposition — `72.4%` (44 sparse 1–2 event unknown windows); ran 7-subset × 5-seed refit modality ablations + Shapley values + two simple late-fusion baselines; ran all 5 seeds through the full pipeline (LOFO, 3-fold host-disjoint CV, `report_test`, plus 0-retrain 5-seed ensemble); added seen-vs-new-host stratification and host-clustered / Clopper–Pearson CIs; audited text string coverage, dataset-identity shortcuts, threshold stability, class-wise/shift calibration, base-rate alert budgets, near-duplicates, and raw HGB on `CIC-IDS2017` and `UWF-ZeekData24`.
2. **Product Semantics & Instructor Readiness (`H11`, `C7`):** Separated verdict confidence fields (`class_probability`, `review_priority`, `rule_evidence`) in `Verdict` and the Streamlit UI; added explicit `local_host_coverage` diagnostics with actionable `cannot_assess` guidance on public-IP captures; added helpful `conn.log.labeled` error guidance + `tools/convert_conn_labeled.py` Stratosphere adapter; added automated instructor input gauntlet (`tests/test_instructor_gauntlet.py`); fixed `.github/workflows/mac-smoke.yml` headless CI and ported the blinded `tools/handoff/` kit.
3. **Plain-English Report & Honest Ownership Package (`C5`, `C6`, `C8`, `H13`):** Rewrote `docs/final_report.md` in plain English (`2,300–2,600` prose words, `<= 8` pages compiled Typst PDF, 0 code identifiers in body prose, 0 orphaned captions), corrected all five concrete factual errors and Table 3b statuses, upgraded `tools/report/fill.py` to the preregistered paired-median + accuracy-preservation analyst-study endpoint, added rule traceability (`H13`), and published `docs/development_timeline.md` and `docs/defense_viva_guide.md`.

---

## 11. Round 9 (`v1.4.0`) — Workbook Experiments, Visual/PDF Polish & Runtime Hardening

Independent four-track verification of `v1.4.0` surfaced residual scientific, figure, runtime/study, and documentation defects; all were resolved with **0 Stage-1 retraining and 0 new sealed/UWF reads** (`outputs/test_access.jsonl` verified byte-identical at exact 50 lines, SHA-256 `C399443B25EA0F16DDFD3BFD1277EF5D6B0A29DE465F94A5F52B9050108238C8`):

1. **Four Non-Sealed Workbook Experiments & Eval Engine Hardening (`outputs/eval/workbook_experiments.json`):** Added Exp #3 (`K=30` analyst shift queue: `19/22` = `86.4%` unknown episodes via `host_hour_episode_priority` vs `0/22` FIFO; `12` vs `0` on CIC), Exp #8 (`24h` causal same-host sparse history recovering `40/51` sparse unknowns, `S1 1,050 -> 350` vs `1.7` 50-seed shuffled control) + 2-stratum OOD (`959`), Exp #9 (source-matched natural text counterfactuals + `hard_neg` MiniLM `0.8691` AUROC / `0.6250` AP vs `0.5693` shape), and Exp #12 (`100%` reason attribution & specificity, `80%` unique `views_disagree` necessity, `42/42` cost-frontier wins over Cal-HGB & relaxed Raw HGB); replaced fair-fusion latency quantile addition with empirical matched `n=200` full vs 256-d Conn-only arrays; added joint-cap selective switch + `a11_beacon_recall` across all comparators; unified S0/S1/S2 cost decompositions and fixed `evaluate_all` + `build_manifest.json` SHA-256 tracking.
2. **Runtime, CLI/UI, Study Harness & Hygiene Hardening:** Standardized `v1.4.0` identity (`uv lock --check` clean); added `trilens predict --disable-text` diagnostic toggle for live viva demonstrations; exposed `likely_family`, `events_subsampled`, and `companion_warnings` in CLI/UI; fixed `samples/study_cases/BlockB/CASE-{02,08,10}` into single 300s windows (20/20 unique, 20/20 live-verified); added 3-level colliding sensor disambiguation, `HAS_MINILM`/`HAS_MODERNBERT` fresh-Mac test gating, `protocol_complete` (`>= 5` complete volunteers) unification, clean `logs/demo_cli` default, and LF normalization across 106 CRLF files.
3. **Figures, Report Templates, Docs & Visual 8-Page PDF Verification:** Fixed Fig 5(b) Regime 2/3 labels (`Backdoor + String Blackout`, `HTTP Rollout + Malformed Burst`), plotted `cannot_assess_rate` & `feedback_override_rate`, moved legends cleanly below axes, fixed Fig 4(a) callout collision & print-legible fonts, cleared Fig 2(a) label collision & tightened Fig 2(b) `ylim`, polished Fig 1 bypass & Fig 3 labels; eliminated hardcoded local replay counts & unsourced `0.0112` ECE, reconciled §4.3 prose vs Table 4 and Table 5a latencies, synced `defense_viva_guide.md` (all 5 JSON keys, `Figure 4c`, live `--disable-text` script, workbook lookup), `analyst_study_protocol.md` (20 cases, 12-col schema, `protocol_complete`), `README.md` (`150s` lag autocorrelation, `--disable-text`, `workbook_experiments.json`), and archival banner on `docs/handoff.md`; visually inspected all 8 rendered PDF pages (`<= 8` pages, `5` prose pages, `0` drift, `100%` presubmit PASS).

---

## 12. Round 10 (`v1.4.1`) — Strict Professor Audit & Independent Adversarial Closure

An end-to-end strict professor examination and independent adversarial verification of `v1.4.0` surfaced 20+ zero-unseal defects plus two residual frozen-weight limitations (`[B2]` 1-DNS-query exfiltration bypass disabling `detect_outbound_upload_nodns`, and `[C2]` benign `curl` HTTP healthcheck text FP — both disclosed candidly in `docs/defense_viva_guide.md` Q21–Q22 without ad-hoc weight mutation). All zero-unseal fixes were executed and verified in **`v1.4.1-submission`** with **0 new sealed/UWF reads**:

1. **Governance, Rules & Scientific Rigor:** Closed silent `sealed_test` read inside default `failure_taxonomy` (`include_sealed=False` default, preserving committed rows); added token-boundary matching (`R001`–`R003`, blocking `[NEW-1]` `"HydraSync-BackupAgent/2.1"` FP) and explicit severity ordering (`R004`/`R003` > `R002` > `R001`, fixing `[NEW-3]` `Nikto+sqlmap` downgrade); constrained Selective Switch `Full` branch to `used_disagreement=True` (restoring `58%` A11 beacon recall) + programmatic summary gating; added Exp #3 50% reserved-unknown-lane (`10/27` unknowns in `all_escalated`) & Exp #8 full `55`-window/lookback/2-host disclosure; de-leaked `W17`/`W18` & qualified counterfactual hints.
2. **Robustness, Probes, Monitoring, Feedback & Efficiency:** Recomputed all 6 `CONTEXT` cols in `R1`/`R5`; fixed `_build_order_preserving_ip_map` collision bug (6 colliding `resp_h` pairs on `report_test` eliminated via fixed 3-digit base-151 octets) + verified `R6` `0.0%` flips (`0s..+180d`) + `+150s` boundary diagnostic; marked `X3` `PARTIAL` with explicit benign FPR; updated stale monitoring runbook, removed fake Regime-3 `cannot_assess` relabels, and added isolated Signal #5 (`feedback_override_probe`) & Signal #6 (`latency_spike_probe`) checks; upgraded feedback dry-run with 3-fold stratified CV + apples-to-apples shadow-combined benign-FPR regression gate; fixed dual parameter accounting + physically consistent delta/combined retriever RSS + lazy retriever + true `--disable-text` skip.
3. **Privacy, UI, Figures & Report Verification:** Hardened display-only `--pseudonymize-ips` to scrub raw host IPs and observed IPv4/IPv6/CIDRs across `verdicts.jsonl` (including `top_strings`, `companion_warnings`, and `cannot_assess` `detail`), `summary.json`, logs, and UI with optional `TRILENS_PSEUDONYM_SALT`; added `@st.cache_data`, real per-window latency monitoring, host×hour rollup, and runtime toggles to Streamlit UI; fixed `fill.py` specificity key, matched `fpr_cap`, 5-seed Conn SD, and remaining hardcoded probe strings; fixed Fig 1–5 overlaps (`fig4b` `0.5% cap`, `fig2a` cap labels, `fig5b` Signal #5/#6 badge) and visually verified all 8 pages of `docs/final_report.pdf`.
