# TriLens v1.0.0 — Multi-Round Red-Team & Hardening Verification Log

**Release:** `v1.0.0` (frozen baseline `bd1461a` / Gate G4 `cc9adba`)
**Frozen Config Hash:** `c986aca4ba87e9f9`
**Audit Policy:** Independent read-only red-team agents (`qa-red-teamer`, `adversary-fuzz`) execute attacks strictly inside isolated clean clones outside the repository; fixes are implemented by strict file owners (`role-a-data`, `role-b-models`, `role-c-product`) with permanent regression tests.

## 1. Frozen Governance & Integrity Invariant

Across all post-freeze hardening commits (Rounds 1–4), every frozen governance artifact remained **100% byte-identical** and verified live via `verify_sealed_receipt(load_config()) == True`:

- **Release model weights:** `checkpoints/release/{conn,image,text,fusion,tier1}` and `checkpoints/release/manifest.json` unchanged.
- **Frozen thresholds & config:** `configs/thresholds.json` and `config_hash = c986aca4ba87e9f9` unchanged.
- **Sealed evaluation & access log:** `outputs/eval/sealed_receipt.json`, `outputs/eval/sealed_metrics.json`, `outputs/eval/uwf_metrics.json`, `outputs/ledger.json` (`8,800 / 10,000` locked), and `outputs/test_access.jsonl` (`22` entries: `20` `report_test`, `1` `sealed_test`, `1` `uwf_zeekdata24`; `SHA-256 = d7b2ca173ffc6384...`) unchanged; `TRILENS_UNSEAL` never re-invoked.

## 2. Executive Summary Across Rounds 1–5

| Round | Focus & Attack Surface | Auditor | Findings (C/H/M/L) | Resolved in Code | Disclosed Post-Freeze | Status |
|---|---|---|---|---|---|---|
| Round 1 | Clean-room air-gapped grader clone, poisoned HTTP/HTTPS proxy, full 9-command `just evaluate`, `just clean`, `tools/fresh_clone.sh` | `qa-red-teamer` | 0 / 2 / 3 / 1 (6) | 6 / 6 | 0 | Verified PASS |
| Round 2 | 53 live CLI runs + 9 deep probes across 20+ adversarial Zeek/Security Onion torture fixtures | `adversary-fuzz` | 2 / 8 / 6 / 2 (18) | 16 / 18 | 2 (`R2-H2`, `R2-H8`) | Verified PASS (7/7 R2 spot-checks in R3) |
| Round 3 | Headless Streamlit `AppTest` UI torture, CLI UX, corrupt feedback/baseline recovery, 6-signal monitoring, evidence & counterfactual audit | `qa-red-teamer` | 0 / 3 / 1 / 1 (5) | 5 / 5 | 0 | Verified PASS (R5B re-attack) |
| Round 4 | Security/XSS/deserialization audit, 62 Pydantic `StrictModel` fuzz probes, 100k-event tensor extremes, static hygiene & Prompt-Proof compliance | `adversary-fuzz` | 0 / 3 / 4 / 2 (9) | 9 / 9 | 0 | Verified PASS (R5B re-attack) |
| Round 5A | Strict 100-pt professor rubric audit, visual PNG/PDF inspection, live air-gap clean-clone `just evaluate -> just presubmit` | `qa-red-teamer` | 0 / 3 / 2 / 3 (8) | 8 / 8 (figure/report polish) | 0 | Polish landed (`ad03e2a` + Role C); awaiting final R5 verify |
| Round 5B | 22/22 Round 2–4 re-attacks + 5 compound nightmare attacks (11-hazard kitchen-sink dir, zero-pickle `.npz`, UI gauntlet, 62/62 Pydantic) | `adversary-fuzz` | 0 / 0 / 0 / 2 (2) | 2 / 2 (UI polish) | 0 | **34/34 PASS** + 2/2 LOW advisories fixed |

---

## 3. Round 1 — Clean-Room Air-Gapped Grader & Full `just` Recipe Torture

- **Baseline tested:** `cc9adba` inside an isolated `git clone` (`uv sync --locked --offline`, 95 packages in 11.6s) under poisoned air-gap environment (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `HTTP_PROXY=http://127.0.0.1:9`, `HTTPS_PROXY=http://127.0.0.1:9`).
- **Verified passing out of the box:** Zero outbound network attempts across `just demo-cli` (51.2s), `just predict` (10.3–10.5s), `just calibrate-site` (10.2s), `just feedback-retrain` (4.1s), `just params` (9.9s), and full 9-command `just evaluate` (858.4s / 14.3 min) with `0.000000` drift on all ML/governance metrics and byte-identical `outputs/test_access.jsonl`.

| ID | Sev | Owner | Defect Observed | Fix Commit(s) | Resolution & Verification |
|---|---|---|---|---|---|
| `R1-H1` | HIGH | `role-c-product` | `just presubmit` failed after `just evaluate` due to CPU wall-clock jitter on `E1–E5` efficiency timings. | `08fefe7` | Added `_normalize_hw_timing()` in `tests/test_presubmit.py` masking hardware wall-clock ms/RSS/throughput/OS tokens while preserving exact equality on all ML/governance numbers. |
| `R1-H2` | HIGH | `role-c-product` | `tools/fresh_clone.sh` invoked interactive `just demo` (blocking headless Linux containers). | `08fefe7` | Switched to headless `just demo-cli`, `just predict samples/demo_synthetic/clinic_c2_beacon`, and `just presubmit` with strict LF line endings. |
| `R1-M1` | MED | `role-a-data` | Non-deterministic CSV pivot/sort order (`confusion_conn_argmax.csv`, `prepare.py`, `cic.py`) and Windows CRLF in `csv.DictWriter`. | `ee57f88` | Enforced deterministic column order, `"family"` sort tie-breakers, and `lineterminator="\n"` across all 5 evaluation CSV writers (`0` CRLF CSVs). |
| `R1-M2` | MED | `role-a-data` | Single-pass CPU jitter made `E2_lru_cache` measure slower than `E1_baseline_fp32`. | `ee57f88`, `ed7fec7`, `55365ec` | Added warmup batch + median-of-3 replay timing in `efficiency.py`; refreshed `efficiency.{csv,json}` & `comparison_summary.json` -> monotonic `30.4k -> 34.4k -> 34.4k -> 44.5k -> 162.9k conn/s` (`2,421.2 MB` RSS). |
| `R1-M3` | MED | `role-a-data` | Untracked `outputs/predict/` dirtied `git status`; 2 G0 JSON files retained `-dirty` SHAs. | `4dcca33`, `ed7fec7` | Added `/outputs/predict/` to `.gitignore`; refreshed `quality.json` & `parameter_check.json` on clean tree (`0` `-dirty` SHAs across `outputs/**/*.json`). |
| `R1-L1` | LOW | `role-c-product` | `just clean` left temporary multi-seed/sweep checkpoints (`checkpoints/*_s*`, `sweep_*`, `lofo_*`). | `08fefe7` | Extended `cmd_clean` in `src/trilens/cli.py` to prune temp globs while strictly protecting `checkpoints/release/` and `checkpoints/ablations/`. |

---

## 4. Round 2 — Adversarial Unseen-Input & Zeek Protocol Fuzzing

- **Baseline tested:** `cc9adba`; 53 live `trilens predict` / `just predict` CLI runs + 9 deep probes across 20+ adversarial Zeek TSV/JSON fixtures (`rc=0`, 0 RFC-8259 JSON violations, 0 schema violations).

| ID | Sev | Owner | Defect Observed | Fix Commit(s) | Resolution & Verification |
|---|---|---|---|---|---|
| `R2-C1` | CRIT | `role-c-product` | Mid-file `#close` + `#fields` in concatenated rotated Zeek TSV overwrote headers without flushing buffered rows (swapping IPs / `ShapeError`). | `08fefe7` | Flush buffer before `#fields`/`#separator`/`#unset_field`/`#empty_field`/`#close` in `zeek.py`; `pl.concat(..., how="diagonal_relaxed")`. Verified in R3 spot-check + `test_zeek.py`. |
| `R2-C2` | CRIT | `role-b-models`, `role-c-product` | Explicit `--local-nets` silently ignored on stock `zeek -r` captures (`local_orig=F`), returning `no_local_hosts`. | `eeda35e`, `08fefe7` | Added `force_local_nets: bool` override in `windows.py`/`demo.py` plus safe RFC1918/ULA fallback with warning when all `local_orig=F` (keeping blind `uwf.py` untouched). Verified in R3 spot-check + `test_predict_unseen.py`. |
| `R2-H1` | HIGH | `role-c-product` | Over-length HTTP URIs (`>8,192` chars) or user agents (`>2,048`) dropped entire `conn.log` rows (evasion bypass). | `08fefe7` | Truncate all 10 `ConnRecord` string fields to exact `max_length` before `contract_rejects` with truncation logging (`zeek.py`). Verified in R3 spot-check + `test_zeek.py`. |
| `R2-H2` | HIGH | `role-b-models`, `role-a-data` | Non-monotonic `D_text` blind spot when both `Image` and `Text` flag suspicious while `P_fused(normal) >= theta`. | `032261a` (doc) | **Disclosed post-freeze (`D-POSTFREEZE-LIMITS`)** in `docs/decisions.md` to preserve frozen checkpoints & `sealed_receipt.json` (see Section 7). |
| `R2-H3` | HIGH | `role-c-product` | Rotated Zeek filenames (`conn.*.log*`, `conn-*.log*`), multi-shard dirs, & nested subdirs silently dropped. | `08fefe7` | Multi-shard discovery under shared byte budget (`zeek.py`) + recursive `_expand_predict_inputs` (`demo.py`). Verified in R3 spot-check + `test_predict_unseen.py`. |
| `R2-H4` | HIGH | `role-c-product` | UTF-8 BOM (`\ufeff`) broke Zeek TSV & JSON logs. | `08fefe7` | Strip UTF-8 BOM in both streaming TSV and JSON readers (`zeek.py`). Verified in R3 spot-check + `test_zeek.py`. |
| `R2-H5` | HIGH | `role-c-product` | `NaN`/`Infinity` bypassed `read_zeek()` and crashed UI visual renderer. | `08fefe7` | Reject non-finite floats via `~is_finite()`, JSON `parse_constant` guard (`zeek.py`), and finite `ts` filter (`ui/app.py`). Verified in R3 spot-check + `test_zeek.py`. |
| `R2-H6` | HIGH | `role-c-product` | Millisecond/microsecond/nanosecond epochs shattered 1 real window into spurious far-future windows. | `08fefe7` | Auto-scale ms/us/ns epoch timestamps to seconds with warning (`zeek.py`). Verified in R3 spot-check + `test_zeek.py`. |
| `R2-H7` | HIGH | `role-b-models`, `role-c-product` | Corrupt sibling `.labels.json` & host-bit/invalid `--local-nets` caused uncaught crashes. | `eeda35e`, `08fefe7` | Safe `.labels.json` loader (`demo.py`), `ip_network(..., strict=False)` (`windows.py`, `demo.py`), and clean CLI `SystemExit` (`cli.py`). |
| `R2-H8` | HIGH | `role-b-models`, `role-a-data` | Hard-benign enterprise domain shift (`Windows Update` bulk HTTPS -> `malicious:dos`, `Zoom UDP` -> `views_disagree`). | `032261a` (doc) | **Disclosed post-freeze (`D-POSTFREEZE-LIMITS`)** in `docs/decisions.md` with immediate operator mitigation & v1.1 roadmap (see Section 7). |
| `R2-M1` | MED | `role-c-product` | Custom `#unset_field` / `#empty_field` directives ignored. | `08fefe7` | Dynamically parse and apply per-header `#unset_field` and `#empty_field` (`zeek.py`). |
| `R2-M2` | MED | `role-c-product` | Literal `"-"` `uid` joined unrelated `weird.log` rows onto every connection. | `08fefe7` | Normalize unset/empty `uid` to null before companion log joins (`zeek.py`). |
| `R2-M3` | MED | `role-c-product` | Colliding extra site columns (`has_dns`/`dns_query`) in `conn.log` broke validation. | `08fefe7` | Drop colliding extra columns in `conn.log` before companion joins (`zeek.py`). |
| `R2-M4` | MED | `role-a-data` | `just predict` wrote untracked `outputs/predict/`, tainting `git_sha`. | `4dcca33` | Added `/outputs/predict/` to `.gitignore`. |
| `R2-M5` | MED | `role-c-product` | Duplicate `#fields` / invalid `#separator` leaked raw Polars/Python exceptions instead of `InputError`. | `08fefe7` | Caught and wrapped malformed header errors as structured `InputError` (`zeek.py`). |
| `R2-M6` | MED | `role-b-models`, `role-c-product` | Uppercase `proto="TCP"`, `#fields`-only TSV, & root-dot DNS `"."` -> empty `"[dns] "`. | `eeda35e`, `08fefe7` | Lowercased `proto`, supported `#fields`-only TSV (`zeek.py`), and skipped empty/root-dot DNS strings in `window_strings()` (`windows.py`). |
| `R2-L1` | LOW | `role-c-product` | Full host path leaked in `cannot_assess` `detail` on missing paths. | `08fefe7` | Emitted `path.name` only in missing-path diagnostics (`zeek.py`). |
| `R2-L2` | LOW | `role-b-models`, `role-c-product` | Raw NUL/control bytes & unbounded 2,000+ char strings emitted in `evidence.top_strings`. | `eeda35e`, `08fefe7` | Added `sanitize_display_string(text, max_len=256)` (`windows.py`) applied to `evidence.top_strings` (`demo.py`). |

---

## 5. Round 3 — Interactive UI, CLI UX, Feedback Loop, Monitoring & Evidence Audit

- **Baseline tested:** `5b529f0` via multi-step headless Streamlit `AppTest` torture, CLI UX & stdout/stderr checks, 8-case monitoring stress suite, ATT&CK retrieval/counterfactual audit, and 7/7 Round-2 fix spot-checks (7/7 PASS).

| ID | Sev | Owner | Defect Observed | Fix Commit(s) | Resolution & Verification |
|---|---|---|---|---|---|
| `R3-H1` | HIGH | `role-c-product` | Streamlit `"Custom Path"` hid CIDR override, bypassed `_expand_predict_inputs`, mis-wired `force_local_nets`, and crashed on invalid CIDR. | `0555aad` | Always render `"Local CIDRs override (optional)"`, loop `_expand_predict_inputs` with `force_local_nets=bool(local_nets_str.strip())`, catch `ValueError` -> `st.error(...)` (`ui/app.py`, `test_ui.py`). |
| `R3-H2` | HIGH | `role-c-product` | Corrupt `feedback.jsonl` / `site_baseline.json` bricked UI boot & retrain; >500-char notes crashed Streamlit. | `0555aad` | Skip malformed JSONL lines with warning (`feedback.py`), catch corrupt baseline (`ui/app.py`), enforce `max_chars=500`/`64` and `st.error(...)` guards (`test_ui.py`). |
| `R3-H3` | HIGH | `role-c-product` | Cached UI boot rendered fake all-zero Traffic Image & periodicity plots for non-first captures (`clinic_c2_beacon`). | `0555aad` | Built per-verdict source map (`load_cached_demo_sources` + per-leaf mapping) so `clinic_c2_beacon` renders real non-zero raster & 90s periodicity; returns `None` + caption when unavailable (`ui/app.py`, `test_ui.py`). |
| `R3-M1` | MED | `role-c-product` | `calibrate-site` on 0 assessable windows silently overwrote `site_baseline.json` with empty baseline. | `0555aad` | Refused 0 assessable windows with `ValueError` in `calibrate_site_from_verdicts()` (`monitor.py`) and clean CLI/UI error handling (`test_monitoring.py`). |
| `R3-L1` | LOW | `role-c-product` | Invalid CLI feedback/calibration arguments printed raw Python tracebacks. | `0555aad` | Caught argument/validation errors cleanly via `SystemExit` in `cmd_calibrate_site`, `cmd_feedback`, and `cmd_feedback_retrain` (`cli.py`). |

---

## 6. Round 4 — Security, Deserialization, Pydantic `StrictModel` Fuzzing & Tensor Extremes

- **Baseline tested:** `5b529f0`. Passed 100% on secrets/host-path scan, zip-bomb/byte-budget guards, extreme tensors across all 6 neural models (including a 100,000-event window in 1.35s), Master Spec alignment, and Prompt-Proof `T1/T2/T5/T6`.

| ID | Sev | Owner | Defect Observed | Fix Commit(s) | Resolution & Verification |
|---|---|---|---|---|---|
| `R4-H1` | HIGH | `role-c-product`, `role-b-models` | Unsafe `np.load(..., allow_pickle=True)` on `dtype=object` arrays in `attack_index.npz` and `lofo_oof_seed7.npz`. | `0555aad`, `7706441`, `0e5d90c` | Migrated both `.npz` archives to pure `dtype=np.str_` (zero `object`/pickle arrays), enforced `allow_pickle=False`, rebuilt `attack_index.npz` (`Hit@3=0.8800`, `MRR@3=0.8333`) & `lofo_oof_seed7.npz` (`test_retrieval.py`, `test_triage.py`). |
| `R4-H2` | HIGH | `role-c-product` | Untrusted Zeek strings & analyst feedback rendered unescaped in Streamlit Markdown (`![x](http://...)` image/link injection breaking air-gap). | `0555aad` | Added `escape_markdown()` across all untrusted interpolated UI text (`ui/app.py`, `test_ui.py`). |
| `R4-H3` | HIGH | `role-c-product` | Round-2 `_find_logs` regex matched sibling `conn.labels.json`, breaking `read_zeek()`. | `0555aad` | Explicitly excluded `*.labels.json` in `_find_logs()` (`zeek.py`, `test_zeek.py`). |
| `R4-M1` | MED | `role-a-data`, `role-b-models`, `role-c-product` | 18/62 hostile Pydantic `StrictModel` semantic & nested-dict probes accepted invalid states. | `1b07912`, `0e5d90c`, `0555aad` | Closed all semantic gaps across `Config` (CIDRs, `warn <= crit`, string budgets), `Thresholds` (recursive finite-float check), `Verdict`/`Evidence` (verdict-reason & severity consistency, `n_events_scored <= n_events`, `top_strings <= 512`), `Rule`/`RuleSet` (duplicate IDs, non-empty malicious `contains`), `FeedbackRecord` (ISO-8601 UTC), and `SiteBaseline`/`MonitorConfig` (strictly increasing `psi_bin_edges`, `warning <= critical`). |
| `R4-M2` | MED | `role-a-data`, `role-b-models` | `ZeroDivisionError`/`IndexError`/`NaN` on boundary `pi_str`/`pi_win` (`0.0`/`1.0`) or empty calibration arrays. | `1b07912`, `0e5d90c` | Clamped priors to `[1e-7, 1 - 1e-7]` (rejecting non-finite) and guarded empty `ece_table`/`nll_score` (`test_calibration.py`, `test_triage.py`). |
| `R4-M3` | MED | `role-b-models`, `role-c-product` | Silent `except Exception: pass` blocks in `_filter_strings_for_text` (`triage.py`) and UI periodicity fallback (`ui/app.py`). | `0e5d90c`, `0555aad` | Narrowed exception handling with `logger.warning(...)` and replaced fallback with direct `traffic_image.py` computation. |
| `R4-M4` | MED | `role-c-product` | UI `"Custom Path"` hid Local CIDRs override (duplicate of `R3-H1`). | `0555aad` | Resolved jointly with `R3-H1` (`ui/app.py`, `test_ui.py`). |
| `R4-L1` | LOW | `role-c-product` | Zeek TSV starting with `#set_separator` before `#fields` rejected. | `0555aad` | Accepted any leading `#` Zeek header directive (`zeek.py`, `test_zeek.py`). |
| `R4-L2` | LOW | `role-a-data`, `role-b-models` | Missing docstrings on 4 internal helpers (`Counters`, `_CacheView`, `_MEMReconHead.forward`). | `1b07912`, `0e5d90c` | Added concise Google-style docstrings. |

---

## 7. Honest Post-Freeze Disclosed Limitations (`D-POSTFREEZE-LIMITS`)

Recorded in full in `docs/decisions.md` (`032261a`) without modifying frozen checkpoints, `decide()`, or `configs/thresholds.json`:

1. **`R2-H2` (Non-Monotonic `D_text` Blind Spot):** Because `D_text = JSD_2(q_tilde_text, q_traffic)` measures view *disagreement*, when both `TrafficImageCNN` (`q_img = 0.832`) and `ModernBERT+LoRA` (`q_text = 0.940 -> q_tilde = 0.795`) flag an attack while `ConnTransformer` remains low, `q_traffic = 0.5 * (q_conn + q_img) = 0.473` rises toward `q_tilde_text`, shrinking `D_text = 0.083 < delta_text = 0.117`; simultaneously `P_fused(normal) = 0.425 >= theta = 0.187` returns `normal_above_theta`. Planned v1.1 fix: monotonic high-confidence text override (`q_tilde_text >= 0.75`) plus `argmax(P_fused) == 0` requirement for `normal_above_theta`.
2. **`R2-H8` (Hard-Benign Enterprise Domain Shift):** Bulk asymmetric HTTPS downloads (`Windows Update` -> `malicious:dos 0.974`) and 100%-UDP media bursts (`Zoom UDP` -> `views_disagree`) fall outside TON_IoT's IoT lab benign manifold. Immediate operator mitigation: `just calibrate-site` + Tier-0 domain allowlist rules in `configs/rules.toml` (`*.update.microsoft.com`); v1.1 roadmap adds enterprise bulk-HTTPS and WebRTC/UDP benign captures.

---

## 8. Round 5 — Strict 100-Point Professor Grading Simulation & Exhaustive Re-Attack

### 8.1 Round 5B — Exhaustive Re-Attack & 5 Compound Nightmare Attacks (`adversary-fuzz` @ `28842c7`)

- **Verdict:** **0 CRITICAL | 0 HIGH | 0 MEDIUM | 2 LOW (non-blocking UI advisories) — 34 / 34 adversarial checks PASSED.**
- **22 / 22 Round 2–4 Re-Attacks PASS:** Confirmed every actionable fix (`R2-C1`, `R2-C2`, `R2-H1`, `R2-H3`–`R2-H7`, `R2-M1`–`R2-M6`, `R2-L1`–`R2-L2`, `R3-M1`, `R3-L1`, `R4-H3`, `R4-M3`, `R4-L1`) stays closed with zero regressions.
- **5 / 5 Compound Nightmare Attacks PASS (12 / 12 sub-checks):**
  1. **Nightmare 1 (11-Hazard Kitchen-Sink Zeek Dir):** Simultaneous UTF-8 BOM, CRLF, `#set_separator`-first, `#unset_field=N/A`, rotated `.log.gz` + JSON companion, mid-file schema swap, ms epochs, `local_orig=F` + host-bit `--local-nets 192.168.10.50/24`, `NaN` row, >9,100-char Markdown-injection URI, corrupt `weird.log`, and bogus `conn.labels.json` -> `rc=0`, valid `trilens.verdict/1.0` with joined TLS 1.3 SNI DGA.
  2. **Nightmare 2 (Zero-Pickle `.npz` Sweep):** `16 / 16` `.npz` archives across `checkpoints/`, `outputs/`, and `data/processed/` loaded with `allow_pickle=False` and `0` `dtype=object` arrays.
  3. **Nightmare 3 (UI Adversarial Gauntlet):** Cold-boot with simultaneously corrupt `site_baseline.json` + corrupt `feedback.jsonl`, real non-zero `clinic_c2_beacon` & `novel_burst_ood` visuals, Markdown image/link exfil escaping, invalid CIDR `st.error`, and refused empty-dir calibration (`5 / 5` PASS).
  4. **Nightmare 4 (62 / 62 Hostile Pydantic Fuzz Re-Assault):** `62 / 62` hostile probes rejected (`0` holes).
  5. **Nightmare 5 (Boundary Math & `tools/fresh_clone.sh`):** `0` `RuntimeWarning`s on extreme priors / empty calibration; strict LF non-blocking `fresh_clone.sh`.

### 8.2 Round 5A — Clean-Clone Air-Gap Proof, Visual PDF Audit & Professor Rubric (`qa-red-teamer` @ `28842c7`)

- **Live Clean-Clone Air-Gap `just evaluate -> just presubmit` Proof:** **100% PASS** (`uv sync --locked --offline` in 10.2s; full 9-command `just evaluate` in 970.6s under `HF_HUB_OFFLINE=1` + poisoned proxy `127.0.0.1:9`; immediate `just presubmit` `rc=0` with `191 passed, 1 skipped, 0 failed` and `0.000000` ML/data/governance drift; `outputs/test_access.jsonl` 100% byte-identical `SHA-256 = d7b2ca173ffc6384...`; `verify_sealed_receipt(load_config()) == True`).
- **Pre-Polish Rubric Score:** `93.5 / 100` (`13/13` proposal + intermediate critiques addressed), with `+5.0` recoverable via pure figure/report/UI presentation polish (`0` frozen-artifact changes).

### 8.3 Round 5 Polish Wave Resolutions (Zero Frozen-Artifact Mutation)

| ID | Sev | Owner | Finding | Fix Commit | Resolution & Verification |
|---|---|---|---|---|---|
| `R5A-H1` | HIGH | `role-c-product` | Unescaped `||` in Table 4 row `A6b` split Markdown columns in PDF. | Role C R5 polish | Added `_md_cell()` in `tools/report/fill.py` sanitizing `||` -> `+` across emitted table cells (`A6b` renders 8 aligned columns). |
| `R5A-H2` | HIGH | `role-a-data`, `role-c-product` | Fig 2a omitted per-bin sample counts; Fig 2b hid `S0–S4` cost sensitivity in dead `elif` branch (`figures.py:142`). | `ad03e2a` + Role C R5 polish | Upgraded `fig2_trust_calibration_cost.png` to 3 crisp panels (log-scale per-bin counts + `n=2,614 (98.4%)` callout, risk-coverage, `S0–S4` TriLens vs HGB grouped bars) and auto-filled exact `S0–S4` numbers (`63–71%` reduction) into §5.1 & Fig 2 caption. |
| `R5A-H3` | HIGH | `role-a-data`, `role-c-product` | Raw fenced Mermaid block split across PDF pages 1–2; non-empty Markdown alt text caused double off-by-one Quarto captions. | `ad03e2a` + Role C R5 polish | Added static 200-dpi `outputs/figures/fig1_architecture.png` (`render_fig1_architecture()`) and switched Figs 1–4 to empty alt text `![](...)` with single `*Figure 1–4:*` captions. |
| `R5A-M1` | MED | `role-c-product` | Missing explicit proposal-target status (`Met` / `Partially Met` / `[NOT RUN]`, Rubric 3b). | Role C R5 polish | Added auto-filled **Table 3b** (`PROPOSAL_TARGETS_TABLE`) covering all proposal targets across validation, `report_test`, and `sealed_test`. |
| `R5A-M2` | MED | `role-c-product` | PDF text overlap in Tables 2 & 6 (`local_orig=false`, `Err: benign_cdn_service_shift`) and en-dash `--local-nets`. | Role C R5 polish | Compacted Table 2 (`UWF (blind)`, `` `local_orig=F` ``) and Table 6 (`benign_cdn_shift`, `` `--local-nets` ``); documented clean Quarto Typst PDF command in `README.md`. |
| `R5A-L1` | LOW | `role-a-data` | Minor legend/math polish on Figs 3–4 + canonical `confusion_conn_argmax.csv` column order. | `ad03e2a` | Repositioned legends cleanly (`0` curve/bar overlap), formatted `$R_a(\tau)$`, normalized `confusion_conn_argmax.csv`. |
| `R5A-L2` | LOW | `role-a-data` | Stale pre-freeze heading in `docs/data_card.md` §7 and `docs/decisions.md:5` handoff pointer. | `ad03e2a` | Updated `data_card.md` §7 (1 blind unseal read + `D-UWF-POSTHOC`) and clarified `decisions.md:5`. |
| `R5A-L3` | LOW | `role-c-product` | `README.md` `docs/` layout omitted `final_handoff.md` and `redteam_verification_log.md`. | Role C R5 polish | Updated `README.md` layout table and added Quarto report verification/PDF compile commands. |
| `R5B-L1` | LOW | `role-c-product` | Clearing `"Custom Path"` in Streamlit UI to `""` resolved to `Path(".")` and walked repo. | Role C R5 polish | Guarded empty/whitespace `"Custom Path"` with `st.error(...)` (`src/trilens/ui/app.py`, `tests/test_ui.py`). |
| `R5B-L2` | LOW | `role-c-product` | Deprecated `use_container_width=True` warnings on `streamlit==1.67.0`. | Role C R5 polish | Replaced all 3 calls with `width="stretch"` (`src/trilens/ui/app.py`, `tests/test_ui.py`). |

---

## 9. Final Verification Snapshot (Post-Round-5 Polish)

- **Lint (`just lint`):** `ruff check .` — `All checks passed!`
- **Test suite (`just test` / `just presubmit`):** `183` passed (`just test`), `192` passed, `1` skipped, `0` failed (`TRILENS_PRESUBMIT=1`, 0 deprecation warnings on UI width API, zero-drift `fill.py --final`).
- **Report budget (`tools/report/check_prose_pages.py --quarto docs/final_report.md`):** `2,812` prose words (`[1,800, 2,850]`), `5` Quarto Typst prose pages (`words_ok=True`, `pages_ok=True`), `0` placeholders, clean Quarto Typst PDF compile with Figures 1–4.
- **Sealed governance:** `verify_sealed_receipt(load_config()) == True`; `outputs/test_access.jsonl` byte-identical (`SHA-256 = d7b2ca173ffc6384...`); `0` `-dirty` git SHAs across `outputs/**/*.json`.
