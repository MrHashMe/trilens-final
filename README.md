# TriLens v1.4.3 — Open-World Zeek Host-Window Triage Copilot

**Offline CPU multimodal Zeek triage for resource-constrained IT admins (e.g., a 250-person healthcare clinic without a 24/7 SOC):** maps each five-minute host-window to `normal`, `malicious` (family + MITRE ATT&CK v19.2 tactic), `anomalous` (open-world abstention), or `cannot_assess` (structured guidance) with zero runtime LLM APIs.

![TriLens Architecture](outputs/figures/fig1_architecture.png)

### Headline Results & Quick Start

| System (`report_test`, Tier B; frozen `v1.2.0` weights) | Known Macro-F1 | Unk. Missed | Benign FPR (<=2% cap) | Cost S1 / 1k | Deployment Role |
|---|---|---|---|---|---|
| **TriLens 5-seed mean ± SD** | **0.920 ± 0.035** | **22.6 ± 1.9%** | **2.06 ± 1.27%** | **1,106 ± 92** | Honest multi-seed expectation |
| **TriLens shipped (seed 101, best of 5)** | **0.941** | **22.3%** | **1.40%** | **1,050** | Full tri-modal when string/beacon triage matters |
| **Connection-only + 256-d kNN (`--policy conn_only`)** | **0.956** | **16.4%** | **1.94%** | **814** | **Recommended lean clinic default** (no text/image) |
| Calibrated HGB (same procedure) | 0.930 | 47.5% | 0.95% | 2,157 | Tabular comparator within 2% alert budget |
| Raw HGB (same procedure, infeasible) | 0.802 | 14.7% | **6.26%** (breaches cap) | 766 | Uncalibrated baseline (never deploy solo) |

```bash
just install-runtime                            # ~100 MB offline runtime (.venv + MiniLM + ATT&CK v19.2)
just demo                                       # CLI smoke demo + Streamlit UI (guided tour, policy compare, drift replay)
just predict samples/demo_synthetic/clinic_c2_beacon   # score any Zeek capture zero-edit (`--policy conn_only` optional)
```

MAAI-7103-001 Deep Learning final project by **Ahmed Alhashmi**, **Majid BinZawbaa**, and **Abdullah Alhamadi**. Read the plain-English final report in [`docs/final_report.md`](docs/final_report.md) (or [`docs/final_report.pdf`](docs/final_report.pdf)) and companion docs in [`docs/final_handoff.md`](docs/final_handoff.md), [`docs/development_timeline.md`](docs/development_timeline.md), [`docs/defense_viva_guide.md`](docs/defense_viva_guide.md), and [`docs/redteam_verification_log.md`](docs/redteam_verification_log.md).

## Verdict Contract & Operational Safeguards (`trilens.verdict/1.0`)

Every verdict is a strict Pydantic v2 OCSF-aligned record with **explicitly separated confidence and route provenance** (`score_origin`, `tier2_skipped`, calibrated `class_probability`, uncalibrated `review_priority`, deterministic `rule_evidence`, and `dissent_note`):

- **`normal`**: routine benign host traffic cleared by Tier-1 fast screening (`score_origin="tier1_screen"`, `tier2_skipped=True`, with genuine Tier-2 compute short-circuiting) or calibrated Tier-2 consensus (`argmax(P_fused) == 0`). When any single view exceeds `0.50` malicious probability on a `normal` verdict, TriLens attaches an explicit yellow **`dissent_note`** warning (`samples/known_failures/log4shell_ua`).
- **`malicious`**: known attack family (`scanning`, `dos`, `ddos`, `password`, `xss`) or deterministic Tier-0 rule match with MITRE ATT&CK v19.2 tactic, calibrated `class_probability` (or deterministic `rule_evidence`), retrieved ATT&CK techniques, plain-English summary, and data-driven counterfactual hint.
- **`anomalous`**: explicit open-world abstention and Tier-2 SOC escalation with reason code (`ood_knn`, `views_disagree`, or `low_confidence`), uncalibrated `review_priority`, and dissenting modality.
- **`cannot_assess`**: structured diagnostic guidance for missing, empty, oversized, malformed, unconfigured public-IP (`0%` `local_host_coverage` -> actionable `--local-nets` prompt), `conn.log.labeled`, PCAP-only folders, or **R5 degraded telemetry** (`degraded_input`: >=10 rows with 100% unset `service`, `OTH`/unset `conn_state`, and all-null or all-zero bytes/duration; `samples/known_failures/r5_corrupted_telemetry`).

## Architecture (Tri-Modal Anti-Co-Adaptation Pipeline, Frozen `v1.2.0` Weights / `v1.4.3` Audits)

```mermaid
flowchart LR
  Z["Zeek Logs<br/>(conn, dns, http, ssl/SNI, weird)"] --> V["Streaming Polars Validator<br/>(TSV/JSON/gz, local_orig/resp)"]
  V -->|Invalid conn.log| CA["cannot_assess + guidance"]
  V --> W["5-Min Host-Window Builder<br/>(Full raw events BEFORE 256 cap)"]
  W --> T0["Tier 0: Deterministic Rules<br/>(R001-R004, A001, A002 mDNS)"]
  T0 -->|Rule hit| OUT["Verdict v1.0 (Pydantic v2)"]
  T0 -->|Pass| T1["Tier 1: Tier1MLP + Hard Bypass<br/>(Short-circuits Tier-2 on cached benign)"]
  T1 -->|Confident normal| OUT
  T1 -->|Escalated| M1["Modality 1: ConnTransformer<br/>(<=256 events + DNS-row dropout)"]
  T1 -->|Escalated| M2["Modality 2: Fine-Tuned all-MiniLM-L6-v2<br/>(DNS/SNI/HTTP/TLS/Weird + LRU, 22.71M)"]
  T1 -->|Escalated| M3["Modality 3: TrafficImageCNN<br/>(3x60x32 Raster + 2-Ch Count/Bytes STFT + Asym MLP)"]
  M1 -->|stop_grad z_conn| FUS["Stage-2 DecoupledFusionModule<br/>(Frozen encoders + ABSENT tokens)"]
  M2 -->|stop_grad z_text 384d| FUS
  M3 -->|stop_grad z_img| FUS
  M1 & M2 & M3 -->|Pre-fusion calibrated probs| DIS["Split Disagreement<br/>(D_traffic, raw-space tau_text_high)"]
  M1 & M3 -->|Stage-1 concat 512d| OOD["Stage-1 Deep kNN OOD<br/>(Cluster-bootstrap lambda_ood)"]
  FUS & DIS & OOD --> TRI["Open-World Decision Gate<br/>(Release-seed LOFO thresholds, D-COST-V2)"]
  TRI --> RET["Evidence: Frozen all-MiniLM-L6-v2<br/>(ATT&CK v19.2 + Confirmed Cases, 22.71M)"]
  RET --> OUT
  OUT --> UI["Streamlit Dashboard & CLI<br/>(Embedding Feedback Dry-Run + 6-Signal Monitor)"]
```

- **Three genuinely interacting modalities (`v1.2.0`):**
  1. **Modality 1 — Event Sequence (`ConnTransformer`, scratch):** 4-layer Transformer with continuous-only
     window-weighted normalisation (`sd_floor=0.1`, clip `[-10, 10]`, raw `[0, 1]` binaries), sinusoidal relative-time
     encodings, `[CLS || mean || max || attn]` pooling, on-the-fly summary MLP, full `service=dns` row dropout
     (`p=0.25` for DNS-blackout/DoH workstation robustness), Masked Event Modeling SSL, and Logit-Adjusted CE + SupCon.
  2. **Modality 2 — Protocol Strings (`all-MiniLM-L6-v2` fine-tuned top-2 layers, `22.71M` production backbone):**
     Promoted from `v1.0.0`'s Pareto discovery (`E5`) over `151.28M` ModernBERT+LoRA (82% smaller, ~6× lower p95 CPU latency (1.9× at p50),
     higher string AUROC; ModernBERT+LoRA is retained in `checkpoints/ablations/` for `A8`/`E1` comparison). Trains
     strictly on the registered `strings` (`2,500`) + expanded apex-disjoint `hard_neg_strings` (`550` train / `125`
     val / `230` test covering enterprise UPnP/DLNA/Route53/Verisign/Microsoft/DigiCert hard negatives and multi-TLD
     CDN hash subdomains plus realistic dynamic-DNS C2 and SQLi/traversal exploit URIs) — never on TON_IoT window labels.
  3. **Modality 3 — 2D Temporal-Spectral Vision (`TrafficImageCNN`, scratch):** Built from **100% of raw
     un-subsampled window records** before the 256-event cap: Branch A (`3x60x32` identity-free semantic raster with
     matching DNS col-1 dropout) + Branch B (2-channel `count_s` + `bytes_s` 1s STFT mini-CNN, 150s
     lag-autocorrelation [lags 1–150s over 300s series]/rFFT, and external outbound byte-asymmetry MLP catching direct-IP data exfiltration).
- **Stage-1 `[z_conn || z_img]` 512-d Deep kNN OOD & Anti-Co-Adaptation:** Stage-1 encoders freeze before Stage-2
  `DecoupledFusionModule` trains with `[ABSENT]_v` tokens and modality dropout. OOD kNN operates directly on
  Stage-1 `[z_conn || z_img]` embeddings (immune to string blackouts, cluster-bootstrap `lambda_ood`), paired with
  pre-fusion `D_traffic`, raw-space monotonic `tau_text_high` + `D_text`, and `argmax(P_fused) == 0` guard.
- **Programmatically verified parameter budget (`just params`, 6/6 instantiated, 0 stubs):**
  Verified via `uv run --locked trilens params` (all scratch models `<= 50M`, pretrained+FT `<= 1B`, largest single
  module `<= 200M`; exact counts in `outputs/params/parameter_table.csv` and Table 1 of `docs/final_report.md`).
- **Deterministic vs. learned boundary:** Tier-0 rules (`configs/rules.toml`: `R001` scanning, `R002` password, `R003`
  web-tool injection, `R004` CWE-158 null-byte URI injection, `A001` site host allowlist, `A002` mDNS/`.arpa`
  string-only allowlist) stay isolated from learned weights and trace to development findings in [`docs/decisions.md`](docs/decisions.md).

## Quick Start (`uv` + `just`, Python 3.14, Zero `pip`)

Prerequisites: [`uv`](https://docs.astral.sh/uv/) and [`just`](https://just.systems) (if `just` is absent, run
`uvx --from rust-just just install`). `uv` provisions Python 3.14 automatically; `uv.lock` resolves native `cp314`
wheels across `linux/x86_64`, `linux/aarch64`, and `darwin/arm64` (Apple Silicon macOS 14+), plus Windows.

```bash
# 1a. Fast runtime-only install (~100 MB: .venv + all-MiniLM-L6-v2 + ATT&CK v19.2; runs demo, predict, UI, tests)
just install-runtime

# 1b. OR full install (~4 GB: adds benchmark datasets & ModernBERT comparator for full `just evaluate` / `just train`)
just install

# 2. Instant smoke demo on committed synthetic clinic samples + launch interactive Streamlit UI (http://127.0.0.1:8501)
just demo

# 3. Headless CLI demo only (no browser required; optional --out DIR)
just demo-cli

# 4. Run full test suite and Ruff lint
just test
just lint
```

**Strictly offline inference:** Every runtime command (`demo`, `predict`, `calibrate-site`, `evaluate`, `compare`,
`ablations`, `robustness`, `probes`, `efficiency`, `matched-budget`, `forensic-audits`, `fair-fusion`) sets
`HF_HUB_OFFLINE=1` and loads weights exclusively from local `models/` and `checkpoints/`. Only `just install` /
`just install-runtime` (`trilens fetch`) contacts the network over pinned SHA-256 HTTPS URLs. Original TriLens code
is MIT-licensed ([`LICENSE`](LICENSE)); third-party academic datasets and pretrained models are itemized in [`NOTICE`](NOTICE).

## Instructor Evaluation Entrypoint (`just predict`)

Run TriLens zero-edit on any unseen Zeek log file (`.log`, `.log.gz`, `.json`, `.json.gz`), single Zeek capture
directory, or folder of multiple capture subdirectories:

```bash
# Default RFC 1918 + IPv6 ULA/link-local networks (writes to outputs/predict/)
just predict /path/to/zeek_logs

# Custom output directory
just predict /path/to/zeek_logs outputs/my_predict_run

# Non-RFC1918 campus or custom enterprise subnets (quoted for PowerShell & POSIX safety)
just predict /path/to/campus_logs "" "143.88.0.0/16,10.20.0.0/16"

# Runnable policy modes (`full` vs. lean `conn_only` with verified eval parity), text toggle, sensor namespace & zero-leak IP pseudonymization
uv run --locked trilens predict samples/demo_synthetic/clinic_c2_beacon
uv run --locked trilens predict samples/demo_synthetic/clinic_c2_beacon --policy conn_only
uv run --locked trilens predict samples/demo_synthetic/clinic_c2_beacon --disable-text
uv run --locked trilens predict samples/demo_synthetic/clinic_c2_beacon --sensor-id clinic-a --pseudonymize-ips

# Convert Stratosphere conn.log.labeled (CTU-SME-11 / IoT-23 / CTU-13) into clean conn.log + sidecar
uv run --locked python tools/convert_conn_labeled.py /path/to/conn.log.labeled /path/to/out_dir

# Label-free site onboarding baseline for 6-signal drift monitoring & Tier-1 benign cache
just calibrate-site /path/to/benign_site_logs
```

Outputs validated OCSF-aligned JSON lines to `verdicts.jsonl`, a structured summary (including `local_host_coverage`
and `local_net_warning` diagnostics) to `summary.json`, a complete per-sensor input accounting manifest to `manifest.json`
(covering nested captures and incomplete/DNS-only sibling directories), plus Loguru logs in `logs/predict.log`. Pass
`--strict-exit` to `trilens predict` if you want non-zero exit code `3` when zero windows could be scored.

## Reproducing Every Report Table & Figure (`just evaluate`)

Committed release and ablation checkpoints live in `checkpoints/release/` and `checkpoints/ablations/`. On a clean
checkout after `just install`:

```bash
just evaluate
```

`just evaluate` runs cached single-process `trilens evaluate-all`, deterministically regenerating all non-sealed metric
JSONs, CSV tables, real frozen-verdict monitoring replay, figures, and `outputs/eval/build_manifest.json` (**zero
`sealed_test` or `UWF-ZeekData24` reads by default**, with fail-fast missing-prerequisite checks): core evaluation,
matched-FPR & S0/S1/S2 cost decomposition, forensic audits (H1/H4/H5/H6/H7/H12 + route-conditional reliability +
`215/230 vs 207/230` paired family attribution + clinic prevalence & staffing ceiling algebra + sparse-discount & 2-stratum OOD),
non-sealed workbook experiments (`outputs/eval/workbook_experiments.json`: Exp #3 strictly causal chronological multi-shift
queue replay `K=15`/`K=30`, Exp #8 cold-start vs history-rich 24h causal host history & chronological later-block site onboarding,
Exp #9 protocol-split hard-negative text AP + source/temporal stability, Exp #12 explanation faithfulness & 42-cell cost frontier),
same-budget fair fusion + `conn_only_policy_thresholds` & joint-cap selective switch (`just fair-fusion`), retrieval LOCO
family-frequency comparator (`outputs/eval/retrieval_eval.json`), ablations `A0–A11`, 5-level robustness `R1–R6`,
3-regime real-verdict drift replay, 7 explainability probes `X1–X7`, per-stage + full/Conn-only efficiency Pareto study
(including real dynamic INT8 `E6`), verified parameter budget, granular failure taxonomy, and figures.

- **Full multi-seed rebuild (`just evaluate-full`):** Recomputes 7-subset × 5-seed refit ablations, 5-seed pipeline
  variance, and 3-fold host-disjoint folds from scratch (requires per-seed checkpoints from `just train-multiseed`).
- **Frozen sealed replay (`just evaluate-repro-sealed`):** Explicit opt-in replay of `sealed_test` and `UWF-ZeekData24`
  using the verified `outputs/eval/sealed_receipt.json` (logs to gitignored `logs/repro_access.jsonl`, keeping committed
  `outputs/test_access.jsonl` byte-identical at 50 lines).
- **Regenerate report & handoff (`just report`):** Runs `tools/report/fill.py --final` from committed JSON/CSV outputs.

## Justfile Recipes

| Recipe | Purpose |
|---|---|
| `just install-runtime` | Fast ~100 MB setup (`uv sync --locked` + `all-MiniLM-L6-v2` + ATT&CK v19.2) for `demo`, `predict`, UI, and tests |
| `just install` | Full ~4 GB setup (`uv sync --locked` + all SHA-256-verified datasets, ATT&CK v19.2, MiniLM, and ModernBERT) |
| `just prepare` | Build TON_IoT + CIC-IDS2017 windows, pre-subsample View-3 2D images, 15-pair dedup splits, strings + hard negatives (`550/125/230`), and 10k ledger |
| `just train` / `just train-release` / `just train-multiseed` / `just train-ofat-multiseed` | Train exact release seeds (`101` traffic / `42` text), all 5 scratch + 3 text seeds, or 3-seed confirmation over top-4 OFAT configs (with pre-clip gradient-norm logging) |
| `just build-index` | Build frozen `all-MiniLM-L6-v2` cosine index over MITRE ATT&CK v19.2 (`checkpoints/release/attack_index.npz`) and run 25-window Hit@3 check |
| `just reproduce` | Single command chaining `just evaluate`, `just report`, and `just presubmit` (0 sealed reads) |
| `just evaluate` | Regenerate all non-sealed report tables, metric JSONs, probes (`X1–X7`), INT8 (`E6`), retrieval, feedback sim, figures, and `build_manifest.json` (0 sealed reads) |
| `just evaluate-full` | Full rebuild including 5-seed refit ablations, 5-seed pipeline, and 3-fold host-disjoint CV (requires `just train-multiseed`) |
| `just evaluate-repro-sealed` | Explicit opt-in receipt-verified replay of `sealed_test` + `UWF-ZeekData24` |
| `just matched-budget` / `just forensic-audits` / `just fair-fusion` | Standalone recipes for matched-FPR & cost decomposition, H1–H12 & clinic prevalence audits, and same-budget fair fusion + selective switch |
| `just refit-ablations` / `just multiseed-eval` / `just lofo-gate` | Standalone recipes for 7-subset × 5-seed refit ablations, 5-seed full-pipeline evaluation, and LOFO Gate G1 transfer |
| `just compare` | Side-by-side TriLens vs. Calibrated & Raw HGB (same-proc & max-prob) vs. naive & shortcut controls under `S1` & `S0` |
| `just ablations` | Run all 11 ablations (`A0–A11`, incl. matched-calibration joint `A4`, MiniLM vs. ModernBERT `A8`, and clinic C2 beacon `A11`) |
| `just robustness` | Run 6 domain stresses × 5 severity levels (`R1–R6`) + 3-regime real frozen-verdict 6-signal drift replay |
| `just probes` | Run 6 hypothesis-driven explainability probes (`X1–X6`) + ConnTransformer feature-group occlusion/permutation probe (`X7`) |
| `just efficiency` | Measure real per-stage & per-batch latency, RSS memory, dynamic INT8 quantization (`E6`), and quality-vs-cost Pareto frontier |
| `just predict DIR [OUT] [LOCAL_NETS] [POLICY] [SENSOR_ID]` | Score unseen Zeek captures strictly offline (`full` or `conn_only`, optional sensor namespace) -> `verdicts.jsonl` + `summary.json` + `manifest.json` |
| `just calibrate-site DIR` | Label-free site onboarding baseline -> `outputs/monitoring/site_baseline.json` |
| `just demo` / `demo-cli` / `demo-ui` | Run synthetic clinic CLI smoke demo and launch the single-page Streamlit triage dashboard |
| `just report` / `just report-pdf` | Regenerate `docs/final_report.md` & `docs/final_handoff.md` from outputs (`fill.py --final`) and render `<= 8`-page Typst PDF |
| `just feedback-retrain` | Bounded non-mutating logistic calibration dry-run over real frozen TriLens embeddings (`<= 400` cap, truthful Confirm dispositions, fail-closed `insufficient_evidence` gate; never mutates release checkpoints) |
| `just test` / `just lint` / `just presubmit` | Run pytest, Ruff lint, and full pre-submission report word-budget & zero-drift verification |
| `just clean` | Remove rebuildable caches and intermediate files (preserves downloads, weights, release checkpoints, and evidence) |

## Repository Layout

| Path | Contents |
|---|---|
| `src/trilens/data/` | SHA-256 fetcher (`fetch.py`), streaming Zeek/TON_IoT parser (`zeek.py`), canonical schema (`schema.py`), windows (`windows.py`), Dual-Branch 2D images (`traffic_image.py`), 15-pair dedup splits (`splits.py`), 10k ledger (`ledger.py`), strings + hard negatives (`strings.py`), CIC-IDS2017 (`cic.py`), UWF-ZeekData24 (`uwf.py`), demo generators (`samples.py`) |
| `src/trilens/models/` | `Tier1MLP` (`tier1.py`), `ConnTransformer` (`conn.py`), `TrafficImageCNN` (`image.py`), fine-tuned `all-MiniLM-L6-v2` & `ModernBERT+LoRA` (`text.py`), `DecoupledFusionModule` (`fusion.py`), Stage-1 `DeepKNN` (`ood.py`), SSL & SupCon (`ssl.py`), instantiated param verifier (`params.py`), trainers (`train.py`) |
| `src/trilens/evaluation/` | Core & cached `evaluate-all` (`evaluate.py`), calibrated/raw HGB & controls (`baselines.py`), sign-verified calibration (`calibration.py`), `D-COST-V2` (`costs.py`), 5-fold LOFO (`lofo.py`), ablations, robustness, probes, efficiency, granular failure taxonomy, figures |
| `src/trilens/pipeline/` | Tier-0 rules (`rules.py`), triage & LOFO thresholds (`triage.py`), v1.0 verdicts (`verdict.py`), CLI/predict/demo (`demo.py`), embedding-space feedback reservoir (`feedback.py`), wired stages (`stages.py`) |
| `src/trilens/retrieval/` | Offline frozen `all-MiniLM-L6-v2` ATT&CK v19.2 + confirmed-case retriever, templated summaries & data-driven counterfactuals (`evidence.py`) |
| `src/trilens/monitoring/` | 6-signal rolling drift monitor (Wilson bounds + warmup), label-free site calibration, real frozen-verdict drift replay & Maintainer Runbook (`monitor.py`) |
| `src/trilens/ui/` | Lean single-page Streamlit triage dashboard with warmup badge & per-view probability charts (`app.py`) |
| `configs/` | `default.toml`, `artifacts.toml`, `rules.toml`, `thresholds.json` |
| `data/reference/` | Committed apex-disjoint `hard_neg_strings.csv` (`550/125/230`) and MITRE ATT&CK v19.2 `attack_v19_2_techniques.json` |
| `samples/` | Committed 100% synthetic clinic Zeek suite (`demo_synthetic/`), 3 documented known-failure / sanity-gate captures (`known_failures/`), and 12 malformed edge cases (`malformed/`) |
| `checkpoints/` | Committed `release/` weights + `attack_index.npz` + `manifest.json`, and compact `ablations/` checkpoints |
| `experiments/` | Preserved OFAT sweep manifests, multi-seed summary CSV, TensorBoard logs, and pure-Python JSON run summaries |
| `outputs/` | Evidence-tiered metrics (incl. archived `v1_0_*` blind baseline & `v1_1_*`, matched-FPR, refit ablations, 5-seed pipeline, forensic/text/near-dup audits, `workbook_experiments.json`, `fair_fusion_and_switch.*`), figures, locked `ledger.json`, append-only `test_access.jsonl`, monitoring & feedback sims |
| `tools/` | Report filler (`report/fill.py`), prose-page checker, Stratosphere adapter (`convert_conn_labeled.py`), and blinded Mac/study handoff kit (`handoff/`) |
| `docs/` | `final_report.md`, `final_handoff.md`, `development_timeline.md`, `defense_viva_guide.md`, `redteam_verification_log.md`, `data_card.md`, `decisions.md`, `analyst_study_protocol.md`, `execution_state.md` |

### Report Verification & PDF Rendering

```bash
uv run --locked python tools/report/check_prose_pages.py --quarto docs/final_report.md
quarto render docs/final_report.md --to typst
```

## Data Provenance, Citations & Licences

Full provenance and SHA-256 pins are documented in [`docs/data_card.md`](docs/data_card.md),
[`configs/artifacts.toml`](configs/artifacts.toml), and [`NOTICE`](NOTICE). No raw third-party datasets are re-hosted.

- **TON_IoT Network Dataset** (UNSW Canberra, academic research use only): N. Moustafa, *"A new distributed architecture for
  evaluating AI-based security systems at the edge: Network TON_IoT datasets,"* Sustainable Cities and Society,
  72:102994, 2021, `doi:10.1016/j.scs.2021.102994`.
- **CIC-IDS2017 Zeek Logs & Corrected Labels** (CC BY 4.0, zero-shot cross-network evaluation): I. Sharafaldin, A. H.
  Lashkari, and A. A. Ghorbani (ICISSP 2018); corrected labels by G. Engelen, V. Rimmer, and W. Joosen (IEEE S&P
  Workshops 2021, pp. 7–12); Zeek Parquet extraction by F. Cacheda et al. on Zenodo (`doi:10.5281/zenodo.21469685`).
- **UWF-ZeekData24** (CC BY 4.0, sealed cross-dataset evaluation): E. Elam, D. Mink, S. S. Bagui, R. Plenkers, and
  S. Bagui, *"Introducing UWF-ZeekData24: An Enterprise MITRE ATT&CK Labeled Network Attack Traffic Dataset for Machine
  Learning/AI,"* Data 10(5):59, 2025, `doi:10.3390/data10050059`.
- **Tranco Top-10k (`4672X`)** (research/non-commercial use; includes Cloudflare Radar CC BY-NC 4.0): V. Le Pochat et al.,
  *"Tranco: A Research-Oriented Top Sites Ranking Hardened Against Manipulation,"* NDSS 2019.
- **UMUDGA** (MIT License): M. Zago, M. Gil Pérez, and G. Martínez Pérez, Mendeley Data `doi:10.17632/y8ph45msv8.1`,
  2020.
- **Phishing URL Dataset** (CC BY 4.0): A. Hannousse and S. Yahiouche, Mendeley Data `doi:10.17632/c2gw7fy2j4.3`, 2021.
- **User-Agent Corpora:** `intoli/user-agents` (BSD-2-Clause) and `mthcht/awesome-lists` (MIT License).
- **MITRE ATT&CK Enterprise v19.2** (Apache-2.0 / MITRE ATT&CK Terms of Use): MITRE `attack-stix-data`.
- **Pretrained Models:** `sentence-transformers/all-MiniLM-L6-v2` (Apache-2.0; W. Wang et al., MiniLM, NeurIPS 2020) and
  `answerdotai/ModernBERT-base` (Apache-2.0; B. Warner et al., 2024).
