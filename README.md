# TriLens v1.0.0 — Open-World Zeek Host-Window Triage Copilot

TriLens is an offline multimodal triage copilot for Tier-1 IT administrators and MSSP analysts at resource-constrained
organisations (e.g., a 250-person healthcare clinic) that collect Zeek network logs but lack a 24/7 SOC. It scores
each **five-minute internal host-window** locally on CPU with zero runtime LLM APIs and emits a strict Pydantic v2
OCSF-aligned verdict (`trilens.verdict/1.0`):

- **`normal`**: routine benign host traffic cleared by Tier-1 fast screening or calibrated Tier-2 consensus.
- **`malicious`**: known attack family (`scanning`, `dos`, `ddos`, `password`, `xss`) or deterministic Tier-0 rule match
  with MITRE ATT&CK v19.2 tactic, confidence, retrieved ATT&CK techniques, plain-English summary, and counterfactual hint.
- **`anomalous`**: explicit open-world abstention and Tier-2 SOC escalation with reason code (`ood_knn`,
  `views_disagree`, or `low_confidence`) and dissenting modality.
- **`cannot_assess`**: structured diagnostic guidance for missing, empty, oversized, malformed, or unconfigured
  `conn.log` captures (never crashes and never silently guesses; empty or corrupt companion logs degrade gracefully).

MAAI-7103-001 Deep Learning final project by **Ahmed Alhashmi**, **Majed Zawbaa**, and **Abdullah Alhamadi**. The
concise final report lives in [`docs/final_report.md`](docs/final_report.md).

## Architecture (Tri-Modal Anti-Co-Adaptation Pipeline)

```mermaid
flowchart LR
  Z["Zeek Logs<br/>(conn, dns, http, ssl/SNI, weird)"] --> V["Streaming Polars Validator<br/>(TSV/JSON/gz, local_orig/resp)"]
  V -->|Invalid conn.log| CA["cannot_assess + guidance"]
  V --> W["5-Min Host-Window Builder<br/>(Full raw events BEFORE 256 cap)"]
  W --> T0["Tier 0: Deterministic Rules<br/>(R001-R003, A001, A002 mDNS)"]
  T0 -->|Rule hit| OUT["Verdict v1.0 (Pydantic v2)"]
  T0 -->|Pass| T1["Tier 1: Tier1MLP + Hard Bypass<br/>(Never skips uncached strings or beacons)"]
  T1 -->|Confident normal| OUT
  T1 -->|Flagged| M1["Modality 1: ConnTransformer<br/>(<=256 events + Summary MLP, 3.92M)"]
  T1 -->|Flagged| M2["Modality 2: ModernBERT + LoRA<br/>(DNS/SNI/HTTP/TLS/Weird + LRU, 151.28M)"]
  T1 -->|Flagged| M3["Modality 3: TrafficImageCNN<br/>(3x60x32 Raster + 1s STFT/Autocorr, 0.52M)"]
  M1 -->|stop_grad z_conn| FUS["Stage-2 DecoupledFusionModule<br/>(Frozen encoders + ABSENT tokens, 1.45M)"]
  M2 -->|stop_grad z_text| FUS
  M3 -->|stop_grad z_img| FUS
  M1 & M2 & M3 -->|Pre-fusion calibrated probs| DIS["Split Disagreement<br/>(D_traffic, prior-adjusted D_text)"]
  FUS -->|z_fused| OOD["Dual-Mode Deep kNN OOD<br/>(Native + Text-Dropped Bank)"]
  FUS & DIS & OOD --> TRI["Open-World Decision Gate<br/>(LOFO val thresholds, D-COST-V2)"]
  TRI --> RET["Evidence: Frozen all-MiniLM-L6-v2<br/>(ATT&CK v19.2 + Confirmed Cases, 22.71M)"]
  RET --> OUT
  OUT --> UI["Streamlit Dashboard & CLI<br/>(Feedback Reservoir + 6-Signal Monitor)"]
```

- **Three genuinely interacting modalities:**
  1. **Modality 1 — Event Sequence (`ConnTransformer`, `3.92M` scratch):** 4-layer Transformer with continuous-only
     window-weighted normalisation (`sd_floor=0.1`, clip `[-10, 10]`, raw `[0, 1]` binaries), sinusoidal relative-time
     encodings, `[CLS || mean || max || attn]` pooling, on-the-fly summary MLP, Masked Event Modeling SSL, and
     Logit-Adjusted CE + SupCon.
  2. **Modality 2 — Protocol Strings (`ModernBERT-base + LoRA`, `151.28M`, `1.67M` trainable):** Fine-tuned strictly on
     the ledgered string + suffix-disjoint hard-negative corpus (never on TON_IoT window labels, preventing
     co-adaptation), scoring DNS, TLS 1.3 SNI (`ssl.server_name`), HTTP host+URI, user agents, X.509 subjects, and Zeek
     `weird_name` via LRU cache and length-safe window aggregation.
  3. **Modality 3 — 2D Temporal-Spectral Vision (`TrafficImageCNN`, `0.52M` scratch):** Built from **100% of raw
     un-subsampled window records** before the 256-event cap: Branch A (`3x60x32` identity-free semantic raster) +
     Branch B (`1x60x32` STFT mini-CNN + 300s global lag-autocorrelation/rFFT exposing 90±4s C2 beacons).
- **Programmatically verified parameter budget (`just params`, 6/6 instantiated, 0 stubs):**
  - Aggregate from-scratch models (`Tier1MLP` + `ConnTransformer` + `TrafficImageCNN` + `DecoupledFusionModule`):
    **`5.94M` / `50.00M` limit** (11.9%).
  - Aggregate pretrained + fine-tuned (`ModernBERT-base+LoRA` + frozen `all-MiniLM-L6-v2`): **`173.99M` / `1,000.00M`
    limit** (17.4%).
  - Largest single model (`ModernBERT-base+LoRA`): **`151.28M` / `200.00M` limit** (75.6%).
- **Deterministic vs. learned boundary:** Tier-0 rules (`configs/rules.toml`: `R001` scanning, `R002` password, `R003`
  injection, `A001` site host allowlist, `A002` mDNS/`.arpa` string-only allowlist) are kept completely separate from
  learned models and every rule is traced to development findings in [`docs/decisions.md`](docs/decisions.md).

## Quick Start (`uv` + `just`, Python 3.14, Zero `pip`)

Prerequisites: [`uv`](https://docs.astral.sh/uv/) and [`just`](https://just.systems) (if `just` is absent, run
`uvx --from rust-just just install`). `uv` provisions Python 3.14 automatically; `uv.lock` resolves native `cp314`
wheels across `linux/x86_64`, `linux/aarch64`, and `darwin/arm64` (Apple Silicon macOS 14+), plus Windows.

```bash
# 1. Create .venv from uv.lock and download SHA-256-pinned datasets, ATT&CK v19.2, ModernBERT, and all-MiniLM-L6-v2
just install

# 2. Instant ~5-second smoke demo on committed synthetic clinic samples + launch interactive Streamlit UI (http://127.0.0.1:8501)
just demo

# 3. Headless CLI demo only (no browser required)
just demo-cli

# 4. Run full test suite and Ruff lint
just test
just lint
```

**Strictly offline inference:** Every runtime command (`demo`, `predict`, `calibrate-site`, `evaluate`, `compare`,
`ablations`, `robustness`, `probes`, `efficiency`) sets `HF_HUB_OFFLINE=1` and loads weights exclusively from local
`models/` and `checkpoints/`. Only `just install` (`trilens fetch`) contacts the network over pinned SHA-256 HTTPS URLs.

## Instructor Evaluation Entrypoint (`just predict`)

Run TriLens zero-edit on any unseen Zeek log file (`.log`, `.log.gz`, `.json`, `.json.gz`), single Zeek capture
directory, or folder of multiple capture subdirectories:

```bash
# Default RFC 1918 + IPv6 ULA/link-local networks (or explicit Zeek local_orig=T)
just predict /path/to/zeek_logs

# Non-RFC1918 campus or custom enterprise subnets (quoted for PowerShell & POSIX safety)
just predict /path/to/campus_logs "143.88.0.0/16,10.20.0.0/16"

# Label-free site onboarding baseline for 6-signal drift monitoring
just calibrate-site /path/to/benign_site_logs
```

Outputs validated OCSF-aligned JSON lines to `outputs/predict/verdicts.jsonl` and a structured summary to
`outputs/predict/summary.json`, plus Loguru logs in `logs/predict.log`.

## Reproducing Every Report Table & Figure (`just evaluate`)

Committed release and ablation checkpoints live in `checkpoints/release/` and `checkpoints/ablations/`. On a clean
checkout after `just install`:

```bash
just evaluate
```

`just evaluate` deterministically regenerates every metric JSON, CSV table, and figure referenced by
`docs/final_report.md` (core evaluation + frozen sealed reproduction when `outputs/eval/sealed_receipt.json` matches
hashes, baseline comparison, ablations `A0–A11`, 5-level robustness `R1–R6`, 3-regime 6-signal monitoring drift
simulation, 6 explainability probes `X1–X6`, efficiency Pareto study, systematic failure taxonomy, and figures).
Grader clean-checkout reruns log sealed reads to gitignored `logs/repro_access.jsonl`, keeping committed
`outputs/test_access.jsonl` byte-identical.

## Justfile Recipes

| Recipe | Purpose |
|---|---|
| `just install` | `uv sync --locked` + SHA-256-verified fetch of pinned datasets, ATT&CK v19.2, ModernBERT, and `all-MiniLM-L6-v2` |
| `just prepare` | Build TON_IoT + CIC-IDS2017 windows, pre-subsample View-3 2D images, 15-pair dedup splits, strings + hard negatives, and 10k ledger |
| `just train` / `just train-multiseed` | Full pipeline (`train-tier1`, `train-ssl`, `train-scratch`, `train-image`, `train-finetune`, `train-fusion`, `build-index`, `thresholds`, `params`) across 5 scratch seeds `[7,19,42,73,101]` and 3 LoRA seeds `[7,19,42]` |
| `just build-index` | Build frozen `all-MiniLM-L6-v2` cosine index over MITRE ATT&CK v19.2 (`checkpoints/release/attack_index.npz`) and run 25-window Hit@3 check |
| `just evaluate` | Regenerate every report table, metric JSON, and figure (inference-only on frozen checkpoints) |
| `just compare` | Side-by-side TriLens vs. HGB (same-proc & max-prob) vs. naive & shortcut controls under `S1` & `S0` |
| `just ablations` | Run all 11 ablations (`A0–A11`, incl. decoupled vs. joint `A4` and clinic C2 beacon `A11`) |
| `just robustness` | Run 6 domain stresses × 5 severity levels (`R1–R6`) + 3-regime 6-signal monitoring drift simulation |
| `just probes` | Run 6 hypothesis-driven explainability probes (`X1–X6`) |
| `just efficiency` | Measure latency, RSS memory, and quality-vs-cost Pareto frontier (LRU, Tier-1, `max_len`, MiniLM, guarded INT8) |
| `just predict DIR [LOCAL_NETS]` | Score unseen Zeek captures strictly offline -> `outputs/predict/verdicts.jsonl` + `summary.json` |
| `just calibrate-site DIR` | Label-free site onboarding baseline -> `outputs/monitoring/site_baseline.json` |
| `just demo` / `demo-cli` / `demo-ui` | Run ~5s synthetic clinic CLI smoke demo and launch the single-page Streamlit triage dashboard |
| `just feedback-retrain` | Simulate bounded feedback reservoir retraining (`<= 400` ledger cap; never mutates release checkpoints) |
| `just test` / `just lint` / `just presubmit` | Run pytest, Ruff lint, and full pre-submission report word-budget & zero-drift verification |
| `just clean` | Remove rebuildable caches and intermediate files (preserves downloads, weights, release checkpoints, and evidence) |

## Repository Layout

| Path | Contents |
|---|---|
| `src/trilens/data/` | SHA-256 fetcher (`fetch.py`), streaming Zeek/TON_IoT parser (`zeek.py`), canonical schema (`schema.py`), windows (`windows.py`), Dual-Branch 2D images (`traffic_image.py`), 15-pair dedup splits (`splits.py`), 10k ledger (`ledger.py`), strings + hard negatives (`strings.py`), CIC-IDS2017 (`cic.py`), UWF-ZeekData24 (`uwf.py`), demo generators (`samples.py`) |
| `src/trilens/models/` | `Tier1MLP` (`tier1.py`), `ConnTransformer` (`conn.py`), `TrafficImageCNN` (`image.py`), `ModernBERT+LoRA` & `Eff#5` MiniLM (`text.py`), `DecoupledFusionModule` (`fusion.py`), Dual-Mode `DeepKNN` (`ood.py`), SSL & SupCon (`ssl.py`), instantiated param verifier (`params.py`), trainers (`train.py`) |
| `src/trilens/evaluation/` | Core & frozen reproduction (`evaluate.py`), baselines & controls (`baselines.py`), sign-verified calibration (`calibration.py`), `D-COST-V2` (`costs.py`), 5-fold LOFO & Kill-Gate (`lofo.py`), ablations, robustness, probes, efficiency, failure taxonomy, figures |
| `src/trilens/pipeline/` | Tier-0 rules (`rules.py`), triage & LOFO thresholds (`triage.py`), v1.0 verdicts (`verdict.py`), CLI/predict/demo (`demo.py`), feedback reservoir (`feedback.py`), wired stages (`stages.py`) |
| `src/trilens/retrieval/` | Offline frozen `all-MiniLM-L6-v2` ATT&CK v19.2 + confirmed-case retriever, templated summaries & counterfactuals (`evidence.py`) |
| `src/trilens/monitoring/` | 6-signal rolling drift monitor, label-free site calibration, 3-regime drift simulation & Maintainer Runbook (`monitor.py`) |
| `src/trilens/ui/` | Lean single-page Streamlit triage dashboard (`app.py`) |
| `configs/` | `default.toml`, `artifacts.toml`, `rules.toml`, `thresholds.json` |
| `data/reference/` | Committed suffix-disjoint `hard_neg_strings.csv` (300/75/150) and MITRE ATT&CK v19.2 `attack_v19_2_techniques.json` |
| `samples/` | Committed 100% synthetic clinic Zeek suite (`demo_synthetic/`) + 12 malformed edge cases (`malformed/`) |
| `checkpoints/` | Committed `release/` weights + `attack_index.npz` + `manifest.json`, and compact `ablations/` checkpoints |
| `experiments/` | Preserved OFAT sweep manifests, multi-seed summary CSV, TensorBoard logs, and pure-Python JSON run summaries |
| `outputs/` | Metrics, tables, figures, data quality reports, locked `ledger.json`, `test_access.jsonl`, monitoring & feedback sims |
| `docs/` | `final_report.md`, `final_handoff.md`, `redteam_verification_log.md`, `data_card.md`, `decisions.md`, `analyst_study_protocol.md`, `execution_state.md` |

### Report Verification & PDF Rendering

```bash
uv run --locked python tools/report/check_prose_pages.py --quarto docs/final_report.md
quarto pandoc docs/final_report.md -t typst -o logs/final_report.typ --standalone && quarto typst compile --root . logs/final_report.typ logs/final_report.pdf
```

## Data Provenance, Citations & Licences

Full provenance and SHA-256 pins are documented in [`docs/data_card.md`](docs/data_card.md),
[`configs/artifacts.toml`](configs/artifacts.toml), and [`NOTICE`](NOTICE). No third-party datasets are re-hosted.

- **TON_IoT Network Dataset** (UNSW Canberra, academic research use): N. Moustafa, *"A new distributed architecture for
  evaluating AI-based security systems at the edge: Network TON_IoT datasets,"* Sustainable Cities and Society,
  72:102994, 2021.
- **CIC-IDS2017 Zeek Logs & Corrected Labels** (CC BY 4.0, zero-shot cross-network evaluation): I. Sharafaldin, A. H.
  Lashkari, and A. A. Ghorbani (ICISSP 2018); corrected labels by G. Engelen, V. Rimmer, and W. Joosen (IEEE S&P
  Workshops 2021); Zeek Parquet mirror on Zenodo (`doi:10.5281/zenodo.21469685`).
- **UWF-ZeekData24** (University of West Florida, one-read sealed cross-dataset evaluation): S. S. Bagui et al.,
  University of West Florida Center for Cybersecurity, 2024.
- **Tranco Top-10k (`4672X`)** (research/non-commercial use): V. Le Pochat et al., *"Tranco: A Research-Oriented Top
  Sites Ranking Hardened Against Manipulation,"* NDSS 2019.
- **UMUDGA** (MIT License): M. Zago, M. Gil Pérez, and G. Martínez Pérez, Mendeley Data `doi:10.17632/y8ph45msv8.1`,
  2020.
- **Phishing URL Dataset** (CC BY 4.0): A. Hannousse and S. Yahiouche, Mendeley Data `doi:10.17632/c2gw7fy2j4.3`, 2021.
- **User-Agent Corpora:** `intoli/user-agents` (BSD-2-Clause) and `mthcht/awesome-lists` (MIT License).
- **MITRE ATT&CK Enterprise v19.2** (Apache-2.0 / MITRE ATT&CK terms): MITRE `attack-stix-data`.
- **Pretrained Models:** `answerdotai/ModernBERT-base` (Apache-2.0; B. Warner et al., 2024) and
  `sentence-transformers/all-MiniLM-L6-v2` (Apache-2.0; W. Wang et al., MiniLM, NeurIPS 2020).
