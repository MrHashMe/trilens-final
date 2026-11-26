# TriLens v1.4.3 recipes, CPU only (Python 3.14 via uv; zero pip usage; frozen v1.2.0 weights).
# Cross-platform PowerShell and POSIX safe; offline inference (HF_HUB_OFFLINE=1).
# Fresh checkout: `just install-runtime` -> `just demo` / `just predict DIR` / `just test`
# Full rebuild:   `just install` -> `just evaluate` (or `just evaluate-full` after `just train-multiseed`).

set windows-shell := ["powershell.exe", "-NoLogo", "-NoProfile", "-Command"]
run := "uv run --locked trilens"

# List all available recipes
default:
    @just --list

# Fast runtime-only install (~100 MB: .venv + all-MiniLM-L6-v2 + MITRE ATT&CK v19.2; sufficient for demo, predict, UI, tests)
install-runtime:
    uv sync --locked
    {{run}} fetch --only all_minilm_l6_v2 attack_v19_2

# Full install: .venv from uv.lock and all SHA-256-pinned datasets, ATT&CK v19.2, ModernBERT, and all-MiniLM-L6-v2 (~4 GB)
install:
    uv sync --locked
    {{run}} fetch

# Download only benchmark datasets & optional ModernBERT comparator weights (continues across host errors if requested)
fetch-data:
    {{run}} fetch --continue-on-error

# Prepare TON_IoT + CIC-IDS2017 windows, 15-pair dedup splits, dual-branch 2D traffic images, strings+hard-negs, and 10k ledger
prepare:
    {{run}} prepare

# Full training pipeline with the exact release seeds (101 traffic/fusion/tier1, 42 text); single-stage recipes default to seed 7
train: train-release

# Exact release-seed training pipeline (seed=101 traffic/fusion/tier1, seed=42 text)
train-release:
    {{run}} prepare
    {{run}} train-tier1 --seed 101
    {{run}} train-ssl --seed 101
    {{run}} train-scratch --seed 101
    {{run}} train-image --seed 101
    {{run}} train-finetune --seed 42
    {{run}} train-fusion --seed 101
    {{run}} build-index
    {{run}} thresholds
    {{run}} params

# Tier-1 fast recall screener MLP (with uncached-string & periodicity bypass guard)
train-tier1 seed="7":
    {{run}} train-tier1 --seed {{seed}}

# Label-free Masked Event Modeling SSL pretraining on registered train windows
train-ssl seed="7":
    {{run}} train-ssl --seed {{seed}}

# Modality 1: ConnTransformer (continuous-only normalizer, LA-CE + SupCon)
train-scratch seed="7":
    {{run}} train-scratch --seed {{seed}}

# Modality 3: Dual-Branch TrafficImageCNN (3x60x32 semantic raster + 2-ch count/bytes STFT/autocorrelation + asym MLP)
train-image seed="7":
    {{run}} train-image --seed {{seed}}

# Modality 2: Fine-tuned all-MiniLM-L6-v2 on ledgered strings + apex-disjoint hard negatives (ModernBERT+LoRA comparator in A8/E1)
train-finetune seed="7":
    {{run}} train-finetune --seed {{seed}}

# Stage-2 frozen-encoder DecoupledFusionModule + Stage-1 [z_conn || z_img] Deep kNN OOD bank
train-fusion seed="7":
    {{run}} train-fusion --seed {{seed}}

# All 5 scratch seeds [7,19,42,73,101] and 3 LoRA seeds [7,19,42]
train-multiseed:
    {{run}} train-multiseed

# Logged One-Factor-at-a-Time (OFAT) sweeps on LOFO validation
train-ofat seed="7":
    {{run}} train-ofat --seed {{seed}}

# Multi-seed (3-seed) confirmation sweep over the top-4 ConnTransformer OFAT configs (with pre-clip grad-norm logging)
train-ofat-multiseed seeds="7,42,101":
    {{run}} train-ofat-multiseed --seeds "{{seeds}}"

# Build frozen all-MiniLM-L6-v2 cosine index over MITRE ATT&CK v19.2 techniques
build-index:
    {{run}} build-index

# Sign-verified calibration and LOFO bootstrap thresholds on validation only (writes configs/thresholds.json)
thresholds:
    {{run}} thresholds

# Programmatically verified parameter table across all instantiated modules (<=50M scratch, <=1B pre+FT, <=200M max)
params:
    {{run}} params

# Regenerates all non-sealed tables, metric JSONs, figures, and build_manifest.json via cached single-process `evaluate-all` (0 sealed reads)
evaluate:
    {{run}} evaluate-all

# One command: rebuild every non-sealed table and figure, refill the report, then check report numbers against outputs (0 sealed reads)
reproduce: evaluate report presubmit

# Full rebuild including 5-seed refit ablations, 5-seed pipeline, and 3-fold host-disjoint folds (requires `just train-multiseed`)
evaluate-full:
    {{run}} evaluate-all --full-rebuild

# Receipt-verified frozen reproduction of sealed_test + UWF-ZeekData24 (explicit opt-in; never triggered by `just evaluate`)
evaluate-repro-sealed:
    {{run}} evaluate-all --repro-sealed

# One-time single-process frozen evaluation of sealed_test + UWF-ZeekData24 (clean git tree + TRILENS_UNSEAL=final-test)
evaluate-final:
    {{run}} evaluate-final

# Matched-FPR operating curves and exact S1 cost decomposition
matched-budget:
    {{run}} matched-budget

# Refit 7-subset x 5-seed modality ablations and exact Shapley values (requires `just train-multiseed`)
refit-ablations:
    {{run}} refit-ablations

# 5-seed full-pipeline stability and host-grouped CV audit (requires `just train-multiseed`)
multiseed-eval:
    {{run}} multiseed-eval

# Non-sealed forensic audits (H4, H6, H7, H8, H12, clinic prevalence sensitivity, sparse-discount ablation)
forensic-audits:
    {{run}} forensic-audits

# Same-budget fair fusion comparison and selective multimodal switch study (zero sealed reads)
fair-fusion:
    {{run}} fair-fusion

# Leave-One-Family-Out (LOFO) validation and Gate G1 threshold transfer audit
lofo-gate seed="101":
    {{run}} lofo-gate --seed {{seed}}

# Regenerate docs/final_report.md and docs/final_handoff.md strictly from committed JSON/CSV outputs
report tests="316":
    uv run --locked python tools/report/fill.py --final --tests {{tests}}

# Render docs/final_report.md to <=8-page A4 PDF via Quarto Typst
report-pdf:
    quarto render docs/final_report.md --to typst

# Baseline vs final system side-by-side comparison
compare:
    {{run}} compare

# Systematic ablation suite A0-A11
ablations:
    {{run}} ablations

# 6-stress x 5-level robustness suite R1-R6 + 3-regime 6-signal monitoring drift simulation
robustness:
    {{run}} robustness
    {{run}} monitor-sim

# Hypothesis-driven explainability probes X1-X6 + ConnTransformer feature-group probe X7
probes:
    {{run}} probes

# Latency, memory, and quality-vs-cost Pareto efficiency study
efficiency:
    {{run}} efficiency

# Bounded analyst feedback reservoir retraining simulation (<=400 cap; never mutates release checkpoints)
feedback-retrain:
    {{run}} feedback-retrain --simulate

# Instructor evaluation entrypoint (supports optional out dir, local CIDRs, policy, and sensor ID; PowerShell 5.1 & POSIX safe)
predict dir out="" local_nets="" policy="" sensor_id="":
    {{run}} predict "{{dir}}" {{ if out != "" { '--out "' + out + '"' } else { '' } }} {{ if local_nets != "" { '--local-nets "' + local_nets + '"' } else { '' } }} {{ if policy != "" { '--policy "' + policy + '"' } else { '' } }} {{ if sensor_id != "" { '--sensor-id "' + sensor_id + '"' } else { '' } }}

# Label-free site calibration onboarding on a folder of benign site Zeek logs
calibrate-site dir local_nets="":
    {{run}} calibrate-site "{{dir}}" {{ if local_nets != "" { '--local-nets "' + local_nets + '"' } else { '' } }}

# CLI smoke demo (under a minute on a laptop CPU) on committed synthetic clinic samples + launch interactive local Streamlit Web UI
demo:
    {{run}} demo-cli --out logs/demo_cli
    {{run}} demo-ui

# CLI smoke demo only (headless / CI safe; writes to gitignored logs/demo_cli by default so outputs/demo stays clean)
demo-cli out="logs/demo_cli":
    {{run}} demo-cli --out "{{out}}"

# Launch interactive local Streamlit Web UI only
demo-ui:
    {{run}} demo-ui

# Unit and integration tests
test:
    uv run --locked pytest

# Ruff lint and formatting check (Google docstrings, zero print(), zero commented-out code)
lint:
    uv run --locked ruff check .
    uv run --locked ruff format --check .

# Full pre-submission gate: pytest, ruff check+format, zero TEAM markers, prose word count [1800, 2850], fill.py zero-drift
presubmit $TRILENS_PRESUBMIT="1":
    uv run --locked pytest
    uv run --locked ruff check .
    uv run --locked ruff format --check .

# Delete rebuildable artefacts (keeps raw downloads, weights, committed outputs and release checkpoints)
clean:
    {{run}} clean
