# TriLens v1.0.0 recipes, CPU only (Python 3.14 via uv; zero pip usage).
# Cross-platform PowerShell and POSIX safe; offline inference (HF_HUB_OFFLINE=1).
# Fresh checkout: `just install` -> `just demo` / `just evaluate` / `just predict DIR` / `just test`.

set windows-shell := ["powershell.exe", "-NoLogo", "-NoProfile", "-Command"]
run := "uv run --locked trilens"

# List all available recipes
default:
    @just --list

# Install .venv from uv.lock and download SHA-256-pinned datasets, ATT&CK v19.2, ModernBERT, and all-MiniLM-L6-v2
install:
    uv sync --locked
    {{run}} fetch

# Prepare TON_IoT + CIC-IDS2017 windows, 15-pair dedup splits, dual-branch 2D traffic images, strings+hard-negs, and 10k ledger
prepare:
    {{run}} prepare

# Full single-seed release training pipeline (use `just train-multiseed` for all 5 scratch / 3 LoRA seeds)
train: prepare train-tier1 train-ssl train-scratch train-image train-finetune train-fusion build-index thresholds params

# Tier-1 fast recall screener MLP (with uncached-string & periodicity bypass guard)
train-tier1 seed="7":
    {{run}} train-tier1 --seed {{seed}}

# Label-free Masked Event Modeling SSL pretraining on registered train windows
train-ssl seed="7":
    {{run}} train-ssl --seed {{seed}}

# Modality 1: ConnTransformer (continuous-only normalizer, LA-CE + SupCon + SWA)
train-scratch seed="7":
    {{run}} train-scratch --seed {{seed}}

# Modality 3: Dual-Branch TrafficImageCNN (3x60x32 semantic raster + 1s STFT/autocorrelation)
train-image seed="7":
    {{run}} train-image --seed {{seed}}

# Modality 2: ModernBERT-base + LoRA on ledgered strings + suffix-disjoint hard negatives
train-finetune seed="7":
    {{run}} train-finetune --seed {{seed}}

# Stage-2 frozen-encoder DecoupledFusionModule + Dual-Mode Deep kNN OOD bank
train-fusion seed="7":
    {{run}} train-fusion --seed {{seed}}

# All 5 scratch seeds [7,19,42,73,101] and 3 LoRA seeds [7,19,42]
train-multiseed:
    {{run}} train-multiseed

# Logged One-Factor-at-a-Time (OFAT) sweeps on LOFO validation
train-ofat seed="7":
    {{run}} train-ofat --seed {{seed}}

# Build frozen all-MiniLM-L6-v2 cosine index over MITRE ATT&CK v19.2 techniques
build-index:
    {{run}} build-index

# Sign-verified calibration and LOFO bootstrap thresholds on validation only (writes configs/thresholds.json)
thresholds:
    {{run}} thresholds

# Programmatically verified parameter table across all instantiated modules (<=50M scratch, <=1B pre+FT, <=200M max)
params:
    {{run}} params

# Regenerates EVERY table, metric JSON, and figure in docs/final_report.md (auto-reproduces frozen sealed receipt if verified)
evaluate:
    {{run}} evaluate-core
    {{run}} compare
    {{run}} ablations
    {{run}} robustness
    {{run}} monitor-sim
    {{run}} probes
    {{run}} efficiency
    {{run}} failure-taxonomy
    {{run}} render-figures

# One-time single-process frozen evaluation of sealed_test + UWF-ZeekData24 (clean git tree + TRILENS_UNSEAL=final-test)
evaluate-final:
    {{run}} evaluate-final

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

# Hypothesis-driven explainability probes X1-X6
probes:
    {{run}} probes

# Latency, memory, and quality-vs-cost Pareto efficiency study
efficiency:
    {{run}} efficiency

# Bounded analyst feedback reservoir retraining simulation (<=400 cap; never mutates release checkpoints)
feedback-retrain:
    {{run}} feedback-retrain --simulate

# Instructor evaluation entrypoint (omits --local-nets when empty; quotes it when set for PowerShell 5.1 safety)
predict dir local_nets="":
    {{run}} predict "{{dir}}" {{ if local_nets != "" { '--local-nets "' + local_nets + '"' } else { '' } }}

# Label-free site calibration onboarding on a folder of benign site Zeek logs
calibrate-site dir local_nets="":
    {{run}} calibrate-site "{{dir}}" {{ if local_nets != "" { '--local-nets "' + local_nets + '"' } else { '' } }}

# Instant ~5s CLI smoke demo on committed synthetic clinic samples + launch interactive local Streamlit Web UI
demo:
    {{run}} demo-cli
    {{run}} demo-ui

# CLI smoke demo only (headless / CI safe)
demo-cli:
    {{run}} demo-cli

# Launch interactive local Streamlit Web UI only
demo-ui:
    {{run}} demo-ui

# Unit and integration tests
test:
    uv run --locked pytest

# Ruff lint (Google docstrings, zero print(), zero commented-out code)
lint:
    uv run --locked ruff check .

# Full pre-submission gate: pytest, ruff, zero TEAM markers, prose-only word count [1800, 2850], fill.py zero-drift
presubmit $TRILENS_PRESUBMIT="1":
    uv run --locked pytest
    uv run --locked ruff check .

# Delete rebuildable artefacts (keeps raw downloads, weights, committed outputs and release checkpoints)
clean:
    {{run}} clean
