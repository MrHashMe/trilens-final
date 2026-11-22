# TriLens recipes, CPU only. install, evaluate, demo, test and lint ran from a clean checkout on Linux x86-64
# (63b3c4f, outputs/fresh_clone/run.log); Linux aarch64 and Apple Silicon macOS 14+ are lock-resolved (no Intel Mac:
# torch has no macOS x86-64 wheel).
# Fresh machine: just install -> just evaluate / just demo (committed release checkpoints; data is prepared on
# first use). just train re-runs everything and replaces the release checkpoints and thresholds.

set windows-shell := ["powershell.exe", "-NoLogo", "-NoProfile", "-Command"]

run := "uv run --locked trilens"

# List recipes
default:
    @just --list

# Create .venv from uv.lock, then download the pinned data and ModernBERT weights (sha256-checked, ~4 GB)
install:
    uv sync --locked
    {{run}} fetch

# Prepare data, train both models, choose thresholds on validation (~35 min on 8 CPU threads)
train: prepare train-scratch train-finetune thresholds params

# Windows, splits, 10k ledger and string set from the raw downloads
prepare:
    {{run}} prepare

# Conn-sequence Transformer from random init
train-scratch:
    {{run}} train-scratch

# ModernBERT-base + LoRA string classifier
train-finetune:
    {{run}} train-finetune

# Temperature and decision thresholds, chosen on the validation split only
thresholds:
    {{run}} thresholds

# Parameter table from the instantiated modules, checked against the course limits
params:
    {{run}} params

# Every reported number, on the held-out report_test split (sealed final test untouched; prepares data if needed)
evaluate:
    {{run}} evaluate

# Raw Zeek logs -> validated verdicts, on validation-window samples and malformed inputs (prepares data if needed)
demo:
    {{run}} demo

# Unit and integration tests (data- and model-dependent tests skip when artefacts are absent)
test:
    uv run --locked pytest

# Before tagging the submission: every test plus no TEAM TO WRITE markers, report length and links
presubmit $TRILENS_PRESUBMIT="1":
    uv run --locked pytest
    uv run --locked ruff check .

# Ruff lint (docstrings, no print, no commented-out code)
lint:
    uv run --locked ruff check .

# Delete rebuildable artefacts (keeps raw downloads, weights, committed outputs and release checkpoints)
clean:
    {{run}} clean
