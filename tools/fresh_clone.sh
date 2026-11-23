#!/bin/sh
# Fresh-clone check in a minimal Debian container: only git, curl and CA certs on top of the base image.
# Usage, from the repository root (commit first; the clone sees committed files only):
#   docker run --rm -v "$PWD:/src:ro" debian:trixie-slim sh /src/tools/fresh_clone.sh <git ref> <demo|lock|full> > fresh_clone.log 2>&1
# Modes (TriLens v1.0.0):
#   lock: uv sync --locked, import/forward-pass smoke, just test, just lint (no raw dataset downloads).
#   demo: README path (just install, just demo-cli, just predict on clinic_c2_beacon, just test, just lint).
#   full: also runs full `just evaluate` (in frozen_reproduction mode when sealed_receipt.json is verified, leaving
#         outputs/test_access.jsonl byte-identical) followed by `just presubmit`.
# Add -v <dir>:/out to export outputs/. Writes nothing to /src.
set -eu
REF="$1"
MODE="$2"
case "$MODE" in demo|lock|full) ;; *) echo "mode must be demo, lock or full" >&2; exit 2 ;; esac
step() { printf '\n===== %s  [%s]\n' "$1" "$(date -u +%H:%M:%S)"; }

step "system"
uname -a
cat /etc/os-release | head -2
apt-get update -qq >/dev/null && apt-get install -y -qq --no-install-recommends git curl ca-certificates >/dev/null
git config --global --add safe.directory '*'  # /src may belong to the host user (a CI runner); the container is root
step "install uv 0.12.23 (astral installer)"
curl -LsSf https://astral.sh/uv/0.12.23/install.sh | sh >/dev/null 2>&1
export PATH="$HOME/.local/bin:$PATH"
uv --version
command -v python3 || echo "no system python (expected)"

step "clone $REF"
git clone -q /src /work
cd /work
git checkout -q "$REF"
git log --oneline -1

if [ "$MODE" = "lock" ]; then
  step "uv sync --locked"
  uv sync --locked
  step "import + forward pass"
  uv run --locked python -c "import torch, transformers, peft, polars, sklearn, pydantic, loguru, streamlit; import platform; print(platform.machine(), torch.__version__, torch.backends.openmp.is_available())"
  step "just test (data-dependent tests skip)"
  uv run --locked just test
  step "just lint"
  uv run --locked just lint
  exit 0
fi

step "just install (README path: uvx --from rust-just just install)"
uvx --from rust-just==1.58.0 just install
if [ "$MODE" = "full" ]; then
  step "just evaluate (frozen_reproduction mode when sealed_receipt.json verified)"
  uv run --locked just evaluate
fi
step "just demo-cli (headless CLI demo; avoids blocking Streamlit server)"
uv run --locked just demo-cli
step "just predict (unseen synthetic clinic C2 beacon)"
uv run --locked just predict samples/demo_synthetic/clinic_c2_beacon
step "just test"
uv run --locked just test
step "just lint"
uv run --locked just lint
if [ "$MODE" = "full" ]; then
  step "just presubmit"
  uv run --locked just presubmit
fi
step "artefacts"
ls -la outputs/eval outputs/figures outputs/demo
git status --short | head -30
if [ -d /out ]; then cp -r outputs /out/outputs_container; fi
step "done"
