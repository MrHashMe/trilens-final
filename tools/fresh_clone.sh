#!/bin/sh
# Fresh-clone check in a minimal Debian container: only git, curl and CA certs on top of the base image.
# Usage, from the repository root (commit first; the clone sees committed files only):
#   docker run --rm -v "$PWD:/src:ro" debian:trixie-slim sh /src/tools/fresh_clone.sh <git ref> <demo|lock|full> > fresh_clone.log 2>&1
# demo: the README path (just install, just demo, which prepares the data on first use), then test and lint; it never
# runs `just evaluate`. lock: uv sync, import check, test, lint (no downloads of data or weights). full: also runs
# `just evaluate` before the demo, which reads report_test (a test read).
# Add -v <dir>:/out to keep the container's outputs/. Writes nothing to /src. Evidence for the handoff: save the log
# as outputs/fresh_clone/run.log; in full mode only, also save <dir>/outputs_container/eval/metrics.json as
# outputs/fresh_clone/metrics.json (demo and lock modes do not re-run evaluate, so that file is the committed one).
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
  uv run --locked python -c "import torch, transformers, peft, polars, sklearn, pydantic, loguru; import platform; print(platform.machine(), torch.__version__, torch.backends.openmp.is_available())"
  step "just test (data-dependent tests skip)"
  uv run --locked just test
  step "just lint"
  uv run --locked just lint
  exit 0
fi

step "just install (README path: uvx --from rust-just just install)"
uvx --from rust-just==1.58.0 just install
if [ "$MODE" = "full" ]; then
  step "just evaluate (prepares data on first use)"
  uv run --locked just evaluate
fi
step "just demo (prepares data on first use in demo mode)"
uv run --locked just demo
step "just test"
uv run --locked just test
step "just lint"
uv run --locked just lint
step "artefacts"
ls -la outputs/eval outputs/figures outputs/demo
git status --short | head -30
if [ -d /out ]; then cp -r outputs /out/outputs_container; fi
step "done"
