#!/usr/bin/env bash
# TriLens Apple Silicon (darwin/arm64) fresh-clone verification & benchmark script.
# Strict exit-code hygiene (`set -euo pipefail`, unmasked PIPESTATUS exit codes, zero blocking UI).
# Zero fabrication: verifies exact tag checkout (when requested), captures genuine hardware info,
# cold-start CLI runtime + strict Pydantic validation, warm batch-1 full shipped path latency
# (Conn+Image+Text+Fusion+OOD+Rules), raw-folder throughput, true OS peak RSS, and test/lint logs.
#
# Usage (from repository root on an Apple Silicon Mac):
#   bash tools/handoff/mac_clean_run.sh [--expected-tag v1.4.5-mac-ready] [--skip-install] [--allow-non-mac]
#
# Outputs:
#   outputs/mac_clean/run.log     Full transcript of install, lint, test, demo-cli, predict, and benchmark
#   outputs/mac_clean/bench.json  Structured hardware, timing, peak RSS, cache state, and verdict summary
set -euo pipefail

ALLOW_NON_MAC=0
SKIP_INSTALL=0
EXPECTED_TAG="${EXPECTED_TAG:-}"
while [ "$#" -gt 0 ]; do
  case "$1" in
    --allow-non-mac) ALLOW_NON_MAC=1; shift ;;
    --skip-install) SKIP_INSTALL=1; shift ;;
    --expected-tag)
      if [ "$#" -lt 2 ]; then
        echo "ERROR: --expected-tag requires a tag argument" >&2
        exit 2
      fi
      EXPECTED_TAG="$2"
      shift 2
      ;;
    --expected-tag=*)
      EXPECTED_TAG="${1#*=}"
      shift
      ;;
    -h|--help)
      echo "Usage: bash tools/handoff/mac_clean_run.sh [--expected-tag TAG] [--skip-install] [--allow-non-mac]"
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 2
      ;;
  esac
done

OS_NAME="$(uname -s)"
ARCH_NAME="$(uname -m)"
if [ "$OS_NAME" != "Darwin" ] || [ "$ARCH_NAME" != "arm64" ]; then
  if [ "$ALLOW_NON_MAC" -ne 1 ]; then
    echo "ERROR: Expected Darwin arm64 (Apple Silicon), detected ${OS_NAME} ${ARCH_NAME}." >&2
    echo "Run this script natively on an Apple Silicon Mac (or pass --allow-non-mac for harness testing)." >&2
    exit 1
  fi
fi

if ! command -v uv >/dev/null 2>&1; then
  echo "ERROR: uv is required (install from https://docs.astral.sh/uv/ — use uv only)." >&2
  exit 1
fi

UTC_NOW="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
GIT_SHA="$(git rev-parse --short=12 HEAD 2>/dev/null || echo unknown)"
GIT_BRANCH="$(git branch --show-current 2>/dev/null || echo detached)"
GIT_TAG="$(git describe --tags --exact-match HEAD 2>/dev/null || echo untagged)"
EXACT_TAG_VERIFIED=0

if [ -n "${EXPECTED_TAG}" ]; then
  if [ "${GIT_TAG}" != "${EXPECTED_TAG}" ]; then
    echo "ERROR: Expected exact git tag checkout '${EXPECTED_TAG}', found '${GIT_TAG}' (HEAD=${GIT_SHA})." >&2
    echo "Run: git checkout tags/${EXPECTED_TAG}" >&2
    exit 1
  fi
  EXACT_TAG_VERIFIED=1
elif [ "${GIT_TAG}" != "untagged" ]; then
  EXACT_TAG_VERIFIED=1
fi

OUT_DIR="outputs/mac_clean"
LOG_FILE="${OUT_DIR}/run.log"
BENCH_FILE="${OUT_DIR}/bench.json"
mkdir -p "${OUT_DIR}"

LOG_TMP="$(mktemp)"
BENCH_TMP="$(mktemp)"
DEMO_TMP="$(mktemp -d)"
PRED_TMP="$(mktemp -d)"
PRED_KF_TMP="$(mktemp -d)"
PRED_R5_TMP="$(mktemp -d)"
PRED_CO_TMP="$(mktemp -d)"
RUN_COMPLETED=0

cleanup() {
  local rc=$?
  if [ "${RUN_COMPLETED}" -ne 1 ] && [ -f "${LOG_TMP:-}" ]; then
    cp "${LOG_TMP}" "${OUT_DIR}/run.failed.log" 2>/dev/null || true
  fi
  rm -f "${LOG_TMP:-}" "${BENCH_TMP:-}"
  rm -rf "${DEMO_TMP:-}" "${PRED_TMP:-}" "${PRED_KF_TMP:-}" "${PRED_R5_TMP:-}" "${PRED_CO_TMP:-}"
  return "${rc}"
}
trap cleanup EXIT

if [ "$OS_NAME" = "Darwin" ]; then
  CPU_BRAND="$(sysctl -n machdep.cpu.brand_string 2>/dev/null || echo AppleSilicon)"
  MEM_BYTES="$(sysctl -n hw.memsize 2>/dev/null || echo 0)"
else
  CPU_BRAND="$(uname -p 2>/dev/null || echo unknown)"
  MEM_BYTES="0"
fi

{
  echo "===================================================================="
  echo "TriLens Clean-Clone Verification Log (Headless — No Blocking UI)"
  echo "UTC:      ${UTC_NOW}"
  echo "Platform: ${OS_NAME} ${ARCH_NAME}"
  echo "CPU:      ${CPU_BRAND}"
  echo "Memory:   ${MEM_BYTES} bytes"
  echo "Branch:   ${GIT_BRANCH} (${GIT_SHA})"
  echo "Tag:      ${GIT_TAG} (exact_tag_verified=${EXACT_TAG_VERIFIED})"
  echo "uv:       $(uv --version)"
  echo "===================================================================="
} > "${LOG_TMP}"

# Capture exact command exit code via PIPESTATUS[0] even when logging to staging log (never mask failures behind tee).
run_step() {
  local label="$1"
  shift
  printf '\n===== [%s] %s =====\n' "$(date -u +%H:%M:%SZ)" "$label" | tee -a "${LOG_TMP}"
  local rc=0
  set +e
  "$@" 2>&1 | tee -a "${LOG_TMP}"
  rc=${PIPESTATUS[0]}
  set -e
  if [ "$rc" -ne 0 ]; then
    printf '\n[ERROR] Step failed (%s) with exit code %d\n' "$label" "$rc" | tee -a "${LOG_TMP}" >&2
    exit "$rc"
  fi
}

if [ "$SKIP_INSTALL" -eq 0 ]; then
  run_step "uv sync --locked" uv sync --locked
  run_step "just install-runtime" uv run --locked just install-runtime
else
  run_step "uv sync --locked" uv sync --locked
fi

# Strictly offline from this point forward: zero HuggingFace Hub or external network calls allowed.
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1
export HF_DATASETS_OFFLINE=1

# Non-blocking verification steps only (NEVER launch blocking `streamlit` here; write demo/predict to scratch dirs).
run_step "just lint" uv run --locked just lint
run_step "just demo-cli" uv run --locked python -m trilens.cli demo-cli --out "${DEMO_TMP}"
run_step "just test" uv run --locked just test
run_step "just presubmit" env TRILENS_PRESUBMIT=1 uv run --locked pytest tests/test_presubmit.py
run_step "just predict samples/demo_synthetic/clinic_c2_beacon" \
  uv run --locked just predict samples/demo_synthetic/clinic_c2_beacon "${PRED_TMP}"
run_step "just predict samples/known_failures/log4shell_ua" \
  uv run --locked just predict samples/known_failures/log4shell_ua "${PRED_KF_TMP}"
run_step "just predict samples/known_failures/r5_corrupted_telemetry" \
  uv run --locked just predict samples/known_failures/r5_corrupted_telemetry "${PRED_R5_TMP}"
run_step "predict --policy conn_only --pseudonymize-ips" \
  uv run --locked python -m trilens.cli predict samples/demo_synthetic/clinic_c2_beacon --out "${PRED_CO_TMP}" --policy conn_only --pseudonymize-ips

# Measure: (1) cold start CLI runtime + Pydantic output validation,
#          (2) warm batch-1 single-window latency through the FULL shipped path (Conn+Image+Text+Fusion+OOD+Rules),
#          (3) raw-folder throughput,
#          (4) true OS peak process RSS (/usr/bin/time -l or ru_maxrss).
run_step "benchmark cold-start, warm batch-1 full path, raw-folder throughput, and true peak RSS" \
  env CPU_BRAND="${CPU_BRAND}" MEM_BYTES="${MEM_BYTES}" GIT_BRANCH="${GIT_BRANCH}" \
      GIT_SHA="${GIT_SHA}" GIT_TAG="${GIT_TAG}" EXACT_TAG_VERIFIED="${EXACT_TAG_VERIFIED}" \
      BENCH_FILE="${BENCH_TMP}" \
  uv run --locked python - <<'PYEOF'
import json
import os
import platform
import re
import resource
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"

from trilens.data.zeek import read_zeek, split_rejects
from trilens.pipeline.demo import _try_load_retriever, assess
from trilens.pipeline.triage import Scorer, load_conn_only_thresholds, load_thresholds
from trilens.pipeline.verdict import Verdict
from trilens.utils.config import load_config

target_dir = Path("samples/demo_synthetic/clinic_c2_beacon")
synth_root = Path("samples/demo_synthetic")

# 1. Cold start + true child peak RSS via `/usr/bin/time -l` (macOS) or `ru_maxrss` fallback.
# Always invoke via `sys.executable -m trilens.cli` so spaces in parent directory paths never break shebangs.
cold_out_dir = Path(tempfile.mkdtemp(prefix="trilens_mac_cold_"))
try:
    cold_cmd = [sys.executable, "-m", "trilens.cli", "predict", str(target_dir), "--out", str(cold_out_dir)]
    t_cold0 = time.perf_counter()
    rss_source = "resource.RUSAGE_CHILDREN"
    peak_rss_mb = 0.0
    if platform.system() == "Darwin" and Path("/usr/bin/time").is_file():
        proc = subprocess.run(
            ["/usr/bin/time", "-l", *cold_cmd],
            check=False,
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            sys.stderr.write(f"cold-start failed (rc={proc.returncode}):\n{proc.stdout}\n{proc.stderr}\n")
            raise subprocess.CalledProcessError(proc.returncode, proc.args, proc.stdout, proc.stderr)
        m = re.search(r"(\d+)\s+maximum resident set size", proc.stderr)
        if m:
            peak_rss_mb = round(int(m.group(1)) / (1024.0 * 1024.0), 2)
            rss_source = "/usr/bin/time -l (bytes)"
    else:
        proc = subprocess.run(cold_cmd, check=False, capture_output=True, text=True)
        if proc.returncode != 0:
            sys.stderr.write(f"cold-start failed (rc={proc.returncode}):\n{proc.stdout}\n{proc.stderr}\n")
            raise subprocess.CalledProcessError(proc.returncode, proc.args, proc.stdout, proc.stderr)
    cold_start_s = round(time.perf_counter() - t_cold0, 4)

    ru_child = resource.getrusage(resource.RUSAGE_CHILDREN)
    ru_rss_mb = round(
        float(ru_child.ru_maxrss) / (1024.0 * 1024.0 if platform.system() == "Darwin" else 1024.0),
        2,
    )
    if peak_rss_mb <= 0.0:
        peak_rss_mb = ru_rss_mb

    # Validate cold-start output verdicts + input manifest against strict Pydantic Verdict contract.
    cold_verdicts_file = cold_out_dir / "verdicts.jsonl"
    if not cold_verdicts_file.is_file():
        raise RuntimeError(f"cold-start predict did not create {cold_verdicts_file}")
    cold_verdicts = [
        Verdict.model_validate_json(ln)
        for ln in cold_verdicts_file.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    if not cold_verdicts:
        raise RuntimeError("cold-start predict emitted 0 verdicts")
finally:
    shutil.rmtree(cold_out_dir, ignore_errors=True)

# 2. Warm batch-1 single-window latency across ALL distinct synthetic captures with real retriever & fresh cache.
cfg = load_config()
th = load_thresholds(cfg.pipeline.thresholds_file)
scorer = Scorer(cfg)
retriever = _try_load_retriever(cfg)
prov = scorer.provenance(cfg.pipeline.thresholds_file)
folders = sorted(p for p in synth_root.iterdir() if p.is_dir() and (p / "conn.log").is_file())

# Warm-up pass (initializes PyTorch kernels and tokenizer).
_ = assess(target_dir, cfg, scorer, th, prov, retriever=retriever)

warm_lat_ms: list[float] = []
target_warm_verdicts: list[Verdict] = []
for rep in range(2):
    for fld in folders:
        scorer.cache.clear()
        scorer.lru_cache.clear()
        t0 = time.perf_counter()
        cur_verdicts = assess(fld, cfg, scorer, th, prov, retriever=retriever)
        warm_lat_ms.append((time.perf_counter() - t0) * 1000.0)
        if fld.resolve() == target_dir.resolve():
            target_warm_verdicts = cur_verdicts
warm_lat_ms.sort()
p50_ms = round(statistics.median(warm_lat_ms), 2)
p95_idx = min(len(warm_lat_ms) - 1, int(round(0.95 * (len(warm_lat_ms) - 1))))
p95_ms = round(warm_lat_ms[p95_idx], 2)

# 2b. Warm batch-1 single-window latency for recommended lean Connection-only + 256-d kNN policy.
th_conn = load_conn_only_thresholds(cfg, base_th=th)
_ = assess(target_dir, cfg, scorer, th_conn, prov, retriever=None, policy="conn_only")
conn_lat_ms: list[float] = []
for rep in range(2):
    for fld in folders:
        t0 = time.perf_counter()
        _ = assess(fld, cfg, scorer, th_conn, prov, retriever=None, policy="conn_only")
        conn_lat_ms.append((time.perf_counter() - t0) * 1000.0)
conn_lat_ms.sort()
conn_p50_ms = round(statistics.median(conn_lat_ms), 2)
conn_p95_idx = min(len(conn_lat_ms) - 1, int(round(0.95 * (len(conn_lat_ms) - 1))))
conn_p95_ms = round(conn_lat_ms[conn_p95_idx], 2)

# 3. Raw-folder end-to-end throughput across all committed synthetic Zeek folders.
total_conns = 0
for fld in folders:
    df_c, _ = split_rejects(read_zeek(fld, cfg.pipeline.max_input_bytes), fld.name)
    total_conns += df_c.height

scorer.cache.clear()
scorer.lru_cache.clear()
t_fld0 = time.perf_counter()
folder_verdicts: list[Verdict] = []
for fld in folders:
    folder_verdicts.extend(assess(fld, cfg, scorer, th, prov, retriever=retriever))
raw_folder_elapsed_s = round(time.perf_counter() - t_fld0, 4)
raw_folder_conn_per_s = round(total_conns / max(raw_folder_elapsed_s, 1e-6), 1)

ru_self = resource.getrusage(resource.RUSAGE_SELF)
self_rss_mb = round(
    float(ru_self.ru_maxrss) / (1024.0 * 1024.0 if platform.system() == "Darwin" else 1024.0),
    2,
)
true_peak_rss_mb = round(max(peak_rss_mb, ru_rss_mb, self_rss_mb), 2)

verdict_counts: dict[str, int] = {}
for v in folder_verdicts:
    verdict_counts[v.verdict] = verdict_counts.get(v.verdict, 0) + 1

bench = {
    "utc": datetime.now(UTC).isoformat(timespec="seconds"),
    "platform": platform.system(),
    "machine": platform.machine(),
    "python": platform.python_version(),
    "cpu_brand": os.environ.get("CPU_BRAND", "unknown"),
    "mem_bytes": int(os.environ.get("MEM_BYTES", "0") or "0"),
    "git_branch": os.environ.get("GIT_BRANCH", "unknown"),
    "git_sha": os.environ.get("GIT_SHA", "unknown"),
    "git_tag": os.environ.get("GIT_TAG", "untagged"),
    "exact_tag_verified": os.environ.get("EXACT_TAG_VERIFIED") == "1",
    "cache_state": {
        "hf_hub_offline": os.environ.get("HF_HUB_OFFLINE"),
        "cold_start_cache": "cold_process_and_empty_lru",
        "warm_batch1_cache": "warm_models_and_fresh_lru",
        "raw_folder_cache": "warm_models_and_fresh_lru",
    },
    "cold_start_s": cold_start_s,
    "warm_batch1_full_path": {
        "target": f"{synth_root}/* ({len(folders)} captures x 2 reps; anchor={target_dir})",
        "components": "Conn+Image+Text+Fusion+OOD+Rules+Retrieval",
        "n_runs": len(warm_lat_ms),
        "p50_ms": p50_ms,
        "p95_ms": p95_ms,
        "mean_ms": round(statistics.mean(warm_lat_ms), 2),
        "verdict": target_warm_verdicts[0].verdict if target_warm_verdicts else None,
        "reasons": list(target_warm_verdicts[0].reasons) if target_warm_verdicts else [],
    },
    "warm_batch1_conn_only_path": {
        "target": f"{synth_root}/* ({len(folders)} captures x 2 reps)",
        "components": "Conn+256d-OOD+Rules (policy=conn_only)",
        "n_runs": len(conn_lat_ms),
        "p50_ms": conn_p50_ms,
        "p95_ms": conn_p95_ms,
        "mean_ms": round(statistics.mean(conn_lat_ms), 2),
    },
    "raw_folder_throughput": {
        "n_folders": len(folders),
        "n_conns": total_conns,
        "n_verdicts": len(folder_verdicts),
        "elapsed_s": raw_folder_elapsed_s,
        "conn_per_s": raw_folder_conn_per_s,
        "verdict_counts": verdict_counts,
    },
    "peak_rss_mb": true_peak_rss_mb,
    "peak_rss_source": rss_source,
    "validated_cold_verdicts": len(cold_verdicts),
}
out = Path(os.environ["BENCH_FILE"])
out.write_text(json.dumps(bench, indent=2) + "\n", encoding="utf-8", newline="\n")
sys.stdout.write(json.dumps(bench, indent=2) + "\n")
PYEOF

printf '\nDone. Outputs written to %s and %s\n' "${LOG_FILE}" "${BENCH_FILE}" | tee -a "${LOG_TMP}"
mv -f "${BENCH_TMP}" "${BENCH_FILE}"
mv -f "${LOG_TMP}" "${LOG_FILE}"
rm -f "${OUT_DIR}/run.failed.log"
RUN_COMPLETED=1
