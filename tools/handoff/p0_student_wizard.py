"""TriLens P0 student handoff & submission-readiness preflight verifier (branch ``main``).

Audits real repository readiness without fabricating any human artefacts or advising history rewriting:
1. Distinct real student git authors (>= 3 non-generic authors; flags if only ``TriLens Team``).
2. Apple Silicon Mac clean run log (``outputs/mac_clean/run.log`` + optional ``bench.json``).
3. Human analyst study CSV (``outputs/eval/analyst_study.csv`` with >= 5 anonymised volunteers).
4. Cryptographic sealed receipt integrity via :func:`trilens.data.dataset.verify_sealed_receipt`
   and archived ``v1_0`` / ``v1_1`` sealed receipts (plus ``v1_2`` archive if present).
5. Zero ``-dirty`` git SHAs across committed JSON outputs.
6. Working-tree cleanliness and ``outputs/test_access.jsonl`` integrity.

Usage:
    uv run python tools/handoff/p0_student_wizard.py
    uv run python tools/handoff/p0_student_wizard.py --json --out outputs/handoff_preflight.json
    uv run python tools/handoff/p0_student_wizard.py --strict
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import importlib.util
import json
import math
import re
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from types import ModuleType
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from trilens.data.dataset import ReceiptMismatchError, SealedReceipt, verify_sealed_receipt
from trilens.utils.config import load_config

CheckStatus = Literal["pass", "fail", "pending_human"]

_GENERIC_AUTHORS = {
    "trilens team",
    "team",
    "unknown",
    "github-actions",
    "github-actions[bot]",
    "dependabot[bot]",
    "bot",
    "ci",
    "root",
    "user",
}
_VOLUNTEER_ID_RE = re.compile(r"^V[1-9][0-9]*$")
_EMAIL_RE = re.compile(r"@")
_EXPECTED_STUDY_COLS = [
    "participant_id",
    "block",
    "condition",
    "window_id",
    "true_category",
    "participant_decision",
    "correct",
    "elapsed_seconds",
]
_EXTENDED_STUDY_COLS = [
    *_EXPECTED_STUDY_COLS,
    "case_id",
    "model_suggestion",
    "incorrect_acceptance",
    "correct_human_override",
]


class StudyCsvRow(BaseModel):
    """Strict schema for one row in ``outputs/eval/analyst_study.csv`` (``TRILENS-STUDY-01``)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    participant_id: str = Field(pattern=r"^V[1-9][0-9]*$")
    block: Literal["A", "B"]
    condition: Literal["raw_zeek", "trilens_ui"]
    window_id: str = Field(min_length=1)
    true_category: Literal["normal", "malicious", "anomalous", "cannot_assess"]
    participant_decision: Literal["normal", "malicious", "anomalous", "cannot_assess"]
    correct: bool
    elapsed_seconds: float = Field(gt=0.0, le=3600.0)
    case_id: str | None = Field(default=None, pattern=r"^CASE-(0[1-9]|10)$")
    model_suggestion: Literal["normal", "malicious", "anomalous", "cannot_assess"] | None = None
    incorrect_acceptance: bool = False
    correct_human_override: bool = False


class CheckResult(BaseModel):
    """Single submission-readiness audit check result."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    check_id: str
    title: str
    status: CheckStatus
    summary: str
    details: dict[str, object] = Field(default_factory=dict)
    next_action: str = ""


class PreflightReport(BaseModel):
    """Full P0 submission-readiness checklist emitted by ``p0_student_wizard.py``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    utc: str
    repo_root: str
    branch: str
    head_sha: str
    ready_for_final_submission: bool
    passed: int
    pending_human: int
    failed: int
    checks: list[CheckResult]


def _say(text: str) -> None:
    enc = sys.stdout.encoding or "utf-8"
    sys.stdout.write(text.encode(enc, "replace").decode(enc) + "\n")


def _run_git(repo_root: Path, *args: str) -> tuple[int, str]:
    try:
        proc = subprocess.run(
            ["git", *args],
            cwd=repo_root,
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        out = proc.stdout.strip()
        if proc.returncode != 0 and not out:
            out = proc.stderr.strip()
        return proc.returncode, out
    except (OSError, subprocess.SubprocessError) as exc:
        return 1, str(exc)


def check_student_git_authors(repo_root: Path, min_authors: int = 3) -> CheckResult:
    """Verify at least ``min_authors`` distinct real student git authors exist in commit history."""
    rc, out = _run_git(repo_root, "log", "--format=%an|%ae")
    if rc != 0:
        return CheckResult(
            check_id="git_authors",
            title="Distinct Student Git Authors (>= 3)",
            status="fail",
            summary=f"git log failed: {out}",
            next_action="Run inside a valid git repository checkout.",
        )
    author_counts: dict[str, int] = {}
    real_authors: dict[str, int] = {}
    for line in out.splitlines():
        if not line.strip():
            continue
        name = line.split("|", 1)[0].strip()
        if not name:
            continue
        author_counts[name] = author_counts.get(name, 0) + 1
        if name.lower() not in _GENERIC_AUTHORS:
            real_authors[name] = real_authors.get(name, 0) + 1

    only_generic = len(author_counts) > 0 and len(real_authors) == 0
    if len(real_authors) >= min_authors:
        return CheckResult(
            check_id="git_authors",
            title="Distinct Student Git Authors (>= 3)",
            status="pass",
            summary=f"{len(real_authors)} distinct non-generic git authors verified.",
            details={"real_authors": real_authors, "all_authors": author_counts},
        )
    if only_generic:
        summary = (
            f"Only generic author(s) found ({sorted(author_counts)}); "
            f"need >= {min_authors} distinct real student git authors."
        )
    else:
        summary = (
            f"Found {len(real_authors)}/{min_authors} distinct student git authors "
            f"({sorted(real_authors)}; generic={sorted(set(author_counts) - set(real_authors))})."
        )
    return CheckResult(
        check_id="git_authors",
        title="Distinct Student Git Authors (>= 3)",
        status="pending_human",
        summary=summary,
        details={"real_authors": real_authors, "all_authors": author_counts, "only_generic": only_generic},
        next_action=(
            "Each team member should configure their real local git user.name/user.email and commit "
            "their genuine review/verification contributions going forward (do not rewrite history)."
        ),
    )


def check_mac_clean_run(repo_root: Path) -> CheckResult:
    """Validate ``outputs/mac_clean/run.log`` (and optional ``bench.json``) from a real Apple Silicon run."""
    log_path = repo_root / "outputs" / "mac_clean" / "run.log"
    bench_path = repo_root / "outputs" / "mac_clean" / "bench.json"
    if not log_path.is_file():
        return CheckResult(
            check_id="mac_clean_run",
            title="Apple Silicon Mac Clean-Clone Run",
            status="pending_human",
            summary="outputs/mac_clean/run.log is absent (physical darwin/arm64 run pending).",
            details={"run_log_exists": False, "bench_json_exists": bench_path.is_file()},
            next_action="Run `bash tools/handoff/mac_clean_run.sh` on a physical Apple Silicon Mac.",
        )

    text = log_path.read_text(encoding="utf-8", errors="replace")
    if not text.strip():
        return CheckResult(
            check_id="mac_clean_run",
            title="Apple Silicon Mac Clean-Clone Run",
            status="fail",
            summary="outputs/mac_clean/run.log exists but is empty.",
            details={"run_log_bytes": 0},
            next_action="Re-run `bash tools/handoff/mac_clean_run.sh` on Apple Silicon.",
        )

    low_text = text.lower()
    has_darwin = "darwin" in low_text
    has_arm64 = "arm64" in low_text or "aarch64" in low_text
    has_steps = all(marker in text for marker in ("just test", "just demo-cli", "just predict"))
    has_errors = bool(
        "[error] step failed" in low_text
        or "traceback (most recent call last)" in low_text
        or re.search(r"(?m)^\[ERROR\]", text)
        or re.search(r"(?m)^=+\s+\d+\s+failed\b", low_text)
    )
    bench_ok = True
    bench_info: dict[str, object] = {}
    if bench_path.is_file():
        try:
            bench = json.loads(bench_path.read_text(encoding="utf-8"))
            bench_info = {
                "platform": bench.get("platform"),
                "machine": bench.get("machine"),
                "peak_rss_mb": bench.get("peak_rss_mb"),
                "cold_start_s": bench.get("cold_start_s", bench.get("predict_elapsed_s")),
                "warm_batch1_full_path": bench.get("warm_batch1_full_path"),
                "raw_folder_throughput": bench.get("raw_folder_throughput"),
                "git_tag": bench.get("git_tag"),
            }
            rss = bench.get("peak_rss_mb")
            b_plat = str(bench.get("platform", ""))
            b_mach = str(bench.get("machine", "")).lower()
            if (
                b_plat != "Darwin"
                or b_mach not in ("arm64", "aarch64")
                or not isinstance(rss, int | float)
                or not math.isfinite(float(rss))
                or float(rss) <= 0.0
            ):
                bench_ok = False
        except (OSError, json.JSONDecodeError) as exc:
            bench_ok = False
            bench_info = {"error": str(exc)}

    if has_darwin and has_arm64 and has_steps and not has_errors and bench_ok:
        return CheckResult(
            check_id="mac_clean_run",
            title="Apple Silicon Mac Clean-Clone Run",
            status="pass",
            summary="Valid darwin/arm64 outputs/mac_clean/run.log verified.",
            details={"run_log_bytes": len(text.encode("utf-8")), "bench": bench_info},
        )
    missing: list[str] = []
    if not has_darwin:
        missing.append("Darwin marker")
    if not has_arm64:
        missing.append("arm64 marker")
    if not has_steps:
        missing.append("just test/demo-cli/predict markers")
    if has_errors:
        missing.append("zero error/failure markers in run.log")
    if not bench_ok:
        missing.append("valid bench.json RSS")
    return CheckResult(
        check_id="mac_clean_run",
        title="Apple Silicon Mac Clean-Clone Run",
        status="fail",
        summary=f"outputs/mac_clean/run.log failed validation: missing {', '.join(missing)}.",
        details={"missing": missing, "bench": bench_info},
        next_action="Execute `bash tools/handoff/mac_clean_run.sh` natively on an Apple Silicon Mac.",
    )


_STUDY_RUNNER_MOD: ModuleType | None = None


def _load_study_runner() -> ModuleType:
    """Load sibling ``analyst_study_runner.py`` cleanly without mutating ``sys.path``."""
    global _STUDY_RUNNER_MOD
    if _STUDY_RUNNER_MOD is not None:
        return _STUDY_RUNNER_MOD
    runner_path = Path(__file__).resolve().with_name("analyst_study_runner.py")
    spec = importlib.util.spec_from_file_location("_trilens_analyst_study_runner", runner_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"unable to load study runner module from {runner_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    _STUDY_RUNNER_MOD = mod
    return mod


def _parse_bool_cell(raw: str) -> bool:
    norm = raw.strip().lower()
    if norm in ("true", "1", "yes"):
        return True
    if norm in ("false", "0", "no"):
        return False
    raise ValueError(f"invalid boolean cell: {raw!r}")


def check_analyst_study(repo_root: Path, min_volunteers: int = 5) -> CheckResult:
    """Validate ``outputs/eval/analyst_study.csv`` schema, volunteer count, PII hygiene, duplicates, and stats."""
    csv_path = repo_root / "outputs" / "eval" / "analyst_study.csv"
    if not csv_path.is_file():
        return CheckResult(
            check_id="analyst_study",
            title="Human Analyst Study (>= 5 Volunteers)",
            status="pending_human",
            summary="outputs/eval/analyst_study.csv is absent (human volunteer sessions pending).",
            details={"exists": False, "min_volunteers": min_volunteers},
            next_action=(
                "Run `uv run python tools/handoff/analyst_study_runner.py --participant V1` "
                "(through V5) following docs/analyst_study_protocol.md."
            ),
        )

    rows: list[StudyCsvRow] = []
    seen_windows: set[tuple[str, str, str]] = set()
    seen_cases: set[tuple[str, str, str]] = set()
    try:
        with csv_path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            if reader.fieldnames not in (_EXPECTED_STUDY_COLS, _EXTENDED_STUDY_COLS):
                return CheckResult(
                    check_id="analyst_study",
                    title="Human Analyst Study (>= 5 Volunteers)",
                    status="fail",
                    summary=f"Invalid CSV header: got {reader.fieldnames}, expected {_EXPECTED_STUDY_COLS}.",
                    next_action="Regenerate rows via tools/handoff/analyst_study_runner.py.",
                )
            has_ext = reader.fieldnames == _EXTENDED_STUDY_COLS
            for idx, raw in enumerate(reader, start=2):
                pid = (raw.get("participant_id") or "").strip()
                if _EMAIL_RE.search(pid) or not _VOLUNTEER_ID_RE.match(pid):
                    return CheckResult(
                        check_id="analyst_study",
                        title="Human Analyst Study (>= 5 Volunteers)",
                        status="fail",
                        summary=f"Row {idx}: invalid or non-anonymised participant_id {pid!r} (use V1..V5).",
                        next_action="Replace participant IDs with opaque IDs V1..V5 (zero PII).",
                    )
                case_val = (raw.get("case_id") or "").strip() if has_ext else ""
                sugg_val = (raw.get("model_suggestion") or "").strip() if has_ext else ""
                row = StudyCsvRow(
                    participant_id=pid,
                    block=(raw.get("block") or "").strip(),  # type: ignore[arg-type]
                    condition=(raw.get("condition") or "").strip(),  # type: ignore[arg-type]
                    window_id=(raw.get("window_id") or "").strip(),
                    true_category=(raw.get("true_category") or "").strip(),  # type: ignore[arg-type]
                    participant_decision=(raw.get("participant_decision") or "").strip(),  # type: ignore[arg-type]
                    correct=_parse_bool_cell(raw.get("correct") or ""),
                    elapsed_seconds=float((raw.get("elapsed_seconds") or "").strip()),
                    case_id=case_val or None,
                    model_suggestion=sugg_val or None,  # type: ignore[arg-type]
                    incorrect_acceptance=(
                        _parse_bool_cell(raw.get("incorrect_acceptance") or "False") if has_ext else False
                    ),
                    correct_human_override=(
                        _parse_bool_cell(raw.get("correct_human_override") or "False") if has_ext else False
                    ),
                )
                w_key = (row.participant_id, row.block, row.window_id)
                if w_key in seen_windows:
                    return CheckResult(
                        check_id="analyst_study",
                        title="Human Analyst Study (>= 5 Volunteers)",
                        status="fail",
                        summary=f"Row {idx}: duplicate participant/window row {w_key}.",
                        next_action="Remove duplicate rows so each volunteer sees each case once.",
                    )
                seen_windows.add(w_key)
                if row.case_id is not None:
                    c_key = (row.participant_id, row.block, row.case_id)
                    if c_key in seen_cases:
                        return CheckResult(
                            check_id="analyst_study",
                            title="Human Analyst Study (>= 5 Volunteers)",
                            status="fail",
                            summary=f"Row {idx}: duplicate participant/case row {c_key}.",
                            next_action="Remove duplicate rows so each volunteer sees each case once.",
                        )
                    seen_cases.add(c_key)
                rows.append(row)
    except (OSError, ValueError, ValidationError) as exc:
        return CheckResult(
            check_id="analyst_study",
            title="Human Analyst Study (>= 5 Volunteers)",
            status="fail",
            summary=f"analyst_study.csv validation error: {exc}",
            next_action="Fix invalid rows or re-collect using tools/handoff/analyst_study_runner.py.",
        )

    runner = _load_study_runner()
    runner_rows = [runner.AnalystStudyRow(**r.model_dump()) for r in rows]
    study_summary = runner.summarize_study(runner_rows)
    complete_volunteers = list(study_summary["complete_participants"])
    paired_ratio = study_summary["paired_median_time_ratio"]
    protocol_complete = bool(
        study_summary["protocol_complete"]
        if min_volunteers == 5
        else len(complete_volunteers) >= min_volunteers
    )
    details: dict[str, object] = {
        "rows": study_summary["n_rows"],
        "volunteers_total": study_summary["n_participants"],
        "volunteers_complete_crossover": complete_volunteers,
        "n_complete_participants": study_summary["n_complete_participants"],
        "incomplete_participants": list(study_summary["incomplete_participants"]),
        "protocol_complete": protocol_complete,
        "protocol_status": "complete" if protocol_complete else "incomplete",
        "median_raw_zeek_s": study_summary["raw_zeek_median_s"],
        "median_trilens_ui_s": study_summary["trilens_ui_median_s"],
        "median_time_ratio": paired_ratio,
        "paired_median_time_ratio": paired_ratio,
        "paired_ratio_bootstrap_95ci": study_summary["paired_ratio_bootstrap_95ci"],
        "raw_zeek_accuracy": study_summary["raw_zeek_accuracy"],
        "trilens_ui_accuracy": study_summary["trilens_ui_accuracy"],
        "accuracy_preserved": study_summary["accuracy_preserved"],
        "proposal_target_met": study_summary["proposal_target_met"],
        "proposal_target_certified": bool(protocol_complete and study_summary["proposal_target_met"]),
    }
    if protocol_complete:
        return CheckResult(
            check_id="analyst_study",
            title="Human Analyst Study (>= 5 Volunteers)",
            status="pass",
            summary=(
                f"{len(complete_volunteers)} protocol-complete volunteers ({len(rows)} rows) validated; "
                f"paired median TriLens/Raw ratio={paired_ratio}."
            ),
            details=details,
        )
    return CheckResult(
        check_id="analyst_study",
        title="Human Analyst Study (>= 5 Volunteers)",
        status="pending_human",
        summary=(
            f"Found {len(complete_volunteers)}/{min_volunteers} protocol-complete volunteers "
            f"(>=10 raw_zeek + >=10 trilens_ui windows each; {len(rows)} rows across "
            f"{study_summary['n_participants']} volunteer(s))."
        ),
        details=details,
        next_action=(
            f"Collect remaining volunteer sessions until >= {min_volunteers} complete all 10 raw_zeek "
            "and 10 trilens_ui windows."
        ),
    )


def check_sealed_receipts(repo_root: Path) -> CheckResult:
    """Verify active ``sealed_receipt.json`` via :func:`verify_sealed_receipt` and archived receipts."""
    cfg_path = repo_root / "configs" / "default.toml"
    if not cfg_path.is_file():
        return CheckResult(
            check_id="sealed_receipt",
            title="Sealed Receipt & Historical Archives",
            status="fail",
            summary=f"Missing config file {cfg_path}.",
        )

    archived_status: dict[str, str] = {}
    for prefix in ("v1_0", "v1_1"):
        rp = repo_root / "outputs" / "eval" / f"{prefix}_sealed_receipt.json"
        if rp.is_file():
            try:
                rec = SealedReceipt.model_validate_json(rp.read_text(encoding="utf-8"))
                archived_status[prefix] = f"ok:{rec.config_hash}"
            except (OSError, ValidationError) as exc:
                archived_status[prefix] = f"invalid:{exc}"
        else:
            archived_status[prefix] = "missing"
    v12_rp = repo_root / "outputs" / "eval" / "v1_2_sealed_receipt.json"
    if v12_rp.is_file():
        try:
            rec12 = SealedReceipt.model_validate_json(v12_rp.read_text(encoding="utf-8"))
            archived_status["v1_2"] = f"ok:{rec12.config_hash}"
        except (OSError, ValidationError) as exc:
            archived_status["v1_2"] = f"invalid:{exc}"

    # Load and verify inside repo_root so canonical relative paths preserve sealed_receipt.json's config_hash.
    try:
        with contextlib.chdir(repo_root):
            cfg = load_config(cfg_path)
            verified, receipt = verify_sealed_receipt(cfg)
    except ReceiptMismatchError as exc:
        return CheckResult(
            check_id="sealed_receipt",
            title="Sealed Receipt & Historical Archives",
            status="fail",
            summary=f"verify_sealed_receipt() mismatch: {exc}",
            details={"archived_receipts": archived_status},
            next_action="Restore frozen configs/checkpoints/thresholds matching sealed_receipt.json.",
        )

    if not verified or receipt is None:
        return CheckResult(
            check_id="sealed_receipt",
            title="Sealed Receipt & Historical Archives",
            status="fail",
            summary="outputs/eval/sealed_receipt.json is missing.",
            details={"archived_receipts": archived_status},
            next_action="Ensure outputs/eval/sealed_receipt.json is committed and matches frozen artifacts.",
        )
    bad_archives = {k: v for k, v in archived_status.items() if not v.startswith("ok:")}
    if bad_archives:
        return CheckResult(
            check_id="sealed_receipt",
            title="Sealed Receipt & Historical Archives",
            status="fail",
            summary=f"Active receipt verified, but archived receipts have issues: {bad_archives}",
            details={"active_config_hash": receipt.config_hash, "archived_receipts": archived_status},
        )
    return CheckResult(
        check_id="sealed_receipt",
        title="Sealed Receipt & Historical Archives",
        status="pass",
        summary=(
            f"Active sealed_receipt.json verified (config_hash={receipt.config_hash}, "
            f"git_sha={receipt.git_sha}); archived receipts intact ({', '.join(sorted(archived_status))})."
        ),
        details={"active": receipt.model_dump(), "archived_receipts": archived_status},
    )


def _find_dirty_shas(obj: object, prefix: str = "") -> list[str]:
    hits: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            key_path = f"{prefix}.{k}" if prefix else str(k)
            if k == "git_sha" and isinstance(v, str) and v.endswith("-dirty"):
                hits.append(f"{key_path}={v}")
            else:
                hits.extend(_find_dirty_shas(v, key_path))
    elif isinstance(obj, list):
        for i, item in enumerate(obj):
            hits.extend(_find_dirty_shas(item, f"{prefix}[{i}]"))
    return hits


def check_zero_dirty_shas(repo_root: Path) -> CheckResult:
    """Scan committed JSON outputs under ``outputs/`` for any ``-dirty`` git_sha stamp."""
    outputs_dir = repo_root / "outputs"
    dirty_hits: dict[str, list[str]] = {}
    scanned = 0
    if outputs_dir.is_dir():
        for path in sorted(outputs_dir.rglob("*.json")):
            rel = path.relative_to(repo_root).as_posix()
            if (
                rel.startswith("outputs/predict/")
                or rel.startswith("outputs/mac_clean/")
                or rel.startswith("outputs/eval/v1_")
            ):
                continue
            scanned += 1
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                dirty_hits[rel] = [f"json_parse_error:{exc}"]
                continue
            hits = _find_dirty_shas(data)
            if hits:
                dirty_hits[rel] = hits

    if not dirty_hits:
        return CheckResult(
            check_id="zero_dirty_shas",
            title="Zero -dirty Git SHAs in Outputs",
            status="pass",
            summary=f"Scanned {scanned} JSON artefacts under outputs/; 0 '-dirty' SHAs found.",
            details={"scanned_json_files": scanned},
        )
    return CheckResult(
        check_id="zero_dirty_shas",
        title="Zero -dirty Git SHAs in Outputs",
        status="fail",
        summary=f"Found '-dirty' git_sha stamps in {len(dirty_hits)} JSON artefact(s).",
        details={"scanned_json_files": scanned, "dirty_files": dirty_hits},
        next_action="Commit all code/config changes first, then regenerate affected outputs on a clean tree.",
    )


def check_working_tree_and_access_log(repo_root: Path) -> CheckResult:
    """Verify clean git working tree and append-only ``outputs/test_access.jsonl`` syntax."""
    rc, porcelain = _run_git(repo_root, "status", "--porcelain")
    access_path = repo_root / "outputs" / "test_access.jsonl"
    access_lines = 0
    bad_access = False
    if access_path.is_file():
        for raw in access_path.read_text(encoding="utf-8").splitlines():
            if not raw.strip():
                continue
            try:
                json.loads(raw)
                access_lines += 1
            except json.JSONDecodeError:
                bad_access = True
                break
    else:
        bad_access = True

    if rc == 0 and porcelain == "" and not bad_access:
        return CheckResult(
            check_id="git_hygiene",
            title="Clean Git Tree & test_access.jsonl",
            status="pass",
            summary=f"Working tree is clean; outputs/test_access.jsonl has {access_lines} valid JSONL entries.",
            details={"test_access_lines": access_lines, "dirty_paths": []},
        )
    dirty_paths = [ln for ln in porcelain.splitlines() if ln.strip()] if rc == 0 else []
    issues: list[str] = []
    if rc != 0:
        issues.append(f"not a git repository ({porcelain or 'git status failed'})")
    elif dirty_paths:
        issues.append(f"{len(dirty_paths)} uncommitted path(s)")
    if bad_access:
        issues.append("outputs/test_access.jsonl missing or corrupt")
    return CheckResult(
        check_id="git_hygiene",
        title="Clean Git Tree & test_access.jsonl",
        status="fail",
        summary=f"Repository hygiene issue: {'; '.join(issues)}.",
        details={"test_access_lines": access_lines, "dirty_paths": dirty_paths[:20]},
        next_action="Commit or clean uncommitted changes and ensure outputs/test_access.jsonl is valid JSONL.",
    )


def run_preflight(repo_root: Path) -> PreflightReport:
    """Execute all P0 submission-readiness checks and return a structured :class:`PreflightReport`."""
    rc_br, branch = _run_git(repo_root, "branch", "--show-current")
    rc_hd, head_sha = _run_git(repo_root, "rev-parse", "--short=12", "HEAD")
    checks = [
        check_student_git_authors(repo_root),
        check_mac_clean_run(repo_root),
        check_analyst_study(repo_root),
        check_sealed_receipts(repo_root),
        check_zero_dirty_shas(repo_root),
        check_working_tree_and_access_log(repo_root),
    ]
    n_pass = sum(c.status == "pass" for c in checks)
    n_pending = sum(c.status == "pending_human" for c in checks)
    n_fail = sum(c.status == "fail" for c in checks)
    return PreflightReport(
        utc=datetime.now(UTC).isoformat(timespec="seconds"),
        repo_root=str(repo_root.resolve()),
        branch=(branch if rc_br == 0 and branch else "detached"),
        head_sha=(head_sha if rc_hd == 0 and head_sha else "unknown"),
        ready_for_final_submission=(n_fail == 0 and n_pending == 0),
        passed=n_pass,
        pending_human=n_pending,
        failed=n_fail,
        checks=checks,
    )


def format_terminal_report(report: PreflightReport) -> str:
    """Render a concise human-readable terminal checklist."""
    badge = {"pass": "[PASS]   ", "pending_human": "[PENDING]", "fail": "[FAIL]   "}
    lines = [
        f"TriLens P0 Submission-Readiness Preflight ({report.utc})",
        f"Repo: {report.repo_root} | Branch: {report.branch} | HEAD: {report.head_sha}",
        "-" * 78,
    ]
    for c in report.checks:
        lines.append(f"{badge[c.status]} {c.title}: {c.summary}")
        if c.next_action and c.status != "pass":
            lines.append(f"          -> Action: {c.next_action}")
    lines.append("-" * 78)
    status_line = "READY FOR SUBMISSION" if report.ready_for_final_submission else "ACTION REQUIRED"
    lines.append(
        f"Summary: {status_line} "
        f"(pass={report.passed}, pending_human={report.pending_human}, fail={report.failed})"
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for ``p0_student_wizard.py``."""
    parser = argparse.ArgumentParser(description="TriLens P0 submission-readiness preflight validator.")
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path.cwd(),
        help="Path to the TriLens repository root (default: current working directory).",
    )
    parser.add_argument("--json", action="store_true", help="Emit JSON report to stdout.")
    parser.add_argument("--out", type=Path, default=None, help="Optional path to write JSON report.")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit with code 1 if any check is failed or pending_human.",
    )
    args = parser.parse_args(argv)
    report = run_preflight(args.repo_root.resolve())
    payload = json.dumps(report.model_dump(), indent=2) + "\n"
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(payload, encoding="utf-8", newline="\n")
    if args.json:
        _say(payload.rstrip("\n"))
    else:
        _say(format_terminal_report(report))
    if args.strict and not report.ready_for_final_submission:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
