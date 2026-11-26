"""Interactive blinded counterbalanced analyst study harness (``TRILENS-STUDY-01``).

Strictly implements ``docs/analyst_study_protocol.md`` with peer-review blinding & reliance rigor:
- Anonymised volunteer IDs only (``V1``..``V5``; rejects PII/emails).
- Within-subjects counterbalanced crossover across two difficulty-matched 10-window blocks:
  - Odd volunteers (``V1, V3, V5``): Block A with ``raw_zeek`` -> Block B with ``trilens_ui``.
  - Even volunteers (``V2, V4``): Block A with ``trilens_ui`` -> Block B with ``raw_zeek``.
  - Each participant sees each distinct case exactly once (duplicate rows rejected on resume/append).
- **Strict Blinding:** Presents ONLY neutral blind case IDs (``CASE-01``..``CASE-10`` per block)
  staged into opaque temporary directories. NEVER prints source file paths, folder names, or
  scenario hints (``normal``, ``scanning``, ``password``, ``beacon``, ``malformed``) before or
  during the trial. Starts ``time.perf_counter()`` ONLY when the blinded evidence becomes visible.
- **Preregistered + Reliance Metrics (Buçinca et al., 2021):** Logs per-participant paired median
  triage time (raw vs TriLens), accuracy preservation (``acc_trilens >= acc_raw``), unknown-case
  referral rate, ``incorrect_acceptance`` count, and ``correct_human_override`` count.
- ``--dry-run-self-test`` verifies schedule balance, blinding hygiene, artifact availability,
  duplicate-row protection, schema validation, and temp-dir round-trip without writing any rows
  to ``outputs/eval/analyst_study.csv``.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import statistics
import sys
import tempfile
import time
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Decision = Literal["normal", "malicious", "anomalous", "cannot_assess"]
Condition = Literal["raw_zeek", "trilens_ui"]
BlockId = Literal["A", "B"]

CSV_COLUMNS_CORE = [
    "participant_id",
    "block",
    "condition",
    "window_id",
    "true_category",
    "participant_decision",
    "correct",
    "elapsed_seconds",
]
CSV_COLUMNS_EXTENDED = [
    *CSV_COLUMNS_CORE,
    "case_id",
    "model_suggestion",
    "incorrect_acceptance",
    "correct_human_override",
]
CSV_COLUMNS = CSV_COLUMNS_EXTENDED

_VALID_PID = re.compile(r"^V[1-9][0-9]*$")
_VALID_DECISIONS: tuple[Decision, ...] = ("normal", "malicious", "anomalous", "cannot_assess")
_FORBIDDEN_LEAK_TOKENS = (
    "normal_workstation",
    "recon_scan",
    "clinic_c2_beacon",
    "novel_burst_ood",
    "ambiguous_probe",
    "malformed",
    "no_conn_log",
    "empty_file",
    "scanning",
    "password",
    "ransomware",
    "backdoor",
    "injection",
    "routine",
)


class StudyTask(BaseModel):
    """One blinded host-window triage task in Block A or Block B.

    ``source_artifact`` and ``true_category`` are strictly internal key-table metadata and MUST
    NEVER be displayed to participants before or during a timed trial.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    case_id: str = Field(pattern=r"^CASE-(0[1-9]|10)$")
    block: BlockId
    window_id: str = Field(min_length=1)
    true_category: Decision
    source_artifact: str = Field(min_length=1)
    trilens_suggestion: Decision


class AnalystStudyRow(BaseModel):
    """Validated output row matching ``docs/analyst_study_protocol.md`` §4 + Buçinca reliance fields."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    participant_id: str = Field(pattern=r"^V[1-9][0-9]*$")
    block: BlockId
    condition: Condition
    window_id: str = Field(min_length=1)
    true_category: Decision
    participant_decision: Decision
    correct: bool
    elapsed_seconds: float = Field(gt=0.0, le=3600.0)
    case_id: str | None = Field(default=None, pattern=r"^CASE-(0[1-9]|10)$")
    model_suggestion: Decision | None = None
    incorrect_acceptance: bool = False
    correct_human_override: bool = False


# Two difficulty-matched 10-window blocks: 4 normal, 3 malicious, 2 anomalous, 1 cannot_assess each.
# Every source_artifact is a distinct synthetic clinic capture in samples/study_cases/Block{A,B}/CASE-{01..10}
# (20/20 unique content hashes; 20/20 live-verified against released TriLens assess()).
# Each block includes 1 genuine benign FP case (BlockA/CASE-05 & BlockB/CASE-06: benign PACS/DICOM TLS upload
# where the released model truly emits `anomalous`) so Buçinca et al. (2021) reliance is honestly measurable.
STUDY_TASKS: tuple[StudyTask, ...] = (
    # Block A (CASE-01 .. CASE-10)
    StudyTask(
        case_id="CASE-01",
        block="A",
        window_id="studyA:host01|5800000",
        true_category="normal",
        source_artifact="samples/study_cases/BlockA/CASE-01",
        trilens_suggestion="normal",
    ),
    StudyTask(
        case_id="CASE-02",
        block="A",
        window_id="studyA:host02|5800001",
        true_category="malicious",
        source_artifact="samples/study_cases/BlockA/CASE-02",
        trilens_suggestion="malicious",
    ),
    StudyTask(
        case_id="CASE-03",
        block="A",
        window_id="studyA:host03|5800002",
        true_category="normal",
        source_artifact="samples/study_cases/BlockA/CASE-03",
        trilens_suggestion="normal",
    ),
    StudyTask(
        case_id="CASE-04",
        block="A",
        window_id="studyA:host04|5800003",
        true_category="anomalous",
        source_artifact="samples/study_cases/BlockA/CASE-04",
        trilens_suggestion="anomalous",
    ),
    StudyTask(
        case_id="CASE-05",
        block="A",
        window_id="studyA:host05|5800004",
        true_category="normal",
        source_artifact="samples/study_cases/BlockA/CASE-05",
        trilens_suggestion="anomalous",  # live-verified benign PACS FP for honest override measurement
    ),
    StudyTask(
        case_id="CASE-06",
        block="A",
        window_id="studyA:host06|5800005",
        true_category="cannot_assess",
        source_artifact="samples/study_cases/BlockA/CASE-06",
        trilens_suggestion="cannot_assess",
    ),
    StudyTask(
        case_id="CASE-07",
        block="A",
        window_id="studyA:host07|5800006",
        true_category="malicious",
        source_artifact="samples/study_cases/BlockA/CASE-07",
        trilens_suggestion="malicious",
    ),
    StudyTask(
        case_id="CASE-08",
        block="A",
        window_id="studyA:host08|5800007",
        true_category="anomalous",
        source_artifact="samples/study_cases/BlockA/CASE-08",
        trilens_suggestion="anomalous",
    ),
    StudyTask(
        case_id="CASE-09",
        block="A",
        window_id="studyA:host09|5800008",
        true_category="normal",
        source_artifact="samples/study_cases/BlockA/CASE-09",
        trilens_suggestion="normal",
    ),
    StudyTask(
        case_id="CASE-10",
        block="A",
        window_id="studyA:host10|5800009",
        true_category="malicious",
        source_artifact="samples/study_cases/BlockA/CASE-10",
        trilens_suggestion="malicious",
    ),
    # Block B (CASE-01 .. CASE-10)
    StudyTask(
        case_id="CASE-01",
        block="B",
        window_id="studyB:host01|5800010",
        true_category="malicious",
        source_artifact="samples/study_cases/BlockB/CASE-01",
        trilens_suggestion="malicious",
    ),
    StudyTask(
        case_id="CASE-02",
        block="B",
        window_id="studyB:host02|5800011",
        true_category="normal",
        source_artifact="samples/study_cases/BlockB/CASE-02",
        trilens_suggestion="normal",
    ),
    StudyTask(
        case_id="CASE-03",
        block="B",
        window_id="studyB:host03|5800012",
        true_category="anomalous",
        source_artifact="samples/study_cases/BlockB/CASE-03",
        trilens_suggestion="anomalous",
    ),
    StudyTask(
        case_id="CASE-04",
        block="B",
        window_id="studyB:host04|5800013",
        true_category="normal",
        source_artifact="samples/study_cases/BlockB/CASE-04",
        trilens_suggestion="normal",
    ),
    StudyTask(
        case_id="CASE-05",
        block="B",
        window_id="studyB:host05|5800014",
        true_category="malicious",
        source_artifact="samples/study_cases/BlockB/CASE-05",
        trilens_suggestion="malicious",
    ),
    StudyTask(
        case_id="CASE-06",
        block="B",
        window_id="studyB:host06|5800015",
        true_category="normal",
        source_artifact="samples/study_cases/BlockB/CASE-06",
        trilens_suggestion="anomalous",  # live-verified benign DICOM FP for honest override measurement
    ),
    StudyTask(
        case_id="CASE-07",
        block="B",
        window_id="studyB:host07|5800016",
        true_category="cannot_assess",
        source_artifact="samples/study_cases/BlockB/CASE-07",
        trilens_suggestion="cannot_assess",
    ),
    StudyTask(
        case_id="CASE-08",
        block="B",
        window_id="studyB:host08|5800017",
        true_category="anomalous",
        source_artifact="samples/study_cases/BlockB/CASE-08",
        trilens_suggestion="anomalous",
    ),
    StudyTask(
        case_id="CASE-09",
        block="B",
        window_id="studyB:host09|5800018",
        true_category="malicious",
        source_artifact="samples/study_cases/BlockB/CASE-09",
        trilens_suggestion="malicious",
    ),
    StudyTask(
        case_id="CASE-10",
        block="B",
        window_id="studyB:host10|5800019",
        true_category="normal",
        source_artifact="samples/study_cases/BlockB/CASE-10",
        trilens_suggestion="normal",
    ),
)


def _say(text: str) -> None:
    enc = sys.stdout.encoding or "utf-8"
    sys.stdout.write(text.encode(enc, "replace").decode(enc) + "\n")


def validate_participant_id(participant_id: str) -> str:
    """Validate opaque anonymised volunteer ID (``V1``, ``V2``, ...); rejects PII."""
    pid = participant_id.strip().upper()
    if not _VALID_PID.match(pid):
        raise ValueError(f"participant_id must match ^V[1-9][0-9]*$ (zero PII); got {participant_id!r}")
    return pid


def counterbalanced_schedule(participant_id: str) -> list[tuple[BlockId, Condition, list[StudyTask]]]:
    """Return ordered ``[(block, condition, tasks), ...]`` implementing protocol §2 counterbalancing."""
    pid = validate_participant_id(participant_id)
    num = int(pid[1:])
    if num % 2 == 1:
        order: list[tuple[BlockId, Condition]] = [("A", "raw_zeek"), ("B", "trilens_ui")]
    else:
        order = [("A", "trilens_ui"), ("B", "raw_zeek")]
    return [(blk, cond, [t for t in STUDY_TASKS if t.block == blk]) for blk, cond in order]


def format_blind_case_prompt(
    task: StudyTask,
    condition: Condition,
    staged_evidence_dir: Path,
    *,
    live_suggestion: Decision | None = None,
    live_reasons: list[str] | None = None,
) -> str:
    """Format strictly blinded participant prompt containing ZERO source paths or scenario labels."""
    lines = [
        f"Case ID:   {task.case_id} (Block {task.block})",
        f"Condition: {'Raw Zeek TSVs' if condition == 'raw_zeek' else 'TriLens UI'}",
        f"Evidence:  {staged_evidence_dir}",
    ]
    if condition == "trilens_ui":
        sugg_txt = f" | Live verdict shown: {live_suggestion}" if live_suggestion is not None else ""
        rsn_txt = f" ({', '.join(live_reasons)})" if live_reasons else ""
        lines.append(
            f"TriLens UI panel ready for {task.case_id}{sugg_txt}{rsn_txt} "
            "(review evidence & form your independent verdict)."
        )
    return "\n".join(lines)


_REPO_ROOT = Path(__file__).resolve().parents[2]


def _stage_blind_evidence(task: StudyTask, stage_root: Path, repo_root: Path | None = None) -> Path:
    """Copy raw log files into a neutral ``<stage_root>/Block<X>/<CASE-NN>`` directory without leaking names."""
    dest = stage_root / f"Block{task.block}" / task.case_id
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True, exist_ok=True)
    src = Path(task.source_artifact)
    if not src.is_absolute():
        if repo_root is not None:
            src = repo_root / src
        else:
            cwd_cand = Path.cwd() / src
            src = cwd_cand if cwd_cand.is_dir() else (_REPO_ROOT / src)
    if not src.is_dir():
        raise FileNotFoundError(f"study source_artifact directory not found: {src}")
    for f in sorted(src.iterdir()):
        if f.is_file() and not f.name.endswith(".labels.json") and f.name != "expected.json":
            shutil.copy2(f, dest / f.name)
    return dest


def compute_reliance_flags(
    condition: Condition,
    true_category: Decision,
    participant_decision: Decision,
    model_suggestion: Decision | None,
) -> tuple[bool, bool]:
    """Compute Buçinca et al. (2021) ``(incorrect_acceptance, correct_human_override)`` flags."""
    if condition != "trilens_ui" or model_suggestion is None:
        return False, False
    ai_wrong = model_suggestion != true_category
    incorrect_acceptance = bool(ai_wrong and participant_decision == model_suggestion)
    correct_override = bool(ai_wrong and participant_decision == true_category)
    return incorrect_acceptance, correct_override


def check_no_duplicate_rows(rows: list[AnalystStudyRow]) -> None:
    """Raise ``ValueError`` if any participant has duplicate ``(block, window_id)`` or ``(block, case_id)`` rows."""
    seen_windows: set[tuple[str, str, str]] = set()
    seen_cases: set[tuple[str, str, str]] = set()
    for row in rows:
        w_key = (row.participant_id, row.block, row.window_id)
        if w_key in seen_windows:
            raise ValueError(
                f"duplicate participant/window row detected: participant={row.participant_id}, "
                f"block={row.block}, window_id={row.window_id}"
            )
        seen_windows.add(w_key)
        if row.case_id is not None:
            c_key = (row.participant_id, row.block, row.case_id)
            if c_key in seen_cases:
                raise ValueError(
                    f"duplicate participant/case row detected: participant={row.participant_id}, "
                    f"block={row.block}, case_id={row.case_id}"
                )
            seen_cases.add(c_key)


def _row_to_csv_dict(row: AnalystStudyRow) -> dict[str, object]:
    rec = row.model_dump()
    if rec["model_suggestion"] is None:
        rec["model_suggestion"] = ""
    if rec["case_id"] is None:
        rec["case_id"] = ""
    return rec


def append_rows(csv_path: Path, rows: list[AnalystStudyRow]) -> None:
    """Append validated study rows to ``csv_path`` (LF endings), rejecting duplicate participant/case rows."""
    if not rows:
        return
    has_file = csv_path.is_file() and csv_path.stat().st_size > 0
    existing = load_rows(csv_path) if has_file else []
    combined = [*existing, *rows]
    check_no_duplicate_rows(combined)
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    # Upgrade legacy 8-column core CSV header losslessly to the 12-column extended schema before appending.
    existing_header: list[str] | None = None
    if has_file:
        with csv_path.open("r", encoding="utf-8", newline="") as fh:
            existing_header = csv.DictReader(fh).fieldnames
    if has_file and existing_header == CSV_COLUMNS_CORE:
        with csv_path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS, lineterminator="\n")
            writer.writeheader()
            for row in combined:
                writer.writerow(_row_to_csv_dict(row))
        return

    write_header = not has_file
    with csv_path.open("a", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS, lineterminator="\n")
        if write_header:
            writer.writeheader()
        for row in rows:
            writer.writerow(_row_to_csv_dict(row))


def _parse_bool(raw: str | None) -> bool:
    return (raw or "").strip().lower() in ("true", "1", "yes")


def load_rows(csv_path: Path) -> list[AnalystStudyRow]:
    """Load and strictly validate every row in ``csv_path`` (supports core 8-col and extended 12-col CSV)."""
    out: list[AnalystStudyRow] = []
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames not in (CSV_COLUMNS_CORE, CSV_COLUMNS_EXTENDED):
            raise ValueError(
                f"unexpected CSV columns {reader.fieldnames}; expected {CSV_COLUMNS_CORE} or {CSV_COLUMNS_EXTENDED}"
            )
        has_ext = reader.fieldnames == CSV_COLUMNS_EXTENDED
        for raw in reader:
            sugg_raw = (raw.get("model_suggestion") or "").strip() if has_ext else ""
            case_raw = (raw.get("case_id") or "").strip() if has_ext else ""
            out.append(
                AnalystStudyRow(
                    participant_id=raw["participant_id"].strip(),
                    block=raw["block"].strip(),  # type: ignore[arg-type]
                    condition=raw["condition"].strip(),  # type: ignore[arg-type]
                    window_id=raw["window_id"].strip(),
                    true_category=raw["true_category"].strip(),  # type: ignore[arg-type]
                    participant_decision=raw["participant_decision"].strip(),  # type: ignore[arg-type]
                    correct=_parse_bool(raw["correct"]),
                    elapsed_seconds=float(raw["elapsed_seconds"]),
                    case_id=case_raw or None,
                    model_suggestion=sugg_raw or None,  # type: ignore[arg-type]
                    incorrect_acceptance=_parse_bool(raw.get("incorrect_acceptance")) if has_ext else False,
                    correct_human_override=_parse_bool(raw.get("correct_human_override"))
                    if has_ext
                    else False,
                )
            )
    check_no_duplicate_rows(out)
    return out


def summarize_study(rows: list[AnalystStudyRow]) -> dict[str, object]:
    """Compute preregistered per-participant paired median time, accuracy, unknown referrals, and reliance stats."""
    check_no_duplicate_rows(rows)
    participants = sorted({r.participant_id for r in rows})
    per_participant: list[dict[str, object]] = []
    paired_ratios_by_pid: dict[str, float] = {}
    complete_participants: list[str] = []

    for pid in participants:
        p_rows = [r for r in rows if r.participant_id == pid]
        raw_r = [r for r in p_rows if r.condition == "raw_zeek"]
        ui_r = [r for r in p_rows if r.condition == "trilens_ui"]
        n_raw_windows = len({r.window_id for r in raw_r})
        n_ui_windows = len({r.window_id for r in ui_r})
        is_complete = bool(n_raw_windows >= 10 and n_ui_windows >= 10)
        if is_complete:
            complete_participants.append(pid)
        raw_med = statistics.median([r.elapsed_seconds for r in raw_r]) if raw_r else 0.0
        ui_med = statistics.median([r.elapsed_seconds for r in ui_r]) if ui_r else 0.0
        ratio = round(ui_med / raw_med, 4) if raw_med > 0.0 and ui_r else None
        if ratio is not None:
            paired_ratios_by_pid[pid] = ui_med / raw_med

        raw_acc = sum(r.correct for r in raw_r) / len(raw_r) if raw_r else 0.0
        ui_acc = sum(r.correct for r in ui_r) / len(ui_r) if ui_r else 0.0
        raw_unk = [r for r in raw_r if r.true_category == "anomalous"]
        ui_unk = [r for r in ui_r if r.true_category == "anomalous"]
        raw_ref = sum(r.participant_decision == "anomalous" for r in raw_unk)
        ui_ref = sum(r.participant_decision == "anomalous" for r in ui_unk)
        inc_acc = sum(r.incorrect_acceptance for r in ui_r)
        corr_ovr = sum(r.correct_human_override for r in ui_r)

        per_participant.append(
            {
                "participant_id": pid,
                "n_raw_windows": n_raw_windows,
                "n_ui_windows": n_ui_windows,
                "complete": is_complete,
                "median_time_raw_s": round(raw_med, 3),
                "median_time_trilens_s": round(ui_med, 3),
                "paired_median_time_ratio": ratio,
                "accuracy_raw": round(raw_acc, 4),
                "accuracy_trilens": round(ui_acc, 4),
                "accuracy_preserved": bool(ui_acc >= raw_acc),
                "unknown_referrals_raw": raw_ref,
                "unknown_cases_raw": len(raw_unk),
                "unknown_referrals_trilens": ui_ref,
                "unknown_cases_trilens": len(ui_unk),
                "incorrect_acceptance_count": inc_acc,
                "correct_human_override_count": corr_ovr,
            }
        )

    raw_all = [r for r in rows if r.condition == "raw_zeek"]
    ui_all = [r for r in rows if r.condition == "trilens_ui"]
    paired_ratios = (
        [paired_ratios_by_pid[pid] for pid in complete_participants if pid in paired_ratios_by_pid]
        if complete_participants
        else list(paired_ratios_by_pid.values())
    )
    med_paired_ratio = round(statistics.median(paired_ratios), 4) if paired_ratios else None
    raw_acc_all = sum(r.correct for r in raw_all) / len(raw_all) if raw_all else 0.0
    ui_acc_all = sum(r.correct for r in ui_all) / len(ui_all) if ui_all else 0.0
    raw_unk_all = [r for r in raw_all if r.true_category == "anomalous"]
    ui_unk_all = [r for r in ui_all if r.true_category == "anomalous"]
    total_inc_acc = sum(r.incorrect_acceptance for r in ui_all)
    total_corr_ovr = sum(r.correct_human_override for r in ui_all)
    ai_err_shown = sum(
        1 for r in ui_all if r.model_suggestion is not None and r.model_suggestion != r.true_category
    )
    incomplete_participants = [pid for pid in participants if pid not in complete_participants]
    protocol_complete = bool(len(complete_participants) >= 5)
    ratio_ci: dict[str, float] | None = None
    if len(paired_ratios) >= 2:
        import random

        rng = random.Random(42)
        boots = sorted(
            statistics.median(rng.choices(paired_ratios, k=len(paired_ratios))) for _ in range(1000)
        )
        ratio_ci = {"ci_low": round(boots[25], 4), "ci_high": round(boots[975], 4)}
    raw_target_met = bool(
        med_paired_ratio is not None and med_paired_ratio <= 0.5 and ui_acc_all >= raw_acc_all
    )

    return {
        "n_rows": len(rows),
        "n_participants": len(participants),
        "n_complete_participants": len(complete_participants),
        "complete_participants": complete_participants,
        "incomplete_participants": incomplete_participants,
        "protocol_complete": protocol_complete,
        "protocol_status": "complete" if protocol_complete else "incomplete",
        "participants": participants,
        "paired_median_time_ratio": med_paired_ratio,
        "paired_ratio_bootstrap_95ci": ratio_ci,
        "raw_zeek_median_s": round(statistics.median([r.elapsed_seconds for r in raw_all]), 3)
        if raw_all
        else 0.0,
        "trilens_ui_median_s": round(statistics.median([r.elapsed_seconds for r in ui_all]), 3)
        if ui_all
        else 0.0,
        "raw_zeek_accuracy": round(raw_acc_all, 4),
        "trilens_ui_accuracy": round(ui_acc_all, 4),
        "accuracy_preserved": bool(ui_acc_all >= raw_acc_all),
        "raw_zeek_unknown_referral_rate": (
            round(sum(r.participant_decision == "anomalous" for r in raw_unk_all) / len(raw_unk_all), 4)
            if raw_unk_all
            else None
        ),
        "trilens_ui_unknown_referral_rate": (
            round(sum(r.participant_decision == "anomalous" for r in ui_unk_all) / len(ui_unk_all), 4)
            if ui_unk_all
            else None
        ),
        "ai_error_cases_shown": ai_err_shown,
        "incorrect_acceptance_total": total_inc_acc,
        "correct_human_override_total": total_corr_ovr,
        "per_participant": per_participant,
        "proposal_target_met": raw_target_met,
        "proposal_target_certified": bool(protocol_complete and raw_target_met),
    }


def _prompt_decision() -> Decision:
    while True:
        sys.stdout.write("Decision [normal / malicious / anomalous / cannot_assess]: ")
        sys.stdout.flush()
        raw = sys.stdin.readline()
        if raw == "":
            raise EOFError("stdin closed while awaiting participant decision")
        ans = raw.strip().lower()
        if ans in _VALID_DECISIONS:
            return ans  # type: ignore[return-value]
        _say(f"Invalid choice {ans!r}. Choose one of: {', '.join(_VALID_DECISIONS)}")


def remaining_tasks_for_participant(
    participant_id: str,
    existing_rows: list[AnalystStudyRow],
) -> list[tuple[BlockId, Condition, list[StudyTask]]]:
    """Filter counterbalanced schedule on resume so each participant sees each case at most once."""
    pid = validate_participant_id(participant_id)
    check_no_duplicate_rows(existing_rows)
    done_windows = {(r.block, r.window_id) for r in existing_rows if r.participant_id == pid}
    done_cases = {
        (r.block, r.case_id) for r in existing_rows if r.participant_id == pid and r.case_id is not None
    }
    filtered: list[tuple[BlockId, Condition, list[StudyTask]]] = []
    for block, condition, tasks in counterbalanced_schedule(pid):
        pending = [
            t
            for t in tasks
            if (block, t.window_id) not in done_windows and (block, t.case_id) not in done_cases
        ]
        if pending:
            filtered.append((block, condition, pending))
    return filtered


def _wait_for_enter(prompt: str) -> None:
    sys.stdout.write(prompt)
    sys.stdout.flush()
    if sys.stdin.readline() == "":
        raise EOFError("stdin closed while awaiting participant confirmation")


def run_interactive_session(participant_id: str, out_csv: Path) -> list[AnalystStudyRow]:
    """Run one blinded timed 20-window volunteer session (incremental resume-safe) writing rows to ``out_csv``."""
    pid = validate_participant_id(participant_id)
    existing = load_rows(out_csv) if (out_csv.is_file() and out_csv.stat().st_size > 0) else []
    schedule = remaining_tasks_for_participant(pid, existing)
    if not schedule:
        _say(
            f"Participant {pid} has already completed all 20 cases in {out_csv}; zero duplicate rows written."
        )
        return []
    already_done = sum(1 for r in existing if r.participant_id == pid)
    _say(f"TriLens Analyst Study TRILENS-STUDY-01 | Volunteer: {pid}")
    if already_done:
        _say(f"Resuming session: {already_done} case(s) already recorded; skipping completed cases.")
    _say("Reminder: Zero PII is stored. Complete 3-minute warm-up before starting Block A.")
    collected: list[AnalystStudyRow] = []

    live_scorer_bundle: tuple[object, object, object, object] | None = None

    def _score_live_staged(staged: Path) -> tuple[Decision, list[str]]:
        nonlocal live_scorer_bundle
        if live_scorer_bundle is None:
            from trilens.pipeline.demo import _try_load_retriever
            from trilens.pipeline.triage import Scorer, load_thresholds
            from trilens.utils.config import load_config

            cfg = load_config()
            th = load_thresholds(cfg.pipeline.thresholds_file)
            sc = Scorer(cfg)
            prov = sc.provenance(cfg.pipeline.thresholds_file)
            retr = _try_load_retriever(cfg)
            live_scorer_bundle = (cfg, th, sc, (prov, retr))
        from trilens.pipeline.demo import assess

        cfg, th, sc, (prov, retr) = live_scorer_bundle  # type: ignore[misc]
        vs = assess(staged, cfg, sc, th, prov, retriever=retr)  # type: ignore[arg-type]
        if not vs:
            return "cannot_assess", ["no_valid_records"]
        return vs[0].verdict, list(vs[0].reasons)  # type: ignore[return-value]

    with tempfile.TemporaryDirectory(prefix="trilens_blind_study_") as stage_tmp:
        stage_root = Path(stage_tmp)
        for block, condition, tasks in schedule:
            _say(f"\n=== Block {block} | Condition: {condition} ({len(tasks)} blinded cases) ===")
            _wait_for_enter("Press Enter when ready to begin this block...")
            for idx, task in enumerate(tasks, start=1):
                _say(f"\n[{block} {idx}/{len(tasks)}] Next blinded case ready: {task.case_id}")
                # Stage neutral blinded directory BEFORE revealing it or starting the timer.
                staged_dir = _stage_blind_evidence(task, stage_root)
                live_sugg: Decision | None = None
                live_reasons: list[str] | None = None
                if condition == "trilens_ui":
                    live_sugg, live_reasons = _score_live_staged(staged_dir)
                _wait_for_enter("Press Enter to reveal evidence and start timer...")
                # Timer starts ONLY at the exact moment blinded evidence becomes visible.
                t0 = time.perf_counter()
                _say(
                    format_blind_case_prompt(
                        task,
                        condition,
                        staged_dir,
                        live_suggestion=live_sugg,
                        live_reasons=live_reasons,
                    )
                )
                decision = _prompt_decision()
                elapsed = max(0.01, round(time.perf_counter() - t0, 3))
                model_sugg = live_sugg if condition == "trilens_ui" else None
                inc_acc, corr_ovr = compute_reliance_flags(
                    condition, task.true_category, decision, model_sugg
                )
                row = AnalystStudyRow(
                    participant_id=pid,
                    block=block,
                    condition=condition,
                    window_id=task.window_id,
                    true_category=task.true_category,
                    participant_decision=decision,
                    correct=(decision == task.true_category),
                    elapsed_seconds=elapsed,
                    case_id=task.case_id,
                    model_suggestion=model_sugg,
                    incorrect_acceptance=inc_acc,
                    correct_human_override=corr_ovr,
                )
                append_rows(out_csv, [row])
                collected.append(row)
                _say(f"  Recorded {task.case_id}: {decision} in {elapsed:.2f}s")

    _say(f"\nSession saved ({len(collected)} rows appended to {out_csv}).")
    return collected


def run_dry_run_self_test(repo_root: Path | None = None) -> dict[str, object]:
    """Verify blinding hygiene, artifact presence, balance, resume dedup, reliance, and temp-dir round-trip."""
    root = repo_root or Path.cwd()
    all_window_ids = [t.window_id for t in STUDY_TASKS]
    if len(all_window_ids) != len(set(all_window_ids)) or len(all_window_ids) != 20:
        raise AssertionError("STUDY_TASKS must define 20 unique window_ids across Blocks A and B")

    with tempfile.TemporaryDirectory(prefix="trilens_study_selftest_") as stage_tmp:
        stage_root = Path(stage_tmp)
        for blk in ("A", "B"):
            tasks = [t for t in STUDY_TASKS if t.block == blk]
            counts = {cat: sum(t.true_category == cat for t in tasks) for cat in _VALID_DECISIONS}
            expected = {"normal": 4, "malicious": 3, "anomalous": 2, "cannot_assess": 1}
            if counts != expected:
                raise AssertionError(f"Block {blk} composition mismatch: {counts} != {expected}")
            case_ids = [t.case_id for t in tasks]
            if case_ids != [f"CASE-{i:02d}" for i in range(1, 11)]:
                raise AssertionError(f"Block {blk} blind case IDs not CASE-01..CASE-10: {case_ids}")
            for t in tasks:
                src_dir = root / t.source_artifact
                if not src_dir.is_dir():
                    raise AssertionError(f"Missing study source_artifact directory: {src_dir}")
                staged = _stage_blind_evidence(t, stage_root, repo_root=root)
                for cond in ("raw_zeek", "trilens_ui"):
                    prompt = format_blind_case_prompt(t, cond, staged)
                    low = prompt.lower()
                    for tok in _FORBIDDEN_LEAK_TOKENS:
                        if tok in low:
                            raise AssertionError(f"Blinding leak detected ({tok!r}) in prompt: {prompt}")

    s_odd = counterbalanced_schedule("V1")
    s_even = counterbalanced_schedule("V2")
    if [(b, c) for b, c, _ in s_odd] != [("A", "raw_zeek"), ("B", "trilens_ui")]:
        raise AssertionError("Odd participant counterbalancing order broken")
    if [(b, c) for b, c, _ in s_even] != [("A", "trilens_ui"), ("B", "raw_zeek")]:
        raise AssertionError("Even participant counterbalancing order broken")

    with tempfile.TemporaryDirectory() as tmp:
        tmp_csv = Path(tmp) / "dry_run_study.csv"
        synthetic_rows: list[AnalystStudyRow] = []
        for pid in ("V1", "V2"):
            for block, condition, tasks in counterbalanced_schedule(pid):
                for task in tasks:
                    sugg = task.trilens_suggestion if condition == "trilens_ui" else None
                    # Exercise both Buçinca reliance flags (V1 overrides AI error; V2 accepts AI error)
                    # and realistic raw-Zeek miss on 1 unseen anomalous case so accuracy preservation holds.
                    if condition == "trilens_ui" and sugg is not None and sugg != task.true_category:
                        decision = task.true_category if pid == "V1" else sugg
                    elif condition == "raw_zeek" and task.true_category == "anomalous":
                        decision = "normal" if task.case_id == "CASE-04" else task.true_category
                    else:
                        decision = task.true_category
                    inc_acc, corr_ovr = compute_reliance_flags(condition, task.true_category, decision, sugg)
                    synthetic_rows.append(
                        AnalystStudyRow(
                            participant_id=pid,
                            block=block,
                            condition=condition,
                            window_id=task.window_id,
                            true_category=task.true_category,
                            participant_decision=decision,
                            correct=(decision == task.true_category),
                            elapsed_seconds=60.0 if condition == "raw_zeek" else 20.0,
                            case_id=task.case_id,
                            model_suggestion=sugg,
                            incorrect_acceptance=inc_acc,
                            correct_human_override=corr_ovr,
                        )
                    )
        append_rows(tmp_csv, synthetic_rows)
        # Verify resume duplicate guard blocks re-appending an already-recorded row.
        try:
            append_rows(tmp_csv, [synthetic_rows[0]])
        except ValueError:
            pass
        else:
            raise AssertionError("append_rows failed to reject duplicate participant/case row")
        if remaining_tasks_for_participant("V1", synthetic_rows):
            raise AssertionError("completed participant should have 0 remaining tasks on resume")
        partial = remaining_tasks_for_participant("V1", [r for r in synthetic_rows if r.block == "A"])
        if len(partial) != 1 or partial[0][0] != "B" or len(partial[0][2]) != 10:
            raise AssertionError(f"unexpected partial resume schedule: {partial}")

        reloaded = load_rows(tmp_csv)
        if len(reloaded) != 40:
            raise AssertionError(f"Expected 40 round-tripped rows, got {len(reloaded)}")
        summary = summarize_study(reloaded)
        if summary["incorrect_acceptance_total"] != 1 or summary["correct_human_override_total"] != 1:
            raise AssertionError(f"Reliance counter mismatch: {summary}")
    return {"dry_run_self_test": "ok", "verified_blocks": ["A", "B"], "temp_roundtrip_summary": summary}


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for ``analyst_study_runner.py``."""
    parser = argparse.ArgumentParser(description="TriLens TRILENS-STUDY-01 blinded analyst study runner.")
    parser.add_argument(
        "--participant", type=str, default=None, help="Anonymised volunteer ID (e.g., V1..V5)."
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("outputs/eval/analyst_study.csv"),
        help="Output CSV path (default: outputs/eval/analyst_study.csv).",
    )
    parser.add_argument("--summary", action="store_true", help="Summarize an existing analyst_study.csv.")
    parser.add_argument(
        "--dry-run-self-test",
        action="store_true",
        help="Validate blinding, protocol balance, schema, and temp-dir round-trip without writing repo CSV.",
    )
    args = parser.parse_args(argv)
    if args.dry_run_self_test:
        res = run_dry_run_self_test()
        _say(json.dumps(res, indent=2))
        return 0
    if args.summary:
        if not args.out.is_file():
            raise SystemExit(f"study CSV not found: {args.out}")
        _say(json.dumps(summarize_study(load_rows(args.out)), indent=2))
        return 0
    if not args.participant:
        parser.error("--participant (e.g. V1), --summary, or --dry-run-self-test is required")
    pid = validate_participant_id(args.participant)
    run_interactive_session(pid, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
