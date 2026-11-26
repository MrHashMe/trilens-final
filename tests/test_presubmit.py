"""Pre-submission checks for TriLens v1.4.3 (`just presubmit`); skipped by `just test` until final freeze."""

import glob
import json
import os
import re
import subprocess
import sys
import typing
from pathlib import Path

import pytest

from trilens.pipeline.verdict import Reason

REPORT = Path("docs/final_report.md")
TEMPLATE = Path("tools/report/final_report.template.md")
MIN_PROSE_WORDS = 1_800
MAX_PROSE_WORDS = 2_850

_HTML_COMMENT = re.compile(r"<!--.*?-->", flags=re.S)
_FENCED_BLOCK = re.compile(r"(?m)^```[^\n]*\n.*?^```\s*$", flags=re.S)
_TABLE_ROW = re.compile(r"(?m)^\|.*$")
_IMAGE_LINE = re.compile(r"(?m)^!\[[^\]]*\]\([^)]+\)\s*$")
_STRICT_CAPTION = re.compile(r"(?m)^\*(?:Figure|Table|Fig\.|Tab\.)\s+\d+.*$")
_BANNED_PROSE_IDS = re.compile(
    r"\b(?:CONT_IDX|BIN_IDX|sd_floor|tau_text_high|tau_m|lambda_ood|delta_traffic|delta_text|gamma_t1|"
    r"R00[1-9]|A00[1-9]|A11|A[0-9]|U[0-9]|P[1-3]|D-COST-V2|D-LABEL|D-CAL-PRIOR|LOFO|"
    r"ConnTransformer|TrafficImageCNN|DecoupledFusionModule|Tier1MLP|DeepKNN|"
    r"ood_knn|views_disagree|low_confidence|normal_above_theta|report_test|sealed_test)\b"
)

pytestmark = pytest.mark.skipif(os.environ.get("TRILENS_PRESUBMIT") != "1", reason="run via `just presubmit`")


def _text() -> str:
    return _HTML_COMMENT.sub("", REPORT.read_text(encoding="utf-8"))


def _extract_prose(markdown: str) -> str:
    s = _HTML_COMMENT.sub("", markdown)
    s = _FENCED_BLOCK.sub("", s)
    s = _TABLE_ROW.sub("", s)
    s = _IMAGE_LINE.sub("", s)
    s = _STRICT_CAPTION.sub("", s)
    return s


def count_prose_words(markdown: str) -> int:
    """Count prose-only words (strips tables, images, strict Figure/Table captions, code blocks, HTML comments)."""
    return len(re.findall(r"\w+", _extract_prose(markdown)))


def test_final_report_exists():
    assert REPORT.is_file(), f"missing {REPORT}"


def test_no_team_markers_or_placeholders_left():
    left = re.findall(r"TEAM TO WRITE|__[A-Z0-9_]+__|\[TO MEASURE\]", _text())
    assert not left, f"{len(left)} markers/placeholders left: {sorted(set(left))}"


def test_no_prompt_scaffolding_left():
    raw = REPORT.read_text(encoding="utf-8")
    left = [s for s in ("*Evidence:*", "*Answer:*", "<!--") if s in raw]
    assert not left, f"delete prompt scaffolding and HTML comments: {left}"


def test_report_prose_word_budget():
    words = count_prose_words(REPORT.read_text(encoding="utf-8"))
    assert MIN_PROSE_WORDS <= words <= MAX_PROSE_WORDS, (
        f"prose word count {words} outside [{MIN_PROSE_WORDS}, {MAX_PROSE_WORDS}] "
        "(strict rubric limit: <= 3,000 prose words excluding tables/figures/captions)"
    )


def test_report_prose_has_no_code_identifiers():
    prose = _extract_prose(REPORT.read_text(encoding="utf-8"))
    backticks = re.findall(r"`[^`]+`", prose)
    banned = _BANNED_PROSE_IDS.findall(prose)
    snake = [w for w in re.findall(r"\b[a-z]+_[a-z0-9_]+\b", prose) if w != "TON_IoT"]
    assert not backticks, f"backticked code spans found in body prose: {backticks[:5]}"
    assert not banned, f"internal code identifiers found in body prose: {sorted(set(banned))}"
    assert not snake, f"snake_case identifiers found in body prose: {sorted(set(snake))}"


def test_no_ai_self_scores_in_repo_docs():
    forbidden = ("93.25", "96.90", "93.80", "97.45")
    hits: list[str] = []
    for path in [Path("README.md"), *sorted(Path("docs").glob("*.md"))]:
        txt = path.read_text(encoding="utf-8")
        for tok in forbidden:
            if tok in txt:
                hits.append(f"{path.as_posix()}:{tok}")
    assert not hits, f"AI scorecard self-scores must never appear in repo docs: {hits}"


def test_report_keeps_metric_definitions():
    text = _text()
    missing = [s for s in ("benign false escalation", "cost", "ECE") if s.lower() not in text.lower()]
    assert not missing, f"report missing key metric definitions: {missing}"


def test_report_links_resolve():
    links = re.findall(r"!?\[[^\]]*\]\(([^)#]+)\)", _text())
    missing = [p for p in links if not p.startswith("http") and not (REPORT.parent / p).exists()]
    assert not missing, f"broken links: {missing}"


def test_report_paths_resolve():
    paths = re.findall(
        r"`((?:outputs|docs|configs|samples|src|checkpoints|experiments|data/reference)/[^`]*)`", _text()
    )
    missing = [p for p in paths if not glob.glob(p)]
    assert paths and not missing, f"backticked paths that do not exist: {missing}"


def test_reason_codes_in_report_are_valid():
    rows = [ln for ln in _text().splitlines() if ln.startswith("|") and "**" in ln]
    codes = {
        c
        for ln in rows
        for grp in re.findall(r"\*\*[a-z_]+\*\*[^(|]*\(([^)]*)\)", ln)
        for c in grp.split(", ")
        if re.fullmatch(r"[a-z][a-z0-9_]*", c)
    }
    unknown = codes - set(typing.get_args(Reason))
    assert not unknown, f"reason codes not in verdict.Reason: {sorted(unknown)}"


def test_summarize_analyst_study_preregistered_endpoint():
    sys.path.insert(0, str(Path("tools/report").resolve()))
    import fill as report_fill

    rows = [
        # Participant V1: median raw=100s, median ui=40s -> ratio=0.40; acc raw=0.50, ui=1.00; 1 correct override
        {
            "participant_id": "V1",
            "block": "A",
            "condition": "raw_zeek",
            "window_id": "w1",
            "true_category": "normal",
            "participant_decision": "normal",
            "correct": "true",
            "elapsed_seconds": "100",
        },
        {
            "participant_id": "V1",
            "block": "A",
            "condition": "raw_zeek",
            "window_id": "w2",
            "true_category": "anomalous",
            "participant_decision": "normal",
            "correct": "false",
            "elapsed_seconds": "100",
        },
        {
            "participant_id": "V1",
            "block": "B",
            "condition": "trilens_ui",
            "window_id": "w3",
            "true_category": "normal",
            "participant_decision": "normal",
            "correct": "true",
            "elapsed_seconds": "40",
            "model_suggestion": "normal",
            "incorrect_acceptance": "false",
            "correct_human_override": "false",
        },
        {
            "participant_id": "V1",
            "block": "B",
            "condition": "trilens_ui",
            "window_id": "w4",
            "true_category": "anomalous",
            "participant_decision": "anomalous",
            "correct": "true",
            "elapsed_seconds": "40",
            "model_suggestion": "normal",
            "incorrect_acceptance": "false",
            "correct_human_override": "true",
        },
        # Participant V2: median raw=80s, median ui=40s -> ratio=0.50; acc raw=1.00, ui=0.50; 1 incorrect acceptance
        {
            "participant_id": "V2",
            "block": "A",
            "condition": "raw_zeek",
            "window_id": "w5",
            "true_category": "normal",
            "participant_decision": "normal",
            "correct": "true",
            "elapsed_seconds": "80",
        },
        {
            "participant_id": "V2",
            "block": "A",
            "condition": "raw_zeek",
            "window_id": "w6",
            "true_category": "anomalous",
            "participant_decision": "anomalous",
            "correct": "true",
            "elapsed_seconds": "80",
        },
        {
            "participant_id": "V2",
            "block": "B",
            "condition": "trilens_ui",
            "window_id": "w7",
            "true_category": "normal",
            "participant_decision": "normal",
            "correct": "true",
            "elapsed_seconds": "40",
            "model_suggestion": "normal",
            "incorrect_acceptance": "false",
            "correct_human_override": "false",
        },
        {
            "participant_id": "V2",
            "block": "B",
            "condition": "trilens_ui",
            "window_id": "w8",
            "true_category": "anomalous",
            "participant_decision": "normal",
            "correct": "false",
            "elapsed_seconds": "40",
            "model_suggestion": "normal",
            "incorrect_acceptance": "true",
            "correct_human_override": "false",
        },
    ]
    summary = report_fill.summarize_analyst_study(rows)
    assert summary["n_participants"] == 2
    assert summary["paired_median_ratio"] == pytest.approx(0.45, abs=1e-3)
    assert summary["accuracy_preserved"] is True
    assert summary["participants_accuracy_preserved"] == 1
    assert summary["unknown_referrals_raw"] == "1/2"
    assert summary["unknown_referrals_ui"] == "1/2"
    assert summary["incorrect_acceptance_total"] == 1
    assert summary["correct_human_override_total"] == 1
    assert summary["proposal_target_met"] is True


def _filled_lines(report: str, tmp_path: Path) -> list[str]:
    m = re.search(r"\*\*Tests:\*\*\s*`?(\d+)`?\s*(?:tests\s+)?pass|(\d+)\s+tests\s+pass", report)
    n = (m.group(1) or m.group(2)) if m else "0"
    out = subprocess.run(
        [sys.executable, "tools/report/fill.py", "--final", "--tests", n, "--out", str(tmp_path)],
        capture_output=True,
        encoding="utf-8",
        check=True,
    ).stdout
    values, _ = json.JSONDecoder().raw_decode(out)
    tpl = re.sub(r"\A<!--.*?-->", "", TEMPLATE.read_text(encoding="utf-8"), flags=re.S)
    keep, team = [], False
    for line in tpl.splitlines():
        team = line.startswith("> **TEAM TO WRITE") or (team and line.startswith(">"))
        if not team and "__" in line:
            keep += re.sub(r"__([A-Z0-9_]+)__", lambda g: values[g.group(1)], line).splitlines()
    return [ln for ln in keep if ln.strip()]


def _normalize_hw_timing(line: str) -> str:
    """Mask hardware-dependent wall-clock CPU latency/throughput/RSS/OS tokens while keeping all ML metrics exact."""
    if re.match(r"^\|\s*(?:\*\*)?(?:Warm batch-1|`?E[1-6]_|ATT&CK retriever)", line):
        parts = line.split("|")
        if len(parts) >= 8:
            parts[3] = " <ms> "
            parts[4] = " <rss> "
            parts[-2] = " <tp> "
            return "|".join(parts)
    if line.startswith("| Full `just evaluate`"):
        parts = line.split("|")
        if len(parts) >= 5:
            parts[4] = " <rss> "
            return "|".join(parts)
    s = re.sub(
        r"\*\*[0-9.]+ ms (?:median|p50) / [0-9.]+ ms p95\*\*, (?:and )?batch-16 (?:hits )?\*\*[0-9.]+ ms p95\*\* \([0-9.]+k conn/s\)",
        "**<ms> p50 / <ms> p95**, batch-16 **<ms> p95** (<tp> conn/s)",
        line,
    )
    s = re.sub(
        r"Streaming uses \*\*[0-9.]+ GB\*\* RAM(?: \([0-9.]+ GB OS peak\))?(?:, versus| vs) \*\*[0-9.]+ GB\*\* for full eval(?:uation)?",
        "Streaming uses **<rss> GB** RAM (<rss> GB OS peak) vs **<rss> GB** for full eval",
        s,
    )
    s = re.sub(
        r"Medians \(ms\): rules [0-9.]+, gate [0-9.]+, conn [0-9.]+, image [0-9.]+, "
        r"cached text [0-9.]+ \([0-9.]+ p95 miss\), fusion [0-9.]+, distance [0-9.]+\.",
        "Medians (ms): <per-stage>.",
        s,
    )
    s = re.sub(r"Streaming [0-9.]+ GB; full eval [0-9.]+ GB", "Streaming <rss> GB; full eval <rss> GB", s)
    s = re.sub(
        r"\(streaming [0-9.]+ GB vs full eval [0-9.]+ GB\)", "(streaming <rss> GB vs full eval <rss> GB)", s
    )
    s = re.sub(r"vs full eval [0-9.]+ GB", "vs full eval <rss> GB", s)
    s = re.sub(
        r"(?:Timings come from|Measured on|All timings were measured on) [^;]+;",
        "Measured on <platform>;",
        s,
    )
    s = re.sub(r"\*\*Audit:\*\*\s*[0-9a-f]{7,40}\b", "**Audit:** <sha>", s)
    s = re.sub(
        r"(connection-only hits \*\*[0-9,]+\*\*) \([0-9.]+/[0-9.]+ ms\) (vs full \*\*[0-9,]+\*\*) \([0-9.]+/[0-9.]+ ms\)",
        r"\1 (<ms>/<ms> ms) \2 (<ms>/<ms> ms)",
        s,
    )
    s = re.sub(
        r"^(\|\s*Fair 0-val-lbl: [^|(]+)\([0-9.]+ ms\)(\s*\|.*)$",
        r"\1(<ms> ms)\2",
        s,
    )
    s = re.sub(
        r"no-skip neural [0-9.]+/[0-9.]+ ms; summed per-stage [0-9.]+/[0-9.]+ ms",
        "no-skip neural <ms>/<ms> ms; summed per-stage <ms>/<ms> ms",
        s,
    )
    s = re.sub(
        r"matched-window no-skip latencies `[0-9.]+/[0-9.]+ ms` full, `[0-9.]+/[0-9.]+ ms` Conn-only, `[0-9.]+/[0-9.]+ ms` Switch",
        "matched-window no-skip latencies `<ms>/<ms> ms` full, `<ms>/<ms> ms` Conn-only, `<ms>/<ms> ms` Switch",
        s,
    )
    return s


def test_normalize_hw_timing_absorbs_cross_hardware_drift_and_catches_ml_drift():
    """Hardware-dependent latency/RSS/platform/audit-SHA changes normalize cleanly; ML metric changes still fail."""
    hdr_win = "**Release:** v1.4.2 (frozen v1.2.0 weights; sealed receipt 86049f5) | **Audit:** 35704b9 | **Config:** 404bae16586b59c3 | **Tests:** 296 passing"
    hdr_mac = hdr_win.replace("35704b9", "deadbee")
    assert _normalize_hw_timing(hdr_win) == _normalize_hw_timing(hdr_mac)
    assert _normalize_hw_timing(hdr_win) != _normalize_hw_timing(
        hdr_win.replace("404bae16586b59c3", "0000000000000000")
    )

    prose_win = "logit averaging hits **0.972** F1, connection-only hits **915** (5.0/12.5 ms) vs full **983** (11.6/18.1 ms), and selective routing"
    prose_mac = "logit averaging hits **0.972** F1, connection-only hits **915** (6.9/16.8 ms) vs full **983** (15.7/26.4 ms), and selective routing"
    prose_ml_drift = prose_mac.replace("**915**", "**916**")
    assert _normalize_hw_timing(prose_win) == _normalize_hw_timing(prose_mac)
    assert _normalize_hw_timing(prose_win) != _normalize_hw_timing(prose_ml_drift)

    row_win = "| Fair 0-val-lbl: Conn-only + kNN (5.0 ms) | 0.956 | 18.5% | 1.98% | 915 | – |"
    row_mac = "| Fair 0-val-lbl: Conn-only + kNN (6.9 ms) | 0.956 | 18.5% | 1.98% | 915 | – |"
    row_ml_drift = "| Fair 0-val-lbl: Conn-only + kNN (6.9 ms) | 0.955 | 18.5% | 1.98% | 915 | – |"
    assert _normalize_hw_timing(row_win) == _normalize_hw_timing(row_mac)
    assert _normalize_hw_timing(row_win) != _normalize_hw_timing(row_ml_drift)


def test_report_numbers_match_outputs(tmp_path):
    if not TEMPLATE.is_file():
        pytest.skip("final_report.template.md not generated yet")
    have = {_normalize_hw_timing(ln) for ln in REPORT.read_text(encoding="utf-8").splitlines()}
    drift = [
        ln
        for ln in _filled_lines(REPORT.read_text(encoding="utf-8"), tmp_path)
        if _normalize_hw_timing(ln) not in have
    ]
    assert not drift, (
        f"{len(drift)} lines differ from a fresh fill.py run (hand-edited or stale): {drift[:3]}"
    )
