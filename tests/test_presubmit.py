"""Pre-submission checks for the team (`just presubmit`); skipped by `just test` because the report is still a draft."""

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

REPORT = Path("docs/intermediate_report.md")
TEMPLATE = Path("tools/report/intermediate_report.template.md")
MAX_WORDS = 1_600  # ponytail: page proxy; 1,594 words (TEAM blocks at budget) render to 3 pages with ~1 line spare.
# Render to check (docs/handoff.md section 0).

pytestmark = pytest.mark.skipif(os.environ.get("TRILENS_PRESUBMIT") != "1", reason="run via `just presubmit`")


def _text() -> str:
    return re.sub(r"<!--.*?-->", "", REPORT.read_text(encoding="utf-8"), flags=re.S)


def test_no_team_markers_or_placeholders_left():
    left = re.findall(r"TEAM TO WRITE|__[A-Z0-9_]+__", _text())
    assert not left, f"{len(left)} markers/placeholders left: {sorted(set(left))}"


def test_no_prompt_scaffolding_left():
    raw = REPORT.read_text(encoding="utf-8")
    left = [s for s in ("*Evidence:*", "*Answer:*", "<!--") if s in raw]
    assert not left, f"delete the prompt scaffolding and the header comment: {left}"


def test_report_length():
    words = len(re.findall(r"\w+", _text()))
    assert words <= MAX_WORDS, f"{words} words > {MAX_WORDS}: the report is probably longer than 3 pages"


def test_report_keeps_metric_definitions():
    text = _text()
    missing = [s for s in ("*Primary:*", "*Business:*", "benign false escalation", "cost per 1,000") if s not in text]
    assert not missing, f"the Metrics paragraph lost: {missing}"


def test_report_links_resolve():
    links = re.findall(r"!?\[[^\]]*\]\(([^)#]+)\)", _text())
    missing = [p for p in links if not p.startswith("http") and not (REPORT.parent / p).exists()]
    assert not missing, f"broken links: {missing}"


def test_report_paths_resolve():
    paths = re.findall(r"`((?:outputs|docs|configs|samples|src|checkpoints)/[^`]*)`", _text())
    missing = [p for p in paths if not glob.glob(p)]
    assert paths and not missing, f"backticked paths that do not exist: {missing}"


def test_test_case_reasons_are_verdict_reasons():
    rows = [ln for ln in _text().splitlines() if ln.startswith("|") and "**" in ln]
    codes = {c for ln in rows for grp in re.findall(r"\*\*[a-z_]+\*\*[^(|]*\(([^)]*)\)", ln)
             for c in grp.split(", ") if re.fullmatch(r"[a-z][a-z0-9_]*", c)}
    unknown = codes - set(typing.get_args(Reason))
    assert codes and not unknown, f"reason codes not in verdict.Reason: {sorted(unknown)}"


def _filled_lines(report: str, tmp_path: Path) -> list[str]:
    """Filled template lines that held a placeholder, outside the header comment and the TEAM TO WRITE blocks.

    Args:
        report: Report text; its "N tests pass" count is passed to fill.py.
        tmp_path: Directory for fill.py's `--out` copy.

    Returns:
        Each filled line, as fill.py would write it from the current `outputs/`.
    """
    n = re.search(r"(\d+) tests pass", report).group(1)
    out = subprocess.run([sys.executable, "tools/report/fill.py", "--tests", n, "--out", str(tmp_path)],
                         capture_output=True, encoding="utf-8", check=True).stdout
    values, _ = json.JSONDecoder().raw_decode(out)
    tpl = re.sub(r"\A<!--.*?-->", "", TEMPLATE.read_text(encoding="utf-8"), flags=re.S)
    keep, team = [], False
    for line in tpl.splitlines():
        team = line.startswith("> **TEAM TO WRITE") or (team and line.startswith(">"))
        if not team and "__" in line:
            keep += re.sub(r"__([A-Z0-9_]+)__", lambda g: values[g.group(1)], line).splitlines()
    return [ln for ln in keep if ln.strip()]


def _drift(report: str, tmp_path: Path) -> list[str]:
    have = set(report.splitlines())
    return [ln for ln in _filled_lines(report, tmp_path) if ln not in have]


def test_report_numbers_match_outputs(tmp_path):
    drift = _drift(REPORT.read_text(encoding="utf-8"), tmp_path)
    assert not drift, f"{len(drift)} lines differ from a fresh fill.py run (hand-edited or stale): {drift[:3]}"


def test_drift_check_ignores_team_prose_and_catches_edits(tmp_path):
    raw = REPORT.read_text(encoding="utf-8")
    final = re.sub(r"(?m)^> \*\*TEAM TO WRITE.*\n(?:>.*\n)*", "Our own analysis: 0.123, 45%.\n",
                   re.sub(r"\A<!--.*?-->\n", "", raw, flags=re.S))
    assert "TEAM TO WRITE" not in final and "<!--" not in final
    assert not _drift(final, tmp_path / "a")
    line = next(ln for ln in _filled_lines(final, tmp_path / "b") if re.search(r"\d", ln))
    hand = final.replace(line, re.sub(r"\d", lambda g: str((int(g.group()) + 1) % 10), line, count=1), 1)
    assert _drift(hand, tmp_path / "c") == [line]
