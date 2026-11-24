"""Tests for P0 blinded handoff tools and Mac CI workflow on branch ``main``."""

import csv
import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load_tool(rel_path: str, module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _init_repo(repo: Path) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-b", "main"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "TriLens Team"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "team@trilens.local"], cwd=repo, check=True, capture_output=True)


def _commit_as(repo: Path, filename: str, content: str, author_name: str, author_email: str) -> None:
    (repo / filename).write_text(content, encoding="utf-8")
    subprocess.run(["git", "add", filename], cwd=repo, check=True, capture_output=True)
    subprocess.run(
        [
            "git",
            "-c",
            f"user.name={author_name}",
            "-c",
            f"user.email={author_email}",
            "commit",
            "-m",
            f"add {filename}",
        ],
        cwd=repo,
        check=True,
        capture_output=True,
    )


def test_mac_smoke_workflow_is_headless_and_runs_ui_tests():
    """AI 1 #4: mac-smoke.yml never runs blocking `just demo`; runs `just demo-cli`, `test_ui.py`, `test`, `lint`."""
    wf = (ROOT / ".github" / "workflows" / "mac-smoke.yml").read_text(encoding="utf-8")
    assert "macos-14" in wf
    assert "astral-sh/setup-uv" in wf
    assert "just install" in wf
    assert "just demo-cli" in wf
    assert "pytest tests/test_ui.py" in wf
    assert "just test" in wf
    assert "just lint" in wf
    # Ensure no step launches blocking interactive `just demo` or `demo-ui`.
    run_lines = [ln.strip() for ln in wf.splitlines() if ln.strip().startswith("- run:")]
    assert not any(re.fullmatch(r"- run:\s*just demo", ln) for ln in run_lines), run_lines
    assert not any("demo-ui" in ln for ln in run_lines), run_lines
    idx_demo = next(i for i, ln in enumerate(run_lines) if "just demo-cli" in ln)
    idx_ui = next(i for i, ln in enumerate(run_lines) if "tests/test_ui.py" in ln)
    idx_test = next(i for i, ln in enumerate(run_lines) if "just test" in ln)
    idx_lint = next(i for i, ln in enumerate(run_lines) if "just lint" in ln)
    assert idx_demo < idx_ui < idx_test < idx_lint


def test_mac_clean_run_script_is_strict_headless_and_tag_aware():
    """Verify tools/handoff/mac_clean_run.sh hygiene, unmasked PIPESTATUS, tag check, and full-path benchmark."""
    script_path = ROOT / "tools" / "handoff" / "mac_clean_run.sh"
    raw = script_path.read_bytes()
    assert b"\r" not in raw, "mac_clean_run.sh must use LF line endings"
    text = raw.decode("utf-8")
    for tok in (
        "set -euo pipefail",
        "PIPESTATUS[0]",
        "--expected-tag",
        "git describe --tags --exact-match",
        "Darwin",
        "arm64",
        "just lint",
        "just demo-cli",
        "pytest tests/test_ui.py",
        "just test",
        "just predict",
        "cold_start_s",
        "warm_batch1_full_path",
        "Conn+Image+Text+Fusion+OOD+Rules",
        "raw_folder_throughput",
        "/usr/bin/time",
        "outputs/mac_clean/bench.json",
    ):
        assert tok in text, f"mac_clean_run.sh missing {tok}"
    assert "run_step \"just demo\"" not in text and "demo-ui" not in text
    assert "v2.0" not in text and "ja4" not in text.lower()


def test_analyst_study_runner_blinding_resume_dedup_and_dry_run():
    """Verify TRILENS-STUDY-01 runner: strict blinding, main-only paths, resume dedup, reliance, zero fake CSV."""
    runner = _load_tool("tools/handoff/analyst_study_runner.py", "analyst_study_runner_mod")
    with pytest.raises(ValueError, match="zero PII"):
        runner.validate_participant_id("mariam@clinic.org")
    with pytest.raises(ValueError, match="zero PII"):
        runner.validate_participant_id("V0")
    assert runner.validate_participant_id("v3") == "V3"

    # Every source_artifact must exist on main and contain zero v2.0 references
    for task in runner.STUDY_TASKS:
        assert "ja4" not in task.source_artifact.lower()
        assert (ROOT / task.source_artifact).is_dir(), f"missing artifact {task.source_artifact}"
        for cond in ("raw_zeek", "trilens_ui"):
            prompt = runner.format_blind_case_prompt(
                task, cond, Path(f"/tmp/stage/Block{task.block}/{task.case_id}")
            )
            assert task.case_id in prompt
            for bad_tok in runner._FORBIDDEN_LEAK_TOKENS:
                assert bad_tok not in prompt.lower()

    # CLI --dry-run-self-test passes cleanly without touching outputs/eval/analyst_study.csv
    proc = subprocess.run(
        [sys.executable, str(ROOT / "tools/handoff/analyst_study_runner.py"), "--dry-run-self-test"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(proc.stdout)
    assert payload["dry_run_self_test"] == "ok"
    summary = payload["temp_roundtrip_summary"]
    assert summary["n_rows"] == 40
    assert summary["proposal_target_met"] is True
    assert summary["incorrect_acceptance_total"] == 1
    assert summary["correct_human_override_total"] == 1
    assert len(summary["per_participant"]) == 2
    assert not (ROOT / "outputs" / "eval" / "analyst_study.csv").exists()


def test_p0_student_wizard_checks_and_real_sealed_receipt(tmp_path, monkeypatch):
    """Verify p0_student_wizard checks authors, Mac log/bench, study dedup/PII, dirty SHAs, and real receipt."""
    wiz = _load_tool("tools/handoff/p0_student_wizard.py", "p0_student_wizard_mod")
    repo = tmp_path / "repo"
    _init_repo(repo)
    _commit_as(repo, "a.txt", "hello\n", "TriLens Team", "team@trilens.local")

    # 1. Authors check: generic -> pending_human, never advises backdating; 3 real authors -> pass
    res_auth = wiz.check_student_git_authors(repo)
    assert res_auth.status == "pending_human" and res_auth.details["only_generic"] is True
    assert "backdat" not in res_auth.next_action.lower()
    _commit_as(repo, "b.txt", "1\n", "Ahmed Alhashmi", "ahmed@example.edu")
    _commit_as(repo, "c.txt", "2\n", "Majed Zawbaa", "majed@example.edu")
    _commit_as(repo, "d.txt", "3\n", "Abdullah Alhamadi", "abdullah@example.edu")
    res_auth_ok = wiz.check_student_git_authors(repo)
    assert res_auth_ok.status == "pass" and len(res_auth_ok.details["real_authors"]) == 3

    # 2. Mac clean run check: absent -> pending_human; wrong OS -> fail; Darwin/arm64 + bench -> pass
    assert wiz.check_mac_clean_run(repo).status == "pending_human"
    mac_dir = repo / "outputs" / "mac_clean"
    mac_dir.mkdir(parents=True)
    (mac_dir / "run.log").write_text("Linux x86_64\njust test\n", encoding="utf-8")
    assert wiz.check_mac_clean_run(repo).status == "fail"
    (mac_dir / "run.log").write_text(
        "Platform: Darwin arm64\njust test\njust demo-cli\njust predict samples/demo_synthetic\n",
        encoding="utf-8",
    )
    (mac_dir / "bench.json").write_text(
        json.dumps({
            "platform": "Darwin",
            "machine": "arm64",
            "peak_rss_mb": 1120.5,
            "cold_start_s": 2.15,
            "warm_batch1_full_path": {"p50_ms": 24.5, "p95_ms": 29.8},
        }),
        encoding="utf-8",
    )
    res_mac = wiz.check_mac_clean_run(repo)
    assert res_mac.status == "pass"
    assert res_mac.details["bench"]["cold_start_s"] == pytest.approx(2.15)
    assert res_mac.details["bench"]["warm_batch1_full_path"]["p95_ms"] == pytest.approx(29.8)

    # 3. Analyst study CSV: absent -> pending_human; PII -> fail; duplicate -> fail; 5-volunteer crossover -> pass
    assert wiz.check_analyst_study(repo).status == "pending_human"
    csv_path = repo / "outputs" / "eval" / "analyst_study.csv"
    csv_path.parent.mkdir(parents=True)
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(wiz._EXPECTED_STUDY_COLS)
        w.writerow(["alice@clinic.org", "A", "raw_zeek", "w1", "normal", "normal", "True", "45.0"])
    assert wiz.check_analyst_study(repo).status == "fail"

    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(wiz._EXPECTED_STUDY_COLS)
        w.writerow(["V1", "A", "raw_zeek", "w1", "normal", "normal", "True", "45.0"])
        w.writerow(["V1", "A", "raw_zeek", "w1", "normal", "normal", "True", "40.0"])
    res_dup = wiz.check_analyst_study(repo)
    assert res_dup.status == "fail" and "duplicate" in res_dup.summary.lower()

    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(wiz._EXPECTED_STUDY_COLS)
        for i in range(1, 6):
            w.writerow([f"V{i}", "A", "raw_zeek", f"wA{i}", "normal", "normal", "True", "60.0"])
            w.writerow([f"V{i}", "B", "trilens_ui", f"wB{i}", "normal", "normal", "True", "22.0"])
    res_study = wiz.check_analyst_study(repo)
    assert res_study.status == "pass" and res_study.details["volunteers_total"] == 5

    # 4. Dirty SHA scanner catches -dirty and passes clean JSON
    (repo / "outputs" / "demo").mkdir(parents=True)
    (repo / "outputs" / "demo" / "summary.json").write_text('{"git_sha": "abc1234-dirty"}\n', encoding="utf-8")
    assert wiz.check_zero_dirty_shas(repo).status == "fail"
    (repo / "outputs" / "demo" / "summary.json").write_text('{"git_sha": "abc1234"}\n', encoding="utf-8")
    assert wiz.check_zero_dirty_shas(repo).status == "pass"

    # 5. Real repository sealed_receipt check passes even from a different working directory (contextlib.chdir)
    monkeypatch.chdir(tmp_path)
    res_sealed = wiz.check_sealed_receipts(ROOT)
    assert res_sealed.status == "pass", res_sealed.summary
    assert res_sealed.details["active"]["git_sha"] == "86049f53f015"
    assert str(res_sealed.details["archived_receipts"]["v1_0"]).startswith("ok:")
    assert str(res_sealed.details["archived_receipts"]["v1_1"]).startswith("ok:")


def test_study_cases_are_20_distinct_and_incomplete_cannot_certify():
    """All 20 study cases have unique directories/hashes, and <5 participants cannot certify proposal target."""
    import hashlib

    runner = _load_tool("tools/handoff/analyst_study_runner.py", "analyst_study_runner_mod2")
    fill_mod = _load_tool("tools/report/fill.py", "report_fill_mod_cert")
    assert len(runner.STUDY_TASKS) == 20
    paths = [t.source_artifact for t in runner.STUDY_TASKS]
    assert len(set(paths)) == 20, "all 20 study cases must point to distinct captures"
    hashes = set()
    for p in paths:
        d = ROOT / p
        assert d.is_dir(), f"missing study capture {p}"
        h = hashlib.sha256(b"".join(f.name.encode() + f.read_bytes() for f in sorted(d.iterdir()))).hexdigest()
        hashes.add(h)
    assert len(hashes) == 20, "all 20 study captures must have distinct content hashes"

    # Incomplete 2-row CSV MUST NOT certify proposal_target_certified
    tiny_rows = [
        {"participant_id": "V1", "block": "A", "condition": "raw_zeek", "window_id": "w1",
         "true_category": "normal", "participant_decision": "normal", "correct": "true", "elapsed_seconds": "100"},
        {"participant_id": "V1", "block": "B", "condition": "trilens_ui", "window_id": "w2",
         "true_category": "normal", "participant_decision": "normal", "correct": "true", "elapsed_seconds": "30"},
    ]
    summ = fill_mod.summarize_analyst_study(tiny_rows)
    assert summ["protocol_complete"] is False
    assert summ["protocol_status"] == "incomplete"
    assert summ["proposal_target_certified"] is False


def test_analyst_study_runner_interactive_session_live_assess_blinding_and_csv(tmp_path, monkeypatch, capsys):
    """Mocked-stdin test of run_interactive_session: live assess(), strict blinding, reliance, resume, tmp_path CSV."""
    import io

    from trilens.pipeline import demo as demo_mod

    runner = _load_tool("tools/handoff/analyst_study_runner.py", "analyst_study_runner_interactive_mod")
    monkeypatch.chdir(ROOT)

    # Spy around real live `trilens.pipeline.demo.assess` so every trilens_ui case runs real model inference.
    real_assess = demo_mod.assess
    live_calls: list[tuple[Path, str, list[str]]] = []

    def _spy_assess(path, *args, **kwargs):
        verdicts = real_assess(path, *args, **kwargs)
        v_str = verdicts[0].verdict if verdicts else "cannot_assess"
        rsns = list(verdicts[0].reasons) if verdicts else ["no_valid_records"]
        live_calls.append((Path(path), v_str, rsns))
        return verdicts

    monkeypatch.setattr(demo_mod, "assess", _spy_assess)

    # Build mocked stdin for V1: Block A (raw_zeek, 10 cases) -> Block B (trilens_ui, 10 cases).
    # Include one invalid decision on the very first case to exercise _prompt_decision() validation loop.
    schedule = runner.counterbalanced_schedule("V1")
    stdin_lines: list[str] = []
    first_case = True
    for _block, _cond, tasks in schedule:
        stdin_lines.append("")  # Press Enter to begin block
        for task in tasks:
            stdin_lines.append("")  # Press Enter to reveal evidence and start timer
            if first_case:
                stdin_lines.append("invalid_verdict")
                first_case = False
            stdin_lines.append(task.true_category)

    monkeypatch.setattr(sys, "stdin", io.StringIO("\n".join(stdin_lines) + "\n"))
    out_csv = tmp_path / "analyst_study_v1.csv"
    written = runner.run_interactive_session("V1", out_csv)
    stdout = capsys.readouterr().out

    # 1. Exactly 20 rows written strictly inside tmp_path; repo outputs/eval/analyst_study.csv untouched.
    assert len(written) == 20
    assert out_csv.is_file()
    assert not (ROOT / "outputs" / "eval" / "analyst_study.csv").exists()

    # 2. Live assess() invoked ONLY for Block B (trilens_ui = 10 cases, raw_zeek = 0 cases) on neutral staged dirs.
    block_b_tasks = [t for t in runner.STUDY_TASKS if t.block == "B"]
    assert len(live_calls) == 10
    for (staged_path, live_verdict, _rsns), task in zip(live_calls, block_b_tasks, strict=True):
        assert "trilens_blind_study_" in staged_path.as_posix()
        assert staged_path.as_posix().endswith(f"/BlockB/{task.case_id}")
        assert "study_cases" not in staged_path.as_posix()
        assert live_verdict == task.trilens_suggestion

    # 3. Strict blinding in captured terminal output (zero forbidden tokens or source path leaks).
    assert "Invalid choice 'invalid_verdict'" in stdout
    low_out = stdout.lower()
    assert "study_cases" not in low_out
    assert "samples/" not in low_out
    for bad_tok in runner._FORBIDDEN_LEAK_TOKENS:
        assert bad_tok not in low_out, f"blinding leak {bad_tok!r} in interactive stdout"
    block_a_out, block_b_out = stdout.split("=== Block B |", 1)
    assert "Live verdict shown:" not in block_a_out
    assert block_b_out.count("Live verdict shown:") == 10

    # 4. Reloaded CSV passes strict schema + Buçinca reliance checks (BlockB/CASE-06 benign FP overridden).
    reloaded = runner.load_rows(out_csv)
    assert len(reloaded) == 20
    raw_rows = [r for r in reloaded if r.condition == "raw_zeek"]
    ui_rows = [r for r in reloaded if r.condition == "trilens_ui"]
    assert len(raw_rows) == 10 and all(r.model_suggestion is None for r in raw_rows)
    assert len(ui_rows) == 10 and all(r.model_suggestion is not None for r in ui_rows)
    fp_row = next(r for r in ui_rows if r.case_id == "CASE-06")
    assert fp_row.true_category == "normal"
    assert fp_row.model_suggestion == "anomalous"
    assert fp_row.participant_decision == "normal"
    assert fp_row.correct is True
    assert fp_row.incorrect_acceptance is False
    assert fp_row.correct_human_override is True

    summ_v1 = runner.summarize_study(reloaded)
    assert summ_v1["n_rows"] == 20
    assert summ_v1["n_participants"] == 1
    assert summ_v1["protocol_complete"] is False
    assert summ_v1["proposal_target_certified"] is False
    assert summ_v1["ai_error_cases_shown"] == 1
    assert summ_v1["correct_human_override_total"] == 1
    assert summ_v1["incorrect_acceptance_total"] == 0

    # 5. Resume idempotency: re-running completed participant writes 0 duplicate rows.
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))
    assert runner.run_interactive_session("V1", out_csv) == []
    assert len(runner.load_rows(out_csv)) == 20
