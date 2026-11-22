"""Ledger cap, feedback validation, UWF adapter (synthetic rows only), offline runtime, repository hygiene."""

import ast
import importlib
import json
import pkgutil
import re
import socket
import subprocess
import sys
import tomllib
from pathlib import Path

import polars as pl
import pytest
from conftest import needs_base

import trilens
from trilens.data.dataset import SealedSplitError
from trilens.data.ledger import Ledger, LedgerError
from trilens.data.uwf import UWF_COLUMNS, parse_uwf, scan_uwf
from trilens.data.zeek import split_rejects
from trilens.pipeline.feedback import record
from trilens.utils.config import LedgerConfig

# ---------------------------------------------------------------- ledger


def test_ledger_enforces_allocation_and_cap(tmp_path):
    led = Ledger(tmp_path / "l.json", LedgerConfig(cap=10, windows=6, strings=4, reserved=0))
    led.register("windows", [f"w{i}" for i in range(6)])
    with pytest.raises(LedgerError):
        led.register("strings", [f"s{i}" for i in range(5)])  # over the pool allocation
    with pytest.raises(LedgerError):
        led.register("windows", ["a", "a"])  # duplicates
    with pytest.raises(LedgerError):
        led.register("other", ["x"])  # unknown pool
    led.register("strings", [f"s{i}" for i in range(4)])
    led.require("windows", ["w0", "w5"])
    with pytest.raises(LedgerError):
        led.require("windows", ["w0", "never-registered"])
    led.save()
    body = json.loads((tmp_path / "l.json").read_text(encoding="utf-8"))
    assert body["total"] == 10 and body["counts"] == {"strings": 4, "windows": 6}
    assert Ledger(tmp_path / "l.json", led.cfg).total() == 10


def test_ledger_config_cannot_exceed_10k():
    with pytest.raises(ValueError):
        LedgerConfig(cap=10_001, windows=1, strings=1, reserved=0)
    with pytest.raises(ValueError):
        LedgerConfig(cap=10_000, windows=8000, strings=2500, reserved=0)


# ---------------------------------------------------------------- feedback


def test_feedback_validated_and_appended(tmp_path):
    from trilens.pipeline.verdict import Provenance, cannot_assess

    v = cannot_assess("empty_input", "conn.log is empty", Provenance(config_hash="abc", git_sha="def"))
    vid = v.verdict_id
    verdicts = tmp_path / "v.jsonl"
    verdicts.write_text(v.model_dump_json() + "\n", encoding="utf-8")
    out = tmp_path / "fb.jsonl"
    record(verdicts, out, vid, "relabel", "analyst-1", family="ddos", note="burst")
    record(verdicts, out, vid, "confirm", "analyst-1")
    assert len(out.read_text(encoding="utf-8").splitlines()) == 2
    with pytest.raises(KeyError):
        record(verdicts, out, "00000000-0000-0000-0000-000000000000", "confirm", "a")
    with pytest.raises(ValueError):
        record(verdicts, out, vid, "relabel", "a")  # relabel needs a family
    with pytest.raises(ValueError):
        record(verdicts, out, vid, "relabel", "a", family="toaster")  # not a TON_IoT family


# ---------------------------------------------------------------- UWF adapter on synthetic rows (data never opened)


def _uwf_rows() -> pl.LazyFrame:
    base = dict.fromkeys(UWF_COLUMNS, None) | {
        "conn_state": "SF", "duration": "1.5", "history": "ShAdDaFf", "src_ip_zeek": "143.88.1.10",
        "src_port_zeek": "50000", "dest_ip_zeek": "143.88.2.20", "dest_port_zeek": "22", "local_orig": "true",
        "local_resp": "true", "missed_bytes": "0", "orig_bytes": "100", "orig_ip_bytes": "300", "orig_pkts": "5",
        "proto": "tcp", "resp_bytes": "200", "resp_ip_bytes": "400", "resp_pkts": "6", "service": "ssh",
        "ts": "1.753275220193265E9", "datetime": "2025-07-23T12:53:40.193Z", "label_cve": "none"}
    recs = [
        base | {"uid": "C1", "label_tactic": "none", "label_technique": "none", "label_binary": "False",
                "service": None},
        base | {"uid": "C2", "label_tactic": "Initial Access", "label_technique": "T1078", "label_binary": "True"},
        base | {"uid": "C2", "label_tactic": "Persistence", "label_technique": "T1078", "label_binary": "True"},
        base | {"uid": "C3", "label_tactic": "Reconnaissance", "label_technique": "T1595", "label_binary": "maybe"},
    ]
    return pl.DataFrame(recs, schema=dict.fromkeys(UWF_COLUMNS, pl.String)).lazy()


def test_uwf_adapter_synthetic():
    df, rej = split_rejects(parse_uwf(_uwf_rows()).collect(), "uwf")
    assert rej == {"bad_label": 1}
    by = {r["uid"]: r for r in df.iter_rows(named=True)}
    assert set(by) == {"C1", "C2"}  # one row per uid
    assert by["C1"]["label"] == 0 and by["C1"]["family"] is None and by["C1"]["service"] is None
    assert by["C2"]["family"] == "initial_access" and by["C2"]["label"] == 1
    assert by["C2"]["ts"] == pytest.approx(1753275220.193265) and by["C2"]["orig_p"] == 50000
    assert not by["C2"]["has_dns"] and by["C2"]["dns_query"] is None  # no string view in UWF


def test_uwf_sealed(monkeypatch, tmp_path):
    monkeypatch.delenv("TRILENS_UNSEAL", raising=False)
    with pytest.raises(SealedSplitError):
        scan_uwf([tmp_path / "x.csv"])


# ---------------------------------------------------------------- offline runtime


@needs_base
def test_model_loading_needs_no_network(cfg, monkeypatch):
    def refuse(*a, **k):
        raise AssertionError("network access attempted at run time")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    from trilens.models.text import load_tokenizer

    load_tokenizer(cfg.finetune.base_dir)
    from trilens.models.text import load_base

    load_base(cfg.finetune.base_dir)


# ---------------------------------------------------------------- repository hygiene

ROOT = Path(__file__).resolve().parents[1]
PYPROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
IMPORT_TO_DIST = {"sklearn": "scikit-learn", "huggingface_hub": "huggingface-hub", "yaml": "pyyaml"}
TRANSITIVE_OK = {"tokenizers"}  # used only in tests through transformers' pinned dependency


def test_every_module_imports():
    for mod in pkgutil.walk_packages(trilens.__path__, "trilens."):
        importlib.import_module(mod.name)


def test_third_party_imports_are_declared():
    declared = {re.split(r"[<>=!~ ;\[]", d)[0].lower() for d in PYPROJECT["project"]["dependencies"]}
    dev = {re.split(r"[<>=!~ ;\[]", d)[0].lower() for d in PYPROJECT["dependency-groups"]["dev"]}
    stdlib = set(sys.stdlib_module_names)
    missing = set()
    for path in [*(ROOT / "src").rglob("*.py"), *(ROOT / "tests").rglob("*.py")]:
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else (
                [node.module] if isinstance(node, ast.ImportFrom) and node.module and node.level == 0 else [])
            for n in names:
                top = n.split(".")[0]
                dist = IMPORT_TO_DIST.get(top, top).lower()
                if top in stdlib or top in ("trilens", "conftest") or top in TRANSITIVE_OK:
                    continue
                if dist not in declared | dev:
                    missing.add(f"{path.name}: {top}")
    assert not missing, sorted(missing)


def test_dependencies_bounded_and_python_pinned():
    for d in PYPROJECT["project"]["dependencies"] + PYPROJECT["dependency-groups"]["dev"]:
        assert "<" in d, f"unbounded dependency {d}"
    assert PYPROJECT["project"]["requires-python"] == ">=3.14,<3.15"
    assert (ROOT / ".python-version").read_text(encoding="utf-8").strip().startswith("3.14")
    assert (ROOT / "uv.lock").exists()


def test_no_pip_in_tracked_files():
    """No `pip install` or `uv pip <command>` in any tracked text file (docs/course: the course's own documents)."""
    try:
        names = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        pytest.skip("not a git checkout")
    for name in names.splitlines():
        if name.startswith("docs/course/") or name == "tests/test_guards.py":
            continue
        try:
            text = (ROOT / name).read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue  # binary: checkpoints, figures, gzip sample
        assert not re.search(r"(?<![\w-])(uv pip \w|pip3? install)", text), name  # also in `code` or (parens)


def test_report_numbers_fill_from_committed_outputs(tmp_path):
    fill = [sys.executable, "-X", "utf8", str(ROOT / "tools/report/fill.py"), "--tests", "0", "--out", str(tmp_path)]
    subprocess.run(fill, check=True, capture_output=True)
    report = tmp_path / "docs/intermediate_report.md"
    for doc in (report, tmp_path / "docs/handoff.md"):
        assert not re.findall(r"__[A-Z0-9_]+__", doc.read_text(encoding="utf-8")), doc.name
    report.write_text(report.read_text(encoding="utf-8").replace("TEAM TO WRITE", "written", 1), encoding="utf-8")
    edited = report.read_text(encoding="utf-8")
    assert subprocess.run(fill, capture_output=True).returncode != 0  # never overwrites the team's text
    assert report.read_text(encoding="utf-8") == edited
