"""Ledger cap/anti-swap, feedback validation, UWF & CIC adapters, sealed receipt, offline runtime, repo hygiene."""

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
from trilens.data.cic import apply_local_nets, cic_count_table, floor_timestamps_1s, parse_cic_zeek
from trilens.data.dataset import (
    DirtyTreeError,
    ReceiptMismatchError,
    SealedSplitError,
    require_sealed_access,
    write_sealed_receipt,
)
from trilens.data.ledger import Ledger, LedgerError, canonical_window_id
from trilens.data.uwf import UWF_COLUMNS, parse_uwf, scan_uwf
from trilens.data.windows import build_windows, event_feature_names, featurise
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


def test_ledger_anti_swap_canonical_ids_and_all_five_pools(tmp_path, monkeypatch):
    monkeypatch.delenv("TRILENS_REBUILD_LEDGER", raising=False)
    lcfg = LedgerConfig(
        cap=20,
        windows=8,
        strings=4,
        hard_neg_strings=2,
        hand_labelled_windows=2,
        feedback_reservoir=2,
        reserved=2,
    )
    assert lcfg.planned_supervised == 18
    led = Ledger(tmp_path / "l.json", lcfg)
    led.register("windows", [canonical_window_id(f"192.168.1.1|{i}") for i in range(4)])
    # Silent pool replacement is refused by anti-swap guard
    with pytest.raises(LedgerError, match="anti-swap"):
        led.register("windows", [canonical_window_id(f"192.168.1.9|{i}") for i in range(4)])
    # Explicit one-time rebuild allowed BEFORE lock
    monkeypatch.setenv("TRILENS_REBUILD_LEDGER", "1")
    led.register("windows", [canonical_window_id(f"192.168.1.2|{i}") for i in range(4)])
    # Union-dedup canonical window IDs across windows and hand_labelled_windows
    led.register(
        "hand_labelled_windows", [canonical_window_id("192.168.1.2|0"), canonical_window_id("192.168.1.3|9")]
    )
    assert led.total() == 5  # 4 + 2 - 1 shared canonical ID
    led.register("strings", ["str:a", "str:b"])
    led.register("hard_neg_strings", ["str:hn1", "str:hn2"])
    led.add("feedback_reservoir", ["toniot:192.168.1.8|1"])
    led.require("windows", ["192.168.1.2|0", "toniot:192.168.1.2|3"])
    led.require("strings", ["str:a", "str:hn1"], pools=("strings", "hard_neg_strings"))
    # Lock at Gate G0: even TRILENS_REBUILD_LEDGER=1 cannot swap locked pools
    led.lock()
    led.save()
    reloaded = Ledger(tmp_path / "l.json", lcfg)
    assert reloaded.locked is True
    with pytest.raises(LedgerError, match="locked"):
        reloaded.register("windows", [canonical_window_id("192.168.1.9|99")])


def test_ledger_config_cannot_exceed_10k():
    with pytest.raises(ValueError):
        LedgerConfig(cap=10_001, windows=1, strings=1, reserved=0)
    with pytest.raises(ValueError):
        LedgerConfig(cap=10_000, windows=8000, strings=2500, reserved=0)


def test_ledger_ipv6_canonical_window_id(tmp_path):
    """IPv6 colons must never prevent dataset namespace prefixing or set-union dedup."""
    raw_v6 = "fe80::1087:c341:7263:ead3|5180734"
    canon_v6 = canonical_window_id(raw_v6)
    assert canon_v6 == f"toniot:{raw_v6}"
    assert canonical_window_id(canon_v6) == canon_v6
    assert canonical_window_id("uwf:2001:db8::1|42") == "uwf:2001:db8::1|42"

    lcfg = LedgerConfig(cap=20, windows=8, strings=4, hand_labelled_windows=4, reserved=4)
    led = Ledger(tmp_path / "ipv6.json", lcfg)
    led.register("windows", [canon_v6])
    led.require("windows", [raw_v6, canon_v6])
    # Set-union deduplication across pools preserves total=1 for the same IPv6 window
    led.register("hand_labelled_windows", [canon_v6])
    assert led.total() == 1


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


# ---------------------------------------------------------------- UWF adapter (all 3 bugs fixed, synthetic rows only)


def _uwf_rows() -> pl.LazyFrame:
    base = dict.fromkeys(UWF_COLUMNS, None) | {
        "conn_state": "SF",
        "duration": "1.5",
        "history": "ShAdDaFf",
        "src_ip_zeek": "143.88.1.10",
        "src_port_zeek": "50000",
        "dest_ip_zeek": "143.88.2.20",
        "dest_port_zeek": "22",
        "local_orig": "true",
        "local_resp": "true",
        "missed_bytes": "0",
        "orig_bytes": "100",
        "orig_ip_bytes": "300",
        "orig_pkts": "5",
        "proto": "tcp",
        "resp_bytes": "200",
        "resp_ip_bytes": "400",
        "resp_pkts": "6",
        "service": "ssh",
        "ts": "1.753275220193265E9",
        "datetime": "2025-07-23T12:53:40.193Z",
        "label_cve": "none",
    }
    recs = [
        base
        | {
            "uid": "C1",
            "label_tactic": "none",
            "label_technique": "none",
            "label_binary": "False",
            "service": None,
            "local_resp": "false",
            "dest_ip_zeek": "8.8.8.8",
        },
        base
        | {"uid": "C2", "label_tactic": "Initial Access", "label_technique": "T1078", "label_binary": "True"},
        base
        | {"uid": "C2", "label_tactic": "Persistence", "label_technique": "T1078", "label_binary": "True"},
        base
        | {
            "uid": "C3",
            "label_tactic": "Reconnaissance",
            "label_technique": "T1595",
            "label_binary": "maybe",
        },
    ]
    return pl.DataFrame(recs, schema=dict.fromkeys(UWF_COLUMNS, pl.String)).lazy()


def test_uwf_adapter_synthetic_end_to_end(cfg):
    """Verify all 3 UWF bug fixes: local_orig kept through build_windows, local_resp -> resp_private, zero drops."""
    df, rej = split_rejects(parse_uwf(_uwf_rows()).collect(), "uwf")
    assert rej == {"bad_label": 1}
    by = {r["uid"]: r for r in df.iter_rows(named=True)}
    assert set(by) == {"C1", "C2"}  # one row per uid
    assert by["C1"]["label"] == 0 and by["C1"]["family"] is None and by["C1"]["service"] is None
    assert by["C1"]["local_orig"] is True and by["C1"]["local_resp"] is False
    assert by["C2"]["family"] == "initial_access" and by["C2"]["label"] == 1
    assert by["C2"]["local_orig"] is True and by["C2"]["local_resp"] is True
    assert by["C2"]["ts"] == pytest.approx(1753275220.193265) and by["C2"]["orig_p"] == 50000
    assert not by["C2"]["has_dns"] and by["C2"]["dns_query"] is None  # no string view in UWF

    # End-to-end through build_windows() + featurise(): public campus 143.88.1.10 MUST survive!
    w, ev = build_windows(df, cfg.data)
    assert w.height == 1 and w["orig_h"][0] == "143.88.1.10" and ev.height == 2
    feats = featurise(ev, cfg.data.local_networks)
    rp_idx = event_feature_names().index("resp_private")
    # One row has local_resp=True (143.88.2.20), one has local_resp=False (8.8.8.8)
    assert sorted(feats[:, rp_idx].tolist()) == [0.0, 1.0]


def test_uwf_sealed_dirty_tree_and_frozen_receipt(monkeypatch, tmp_path, cfg):
    monkeypatch.delenv("TRILENS_UNSEAL", raising=False)
    csv_p = tmp_path / "uwf.csv"
    _uwf_rows().collect().write_csv(csv_p)
    with pytest.raises(SealedSplitError):
        scan_uwf([csv_p])

    # Build a minimal temp repo with release manifest & thresholds to test dirty-tree + frozen_reproduction
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-b", "main"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@t.local"], cwd=repo, check=True, capture_output=True)
    rel = repo / "checkpoints" / "release"
    rel.mkdir(parents=True)
    (rel / "manifest.json").write_text('{"conn": null, "text": null}\n', encoding="utf-8")
    th_p = repo / "configs" / "thresholds.json"
    th_p.parent.mkdir(parents=True)
    th_p.write_text('{"temperature": 1.0}\n', encoding="utf-8")
    tcfg = cfg.model_copy(
        update={
            "paths": cfg.paths.model_copy(
                update={
                    "checkpoints": repo / "checkpoints",
                    "outputs": repo / "outputs",
                    "logs": repo / "logs",
                }
            ),
            "pipeline": cfg.pipeline.model_copy(update={"thresholds_file": th_p}),
        }
    )

    # Dirty tree MUST be rejected even when TRILENS_UNSEAL=final-test
    monkeypatch.setenv("TRILENS_UNSEAL", "final-test")
    with pytest.raises(DirtyTreeError):
        scan_uwf([csv_p], cfg=tcfg, purpose="test-dirty", repo_root=repo)

    # Commit files -> clean tree -> single unseal succeeds and logs uwf_zeekdata24 to test_access.jsonl
    subprocess.run(["git", "add", "."], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)
    scan_uwf([csv_p], cfg=tcfg, purpose="one-time-freeze", repo_root=repo).collect()
    access_log = repo / "outputs" / "test_access.jsonl"
    before_bytes = access_log.read_bytes()
    entries = [json.loads(line) for line in access_log.read_text(encoding="utf-8").splitlines()]
    assert (
        len(entries) == 1 and entries[0]["split"] == "uwf_zeekdata24" and entries[0]["mode"] == "final_unseal"
    )

    # Write sealed_receipt.json -> frozen_reproduction works WITHOUT TRILENS_UNSEAL and leaves test_access.jsonl immutable
    write_sealed_receipt(tcfg)
    monkeypatch.delenv("TRILENS_UNSEAL", raising=False)
    assert require_sealed_access(tcfg, "sealed_test", repo_root=repo) == "frozen_reproduction"
    scan_uwf([csv_p], cfg=tcfg, purpose="grader-repro", repo_root=repo).collect()
    assert access_log.read_bytes() == before_bytes  # immutable!
    repro_log = repo / "logs" / "repro_access.jsonl"
    assert repro_log.is_file() and "uwf_zeekdata24" in repro_log.read_text(encoding="utf-8")

    # Mutating thresholds.json MUST trigger ReceiptMismatchError
    th_p.write_text('{"temperature": 2.0}\n', encoding="utf-8")
    with pytest.raises(ReceiptMismatchError):
        require_sealed_access(tcfg, "sealed_test", repo_root=repo)

    # v1.2-final-polish unseal requires clean tree and returns v1_2_post_audit_eval
    monkeypatch.setenv("TRILENS_UNSEAL", "v1.2-final-polish")
    with pytest.raises(DirtyTreeError):
        require_sealed_access(tcfg, "sealed_test", repo_root=repo)
    subprocess.run(["git", "add", "."], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "v1.2"], cwd=repo, check=True, capture_output=True)
    assert require_sealed_access(tcfg, "sealed_test", repo_root=repo) == "v1_2_post_audit_eval"


def test_post_freeze_report_test_and_atomic_unseal_guard(monkeypatch, tmp_path, cfg):
    """Verify QA #75 C1/C2/M1/L2 fixes: atomic unseal, byte-identical test_access.jsonl on report_test, RFC 8259 JSON, UWF 1/0 bools."""
    from trilens.data.dataset import load_windows
    from trilens.data.windows import build_windows_with_images
    from trilens.utils.provenance import write_json

    # M1: write_json sanitizes NaN/Inf to null and outputs strict RFC 8259 JSON
    jpath = tmp_path / "strict.json"
    write_json(jpath, {"ok": 1.5, "nan": float("nan"), "inf": float("inf"), "nested": [float("-inf"), 2]})
    raw_txt = jpath.read_text(encoding="utf-8")
    assert "NaN" not in raw_txt and "Infinity" not in raw_txt
    parsed = json.loads(raw_txt, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
    assert parsed == {"ok": 1.5, "nan": None, "inf": None, "nested": [None, 2]}

    # L2: UWF parser accepts numeric/case-insensitive boolean encodings ("1"/"0"/"TRUE"/"FALSE")
    base = dict.fromkeys(UWF_COLUMNS, None) | {
        "conn_state": "SF",
        "duration": "1.0",
        "history": "ShAdDaFf",
        "src_ip_zeek": "143.88.1.10",
        "src_port_zeek": "50000",
        "dest_ip_zeek": "143.88.2.20",
        "dest_port_zeek": "443",
        "local_orig": "1",
        "local_resp": "0",
        "missed_bytes": "0",
        "orig_bytes": "100",
        "orig_ip_bytes": "200",
        "orig_pkts": "2",
        "proto": "tcp",
        "resp_bytes": "100",
        "resp_ip_bytes": "200",
        "resp_pkts": "2",
        "service": "ssl",
        "ts": "1.753275220E9",
        "datetime": "2025-07-23T12:53:40Z",
        "label_cve": "none",
        "uid": "U1",
        "label_tactic": "none",
        "label_technique": "none",
        "label_binary": "0",
    }
    df_u, rej_u = split_rejects(
        parse_uwf(pl.DataFrame([base], schema=dict.fromkeys(UWF_COLUMNS, pl.String)).lazy()).collect(), "uwf"
    )
    assert (
        rej_u == {}
        and df_u["local_orig"][0] is True
        and df_u["local_resp"][0] is False
        and df_u["label"][0] == 0
    )

    # C1 + C2: Clean repo -> single atomic final_unseal (sealed_test + UWF) -> receipt -> report_test & sealed_test repro leave test_access.jsonl byte-identical
    repo = tmp_path / "repo_c1c2"
    repo.mkdir()
    subprocess.run(["git", "init", "-b", "main"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@t.local"], cwd=repo, check=True, capture_output=True)
    rel = repo / "checkpoints" / "release"
    rel.mkdir(parents=True)
    (rel / "manifest.json").write_text('{"conn": null, "text": null}\n', encoding="utf-8")
    th_p = repo / "configs" / "thresholds.json"
    th_p.parent.mkdir(parents=True)
    th_p.write_text('{"temperature": 1.0}\n', encoding="utf-8")

    # Build minimal synthetic processed windows.parquet + events.parquet with report_test & sealed_test rows
    (repo / ".gitignore").write_text("data/\nlogs/\n", encoding="utf-8")
    w_s, ev_s, _ = build_windows_with_images(df_u, cfg.data)
    proc = repo / "data" / "processed"
    proc.mkdir(parents=True)
    w_rt = w_s.with_columns(
        pl.lit("report_test").alias("split"), (pl.col("window_id") + "_rt").alias("window_id")
    )
    w_st = w_s.with_columns(
        pl.lit("sealed_test").alias("split"), (pl.col("window_id") + "_st").alias("window_id")
    )
    ev_rt = ev_s.with_columns((pl.col("window_id") + "_rt").alias("window_id"))
    ev_st = ev_s.with_columns((pl.col("window_id") + "_st").alias("window_id"))
    pl.concat([w_rt, w_st]).write_parquet(proc / "windows.parquet")
    pl.concat([ev_rt, ev_st]).write_parquet(proc / "events.parquet")
    uwf_csv = repo / "uwf.csv"
    _uwf_rows().collect().write_csv(uwf_csv)
    subprocess.run(
        ["git", "add", ".gitignore", "checkpoints", "configs", "uwf.csv"],
        cwd=repo,
        check=True,
        capture_output=True,
    )
    subprocess.run(["git", "commit", "-m", "freeze"], cwd=repo, check=True, capture_output=True)

    tcfg = cfg.model_copy(
        update={
            "paths": cfg.paths.model_copy(
                update={
                    "processed": proc,
                    "checkpoints": repo / "checkpoints",
                    "outputs": repo / "outputs",
                    "logs": repo / "logs",
                }
            ),
            "pipeline": cfg.pipeline.model_copy(update={"thresholds_file": th_p}),
        }
    )

    # C1: Entry check passes on clean tree, then sealed_test read + write dirty tree, then UWF read with check_clean_tree=False succeeds!
    monkeypatch.setenv("TRILENS_UNSEAL", "final-test")
    assert require_sealed_access(tcfg, "sealed_test", check_clean_tree=True, repo_root=repo) == "final_unseal"
    load_windows(tcfg, ("sealed_test",), purpose="final-sealed", check_clean_tree=False, repo_root=repo)
    write_json(repo / "outputs" / "eval" / "sealed_metrics.json", {"split": "sealed_test"})
    scan_uwf([uwf_csv], cfg=tcfg, purpose="final-uwf", check_clean_tree=False, repo_root=repo).collect()
    write_sealed_receipt(tcfg)

    access_log = repo / "outputs" / "test_access.jsonl"
    frozen_bytes = access_log.read_bytes()
    frozen_entries = [json.loads(line) for line in access_log.read_text(encoding="utf-8").splitlines()]
    assert [e["split"] for e in frozen_entries] == ["sealed_test", "uwf_zeekdata24"]

    # C2: Without TRILENS_UNSEAL, post-freeze report_test AND sealed_test AND uwf reads ALL go to logs/repro_access.jsonl
    monkeypatch.delenv("TRILENS_UNSEAL", raising=False)
    load_windows(tcfg, ("report_test",), purpose="post-freeze-eval-core", repo_root=repo)
    load_windows(tcfg, ("sealed_test",), purpose="post-freeze-sealed-repro", repo_root=repo)
    scan_uwf([uwf_csv], cfg=tcfg, purpose="post-freeze-uwf-repro", repo_root=repo).collect()
    assert access_log.read_bytes() == frozen_bytes  # 100% immutable!
    repro_entries = [
        json.loads(line)
        for line in (repo / "logs" / "repro_access.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert [e["split"] for e in repro_entries] == ["report_test", "sealed_test", "uwf_zeekdata24"]


# ---------------------------------------------------------------- CIC-IDS2017 directionality & 1s parity


def test_cic_adapter_directionality_and_1s_parity(cfg):
    raw = pl.DataFrame(
        [
            {
                "ts": 1499169223.751094,
                "uid": "C1",
                "id.orig_h": "172.16.0.1",
                "id.orig_p": 54321,
                "id.resp_h": "192.168.10.50",
                "id.resp_p": 80,
                "proto": "tcp",
                "service": "http",
                "duration": 0.25,
                "orig_bytes": 500.0,
                "resp_bytes": 50.0,
                "conn_state": "SF",
                "local_orig": False,
                "local_resp": True,
                "missed_bytes": 0,
                "orig_pkts": 4,
                "orig_ip_bytes": 700,
                "resp_pkts": 2,
                "resp_ip_bytes": 150,
                "label": "DOS_HULK",
            },
            {
                "ts": 1499169224.250000,
                "uid": "C2",
                "id.orig_h": "192.168.10.15",
                "id.orig_p": 49152,
                "id.resp_h": "8.8.8.8",
                "id.resp_p": 53,
                "proto": "udp",
                "service": "dns",
                "duration": 0.01,
                "orig_bytes": 60.0,
                "resp_bytes": 120.0,
                "conn_state": "SF",
                "local_orig": True,
                "local_resp": False,
                "missed_bytes": 0,
                "orig_pkts": 1,
                "orig_ip_bytes": 88,
                "resp_pkts": 1,
                "resp_ip_bytes": 148,
                "label": "BENIGN",
            },
        ]
    ).lazy()
    df, rej = split_rejects(parse_cic_zeek(raw).collect(), "cic")
    assert rej == {} and df.height == 2
    df = apply_local_nets(df, cfg.data.cic_local_networks)
    # Directionality preserved: 172.16.0.1 stays orig_h with orig_bytes=500, resp_bytes=50!
    r0 = df.filter(pl.col("uid") == "C1").row(0, named=True)
    assert r0["orig_h"] == "172.16.0.1" and r0["resp_h"] == "192.168.10.50"
    assert r0["orig_bytes"] == 500 and r0["resp_bytes"] == 50
    assert r0["local_orig"] is True and r0["local_resp"] is True
    assert r0["label"] == 1 and r0["family"] == "dos_hulk"

    w, _ = build_windows(df, cfg.data)
    ct = cic_count_table(w)
    dos_row = ct.filter(pl.col("family") == "dos_hulk").row(0, named=True)
    assert dos_row["nat_172_16_0_1_windows"] == 1 and dos_row["tactic"] == "TA0040 Impact"

    floored = floor_timestamps_1s(df)
    assert floored["ts"].to_list() == [1499169223.0, 1499169224.0]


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
TRANSITIVE_OK = {
    "tokenizers",
    "pandas",
    "pyarrow",
    "altair",
}  # pinned transitive deps of transformers / streamlit


def test_every_module_imports():
    for mod in pkgutil.walk_packages(trilens.__path__, "trilens."):
        importlib.import_module(mod.name)


def test_third_party_imports_are_declared():
    declared = {re.split(r"[<>=!~ ;\[]", d)[0].lower() for d in PYPROJECT["project"]["dependencies"]}
    dev = {re.split(r"[<>=!~ ;\[]", d)[0].lower() for d in PYPROJECT["dependency-groups"]["dev"]}
    stdlib = set(sys.stdlib_module_names)
    local_tests = {p.stem for p in (ROOT / "tests").glob("*.py")}
    missing = set()
    for path in [*(ROOT / "src").rglob("*.py"), *(ROOT / "tests").rglob("*.py")]:
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names = (
                [a.name for a in node.names]
                if isinstance(node, ast.Import)
                else (
                    [node.module]
                    if isinstance(node, ast.ImportFrom) and node.module and node.level == 0
                    else []
                )
            )
            for n in names:
                top = n.split(".")[0]
                dist = IMPORT_TO_DIST.get(top, top).lower()
                if (
                    top in stdlib
                    or top in ("trilens", "conftest", "check_prose_pages", "fill")
                    or (path.parent == ROOT / "tests" and top in local_tests)
                    or top in TRANSITIVE_OK
                ):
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
        names = subprocess.run(
            ["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout
    except OSError, subprocess.SubprocessError:
        pytest.skip("not a git checkout")
    for name in names.splitlines():
        if name.startswith("docs/course/") or name == "tests/test_guards.py":
            continue
        p = ROOT / name
        if not p.is_file():
            continue
        try:
            text = p.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue  # binary: checkpoints, figures, gzip sample
        assert not re.search(r"(?<![\w-])(uv pip \w|pip3? install)", text), name  # also in `code` or (parens)


def test_report_numbers_fill_from_committed_outputs(tmp_path):
    fill = [
        sys.executable,
        "-X",
        "utf8",
        str(ROOT / "tools/report/fill.py"),
        "--tests",
        "0",
        "--out",
        str(tmp_path),
    ]
    subprocess.run(fill, check=True, capture_output=True)
    report = tmp_path / "docs/intermediate_report.md"
    for doc in (report, tmp_path / "docs/handoff.md"):
        assert not re.findall(r"__[A-Z0-9_]+__", doc.read_text(encoding="utf-8")), doc.name
    report.write_text(
        report.read_text(encoding="utf-8").replace("TEAM TO WRITE", "written", 1), encoding="utf-8"
    )
    edited = report.read_text(encoding="utf-8")
    assert subprocess.run(fill, capture_output=True).returncode != 0  # never overwrites the team's text
    assert report.read_text(encoding="utf-8") == edited


def test_config_semantic_validators_r4_m1():
    """R4-M1: Config rejects invalid CIDRs, inverted warn>crit monitoring thresholds, and mismatched string budgets."""
    from pydantic import ValidationError

    from trilens.data.dataset import SealedReceipt
    from trilens.utils.config import Config, MonitoringConfig, config_hash, load_config

    cfg = load_config()
    h = config_hash(cfg)
    assert len(h) == 16 and all(c in "0123456789abcdef" for c in h)
    # Archived untouched v1.0.0 blind baseline and v1.1.0 receipts must stay intact forever
    v10_receipt = cfg.paths.outputs / "eval" / "v1_0_sealed_receipt.json"
    assert v10_receipt.is_file()
    r = SealedReceipt.model_validate_json(v10_receipt.read_text(encoding="utf-8"))
    assert r.config_hash == "c986aca4ba87e9f9"
    v11_receipt = cfg.paths.outputs / "eval" / "v1_1_sealed_receipt.json"
    assert v11_receipt.is_file()
    r11 = SealedReceipt.model_validate_json(v11_receipt.read_text(encoding="utf-8"))
    assert r11.config_hash == "3dafb826de929136"

    raw = cfg.model_dump(mode="json")

    bad_cidr = {**raw, "data": {**raw["data"], "local_networks": ["not-a-cidr"]}}
    with pytest.raises(ValidationError, match="invalid CIDR"):
        Config.model_validate_json(json.dumps(bad_cidr))

    with pytest.raises(ValidationError, match="warn"):
        MonitoringConfig(psi_warn=0.30, psi_crit=0.10)

    bad_strings = {**raw, "strings": {**raw["strings"], "per_source": {"tranco": 100}}}
    with pytest.raises(ValidationError, match="ledger.strings"):
        Config.model_validate_json(json.dumps(bad_strings))
