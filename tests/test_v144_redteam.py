"""Permanent regression tests for the 7-round Ultimate Stress-Test & Red-Team campaign (v1.4.4)."""

from __future__ import annotations

import concurrent.futures
import gzip
import json
import random
import shutil
import subprocess
import sys
from pathlib import Path

import polars as pl
import pytest
from conftest import needs_release
from pydantic import ValidationError

from trilens.data.fetch import fetch_all, load_manifest
from trilens.data.samples import _blank_row
from trilens.data.zeek import CANONICAL, InputError, read_zeek, split_rejects, write_zeek
from trilens.monitoring.monitor import DriftMonitor, calibrate_site_from_verdicts
from trilens.pipeline.demo import (
    _check_degraded_telemetry,
    _clean_display_string,
    _scrub_ips_in_text,
    _suggest_cidr_hint,
    assess,
    run_predict,
)
from trilens.pipeline.feedback import FeedbackRecord
from trilens.pipeline.feedback import record as record_feedback
from trilens.pipeline.rules import Rule, RuleSet, match
from trilens.pipeline.triage import Scorer, load_thresholds
from trilens.pipeline.verdict import Evidence, PerViewScores, Provenance, Verdict, Views, cannot_assess
from trilens.ui.app import compute_window_visual_arrays, escape_markdown
from trilens.utils.provenance import write_json

PROV = Provenance(config_hash="abc123", git_sha="def456")

_HDR = (
    "#separator \\x09\n"
    "#set_separator\t,\n"
    "#empty_field\t(empty)\n"
    "#unset_field\t-\n"
    "#path\tconn\n"
    "#fields\tts\tuid\tid.orig_h\tid.orig_p\tid.resp_h\tid.resp_p\tproto\tservice\tduration\t"
    "orig_bytes\tresp_bytes\tconn_state\tlocal_orig\tlocal_resp\tmissed_bytes\thistory\t"
    "orig_pkts\torig_ip_bytes\tresp_pkts\tresp_ip_bytes\ttunnel_parents\n"
)


def _tsv_row(**kw: str) -> str:
    d = {
        "ts": "1740000001.0",
        "uid": "C1",
        "orig_h": "192.168.10.5",
        "orig_p": "50000",
        "resp_h": "198.51.100.1",
        "resp_p": "443",
        "proto": "tcp",
        "service": "ssl",
        "duration": "1.0",
        "orig_bytes": "120",
        "resp_bytes": "800",
        "conn_state": "SF",
        "local_orig": "T",
        "local_resp": "F",
        "missed_bytes": "0",
        "history": "ShADadFf",
        "orig_pkts": "4",
        "orig_ip_bytes": "300",
        "resp_pkts": "5",
        "resp_ip_bytes": "1000",
        "tunnel_parents": "-",
    }
    d.update(kw)
    cols = [
        "ts",
        "uid",
        "orig_h",
        "orig_p",
        "resp_h",
        "resp_p",
        "proto",
        "service",
        "duration",
        "orig_bytes",
        "resp_bytes",
        "conn_state",
        "local_orig",
        "local_resp",
        "missed_bytes",
        "history",
        "orig_pkts",
        "orig_ip_bytes",
        "resp_pkts",
        "resp_ip_bytes",
        "tunnel_parents",
    ]
    return "\t".join(d[k] for k in cols)


# ---------------------------------------------------------------- Round 1 regressions


def test_r1_empty_marker_orig_h_and_huge_ts_rejected_cleanly(tmp_path):
    """R1-F1/F2: Zeek unset/empty markers in orig_h/resp_h and extreme ts >= 1e12 reject cleanly."""
    d_emp = tmp_path / "empty_host"
    d_emp.mkdir()
    (d_emp / "conn.log").write_text(
        _HDR + _tsv_row(orig_h="(empty)") + "\n" + _tsv_row(uid="C2", resp_h="-") + "\n",
        encoding="utf-8",
    )
    kept, rej = split_rejects(read_zeek(d_emp, 10_000_000), "empty_host")
    assert kept.height == 0 and rej == {"missing_core_field": 2}

    d_ts = tmp_path / "huge_ts"
    d_ts.mkdir()
    (d_ts / "conn.log").write_text(_HDR + _tsv_row(ts="1e30") + "\n", encoding="utf-8")
    kept_ts, rej_ts = split_rejects(read_zeek(d_ts, 10_000_000), "huge_ts")
    assert kept_ts.height == 0 and rej_ts == {"bad_ts": 1}


def test_r1_r5_degraded_gate_allows_pure_icmp_pings():
    """R1-F3: Pure-ICMP ping captures (natively unset service, OTH state, 0 bytes) are not degraded_input."""
    icmp_rows = [
        _blank_row(
            ts=1_740_000_000.0 + i * 2.0,
            orig_h="192.168.10.50",
            orig_p=8,
            resp_h="198.51.100.1",
            resp_p=0,
            proto="icmp",
            service=None,
            duration=0.0,
            orig_bytes=0,
            resp_bytes=0,
            conn_state="OTH",
            local_resp=False,
        )
        for i in range(15)
    ]
    assert _check_degraded_telemetry(pl.DataFrame(icmp_rows, schema=CANONICAL)) is None


def test_r1_midfile_ragged_tsv_and_bad_json_skip_with_warning(tmp_path):
    """R1-F4: Single mid-file ragged TSV or bad JSON line skips with warning; all-bad file still raises."""
    d_tsv = tmp_path / "mid_tsv"
    d_tsv.mkdir()
    (d_tsv / "conn.log").write_text(
        _HDR + _tsv_row(uid="C1") + "\nBROKEN\tROW\n" + _tsv_row(uid="C2", ts="1740000005.0") + "\n",
        encoding="utf-8",
    )
    warns: list[str] = []
    kept, rej = split_rejects(read_zeek(d_tsv, 10_000_000, warnings_out=warns), "mid_tsv")
    assert kept.height == 2 and rej == {}
    assert any("ragged" in w.lower() for w in warns)

    d_json = tmp_path / "mid_json"
    d_json.mkdir()
    j1 = json.dumps(
        {
            "ts": 1740000001.0,
            "uid": "J1",
            "id.orig_h": "192.168.10.5",
            "id.orig_p": 50000,
            "id.resp_h": "198.51.100.1",
            "id.resp_p": 443,
            "proto": "tcp",
        }
    )
    j2 = json.dumps(
        {
            "ts": 1740000005.0,
            "uid": "J2",
            "id.orig_h": "192.168.10.5",
            "id.orig_p": 50001,
            "id.resp_h": "198.51.100.1",
            "id.resp_p": 443,
            "proto": "tcp",
        }
    )
    (d_json / "conn.log").write_text(f"{j1}\n{{BAD JSON\n{j2}\n", encoding="utf-8")
    warns_j: list[str] = []
    kept_j, _ = split_rejects(read_zeek(d_json, 10_000_000, warnings_out=warns_j), "mid_json")
    assert kept_j.height == 2 and any("malformed json" in w.lower() for w in warns_j)

    d_all_bad = tmp_path / "all_bad"
    d_all_bad.mkdir()
    (d_all_bad / "conn.log").write_text(_HDR + "ONLY\tBROKEN\n", encoding="utf-8")
    with pytest.raises(InputError) as exc:
        read_zeek(d_all_bad, 10_000_000)
    assert exc.value.reason == "malformed_input"


def test_r1_ipv4_mapped_ipv6_uppercase_gz_and_cr_only(tmp_path):
    """R1-F5/F6: IPv4-mapped IPv6 local matching, CIDR hint, uppercase .GZ, and CR-only line endings."""
    from trilens.data.windows import local_hosts

    assert local_hosts(pl.Series(["::ffff:10.0.0.5"]), ["10.0.0.0/8"]) == ["::ffff:10.0.0.5"]
    assert _suggest_cidr_hint(pl.Series(["::ffff:198.51.100.5"])) == "198.51.0.0/16"

    d_gz = tmp_path / "upper_gz"
    d_gz.mkdir()
    (d_gz / "conn.log.GZ").write_bytes(gzip.compress((_HDR + _tsv_row() + "\n").encode("utf-8")))
    kept_gz, _ = split_rejects(read_zeek(d_gz, 10_000_000), "upper_gz")
    assert kept_gz.height == 1

    d_cr = tmp_path / "cr_only"
    d_cr.mkdir()
    (d_cr / "conn.log").write_bytes((_HDR + _tsv_row() + "\n").replace("\n", "\r").encode("utf-8"))
    kept_cr, _ = split_rejects(read_zeek(d_cr, 10_000_000), "cr_only")
    assert kept_cr.height == 1


# ---------------------------------------------------------------- Round 2 regressions


def test_r2_scrub_ips_adversarial_encodings_and_url_paths():
    """R2-F3: Scrub embedded IPs without mangling URL numeric paths, versions, OIDs, or safe RFC1918 CIDRs."""
    url_out = _scrub_ips_in_text("http://198.51.100.7/12/admin", "salt")
    assert "198.51.100.7" not in url_out and url_out.endswith("/12/admin")

    for s in ("host_198.51.100.7", "sensor-198.51.100.7", "198.51.100.7.nip.io", "::ffff:198.51.100.7"):
        out = _scrub_ips_in_text(s, "salt")
        assert "198.51.100.7" not in out and "::ffff:" not in out

    assert "Nikto/2.1.6" in _scrub_ips_in_text("[ua] Nikto/2.1.6", "salt")
    assert "1.2.3.4.5" in _scrub_ips_in_text("oid 1.2.3.4.5", "salt")
    assert "10.0.0.0/8" in _scrub_ips_in_text("default 10.0.0.0/8", "salt")


@needs_release
def test_r2_a001_allowlist_direct_pseudonymize_and_conn_only_auto_thresholds(tmp_path, cfg):
    """R2-F1/F2/F4/F5: A001 allowlist succeeds (IPv6+CIDR), assess() pseudonymizes directly, conn_only auto-thresholds."""
    th = load_thresholds(cfg.pipeline.thresholds_file)
    scorer = Scorer(cfg)
    prov = scorer.provenance(cfg.pipeline.thresholds_file)
    beacon = Path("samples/demo_synthetic/clinic_c2_beacon")

    # 1. A001 host allowlist (IPv6 canonicalization + CIDR + valid Verdict contract!)
    rs = RuleSet(
        rules=[
            Rule(
                id="A001",
                action="normal",
                field="host",
                match_mode="exact",
                contains=["2001:0db8::1", "192.168.10.0/24"],
                rationale="test allowlist",
            )
        ]
    )
    assert [r.id for r in match(rs, [], "2001:db8::1")] == ["A001"]
    old_rules = scorer.rules
    try:
        scorer.rules = rs
        vs_allow = assess(beacon, cfg, scorer, th, prov)
        assert len(vs_allow) == 1
        v = vs_allow[0]
        assert v.verdict == "normal" and v.reasons == ["tier0_rule"]
        assert v.class_probability is None and v.confidence == 1.0 and v.score_origin == "tier0_rule"
        assert v.rule_evidence is not None and "A001" in v.rule_evidence
    finally:
        scorer.rules = old_rules

    # 2. Direct assess(..., pseudonymize_ips=True) emits zero raw IPs
    vs_priv = assess(beacon, cfg, scorer, th, prov, pseudonymize_ips=True, pseudonym_salt="s1")
    assert all(
        "192.168." not in v.model_dump_json() and "185.220." not in v.model_dump_json() for v in vs_priv
    )
    assert vs_priv[0].host is not None and vs_priv[0].host.startswith("host-")

    # 3. run_predict scrubs IP inside folder name and sensor_id across all 3 output files
    cap_dir = tmp_path / "198.51.100.77_cap"
    cap_dir.mkdir()
    for p in beacon.iterdir():
        if p.is_file():
            shutil.copy2(p, cap_dir / p.name)
    out_dir = tmp_path / "out_priv"
    run_predict(
        cap_dir, cfg, out_dir=out_dir, pseudonymize_ips=True, pseudonym_salt="s1", sensor_id="s-198.51.100.77"
    )
    for fn in ("verdicts.jsonl", "summary.json", "manifest.json"):
        txt = (out_dir / fn).read_text(encoding="utf-8")
        assert "198.51.100.77" not in txt and "192.168.10." not in txt

    # 4. assess(..., policy="conn_only") auto-resolves conn_only thresholds
    vs_co = assess(beacon, cfg, scorer, th, prov, policy="conn_only")
    assert len(vs_co) == 1 and vs_co[0].routing_reason == "tier2_conn_only_policy"


# ---------------------------------------------------------------- Round 3 regressions


def test_r3_fetch_unknown_group_monitor_nonfinite_feedback_corrupt_verdicts_and_visual_wid(tmp_path):
    """R3-F2/F3/F4/F5: Unknown fetch group fails loudly; monitor filters NaN/neg; feedback skips corrupt verdicts."""
    manifest = load_manifest()
    with pytest.raises(ValueError, match="unknown manifest group"):
        fetch_all(manifest, only=["nonexistent_group_xyz"])

    for bad_wid in ("no_pipe", "192.168.10.42|bad_slot", ""):
        assert compute_window_visual_arrays(Path("samples/demo_synthetic/clinic_c2_beacon"), bad_wid) is None

    ev = Evidence(
        class_probs={"normal": 0.99, "scanning": 0.01},
        per_view=PerViewScores(
            conn_probs={"normal": 0.99, "scanning": 0.01}, disagreement_traffic=0.0, disagreement_score=0.0
        ),
        ood_knn_distance=0.05,
        ood_energy=-1.5,
        tier_reached=2,
        n_events=10,
        n_events_scored=10,
        distinct_peers=2,
        summary="ok",
    )
    v_ok = Verdict(
        verdict_id="11111111-1111-4111-8111-111111111111",
        severity_id=1,
        window_id="10.0.0.1|1",
        host="10.0.0.1",
        verdict="normal",
        reasons=["normal_above_theta"],
        confidence=0.99,
        class_probability=0.99,
        views=Views(conn=True, strings=False, image=True),
        evidence=ev,
        provenance=PROV,
        timing_ms=10.0,
    )
    bl = calibrate_site_from_verdicts(
        [v_ok], tmp_path / "bl.json", "site", latencies_ms=[float("nan"), -5.0, 12.0]
    )
    assert bl.baseline_latency_p95_ms == 12.0
    with pytest.raises(ValueError, match="psi_bins"):
        calibrate_site_from_verdicts([v_ok], tmp_path / "bl2.json", "site", psi_bins=2)

    mon = DriftMonitor(bl)
    for _ in range(25):
        mon.observe(v_ok, latency_ms=float("nan"))
        mon.observe(v_ok, latency_ms=-10.0)
        mon.observe(v_ok, latency_ms=15.0)
    rep = mon.evaluate(emit_logs=False)
    assert next(s for s in rep.signals if s.signal == "tier2_latency_p95_ms").value == 15.0

    bad_vj = tmp_path / "verdicts.jsonl"
    bad_vj.write_text("{CORRUPT\n" + v_ok.model_dump_json() + "\n", encoding="utf-8")
    fb = record_feedback(bad_vj, tmp_path / "fb.jsonl", v_ok.verdict_id, "confirm", analyst="   ")
    assert fb.analyst == "analyst"
    with pytest.raises(ValidationError):
        FeedbackRecord(
            verdict_id=v_ok.verdict_id,
            analyst_action="confirm",
            analyst="   ",
            timestamp_utc="2026-11-26T00:00:00+00:00",
        )


# ---------------------------------------------------------------- Round 4 & 5 regressions


def test_r4_r5_mac_clean_run_verification_and_script_hygiene(tmp_path):
    """R4-F1 & R5-F1/F2: Strict Darwin/arm64 bench validation in fill.py & wizard; mac_clean_run.sh hygiene."""
    import importlib.util

    sys.path.insert(0, str(Path("tools/report").resolve()))
    import fill as rf

    wiz_path = Path("tools/handoff/p0_student_wizard.py").resolve()
    spec = importlib.util.spec_from_file_location("trilens_test_p0_wizard", wiz_path)
    assert spec is not None and spec.loader is not None
    wiz = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = wiz
    spec.loader.exec_module(wiz)

    # 1. Non-Mac / missing / tampered bench rejected by both fill.py and p0_student_wizard
    assert rf._verified_mac_clean_run(tmp_path) is None
    mc = tmp_path / "outputs" / "mac_clean"
    mc.mkdir(parents=True)
    (mc / "run.log").write_text(
        "Platform: Darwin arm64\njust test\njust demo-cli\njust predict\n", encoding="utf-8"
    )
    (mc / "bench.json").write_text(
        json.dumps({"platform": "Windows", "machine": "AMD64", "peak_rss_mb": 900.0}), encoding="utf-8"
    )
    assert rf._verified_mac_clean_run(tmp_path / "outputs") is None
    assert wiz.check_mac_clean_run(tmp_path).status == "fail"

    # 2. Valid Darwin/arm64 log + bench.json accepted
    (mc / "bench.json").write_text(
        json.dumps(
            {
                "platform": "Darwin",
                "machine": "arm64",
                "cpu_brand": "Apple M3 Pro",
                "peak_rss_mb": 1350.0,
                "cold_start_s": 3.5,
                "warm_batch1_full_path": {"p50_ms": 8.2, "p95_ms": 14.0},
                "raw_folder_throughput": {"conn_per_s": 12000.0},
            }
        ),
        encoding="utf-8",
    )
    info = rf._verified_mac_clean_run(tmp_path / "outputs")
    assert info is not None and info["has_bench"] is True and info["p95_ms"] == 14.0
    assert wiz.check_mac_clean_run(tmp_path).status == "pass"

    # 3. mac_clean_run.sh uses LF endings, python -m trilens.cli (space-safe), and exports HF_HUB_OFFLINE=1
    sh_bytes = Path("tools/handoff/mac_clean_run.sh").read_bytes()
    assert b"\r\n" not in sh_bytes
    sh_txt = sh_bytes.decode("utf-8")
    assert "export HF_HUB_OFFLINE=1" in sh_txt
    assert '"-m", "trilens.cli"' in sh_txt
    assert "warm_batch1_conn_only_path" in sh_txt


# ---------------------------------------------------------------- Round 6 & 7 (Unknown Unknowns) regressions


@needs_release
def test_r6_metamorphic_equivalence_and_sensor_id_hardening(tmp_path, cfg):
    """R6-UU1/F1/F3: 5-way Zeek format equivalence, hostile sensor_id sanitization, and atomic write_json."""
    th = load_thresholds(cfg.pipeline.thresholds_file)
    scorer = Scorer(cfg)
    prov = scorer.provenance(cfg.pipeline.thresholds_file)
    beacon = Path("samples/demo_synthetic/clinic_c2_beacon")
    raw_df, _ = split_rejects(read_zeek(beacon, cfg.pipeline.max_input_bytes), "base")

    d_tsv = tmp_path / "m_tsv"
    write_zeek(raw_df, d_tsv, fmt="tsv")
    d_json = tmp_path / "m_json"
    write_zeek(raw_df, d_json, fmt="json")
    d_gz = tmp_path / "m_gz"
    d_gz.mkdir()
    for p in d_tsv.iterdir():
        (d_gz / (p.name + ".gz")).write_bytes(gzip.compress(p.read_bytes()))
    d_shuf = tmp_path / "m_shuf"
    d_shuf.mkdir()
    for p in d_tsv.iterdir():
        lines = p.read_text(encoding="utf-8").splitlines()
        hdrs = [ln for ln in lines if ln.startswith("#")]
        body = [ln for ln in lines if not ln.startswith("#")]
        random.Random(42).shuffle(body)
        (d_shuf / p.name).write_text("\n".join(hdrs + body) + "\n", encoding="utf-8", newline="\n")

    sigs = []
    for d in (d_tsv, d_json, d_gz, d_shuf):
        scorer.cache.clear()
        scorer.lru_cache.clear()
        v = assess(d, cfg, scorer, th, prov)[0]
        assert v.evidence is not None
        sigs.append(
            (v.verdict, v.reasons, v.family, v.confidence, v.evidence.ood_knn_distance, v.evidence.n_events)
        )
    assert all(s == sigs[0] for s in sigs), f"Metamorphic drift: {sigs}"

    # Hostile sensor_id sanitized cleanly in assess() and rejected directly by Verdict
    vs_sid = assess(beacon, cfg, scorer, th, prov, sensor_id="clinic\nINJECTED\x00" + "S" * 300)
    assert "\n" not in vs_sid[0].sensor_id and "\x00" not in vs_sid[0].sensor_id
    assert len(vs_sid[0].sensor_id) <= 128
    with pytest.raises(ValidationError):
        cannot_assess("empty_input", "x", prov, sensor_id="bad\nline")

    # Concurrent atomic write_json never corrupts JSON
    target_json = tmp_path / "atomic.json"
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        list(ex.map(lambda i: write_json(target_json, {"i": i, "vals": list(range(200))}), range(30)))
    assert isinstance(json.loads(target_json.read_text(encoding="utf-8")), dict)


def test_r7_bidi_trojan_source_stripped_and_loopback_cidr_skipped():
    """R7-F1/F2: Unicode Bidi/zero-width spoofing stripped in display & UI; loopback/multicast skipped in CIDR hint."""
    hostile = "/invoice_\u202egnp.exe\u200b_\ufeff"
    cleaned = _clean_display_string(hostile)
    escaped = escape_markdown(hostile)
    for bad_ch in ("\u202e", "\u200b", "\ufeff"):
        assert bad_ch not in cleaned and bad_ch not in escaped
    assert _suggest_cidr_hint(pl.Series(["127.0.0.1", "224.0.0.251", "::1", "ff02::1"])) is None
    assert _suggest_cidr_hint(pl.Series(["127.0.0.1", "143.88.12.5"])) == "143.88.0.0/16"


def test_r3_cli_fetch_unknown_group_exits_nonzero():
    """R3-F2 CLI check: `trilens fetch --only nonexistent` exits non-zero without raw traceback."""
    proc = subprocess.run(
        [sys.executable, "-m", "trilens.cli", "fetch", "--only", "nonexistent_group_xyz"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0
    assert "unknown manifest group" in (proc.stderr + proc.stdout)
    assert "Traceback (most recent call last)" not in (proc.stderr + proc.stdout)


@needs_release
def test_r3_ui_pseudonymize_visual_arrays_and_toggle_off():
    """R3-F1: Streamlit UI keeps Traffic Visual intact when pseudonymizing and restores raw IPs when toggled OFF."""
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(Path("src/trilens/ui/app.py").resolve()), default_timeout=90)
    at.run()
    assert not at.exception

    def _dump_ui(app: AppTest) -> str:
        parts = [
            *[str(m.value) for m in app.markdown],
            *[str(c.value) for c in app.caption],
            *[str(w.value) for w in app.warning],
            *[str(s.value) for s in app.subheader],
            *[str(j.value) for j in app.json],
            *[str(df.value.to_dict()) for df in app.dataframe],
            *[str(sb.options) for sb in app.selectbox],
        ]
        return "\n".join(parts)

    # Toggle Pseudonymize Host IPs ON and run triage
    tog = next(t for t in at.sidebar.toggle if "Pseudonymize" in t.label)
    tog.set_value(True).run()
    btn = next(b for b in at.button if "Run Triage" in b.label)
    btn.click().run()
    assert not at.exception

    all_text = _dump_ui(at)
    assert "Traffic visual unavailable" not in all_text
    assert "host-" in all_text
    assert "192.168.10." not in all_text
    assert "185.220." not in all_text

    # Toggle Pseudonymize Host IPs OFF and re-run triage -> raw IP must return (not stuck in pseudonymized state)
    tog2 = next(t for t in at.sidebar.toggle if "Pseudonymize" in t.label)
    tog2.set_value(False).run()
    btn2 = next(b for b in at.button if "Run Triage" in b.label)
    btn2.click().run()
    assert not at.exception
    restored_text = _dump_ui(at)
    assert "192.168.10." in restored_text
    assert "Traffic visual unavailable" not in restored_text


def test_r4_fill_mac_verified_passes_presubmit_prose_checks(tmp_path):
    """R4-F1: A genuine Darwin/arm64 outputs/mac_clean/ refill passes prose word-count & banned-ID rules."""
    import re

    sys.path.insert(0, str(Path("tools/report").resolve()))
    import fill as rf
    from test_presubmit import (
        _BANNED_PROSE_IDS,
        MAX_PROSE_WORDS,
        MIN_PROSE_WORDS,
        _extract_prose,
        count_prose_words,
    )

    fake_out = tmp_path / "outputs"
    # Mirror existing outputs/ cleanly via directory copy of tiny JSON/CSV tree or mock _verified_mac_clean_run
    mc = fake_out / "mac_clean"
    mc.mkdir(parents=True)
    (mc / "run.log").write_text(
        "Platform: Darwin arm64\njust test\njust demo-cli\njust predict\n", encoding="utf-8"
    )
    (mc / "bench.json").write_text(
        json.dumps(
            {
                "platform": "Darwin",
                "machine": "arm64",
                "cpu_brand": "Apple M3 Pro",
                "peak_rss_mb": 1350.0,
                "cold_start_s": 3.4,
                "warm_batch1_full_path": {"p50_ms": 8.2, "p95_ms": 14.0},
                "raw_folder_throughput": {"conn_per_s": 12400.0},
            }
        ),
        encoding="utf-8",
    )
    verified = rf._verified_mac_clean_run(fake_out)
    assert verified is not None and verified["has_bench"] is True

    orig_fn = rf._verified_mac_clean_run
    try:
        rf._verified_mac_clean_run = lambda _o: verified
        vals = rf._build_final_values(Path.cwd(), "334")
    finally:
        rf._verified_mac_clean_run = orig_fn

    tpl = Path("tools/report/final_report.template.md").read_text(encoding="utf-8")
    rendered = tpl
    for k, val in vals.items():
        rendered = rendered.replace(f"__{k}__", val)
    assert not re.findall(r"__[A-Z0-9_]+__", rendered)
    assert "Apple Silicon Mac run verified (8.2 ms p50 / 14.0 ms p95, 1.35 GB peak RSS)" in rendered
    assert "Mac ARM64: 8.2/14.0 ms, 1.35 GB" in rendered
    assert "Open human-only work: volunteer study" in rendered

    words = count_prose_words(rendered)
    assert MIN_PROSE_WORDS <= words <= MAX_PROSE_WORDS, f"Mac-verified prose words {words} out of budget"
    prose = _extract_prose(rendered)
    assert not re.findall(r"`[^`]+`", prose)
    assert not _BANNED_PROSE_IDS.findall(prose)
    assert not [w for w in re.findall(r"\b[a-z]+_[a-z0-9_]+\b", prose) if w != "TON_IoT"]


def test_r6_expand_predict_inputs_handles_permission_errors_and_symlinks(tmp_path, monkeypatch):
    """R6-F2: _expand_predict_inputs and compute_capture_id safely skip unreadable dirs and symlinks."""
    import os

    from trilens.pipeline.demo import _expand_predict_inputs, compute_capture_id

    good_dir = tmp_path / "good_sensor"
    good_dir.mkdir()
    (good_dir / "conn.log").write_text(_HDR + _tsv_row() + "\n", encoding="utf-8")
    bad_dir = tmp_path / "restricted_dir"
    bad_dir.mkdir()

    real_scandir = os.scandir

    def _guarded_scandir(path):
        if Path(path).resolve() == bad_dir.resolve():
            raise PermissionError("simulated macOS .Spotlight-V100 EACCES")
        return real_scandir(path)

    monkeypatch.setattr(os, "scandir", _guarded_scandir)
    found = _expand_predict_inputs(tmp_path)
    assert good_dir.resolve() in [p.resolve() for p in found]
    assert compute_capture_id(bad_dir) == ""
    cid = compute_capture_id(good_dir)
    assert cid.startswith("cap-") and len(cid) == 16


# ---------------------------------------------------------------- Independent Post-Campaign Hardening Regressions


def test_r8_ipv6_key_prefix_expanded_mapped_and_url_query_scrubbing():
    """IPv6 after key: prefixes, expanded IPv4-mapped IPv6/CIDR, and URL query paths scrub cleanly."""
    bare_v6 = _scrub_ips_in_text("2001:db8::1", "salt")
    bare_fe80 = _scrub_ips_in_text("fe80::1", "salt")
    assert _scrub_ips_in_text("src:2001:db8::1", "salt") == f"src:{bare_v6}"
    assert _scrub_ips_in_text("host:fe80::1", "salt") == f"host:{bare_fe80}"
    assert _scrub_ips_in_text("deadbeef:2001:db8::1", "salt") == f"deadbeef:{bare_v6}"
    assert _scrub_ips_in_text("[2001:db8::1]:8443/api", "salt") == f"[{bare_v6}]:8443/api"

    exp_mapped = _scrub_ips_in_text("0:0:0:0:0:ffff:198.51.100.7", "salt")
    assert "198.51.100.7" not in exp_mapped and "ffff" not in exp_mapped and exp_mapped.startswith("host-")
    cidr_mapped = _scrub_ips_in_text("::ffff:198.51.100.7/120", "salt")
    assert "198.51.100.7" not in cidr_mapped and "/120" not in cidr_mapped and cidr_mapped.startswith("net-")

    url_q = _scrub_ips_in_text("http://198.51.100.7/24?id=1", "salt")
    assert "198.51.100.7" not in url_q and url_q.endswith("/24?id=1") and "net-" not in url_q
    url_frag = _scrub_ips_in_text("http://198.51.100.7/12#top", "salt")
    assert "198.51.100.7" not in url_frag and url_frag.endswith("/12#top")
    assert _scrub_ips_in_text("time 12:34:56 ok", "salt") == "time 12:34:56 ok"
    assert _scrub_ips_in_text("fc00::/7", "salt") == "fc00::/7"


def test_r8_pseudonymize_verdict_respects_max_lengths_and_roundtrips():
    """Pseudonymizing near-max-length sensor_id/detail/summary/counterfactual/top_strings never overflows."""
    from trilens.pipeline.demo import pseudonymize_verdict

    v_ca = cannot_assess(
        "empty_input",
        "msg " + ("x" * 488) + " 1.1.1.1",
        PROV,
        sensor_id="s-" + ("a" * 119) + "1.1.1.1",
    )
    v_cap = pseudonymize_verdict(v_ca, salt="s")
    assert len(v_cap.sensor_id) <= 128 and len(v_cap.detail or "") <= 500
    assert "1.1.1.1" not in v_cap.model_dump_json()
    Verdict.model_validate_json(v_cap.model_dump_json())

    ev = Evidence(
        class_probs={"normal": 0.99, "scanning": 0.01},
        per_view=PerViewScores(
            conn_probs={"normal": 0.99, "scanning": 0.01},
            disagreement_traffic=0.0,
            disagreement_score=0.0,
        ),
        ood_knn_distance=0.05,
        ood_energy=-1.0,
        tier_reached=2,
        n_events=5,
        n_events_scored=5,
        distinct_peers=1,
        summary=("S" * 392) + " 1.1.1.1",
        counterfactual_hint=("C" * 292) + " 1.1.1.1",
        top_strings=[("T" * 504) + " 1.1.1.1"],
    )
    v_sc = Verdict(
        verdict_id="11111111-1111-4111-8111-111111111111",
        severity_id=1,
        sensor_id="s-" + ("a" * 119) + "1.1.1.1",
        window_id="1.1.1.1|1",
        host="1.1.1.1",
        verdict="normal",
        reasons=["normal_above_theta"],
        confidence=0.99,
        class_probability=0.99,
        views=Views(conn=True, strings=True, image=True),
        evidence=ev,
        provenance=PROV,
    )
    v_scp = pseudonymize_verdict(v_sc, salt="s")
    assert "1.1.1.1" not in v_scp.model_dump_json()
    Verdict.model_validate_json(v_scp.model_dump_json())


@needs_release
def test_r8_bidi_and_ctrl_blocked_in_verdict_feedback_and_manifest(tmp_path, cfg):
    """Unicode Bidi/zero-width and control chars are rejected in Verdict/FeedbackRecord and sanitized in manifest."""
    for bad_sid in ("clinic\u202e1", "clinic\u200b1", "\u200b", "   ", "bad\nline"):
        with pytest.raises(ValidationError):
            cannot_assess("empty_input", "x", PROV, sensor_id=bad_sid)

    for kw in (
        {"analyst": "alice\nINJECTED\x00"},
        {"analyst": "alice\u202ebob"},
        {"analyst": "\u200b"},
        {"sensor_id": "clinic\u202e1", "analyst": "alice"},
        {"sensor_id": "   ", "analyst": "alice"},
    ):
        with pytest.raises(ValidationError):
            FeedbackRecord(
                verdict_id="11111111-1111-4111-8111-111111111111",
                analyst_action="confirm",
                timestamp_utc="2026-11-26T00:00:00+00:00",
                **kw,
            )

    fb_note = FeedbackRecord(
        verdict_id="11111111-1111-4111-8111-111111111111",
        analyst_action="confirm",
        timestamp_utc="2026-11-26T00:00:00+00:00",
        analyst="alice",
        reason_text="bad\u202etext\x00\nline",
    )
    assert "\u202e" not in fb_note.reason_text and "\x00" not in fb_note.reason_text
    assert "\n" not in fb_note.reason_text

    out_dir = tmp_path / "out_manifest"
    run_predict(
        Path("samples/demo_synthetic/clinic_c2_beacon"),
        cfg,
        out_dir=out_dir,
        pseudonymize_ips=True,
        pseudonym_salt="salt",
        sensor_id="s-198.51.100.99\nINJECTED\u202e",
    )
    mj = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert "\n" not in mj["sensor_id"] and "\u202e" not in mj["sensor_id"]
    assert "198.51.100.99" not in mj["sensor_id"]


def test_r8_failed_mac_log_rejected_by_fill_and_wizard(tmp_path):
    """A failed outputs/mac_clean/run.log containing [ERROR] Step failed is rejected by fill.py and wizard."""
    import importlib.util

    sys.path.insert(0, str(Path("tools/report").resolve()))
    import fill as rf

    wiz_path = Path("tools/handoff/p0_student_wizard.py").resolve()
    spec = importlib.util.spec_from_file_location("trilens_test_p0_wizard_fail", wiz_path)
    assert spec is not None and spec.loader is not None
    wiz = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = wiz
    spec.loader.exec_module(wiz)

    mc = tmp_path / "outputs" / "mac_clean"
    mc.mkdir(parents=True)
    (mc / "run.log").write_text(
        "Platform: Darwin arm64\njust test\njust demo-cli\njust predict\n"
        "[ERROR] Step failed (benchmark) with exit code 1\n",
        encoding="utf-8",
    )
    assert rf._verified_mac_clean_run(tmp_path / "outputs") is None
    res = wiz.check_mac_clean_run(tmp_path)
    assert res.status == "fail" and "error/failure" in res.summary.lower()


def test_r8_cli_predict_out_is_file_exits_cleanly_without_traceback(tmp_path):
    """CLI predict exits non-zero with a clean message (zero Python traceback) if --out is an existing file."""
    existing_file = tmp_path / "occupied.txt"
    existing_file.write_text("busy\n", encoding="utf-8")
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "trilens.cli",
            "predict",
            "samples/demo_synthetic/clinic_c2_beacon",
            "--out",
            str(existing_file),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0
    combined = proc.stdout + proc.stderr
    assert "predict failed:" in combined
    assert "Traceback (most recent call last)" not in combined


@needs_release
def test_r8_a001_r001_rule_collision_and_allowlist_with_tactic(cfg):
    """When A001 (normal) collides with R001 (malicious), Verdict stays valid and rule_evidence cites only A001."""
    th = load_thresholds(cfg.pipeline.thresholds_file)
    scorer = Scorer(cfg)
    prov = scorer.provenance(cfg.pipeline.thresholds_file)
    rs = RuleSet(
        rules=[
            Rule(
                id="A001",
                action="normal",
                field="host",
                match_mode="exact",
                contains=["192.168.10.0/24"],
                tactic="defense-evasion",
                rationale="allow",
            ),
            Rule(
                id="R001",
                action="malicious",
                field="host",
                match_mode="exact",
                contains=["192.168.10.0/24"],
                family_hint="dos",
                rationale="block",
            ),
        ]
    )
    old_rules = scorer.rules
    try:
        scorer.rules = rs
        vs = assess(Path("samples/demo_synthetic/clinic_c2_beacon"), cfg, scorer, th, prov)
        assert len(vs) == 1
        v = vs[0]
        assert v.verdict == "normal" and v.reasons == ["tier0_rule"]
        assert v.family is None and v.tactic is None
        assert v.rule_evidence is not None and "A001" in v.rule_evidence and "R001" not in v.rule_evidence
    finally:
        scorer.rules = old_rules
